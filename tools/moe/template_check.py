"""Which chat template renders our training rows exactly as training did? (MoE addendum 2026-12-20 section 2.5,
"Export first"; task B1 of the MoE build.) Env A, CPU only, no GPU, no dev data.

A stratified sample of v9.4 training rows (every container x thinking-branch x system-prompt stratum; every row has
one image) is rendered three ways and compared byte for byte:
  (a) training: ms-swift 4.5.3's qwen3_5 template exactly as run 1 used it (args.json: template_backend swift,
      add_non_thinking_prefix true, enable_thinking None, loss_scale default+ignore_empty_think, norm_bbox none, train
      mode, IMAGE_MIN/MAX_TOKEN_NUM 64/16384 as train/sft.sh sets them), decoded from the encoded input_ids;
  (b) Qwen/Qwen3.6-35B-A3B's own chat_template.jinja (the base's), enable_thinking false (true for thinking-branch
      rows, whose labels start inside an open think block), and the shipped variant (b') = package.export
      .non_thinking_default of it, rendered with enable_thinking false and with enable_thinking not passed;
  (c) the Qwen3.5 template our dense exports ship (Qwen/Qwen3.5-2B's chat_template.jinja), same settings.
For each template two comparisons per row:
  prompt: the inference prompt (add_generation_prompt true) is a prefix of the training text, and the rest of the
          training text is exactly the assistant reply (gold answer, plus its canonical think block on thinking rows)
          followed by <|im_end|>\\n: the model conditions at inference on exactly what it was trained on;
  full:   the whole conversation rendered with add_generation_prompt false equals the training text.
Image placeholder runs are collapsed to one <|image_pad|> for the text comparison. Token level: the HF processor of the
base (its own preprocessor_config.json) tokenizes the template's text with the row's image, and the ids are compared
with ms-swift's (full sequence, and the inference prompt as a prefix). Rows are read through data_engine.guard; images
are opened only by the processors (never viewed). Output: one JSON report (counts, first differing offset and a short
context for differing rows).

  source envs/train/env.sh && CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 uv run --project envs/train --no-sync \\
      python -m tools.moe.template_check --n 200 --out <report.json>
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path("/home/prachh/work/mmbu/sft/v94/full.jsonl")
BASE = "Qwen/Qwen3.6-35B-A3B"
DENSE_TEMPLATE_REPO = "Qwen/Qwen3.5-2B"
EMPTY_THINK = "<think>\n\n</think>\n\n"
# run 1's template arguments (ckpt/sft_t3_q36moe_v94_nr/v0-20261220-004646/args.json, get_template_kwargs)
SWIFT_KW = dict(template_type="qwen3_5", default_system=None, max_length=16384, truncation_strategy="raise",
                max_pixels=None, agent_template=None, norm_bbox="none", use_chat_template=True, padding_side="right",
                padding_free=True, loss_scale="default+ignore_empty_think", sequence_parallel_size=1,
                template_backend="swift", response_prefix=None, enable_thinking=None, preserve_thinking=None,
                add_non_thinking_prefix=True)


def collapse(text: str) -> str:
    return re.sub(r"(<\|image_pad\|>)+", "<|image_pad|>", text)


def sample_rows(n: int, seed: int = 42) -> list[dict]:
    """n rows, stratified by (container, thinking_branch, system prompt): an equal share per stratum, the remainder one
    each to the largest strata; reservoir sampling with a fixed seed."""
    from data_engine.guard import assert_not_quarantined
    from train.trim_vocab import sft_meta_path
    meta_path = sft_meta_path(DATA)
    for p in (DATA, meta_path):
        assert_not_quarantined(p)
    rng = random.Random(seed)
    counts: Counter = Counter()
    res: dict = defaultdict(list)
    cap = n                                   # reservoir per stratum (enough for any share)
    with open(DATA) as fd, open(meta_path) as fm:
        for k, (line, ml) in enumerate(zip(fd, fm), 1):
            m = json.loads(ml)
            r = json.loads(line)
            key = (m.get("container"), bool(m.get("thinking_branch")), r["messages"][0]["role"] == "system")
            counts[key] += 1
            item = {"line": k, "stratum": list(key), "task": m.get("task"), "dataset_id": m.get("dataset_id"),
                    "messages": r["messages"], "images": r.get("images") or []}
            if len(res[key]) < cap:
                res[key].append(item)
            else:
                j = rng.randrange(counts[key])
                if j < cap:
                    res[key][j] = item
    keys = sorted(counts, key=lambda kk: (-counts[kk], str(kk)))
    share, extra = divmod(n, len(keys))
    out = []
    for i, kk in enumerate(keys):
        take = share + (1 if i < extra else 0)
        pool = sorted(res[kk], key=lambda it: it["line"])
        out += rng.sample(pool, min(take, len(pool)))
    return sorted(out, key=lambda it: it["line"]), {f"{kk}": counts[kk] for kk in keys}


def hf_messages(messages: list[dict]) -> list[dict]:
    """ms-swift rows (content strings with <image> markers) as chat-template messages (image items in place)."""
    from train.trim_vocab import _image_split
    return [{"role": m["role"], "content": _image_split(m["content"]) if "<image>" in m["content"] else m["content"]}
            for m in messages]


def first_diff(a: str, b: str) -> dict | None:
    if a == b:
        return None
    i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
    return {"offset": i, "len_a": len(a), "len_b": len(b), "a": a[max(0, i - 40): i + 40],
            "b": b[max(0, i - 40): i + 40]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-tokens", action="store_true", help="skip the token-level comparison")
    a = ap.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise SystemExit("set CUDA_VISIBLE_DEVICES= (CPU only)")
    os.environ.setdefault("IMAGE_MIN_TOKEN_NUM", "64")         # as train/sft.sh
    os.environ.setdefault("IMAGE_MAX_TOKEN_NUM", "16384")
    from huggingface_hub import snapshot_download
    from PIL import Image
    from swift import get_processor, get_template
    from transformers import AutoProcessor, AutoTokenizer

    from data_engine.guard import assert_allowed_hf_repo, assert_not_quarantined
    from package.export import non_thinking_default
    for repo in (BASE, DENSE_TEMPLATE_REPO):
        assert_allowed_hf_repo(repo, purpose="eval")
    base_dir = Path(snapshot_download(BASE, allow_patterns=["*.json", "*.jinja", "*.txt"]))
    dense_dir = Path(snapshot_download(DENSE_TEMPLATE_REPO, allow_patterns=["chat_template.jinja"]))
    t36 = (base_dir / "chat_template.jinja").read_text()
    t36_shipped = non_thinking_default(t36)
    t35 = (dense_dir / "chat_template.jinja").read_text()
    templates = {"b_qwen36_own": t36, "b_qwen36_shipped": t36_shipped, "c_qwen35_dense": t35}

    t0 = time.time()
    rows, strata = sample_rows(a.n, a.seed)
    print(f"sampled {len(rows)} rows from {len(strata)} strata ({time.time() - t0:.0f}s)", flush=True)
    proc = get_processor(BASE, use_hf=True)
    tpl = get_template(proc, **SWIFT_KW)
    tpl.set_mode("train")
    tok = AutoTokenizer.from_pretrained(str(base_dir))
    hfproc = None if a.no_tokens else AutoProcessor.from_pretrained(str(base_dir))

    variants = []                     # (name, template, enable_thinking for non-thinking rows; thinking rows use True)
    for name, t in templates.items():
        variants.append((f"{name}|enable_thinking=false", t, False))
        variants.append((f"{name}|enable_thinking=unset", t, None))
    res = {v[0]: {"prompt_ok": 0, "full_ok": 0, "prompt_diffs": [], "full_diffs": [],
                  "token_full_ok": 0, "token_prompt_ok": 0, "token_diffs": []} for v in variants}
    covered: Counter = Counter()
    labels_ok, label_diffs = 0, []
    for i, row in enumerate(rows):
        for p in row["images"]:
            assert_not_quarantined(p)
        enc = tpl.encode({"messages": [dict(m) for m in row["messages"]], "images": list(row["images"])})
        ids, labels = list(enc["input_ids"]), list(enc["labels"])
        swift_text = tok.decode(ids, skip_special_tokens=False)
        swift_c = collapse(swift_text)
        answer = row["messages"][-1]["content"]
        thinking = bool(row["stratum"][1])
        covered[tuple(row["stratum"])] += 1
        # what the loss sees: the reply (the empty think block is ignored by +ignore_empty_think)
        lab = tok.decode([t for t in labels if t != -100], skip_special_tokens=False)
        want_lab = answer.strip() + "<|im_end|>\n"
        if lab == want_lab:
            labels_ok += 1
        elif len(label_diffs) < 10:
            label_diffs.append({"line": row["line"], **first_diff(lab, want_lab)})
        conv = hf_messages(row["messages"])
        image, hf_ids = None, {}
        for name, t, think in variants:
            r = res[name]
            kw = {} if think is None else {"enable_thinking": think}
            if thinking:
                kw = {"enable_thinking": True}
            prompt = tok.apply_chat_template(conv[:-1], chat_template=t, tokenize=False, add_generation_prompt=True,
                                             **kw)
            full = tok.apply_chat_template(conv, chat_template=t, tokenize=False, add_generation_prompt=False, **kw)
            pc = collapse(prompt)
            # the reply as the template renders it after the generation prompt
            tail = swift_c[len(pc):] if swift_c.startswith(pc) else None
            if thinking:
                body = answer.strip()
                before, _, after = body.partition("</think>")
                reasoning = before.rstrip("\n").rsplit("<think>", 1)[-1].lstrip("\n").strip()
                want_tail = f"{reasoning}\n</think>\n\n{after.lstrip(chr(10))}<|im_end|>\n"
            else:
                want_tail = answer.strip() + "<|im_end|>\n"
            if tail == want_tail:
                r["prompt_ok"] += 1
            elif len(r["prompt_diffs"]) < 5:
                r["prompt_diffs"].append({"line": row["line"], "stratum": row["stratum"],
                                          **(first_diff(swift_c[:len(pc)], pc) or first_diff(tail or "", want_tail))})
            if collapse(full) == swift_c:
                r["full_ok"] += 1
            elif len(r["full_diffs"]) < 5:
                r["full_diffs"].append({"line": row["line"], "stratum": row["stratum"],
                                        **first_diff(swift_c, collapse(full))})
            if hfproc is not None:
                if image is None:
                    image = [Image.open(p).convert("RGB") for p in row["images"]]
                for text in (full, prompt):
                    if text not in hf_ids:          # the same text under several templates is processed once
                        hf_ids[text] = [int(x) for x in hfproc(text=[text], images=image)["input_ids"][0]]
                hf_full, hf_prompt = hf_ids[full], hf_ids[prompt]
                r["token_full_ok"] += hf_full == ids
                r["token_prompt_ok"] += hf_prompt == ids[:len(hf_prompt)]
                if (hf_full != ids or hf_prompt != ids[:len(hf_prompt)]) and len(r["token_diffs"]) < 5:
                    k = next((j for j in range(min(len(hf_full), len(ids))) if hf_full[j] != ids[j]),
                             min(len(hf_full), len(ids)))
                    r["token_diffs"].append({"line": row["line"], "first_diff_token": k, "len_swift": len(ids),
                                             "len_hf": len(hf_full), "prompt_prefix_ok": hf_prompt == ids[:len(hf_prompt)]})
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(rows)} rows ({time.time() - t0:.0f}s)", flush=True)
    n = len(rows)
    report = {"n": n, "seed": a.seed, "data": str(DATA), "strata_population": strata,
              "strata_sampled": {str(k): v for k, v in sorted(covered.items(), key=str)},
              "base_dir": str(base_dir), "dense_template_dir": str(dense_dir),
              "swift_kwargs": SWIFT_KW, "image_token_env": {k: os.environ[k] for k in ("IMAGE_MIN_TOKEN_NUM",
                                                                                     "IMAGE_MAX_TOKEN_NUM")},
              "labels_equal_reply": labels_ok, "label_diffs": label_diffs,
              "templates_sha": {k: __import__("hashlib").sha256(v.encode()).hexdigest() for k, v in templates.items()},
              "results": res, "seconds": round(time.time() - t0)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    summary = {k: {kk: v[kk] for kk in ("prompt_ok", "full_ok", "token_full_ok", "token_prompt_ok")}
               for k, v in res.items()}
    print(json.dumps({"n": n, "labels_equal_reply": labels_ok, "results": summary}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
