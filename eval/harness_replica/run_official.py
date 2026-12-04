"""Official-protocol harness on OUR proxy items (MSV), mirroring the Submission Guide's "Inference settings":
Pass 1 (task) and Pass 2 (metadata) as separate requests with no shared context (prompts.pass1_messages /
prompts.pass2_messages); greedy (temperature 0, seed 0, n 1); at most 4,096 new tokens (thinking included);
max_model_len 16,384; the ORIGINAL image passed to the model's own processor (no pad_to_512, no pre-resize; only the
RGB conversion qwen-vl-utils also applies); the model's own chat template with its shipped thinking default.
Score with eval.strict_rescore (official_parse: strict, no fallback).

  source envs/train/env.sh && CUDA_VISIBLE_DEVICES=<gpu> uv run --project envs/train --no-sync \
      python -m eval.harness_replica.run_official --model <export> --items items.jsonl --out preds_p1.jsonl \
      [--meta-items metadata_items.jsonl --meta-out preds_p2.jsonl]

Prediction rows: {"id", "raw", "n_tokens", "truncated", "container", "opened_think", "max_new_tokens"}.
Never pass dev items here (data_engine.guard refuses quarantined paths); dev scoring lives in sanity/dev_score.py.
Item files go through eval.msv.resolve: an MSV set is read only as its filtered file (<stem>_f2.jsonl, or a set derived
from one), and a set without it is refused before the model loads (docs/compliance.md section 1); so is an item file
without MSV provenance, unless --non-selection compat|smoke is given.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from data_engine.guard import assert_not_quarantined
from eval import vllm_env  # noqa: F401  (vLLM usage statistics off; before vLLM is imported)
from eval.harness_replica.images import to_rgb_like_qwen_vl_utils
from eval.harness_replica.official_parse import PASS2_FIELDS
from eval.harness_replica.prompts import PASS1_CONTAINER, pass1_messages, pass2_messages, size_line
from eval.msv import add_non_selection_arg, read_items

MAX_NEW_TOKENS = 4096
MAX_MODEL_LEN = 16384


def load_llm(model: str, gpu_mem: float = 0.85):
    from vllm import LLM

    from eval.gpu_mem import fit_gpu_mem
    base = dict(model=model, dtype="bfloat16", max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=fit_gpu_mem(gpu_mem),
                limit_mm_per_prompt={"image": 1}, seed=0)
    try:
        return LLM(**base, gdn_prefill_backend="triton")
    except TypeError:
        return LLM(**base)


def with_image(msgs: list[dict], img) -> list[dict]:
    msgs = [dict(m) for m in msgs]
    msgs[-1]["content"] = [{"type": "image_pil", "image_pil": img}, {"type": "text", "text": msgs[-1]["content"]}]
    return msgs


def opens_think(tok, msgs: list[dict]) -> bool | None:
    """Does the rendered prompt end inside an open <think> (thinking-default template)? None if not renderable."""
    try:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        return None
    tail = text.rsplit("<|im_start|>assistant", 1)[-1]
    return tail.count("<think>") > tail.count("</think>")


def sampling_params():
    from vllm import SamplingParams
    return SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS, seed=0, n=1)


def generate(llm, text_msgs: list[list[dict]], images: list, sp=None) -> tuple[list[dict], bool | None, float]:
    """(rows without ids, opened_think, seconds) for one pass."""
    sp = sp if sp is not None else sampling_params()
    opened = opens_think(llm.get_tokenizer(), text_msgs[0]) if text_msgs else None
    t0 = time.time()
    outs = llm.chat([with_image(m, im) for m, im in zip(text_msgs, images)], sp, use_tqdm=False)
    rows = [{"raw": o.outputs[0].text, "n_tokens": len(o.outputs[0].token_ids),
             "truncated": o.outputs[0].finish_reason == "length"} for o in outs]
    return rows, opened, time.time() - t0


def add_size_line(msgs: list[dict], img) -> list[dict]:
    """Prepend prompts.size_line(W, H) of the original image to the user text, i.e. right after the image, as the
    training renders place it (data_engine/render.py _add_size_line) and as a custom processor would (eval only)."""
    msgs = [dict(m) for m in msgs]
    msgs[-1]["content"] = f"{size_line(*img.size)}\n{msgs[-1]['content']}"
    return msgs


def load_image(path: str):
    from PIL import Image
    assert_not_quarantined(path)
    with Image.open(path) as im:
        im.load()
        return to_rgb_like_qwen_vl_utils(im)


def ordered_fields(gt: dict) -> list[str]:
    """The annotated fields in the brief's order (modality, submodality, specimen, body part, stain, medical domain)."""
    rank = {f.replace(" ", "_"): i for i, f in enumerate(PASS2_FIELDS)}
    return sorted(gt, key=lambda k: rank.get(k.replace(" ", "_"), len(rank)))


def _write(path: Path, ids: list[str], rows: list[dict], container: str, opened) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for i, r in zip(ids, rows):
            f.write(json.dumps({"id": i, **r, "container": container, "opened_think": opened,
                                "max_new_tokens": MAX_NEW_TOKENS}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", default=None, help="Pass-1 items (MSV items.jsonl)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--meta-items", default=None, help="Pass-2 items (MSV metadata_items.jsonl)")
    ap.add_argument("--meta-out", default=None)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--size-line", action="store_true",
                    help="Pass 1 only: add the original image size after the image (custom-processor test; not official)")
    add_non_selection_arg(ap)
    a = ap.parse_args()
    ns = a.non_selection                                          # filtered MSV files only, before the model loads
    p1_rows = read_items(a.items, non_selection=ns) if a.items else []
    p2_rows = read_items(a.meta_items, non_selection=ns) if a.meta_items else []
    llm = load_llm(a.model, a.gpu_mem)
    timing = {}
    if a.items:
        rows = p1_rows
        images = [load_image(r["image"]) for r in rows]
        msgs = [pass1_messages(r["question"], r["task"]) for r in rows]
        if a.size_line:
            msgs = [add_size_line(m, im) for m, im in zip(msgs, images)]
        out, opened, sec = generate(llm, msgs, images)
        _write(Path(a.out), [r["id"] for r in rows], out, f"json:{PASS1_CONTAINER}", opened)
        timing["pass1"] = round(sec, 1)
    if a.meta_items:
        rows = p2_rows
        out, opened, sec = generate(llm, [pass2_messages(ordered_fields(r["metadata_gt"])) for r in rows],
                                    [load_image(r["image"]) for r in rows])
        _write(Path(a.meta_out), [r["id"] for r in rows], out, "json:metadata_official", opened)
        timing["pass2"] = round(sec, 1)
    print(json.dumps({"timing_s": timing}))


if __name__ == "__main__":
    main()
