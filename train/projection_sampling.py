"""Projection sampling of SFT targets (feat-018 pilot ablation A'; Karan, Chen & Du 2026, arXiv:2610.02140).

  source envs/train/env.sh && CUDA_VISIBLE_DEVICES=<gpu> uv run --project envs/train --no-sync python -m train.projection_sampling \
      --data /home/prachh/work/mmbu/pilot/full.jsonl --out /home/prachh/work/mmbu/pilot/projected/part-0.jsonl \
      --target Qwen/Qwen3.5-2B-Base --proposal Qwen/Qwen3.5-2B [--shard 0 --num-shards 6] [--steps 10]

Only the free-text rationale of a target changes (tags '<r>\\n<answer>..', plain '<r> Answer: ..', JSON 'rationale' or
'reasoning' field; detection and metadata targets included). The thinking block, answer, boxes, metadata fields, JSON
keys and container syntax are copied byte-identically, so every label stays its native string. A sample is touched only
if re-rendering its original rationale reproduces the target exactly; otherwise it is copied unchanged.

Chain per sample (the paper's Algorithm 1 with its practical acceptance rule; our rationales are one short sentence, so
the whole rationale is a single block). As in Algorithm 1 the chain starts from the proposal's own rewrite: the proposal
model (instruct sibling, given the image, the question and the expert target as context) writes the rationale 'in its
own words' (up to `init_tries` draws until one is valid; otherwise the sample keeps its template). For each of `steps`
steps a cut is drawn uniformly over the word boundaries of the current rationale, the proposal continues it from the
cut, and the candidate replaces the state if the TARGET model's log-likelihood of the whole response (thinking block +
rationale + clamped answer) given the image and question is higher. Valid rationales are one complete sentence of
6-60 words that names no rival label of the dataset and contains no answer/container syntax or grader-directed text.
Generated text comes only from Qwen3.5 models (Apache-2.0; docs/compliance.md section 6).
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from eval import vllm_env  # noqa: F401  (vLLM usage statistics off; before vLLM is imported)

THINK = re.compile(r"^(<think>\n.*?\n</think>\n\n)", re.S)
# Quotes are allowed: JSON targets are re-serialized with json.dumps, which escapes them. Braces stay out because a
# lenient JSON extractor could mistake them for the answer object.
FORBIDDEN = ("<answer", "</answer", "answer:", "<think", "</think", "{", "}", "\n")
PROPOSAL_INSTRUCTION = (
    "{question}\n\nAn expert gave this response:\n{expert}\n\n"
    "Write the expert's rationale again in your own words: one sentence that describes the visual evidence in the image "
    "for the expert's answer. Do not mention any other possible answer and do not give the final answer separately.")


def split_target(content: str, container: str) -> dict | None:
    """{'rationale', 'render', 'answers'} with render(rationale) == content, or None if the target has no free text."""
    m = THINK.match(content)
    think = m.group(1) if m else ""
    body = content[len(think):]
    if container == "tags":
        i = body.rfind("\n<answer>")
        if i < 0 or not body.endswith("</answer>"):
            return None
        rationale, tail = body[:i], body[i:]
        answers = [tail[len("\n<answer>"):-len("</answer>")]]
        render = lambda r: think + r + tail                                     # noqa: E731
    elif container == "plain":
        i = body.rfind(" Answer: ")
        if i < 0:
            return None
        rationale, tail = body[:i], body[i:]
        answers = [tail[len(" Answer: "):]]
        render = lambda r: think + r + tail                                     # noqa: E731
    elif container.startswith("json"):
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            return None
        key = next((k for k in ("rationale", "reasoning") if isinstance(obj.get(k), str)), None)
        if key is None:
            return None
        rationale = obj[key]
        ans = obj.get("answer")
        answers = [a for a in (ans if isinstance(ans, list) else [ans]) if isinstance(a, str)]
        render = lambda r: think + json.dumps({**obj, key: r}, ensure_ascii=False)   # noqa: E731
    else:
        return None
    if render(rationale) != content:                                           # byte-identity guard
        return None
    return {"rationale": rationale, "render": render, "answers": answers, "think": bool(think)}


def rival_terms(entry: dict | None, answers: list[str]) -> list[re.Pattern]:
    """Label strings of the dataset other than the sample's answers (>= 4 chars, not purely numeric)."""
    if not entry:
        return []
    own = {a.lower() for a in answers}
    terms = set()
    for lab in entry.get("labels", []):
        names = {lab.get("native"), lab.get("target"), *(lab.get("renderings") or []), *(lab.get("synonyms") or [])}
        if own & {str(n).lower() for n in names if n}:
            continue
        terms |= {str(n).lower() for n in names if n}
    return [re.compile(r"(?<![\w-])" + re.escape(t) + r"(?![\w-])") for t in sorted(terms)
            if len(t) >= 4 and not t.replace(" ", "").isdigit() and not any(t in a for a in own)]


# Echoes of the proposal prompt ('the expert', 'the provided answer') would teach the model to cite a hidden source.
PROMPT_ECHO = re.compile(r"\bexpert|\bthe (provided|given) (description|response|answer)|as (stated|described|noted) (above|by)", re.I)


def reject_reason(text: str, rivals: list[re.Pattern], min_words: int = 6, max_words: int = 60) -> str | None:
    """Why a candidate rationale is invalid, or None if it is valid."""
    from data_engine.guard import has_grader_directed_text
    t = text.strip()
    low = t.lower()
    n = len(t.split())
    if not (min_words <= n <= max_words):
        return "length"
    if not t.endswith((".", "!")):
        return "incomplete"
    if any(f in low for f in FORBIDDEN):
        return "syntax"
    if has_grader_directed_text(t):
        return "grader_text"
    if PROMPT_ECHO.search(t):
        return "prompt_echo"
    if any(p.search(low) for p in rivals):
        return "rival_label"
    return None


def valid_candidate(text: str, rivals: list[re.Pattern], min_words: int = 6, max_words: int = 60) -> bool:
    return reject_reason(text, rivals, min_words, max_words) is None


SENTENCE = re.compile(r"^(.+?[.!])(?=\s|$)")


def first_sentence(text: str) -> str:
    """The first complete sentence (small models often keep writing after the one sentence they were asked for)."""
    t = " ".join(text.split())
    m = SENTENCE.match(t)
    return m.group(1) if m else t


def word_cut(text: str, rng: random.Random) -> str:
    words = text.split()
    k = rng.randint(0, max(0, len(words) - 1))                                # keep at most all but the last word
    return " ".join(words[:k]) + (" " if k else "")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--meta", default=None, help="sidecar written by train.prepare_data (default: <data>.meta.jsonl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", default="Qwen/Qwen3.5-2B-Base")
    ap.add_argument("--proposal", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--init-tries", type=int, default=5)
    ap.add_argument("--retry-failed", action="store_true", help="re-run chains that kept their template")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--gpu-mem", type=float, default=0.38)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    from data_engine.guard import assert_not_quarantined
    from data_engine.registry.ledger import load_entries
    from eval.harness_replica.images import to_rgb_like_qwen_vl_utils

    data_path = Path(a.data)
    meta_path = Path(a.meta) if a.meta else data_path.with_suffix(".meta.jsonl")
    rows = [json.loads(l) for l in open(data_path)]
    metas = [json.loads(l) for l in open(meta_path)]
    idx = [i for i in range(len(rows)) if i % a.num_shards == a.shard][:a.limit]
    entries = load_entries()
    rng = random.Random(f"{a.seed}:{a.shard}")

    chains = {}
    for i in idx:
        r, m = rows[i], metas[i]
        sp = split_target(r["messages"][-1]["content"], m["container"])
        if sp is None:
            continue
        sp["rivals"] = rival_terms(entries.get(m["dataset_id"]), sp["answers"])
        chains[i] = sp

    def engine(model):
        try:
            return LLM(model=model, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=a.gpu_mem,
                       limit_mm_per_prompt={"image": 1}, gdn_prefill_backend="triton", seed=a.seed)
        except TypeError:
            return LLM(model=model, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=a.gpu_mem,
                       limit_mm_per_prompt={"image": 1}, seed=a.seed)
    target, proposal = engine(a.target), engine(a.proposal)
    tproc, pproc = AutoProcessor.from_pretrained(a.target), AutoProcessor.from_pretrained(a.proposal)
    images = {}

    def image(i):
        if i not in images:
            assert_not_quarantined(rows[i]["images"][0])
            images[i] = to_rgb_like_qwen_vl_utils(Image.open(rows[i]["images"][0]))
        return images[i]

    def chat(msgs_in):
        """ms-swift messages ('<image>' in the user text) -> chat messages with an image part."""
        out = []
        for msg in msgs_in:
            c = msg["content"]
            if msg["role"] == "user" and "<image>" in c:
                out.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": c.replace("<image>", "")}]})
            else:
                out.append({"role": msg["role"], "content": c})
        return out

    def target_prompt(i, thinking: bool):
        # Base checkpoints ship no chat template; the Qwen3.5 chat format (what ms-swift's qwen3_5 template trains on)
        # is rendered with the instruct sibling's template, which shares the tokenizer and special tokens. With
        # enable_thinking the prompt ends in '<think>\n'; without, it ends in the empty think block that
        # add_non_thinking_prefix puts before a plain target, so prompt + response is the training token sequence.
        msgs = chat(rows[i]["messages"][:-1])
        return pproc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)

    prompts_t = {i: target_prompt(i, chains[i]["think"]) for i in chains}
    tok = tproc.tokenizer if hasattr(tproc, "tokenizer") else tproc

    def score(items):
        """[(i, rationale)] -> log p_target(response | image, question) for each."""
        reqs, ns = [], []
        for i, rat in items:
            resp = chains[i]["render"](rat)
            resp = resp[len("<think>\n"):] if chains[i]["think"] else resp      # '<think>\n' already ends the prompt
            ns.append(len(tok.encode(resp, add_special_tokens=False)))
            reqs.append({"prompt": prompts_t[i] + resp, "multi_modal_data": {"image": image(i)}})
        outs = target.generate(reqs, SamplingParams(max_tokens=1, prompt_logprobs=0), use_tqdm=False)
        vals = []
        for o, n in zip(outs, ns):
            lps = o.prompt_logprobs[-n:]
            vals.append(sum(next(iter(d.values())).logprob for d in lps if d))
        return vals

    def propose(items):
        """[(i, prefix)] -> continuation text from the proposal model."""
        reqs = []
        for i, prefix in items:
            expert = rows[i]["messages"][-1]["content"]
            q = rows[i]["messages"][-2]["content"].replace("<image>", "")
            msgs = [{"role": "user", "content": [{"type": "image"},
                                                 {"type": "text", "text": PROPOSAL_INSTRUCTION.format(question=q, expert=expert)}]}]
            p = pproc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            reqs.append({"prompt": p + prefix, "multi_modal_data": {"image": image(i)}})
        outs = proposal.generate(reqs, SamplingParams(temperature=1.0, max_tokens=96, stop=["\n"]), use_tqdm=False)
        texts = []
        for o in outs:                                 # a sentence that ended naturally without its full stop gets one
            t = o.outputs[0].text.rstrip()
            if o.outputs[0].finish_reason != "length" and t and not SENTENCE.match(" ".join(t.split())):
                t += "."
            texts.append(t)
        return texts

    from collections import Counter
    reasons = Counter()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    progress = out.with_suffix(".progress.jsonl")            # one line per finished chain: a rerun resumes from here
    if progress.exists():
        for line in open(progress):
            d = json.loads(line)
            if d["row"] in chains and (d["final"] is not None or not a.retry_failed):
                chains[d["row"]].update(final=d["final"], ll_init=d["ll_init"], ll_final=d["ll_final"],
                                        accepted=d["accepted"], resumed=True)
            elif d["row"] in chains:                              # retried: a later line in the file wins
                chains[d["row"]].pop("resumed", None)
    order = sorted(i for i in chains if not chains[i].get("resumed"))
    for k in range(0, len(order), 2048):                       # chunks keep the image cache small
        part = order[k:k + 2048]
        tmpl_ll = dict(zip(part, score([(i, chains[i]["rationale"]) for i in part])))
        cur = {}
        todo = list(part)
        for _ in range(a.init_tries):                          # x0 ~ proposal(. | expert), as in Algorithm 1
            if not todo:
                break
            nxt = []
            for i, cont in zip(todo, propose([(i, "") for i in todo])):
                text = first_sentence(cont)
                why = reject_reason(text, chains[i]["rivals"])
                reasons["init:" + (why or "ok")] += 1
                if why is None:
                    cur[i] = text
                else:
                    nxt.append(i)
            todo = nxt
        live = [i for i in part if i in cur]
        ll = dict(zip(live, score([(i, cur[i]) for i in live])))
        accepted = {i: 0 for i in live}
        for _ in range(a.steps):
            cuts = {i: word_cut(cur[i], rng) for i in live}
            cand = {}
            for i, cont in zip(live, propose([(i, cuts[i]) for i in live])):
                text = first_sentence(cuts[i] + cont)
                why = reject_reason(text, chains[i]["rivals"]) or ("no_new_words" if len(cont.split()) < 2 else None)
                reasons["step:" + (why or "scored")] += 1
                if why is None:
                    cand[i] = text
            ids = sorted(cand)
            for i, v in zip(ids, score([(i, cand[i]) for i in ids]) if ids else []):
                if v > ll[i]:
                    cur[i], ll[i] = cand[i], v
                    accepted[i] += 1
                    reasons["step:accepted"] += 1
        with open(progress, "a") as pf:
            for i in part:
                if i in cur:
                    chains[i].update(final=cur[i], ll_init=tmpl_ll[i], ll_final=ll[i], accepted=accepted[i])
                else:
                    chains[i].update(final=None, ll_init=tmpl_ll[i], ll_final=None, accepted=0)
                pf.write(json.dumps({"row": i, **{k: chains[i][k] for k in ("final", "ll_init", "ll_final", "accepted")}},
                                    ensure_ascii=False) + "\n")
        images.clear()
        print(f"shard {a.shard}: {min(k + 2048, len(order))}/{len(order)} chains; {dict(reasons)}", flush=True)

    with open(out, "w") as f, open(out.with_suffix(".stats.jsonl"), "w") as s:
        for i in idx:
            r = dict(rows[i])
            ch = chains.get(i)
            if ch is not None and ch.get("final") is not None:
                msgs = [dict(m) for m in r["messages"]]
                msgs[-1]["content"] = ch["render"](ch["final"])
                r = {"messages": msgs, "images": r["images"]}
            f.write(json.dumps({"row": i, **r}, ensure_ascii=False) + "\n")
            s.write(json.dumps({"row": i, "projected": bool(ch and ch.get("final")), "accepted": (ch or {}).get("accepted"),
                                "ll_init": (ch or {}).get("ll_init"), "ll_final": (ch or {}).get("ll_final"),
                                "before": (ch or {}).get("rationale"), "after": (ch or {}).get("final")},
                               ensure_ascii=False) + "\n")
    n_proj = sum(1 for ch in chains.values() if ch.get("final"))
    print(f"shard {a.shard}: wrote {len(idx)} rows ({n_proj} projected of {len(chains)} with free text) -> {out}")
    return 0


if __name__ == "__main__":
    import os
    import traceback
    try:
        code = main()
    except BaseException:
        traceback.print_exc()
        code = 1
    os._exit(code)                                   # vLLM engine processes can keep a failed run alive otherwise
