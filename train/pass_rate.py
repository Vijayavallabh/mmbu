"""Pass-rate filter for GRPO prompts (feat-022; MMBU_PLAN.md WS4: keep prompts the SFT model solves 1/8..6/8).

  # rollouts (Env A, one GPU): G samples per prompt at temperature 1.0, scored by the deterministic reward
  uv run --project envs/train --no-sync python -m train.pass_rate rollout --model <export> --data rl_pool.jsonl \
      --out rollouts.jsonl [--n 8] [--max-tokens 768] [--chunk 2000]
  # selection (any env): keep pass counts in [lo, hi] and sample a task mix
  uv run python -m train.pass_rate select --rollouts rollouts.jsonl --out rl.jsonl [--lo 1] [--hi 6] [--total N] \
      [--mix classification=0.6,metadata=0.2,detection=0.2]

A completion passes when train.rewards.reward >= --pass-threshold (default 0.5: a correct label or a full metadata
match times a length factor >= 0.5, or a detection IoU-F1 >= 0.5). Images are fed exactly as stored in the shard (the
harness view was applied at render time), which is what ms-swift loads during GRPO. The prompt is the model's own chat
template with its default (non-thinking) generation prompt. Rollouts are appended chunk by chunk, so a rerun resumes
after the last finished chunk. The LLM judge is never used (docs/compliance.md section 7).
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from eval import vllm_env  # noqa: F401  (vLLM usage statistics off; before vLLM is imported)

LABEL_TASKS = ("ungrounded_classification", "grounded_box", "grounded_mask", "counting")


def task_group(task: str) -> str:
    return "classification" if task in LABEL_TASKS else task


def to_conversation(messages: list[dict], image_path: str) -> list[dict]:
    """ms-swift row (user content with one '<image>' marker) -> vLLM chat messages with the PIL image inline."""
    from PIL import Image

    from data_engine.guard import assert_not_quarantined
    from eval.harness_replica.images import to_rgb_like_qwen_vl_utils

    assert_not_quarantined(image_path)
    conv = [dict(m) for m in messages]
    user = conv[-1]
    if user["role"] != "user" or user["content"].count("<image>") != 1:
        raise ValueError("expected a final user turn with exactly one <image> marker")
    img = to_rgb_like_qwen_vl_utils(Image.open(image_path))
    user["content"] = [{"type": "image_pil", "image_pil": img},
                       {"type": "text", "text": user["content"].replace("<image>", "", 1)}]
    return conv


def rollout(model: str, data: Path, out: Path, n: int = 8, max_tokens: int = 768, chunk: int = 2000,
            threshold: float = 0.5, gpu_mem: float = 0.85, max_model_len: int = 8192, seed: int = 0) -> dict:
    from vllm import LLM, SamplingParams

    from train.rewards import reward

    rows = [json.loads(l) for l in open(data)]
    done = sum(1 for _ in open(out)) if out.exists() else 0
    if done % chunk and done != len(rows):
        raise SystemExit(f"{out} holds {done} rows, not a whole number of chunks of {chunk}: delete it or fix --chunk")
    if done >= len(rows):
        return {"rows": len(rows), "resumed_at": done}
    from eval.gpu_mem import fit_gpu_mem
    gpu_mem = fit_gpu_mem(gpu_mem)
    try:
        llm = LLM(model=model, dtype="bfloat16", max_model_len=max_model_len, gpu_memory_utilization=gpu_mem,
                  limit_mm_per_prompt={"image": 1}, gdn_prefill_backend="triton", seed=seed)
    except TypeError:                     # older vLLM without gdn_prefill_backend
        llm = LLM(model=model, dtype="bfloat16", max_model_len=max_model_len, gpu_memory_utilization=gpu_mem,
                  limit_mm_per_prompt={"image": 1}, seed=seed)
    params = SamplingParams(n=n, temperature=1.0, top_p=1.0, max_tokens=max_tokens, seed=seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    for start in range(done, len(rows), chunk):
        batch = rows[start:start + chunk]
        outs = llm.chat([to_conversation(r["messages"], r["images"][0]) for r in batch], params)
        with open(out, "a") as f:
            for r, o in zip(batch, outs):
                gold = json.loads(r["gold"])
                scores = [round(reward(c.text, gold), 4) for c in o.outputs]
                f.write(json.dumps({**r, "task": gold["task"], "rewards": scores,
                                    "passes": sum(s >= threshold for s in scores),
                                    "truncated": sum(c.finish_reason == "length" for c in o.outputs),
                                    "completions": [c.text for c in o.outputs]}) + "\n")
        print(f"rollouts: {min(start + chunk, len(rows))}/{len(rows)}", flush=True)
    return {"rows": len(rows), "resumed_at": done}


def parse_mix(text: str) -> dict[str, float]:
    mix = {k: float(v) for k, v in (p.split("=") for p in text.split(","))}
    if abs(sum(mix.values()) - 1.0) > 1e-6:
        raise ValueError(f"mix fractions must sum to 1: {mix}")
    return mix


def select(rollouts: Path, out: Path, lo: int = 1, hi: int = 6, total: int | None = None,
           mix: dict[str, float] | None = None, seed: int = 0, thresholds: dict[str, float] | None = None) -> dict:
    """Keep rows with lo <= passes <= hi; with `total` and `mix`, sample that many rows by task group (a short group
    passes its shortfall on to the groups with more rows). `thresholds` (task -> reward) recounts passes from the
    stored rewards for those tasks, e.g. metadata=0.99 to require every requested field. Writes only the columns GRPO
    reads."""
    rows = [json.loads(l) for l in open(rollouts)]
    for r in rows:
        if thresholds and r["task"] in thresholds:
            r["passes"] = sum(x >= thresholds[r["task"]] for x in r["rewards"])
    hist = Counter(r["passes"] for r in rows)
    keep = [r for r in rows if lo <= r["passes"] <= hi]
    rng = random.Random(seed)
    rng.shuffle(keep)
    if total and mix:
        by = defaultdict(list)
        for r in keep:
            by[task_group(r["task"])].append(r)
        want = {g: int(round(total * f)) for g, f in mix.items()}
        chosen, spare = [], 0
        for g in sorted(want, key=lambda g: len(by[g]) - want[g]):     # shortest groups first
            take = min(len(by[g]), want[g] + spare)
            spare = want[g] + spare - take
            chosen += by[g][:take]
        keep = chosen
        rng.shuffle(keep)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in keep:
            f.write(json.dumps({"messages": r["messages"], "images": r["images"], "gold": r["gold"]}) + "\n")
    return {"rollout_rows": len(rows), "pass_hist": dict(sorted(hist.items())), "kept": len(keep),
            "kept_by_group": dict(Counter(task_group(r["task"]) for r in keep)),
            "kept_by_task": dict(Counter(r["task"] for r in keep))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rollout")
    r.add_argument("--model", required=True)
    r.add_argument("--data", required=True, type=Path)
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--n", type=int, default=8)
    r.add_argument("--max-tokens", type=int, default=768)
    r.add_argument("--chunk", type=int, default=2000)
    r.add_argument("--pass-threshold", type=float, default=0.5)
    r.add_argument("--gpu-mem", type=float, default=0.85)
    s = sub.add_parser("select")
    s.add_argument("--rollouts", required=True, type=Path)
    s.add_argument("--out", required=True, type=Path)
    s.add_argument("--lo", type=int, default=1)
    s.add_argument("--hi", type=int, default=6)
    s.add_argument("--total", type=int, default=None)
    s.add_argument("--mix", default=None, help="e.g. classification=0.6,metadata=0.2,detection=0.2")
    s.add_argument("--thresholds", default=None, help="per-task pass thresholds, e.g. metadata=0.99")
    a = ap.parse_args(argv)
    if a.cmd == "rollout":
        res = rollout(a.model, a.data, a.out, a.n, a.max_tokens, a.chunk, a.pass_threshold, a.gpu_mem)
    else:
        th = {k: float(v) for k, v in (p.split("=") for p in a.thresholds.split(","))} if a.thresholds else None
        res = select(a.rollouts, a.out, a.lo, a.hi, a.total, parse_mix(a.mix) if a.mix else None, thresholds=th)
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
