"""Local replica of the official answer judge (feat-015).

Runs the verbatim `open_per_dataset_v3` prompts (built by eval.harness_replica.score / scoring.judge_prompt_v3)
through an open model on vLLM: thinking disabled, temperature 0, max 96 new tokens with one 192-token retry for
unparsable verdicts (the organizers' settings for their Sonnet judge). Only OUR proxy items are ever judged
here, never MMBU dev items (docs/compliance.md section 2).

  source envs/train/env.sh && CUDA_VISIBLE_DEVICES=<gpu> uv run --project envs/train --no-sync \
      python -m eval.judge.run_local_judge --requests judge_requests.jsonl --out verdicts.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval import vllm_env  # noqa: F401  (vLLM usage statistics off; before vLLM is imported)
from eval.harness_replica.scoring import parse_judge_verdict

DEFAULT_JUDGE = "Qwen/Qwen3.5-35B-A3B-FP8"


def judge(prompts: list[str], model: str = DEFAULT_JUDGE, gpu_mem: float = 0.85, max_model_len: int = 8192):
    from vllm import LLM, SamplingParams

    from eval.gpu_mem import fit_gpu_mem
    gpu_mem = fit_gpu_mem(gpu_mem, floor=0.55)   # FP8 35B-A3B weights alone take ~35 GiB
    llm = LLM(model=model, max_model_len=max_model_len, gpu_memory_utilization=gpu_mem,
              gdn_prefill_backend="triton", language_model_only=True)
    convs = [[{"role": "user", "content": p}] for p in prompts]
    kw = {"chat_template_kwargs": {"enable_thinking": False}}
    outs = llm.chat(convs, SamplingParams(temperature=0.0, max_tokens=96), **kw)
    texts = [o.outputs[0].text.strip() for o in outs]
    verdicts = [parse_judge_verdict(t.splitlines()[-1] if t else "") for t in texts]
    retry = [i for i, v in enumerate(verdicts) if v is None]
    if retry:
        outs2 = llm.chat([convs[i] for i in retry], SamplingParams(temperature=0.0, max_tokens=192), **kw)
        for i, o in zip(retry, outs2):
            texts[i] = o.outputs[0].text.strip()
            verdicts[i] = parse_judge_verdict(texts[i].splitlines()[-1] if texts[i] else "")
    return texts, verdicts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DEFAULT_JUDGE)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    a = ap.parse_args()
    reqs = [json.loads(l) for l in open(a.requests)]
    texts, verdicts = judge([r["prompt"] for r in reqs], a.model, a.gpu_mem)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r, t, v in zip(reqs, texts, verdicts):
            f.write(json.dumps({"id": r["id"], "verdict": v, "judge_output": t, "judge_model": a.model}) + "\n")
    n_bad = sum(v is None for v in verdicts)
    print(f"judged {len(reqs)}; unparsable verdicts: {n_bad}; accuracy among parsed: "
          f"{sum(v == 1 for v in verdicts) / max(1, len(reqs) - n_bad):.3f}")


if __name__ == "__main__":
    main()
