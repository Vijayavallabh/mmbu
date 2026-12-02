"""Paraphrase bank for training question templates (MMBU_PLAN.md WS3; Env A + vLLM, 1 GPU).

Generator: Qwen/Qwen3.5-35B-A3B-FP8 (Apache-2.0; the compliance rules allow Qwen models for training text).
Every candidate is linted before it enters data_engine/tasks/stems_paraphrased.json:
- exactly the placeholders of the source template ({opt}, {sub}, {region}, {target}, {objects}, {fields}, ...)
- one sentence, 4-30 words, no disease/malignancy terms, no acronyms, no grader-directed strings
- de-duplicated (normalized) and never identical to a source template
The held-out MSV question bank is written separately and must not overlap this bank (checked when it is built).

  source envs/train/env.sh && CUDA_VISIBLE_DEVICES=<gpu> uv run --project envs/train --no-sync \
      python -m data_engine.tasks.paraphrase --per-template 12
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from data_engine.guard import has_grader_directed_text
from data_engine.registry.qa import MALIGNANCY
from data_engine.tasks import templates as T
from eval import vllm_env  # noqa: F401  (vLLM usage statistics off; before vLLM is imported)

OUT = Path(__file__).resolve().parent / "stems_paraphrased.json"
MODEL = "Qwen/Qwen3.5-35B-A3B-FP8"
BANKS = ["CLASSIFICATION_STEMS", "GROUNDED_STEMS", "DETECTION_STEMS", "COUNTING_STEMS", "METADATA_INTRO"]
PLACEHOLDER = re.compile(r"\{[a-z_]+\}")
PROMPT = """Rewrite the question template below in {n} different ways for a biomedical image question-answering dataset.
Rules:
- Keep every placeholder in curly braces exactly as written ({placeholders}); do not add new placeholders.
- Keep the meaning: the reader must answer the same thing about the image.
- One sentence each, plain clinical-research English, no names of diseases, no abbreviations or acronyms.
- Do not mention answer options, labels, graders or scoring.
- Vary sentence structure and vocabulary; avoid starting every line the same way.
Output only the {n} rewrites, one per line, without numbering.

Template: {template}"""


def lint(candidate: str, source: str) -> str | None:
    c = re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", candidate).strip().strip('"').strip()
    if not c or c == source:
        return None
    if sorted(PLACEHOLDER.findall(c)) != sorted(PLACEHOLDER.findall(source)):
        return None
    words = re.findall(r"[A-Za-z]+", PLACEHOLDER.sub("", c))
    if not 4 <= len(c.split()) <= 30 or c.count("?") + c.count(".") > 1 + c.count("{"):
        return None
    if {w.lower() for w in words} & MALIGNANCY or any(len(w) >= 2 and w.isupper() for w in words):
        return None
    if has_grader_directed_text(c) or re.search(r"\b(option|options|label|grader|score)\b", c, re.I):
        return None
    if not c.endswith(("?", ".")):
        c += "?" if source.endswith("?") else "."
    return c


def norm(s: str) -> str:
    return re.sub(r"[^a-z{}]+", " ", s.lower()).strip()


def build(per_template: int, model: str = MODEL) -> dict:
    from vllm import LLM, SamplingParams

    from data_engine.guard import assert_allowed_hf_repo
    assert_allowed_hf_repo(model, purpose="train")
    llm = LLM(model=model, max_model_len=4096, gpu_memory_utilization=0.85, gdn_prefill_backend="triton",
              language_model_only=True)
    jobs = [(bank, src) for bank in BANKS for src in getattr(T, bank)]
    convs = [[{"role": "user", "content": PROMPT.format(n=per_template, template=src,
                                                        placeholders=", ".join(PLACEHOLDER.findall(src)) or "none")}]
             for _, src in jobs]
    params = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=1200, n=1, seed=0)
    outs = llm.chat(convs, params, chat_template_kwargs={"enable_thinking": False})
    bank_out: dict[str, list[str]] = {b: [] for b in BANKS}
    seen = {norm(s) for b in BANKS for s in getattr(T, b)}
    stats = {"candidates": 0, "kept": 0}
    for (bank, src), o in zip(jobs, outs):
        for line in o.outputs[0].text.splitlines():
            stats["candidates"] += 1
            c = lint(line, src)
            if c and norm(c) not in seen:
                seen.add(norm(c))
                bank_out[bank].append(c)
                stats["kept"] += 1
    return {"generator": model, "license": "Apache-2.0 (Qwen3.5)", "per_template_requested": per_template,
            "stats": stats, "banks": bank_out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-template", type=int, default=12)
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    res = build(a.per_template, a.model)
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(res["stats"]), {b: len(v) for b, v in res["banks"].items()})


if __name__ == "__main__":
    main()
