"""Pass-2 metadata evaluation on MSV metadata items (image only, snake_case fields; MMBU score C).

  # generate (Env A, one GPU)
  uv run --project envs/train --no-sync python -m eval.metadata_eval run --model <export> \
      --items /home/prachh/work/mmbu/msv/v1cu/metadata_items_f2.jsonl --out preds_meta.jsonl
  # score (any env)
  uv run python -m eval.metadata_eval score --items .../metadata_items_f2.jsonl --preds preds_meta.jsonl

Item files go through eval.msv.resolve: an MSV set is read only as its filtered file (<stem>_f2.jsonl) and refused
without one (docs/compliance.md section 1); score counts the filtered file's items only. An item file without MSV
provenance is refused unless --non-selection compat|smoke is given (score then records it).

The prompt is the item's question plus a JSON answer instruction (the official Pass-2 schema is unknown; the SFT data
used several JSON containers). Scoring per field is the deterministic matcher official_score.meta_field_credit:
taxonomy synonyms for modality / submodality, set semantics for multi-valued medical_domain (Jaccard credit),
normalised match otherwise, and a documented narrower value of the gold value also matches, a broader one never (the
organizers' ruling of 2026-12-04, eval.harness_replica.meta_narrower; the RL reward train.rewards keeps exact
matching). Reports mean field credit, all-fields-correct rate, per-field accuracy and parse rate.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from eval import vllm_env  # noqa: F401  (vLLM usage statistics off; before vLLM is imported)
from eval.msv import add_non_selection_arg, read_items

INSTRUCTION = ('\n\nRespond with a single JSON object whose keys are exactly the requested fields (snake_case) and whose '
               'values are concise strings. Output only the JSON object.')
# the SFT-era container (fields plus a "rationale" key), for diagnosing prompt-format sensitivity
RATIONALE_INSTRUCTION = '\n\nRespond with a single JSON object containing exactly these keys: {keys}, "rationale". Output only the JSON object.'
# The official Pass-2 prompt (MMBU challenge brief, public copy of 2026-10-07, "Pass 2 Prompt"), verbatim except for the
# field list, which names the example's annotated fields in plain words ("body part", "medical domain").
OFFICIAL_PASS2 = ("Look at the image provided and identify the following metadata: {fields}. Predict each field from visual "
                  "evidence in the image only. If a field genuinely cannot be determined, return ‘unknown‘. Also give a "
                  "short **perception rationale** describing the visible evidence supporting your metadata predictions. Keep "
                  "this concise and focused on observable image properties. Return machine-readable JSON only: "
                  "{{ \"predicted_metadata\": {{ \"<field>\": \"...\" }}, \"perception_rationale\": \"...\" }} The keys inside "
                  "predicted_metadata must correspond exactly to the requested metadata fields named below. Do not include "
                  "additional text outside this JSON structure. Requested metadata fields for this example: {fields}")


def official_fields(gt: dict) -> str:
    return ", ".join(k.replace("_", " ") for k in gt)


def fields_for(gt: dict) -> dict:
    from train.prepare_rl import _field_variants
    return {k: _field_variants(k, v) for k, v in gt.items()}


def parse_obj(text: str, strict: bool = True) -> dict | None:
    """The reply as one JSON object (strict: nothing else allowed, as in the harness parser); lenient strips code fences
    and surrounding text (diagnostic only)."""
    import re
    t = (text or "").strip()
    if not strict:
        t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
        m = re.search(r"\{.*\}", t, re.DOTALL)
        t = m.group(0) if m else t
    try:
        obj = json.loads(t)
    except (json.JSONDecodeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def score_one(raw: str, gt: dict, narrower: bool = True) -> dict:
    """Field credit of one reply (official_score.meta_field_credit per field: documented narrower values match, broader
    never; narrower=False is the exact rule used before the organizers' ruling of 2026-12-04)."""
    from eval.harness_replica.official_score import meta_field_credit
    from eval.harness_replica.parsers import strip_think
    from train.rewards import norm
    text = strip_think(raw or "")
    obj = parse_obj(text)
    fields = fields_for(gt)
    if obj is None:
        return {"parsed": False, "lenient_parsed": parse_obj(text, strict=False) is not None, "credit": 0.0,
                "all_correct": False, "per_field": {f: 0.0 for f in fields}}
    if isinstance(obj.get("predicted_metadata"), dict):     # official Pass-2 schema
        obj = obj["predicted_metadata"]
    keys = {norm(k).replace(" ", "_"): v for k, v in obj.items()}
    per = {f: meta_field_credit(f, keys.get(f), variants, narrower) for f, variants in fields.items()}
    credit = sum(per.values()) / len(per) if per else 0.0
    return {"parsed": True, "lenient_parsed": True, "credit": credit, "all_correct": all(x >= 0.999 for x in per.values()),
            "per_field": per}


def score(items_path: Path, preds_path: Path, non_selection: str | None = None) -> dict:
    items = {r["id"]: r for r in read_items(items_path, non_selection=non_selection)}
    preds = {json.loads(l)["id"]: json.loads(l) for l in open(preds_path)}
    n = parsed = lenient = allc = 0
    credit = 0.0
    per_field, per_field_n = defaultdict(float), defaultdict(int)
    for i, it in items.items():
        p = preds.get(i)
        res = score_one(p["raw"] if p else "", it["metadata_gt"])
        n += 1
        parsed += res["parsed"]
        lenient += res["lenient_parsed"]
        allc += res["all_correct"]
        credit += res["credit"]
        for f, v in res["per_field"].items():
            per_field[f] += v
            per_field_n[f] += 1
    rep = {"n": n, "parse_rate": parsed / max(1, n), "lenient_parse_rate": lenient / max(1, n),
           "mean_field_credit": credit / max(1, n),
           "all_fields_correct": allc / max(1, n),
           "per_field": {f: round(per_field[f] / per_field_n[f], 4) for f in sorted(per_field)}}
    if non_selection:
        rep["non_selection"] = non_selection                 # a compat or smoke score: never used for selection
    return rep


def run(model: str, items_path: Path, out: Path, max_tokens: int = 512, gpu_mem: float = 0.85,
        instruction: str = "fields", non_selection: str | None = None) -> int:
    rows = read_items(items_path, non_selection=non_selection)  # filtered MSV files only, before vLLM loads
    from PIL import Image
    from vllm import LLM, SamplingParams

    from data_engine.guard import assert_not_quarantined
    from eval.gpu_mem import fit_gpu_mem
    from eval.harness_replica.images import pad_to_512, to_rgb_like_qwen_vl_utils
    gpu_mem = fit_gpu_mem(gpu_mem)
    try:
        llm = LLM(model=model, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=gpu_mem,
                  limit_mm_per_prompt={"image": 1}, gdn_prefill_backend="triton")
    except TypeError:
        llm = LLM(model=model, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=gpu_mem,
                  limit_mm_per_prompt={"image": 1})
    convs = []
    for r in rows:
        assert_not_quarantined(r["image"])
        img = to_rgb_like_qwen_vl_utils(pad_to_512(Image.open(r["image"])))
        if instruction == "official":
            text = OFFICIAL_PASS2.format(fields=official_fields(r["metadata_gt"]))
        elif instruction == "rationale":
            keys = ", ".join(f'"{k}"' for k in r["metadata_gt"])
            text = r["question"] + RATIONALE_INSTRUCTION.format(keys=keys)
        else:
            text = r["question"] + INSTRUCTION
        convs.append([{"role": "user", "content": [{"type": "image_pil", "image_pil": img},
                                                   {"type": "text", "text": text}]}])
    outs = llm.chat(convs, SamplingParams(temperature=0.0, max_tokens=max_tokens))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r, o in zip(rows, outs):
            c = o.outputs[0]
            f.write(json.dumps({"id": r["id"], "raw": c.text, "truncated": c.finish_reason == "length"}) + "\n")
    return len(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--items", required=True, type=Path)
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--instruction", choices=["fields", "rationale", "official"], default="fields")
    add_non_selection_arg(r)
    s = sub.add_parser("score")
    s.add_argument("--items", required=True, type=Path)
    s.add_argument("--preds", required=True, type=Path)
    add_non_selection_arg(s)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        print(run(a.model, a.items, a.out, instruction=a.instruction, non_selection=a.non_selection), "predictions")
    else:
        print(json.dumps(score(a.items, a.preds, a.non_selection), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
