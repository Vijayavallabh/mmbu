"""GRPO prompts from rendered shard samples (feat-022).

  uv run python -m train.prepare_rl --shards <dir> [...] --out rl.jsonl [--max-per-dataset N]

Each row: {"messages": [system?, user], "images": [...], "gold": "<json>"}; gold is derived from the sample's own
target (the assistant turn we trained on) plus the registry's label variants (target, native, renderings, synonyms)
and the taxonomy synonyms for metadata fields. Pass-rate filtering (keep 1/8..6/8 under the SFT model) happens
in a later step once rollouts exist.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import yaml

from data_engine.registry.ledger import load_entries
from eval.harness_replica.parsers import parse_boxes, parse_int
from train.prepare_data import check_decontaminated, iter_shards
from train.rewards import extract_answer

TAXONOMY = yaml.safe_load((Path(__file__).resolve().parents[1] / "data_engine/registry/taxonomy.yaml").read_text())


def _variants(entry: dict | None, label: str) -> list[str]:
    if entry:
        for lab in entry["labels"]:
            if label in (lab["target"], lab["native"]):
                return sorted({lab["target"], lab["native"], *(lab.get("renderings") or []), *(lab.get("synonyms") or [])})
    return [label]


def _field_variants(field: str, value: str) -> list[str]:
    if field == "modality" and value in TAXONOMY["modalities"]:
        return [value] + TAXONOMY["modalities"][value].get("synonyms", [])
    if field == "submodality" and value in TAXONOMY["submodalities"]:
        return [value] + TAXONOMY["submodalities"][value].get("synonyms", [])
    return [v.strip() for v in str(value).split(",")] if field == "medical_domain" else [value]


def _is_label(entry: dict, text: str) -> bool:
    return any(text in (lab["target"], lab["native"], *(lab.get("renderings") or []), *(lab.get("synonyms") or []))
               for lab in entry["labels"])


def mask_label(ans: str, entry: dict | None) -> str | None:
    """The one label a mask-grounded sample answers, or None for a label set: shards rendered before the organizer
    reply of 2026-12-04 (a mask-grounded item is judged as a single label) outlined every class of a record in 60% of
    its samples and answered the list (a JSON list in JSON containers, 'a, b' otherwise). Without a registry entry a
    comma-joined answer cannot be told from a label that holds a comma, and is taken as one label."""
    a = ans.strip()
    if a.startswith("["):
        try:
            items = json.loads(a.replace("'", '"'))
        except (json.JSONDecodeError, ValueError):
            items = None
        if isinstance(items, list):
            return str(items[0]).strip() if len(items) == 1 else None
    if entry is not None and "," in a and not _is_label(entry, a):
        return None
    return a


def gold_for(sample: dict, entry: dict | None) -> dict | None:
    """The reward spec of a rendered sample, or None when it has none: an unparsable target, or a label-set answer of a
    mask-grounded sample (mask_label; such a sample is never an RL prompt)."""
    task, container = sample["task"], sample["container"]
    ans, obj = extract_answer(sample["messages"][-1]["content"], container)
    if ans is None:
        return None
    g = {"task": task, "container": container}
    if task in ("ungrounded_classification", "grounded_box"):
        g["accepted"] = [_variants(entry, ans.strip())]
    elif task == "grounded_mask":                     # one label, as box rows (organizer reply 2026-12-04)
        label = mask_label(ans, entry)
        if label is None:
            return None
        g["accepted"] = [_variants(entry, label)]
    elif task == "detection":
        g["gt_boxes"], g["k"] = [list(b) for b in parse_boxes(ans)], 10
    elif task == "counting":
        g["count"] = parse_int(ans)
    elif task == "metadata":
        snake = {k.strip().lower().replace(" ", "_"): v for k, v in (obj or {}).items()}   # official keys: "body part"
        g["fields"] = {k: _field_variants(k, v) for k, v in snake.items() if k not in ("rationale", "perception_rationale")}
    return g


def prepare(dirs: list[Path], out: Path, max_per_dataset: int | None = None, seed: int = 0,
            allow_partial_refs: bool = False) -> int:
    if not allow_partial_refs:
        check_decontaminated(dirs)        # every RL prompt image is deduplicated like SFT data (compliance section 4)
    entries = load_entries()
    rows = list(iter_shards(dirs))
    random.Random(seed).shuffle(rows)
    per_ds, n, label_sets = {}, 0, 0
    with open(out, "w") as f:
        for r in rows:
            if max_per_dataset and per_ds.get(r["dataset_id"], 0) >= max_per_dataset:
                continue
            gold = gold_for(r, entries.get(r["dataset_id"]))
            if gold is None:
                if r["task"] == "grounded_mask" and (a := extract_answer(r["messages"][-1]["content"],
                                                                        r["container"])[0]) is not None:
                    label_sets += mask_label(a, entries.get(r["dataset_id"])) is None
                continue
            f.write(json.dumps({"messages": r["messages"][:-1], "images": r["images"], "gold": json.dumps(gold)}) + "\n")
            per_ds[r["dataset_id"]] = per_ds.get(r["dataset_id"], 0) + 1
            n += 1
    if label_sets:
        print(f"train.prepare_rl: skipped {label_sets} mask-grounded samples whose answer is a label set (rendered before "
              "the organizer reply of 2026-12-04: one label per mask item); re-render those shards", file=sys.stderr)
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-per-dataset", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-partial-refs", action="store_true", help="pipeline tests only: never for a real RL run")
    a = ap.parse_args(argv)
    print(prepare([Path(d) for d in a.shards], Path(a.out), a.max_per_dataset, a.seed, a.allow_partial_refs), "rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
