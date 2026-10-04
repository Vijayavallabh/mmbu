"""Check a registry entry's adapter against the downloaded data (feat-014).

  uv run python -m data_engine.adapters.check <entry_id> [--sheet] [--limit N]

Prints records per split, per class (per task), unknown labels, classes with no records, skipped official-test
items and other adapter stats; with --sheet renders a contact sheet of rendered samples (one per task kind) to
/home/prachh/work/mmbu/scratch/qa/<entry_id>/sheet.png for visual review. Exit 1 on unknown labels, on no
records, or on records from an official test split.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from data_engine.adapters.core import iter_dataset
from data_engine.build_shards import class_key, eligible
from data_engine.download import raw_dir
from data_engine.registry.ledger import load_entries

QA = Path("/home/prachh/work/mmbu/scratch/qa")


def check(entry: dict, limit: int | None = None) -> tuple[dict, list[dict]]:
    stats = Counter()
    recs = []
    for r in iter_dataset(entry, raw_dir(entry), None, stats):
        recs.append(r)
        if limit and len(recs) >= limit:
            break
    natives = {lab["native"] for lab in entry["labels"]}
    seen = Counter(l for r in recs for k in ("labels", "box_labels", "mask_labels") for l in set(r.get(k) or []))
    per_task = {}
    for t in entry["tasks"]:
        kind = t["type"]
        el = [r for r in recs if eligible(r, kind)]
        per_task[kind] = {"eligible": len(el), "classes": dict(Counter(class_key(r, kind) for r in el).most_common(12))}
    report = {"entry": entry["id"], "records": len(recs), "splits": dict(Counter(r["split"] for r in recs)),
              "official_splits": dict(Counter(r["official_split"] for r in recs)),
              "classes_missing": sorted(natives - set(seen)), "per_task": per_task,
              "adapter_stats": {k: v for k, v in stats.items() if not k.startswith("split:")}}
    return report, recs


def sheet(entry: dict, recs: list[dict]) -> Path | None:
    from data_engine.contact_sheet import make_sheet
    from data_engine.harness_view import ViewConfig
    from data_engine.render import render
    rng = random.Random(0)
    cfg = ViewConfig(native_prob=0.0, pad_prob=0.0, pre_resize_prob=0.0, jpeg_prob=0.0)
    out = QA / entry["id"]
    samples = []
    for t in entry["tasks"]:
        el = [r for r in recs if r["split"] == "train" and eligible(r, t["type"])]
        for r in rng.sample(el, min(3, len(el))):
            try:
                samples.append(render(entry, r, t["type"], rng, out / "img", cfg,
                                      {k: t[k] for k in ("objects", "singular") if k in t} or None))
            except Exception as e:          # rendering problems are reported, not fatal here
                print(f"render failed for {r['relpath']} ({t['type']}): {type(e).__name__}: {e}")
    return make_sheet(samples, out / "sheet.png", cols=3) if samples else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("entry")
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    entry = load_entries()[a.entry]
    report, recs = check(entry, a.limit)
    if a.sheet and recs:
        report["sheet"] = str(sheet(entry, recs))
    print(json.dumps(report, indent=1))
    bad = report["records"] == 0 or any(k.startswith("unknown_label") for k in report["adapter_stats"]) \
        or report["official_splits"].get("test")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
