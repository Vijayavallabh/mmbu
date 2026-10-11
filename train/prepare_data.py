"""Assemble an SFT dataset from shard directories (feat-018/019).

  uv run python -m train.prepare_data --shards /home/prachh/work/mmbu/shards/{a,b,...} --out train.jsonl \
      [--exclude-risk nc_hidden_only confirmed_source] [--max-per-dataset N] [--seed 0]

Keeps only the fields ms-swift trains on ({"messages", "images"}) so provenance keys never reach Arrow schema
inference; writes a sidecar <out>.meta.jsonl (same order) with dataset_id / task / container / risk for
analysis. `--exclude-risk` builds the clean mixture as a filter (docs/compliance.md section 4).
Every shard directory must carry a manifest whose reference_sets cover all required decontamination sets
(data_engine.build_shards.required_reference_sets); shards built with --allow-partial-refs are refused.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path


def check_decontaminated(dirs: list[Path]) -> None:
    from data_engine.build_shards import required_reference_sets
    need = required_reference_sets()
    for d in dirs:
        mf = d / "manifest.json"
        have = set(json.loads(mf.read_text()).get("reference_sets") or []) if mf.exists() else set()
        if not need <= have:
            raise SystemExit(f"{d}: shards not deduplicated against {sorted(need - have)} (docs/compliance.md section 4)")


def iter_shards(dirs: list[Path]):
    for d in dirs:
        for p in sorted(d.glob("part-*.jsonl")):
            with open(p) as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)


def prepare(dirs: list[Path], out: Path, exclude_risk: set[str] = frozenset(), max_per_dataset: int | None = None,
            seed: int = 0, allow_partial_refs: bool = False) -> Counter:
    if not allow_partial_refs:
        check_decontaminated(dirs)
    rows = [r for r in iter_shards(dirs) if r.get("mmbu_source_risk") not in exclude_risk]
    rng = random.Random(seed)
    if max_per_dataset:
        by = {}
        for r in rows:
            by.setdefault(r["dataset_id"], []).append(r)
        rows = []
        for ds in sorted(by):
            rng.shuffle(by[ds])
            rows += by[ds][:max_per_dataset]
    rng.shuffle(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    with open(out, "w") as f, open(out.with_suffix(".meta.jsonl"), "w") as m:
        for r in rows:
            for p in r["images"]:
                if not Path(p).exists():
                    raise FileNotFoundError(p)
            f.write(json.dumps({"messages": r["messages"], "images": r["images"]}, ensure_ascii=False) + "\n")
            m.write(json.dumps({k: r.get(k) for k in ("sample_id", "dataset_id", "task", "container", "thinking_branch",
                                                       "mmbu_source_risk", "context_level")}) + "\n")
            stats[r["task"]] += 1
            stats["_rows"] += 1
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude-risk", nargs="*", default=[])
    ap.add_argument("--max-per-dataset", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-partial-refs", action="store_true", help="pipeline tests only: never for a real training run")
    a = ap.parse_args(argv)
    stats = prepare([Path(d) for d in a.shards], Path(a.out), set(a.exclude_risk), a.max_per_dataset, a.seed,
                    a.allow_partial_refs)
    print(json.dumps(dict(stats)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
