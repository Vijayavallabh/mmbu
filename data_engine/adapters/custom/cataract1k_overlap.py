"""Cataract-1K overlap check: the two entries of the release (cataract1k_seg, cataract1k_phase) against each other in their
one case namespace, and against the other cataract and ophthalmic-microscope entries (adapter_args.overlap_check of both).

  uv run python -m data_engine.adapters.custom.cataract1k_overlap --out <report.json> --cache-dir <dir> [--workers 4]

Images: the records of both entries as data_engine.adapters.core.iter_dataset yields them (the compact cache when it is
current, else the adapter on the raw files: the placed segmentation PNGs, and the phase frames the adapter decoded and kept
after its content filter), and the images of the SIBLINGS' compact caches. Each image is reduced to its 1023-bit long hash
(longhash_groups.long_hashes: data_engine.decontam.hashing.long_hash of the image as render.load_image shows it, cached per
key with the file's size and mtime under --cache-dir), and every pair at normalized Hamming distance <= LONG_T
(data_engine.decontam.index, the dedup cutoff) is listed:
  1. Cataract-1K against itself, both entries together. A pair between frames of DIFFERENT cases (seg-seg, phase-phase or
     phase-seg) fails the check whatever sides its cases are on: both entries hash their case ids under one holdout
     namespace (cataract1k), so such a pair means one surgery under two case ids, which the case grouping cannot keep on
     one side. Pairs whose two records sit on different sides (train / holdout) are listed again under 'straddling'.
     Same-case pairs are expected (phase frames 1-10 s apart; 27 segmentation videos are phase videos, so their frames
     recur among the phase frames) and are only counted.
  2. Every Cataract-1K frame against every sibling image: any pair fails the check.
The report (JSON) holds the counts, every failing pair, the nearest other-case and sibling distances and 'ok'. Exit 1 when
a pair fails, 0 otherwise. Only hashes are computed: nothing is rendered or shown, and nothing is written but the report
and the hash caches.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from data_engine.adapters.custom.longhash_groups import long_hashes
from data_engine.decontam.index import LONG_T

ENTRIES = ("cataract1k_seg", "cataract1k_phase")
SIBLINGS = ("insegcat_1", "insegcat_2_cadis", "cataracts_tool", "cataracts_step", "sics155_phase",
            "migs_goniotomy_phase", "migs_goniotomy_anatomy", "migs_goniotomy_instrument")
BLOCK = 1024


def _signs(bits: list[np.ndarray]) -> np.ndarray:
    return np.where(np.stack(bits), 1.0, -1.0).astype(np.float32)          # +-1 sums stay exact in float32


def _blocks(sa: np.ndarray, sb: np.ndarray, block: int = BLOCK):
    """(first row, normalized Hamming distances of sa[rows] to every row of sb), block by block."""
    n_bits = sa.shape[1]
    for i0 in range(0, len(sa), block):
        yield i0, (n_bits - sa[i0:i0 + block] @ sb.T) / (2 * n_bits)


def _stats(x: np.ndarray) -> dict:
    x = x[x < 1.0]
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "min": round(float(x.min()), 4), "p01": round(float(np.percentile(x, 1)), 4),
            "median": round(float(np.median(x)), 4)}


def _kind(entry: str) -> str:
    return entry.rsplit("_", 1)[-1]                                         # cataract1k_seg -> seg


def evaluate(frames: dict[str, dict], bits: dict[str, np.ndarray], siblings: dict[str, dict[str, np.ndarray]],
             max_dist: float = LONG_T) -> dict:
    """frames: {key: {'entry', 'case', 'split'}} for every Cataract-1K record; bits: {key: bool[1023]} for them;
    siblings: {sibling entry id: {key: bool[1023]}}. Pure function of its inputs (the tests feed synthetic hashes)."""
    if not 0.0 < max_dist <= LONG_T:
        raise ValueError(f"max_dist {max_dist} must lie in (0, {LONG_T}]")
    keys = sorted(frames)
    s = _signs([bits[k] for k in keys])
    case = np.array([frames[k]["case"] for k in keys])
    kind = [_kind(frames[k]["entry"]) for k in keys]
    same_case, other = Counter(), []
    nearest = np.ones(len(keys), np.float32)
    for i0, d in _blocks(s, s):
        rows = np.arange(i0, i0 + len(d))
        nearest[rows] = np.where(case[rows][:, None] != case[None, :], d, 1.0).min(axis=1)
        for i, j in zip(*np.nonzero(d <= max_dist)):
            a, b = i0 + int(i), int(j)
            if a >= b:
                continue
            pair = "-".join(sorted((kind[a], kind[b])))
            if case[a] == case[b]:
                same_case[pair] += 1
                continue
            fa, fb = frames[keys[a]], frames[keys[b]]
            other.append({"pair": pair, "a": keys[a], "b": keys[b], "distance": round(float(d[i, j]), 4),
                          "cases": [fa["case"], fb["case"]], "splits": [fa["split"], fb["split"]]})
    by_entry = {e: np.array([nearest[i] for i, k in enumerate(keys) if frames[k]["entry"] == e])
                for e in sorted({f["entry"] for f in frames.values()})}
    report = {"long_t": max_dist, "frames": dict(Counter(f["entry"] for f in frames.values())),
              "holdout_cases": sorted({f["case"] for f in frames.values() if f["split"] == "holdout"}),
              "same_case_pairs": dict(sorted(same_case.items())),
              "other_case_pairs": sorted(other, key=lambda p: p["distance"]),
              "straddling": [p for p in sorted(other, key=lambda p: p["distance"]) if p["splits"][0] != p["splits"][1]],
              "nearest_other_case_distance": {e: _stats(v) for e, v in by_entry.items()},
              "siblings": {}}
    for sib, sbits in sorted(siblings.items()):
        k2 = sorted(sbits)
        if not k2:
            report["siblings"][sib] = {"images": 0, "pairs_within_long_t": 0, "pairs": []}
            continue
        s2 = _signs([sbits[k] for k in k2])
        pairs, best = [], {}
        for i0, d in _blocks(s, s2):
            mins = d.min(axis=1)
            for r, v in enumerate(mins):
                e = _kind(frames[keys[i0 + r]]["entry"])
                best[e] = min(best.get(e, 1.0), float(v))
            for i, j in zip(*np.nonzero(d <= max_dist)):
                pairs.append({"a": keys[i0 + int(i)], "b": k2[int(j)], "distance": round(float(d[i, j]), 4)})
        report["siblings"][sib] = {"images": len(k2), "min_distance": {e: round(v, 4) for e, v in sorted(best.items())},
                                   "pairs_within_long_t": len(pairs),
                                   "pairs": sorted(pairs, key=lambda p: p["distance"])[:50]}
    report["ok"] = not report["other_case_pairs"] and not any(v["pairs_within_long_t"]
                                                               for v in report["siblings"].values())
    return report


def _records(eid: str, entries: dict) -> list[dict]:
    from data_engine.adapters.core import iter_dataset
    from data_engine.download import raw_dir
    entry = entries[eid]
    stats = Counter()
    recs = list(iter_dataset(entry, raw_dir(entry), None, stats))
    if not recs:
        raise SystemExit(f"{eid}: no records (raw files and compact cache both missing?)")
    return recs


def main(argv=None) -> int:
    from data_engine.adapters.core import compact_root
    from data_engine.registry.ledger import load_entries
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="report JSON")
    ap.add_argument("--cache-dir", required=True, help="long-hash caches (one JSON per entry)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--siblings", nargs="*", default=list(SIBLINGS))
    a = ap.parse_args(argv)
    cache = Path(a.cache_dir)
    entries = load_entries()
    frames, bits = {}, {}
    for eid in ENTRIES:
        recs = _records(eid, entries)
        paths = {f"{eid}|{r['relpath']}": Path(r["image"]) for r in recs}
        if len(paths) != len(recs):
            raise SystemExit(f"{eid}: repeated relpaths")
        bits.update(long_hashes(paths, cache / f"lh_{eid}.json", workers=a.workers))
        for r in recs:
            frames[f"{eid}|{r['relpath']}"] = {"entry": eid, "case": r["group"], "split": r["split"]}
    siblings = {}
    for sib in a.siblings:
        root = compact_root() / sib
        paths = {f"{sib}|{r['image']}": root / r["image"]
                 for r in map(json.loads, (root / "records.jsonl").read_text().splitlines())}
        siblings[sib] = long_hashes(paths, cache / f"lh_{sib}.json", workers=a.workers)
    report = evaluate(frames, bits, siblings)
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({"ok": report["ok"], "frames": report["frames"], "holdout_cases": report["holdout_cases"],
                      "same_case_pairs": report["same_case_pairs"], "other_case_pairs": len(report["other_case_pairs"]),
                      "straddling": len(report["straddling"]),
                      "nearest_other_case_distance": report["nearest_other_case_distance"],
                      "siblings": {k: {x: v[x] for x in ("images", "min_distance", "pairs_within_long_t") if x in v}
                                   for k, v in report["siblings"].items()}}, indent=1))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
