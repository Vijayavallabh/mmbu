"""Stage the reference set tang2019_test (docs/compliance.md section 4, user approval 2026-12-06) without registering it.

  uv run python -m data_engine.decontam.stage_tang2019_test build     # received tiles -> STAGING/tang2019_test.{npz,json}
  uv run python -m data_engine.decontam.stage_tang2019_test check     # the staged npz (+ a re-hash while tiles exist)
  uv run python -m data_engine.decontam.stage_tang2019_test overlap   # Tang and Wong caches vs the staged set
  uv run python -m data_engine.decontam.stage_tang2019_test left      # what build_shards keeps (installed set only)
  uv run python -m data_engine.decontam.stage_tang2019_test sample    # a sample of every compact cache vs the staged set
  uv run python -m data_engine.decontam.stage_tang2019_test entry     # print the TEST_SPLIT_SETS entry

As for corn_pro_test (data_engine/decontam/stage_corn_pro_test.py; the shared steps live in data_engine/decontam/staging.py):
build_shards and build_msv refuse to start while a set registered in build_reference_hashes.TEST_SPLIT_SETS has no .npz
in reference_hashes/, so the set is built from the explicit SPEC (data_engine.fetch_lists.tang2019_test_reference.SPEC,
the exact TEST_SPLIT_SETS entry) into STAGING by build_reference_hashes.build_test_split_spec: hash_files with every
reference variant (raw, depad, nooverlay / depad_nooverlay when overlay-coloured pixels are found, and the 7 dihedral
transforms of each base) and opaque ids keyed by the tile's path below the reference-only folder, which is its member
name. Install order: STAGING/tang2019_test.npz into reference_hashes/ first, then the entry.

The tiles come from data_engine.fetch_lists.tang2019_test_reference (the 10,873 official hold-out tiles of Tang 2019's 10
Phase III hold-out WSIs, images only, range-read from the approved Tiles.zip into REF_DIR). The expected names are the
tiles on disk when the whole registered set is there (count and name digest equal the registry's
adapter_args.reference_test_set), else the central directory listing of the receiver (names only, no member data). The
tiles are deleted by hand (literal paths) once `check` passes; the receiver's --confirm-deleted records that none is left,
and `check` run again afterwards copies that record into the summary. Each tile's reference group is its hold-out WSI, so
a hit is attributed to a WSI (counts only; the registry's needs_human (3) names hold-out WSI NA4133_2_AB, Tang case 25, a
weaker candidate for Wong slide NA42).

overlap applies build_shards' decision rule exactly (staging.score: Deduper over the staged index, per-row
SET_MATCH_RULES with the dihedral rows, the near-exact rule and the candidate-side de-padded hash; whole-group drops, a
group being a whole WSI) to the compact-cache records of tang2019_amyloid_plaques and wong2022_amyloid_consensus, the
registry's only brain light-microscopy entries (same lab, brain bank and stain): a hit is a copy of a Tang hold-out tile
or a false positive of the rule (its best distance tells copies from look-alikes). Counts only (docs/compliance.md
section 4: hit statistics are logged only as counts), printed and written to OVERLAP_LOG, with each candidate's nearest
long-hash distance to the set. left runs build_shards' own record path on both entries without rendering (the
training_hold refusal, split and official-split filter, apply_exclusions, Deduper.filter) with the INSTALLED
tang2019_test.npz as the only reference set (no other set is loaded). sample estimates what the install changes
elsewhere. check, overlap, left and sample merge their counts into STAGING/tang2019_test.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

from data_engine.decontam import build_reference_hashes as B
from data_engine.decontam import staging as G
from data_engine.decontam.index import Deduper, RefIndex, candidate_depad_rule, set_rule
from data_engine.fetch_lists import reference_only as R
from data_engine.fetch_lists import tang2019_test_reference as F

SET_NAME = F.SET_NAME
SPEC = F.SPEC
ENTRY_CODE = F.ENTRY_CODE
ENTRIES = (F.ENTRY, "wong2022_amyloid_consensus")      # the brain light-microscopy training entries (overlap, left)
STAGING = G.STAGING
OVERLAP_LOG = Path("/home/prachh/work/mmbu/logs/tang2019_test_overlap.json")
WORKERS = 4                              # shared node: at most 4 hashing processes


def digest(names: list[str]) -> str:
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def complete_on_disk(ref_dir: Path = F.REF_DIR, registered: dict | None = None) -> list[str] | None:
    """The tile names below ref_dir when they are exactly the registered set (count and name digest of
    adapter_args.reference_test_set), else None."""
    reg = F.registered_set() if registered is None else registered
    names = F.tiles_on_disk(ref_dir)
    return names if len(names) == int(reg["tiles"]) and digest(names) == reg["names_sha256"] else None


def expected_names(ref_dir: Path = F.REF_DIR, listing=None) -> list[str]:
    """The 10,873 hold-out tile names: the tiles on disk when the whole registered set is there, else the receiver's
    central directory listing (names only; the ledger gate and the registered digest are checked there)."""
    names = complete_on_disk(ref_dir)
    return names if names is not None else (listing or F.listing)()["tiles"]


def wsi_of(name: str) -> str:
    return F.HOLDOUT_TILE.match(name)["wsi"]


def expected_ids(names: list[str]) -> dict[str, str]:
    """{opaque id: hold-out WSI} of the tiles: hash_files keys a tile by its path below REF_DIR, its member name."""
    return {B._opaque(SET_NAME, n): wsi_of(n) for n in names}


def check_npz(npz: Path, names: list[str] | None = None) -> dict:
    """Hash-only checks of a staged tang2019_test npz (staging.check_npz): exactly the expected ids with every reference
    variant. Raises ValueError on the first failure."""
    return G.check_npz(npz, SET_NAME, expected_ids(expected_names() if names is None else names), label="wsi")


def rehash_check(npz: Path, ref_dir: Path = F.REF_DIR, names: list[str] | None = None, workers: int = 1) -> dict:
    """While the tiles are on disk: re-hash every tile and compare with its npz rows (staging.rehash_check)."""
    names = expected_names(ref_dir) if names is None else names
    return G.rehash_check(npz, SET_NAME, ref_dir, F.tiles_on_disk(ref_dir), names, noun="tiles", workers=workers)


def build(out_dir: Path = STAGING, workers: int = WORKERS, ref_dir: Path = F.REF_DIR, spec: tuple = SPEC) -> dict:
    """Hash the received tiles into out_dir/tang2019_test.npz (never the live reference_hashes/) and write the json
    summary beside it. Refuses unless the whole registered set is below ref_dir."""
    names = complete_on_disk(ref_dir)
    if names is None:
        raise SystemExit(f"{ref_dir}: not the registered {F.registered_set()['tiles']} hold-out tiles; receive them first "
                         "(data_engine.fetch_lists.tang2019_test_reference)")
    fetched = R.last_event(F.GROUP_DIR, F.MODULE, "reference_only_fetch")
    return G.build(SET_NAME, spec, expected_ids(names), out_dir, workers, label="wsi",
                   extra={"registry": [F.ENTRY], "tiles": len(names), "names_sha256": digest(names),
                          "tiles_per_wsi": dict(Counter(wsi_of(n) for n in names)),
                          "receiver_fetch": {k: (fetched or {}).get(k) for k in ("time", "tiles_listed", "tiles_on_disk",
                                                                                  "range_bytes", "names_sha256")}},
                   entry_code=ENTRY_CODE)


# ---- overlap -------------------------------------------------------------------------------------------------------
def score(index: RefIndex, records: list[dict], names: list[str], workers: int = WORKERS) -> dict:
    """build_shards' dedup on `records` with attribution to the hold-out WSIs (staging.score). Counts only."""
    return G.score(index, records, expected_ids(names), workers, label="wsi", noun="tiles")


def overlap(npz: Path = STAGING / f"{SET_NAME}.npz", out: Path | None = OVERLAP_LOG, workers: int = WORKERS,
            names: list[str] | None = None) -> dict:
    names = expected_names() if names is None else names
    index = RefIndex.load([npz])
    res = {"set": SET_NAME, "npz": str(npz), "npz_sha256": G.sha256_file(npz), "reference_rows": len(index),
           "rule": dict(zip(("long_t", "near_exact", "long_t_dihedral", "near_exact_dihedral"), set_rule(SET_NAME))),
           "candidate_depad_rule": candidate_depad_rule(), "caches": {}}
    for eid in ENTRIES:
        recs, how = G.cache_split_records(eid)
        res["caches"][eid] = {"records": 0 if recs is None else len(recs), "read": how}
        for split in sorted({r["split"] for r in recs or []}):
            res["caches"][eid][split] = score(index, [r for r in recs if r["split"] == split], names, workers)
    res["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def overlap_counts(res: dict) -> dict:
    """{'<entry> <split>': {records, image_hits, groups_dropped, records_dropped}} of an overlap result."""
    out = {}
    for eid, splits in res["caches"].items():
        out |= {f"{eid} {s}": v for s, v in splits.items() if isinstance(v, dict)}
        if splits.get("records") == 0:
            out[eid] = {"records": 0, "read": splits.get("read")}
    keep = ("records", "image_hits", "groups_dropped", "records_dropped", "read")
    return {k: {f: v[f] for f in keep if f in v} for k, v in out.items()}


# ---- what build_shards keeps ---------------------------------------------------------------------------------------
def training_left(eid: str, npz: Path = B.OUT_DIR / f"{SET_NAME}.npz", workers: int = WORKERS, entry: dict | None = None,
                  recs: list[dict] | None = None) -> dict:
    """build_shards.build_dataset's record path on one entry without rendering: its training_hold refusal (reported, not
    raised), the records with split 'train' and an official split in MixConfig.train_official_splits,
    build_shards.apply_exclusions, then Deduper.filter (with the entry's opt-in dedup.candidate_variants when it has them,
    as build_dataset) with this set's npz as the ONLY reference set (no other set, and never the dev set's hashes, is
    loaded). Kept and dropped counts only."""
    from data_engine.build_shards import MixConfig, apply_exclusions
    from data_engine.decontam.index import candidate_variants
    from data_engine.registry.ledger import load_entries
    if npz.name != f"{SET_NAME}.npz":
        raise SystemExit(f"left: {SET_NAME}.npz only, not {npz.name}")
    if not npz.exists():
        raise SystemExit(f"{npz}: not installed yet")
    entry = load_entries()[eid] if entry is None else entry
    how = "given"
    if recs is None:
        recs, how = G.cache_split_records(eid)
    allowed = set(MixConfig().train_official_splits)
    train = [r for r in recs or [] if r["split"] == "train" and r.get("official_split", "train") in allowed]
    stats = Counter()
    after = apply_exclusions(entry, train, stats)
    variants = candidate_variants(entry)
    dd = Deduper(RefIndex.load([npz]), workers=workers)
    kept = dd.filter(after) if variants is None else dd.filter(after, candidate_variants=variants)
    return {"entry": eid, "reference_sets": [npz.stem], "npz": str(npz), "npz_sha256": G.sha256_file(npz), "read": how,
            "candidate_variants": variants is not None,
            "training_hold": (entry.get("training_hold") or {}).get("since"), "records": len(recs or []),
            "train_records": len(train), "after_apply_exclusions": len(after),
            "training_exclude": {k: v for k, v in stats.items() if k.startswith("training_exclude")},
            "image_hits": dd.stats["image_hits"], "groups_dropped": dd.stats["groups_dropped"],
            "records_dropped": dd.stats["records_dropped"], "unreadable_dropped": dd.stats["unreadable_dropped"],
            "records_kept": len(kept), "groups_kept": len({r["group"] for r in kept})}


def sample(npz: Path = STAGING / f"{SET_NAME}.npz", per: int = G.SAMPLE_PER_CACHE, workers: int = WORKERS) -> dict:
    """Collateral estimate for the install (staging.sample). Counts only."""
    return G.sample(npz, SET_NAME, per, workers)


def record(staging: Path, key: str, value) -> None:
    G.record(staging, SET_NAME, key, value)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["build", "check", "overlap", "left", "sample", "entry"])
    ap.add_argument("--staging", default=str(STAGING))
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--per-cache", type=int, default=G.SAMPLE_PER_CACHE, help="sample: records per compact cache")
    a = ap.parse_args(argv)
    staging = Path(a.staging)
    npz = staging / f"{SET_NAME}.npz"
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    if a.step == "entry":
        print(ENTRY_CODE)
        if (staging / f"{SET_NAME}.json").exists():
            record(staging, "test_split_sets_entry", ENTRY_CODE)
    elif a.step == "build":
        s = build(staging, a.workers)
        print(json.dumps({k: v for k, v in s.items() if k != "test_split_sets_entry"}, indent=1))
    elif a.step == "check":
        names = expected_names()
        res = check_npz(npz, names)
        if F.tiles_on_disk():
            res |= rehash_check(npz, names=names, workers=a.workers)
            record(staging, "rehash_before_deletion", {k: res[k] for k in ("tiles_rehashed", "rows_equal")}
                   | {"time": now})
        else:
            res["tiles_rehashed"] = 0
            gone = R.last_event(F.GROUP_DIR, F.MODULE, "reference_only_deleted")
            if gone:
                record(staging, "tiles_deleted", gone)
        record(staging, "check", {**res, "time": now})
        print(json.dumps(res, indent=1))
    elif a.step == "sample":
        res = sample(npz, a.per_cache, a.workers)
        record(staging, "collateral_sample", res)
        print(json.dumps(res, indent=1))
    elif a.step == "left":
        res = {eid: training_left(eid, workers=a.workers) for eid in ENTRIES}
        record(staging, "training_left", {**res, "time": now})
        print(json.dumps(res, indent=1))
    else:
        res = overlap(npz, workers=a.workers)
        record(staging, "overlap", {"counts": overlap_counts(res), "log": str(OVERLAP_LOG), "time": res["time"]})
        print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
