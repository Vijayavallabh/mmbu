"""Stage the reference set corn_pro_test (docs/compliance.md section 4, user approval 2026-12-01) without registering it.

  uv run python -m data_engine.decontam.stage_corn_pro_test build     # received images -> STAGING/corn_pro_test.{npz,json}
  uv run python -m data_engine.decontam.stage_corn_pro_test check     # the staged npz (+ a re-hash while images exist)
  uv run python -m data_engine.decontam.stage_corn_pro_test overlap   # CORN-Pro and confocal caches vs the staged set
  uv run python -m data_engine.decontam.stage_corn_pro_test left      # what build_shards keeps (installed set only)
  uv run python -m data_engine.decontam.stage_corn_pro_test sample    # a sample of every compact cache vs the staged set
  uv run python -m data_engine.decontam.stage_corn_pro_test entry     # print the TEST_SPLIT_SETS entry

As for fpdb_test (data_engine/decontam/stage_fpdb_test.py; the shared steps live in data_engine/decontam/staging.py):
build_shards and build_msv refuse to start while a set registered in build_reference_hashes.TEST_SPLIT_SETS has no .npz
in reference_hashes/, so the set is built from the explicit SPEC (the exact TEST_SPLIT_SETS entry, ENTRY_CODE) into
STAGING by build_reference_hashes.build_test_split_spec: hash_files with every reference variant (raw, depad, nooverlay /
depad_nooverlay when overlay-coloured pixels are found, and the 7 dihedral transforms of each base) and opaque ids keyed
by the image's path below the reference-only folder (both subsets number their test images 0449..0560, so the subset
folder stays in the key). Install order: STAGING/corn_pro_test.npz into reference_hashes/ first, then the entry.

The images come from data_engine.fetch_lists.corn_pro_test_reference (reference-only folder REF_DIR; the expected names
are its member_names(), fixed by the release layout). They are deleted by hand (literal paths) once `check` passes; that
module's --confirm-deleted records that none is left, and `check` run again afterwards copies that record into the
summary. Every test image belongs to one reference group, 'test' (hits are never attributed to a subset or an image).

overlap applies build_shards' decision rule exactly (staging.score: Deduper over the staged index, per-row
SET_MATCH_RULES with the dihedral rows, the near-exact rule and the candidate-side de-padded hash; whole-group drops) to
the compact-cache records of corn_pro_ccm_cells (its training records; group = the image, so a dropped group is one
record: a training copy of a test image, byte-identical or re-encoded) and of every other corneal confocal microscopy
training entry of the registry (metadata modality 'light microscopy', submodality 'confocal', body_part 'eye': CCM-Seg):
a hit there is a CORN-Pro test image re-hosted by that dataset or a false positive of the rule (its best distance tells
copies from look-alikes). As a positive control it scores the training files of corn_pro_ccm_cells'
adapter_args.training_exclude (SC training images that are byte copies of test images, found from the central directory
and skipped by the adapter, so they are not in the cache): each must hit below distance 0.025. Counts only
(docs/compliance.md section 4: hit statistics are logged only as counts), printed and written to OVERLAP_LOG, with each
candidate's nearest long-hash distance to the set. left runs build_shards' own record path on corn_pro_ccm_cells without
rendering (the training_hold refusal, split and official-split filter, apply_exclusions, Deduper.filter) with the
INSTALLED corn_pro_test.npz as the only reference set (no other set is loaded): build_shards has no dry-run mode, and its
full run also loads every other reference set. sample estimates what the install changes elsewhere. check, overlap,
left and sample merge their counts into STAGING/corn_pro_test.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from data_engine.decontam import build_reference_hashes as B
from data_engine.decontam import staging as G
from data_engine.decontam.index import Deduper, RefIndex, candidate_depad_rule, set_rule
from data_engine.fetch_lists import corn_pro_test_reference as F
from data_engine.fetch_lists import reference_only as R
from data_engine.guard import assert_not_quarantined

SET_NAME = F.SET_NAME
SPEC = ("images", F.ENTRY, str(F.REF_DIR), F.IMAGE_GLOB)
ENTRY_CODE = '''    # CORN-Pro (CORN-4) official test images (docs/compliance.md section 4, user approval 2026-12-01): the 224 images of
    # the release's test folders (subsets_for_CNs_and_LCs_seg/test/images_CNsLCs and subsets_for_SCs_seg/test/images_SCs,
    # CORN_Pro(<subset>)_0449.._0560, 112 per subset; images only, never a mask), read from the approved archive
    # CORN-Pro.zip (Zenodo 14263883; bytes / sha256 / md5 of the 2026-11-30 placement) into this reference-only folder
    # by `uv run python -m data_engine.fetch_lists.corn_pro_test_reference`, hashed, then deleted by hand (`...
    # --confirm-deleted` checks it). The release's training folders hold byte copies of official test images (4 SC
    # images, corn_pro_ccm_cells adapter_args.training_exclude) and re-encoded ones. Measured 2026-12-01
    # (data_engine/decontam/stage_corn_pro_test.py; counts only): the standard rule hits 18 of the 718 cached
    # corn_pro_ccm_cells training records (all CNsLCs: 18 test images have a training copy at long-hash distance 0, and
    # every other record lies at 0.40 or more), so build_shards drops 18 and keeps 700; the 4 excluded byte copies, the
    # positive control, hit at distance 0. No hit in ccm_seg_nerve_plexus (nearest distance >= 0.414) or in a 40-record
    # sample of every other compact cache. Installed 2026-12-01 (npz sha256 dd9bbfb0...). corn_pro_ccm_cells enters
    # training only after the dedup against this set.
    "corn_pro_test": ("images", "corn_pro_ccm_cells",
                      "/home/prachh/work/mmbu/raw/corn_pro/_reference_only/corn_pro_test",
                      "subsets_*/test/images_*/*.png"),
'''
STAGING = G.STAGING
OVERLAP_LOG = Path("/home/prachh/work/mmbu/logs/corn_pro_test_overlap.json")
WORKERS = 4                              # shared node: at most 4 hashing processes
GROUP = "test"                           # the one reference group: hits are never attributed to a subset
LM, CONFOCAL, EYE = "light microscopy", "confocal", "eye"


def expected_ids() -> dict[str, str]:
    """{opaque id: 'test'} of the 224 test images: hash_files keys an image by its path below REF_DIR, which is its
    member name."""
    return {B._opaque(SET_NAME, n): GROUP for n in F.member_names()}


def check_npz(npz: Path) -> dict:
    """Hash-only checks of a staged corn_pro_test npz (staging.check_npz): exactly the 224 expected ids with every
    reference variant. Raises ValueError on the first failure."""
    return G.check_npz(npz, SET_NAME, expected_ids(), label="group")


def rehash_check(npz: Path, ref_dir: Path = F.REF_DIR, workers: int = 1) -> dict:
    """While the images are on disk: re-hash every image (hash_image, reference=True: the builder's call) and compare
    with its npz rows (variant names, pHash, dHash, long hash)."""
    return G.rehash_check(npz, SET_NAME, ref_dir, F.images_on_disk(ref_dir), F.member_names(), workers=workers)


def build(out_dir: Path = STAGING, workers: int = WORKERS) -> dict:
    """Hash the received images into out_dir/corn_pro_test.npz (never the live reference_hashes/) and write the json
    summary beside it."""
    return G.build(SET_NAME, SPEC, expected_ids(), out_dir, workers, label="group",
                   extra={"registry": list(F.ENTRIES), "archive": F.archive_identity(),
                          "images_per_subset": {t: len(F.member_names(t)) for t in F.SUBSETS}},
                   entry_code=ENTRY_CODE)


# ---- overlap -------------------------------------------------------------------------------------------------------
def score(index: RefIndex, records: list[dict], workers: int = WORKERS) -> dict:
    """build_shards' dedup on `records` with attribution (staging.score). Counts only."""
    return G.score(index, records, expected_ids(), workers, label="group")


def confocal_entries(entries: dict | None = None) -> list[str]:
    """Registry corneal confocal microscopy training entries (metadata modality 'light microscopy', submodality
    'confocal', body_part 'eye') other than CORN-Pro's own."""
    from data_engine.registry.ledger import load_entries
    entries = load_entries() if entries is None else entries
    return sorted(eid for eid, e in entries.items() if (e.get("metadata") or {}).get("modality") == LM
                  and (e.get("metadata") or {}).get("submodality") == CONFOCAL
                  and (e.get("metadata") or {}).get("body_part") == EYE
                  and e.get("role", "train") == "train" and eid not in F.ENTRIES)


def control_records(entry: dict | None = None, group_dir: Path = F.GROUP_DIR) -> list[dict]:
    """The training files of corn_pro_ccm_cells' adapter_args.training_exclude (byte copies of official test images:
    equal CRC-32 and size in the central directory) as records, group = the file, read from the extracted training
    folders (the adapter skips them, so the cache has none); [] once the raw is released."""
    from data_engine.adapters.custom.corn_pro import SUBSETS as TRAIN_SUBSETS
    from data_engine.registry.ledger import load_entries
    entry = load_entries()[F.ENTRY] if entry is None else entry
    out = []
    for name in sorted((entry.get("adapter_args") or {}).get("training_exclude") or []):
        top, imgdir = next((t, d) for t, d, prefix, _ in TRAIN_SUBSETS.values() if name.startswith(prefix))
        path = group_dir / top / "train" / imgdir / name
        assert_not_quarantined(path)
        if path.is_file():
            out.append({"dataset_id": F.ENTRY, "group": name, "image": str(path), "split": "train"})
    return out


def overlap(npz: Path = STAGING / f"{SET_NAME}.npz", out: Path | None = OVERLAP_LOG, workers: int = WORKERS) -> dict:
    index = RefIndex.load([npz])
    res = {"set": SET_NAME, "npz": str(npz), "npz_sha256": G.sha256_file(npz), "reference_rows": len(index),
           "rule": dict(zip(("long_t", "near_exact", "long_t_dihedral", "near_exact_dihedral"), set_rule(SET_NAME))),
           "candidate_depad_rule": candidate_depad_rule(), "corn_pro_cache": {}, "confocal_cache": {}}
    for part, eids in (("corn_pro_cache", F.ENTRIES), ("confocal_cache", confocal_entries())):
        for eid in eids:
            recs, how = G.cache_split_records(eid)
            res[part][eid] = {"records": 0 if recs is None else len(recs), "read": how}
            for split in sorted({r["split"] for r in recs or []}):
                res[part][eid][split] = score(index, [r for r in recs if r["split"] == split], workers)
    control = control_records()
    res["training_exclude_control"] = {"files": len(control), **(score(index, control, 1) if control else {})}
    res["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def overlap_counts(res: dict) -> dict:
    """{'<where>': {records, image_hits, groups_dropped, records_dropped}} of an overlap result."""
    out = {}
    for part in ("corn_pro_cache", "confocal_cache"):
        for eid, splits in res[part].items():
            out |= {f"{eid} {s}": v for s, v in splits.items() if isinstance(v, dict)}
            if splits.get("records") == 0:
                out[eid] = {"records": 0, "read": splits.get("read")}
    if res.get("training_exclude_control"):
        out["training_exclude control"] = res["training_exclude_control"]
    keep = ("records", "files", "image_hits", "groups_dropped", "records_dropped", "read")
    return {k: {f: v[f] for f in keep if f in v} for k, v in out.items()}


# ---- what build_shards keeps ---------------------------------------------------------------------------------------
def training_left(npz: Path = B.OUT_DIR / f"{SET_NAME}.npz", workers: int = WORKERS, entry: dict | None = None,
                  recs: list[dict] | None = None) -> dict:
    """build_shards.build_dataset's record path on corn_pro_ccm_cells without rendering: its training_hold refusal
    (reported, not raised), the records with split 'train' and an official split in MixConfig.train_official_splits,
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
    entry = load_entries()[F.ENTRY] if entry is None else entry
    how = "given"
    if recs is None:
        recs, how = G.cache_split_records(F.ENTRY)
    allowed = set(MixConfig().train_official_splits)
    train = [r for r in recs or [] if r["split"] == "train" and r.get("official_split", "train") in allowed]
    stats = Counter()
    after = apply_exclusions(entry, train, stats)
    variants = candidate_variants(entry)        # registry dedup.candidate_variants (opt-in); None: the standard check
    dd = Deduper(RefIndex.load([npz]), workers=workers)
    kept = dd.filter(after) if variants is None else dd.filter(after, candidate_variants=variants)
    return {"reference_sets": [npz.stem], "npz": str(npz), "npz_sha256": G.sha256_file(npz), "read": how,
            "candidate_variants": variants is not None,
            "training_hold": (entry.get("training_hold") or {}).get("since"), "records": len(recs or []),
            "train_records": len(train), "after_apply_exclusions": len(after),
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
        res = check_npz(npz)
        if F.images_on_disk():
            res |= rehash_check(npz, workers=a.workers)
            record(staging, "rehash_before_deletion", {k: res[k] for k in ("images_rehashed", "rows_equal")}
                   | {"time": now})
        else:
            res["images_rehashed"] = 0
            gone = R.last_event(F.GROUP_DIR, F.MODULE, "reference_only_deleted")
            if gone:
                record(staging, "images_deleted", gone)
        record(staging, "check", {**res, "time": now})
        print(json.dumps(res, indent=1))
    elif a.step == "sample":
        res = sample(npz, a.per_cache, a.workers)
        record(staging, "collateral_sample", res)
        print(json.dumps(res, indent=1))
    elif a.step == "left":
        res = training_left(workers=a.workers)
        record(staging, "training_left", {**res, "time": now})
        print(json.dumps(res, indent=1))
    else:
        res = overlap(npz, workers=a.workers)
        record(staging, "overlap", {"counts": overlap_counts(res), "log": str(OVERLAP_LOG), "time": res["time"]})
        print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
