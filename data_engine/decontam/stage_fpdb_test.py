"""Stage the reference set fpdb_test (docs/compliance.md section 4, user approval 2026-11-28) without registering it.

  uv run python -m data_engine.decontam.stage_fpdb_test build     # received images -> STAGING/fpdb_test.{npz,json}
  uv run python -m data_engine.decontam.stage_fpdb_test check     # the staged npz (+ a re-hash while images exist)
  uv run python -m data_engine.decontam.stage_fpdb_test overlap   # FPDB and fetal ultrasound caches vs the staged set
  uv run python -m data_engine.decontam.stage_fpdb_test sample    # a sample of every compact cache vs the staged set
  uv run python -m data_engine.decontam.stage_fpdb_test entry     # print the TEST_SPLIT_SETS entry

As for idrid_test (data_engine/decontam/stage_idrid_test.py; the shared steps live in data_engine/decontam/staging.py):
build_shards and build_msv refuse to start while a set registered in build_reference_hashes.TEST_SPLIT_SETS has no .npz
in reference_hashes/, so the set is built from the explicit SPEC (the exact TEST_SPLIT_SETS entry, ENTRY_CODE) into
STAGING by build_reference_hashes.build_test_split_spec: hash_files with every reference variant (raw, depad, nooverlay /
depad_nooverlay when overlay-coloured pixels are found, and the 7 dihedral transforms of each base) and opaque ids keyed
by the image's path below the reference-only folder. Install order: STAGING/fpdb_test.npz into reference_hashes/ first,
then the entry.

The images come from data_engine.fetch_lists.fpdb_test_reference (reference-only folder REF_DIR; the expected names are
the listing's MEMBERS, names only). They are deleted by hand (literal paths) once `check` passes; that module's
--confirm-deleted records that none is left, and `check` run again afterwards copies that record into the summary. Every
test image belongs to one reference group, 'test' (hits are never attributed to a plane).

overlap applies build_shards' decision rule exactly (staging.score: Deduper over the staged index, per-row
SET_MATCH_RULES with the dihedral rows, the near-exact rule and the candidate-side de-padded hash; whole-group drops) to
the compact-cache records of both FETAL_PLANES_DB entries (official training partition; a hit there is a duplicate across
FETAL_PLANES_DB's own patient split or a false positive) and of every other obstetric ultrasound training entry of the
registry (metadata modality 'ultrasound' and medical_domain 'obstetrics & gynecology', or 'gynecology', which the
2026-12-04 specificity audit gave the gynecologic ultrasound entries, so the candidate set is unchanged: FOCUS and the
fetal head biometry set once built, HC18, FASSD, JNU-IFM, ...): a hit there is a FETAL_PLANES_DB test image re-annotated by that dataset (its
best distance tells copies from look-alikes). Counts only (docs/compliance.md section 4: hit statistics are logged only as
counts), printed and written to OVERLAP_LOG, with each candidate's nearest long-hash distance to the set. sample estimates
what the install changes elsewhere. check, overlap and sample merge their counts into STAGING/fpdb_test.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from data_engine.decontam import build_reference_hashes as B
from data_engine.decontam import staging as G
from data_engine.decontam.index import RefIndex, candidate_depad_rule, set_rule
from data_engine.fetch_lists import fpdb_test_reference as F
from data_engine.fetch_lists import reference_only as R

SET_NAME = F.SET_NAME
SPEC = ("images", "fetal_planes_db_plane", str(F.REF_DIR), F.IMAGE_GLOB)
ENTRY_CODE = '''    # FETAL_PLANES_DB official test images (docs/compliance.md section 4, user approval 2026-11-28): the 5,271 images
    # whose 'Train ' value is '0 ' in FETAL_PLANES_DB_data.csv (896 patients; images only, never a label column), read from
    # the approved archive FETAL_PLANES_ZENODO.zip (Zenodo 3904280, bytes / sha256 / md5 of the 2026-10-11 download) into
    # this reference-only folder by `uv run python -m data_engine.fetch_lists.fpdb_test_reference`, hashed, then deleted
    # by hand (`... --confirm-deleted` checks it). The FOCUS four-chamber set and the fetal head biometry set re-annotate
    # FETAL_PLANES_DB images from both partitions under new file names; matching training images are dropped, and both
    # sets enter training only after the dedup against this set.
    "fpdb_test": ("images", "fetal_planes_db_plane",
                  "/home/prachh/work/mmbu/raw/fetal_planes_db/_reference_only/fpdb_test", "Images/*.png"),
'''
STAGING = G.STAGING
OVERLAP_LOG = Path("/home/prachh/work/mmbu/logs/fpdb_test_overlap.json")
WORKERS = 4                              # shared node: at most 4 hashing processes
GROUP = "test"                           # the one reference group: hits are never attributed to a plane
US, OBGYN = "ultrasound", ("obstetrics & gynecology", "gynecology")   # gynecology: narrowed from O&G on 2026-12-04


def expected_ids(names: list[str] | None = None) -> dict[str, str]:
    """{opaque id: 'test'} of the test images (MEMBERS): hash_files keys an image by its path below REF_DIR, which is its
    member name."""
    names = F.member_names() if names is None else names
    return {B._opaque(SET_NAME, n): GROUP for n in names}


def check_npz(npz: Path, names: list[str] | None = None) -> dict:
    """Hash-only checks of a staged fpdb_test npz (staging.check_npz): exactly the expected ids with every reference
    variant. Raises ValueError on the first failure."""
    return G.check_npz(npz, SET_NAME, expected_ids(names), label="group")


def rehash_check(npz: Path, ref_dir: Path = F.REF_DIR, names: list[str] | None = None, workers: int = 1) -> dict:
    """While the images are on disk: re-hash every image and compare with its npz rows (staging.rehash_check)."""
    names = F.member_names() if names is None else names
    return G.rehash_check(npz, SET_NAME, ref_dir, F.images_on_disk(ref_dir), names, workers=workers)


def build(out_dir: Path = STAGING, workers: int = WORKERS) -> dict:
    """Hash the received images into out_dir/fpdb_test.npz (never the live reference_hashes/) and write the json summary
    beside it."""
    members = json.loads(F.MEMBERS.read_text())
    return G.build(SET_NAME, SPEC, expected_ids(members["names"]), out_dir, workers, label="group",
                   extra={"registry": list(F.ENTRIES), "archive": F.ARCHIVE, "names_count": members["names_count"],
                          "names_sha256": members["names_sha256"]}, entry_code=ENTRY_CODE)


def score(index: RefIndex, records: list[dict], workers: int = WORKERS) -> dict:
    """build_shards' dedup on `records` with attribution (staging.score). Counts only."""
    return G.score(index, records, expected_ids(), workers, label="group")


def obstetric_entries(entries: dict | None = None) -> list[str]:
    """Registry obstetric and gynecologic ultrasound training entries (modality 'ultrasound', medical_domain
    'obstetrics & gynecology' or 'gynecology') other than FETAL_PLANES_DB's own."""
    from data_engine.registry.ledger import load_entries
    entries = load_entries() if entries is None else entries

    def domains(e: dict) -> set:
        d = (e.get("metadata") or {}).get("medical_domain") or []
        return {d} if isinstance(d, str) else set(d)
    return sorted(eid for eid, e in entries.items() if (e.get("metadata") or {}).get("modality") == US
                  and domains(e) & set(OBGYN) and e.get("role", "train") == "train" and eid not in F.ENTRIES)


def overlap(npz: Path = STAGING / f"{SET_NAME}.npz", out: Path | None = OVERLAP_LOG, workers: int = WORKERS) -> dict:
    index = RefIndex.load([npz])
    res = {"set": SET_NAME, "npz": str(npz), "npz_sha256": G.sha256_file(npz), "reference_rows": len(index),
           "rule": dict(zip(("long_t", "near_exact", "long_t_dihedral", "near_exact_dihedral"), set_rule(SET_NAME))),
           "candidate_depad_rule": candidate_depad_rule(), "fpdb_cache": {}, "obstetric_cache": {}}
    for part, eids in (("fpdb_cache", F.ENTRIES), ("obstetric_cache", obstetric_entries())):
        for eid in eids:
            recs, how = G.cache_split_records(eid)
            res[part][eid] = {"records": 0 if recs is None else len(recs), "read": how}
            for split in sorted({r["split"] for r in recs or []}):
                res[part][eid][split] = score(index, [r for r in recs if r["split"] == split], workers)
    res["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def overlap_counts(res: dict) -> dict:
    """{'<where>': {records, image_hits, groups_dropped, records_dropped}} of an overlap result."""
    out = {}
    for part in ("fpdb_cache", "obstetric_cache"):
        for eid, splits in res[part].items():
            out |= {f"{eid} {s}": v for s, v in splits.items() if isinstance(v, dict)}
            if splits.get("records") == 0:
                out[eid] = {"records": 0, "read": splits.get("read")}
    keep = ("records", "image_hits", "groups_dropped", "records_dropped", "read")
    return {k: {f: v[f] for f in keep if f in v} for k, v in out.items()}


def sample(npz: Path = STAGING / f"{SET_NAME}.npz", per: int = G.SAMPLE_PER_CACHE, workers: int = WORKERS) -> dict:
    """Collateral estimate for the install (staging.sample). Counts only."""
    return G.sample(npz, SET_NAME, per, workers)


def record(staging: Path, key: str, value) -> None:
    G.record(staging, SET_NAME, key, value)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["build", "check", "overlap", "sample", "entry"])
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
    else:
        res = overlap(npz, workers=a.workers)
        record(staging, "overlap", {"counts": overlap_counts(res), "log": str(OVERLAP_LOG), "time": res["time"]})
        print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
