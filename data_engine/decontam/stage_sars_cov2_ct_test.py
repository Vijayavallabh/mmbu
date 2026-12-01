"""Stage the reference set sars_cov2_ct_test (docs/compliance.md section 4, user approval 2026-12-01) without registering
it.

  uv run python -m data_engine.decontam.stage_sars_cov2_ct_test build    # received images -> STAGING/sars_cov2_ct_test.{npz,json}
  uv run python -m data_engine.decontam.stage_sars_cov2_ct_test check    # the staged npz (+ a re-hash while images exist)
  uv run python -m data_engine.decontam.stage_sars_cov2_ct_test overlap  # training records, size-twin control, chest CT caches
  uv run python -m data_engine.decontam.stage_sars_cov2_ct_test sample   # a sample of every compact cache vs the staged set
  uv run python -m data_engine.decontam.stage_sars_cov2_ct_test left     # what build_shards keeps (installed set only)
  uv run python -m data_engine.decontam.stage_sars_cov2_ct_test entry    # print the TEST_SPLIT_SETS entry

As for corn_pro_test (data_engine/decontam/stage_corn_pro_test.py; the shared steps live in data_engine/decontam/
staging.py): build_shards and build_msv refuse to start while a set registered in build_reference_hashes.TEST_SPLIT_SETS
has no .npz in reference_hashes/, so the set is built from the explicit SPEC (the exact TEST_SPLIT_SETS entry,
ENTRY_CODE) into STAGING by build_reference_hashes.build_test_split_spec: hash_files with every reference variant (raw,
depad, nooverlay / depad_nooverlay when overlay-coloured pixels are found, and the 7 dihedral transforms of each base)
and opaque ids keyed by the image's path below the reference-only folder (<class folder>/<file name>). Install order:
STAGING/sars_cov2_ct_test.npz into reference_hashes/ first, then the entry, with the measured counts (overlap, left)
and the npz sha256 added to its comment. build_shards deduplicates against every .npz in reference_hashes/, so shards
built after the npz is installed already carry the set; the entry makes it required (train.prepare_data then refuses
every shard folder whose manifest lacks it).

The images come from data_engine.fetch_lists.sars_cov2_ct_test_reference (reference-only folder REF_DIR); the expected
names are the files of its last logged copy (received_names: the authors' test list as the receiver selected and
checked it), so they stay known after the copies and the raw files are deleted. The copies are deleted by hand
(literal paths) once `check` passes; that module's --confirm-deleted records that none is left, and `check` run again
afterwards copies that record into the summary. A test image's reference group is its class folder (COVID or
non-COVID), so a hit on a test image of the other class, necessarily another patient, shows up as such.

overlap applies build_shards' decision rule exactly (staging.score: Deduper over the staged index, per-row
SET_MATCH_RULES with the dihedral rows, the near-exact rule and the candidate-side de-padded hash; whole-group drops) to
  - the training records of sars_cov2_ct as build_shards reads them (iter_dataset 'auto': the compact cache once it
    is built and current, else the adapter on the raw files; the run order stages the set before the cache is built),
    scored per class: the groups are the adapter's near-duplicate clusters (patient fragments), so a hit drops the other
    slices linked to it;
  - a positive control: the training-list files that the adapter drops unread because a test-list image has their
    byte size (skip:size_twin_of_test; Covid 134, the byte copy of test image Covid 135, among them), read from the
    extraction (the cache has none): the byte copy must hit below distance 0.025;
  - the compact caches of the other chest CT training entries (metadata modality 'ct', body part 'lung' or 'chest'): a
    hit there is a re-hosted test image or a false positive of the rule (its best distance tells which).
Counts only (docs/compliance.md section 4: hit statistics are logged only as counts), printed and written to
OVERLAP_LOG, with each candidate's nearest long-hash distance to the set. left runs build_shards' own record path on
sars_cov2_ct without rendering (the training_hold refusal, reported; split and official-split filter,
apply_exclusions, Deduper.filter) with the INSTALLED sars_cov2_ct_test.npz as the only reference set (no other set is
loaded). sample estimates what the install changes elsewhere. check, overlap, left and sample merge their counts into
STAGING/sars_cov2_ct_test.json.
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
from data_engine.fetch_lists import reference_only as R
from data_engine.fetch_lists import sars_cov2_ct_test_reference as F
from data_engine.guard import assert_not_quarantined

SET_NAME = F.SET_NAME
SPEC = ("images", F.ENTRY, str(F.REF_DIR), F.IMAGE_GLOB)
ENTRY_CODE = '''    # SARS-CoV-2 CT-scan dataset official test images (docs/compliance.md section 4, user approval 2026-12-01): the 496
    # files of the authors' test list imdsTest_SARS.mat (github.com/Plamen-Eduardo/xDNN-SARS-CoV-2-CT-Scan @ 54548dec,
    # the preprint's 20% split: 250 COVID and 246 non-COVID slices; images only), copied from the approved Kaggle release
    # (plameneduardo/sarscov2-ctscan-dataset version 2; archive sha256 in raw/sars_cov2_ct/download_log.jsonl) into this
    # reference-only folder by `uv run python -m data_engine.fetch_lists.sars_cov2_ct_test_reference`, hashed, then
    # deleted by hand (`... --confirm-deleted` checks it). The authors split slices, not patients, so the training list
    # holds other slices of the test patients; build_shards drops the sars_cov2_ct near-duplicate groups that match this
    # set, and sars_cov2_ct enters training only after that dedup.
    "sars_cov2_ct_test": ("images", "sars_cov2_ct",
                          "/home/prachh/work/mmbu/raw/sars_cov2_ct/_reference_only/sars_cov2_ct_test", "*/*.png"),
'''
STAGING = G.STAGING
OVERLAP_LOG = Path("/home/prachh/work/mmbu/logs/sars_cov2_ct_test_overlap.json")
WORKERS = 4                              # shared node: at most 4 hashing processes
CT, CHEST = "ct", ("lung", "chest")


def expected_ids(names: list[str] | None = None) -> dict[str, str]:
    """{opaque id: class folder} of the test images: hash_files keys an image by its path below REF_DIR
    (<class folder>/<file name>). names: those paths (default: the receiver's last logged copy)."""
    names = F.received_names() if names is None else names
    return {B._opaque(SET_NAME, n): n.split("/")[0] for n in names}


def check_npz(npz: Path, names: list[str] | None = None) -> dict:
    """Hash-only checks of a staged sars_cov2_ct_test npz (staging.check_npz): exactly the expected ids with every
    reference variant. Raises ValueError on the first failure."""
    return G.check_npz(npz, SET_NAME, expected_ids(names), label="class")


def rehash_check(npz: Path, ref_dir: Path = F.REF_DIR, names: list[str] | None = None, workers: int = 1) -> dict:
    """While the images are on disk: re-hash every image (hash_image, reference=True: the builder's call) and compare
    with its npz rows (variant names, pHash, dHash, long hash)."""
    names = F.received_names() if names is None else names
    return G.rehash_check(npz, SET_NAME, ref_dir, F.images_on_disk(ref_dir), names, workers=workers)


def build(out_dir: Path = STAGING, workers: int = WORKERS) -> dict:
    """Hash the received images into out_dir/sars_cov2_ct_test.npz (never the live reference_hashes/) and write the json
    summary beside it."""
    if out_dir.resolve() == B.OUT_DIR.resolve():
        raise SystemExit("staging only: the npz is installed into reference_hashes/ by the coordinator")
    line = F.received_line()
    names = sorted(f["file"] for f in line["files"])
    return G.build(SET_NAME, SPEC, expected_ids(names), out_dir, workers, label="class",
                   extra={"registry": list(F.ENTRIES), "raw": line.get("raw"), "names_count": line["names_count"],
                          "names_sha256": line["names_sha256"],
                          "images_per_class": dict(Counter(n.split("/")[0] for n in names))},
                   entry_code=ENTRY_CODE)


# ---- overlap -------------------------------------------------------------------------------------------------------
def score(index: RefIndex, records: list[dict], workers: int = WORKERS, names: list[str] | None = None) -> dict:
    """build_shards' dedup on `records` with attribution to the test images' class folder (staging.score). Counts
    only."""
    return G.score(index, records, expected_ids(names), workers, label="class")


def entry_records(entry: dict | None = None, raw: Path | None = None, source: str = "auto") -> tuple[list[dict], str]:
    """(records, how they were read) of sars_cov2_ct through iter_dataset, as build_shards.build_dataset reads them
    ('auto': the compact cache when it is current, else the adapter on the raw files; never a stale cache, and never
    its records.jsonl directly). The adapter yields official training records only."""
    from data_engine.adapters.core import iter_dataset
    from data_engine.compact import usable_cache
    from data_engine.download import raw_dir
    from data_engine.registry.ledger import load_entries
    entry = load_entries()[F.ENTRY] if entry is None else entry
    raw = raw_dir(entry) if raw is None else raw
    cached = source != "raw" and usable_cache(entry, raw)
    if source == "compact" and not cached:
        raise SystemExit(f"{entry['id']}: no current compact cache")
    recs = list(iter_dataset(entry, raw, stats=Counter(), source=source))
    return recs, "iter_dataset (compact cache)" if cached else "iter_dataset (adapter on raw)"


def size_twin_records(entry: dict | None = None, group_dir: Path = F.GROUP_DIR) -> list[dict]:
    """The training-list files whose byte size equals a test-list file's (the adapter's skip:size_twin_of_test, dropped
    unread: every byte copy of a test image is among them) as records, group = the file, read from the extraction;
    selected from the two lists and the directory only. [] when the raw files are not on disk."""
    from data_engine.adapters.core import raw_available
    from data_engine.registry.ledger import load_entries
    entry = load_entries()[F.ENTRY] if entry is None else entry
    if not raw_available(group_dir):
        return []
    assert_not_quarantined(group_dir)
    table, on_disk = F.release_table(group_dir, entry)
    test_sizes = {size for split, size in table.values() if split == "test"}
    return [{"dataset_id": F.ENTRY, "group": key, "image": str(on_disk[key]), "split": "train",
             "labels": [entry["adapter_args"]["folder_labels"][key.split("/")[0]]]}
            for key in sorted(on_disk) if table[key][0] == "train" and table[key][1] in test_sizes]


def chest_ct_entries(entries: dict | None = None) -> list[str]:
    """Registry chest CT training entries (metadata modality 'ct', body part 'lung' or 'chest') other than
    sars_cov2_ct."""
    from data_engine.registry.ledger import load_entries
    entries = load_entries() if entries is None else entries
    return sorted(eid for eid, e in entries.items() if (e.get("metadata") or {}).get("modality") == CT
                  and (e.get("metadata") or {}).get("body_part") in CHEST
                  and e.get("role", "train") == "train" and eid not in F.ENTRIES)


def overlap(npz: Path = STAGING / f"{SET_NAME}.npz", out: Path | None = OVERLAP_LOG, workers: int = WORKERS) -> dict:
    index = RefIndex.load([npz])
    res = {"set": SET_NAME, "npz": str(npz), "npz_sha256": G.sha256_file(npz), "reference_rows": len(index),
           "rule": dict(zip(("long_t", "near_exact", "long_t_dihedral", "near_exact_dihedral"), set_rule(SET_NAME))),
           "candidate_depad_rule": candidate_depad_rule(), "sars_cov2_ct": {}, "chest_ct_cache": {}}
    recs, how = entry_records()
    train = [r for r in recs if r["split"] == "train"]
    res["sars_cov2_ct"] = {"records": len(recs), "read": how}
    for native in sorted({r["labels"][0] for r in train}):
        res["sars_cov2_ct"][f"train {native}"] = score(index, [r for r in train if r["labels"][0] == native], workers)
    control = size_twin_records()
    res["size_twin_control"] = {"files": len(control), **(score(index, control, 1) if control else {})}
    for eid in chest_ct_entries():
        crecs, chow = G.cache_split_records(eid)
        res["chest_ct_cache"][eid] = {"records": 0 if crecs is None else len(crecs), "read": chow}
        for split in sorted({r["split"] for r in crecs or []}):
            res["chest_ct_cache"][eid][split] = score(index, [r for r in crecs if r["split"] == split], workers)
    res["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def overlap_counts(res: dict) -> dict:
    """{'<where>': {records, image_hits, groups_dropped, records_dropped, ...}} of an overlap result."""
    out = {f"{F.ENTRY} {k}": v for k, v in res["sars_cov2_ct"].items() if isinstance(v, dict)}
    for eid, splits in res["chest_ct_cache"].items():
        out |= {f"{eid} {s}": v for s, v in splits.items() if isinstance(v, dict)}
        if splits.get("records") == 0:
            out[eid] = {"records": 0, "read": splits.get("read")}
    if res.get("size_twin_control"):
        out["size_twin control"] = res["size_twin_control"]
    keep = ("records", "files", "image_hits", "groups_dropped", "records_dropped", "records_kept",
            "hits_by_reference_class", "read")
    return {k: {f: v[f] for f in keep if f in v} for k, v in out.items()}


# ---- what build_shards keeps ---------------------------------------------------------------------------------------
def training_left(npz: Path = B.OUT_DIR / f"{SET_NAME}.npz", workers: int = WORKERS, entry: dict | None = None,
                  recs: list[dict] | None = None) -> dict:
    """build_shards.build_dataset's record path on sars_cov2_ct without rendering: its training_hold refusal (reported,
    not raised), the records with split 'train' and an official split in MixConfig.train_official_splits,
    build_shards.apply_exclusions, then Deduper.filter (with the entry's opt-in dedup.candidate_variants when it has
    them, as build_dataset) with this set's npz as the ONLY reference set (no other set, and never the dev set's hashes,
    is loaded). Kept and dropped counts only."""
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
        recs, how = entry_records(entry)
    allowed = set(MixConfig().train_official_splits)
    train = [r for r in recs if r["split"] == "train" and r.get("official_split", "train") in allowed]
    stats = Counter()
    after = apply_exclusions(entry, train, stats)
    variants = candidate_variants(entry)        # registry dedup.candidate_variants (opt-in); None: the standard check
    dd = Deduper(RefIndex.load([npz]), workers=workers)
    kept = dd.filter(after) if variants is None else dd.filter(after, candidate_variants=variants)
    return {"reference_sets": [npz.stem], "npz": str(npz), "npz_sha256": G.sha256_file(npz), "read": how,
            "candidate_variants": variants is not None,
            "training_hold": (entry.get("training_hold") or {}).get("since"), "records": len(recs),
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
