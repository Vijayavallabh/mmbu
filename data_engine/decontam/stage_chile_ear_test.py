"""Stage the reference set chile_ear_test (docs/compliance.md section 4, user approval 2026-11-28) without registering it.

  uv run python -m data_engine.decontam.stage_chile_ear_test build     # received images -> STAGING/chile_ear_test.{npz,json}
  uv run python -m data_engine.decontam.stage_chile_ear_test check     # the staged npz (+ a re-hash while images exist)
  uv run python -m data_engine.decontam.stage_chile_ear_test overlap   # Chile ear training frames and ear caches vs the set
  uv run python -m data_engine.decontam.stage_chile_ear_test exclude   # the registry training_exclude on the compact cache
  uv run python -m data_engine.decontam.stage_chile_ear_test left      # records build_shards keeps (dedup + exclusion)
  uv run python -m data_engine.decontam.stage_chile_ear_test sample    # a sample of every compact cache vs the staged set
  uv run python -m data_engine.decontam.stage_chile_ear_test entry     # print the TEST_SPLIT_SETS entry

As for idrid_test (data_engine/decontam/stage_idrid_test.py; the shared steps live in data_engine/decontam/staging.py):
build_shards and build_msv refuse to start while a set registered in build_reference_hashes.TEST_SPLIT_SETS has no .npz
in reference_hashes/, so the set is built from the explicit SPEC (the exact TEST_SPLIT_SETS entry, ENTRY_CODE) into
STAGING by build_reference_hashes.build_test_split_spec: hash_files with every reference variant (raw, depad, nooverlay /
depad_nooverlay when overlay-coloured pixels are found, and the 7 dihedral transforms of each base) and opaque ids keyed
by the image's path below the reference-only folder (class folders repeat file numbers, the prefix does not, but the path
is the key anyway). Install order: STAGING/chile_ear_test.npz into reference_hashes/ first, then the entry.

The images come from data_engine.fetch_lists.chile_ear_test_reference (reference-only folder REF_DIR). They are deleted
by hand (literal paths) once `check` passes; that module's --confirm-deleted records that none is left, and `check` run
again afterwards copies that record into the summary. Every testing image belongs to one reference group, 'testing': hits
are never attributed to a class (counts only).

overlap applies build_shards' decision rule exactly (staging.score: Deduper over the staged index, per-row
SET_MATCH_RULES with the dihedral rows, the near-exact rule and the candidate-side de-padded hash; whole-group drops) to:
  - every training frame on disk (raw/chile_ear/Datos/Training-validation/<class>/*.jpg; group = the frame, so the counts
    are frame counts);
  - the compact-cache records of chile_ear_imagery (groups = the adapter's near-duplicate video clusters: a hit drops the
    whole cluster, as build_shards does);
  - the compact-cache records of every other ear entry of the registry (metadata.body_part 'ear'): a hit there is a false
    positive of the rule or a Chile ear testing frame re-hosted by that dataset.
It also counts, in memory only, the testing frames with a training frame inside the adapter's own near-duplicate tiers
(registry adapter_args.near_dup_tiers: long-hash distance, with or without a 64 x 64 thumbnail grey difference): frames of
one otoscopy video, which the 2026 audit counts as near-duplicates and which can lie beyond the reference rule's cutoff;
and how many of the clusters holding such a frame (clusters of the official training frames, both holdout sides) the rule
drops. The group ids of the linked clusters that the rule keeps go to NEARDUP_IDS
(data_engine/fetch_lists/chile_ear_test_neardup.json), the ids file of the registry training_exclude, which drops them as
whole groups at shard build (coordinator decision 2026-11-28): training-side group ids only, never a testing frame's
name, class folder or distance. Everything else is counts only (docs/compliance.md section 4: hit statistics are logged
only as counts), printed and written to OVERLAP_LOG, with each candidate's nearest long-hash distance to the set.
exclude checks that the registry training_exclude drops exactly the listed groups (build_shards.apply_exclusions on the
compact cache). left counts what build_shards keeps of chile_ear_imagery per holdout side after the exclusion and the
dedup against every installed reference set (kept counts only). sample estimates what the install changes elsewhere (a
random sample of every compact cache). check, overlap, exclude, left and sample merge their results into
STAGING/chile_ear_test.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from data_engine.decontam import build_reference_hashes as B
from data_engine.decontam import staging as G
from data_engine.decontam.index import Deduper, RefIndex, candidate_depad_rule, set_rule
from data_engine.fetch_lists import chile_ear_test_reference as F
from data_engine.fetch_lists import reference_only as R
from data_engine.guard import assert_not_quarantined

SET_NAME = F.SET_NAME
SPEC = ("images", "chile_ear_imagery", str(F.REF_DIR), F.IMAGE_GLOB)
ENTRY_CODE = '''    # Chile ear imagery database official testing images (docs/compliance.md section 4, user approval 2026-11-28): the
    # source study's 160 otoscopy testing frames (Datos/Testing/<class>/<prefix><1..40>.jpg, 40 per class) of the
    # approved local Datos.rar (figshare 11886630; images only), copied alone into this reference-only folder by
    # `uv run python -m data_engine.fetch_lists.chile_ear_test_reference`, hashed, then deleted by hand (`...
    # --confirm-deleted` checks it). A 2026 audit (PMC13152134) found a near-duplicate copy in the training images for 84
    # of the 160. Measured 2026-11-28 (data_engine/decontam/stage_chile_ear_test.py; counts only): the standard rule hits
    # 197 of the 720 training frames (78 testing frames have a training copy below long-hash distance 0.025); on the
    # compact cache it drops 46 of the 84 train clusters (448 of 678 train records) and all 3 holdout clusters (41
    # records), i.e. 49 of the 87 clusters overall. 85 testing frames have a training frame inside the adapter's own
    # near-duplicate tiers; 50 of the 87 clusters hold one, and the rule drops 49 of them (the 50th is dropped by
    # chile_ear_imagery's training_exclude, data_engine/fetch_lists/chile_ear_test_neardup.json). No hit in
    # otitismediakpj_diagnosis (nearest distance >= 0.399) or in a 40-record sample of every other compact cache.
    # Installed 2026-11-28 (npz sha256 86a94d2d...). chile_ear_imagery enters training only after the dedup against
    # this set.
    "chile_ear_test": ("images", "chile_ear_imagery",
                       "/home/prachh/work/mmbu/raw/chile_ear/_reference_only/chile_ear_test",
                       "Datos/Testing/*/*.jpg"),
'''
STAGING = G.STAGING
OVERLAP_LOG = Path("/home/prachh/work/mmbu/logs/chile_ear_test_overlap.json")
WORKERS = 4                              # shared node: at most 4 hashing processes
TRAIN_FOLDER = "Datos/Training-validation"
EAR = "ear"
GROUP = "testing"                        # the one reference group: hits are never attributed to a class
# the chile_ear adapter's near-duplicate tiers (registry adapter_args.near_dup_tiers / near_dup_thumb, calibrated on the 720
# training frames 2026-11-27): [max long-hash distance, max 64 x 64 thumbnail mean absolute grey difference or None]
NEAR_DUP_TIERS = ((0.30, None), (0.40, 20.0), (0.45, 12.0))
NEAR_DUP_THUMB = 64
# the ids file of chile_ear_imagery's registry training_exclude: the group ids of the clusters with a frame inside these
# tiers of a testing frame that the hash rule keeps (written by overlap while the testing frames are on disk)
NEARDUP_IDS = Path(__file__).resolve().parents[1] / "fetch_lists" / "chile_ear_test_neardup.json"
# finds a chile_ear_imagery group id (the smallest relpath of a near-duplicate cluster, a training frame) in a record's
# group / relpath / image_source: the pattern of that training_exclude (data_engine.build_shards.apply_exclusions)
TRAINING_EXCLUDE_PATTERN = (r"Datos/Training-validation/(?:Chronic otitis media/o|Earwax plug/e|Myringosclerosis/mi|"
                            r"Normal/n)[1-9]\d*\.jpg")


def expected_ids() -> dict[str, str]:
    """{opaque id: 'testing'} of the 160 testing images: hash_files keys an image by its path below REF_DIR, which is its
    member name."""
    return {B._opaque(SET_NAME, n): GROUP for n in F.member_names()}


def check_npz(npz: Path) -> dict:
    """Hash-only checks of a staged chile_ear_test npz (staging.check_npz): exactly the 160 expected ids with every
    reference variant. Raises ValueError on the first failure."""
    return G.check_npz(npz, SET_NAME, expected_ids(), label="group")


def rehash_check(npz: Path, ref_dir: Path = F.REF_DIR, workers: int = 1) -> dict:
    """While the images are on disk: re-hash every image (hash_image, reference=True: the builder's call) and compare
    with its npz rows (variant names, pHash, dHash, long hash)."""
    return G.rehash_check(npz, SET_NAME, ref_dir, F.images_on_disk(ref_dir), F.member_names(), workers=workers)


def build(out_dir: Path = STAGING, workers: int = WORKERS) -> dict:
    """Hash the received images into out_dir/chile_ear_test.npz (never the live reference_hashes/) and write the json
    summary beside it."""
    return G.build(SET_NAME, SPEC, expected_ids(), out_dir, workers, label="group",
                   extra={"registry": list(F.ENTRIES), "archive": F.archive_identity(),
                          "images_per_class_folder": {f: len(F.member_names(f)) for f in F.CLASSES}},
                   entry_code=ENTRY_CODE)


# ---- overlap -------------------------------------------------------------------------------------------------------
def score(index: RefIndex, records: list[dict], workers: int = WORKERS, hashes: list | None = None) -> dict:
    """build_shards' dedup on `records` (staging.score): image hits, whole-group drops, best distances, rotation /
    flip-only hits, the nearest-distance histogram. Counts only."""
    return G.score(index, records, expected_ids(), workers, label="group", hashes=hashes)


def training_records(group_dir: Path = F.GROUP_DIR) -> list[dict]:
    """Records of every training frame on disk (raw/chile_ear/Datos/Training-validation/<class>/*.jpg); group = the frame
    (its path below raw/chile_ear), so scores count frames."""
    d = group_dir / TRAIN_FOLDER
    assert_not_quarantined(d)
    return [{"dataset_id": F.ENTRY, "group": p.relative_to(group_dir).as_posix(), "image": str(p),
             "relpath": p.relative_to(group_dir).as_posix()} for p in sorted(d.glob("*/*.jpg"))]


def ear_entries(entries: dict | None = None) -> list[str]:
    """Registry training entries of the ear (metadata.body_part 'ear') other than chile_ear_imagery."""
    from data_engine.registry.ledger import load_entries
    entries = load_entries() if entries is None else entries
    return sorted(eid for eid, e in entries.items() if (e.get("metadata") or {}).get("body_part") == EAR
                  and e.get("role", "train") == "train" and eid not in F.ENTRIES)


def _per_split(index: RefIndex, recs: list[dict] | None, how: str, workers: int) -> dict:
    if recs is None:
        return {"records": 0, "read": how}
    part = {"records": len(recs), "read": how}
    for split in sorted({r["split"] for r in recs}):
        part[split] = score(index, [r for r in recs if r["split"] == split], workers)
    return part


def _tier_features(paths: list[str], thumb: int = NEAR_DUP_THUMB) -> tuple[np.ndarray, np.ndarray]:
    """(+-1 long-hash signs [n, 1023], thumb x thumb grey thumbnails [n, thumb, thumb]) as the chile_ear adapter computes
    them (near_dup_tiers.tiered_pairs: long_hash of the RGB image, bilinear grey thumbnail). In memory only."""
    from data_engine.decontam.hashing import long_hash
    bits, thumbs = [], []
    for p in paths:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        bits.append(long_hash(rgb))
        thumbs.append(np.asarray(rgb.convert("L").resize((thumb, thumb), Image.BILINEAR), dtype=np.float32))
    return np.where(np.stack(bits), 1.0, -1.0).astype(np.float32), np.stack(thumbs)


def tier_links(test_paths: list[str], train_paths: list[str], tiers=NEAR_DUP_TIERS) -> tuple[set[int], set[int], dict]:
    """(testing indices with a linked training frame, training indices linked to a testing frame, per-tier pair counts):
    a (testing, training) pair is linked when it satisfies one tier [max long-hash distance, max thumbnail MAD or None],
    the adapter's own near-duplicate rule. Pixels are only read, never stored."""
    ts, tt = _tier_features(test_paths)
    rs, rt = _tier_features(train_paths)
    n_bits = ts.shape[1]
    dist = (n_bits - ts @ rs.T) / (2 * n_bits)
    max_d = max(d for d, _ in tiers)
    linked_test, linked_train, per_tier = set(), set(), {f"{d:g}/{m}": 0 for d, m in tiers}
    for i, j in zip(*np.nonzero(dist <= max_d)):
        d, mad = float(dist[i, j]), float(np.abs(tt[i] - rt[j]).mean())
        hit = [f"{td:g}/{tm}" for td, tm in tiers if d <= td and (tm is None or mad <= tm)]
        if hit:
            linked_test.add(int(i))
            linked_train.add(int(j))
            for k in hit:
                per_tier[k] += 1
    return linked_test, linked_train, per_tier


def near_dup_counts(index: RefIndex, ref_dir: Path, cache_recs: list[dict] | None, workers: int = WORKERS,
                    train: list[dict] | None = None) -> tuple[dict, list[str] | None]:
    """(counts, kept ids). Counts only: testing frames with a training frame inside the adapter's near-duplicate tiers,
    the training frames and the cache's clusters (groups of the official training frames, both holdout sides) holding
    one, and how many of those clusters build_shards' rule drops and keeps. kept ids: the group ids (sorted) of the linked
    clusters that the rule keeps, the training-side identifiers that NEARDUP_IDS lists; None while the testing frames or
    the cache are missing. train: the training-frame records (default training_records())."""
    names = F.images_on_disk(ref_dir)
    if not names:
        return {"testing_frames": 0, "note": "testing frames not on disk (computed only while they exist)"}, None
    train = training_records() if train is None else train
    lt, lr, per_tier = tier_links([str(ref_dir / n) for n in names], [r["image"] for r in train])
    out = {"tiers": [list(t) for t in NEAR_DUP_TIERS], "thumb": NEAR_DUP_THUMB, "testing_frames": len(names),
           "testing_frames_with_a_linked_training_frame": len(lt), "training_frames": len(train),
           "training_frames_linked": len(lr), "linked_pairs_per_tier": per_tier}
    if not cache_recs:
        return out, None
    group_of = {r.get("relpath"): r["group"] for r in cache_recs if r.get("relpath")}
    linked_groups = {group_of[train[j]["relpath"]] for j in lr if train[j]["relpath"] in group_of}
    dd = Deduper(index, workers=workers)
    hit_groups = {cache_recs[i]["group"] for i in dd.hits(cache_recs, dd._hashes(cache_recs))}
    kept = sorted(linked_groups - hit_groups)
    out.update(cache_groups=len(set(group_of.values())), cache_groups_with_a_linked_frame=len(linked_groups),
               of_which_dropped_by_the_rule=len(linked_groups & hit_groups), of_which_kept_by_the_rule=len(kept),
               cache_records_in_linked_groups=sum(r["group"] in linked_groups for r in cache_recs),
               cache_groups_dropped_by_the_rule=len(hit_groups))
    return out, kept


def write_neardup_ids(ids: list[str], path: Path = NEARDUP_IDS) -> dict:
    """Write the ids file of chile_ear_imagery's registry training_exclude (build_shards.apply_exclusions reads 'ids'):
    the group ids of the clusters that hold a frame inside the adapter's near-duplicate tiers of a testing frame and that
    the hash rule keeps. Training-side group ids only (each must be a training relpath, TRAINING_EXCLUDE_PATTERN): no
    testing frame's name, class folder, distance or score is written."""
    if not all(re.fullmatch(TRAINING_EXCLUDE_PATTERN, str(g)) for g in ids):
        raise ValueError(f"{sum(not re.fullmatch(TRAINING_EXCLUDE_PATTERN, str(g)) for g in ids)} ids are not "
                         "chile_ear_imagery training group ids: refused")
    data = {"set": SET_NAME, "entry": F.ENTRY,
            "description": "chile_ear_imagery training clusters (adapter group ids: the smallest relpath of a "
                           "near-duplicate cluster of training frames) that hold a frame inside the adapter's own "
                           "near-duplicate tiers (registry adapter_args.near_dup_tiers) of an official testing frame of "
                           f"the reference set {SET_NAME}, but that build_shards' standard hash rule against that set "
                           "keeps. Dropped as whole groups at shard build by the registry training_exclude (coordinator "
                           "decision 2026-11-28).",
            "derivation": "data_engine/decontam/stage_chile_ear_test.py overlap, while the testing frames were on "
                          "disk (received by data_engine.fetch_lists.chile_ear_test_reference into the reference-only "
                          "folder, then deleted); training-side group ids only",
            "rule": f"docs/compliance.md section 4 ({SET_NAME}, user approval 2026-11-28); whole-group drop",
            "pattern": TRAINING_EXCLUDE_PATTERN, "ids": sorted(set(ids)), "built": time.strftime("%Y-%m-%dT%H:%M:%S")}
    path.write_text(json.dumps(data, indent=1) + "\n")
    return data


def exclusion_check(entry: dict | None = None, recs: list[dict] | None = None, ids_file: Path = NEARDUP_IDS) -> dict:
    """chile_ear_imagery's registry training_exclude on the compact cache, as build_shards applies it
    (build_shards.apply_exclusions, here on each holdout side): exactly the groups ids_file lists go (raises otherwise).
    Returns {ids, <split>: {records, groups, records_excluded, groups_excluded}}."""
    from data_engine.build_shards import apply_exclusions
    from data_engine.registry.ledger import load_entries
    entry = load_entries()[F.ENTRY] if entry is None else entry
    te = entry.get("training_exclude") or {}
    if te.get("ids_file") != ids_file.name or te.get("pattern") != TRAINING_EXCLUDE_PATTERN:
        raise ValueError(f"{F.ENTRY}: training_exclude is not {{ids_file: {ids_file.name}, pattern: "
                         "TRAINING_EXCLUDE_PATTERN}")
    ids = set(json.loads(ids_file.read_text())["ids"])
    recs = G.cache_split_records(F.ENTRY)[0] if recs is None else recs
    out, gone = {"ids": len(ids)}, set()
    for split in sorted({r["split"] for r in recs or []}):
        part = [r for r in recs if r["split"] == split]
        groups = {r["group"] for r in part}
        kept = apply_exclusions(entry, part, Counter())
        lost = groups - {r["group"] for r in kept}
        gone |= lost
        out[split] = {"records": len(part), "groups": len(groups), "records_excluded": len(part) - len(kept),
                      "groups_excluded": len(lost)}
    if gone != ids:
        raise ValueError(f"training_exclude drops {len(gone)} groups, {len(gone & ids)} of the {len(ids)} listed")
    return out


def training_left(recs: list[dict] | None = None, refs: list[Path] | None = None, workers: int = WORKERS) -> dict:
    """What build_shards keeps of chile_ear_imagery, per holdout side: the registry training_exclude
    (build_shards.apply_exclusions), then the whole-group dedup against every installed reference set (Deduper.filter over
    reference_hashes/*.npz; build_shards refuses to start while a registered set is missing). Kept counts only:
    {reference_sets, <split>: {records, groups, of_records, of_groups}}."""
    from data_engine.build_shards import apply_exclusions, required_reference_sets
    from data_engine.registry.ledger import load_entries
    refs = sorted(B.OUT_DIR.glob("*.npz")) if refs is None else refs
    missing = sorted(required_reference_sets() - {p.stem for p in refs})
    if missing:
        raise SystemExit(f"reference hashes missing for {missing}: build_shards would refuse to start")
    entry = load_entries()[F.ENTRY]
    recs = G.cache_split_records(F.ENTRY)[0] if recs is None else recs
    dd = Deduper(RefIndex.load(refs), workers=workers)
    out = {"reference_sets": len(refs)}
    for split in ("train", "holdout"):
        part = [r for r in recs or [] if r["split"] == split]
        kept = dd.filter(apply_exclusions(entry, part, Counter()))
        out[split] = {"records": len(kept), "groups": len({r["group"] for r in kept}), "of_records": len(part),
                      "of_groups": len({r["group"] for r in part})}
    return out


def overlap(npz: Path = STAGING / f"{SET_NAME}.npz", out: Path | None = OVERLAP_LOG, workers: int = WORKERS,
            ref_dir: Path = F.REF_DIR, ids_out: Path | None = NEARDUP_IDS) -> dict:
    index = RefIndex.load([npz])
    res = {"set": SET_NAME, "npz": str(npz), "npz_sha256": G.sha256_file(npz), "reference_rows": len(index),
           "rule": dict(zip(("long_t", "near_exact", "long_t_dihedral", "near_exact_dihedral"), set_rule(SET_NAME))),
           "candidate_depad_rule": candidate_depad_rule(), "training_frames": score(index, training_records(), workers),
           "chile_ear_cache": {}, "ear_cache": {}}
    recs, how = G.cache_split_records(F.ENTRY)
    res["chile_ear_cache"][F.ENTRY] = _per_split(index, recs, how, workers)
    for eid in ear_entries():
        res["ear_cache"][eid] = _per_split(index, *G.cache_split_records(eid), workers)
    res["near_duplicate_tiers"], kept = near_dup_counts(index, ref_dir, recs, workers)
    if kept is not None and ids_out is not None:            # training-side group ids only (write_neardup_ids)
        write_neardup_ids(kept, ids_out)
        res["near_duplicate_tiers"]["ids_file"] = str(ids_out)
    res["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def sample(npz: Path = STAGING / f"{SET_NAME}.npz", per: int = G.SAMPLE_PER_CACHE, workers: int = WORKERS) -> dict:
    """Collateral estimate for the install: a deterministic random sample of up to `per` records of every compact
    cache, deduplicated against chile_ear_test alone with build_shards' rule (staging.sample). Counts only."""
    return G.sample(npz, SET_NAME, per, workers)


def record(staging: Path, key: str, value) -> None:
    """Merge one result (check, overlap, ...) into the staged json summary."""
    G.record(staging, SET_NAME, key, value)


def overlap_counts(res: dict) -> dict:
    """{'<where>': {records, image_hits, groups_dropped, records_dropped}} of an overlap result (the summary's short
    form)."""
    out = {"training frames": res["training_frames"]}
    for part in ("chile_ear_cache", "ear_cache"):
        for eid, splits in res[part].items():
            out |= {f"{eid} {s}": v for s, v in splits.items() if isinstance(v, dict)}
            if splits.get("records") == 0:
                out[f"{eid}"] = {"records": 0, "read": splits.get("read")}
    keep = ("records", "image_hits", "groups_dropped", "records_dropped", "read")
    return {k: {f: v[f] for f in keep if f in v} for k, v in out.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["build", "check", "overlap", "exclude", "left", "sample", "entry"])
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
    elif a.step == "exclude":
        res = exclusion_check()
        record(staging, "training_exclude", {**res, "ids_file": str(NEARDUP_IDS), "time": now})
        print(json.dumps(res, indent=1))
    elif a.step == "left":
        res = training_left(workers=a.workers)
        record(staging, "training_left", {**res, "time": now})
        print(json.dumps(res, indent=1))
    else:
        res = overlap(npz, workers=a.workers)
        record(staging, "overlap", {"counts": overlap_counts(res), "near_duplicate_tiers": res["near_duplicate_tiers"],
                                    "log": str(OVERLAP_LOG), "time": res["time"]})
        print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
