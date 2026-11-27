"""Stage the reference set idrid_test (docs/compliance.md section 4, user approval 2026-11-27) without registering it.

  uv run python -m data_engine.decontam.stage_idrid_test build     # received images -> STAGING/idrid_test.{npz,json}
  uv run python -m data_engine.decontam.stage_idrid_test check     # the staged npz (+ a re-hash while images exist)
  uv run python -m data_engine.decontam.stage_idrid_test overlap   # IDRiD training images and fundus caches vs the set
  uv run python -m data_engine.decontam.stage_idrid_test control   # positive control on training images only
  uv run python -m data_engine.decontam.stage_idrid_test sample    # a sample of every compact cache vs the staged set
  uv run python -m data_engine.decontam.stage_idrid_test entry     # print the TEST_SPLIT_SETS entry

As for arcade_test (data_engine/decontam/stage_arcade_test.py; the shared steps live in data_engine/decontam/staging.py):
build_shards and build_msv refuse to start while a set registered in build_reference_hashes.TEST_SPLIT_SETS has no .npz
in reference_hashes/, so the set is built from the explicit SPEC (the exact TEST_SPLIT_SETS entry, ENTRY_CODE) into
STAGING by build_reference_hashes.build_test_split_spec: hash_files with every reference variant (raw, depad, nooverlay /
depad_nooverlay when overlay-coloured pixels are found, and the 7 dihedral transforms of each base) and opaque ids keyed
by the image's path below the reference-only folder (the part folder is part of it). Install order:
STAGING/idrid_test.npz into reference_hashes/ first, then the entry.

The images come from data_engine.fetch_lists.idrid_test_reference (reference-only folder REF_DIR). They are deleted by
hand (literal paths) once `check` passes; that module's --confirm-deleted records that none is left, and `check` run
again afterwards copies that record into the summary.

overlap applies build_shards' decision rule exactly (staging.score: Deduper over the staged index, per-row
SET_MATCH_RULES with the dihedral rows, the near-exact rule and the candidate-side de-padded hash; whole-group drops) to:
  - every training image of both parts on disk (raw/idrid/<part>/1. Original Images/a. Training Set; the testing folders
    were never extracted; group = the image, as the registry's group_key: image);
  - the compact-cache records of idrid_segmentation / idrid_dr_grading / idrid_dme_grading when they exist (build_shards
    reads their train split, build_msv their holdout);
  - the compact-cache records of every other colour-fundus training entry of the registry (metadata.submodality 'fundus
    photography'). A hit there is either a false positive of the rule or an IDRiD image re-hosted by that dataset: its
    best distance tells them apart (copies lie below 0.025-0.075, unrelated photographs near the cutoff or above it).
Counts only (docs/compliance.md section 4: hit statistics are logged only as counts), printed and written to OVERLAP_LOG,
with each candidate's nearest long-hash distance to the set; a hit's part is recovered by recomputing the opaque ids of
the 130 member names. overlap also counts the testing images present in both parts (cross_part: the staged rows of one
part matched against the other part's rows), which closes the accounting of the shared pool. control re-runs the same
scoring with one part's TRAINING images as a pseudo reference set against the other part's training images and compares
its hits with the cross-part copies found independently by pixels (pixel_copies); sample estimates what the install
changes elsewhere (a random sample of every compact cache). check, overlap, control and sample merge their counts into
STAGING/idrid_test.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from data_engine.decontam import build_reference_hashes as B
from data_engine.decontam import staging as G
from data_engine.decontam.index import Deduper, RefIndex, candidate_depad_rule, set_rule
from data_engine.fetch_lists import idrid_test_reference as F
from data_engine.fetch_lists import reference_only as R
from data_engine.guard import assert_not_quarantined

SET_NAME = F.SET_NAME
SPEC = ("images", "idrid_segmentation", str(F.REF_DIR), F.IMAGE_GLOB)
ENTRY_CODE = '''    # IDRiD official testing-set images (docs/compliance.md section 4, user approval 2026-11-27): the 27
    # 'A. Segmentation' and 103 'B. Disease Grading' Set-B fundus images of the approved local archives (IEEE DataPort
    # doi:10.21227/H25W98; images only, never a groundtruth mask or a labels CSV), copied alone into this reference-only
    # folder by `uv run python -m data_engine.fetch_lists.idrid_test_reference`, hashed, then deleted by hand
    # (`... --confirm-deleted` checks it). The two parts share photographs under different numbering, so a training
    # image of one part can be a testing image of the other. Measured 2026-11-27 (data_engine/decontam/
    # stage_idrid_test.py, staged in reference_hashes_staging/; counts only): 3 of the 54 segmentation training images
    # are copies (long-hash distance < 0.025) of 3 grading testing images, and 18 of the 413 grading training images
    # are copies of 16 testing images (15 segmentation, 1 grading: a duplicate across the official grading split). The
    # standard rule also drops 11 + 161 other IDRiD photographs (distance 0.2-0.275) and 2 by near-exact 64-bit hashes;
    # its training-only positive control (one part's training images as the reference) finds all 42 cross-part copies
    # (distance <= 0.022) and also hits 7 + 81 other photographs of the one camera, field and mask (none closer than
    # 0.119). No image of the other colour-fundus training sets matches (nearest distance >= 0.299). IDRiD enters
    # training only after the dedup against this set.
    "idrid_test": ("images", "idrid_segmentation", "/home/prachh/work/mmbu/raw/idrid/_reference_only/idrid_test",
                   "*/1. Original Images/b. Testing Set/*.jpg"),
'''
STAGING = G.STAGING
OVERLAP_LOG = Path("/home/prachh/work/mmbu/logs/idrid_test_overlap.json")
WORKERS = 4                              # shared node: at most 4 hashing processes
TRAIN_FOLDER = "1. Original Images/a. Training Set"
FUNDUS_SUBMODALITY = "fundus photography"
# Pixel ground truth of the positive control (training images only): grayscale thumbnails of the 4288 x 2848 photographs
# (JPEG draft decode, box filter); the same photograph in both training folders differs by JPEG re-encoding only. On
# the 54 x 413 training pairs (2026-11-27): 42 pairs within 0.65 grey levels (3 of them byte-identical), the next pair at
# 2.55, every other pair above 4.6; PIXEL_COPY_MAD lies in that gap.
PIXEL_THUMB = (192, 128)
PIXEL_COPY_MAD = 1.5
MAD_BANDS = ((PIXEL_COPY_MAD, f"<={PIXEL_COPY_MAD} (copy)"), (4.0, f"{PIXEL_COPY_MAD}-4"), (8.0, "4-8"),
             (float("inf"), ">8"))


def expected_ids() -> dict[str, str]:
    """{opaque id: part} of the 130 testing images: hash_files keys an image by its path below REF_DIR, which is its
    member name."""
    return {B._opaque(SET_NAME, n): F.LABELS[n.split("/")[0]] for n in F.member_names()}


def check_npz(npz: Path) -> dict:
    """Hash-only checks of a staged idrid_test npz (staging.check_npz): exactly the 130 expected ids (per_part:
    segmentation 27, grading 103) with every reference variant. Raises ValueError on the first failure."""
    return G.check_npz(npz, SET_NAME, expected_ids(), label="part")


def rehash_check(npz: Path, ref_dir: Path = F.REF_DIR, workers: int = 1) -> dict:
    """While the images are on disk: re-hash every image (hash_image, reference=True: the builder's call) and compare
    with its npz rows (variant names, pHash, dHash, long hash). A full-size IDRiD photograph takes ~9 s for its 25
    reference variants, so `check` re-hashes with its --workers to keep the images on disk for less time."""
    return G.rehash_check(npz, SET_NAME, ref_dir, F.images_on_disk(ref_dir), F.member_names(), workers=workers)


def build(out_dir: Path = STAGING, workers: int = WORKERS) -> dict:
    """Hash the received images into out_dir/idrid_test.npz (never the live reference_hashes/) and write the json
    summary beside it."""
    return G.build(SET_NAME, SPEC, expected_ids(), out_dir, workers, label="part",
                   extra={"registry": list(F.ENTRIES), "archives": F.archive_identity(),
                          "images_per_part": {F.LABELS[p]: len(F.member_names(p)) for p in F.PARTS}},
                   entry_code=ENTRY_CODE)


# ---- overlap -------------------------------------------------------------------------------------------------------
def score(index: RefIndex, records: list[dict], workers: int = WORKERS, groups: dict[str, str] | None = None,
          hashes: list | None = None) -> dict:
    """build_shards' dedup on `records` with attribution (staging.score): hits per reference part (groups: {ref id:
    part}, default expected_ids()), best distances, rotation / flip-only hits, the nearest-distance histogram."""
    return G.score(index, records, expected_ids() if groups is None else groups, workers, label="part",
                   hashes=hashes)


def training_records() -> dict[str, list[dict]]:
    """{'<part>/train': records} of every training image on disk (raw/idrid/<part folder>/1. Original Images/a. Training
    Set/*.jpg). group = the image (registry group_key: image), keyed by its path below raw/idrid."""
    out = {}
    for part, label in F.LABELS.items():
        d = F.GROUP_DIR / part / TRAIN_FOLDER
        assert_not_quarantined(d)
        eid = F.PARTS[part][1][0]
        out[f"{label}/train"] = [{"dataset_id": eid, "group": p.relative_to(F.GROUP_DIR).as_posix(), "image": str(p)}
                                 for p in sorted(d.glob("*.jpg"))]
    return out


def fundus_entries(entries: dict | None = None) -> list[str]:
    """Registry training entries of colour fundus photographs (metadata.submodality 'fundus photography') other than
    IDRiD's own."""
    from data_engine.registry.ledger import load_entries
    entries = load_entries() if entries is None else entries
    return sorted(eid for eid, e in entries.items()
                  if (e.get("metadata") or {}).get("submodality") == FUNDUS_SUBMODALITY
                  and e.get("role", "train") == "train" and eid not in F.ENTRIES)


def cache_split_records(eid: str) -> tuple[list[dict] | None, str]:
    """(records, how they were read) of the entry's compact cache: as build_shards reads them (staging.cache_records)
    when the cache matches this checkout's registry entry, else straight from its records.jsonl (a cache built from an
    entry or adapter edited in another worktree); (None, 'no cache') without one."""
    from data_engine.adapters.core import AdapterError, compact_root
    d = compact_root() / eid
    if not (d / "manifest.json").exists() or not (d / "records.jsonl").exists():
        return None, "no cache"
    try:
        return G.cache_records(eid), "iter_dataset (compact)"
    except (AdapterError, KeyError) as e:
        recs = []
        with open(d / "records.jsonl") as f:
            for ln in f:
                r = json.loads(ln)
                recs.append({"dataset_id": eid, "group": str(r.get("group")), "split": str(r.get("split")),
                             "image": str(d / r["image"])})
        return recs, f"records.jsonl ({type(e).__name__}: {str(e)[:120]})"


def _per_split(index: RefIndex, recs: list[dict] | None, how: str, workers: int) -> dict:
    if recs is None:
        return {"records": 0, "read": how}
    part = {"records": len(recs), "read": how}
    for split in sorted({r["split"] for r in recs}):
        part[split] = score(index, [r for r in recs if r["split"] == split], workers)
    return part


def cross_part(npz: Path) -> dict:
    """Testing images present in both parts, from the staged hashes alone: each part's images as candidates (their raw
    row, plus their depad row when depad cropped something, as Deduper hashes a candidate: hashing.candidate_hashes)
    matched against the other part's rows with build_shards' rule (staging.detail). Counts only."""
    z = np.load(npz, allow_pickle=False)
    rows, part = G.rows_by_id(z), expected_ids()
    ref_part = np.array([part[r] for r in z["ref_id"].tolist()])
    out = {}
    for cand, ref in (("segmentation", "grading"), ("grading", "segmentation")):
        sel = ref_part == ref
        index = RefIndex(z["ph"][sel], z["dh"][sel], z["lh"][sel], z["ref_set"][sel], z["ref_id"][sel],
                         z["variant"][sel].astype(str))
        hs = []
        for rid, v in sorted(rows.items()):
            if part[rid] != cand:
                continue
            row = lambda var: (var, int(z["ph"][v[var]]), int(z["dh"][v[var]]), z["lh"][v[var]])     # noqa: E731
            hs.append((*row("raw"), [row("depad")] if "depad@r90" in v else []))
        det = G.detail(index, hs)
        bands = Counter()
        for h, d in zip(hs, det):
            if d:
                rws = sorted(d["rows"])
                dist = index.long_distances(np.stack([h[3]] + [x[3] for x in h[4]]))[:, rws]
                bands[G.band(float(np.minimum(dist, 1.0 - dist).min()))] += 1
        near = G.nearest(index, hs)
        out[f"{cand} testing images vs {ref} testing rows"] = {
            "candidates": len(hs), "image_hits": sum(d is not None for d in det), "hits_by_best_distance": dict(bands),
            "nearest_distance": G.hist(near), "nearest_distance_min": round(float(near.min()), 4) if len(near) else None}
    return out


def overlap(npz: Path = STAGING / f"{SET_NAME}.npz", out: Path | None = OVERLAP_LOG, workers: int = WORKERS) -> dict:
    index = RefIndex.load([npz])
    res = {"set": SET_NAME, "npz": str(npz), "npz_sha256": G.sha256_file(npz), "reference_rows": len(index),
           "rule": dict(zip(("long_t", "near_exact", "long_t_dihedral", "near_exact_dihedral"), set_rule(SET_NAME))),
           "candidate_depad_rule": candidate_depad_rule(), "training_images": {}, "idrid_cache": {}, "fundus_cache": {},
           "testing_images_in_both_parts": cross_part(npz)}
    for key, recs in training_records().items():
        res["training_images"][key] = score(index, recs, workers)
    for eid in F.ENTRIES:
        res["idrid_cache"][eid] = _per_split(index, *cache_split_records(eid), workers)
    for eid in fundus_entries():
        res["fundus_cache"][eid] = _per_split(index, *cache_split_records(eid), workers)
    res["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")
    return res


# ---- positive control (training images only) ---------------------------------------------------------------------------
def thumbnail(path: str) -> np.ndarray:
    """Grayscale PIXEL_THUMB thumbnail (float32, flattened) of one photograph."""
    with Image.open(path) as im:
        im.draft("L", (PIXEL_THUMB[0] * 2, PIXEL_THUMB[1] * 2))     # JPEG DCT scaling, never below 2x the thumbnail
        return np.asarray(im.convert("L").resize(PIXEL_THUMB, Image.BOX), dtype=np.float32).ravel()


def pixel_copies(seg: list[str], grd: list[str], workers: int = WORKERS) -> dict:
    """Cross-part copies found by pixels, independently of the perceptual hashes: the mean absolute grey-level
    difference of the thumbnails of every (segmentation, grading) training pair; a pair within PIXEL_COPY_MAD is the
    same photograph. Returns {'best_mad': {path: smallest MAD to the other part}, 'copies': {path: has a copy},
    'summary': counts}."""
    from data_engine.adapters.custom.brats2021 import mp_context      # fork, or forkserver beside other threads
    from data_engine.download import _hash
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=mp_context()) as ex:
            ts = np.stack(list(ex.map(thumbnail, seg, chunksize=8)))
            tg = np.stack(list(ex.map(thumbnail, grd, chunksize=8)))
    else:
        ts, tg = np.stack([thumbnail(p) for p in seg]), np.stack([thumbnail(p) for p in grd])
    mad = np.stack([np.abs(tg - t).mean(axis=1) for t in ts])                # [len(seg), len(grd)]
    best = {**dict(zip(seg, mad.min(axis=1).tolist())), **dict(zip(grd, mad.min(axis=0).tolist()))}
    within = mad <= PIXEL_COPY_MAD
    sha_s, sha_g = Counter(_hash(Path(p), "sha256") for p in seg), Counter(_hash(Path(p), "sha256") for p in grd)
    copy_mad = mad[within]
    return {"best_mad": best, "copies": {p: bool(m <= PIXEL_COPY_MAD) for p, m in best.items()},
            "summary": {"thumbnail": list(PIXEL_THUMB), "mad_threshold": PIXEL_COPY_MAD, "pairs": int(mad.size),
                        "pairs_within": int(within.sum()), "segmentation_images_with_a_copy": int(within.any(1).sum()),
                        "grading_images_with_a_copy": int(within.any(0).sum()),
                        "byte_identical_pairs": sum(min(n, sha_g[h]) for h, n in sha_s.items()),
                        "copy_mad_max": round(float(copy_mad.max()), 3) if copy_mad.size else None,
                        "smallest_mad_above_threshold": round(float(mad[~within].min()), 3) if (~within).any() else None,
                        "smallest_mads_above_threshold": [round(float(m), 3) for m in np.sort(mad[~within])[:3]],
                        "best_mad_per_segmentation_image": _mad_hist(mad.min(axis=1)),
                        "best_mad_per_grading_image": _mad_hist(mad.min(axis=0))}}


def _mad_band(m: float) -> str:
    return next(name for cut, name in MAD_BANDS if m <= cut)


def _mad_hist(ms) -> dict:
    return dict(Counter(_mad_band(float(m)) for m in ms))


def control(workers: int = WORKERS) -> dict:
    """Positive control on TRAINING images only (no test material): one part's training images, hashed by
    build_test_split_spec exactly like idrid_test (kind 'images', all reference variants, the '*' rule), are a pseudo
    reference set for the other part's training images, scored by score(). The known cross-part copies are the pixel
    copies (pixel_copies: the same photograph in both training folders); the rule must hit every one of them, and its
    other hits are binned by the candidate's best pixel MAD to the pseudo reference (1.5-4: near-identical photographs,
    above: other photographs, i.e. false positives). The nearest raw-hash distance of the farthest copy and of the
    nearest other image, and the hits of long-hash-only set rules at the cutoffs SWEEP (sweep), are the training-only
    calibration a set-specific SET_MATCH_RULES entry would need. The pseudo sets live in a temporary folder below
    build_reference_hashes.SCRATCH, removed afterwards."""
    import tempfile
    recs = training_records()
    pix = pixel_copies([r["image"] for r in recs["segmentation/train"]], [r["image"] for r in recs["grading/train"]],
                       workers)
    res = {"pixel_copies": pix["summary"]}
    folder = {label: part for part, label in F.LABELS.items()}
    B.SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="idrid_test_control_", dir=B.SCRATCH) as tmp:
        for ref, cand in (("grading", "segmentation"), ("segmentation", "grading")):
            name, glob = f"control_{ref}_train", f"{folder[ref]}/{TRAIN_FOLDER}/*.jpg"
            info = B.build_test_split_spec(name, ("images", F.PARTS[folder[ref]][1][0], str(F.GROUP_DIR), glob),
                                           out_dir=Path(tmp), workers=workers)
            groups = {B._opaque(name, Path(r["image"]).relative_to(F.GROUP_DIR).as_posix()): ref
                      for r in recs[f"{ref}/train"]}
            index = RefIndex.load([Path(tmp) / f"{name}.npz"])
            cands = recs[f"{cand}/train"]
            dd = Deduper(index, workers=workers)
            hs = dd._hashes(cands)
            hits = dd.hits(cands, hs)
            known = {i for i, r in enumerate(cands) if pix["copies"][r["image"]]}
            near = G.nearest(index, hs)                     # one distance per readable candidate (ok)
            ok = [i for i, h in enumerate(hs) if h is not None]
            is_copy = np.array([i in known for i in ok], dtype=bool)
            res[f"{cand}/train vs {ref}/train"] = {
                "reference_images": info["images"], "reference_rows": info["rows"], "known_copies": len(known),
                "known_copies_hit": len(known & hits), "known_copies_missed": len(known - hits),
                "hits_without_a_pixel_copy": len(hits - known),
                "hits_without_a_pixel_copy_by_best_mad": _mad_hist(pix["best_mad"][cands[i]["image"]]
                                                                   for i in sorted(hits - known)),
                "known_copy_nearest_max": round(float(near[is_copy].max()), 4) if is_copy.any() else None,
                "other_nearest_min": round(float(near[~is_copy].min()), 4) if (~is_copy).any() else None,
                "long_hash_only_rules": sweep(index, name, cands, hs, known),
                **score(index, cands, workers, groups, hashes=hs)}
    return res


SWEEP = (0.05, 0.1, 0.12, 0.15, 0.2, 0.25, 0.275)


def sweep(index: RefIndex, set_name: str, records: list[dict], hs: list, known: set[int]) -> dict:
    """What a set-specific rule {long_t: t, near_exact: False} (the form of SET_MATCH_RULES msd01_test) would hit at each
    cutoff of SWEEP, applied exactly as build_shards would (RefIndex.match per row, the candidate-side de-padded hash
    capped by candidate_depad_rule): {t: {known_copies_hit, other_hits}}. Training images only (control)."""
    out = {}
    for t in SWEEP:
        idx = RefIndex(index.ph, index.dh, index.lh, index.ref_set, index.ref_id, index.variant,
                       rules={set_name: {"long_t": t, "near_exact": False}})
        hits = Deduper(idx).hits(records, hs)
        out[f"{t:g}"] = {"known_copies_hit": len(hits & known), "other_hits": len(hits - known)}
    return out


def sample(npz: Path = STAGING / f"{SET_NAME}.npz", per: int = G.SAMPLE_PER_CACHE, workers: int = WORKERS) -> dict:
    """Collateral estimate for the install: a deterministic random sample of up to `per` records of every compact
    cache, deduplicated against idrid_test alone with build_shards' rule (staging.sample). Counts only."""
    return G.sample(npz, SET_NAME, per, workers)


def record(staging: Path, key: str, value) -> None:
    """Merge one result (check, overlap, ...) into the staged json summary."""
    G.record(staging, SET_NAME, key, value)


def overlap_counts(res: dict) -> dict:
    """{'<where>': {records, image_hits, records_dropped}} of an overlap result (the summary's short form)."""
    out = {f"training images {k}": v for k, v in res["training_images"].items()}
    for part in ("idrid_cache", "fundus_cache"):
        for eid, splits in res[part].items():
            out |= {f"{eid} {s}": v for s, v in splits.items() if isinstance(v, dict)}
            if splits.get("records") == 0:
                out[f"{eid}"] = {"records": 0, "read": splits.get("read")}
    keep = ("records", "image_hits", "records_dropped", "read")
    return {k: {f: v[f] for f in keep if f in v} for k, v in out.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["build", "check", "overlap", "control", "sample", "entry"])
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
    elif a.step == "control":
        res = control(a.workers)
        record(staging, "positive_control", {**res, "time": now})
        print(json.dumps(res, indent=1))
    elif a.step == "sample":
        res = sample(npz, a.per_cache, a.workers)
        record(staging, "collateral_sample", res)
        print(json.dumps(res, indent=1))
    else:
        res = overlap(npz, workers=a.workers)
        record(staging, "overlap", {"counts": overlap_counts(res),
                                    "testing_images_in_both_parts": res["testing_images_in_both_parts"],
                                    "log": str(OVERLAP_LOG), "time": res["time"]})
        print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
