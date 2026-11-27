"""Stage the reference set arcade_test (docs/compliance.md section 4, user approval 2026-11-26) without registering it.

  uv run python -m data_engine.decontam.stage_arcade_test build     # received frames -> STAGING/arcade_test.{npz,json}
  uv run python -m data_engine.decontam.stage_arcade_test check     # the staged npz (+ an exact re-hash while frames exist)
  uv run python -m data_engine.decontam.stage_arcade_test overlap   # ARCADE train/val and CADICA vs the staged set
  uv run python -m data_engine.decontam.stage_arcade_test control   # positive control on train/val frames only
  uv run python -m data_engine.decontam.stage_arcade_test sample    # a sample of every compact cache vs the staged set
  uv run python -m data_engine.decontam.stage_arcade_test entry     # print the TEST_SPLIT_SETS entry

build_shards and build_msv refuse to start while a set registered in build_reference_hashes.TEST_SPLIT_SETS has no .npz
in reference_hashes/, so the set is built from the explicit SPEC (the exact TEST_SPLIT_SETS entry, ENTRY_CODE) into
STAGING by build_reference_hashes.build_test_split_spec: the hashing functions, variants and parameters of every image
reference set (hash_files: raw, depad, nooverlay / depad_nooverlay when overlays are found, and the 7 dihedral
transforms of each base; opaque ids keyed by the frame's path below the reference-only folder, because both objectives
number their test frames 1..300). Install order: STAGING/arcade_test.npz into reference_hashes/ first, then the entry.

The frames come from data_engine.fetch_lists.arcade_test_reference (reference-only folder REF_DIR). They are deleted by
hand (literal paths) once `check` passes; that module's --confirm-deleted then records that none is left.

overlap applies build_shards' decision rule exactly: data_engine.decontam.index.Deduper over the staged index (per-row
rules of build_reference_hashes.SET_MATCH_RULES, i.e. the '*' rule unless arcade_test gets its own, with the dihedral
rows, the near-exact rule and the candidate-side de-padded hash; whole-group drops). Candidates:
  - every train and val frame of both objectives on disk (raw/arcade/arcade/<objective>/{train,val}/images);
  - the compact-cache records of arcade_syntax and arcade_stenosis (build_shards reads their train split, build_msv
    their holdout; groups are the adapter's near-duplicate clusters);
  - the compact-cache records of cadica_stenosis_grade, another coronary angiography release (a hit there is a false
    positive of the rule).
Counts only (docs/compliance.md section 4: hit statistics are logged only as counts), printed and written to
OVERLAP_LOG, with each candidate's nearest long-hash distance to the set (copies < 0.025, frames of one run 0.075-0.33,
unrelated frames 0.35-0.45). A hit's reference objective is recovered by recomputing the opaque ids of the 600 member
names; no name or pixel is stored with the hashes. control re-runs the same scoring with one objective's val frames as
a pseudo reference set (train and val frames only), which must find the known cross-objective copies; sample estimates
what the install changes elsewhere (a random sample of every compact cache). check, overlap, control and sample merge
their counts into STAGING/arcade_test.json. The steps shared with the other stagers (npz checks, re-hash, decision rule
with attribution, sample, summary) live in data_engine/decontam/staging.py; this module keeps its public functions and
their output keys.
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
from data_engine.decontam.staging import SAMPLE_PER_CACHE, cache_records
from data_engine.decontam.staging import sha256_file as _sha256
from data_engine.fetch_lists import arcade_test_reference as F
from data_engine.guard import assert_not_quarantined

SET_NAME = F.SET_NAME
SPEC = ("images", "arcade_syntax", str(F.REF_DIR), F.FRAME_GLOB)
ENTRY_CODE = '''    # ARCADE official test frames (docs/compliance.md section 4, user approval 2026-11-26): the test folders of both
    # objectives of the approved arcade.zip (Zenodo 10390295; 2 x 300 PNG frames, no annotation), range-fetched alone
    # into this reference-only folder by `uv run python -m data_engine.fetch_lists.arcade_test_reference`, hashed, then
    # deleted by hand (`... --confirm-deleted` checks it). The two objectives share re-exported frames between their
    # train and val folders, so a training frame of one objective could be a test frame of the other; measured
    # 2026-11-27 (data_engine/decontam/stage_arcade_test.py, staged in reference_hashes_staging/): no train or val frame
    # matches this set. ARCADE's training_hold is lifted only after the dedup against it.
    "arcade_test": ("images", "arcade_syntax", "/home/prachh/work/mmbu/raw/arcade/_reference_only/arcade_test",
                    "arcade/*/test/images/*.png"),
'''
STAGING = Path("/home/prachh/work/mmbu/reference_hashes_staging")
OVERLAP_LOG = Path("/home/prachh/work/mmbu/logs/arcade_test_overlap.json")
WORKERS = 4                              # shared node: at most 4 hashing processes
OBJECTIVES = ("syntax", "stenosis")
PER_FOLDER = 300
RAW_ARCADE = F.GROUP_DIR / "arcade"      # the adapter root: <objective>/{train,val}/images/<n>.png
# nearest-distance histogram (staging.NEAREST_EDGES): re-exported copies < 0.025, frames of one run 0.075-0.33, unrelated
# frames 0.35-0.45 (arcade adapter docstring); 0.275 is the standard cutoff


def member_names() -> list[str]:
    return [f"arcade/{obj}/test/images/{n}.png" for obj in OBJECTIVES for n in range(1, PER_FOLDER + 1)]


def expected_ids() -> dict[str, str]:
    """{opaque id: objective} of the 600 test frames: hash_files keys a frame by its path below REF_DIR, which is its
    member name."""
    return {B._opaque(SET_NAME, n): n.split("/")[1] for n in member_names()}


def check_npz(npz: Path) -> dict:
    """Hash-only checks of a staged arcade_test npz (staging.check_npz): exactly the 600 expected ids (300 per
    objective, per_objective) with every reference variant. Raises ValueError on the first failure."""
    return G.check_npz(npz, SET_NAME, expected_ids(), label="objective")


def rehash_check(npz: Path, ref_dir: Path = F.REF_DIR) -> dict:
    """While the frames are on disk: re-hash every frame (hash_image, reference=True: the builder's call) and compare
    with its npz rows (variant names, pHash, dHash, long hash)."""
    return G.rehash_check(npz, SET_NAME, ref_dir, F.frames_on_disk(ref_dir), member_names(), noun="frames")


def build(out_dir: Path = STAGING, workers: int = WORKERS) -> dict:
    """Hash the received frames into out_dir/arcade_test.npz (never the live reference_hashes/) and write the json
    summary beside it."""
    url, size = F.registered_ref()
    return G.build(SET_NAME, SPEC, expected_ids(), out_dir, workers, label="objective",
                   extra={"registry": ["arcade_syntax", "arcade_stenosis"], "archive": url, "archive_bytes": size,
                          "frames_per_objective": PER_FOLDER}, entry_code=ENTRY_CODE)


# ---- overlap -------------------------------------------------------------------------------------------------------
def score(index: RefIndex, records: list[dict], workers: int = WORKERS, objective: dict[str, str] | None = None
          ) -> dict:
    """build_shards' dedup on `records` (staging.score: Deduper.filter, image hits, whole-group drops) plus, per hit,
    the reference objectives matched (objective: {ref id: objective}, default expected_ids()), the best folded long-hash
    distance to the matched rows and whether only rotation / flip rows matched, and the histogram of every candidate's
    nearest distance to the set. Counts only."""
    return G.score(index, records, expected_ids() if objective is None else objective, workers, label="objective",
                   noun="frames")


def frame_records() -> dict[str, list[dict]]:
    """{'<objective>/<split>': records} of every train and val frame on disk (the adapter's folders; test folders are
    never there). group = the frame itself (frame-level counts)."""
    out = {}
    for obj in OBJECTIVES:
        for split in ("train", "val"):
            d = RAW_ARCADE / obj / split / "images"
            assert_not_quarantined(d)
            files = sorted(d.glob("*.png"), key=lambda p: int(p.stem))
            out[f"{obj}/{split}"] = [{"dataset_id": f"arcade_{obj}", "group": p.relative_to(F.GROUP_DIR).as_posix(),
                                      "image": str(p)} for p in files]
    return out


def overlap(npz: Path = STAGING / f"{SET_NAME}.npz", out: Path | None = OVERLAP_LOG, workers: int = WORKERS) -> dict:
    index = RefIndex.load([npz])
    res = {"set": SET_NAME, "npz": str(npz), "npz_sha256": _sha256(npz), "reference_rows": len(index),
           "rule": dict(zip(("long_t", "near_exact", "long_t_dihedral", "near_exact_dihedral"), set_rule(SET_NAME))),
           "candidate_depad_rule": candidate_depad_rule(), "frames": {}, "arcade_cache": {}, "cadica_cache": {}}
    for key, recs in frame_records().items():
        res["frames"][key] = score(index, recs, workers)
    for eid in ("arcade_syntax", "arcade_stenosis", "cadica_stenosis_grade"):
        recs = cache_records(eid)
        part = {"records": len(recs)}
        for split in sorted({r["split"] for r in recs}):
            part[split] = score(index, [r for r in recs if r["split"] == split], workers)
        res["cadica_cache" if eid.startswith("cadica") else "arcade_cache"][eid] = part
    res["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def control(workers: int = WORKERS) -> dict:
    """Positive control on train and val frames only (no test material): the val frames of one objective, hashed by
    build_test_split_spec exactly like arcade_test (kind 'images', all reference variants, the '*' rule), are a pseudo
    reference set for the other objective's train frames, scored by score(); the known re-exported copies
    (arcade_syntax split.notes: stenosis train / syntax val 71, stenosis val / syntax train 18) must be found. The pseudo
    sets live in a temporary folder below build_reference_hashes.SCRATCH, removed afterwards."""
    import tempfile
    frames, res = frame_records(), {}
    B.SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="arcade_test_control_", dir=B.SCRATCH) as tmp:
        for ref_obj, cand in (("syntax", "stenosis/train"), ("stenosis", "syntax/train")):
            name, glob = f"control_{ref_obj}_val", f"arcade/{ref_obj}/val/images/*.png"
            info = B.build_test_split_spec(name, ("images", f"arcade_{ref_obj}", str(F.GROUP_DIR), glob),
                                           out_dir=Path(tmp), workers=workers)
            objective = {B._opaque(name, Path(r["image"]).relative_to(F.GROUP_DIR).as_posix()): ref_obj
                         for r in frames[f"{ref_obj}/val"]}
            index = RefIndex.load([Path(tmp) / f"{name}.npz"])
            res[f"{cand} vs {ref_obj}/val"] = {"reference_images": info["images"], "reference_rows": info["rows"],
                                               **score(index, frames[cand], workers, objective)}
    return res


def sample(npz: Path = STAGING / f"{SET_NAME}.npz", per: int = SAMPLE_PER_CACHE, workers: int = WORKERS) -> dict:
    """Collateral estimate for the install (every training dataset is deduplicated against every registered set): a
    deterministic random sample of up to `per` records of every compact cache, deduplicated against arcade_test alone
    with build_shards' rule (staging.sample). Counts only; a sample, not the full dedup that build_shards runs."""
    return G.sample(npz, SET_NAME, per, workers)


def record(staging: Path, key: str, value) -> None:
    """Merge one result (check, overlap) into the staged json summary."""
    G.record(staging, SET_NAME, key, value)


def overlap_counts(res: dict) -> dict:
    """{'<where>': {records, image_hits, records_dropped}} of an overlap result (the summary's short form)."""
    out = {f"frames {k}": v for k, v in res["frames"].items()}
    for part in ("arcade_cache", "cadica_cache"):
        for eid, splits in res[part].items():
            out |= {f"{eid} {s}": v for s, v in splits.items() if isinstance(v, dict)}
    return {k: {f: v.get(f) for f in ("records", "image_hits", "records_dropped")} for k, v in out.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["build", "check", "overlap", "control", "sample", "entry"])
    ap.add_argument("--staging", default=str(STAGING))
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--per-cache", type=int, default=SAMPLE_PER_CACHE, help="sample: records per compact cache")
    a = ap.parse_args(argv)
    staging = Path(a.staging)
    npz = staging / f"{SET_NAME}.npz"
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    if a.step == "entry":
        print(ENTRY_CODE)
    elif a.step == "build":
        s = build(staging, a.workers)
        print(json.dumps({k: v for k, v in s.items() if k != "test_split_sets_entry"}, indent=1))
    elif a.step == "check":
        res = check_npz(npz)
        if F.frames_on_disk():
            res |= rehash_check(npz)
        else:
            res["frames_rehashed"] = 0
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
        record(staging, "overlap", {"counts": overlap_counts(res), "log": str(OVERLAP_LOG), "time": res["time"]})
        print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
