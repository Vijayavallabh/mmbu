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
their counts into STAGING/arcade_test.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from data_engine.decontam import build_reference_hashes as B
from data_engine.decontam.hashing import DIHEDRAL, hash_image
from data_engine.decontam.index import Deduper, RefIndex, candidate_depad_rule, set_rule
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
NPZ_KEYS = ["dh", "lh", "ph", "ref_id", "ref_set", "variant"]
BANDS = ((0.025, "<0.025"), (0.075, "0.025-0.075"), (0.15, "0.075-0.15"), (0.2, "0.15-0.2"), (0.275 + 1e-9, "0.2-0.275"))
# nearest-distance histogram: re-exported copies < 0.025, frames of one run 0.075-0.33, unrelated frames 0.35-0.45
# (arcade adapter docstring); 0.275 is the standard cutoff
NEAREST_EDGES = (0.0, 0.025, 0.075, 0.15, 0.2, 0.275, 0.3, 0.33, 0.35, 0.4, 0.45, 1.0)
SAMPLE_PER_CACHE = 40


def member_names() -> list[str]:
    return [f"arcade/{obj}/test/images/{n}.png" for obj in OBJECTIVES for n in range(1, PER_FOLDER + 1)]


def expected_ids() -> dict[str, str]:
    """{opaque id: objective} of the 600 test frames: hash_files keys a frame by its path below REF_DIR, which is its
    member name."""
    return {B._opaque(SET_NAME, n): n.split("/")[1] for n in member_names()}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _rows_by_id(z) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = defaultdict(dict)
    for k, (rid, var) in enumerate(zip(z["ref_id"].tolist(), z["variant"].tolist())):
        if var in out[rid]:
            raise ValueError(f"duplicate row {rid} / {var}")
        out[rid][var] = k
    return out


def check_npz(npz: Path) -> dict:
    """Hash-only checks of a staged arcade_test npz: keys and dtypes, one set name, exactly the 600 expected ids (300
    per objective), and per image every reference variant: raw, depad and the 7 dihedral rows of raw; all 7 dihedral
    rows of depad or none, and none only when depad equals raw (no crop: equal hashes); nooverlay, depad_nooverlay and
    its 7 dihedral rows together or not at all; no other variant. Raises ValueError on the first failure."""
    z = np.load(npz, allow_pickle=False)
    if sorted(z.files) != NPZ_KEYS:
        raise ValueError(f"npz keys {sorted(z.files)}")
    n = len(z["ph"])
    if not (z["ph"].dtype == z["dh"].dtype == np.uint64 and z["lh"].dtype == np.uint8 and z["lh"].shape == (n, 128)
            and len(z["dh"]) == len(z["ref_id"]) == len(z["ref_set"]) == len(z["variant"]) == n):
        raise ValueError("npz arrays: wrong dtype or shape")
    if set(z["ref_set"].tolist()) != {SET_NAME}:
        raise ValueError(f"ref_set {sorted(set(z['ref_set'].tolist()))}")
    rows = _rows_by_id(z)
    want = expected_ids()
    if set(rows) != set(want):
        raise ValueError(f"{len(rows)} ids, {len(set(want) - set(rows))} expected ids missing, "
                         f"{len(set(rows) - set(want))} unexpected")
    ops = set(DIHEDRAL)
    pattern, per_obj = Counter(), Counter(want[r] for r in rows)
    for rid, v in rows.items():
        base = {"raw", "depad"} | {f"raw@{op}" for op in ops}
        if not base <= set(v):
            raise ValueError(f"{rid}: missing {sorted(base - set(v))}")
        same = lambda a, b: (z["ph"][v[a]] == z["ph"][v[b]] and z["dh"][v[a]] == z["dh"][v[b]]      # noqa: E731
                             and bool(np.array_equal(z["lh"][v[a]], z["lh"][v[b]])))
        depad_rows = {f"depad@{op}" for op in ops}
        cropped = bool(depad_rows & set(v))          # hashing.variants adds them exactly when depad cropped something
        if cropped and not depad_rows <= set(v):
            raise ValueError(f"{rid}: incomplete depad dihedral rows")
        if not cropped and not same("raw", "depad"):     # an uncropped depad is the raw image: equal hashes
            raise ValueError(f"{rid}: depad differs from raw but has no dihedral rows")
        ov = {"nooverlay", "depad_nooverlay"} | {f"depad_nooverlay@{op}" for op in ops}
        if ov & set(v) and not ov <= set(v):
            raise ValueError(f"{rid}: incomplete overlay-suppressed variants")
        extra = set(v) - base - (depad_rows if cropped else set()) - (ov if ov & set(v) else set())
        if extra:
            raise ValueError(f"{rid}: unexpected variants {sorted(extra)}")
        pattern[("depad_crop" if cropped else "no_crop") + ("+overlay" if ov & set(v) else "")] += 1
    return {"npz": str(npz), "rows": n, "images": len(rows), "per_objective": dict(per_obj),
            "variant_rows": dict(Counter(z["variant"].tolist())), "images_by_variant_pattern": dict(pattern),
            "rows_per_image": dict(Counter(len(v) for v in rows.values()))}


def rehash_check(npz: Path, ref_dir: Path = F.REF_DIR) -> dict:
    """While the frames are on disk: re-hash every frame (hash_image, reference=True: the builder's call) and compare
    with its npz rows (variant names, pHash, dHash, long hash)."""
    z = np.load(npz, allow_pickle=False)
    rows = _rows_by_id(z)
    names = F.frames_on_disk(ref_dir)
    if names != sorted(member_names()):
        raise ValueError(f"{len(names)} frames on disk below {ref_dir}, expected {PER_FOLDER * len(OBJECTIVES)}")
    for name in names:
        with Image.open(ref_dir / name) as im:
            im.load()
            got = hash_image(im, reference=True)
        v = rows[B._opaque(SET_NAME, name)]
        if [g[0] for g in got] != sorted(v, key=v.get):
            raise ValueError(f"{name}: variants differ from the npz")
        for var, ph, dh, lh in got:
            k = v[var]
            if int(z["ph"][k]) != ph or int(z["dh"][k]) != dh or not np.array_equal(z["lh"][k], lh):
                raise ValueError(f"{name} / {var}: hashes differ from the npz")
    return {"frames_rehashed": len(names), "rows_equal": True}


def build(out_dir: Path = STAGING, workers: int = WORKERS) -> dict:
    """Hash the received frames into out_dir/arcade_test.npz (never the live reference_hashes/) and write the json
    summary beside it."""
    if out_dir.resolve() == B.OUT_DIR.resolve():
        raise SystemExit("staging only: the npz is installed into reference_hashes/ by the coordinator")
    assert_not_quarantined(out_dir)
    t0 = time.time()
    res = B.build_test_split_spec(SET_NAME, SPEC, out_dir=out_dir, workers=workers)
    npz = out_dir / f"{SET_NAME}.npz"
    t, near, td, near_d = set_rule(SET_NAME)
    url, size = F.registered_ref()
    summary = {**res, "spec": list(SPEC), "registry": ["arcade_syntax", "arcade_stenosis"], "archive": url,
               "archive_bytes": size, "frames_per_objective": PER_FOLDER, **check_npz(npz),
               "npz_bytes": npz.stat().st_size, "npz_sha256": _sha256(npz),
               "match_rule_when_registered": {"long_t": t, "near_exact": near, "long_t_dihedral": td,
                                              "near_exact_dihedral": near_d, "source": "SET_MATCH_RULES '*'"
                                              if SET_NAME not in B.SET_MATCH_RULES else "SET_MATCH_RULES arcade_test"},
               "candidate_depad_rule": candidate_depad_rule(), "test_split_sets_entry": ENTRY_CODE,
               "install": "1. copy arcade_test.npz into /home/prachh/work/mmbu/reference_hashes/; 2. add the "
                          "TEST_SPLIT_SETS entry (test_split_sets_entry)",
               "built": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": round(time.time() - t0, 1), "workers": workers}
    (out_dir / f"{SET_NAME}.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


# ---- overlap -------------------------------------------------------------------------------------------------------
def _detail(index: RefIndex, hs: list) -> list[dict | None]:
    """Per candidate: None (no hit) or {"rows": matched reference rows, "via": {"raw", "depad"}}, computed exactly as
    Deduper.hits: the raw candidate hashes under each row's set rule, the de-padded crops under candidate_depad_rule."""
    out: list[dict | None] = [None] * len(hs)
    raw = [(i, h[1], h[2], h[3]) for i, h in enumerate(hs) if h is not None]
    extra = [(i, v[1], v[2], v[3]) for i, h in enumerate(hs) if h is not None for v in (h[4] if len(h) > 4 else [])]
    for rows, kw, via in ((raw, {}, "raw"), (extra, candidate_depad_rule(), "depad")):
        if not rows:
            continue
        m = index.match(np.array([r[1] for r in rows], dtype=np.uint64), np.array([r[2] for r in rows], dtype=np.uint64),
                        np.stack([r[3] for r in rows]), **kw)
        for j, hit in enumerate(m):
            if hit:
                d = out[rows[j][0]] or {"rows": set(), "via": set()}
                d["rows"].update(hit)
                d["via"].add(via)
                out[rows[j][0]] = d
    return out


def _band(d: float) -> str:
    for cut, name in BANDS:
        if d < cut:
            return name
    return ">0.275 (near-exact rule)"


def nearest(index: RefIndex, hs: list, block: int = 2048) -> np.ndarray:
    """Per readable candidate: the smallest folded long-hash distance (min(d, 1 - d)) of its raw hash to any row."""
    lh = [h[3] for h in hs if h is not None]
    if not lh:
        return np.zeros(0)
    lh = np.stack(lh)
    out = []
    for s in range(0, len(lh), block):
        d = index.long_distances(lh[s:s + block])
        out.append(np.minimum(d, 1.0 - d).min(axis=1))
    return np.concatenate(out)


def _hist(d: np.ndarray) -> dict:
    h, _ = np.histogram(d, bins=NEAREST_EDGES)
    return {f"{NEAREST_EDGES[k]:.3f}-{NEAREST_EDGES[k + 1]:.3f}": int(h[k]) for k in range(len(h)) if h[k]}


def score(index: RefIndex, records: list[dict], workers: int = WORKERS, objective: dict[str, str] | None = None
          ) -> dict:
    """build_shards' dedup on `records` (Deduper.filter: image hits, whole-group drops) plus, per hit, the reference
    objectives matched (objective: {ref id: objective}, default expected_ids()), the best folded long-hash distance to
    the matched rows and whether only rotation / flip rows matched, and the histogram of every candidate's nearest
    distance to the set. Counts only."""
    if not records:
        return {"records": 0}
    dd = Deduper(index, workers=workers)
    hs = dd._hashes(records)
    hits = dd.hits(records, hs)
    detail = _detail(index, hs)
    if {i for i, d in enumerate(detail) if d} != hits:
        raise RuntimeError("attribution disagrees with Deduper.hits")
    kept = dd.filter(records)
    objective = expected_ids() if objective is None else objective
    ids, variants = index.ref_id.astype(str), index.variant.astype(str)
    by_obj, bands, via = Counter(), Counter(), Counter()
    copies = {o: set() for o in sorted(set(objective.values()))}
    dihedral_only = 0
    for i in sorted(hits):
        h, rows = hs[i], sorted(detail[i]["rows"])
        objs = {objective[ids[r]] for r in rows}
        by_obj["both" if len(objs) > 1 else next(iter(objs))] += 1
        lhs = np.stack([h[3]] + [v[3] for v in (h[4] if len(h) > 4 else [])])
        dist = index.long_distances(lhs)[:, rows]
        dist = np.minimum(dist, 1.0 - dist).min(axis=0)               # per matched row, best candidate hash
        bands[_band(float(dist.min()))] += 1
        via["+".join(sorted(detail[i]["via"]))] += 1
        dihedral_only += all("@" in variants[r] for r in rows)
        for r, d in zip(rows, dist):
            if d < BANDS[0][0]:
                copies[objective[ids[r]]].add(ids[r])
    near = nearest(index, hs)
    return {"records": len(records), "image_hits": len(hits), "unreadable": sum(h is None for h in hs),
            "groups_dropped": dd.stats["groups_dropped"], "records_dropped": dd.stats["records_dropped"],
            "records_kept": len(kept), "hits_by_reference_objective": dict(by_obj),
            "hits_by_best_distance": dict(bands), "hits_via_candidate_hash": dict(via),
            "hits_on_rotation_flip_rows_only": dihedral_only,
            "test_frames_with_a_copy_below_0.025": {o: len(s) for o, s in copies.items()},
            "nearest_distance": _hist(near), "nearest_distance_min": round(float(near.min()), 4) if len(near) else None}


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


def cache_records(eid: str) -> list[dict]:
    """The entry's records as build_shards / build_msv read them from its verified compact cache."""
    from data_engine.adapters.core import iter_dataset
    from data_engine.download import raw_dir
    from data_engine.registry.ledger import load_entries
    entry = load_entries()[eid]
    return list(iter_dataset(entry, raw_dir(entry), stats=Counter(), source="compact"))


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
    with build_shards' rule. Counts only; a sample, not the full dedup that build_shards runs."""
    import random
    from data_engine.adapters.core import compact_root
    index = RefIndex.load([npz])
    recs, caches = [], 0
    for d in sorted(p for p in compact_root().iterdir() if p.is_dir() and not p.name.endswith(".building")):
        rj = d / "records.jsonl"
        if not (d / "manifest.json").exists() or not rj.exists():
            continue
        caches += 1
        with open(rj, "rb") as f:
            offsets, pos = [], 0
            for line in f:
                offsets.append(pos)
                pos += len(line)
            for k in sorted(random.Random(f"{SET_NAME}:{d.name}").sample(range(len(offsets)), min(per, len(offsets)))):
                f.seek(offsets[k])
                r = json.loads(f.readline())
                recs.append({"dataset_id": d.name, "group": str(r.get("group")), "image": str(d / r["image"])})
    dd = Deduper(index, workers=workers)
    hs = dd._hashes(recs)
    hits = dd.hits(recs, hs)
    near = nearest(index, hs)
    return {"caches": caches, "per_cache": per, "sampled_records": len(recs), "unreadable": sum(h is None for h in hs),
            "image_hits": len(hits), "hits_by_dataset": dict(Counter(recs[i]["dataset_id"] for i in hits)),
            "nearest_distance": _hist(near), "nearest_distance_min": round(float(near.min()), 4) if len(near) else None,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S")}


def record(staging: Path, key: str, value) -> None:
    """Merge one result (check, overlap) into the staged json summary."""
    path = staging / f"{SET_NAME}.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    summary[key] = value
    path.write_text(json.dumps(summary, indent=1) + "\n")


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
