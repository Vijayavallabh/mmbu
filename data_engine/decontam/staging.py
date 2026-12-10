"""Shared steps of the reference-set stagers (data_engine/decontam/stage_arcade_test.py, stage_idrid_test.py).

An 'images' test-split set (build_reference_hashes.TEST_SPLIT_SETS kind 'images') is built from its explicit spec into
STAGING by build_reference_hashes.build_test_split_spec without being registered, checked (hash-only npz checks, and an
exact re-hash while the received images are on disk), and measured with build_shards' decision rule: Deduper over the
staged index (per-row rules of build_reference_hashes.SET_MATCH_RULES, i.e. the '*' rule unless the set gets its own,
with the dihedral rows, the near-exact rule and the candidate-side de-padded hash; whole-group drops). A hit is
attributed to a reference group (an ARCADE objective, an IDRiD part) by recomputing the opaque ids of the member names;
no name or pixel is stored with the hashes. Counts only (docs/compliance.md section 4: hit statistics are logged only as
counts), with each candidate's nearest folded long-hash distance to the set.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from data_engine.decontam import build_reference_hashes as B
from data_engine.decontam.hashing import DIHEDRAL, hash_image
from data_engine.decontam.index import Deduper, RefIndex, candidate_depad_rule, set_rule
from data_engine.guard import assert_not_quarantined

STAGING = Path("/home/prachh/work/mmbu/reference_hashes_staging")
NPZ_KEYS = ["dh", "lh", "ph", "ref_id", "ref_set", "variant"]
# best-distance bands of a hit (folded long-hash distance); 0.275 is the standard cutoff (SET_MATCH_RULES '*'), and a
# hit above it came from the near-exact 64-bit rule
BANDS = ((0.025, "<0.025"), (0.075, "0.025-0.075"), (0.15, "0.075-0.15"), (0.2, "0.15-0.2"), (0.275 + 1e-9, "0.2-0.275"))
NEAREST_EDGES = (0.0, 0.025, 0.075, 0.15, 0.2, 0.275, 0.3, 0.33, 0.35, 0.4, 0.45, 1.0)
SAMPLE_PER_CACHE = 40


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def load_npz(npz: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    """(member names, {name: array}) of an npz, every array read once. An NpzFile reads and inflates a member again on
    each access, so the per-image loops of check_npz and rehash_check re-read the whole file per image: about 30 MB per
    image, i.e. about an hour for check_npz and four hours for rehash_check on the 10,873 tiles of tang2019_test
    (2026-12-10). The checks themselves are unchanged."""
    with np.load(npz, allow_pickle=False) as f:
        return list(f.files), {k: f[k] for k in f.files}


def rows_by_id(z) -> dict[str, dict[str, int]]:
    """{opaque id: {variant: row}} of an npz (raises on a duplicate (id, variant) row)."""
    out: dict[str, dict[str, int]] = defaultdict(dict)
    for k, (rid, var) in enumerate(zip(z["ref_id"].tolist(), z["variant"].tolist())):
        if var in out[rid]:
            raise ValueError(f"duplicate row {rid} / {var}")
        out[rid][var] = k
    return out


def check_npz(npz: Path, set_name: str, expected: dict[str, str], label: str = "group") -> dict:
    """Hash-only checks of a staged image-set npz: keys and dtypes, one set name, exactly the expected ids (expected:
    {opaque id: reference group}), and per image every reference variant: raw, depad and the 7 dihedral rows of raw;
    all 7 dihedral rows of depad or none, and none only when depad equals raw (no crop: equal hashes); nooverlay,
    depad_nooverlay and its 7 dihedral rows together or not at all; no other variant. Raises ValueError on the first
    failure. The images per group are reported as per_<label>."""
    files, z = load_npz(npz)
    if sorted(files) != NPZ_KEYS:
        raise ValueError(f"npz keys {sorted(files)}")
    n = len(z["ph"])
    if not (z["ph"].dtype == z["dh"].dtype == np.uint64 and z["lh"].dtype == np.uint8 and z["lh"].shape == (n, 128)
            and len(z["dh"]) == len(z["ref_id"]) == len(z["ref_set"]) == len(z["variant"]) == n):
        raise ValueError("npz arrays: wrong dtype or shape")
    if set(z["ref_set"].tolist()) != {set_name}:
        raise ValueError(f"ref_set {sorted(set(z['ref_set'].tolist()))}")
    rows = rows_by_id(z)
    if set(rows) != set(expected):
        raise ValueError(f"{len(rows)} ids, {len(set(expected) - set(rows))} expected ids missing, "
                         f"{len(set(rows) - set(expected))} unexpected")
    ops = set(DIHEDRAL)
    pattern, per_group = Counter(), Counter(expected[r] for r in rows)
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
    return {"npz": str(npz), "rows": n, "images": len(rows), f"per_{label}": dict(per_group),
            "variant_rows": dict(Counter(z["variant"].tolist())), "images_by_variant_pattern": dict(pattern),
            "rows_per_image": dict(Counter(len(v) for v in rows.values()))}


def _rehash_one(path: str) -> list[tuple]:
    with Image.open(path) as im:
        im.load()
        return hash_image(im, reference=True)


def rehash_check(npz: Path, set_name: str, ref_dir: Path, names: list[str], expected: list[str],
                 noun: str = "images", workers: int = 1) -> dict:
    """While the received images are on disk: `names` (paths below ref_dir) must be exactly `expected`; every image is
    re-hashed (hash_image, reference=True: the builder's call; `workers` processes) and compared with its npz rows
    (variant names, pHash, dHash, long hash)."""
    _, z = load_npz(npz)
    rows = rows_by_id(z)
    if list(names) != sorted(expected):
        raise ValueError(f"{len(names)} {noun} on disk below {ref_dir}, expected {len(expected)}")
    paths = [str(ref_dir / name) for name in names]
    if workers > 1 and len(paths) > 1:
        from data_engine.adapters.custom.brats2021 import mp_context      # fork, or forkserver beside other threads
        with ProcessPoolExecutor(workers, mp_context=mp_context()) as ex:
            hashed = list(ex.map(_rehash_one, paths, chunksize=1))
    else:
        hashed = [_rehash_one(p) for p in paths]
    for name, got in zip(names, hashed):
        v = rows[B._opaque(set_name, name)]
        if [g[0] for g in got] != sorted(v, key=v.get):
            raise ValueError(f"{name}: variants differ from the npz")
        for var, ph, dh, lh in got:
            k = v[var]
            if int(z["ph"][k]) != ph or int(z["dh"][k]) != dh or not np.array_equal(z["lh"][k], lh):
                raise ValueError(f"{name} / {var}: hashes differ from the npz")
    return {f"{noun}_rehashed": len(names), "rows_equal": True}


def build(set_name: str, spec: tuple, expected: dict[str, str], out_dir: Path = STAGING, workers: int = 4,
          label: str = "group", extra: dict | None = None, entry_code: str = "") -> dict:
    """Hash the received images into out_dir/<set_name>.npz (never the live reference_hashes/) with
    build_test_split_spec, check it (check_npz) and write the json summary beside it (extra: set-specific fields)."""
    if out_dir.resolve() == B.OUT_DIR.resolve():
        raise SystemExit("staging only: the npz is installed into reference_hashes/ by the coordinator")
    assert_not_quarantined(out_dir)
    t0 = time.time()
    res = B.build_test_split_spec(set_name, spec, out_dir=out_dir, workers=workers)
    npz = out_dir / f"{set_name}.npz"
    t, near, td, near_d = set_rule(set_name)
    summary = {**res, "spec": list(spec), **(extra or {}), **check_npz(npz, set_name, expected, label),
               "npz_bytes": npz.stat().st_size, "npz_sha256": sha256_file(npz),
               "match_rule_when_registered": {"long_t": t, "near_exact": near, "long_t_dihedral": td,
                                              "near_exact_dihedral": near_d, "source": "SET_MATCH_RULES '*'"
                                              if set_name not in B.SET_MATCH_RULES else f"SET_MATCH_RULES {set_name}"},
               "candidate_depad_rule": candidate_depad_rule(), "test_split_sets_entry": entry_code,
               "install": f"1. copy {set_name}.npz into {B.OUT_DIR}/; 2. add the TEST_SPLIT_SETS entry "
                          "(test_split_sets_entry)",
               "built": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": round(time.time() - t0, 1), "workers": workers}
    (out_dir / f"{set_name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


# ---- build_shards' decision rule with attribution -----------------------------------------------------------------
def detail(index: RefIndex, hs: list) -> list[dict | None]:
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


def band(d: float) -> str:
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


def hist(d: np.ndarray) -> dict:
    h, _ = np.histogram(d, bins=NEAREST_EDGES)
    return {f"{NEAREST_EDGES[k]:.3f}-{NEAREST_EDGES[k + 1]:.3f}": int(h[k]) for k in range(len(h)) if h[k]}


def score(index: RefIndex, records: list[dict], groups: dict[str, str], workers: int = 4, label: str = "group",
          noun: str = "images", hashes: list | None = None) -> dict:
    """build_shards' dedup on `records` (Deduper.filter: image hits, whole-group drops) plus, per hit, the reference
    groups matched (groups: {ref id: group}; 'both' when rows of two groups match), the best folded long-hash distance
    to the matched rows and whether only rotation / flip rows matched, the reference images with a copy below 0.025
    (test_<noun>_with_a_copy_below_0.025, per group), and the histogram of every candidate's nearest distance to the set.
    hashes: the records' Deduper._hashes, when the caller has them already. Counts only."""
    if not records:
        return {"records": 0}
    dd = Deduper(index, workers=workers)
    hs = dd._hashes(records) if hashes is None else hashes
    hits = dd.hits(records, hs)
    det = detail(index, hs)
    if {i for i, d in enumerate(det) if d} != hits:
        raise RuntimeError("attribution disagrees with Deduper.hits")
    dd._hashes = lambda recs: hs              # Deduper.filter decides on the same hashes (no second decode)
    kept = dd.filter(records)
    ids, variants = index.ref_id.astype(str), index.variant.astype(str)
    by_group, bands, via = Counter(), Counter(), Counter()
    copies = {g: set() for g in sorted(set(groups.values()))}
    dihedral_only = 0
    for i in sorted(hits):
        h, rows = hs[i], sorted(det[i]["rows"])
        gs = {groups[ids[r]] for r in rows}
        by_group["both" if len(gs) > 1 else next(iter(gs))] += 1
        lhs = np.stack([h[3]] + [v[3] for v in (h[4] if len(h) > 4 else [])])
        dist = index.long_distances(lhs)[:, rows]
        dist = np.minimum(dist, 1.0 - dist).min(axis=0)               # per matched row, best candidate hash
        bands[band(float(dist.min()))] += 1
        via["+".join(sorted(det[i]["via"]))] += 1
        dihedral_only += all("@" in variants[r] for r in rows)
        for r, d in zip(rows, dist):
            if d < BANDS[0][0]:
                copies[groups[ids[r]]].add(ids[r])
    near = nearest(index, hs)
    return {"records": len(records), "image_hits": len(hits), "unreadable": sum(h is None for h in hs),
            "groups_dropped": dd.stats["groups_dropped"], "records_dropped": dd.stats["records_dropped"],
            "records_kept": len(kept), f"hits_by_reference_{label}": dict(by_group),
            "hits_by_best_distance": dict(bands), "hits_via_candidate_hash": dict(via),
            "hits_on_rotation_flip_rows_only": dihedral_only,
            f"test_{noun}_with_a_copy_below_0.025": {g: len(s) for g, s in copies.items()},
            "nearest_distance": hist(near), "nearest_distance_min": round(float(near.min()), 4) if len(near) else None}


def cache_records(eid: str) -> list[dict]:
    """The entry's records as build_shards / build_msv read them from its verified compact cache."""
    from data_engine.adapters.core import iter_dataset
    from data_engine.download import raw_dir
    from data_engine.registry.ledger import load_entries
    entry = load_entries()[eid]
    return list(iter_dataset(entry, raw_dir(entry), stats=Counter(), source="compact"))


def cache_split_records(eid: str) -> tuple[list[dict] | None, str]:
    """(records, how they were read) of the entry's compact cache: as build_shards reads them (cache_records) when the
    cache matches this checkout's registry entry, else straight from its records.jsonl (a cache built from an entry or
    adapter edited in another worktree, or an entry not merged here); (None, 'no cache') without one. (The stagers after
    stage_idrid_test.py use this shared copy of its cache_split_records.)"""
    from data_engine.adapters.core import AdapterError, compact_root
    d = compact_root() / eid
    if not (d / "manifest.json").exists() or not (d / "records.jsonl").exists():
        return None, "no cache"
    try:
        return cache_records(eid), "iter_dataset (compact)"
    except (AdapterError, KeyError) as e:
        recs = []
        with open(d / "records.jsonl") as f:
            for ln in f:
                r = json.loads(ln)
                recs.append({"dataset_id": eid, "group": str(r.get("group")), "split": str(r.get("split")),
                             "image": str(d / r["image"]), "relpath": r.get("relpath")})
        return recs, f"records.jsonl ({type(e).__name__}: {str(e)[:120]})"


def sample(npz: Path, set_name: str, per: int = SAMPLE_PER_CACHE, workers: int = 4) -> dict:
    """Collateral estimate for the install (every training dataset is deduplicated against every registered set): a
    deterministic random sample of up to `per` records of every compact cache, deduplicated against the staged set
    alone with build_shards' rule. Counts only; a sample, not the full dedup that build_shards runs."""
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
            for k in sorted(random.Random(f"{set_name}:{d.name}").sample(range(len(offsets)), min(per, len(offsets)))):
                f.seek(offsets[k])
                r = json.loads(f.readline())
                recs.append({"dataset_id": d.name, "group": str(r.get("group")), "image": str(d / r["image"])})
    dd = Deduper(index, workers=workers)
    hs = dd._hashes(recs)
    hits = dd.hits(recs, hs)
    near = nearest(index, hs)
    return {"caches": caches, "per_cache": per, "sampled_records": len(recs), "unreadable": sum(h is None for h in hs),
            "image_hits": len(hits), "hits_by_dataset": dict(Counter(recs[i]["dataset_id"] for i in hits)),
            "nearest_distance": hist(near), "nearest_distance_min": round(float(near.min()), 4) if len(near) else None,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S")}


def record(staging: Path, set_name: str, key: str, value) -> None:
    """Merge one result (check, overlap, ...) into the staged json summary staging/<set_name>.json."""
    path = staging / f"{set_name}.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    summary[key] = value
    path.write_text(json.dumps(summary, indent=1) + "\n")
