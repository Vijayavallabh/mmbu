"""Crop-tolerant check of Lizard's kept source regions against benchmark items (registry lizard: training_hold and
license.needs_human item 3, option (b)). Training side only: this module never fetches, opens or names a benchmark.

  uv run python -m data_engine.decontam.lizard_crop_check query        # region features -> QUERY_NPZ
  uv run python -m data_engine.decontam.lizard_crop_check calibrate    # synthetic positives / negatives -> CALIBRATION_LOG
  uv run python -m data_engine.decontam.lizard_crop_check apply --result <json> [--result <json> ...]   # -> DROP_LIST
  (--workers: processes, at most 5 beside this one)

Why: Lizard's records are 256 px patches, 224 px crops and 96-256 px windows of its source regions (the 69 dpath regions
measure 738-2,145 x 635-2,175 px), cut at 20x from DigestPath tissue images that average 5000 x 5000 px, while a
benchmark item shows its whole source image (or any crop of it) at an unknown scale. Whole-image hashes cannot link the
two, so the regions are matched with local perceptual hashes (data_engine/decontam/crop_match.py), which find an image
inside another at any scale, and either way round.

query: every region of the cohorts the entry keeps (adapter_args.cohorts, minus exclude_sources) is rebuilt from the
release patches (lizard.iter_regions: pixel-identical overlaps pin each layout) and reduced to crop_match.features
(hashes and keypoint geometry; no pixel is written). QUERY_NPZ holds them per region, with the region size and the
crop_match constants used; the reference-hash builder's crop-match mode reads it.

calibrate: TRAINING images only (the regions themselves; never a benchmark image). Positives are built the way a
benchmark would show a region: (a) inside a larger image, downscaled: mosaics of 4-5 regions on a slide-white canvas,
resized by g (MOSAIC_SCALES), optionally with a drawn outline in a saturated colour (a marked area), JPEG-compressed,
and then capped at crop_match.MAX_SIDE like every reference image; (b) a crop of a region (TILE_FRACS of its sides) at
TILE_SCALES. Every other (region, reference) pair is a negative: the same tissue, stain and scanner, so these are hard
negatives. Recall per setting, the localisation of each true match (scale and offset recovered), and the score
distribution of the negatives go to CALIBRATION_LOG (numbers only).

apply: the builder's per-set results (training-side only: each region's best score and the regions at or above the
cutoff) are merged into DROP_LIST (data_engine/fetch_lists/lizard_crop_drop.json: region ids, the pattern for the
registry's training_exclude, counts); the registry then drops every matching region through training_exclude
(build_shards.apply_exclusions), and the training_hold is lifted only after that. apply refuses unless it gets exactly
one result per REQUIRED_SETS reference set (the two sets of the approved check, docs/compliance.md section 4), each for
this entry, from the current QUERY_NPZ and at the current cutoff, with every image of the set read and processed
(unreadable 0, unprocessable 0). Counts only (docs/compliance.md section 4: hit statistics never steer data weighting).
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from data_engine.decontam import crop_match as cm

REPO = Path(__file__).resolve().parents[2]
ENTRY = REPO / "data_engine" / "registry" / "datasets" / "lizard.yaml"
RAW = Path("/home/prachh/work/mmbu/raw/lizard")
QUERY_NPZ = RAW / "_derived" / "crop_check" / "query_features.npz"
CALIBRATION_LOG = Path("/home/prachh/work/mmbu/logs/lizard_crop_calibration.json")
DROP_LIST = REPO / "data_engine" / "fetch_lists" / "lizard_crop_drop.json"
TRAINING_EXCLUDE_PATTERN = r"(?<![0-9A-Za-z_])((?:consep|crag|dpath|glas|pannuke)_\d+)(?![0-9])"
WORKERS = 5
SEED = 20261201
MOSAIC_SIZE = 4
MOSAIC_BG = (242, 242, 242)                  # slide glass around the tissue
MOSAIC_SCALES = (1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.13, 0.1, 0.07, 0.05)
JPEG_QUALITY = 85
EXTRA_QUALITY = ((0.5, 70), (0.25, 70))      # (scale, JPEG quality) settings added without outline
# (scale, degradation) settings added without outline: other resamplers than Lanczos, strong JPEG, grey conversion, a
# gamma change (a benchmark builder may do any of these)
DEGRADE = tuple((g, d) for g in (0.25, 0.1) for d in ("nearest", "bilinear", "jpeg50", "grey", "gamma"))
OUTLINE_COLOURS = ((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0))
OUTLINE_WIDTH = 3
TILE_FRACS = (0.5,)
TILE_SCALES = (1.0, 0.5)


def load_entry() -> dict:
    return yaml.safe_load(ENTRY.read_text())


def kept_regions(entry: dict, raw: Path = RAW) -> dict[str, np.ndarray]:
    """{source region: RGB array} of every region the entry keeps (cohorts with 'keep', minus exclude_sources)."""
    from data_engine.adapters.custom import lizard as L
    a = entry["adapter_args"]
    cohorts = {c for c, v in a["cohorts"].items() if v == "keep"}
    root = raw / a.get("release_dir", L.RELEASE)
    return {src: reg for src, reg, _ in L.iter_regions(root, a["release_check"], cohorts, set(a.get("exclude_sources") or []))}


def region_features(regions: dict[str, np.ndarray]) -> dict[str, cm.Features]:
    """Query side: each region at its own size (no cap, no doubling: a benchmark copy is never larger than 20x), no
    overlay suppression (training images carry no drawn marks)."""
    return {src: cm.features(Image.fromarray(reg), max_side=None, suppress=False, upsample_below=None)
            for src, reg in regions.items()}


CONSTANTS = ("SIGMA0", "INTERVALS", "ASSUMED_BLUR", "CONTRAST_T", "EDGE_R", "MIN_OCTAVE_SIDE", "WIN_SIGMAS", "SAMPLE",
             "HASH_COEFFS", "MAX_PER_OCTAVE", "MAX_SIDE", "UPSAMPLE_BELOW", "OVERLAY_FRAC", "HASH_T", "LOG2_MIN",
             "LOG2_MAX", "LOG2_BIN", "T_BIN", "SCALE_TOL", "POS_TOL_SIGMAS", "POS_TOL_MIN", "TOP_CELLS", "MIN_INLIERS")


def constants() -> dict:
    """The crop_match constants a query file was computed with (the builder's crop-match mode refuses others)."""
    return {k: getattr(cm, k) for k in CONSTANTS}


def save_query(feats: dict[str, cm.Features], path: Path = QUERY_NPZ, entry: str = "lizard") -> dict:
    """QUERY_NPZ: per region its features (hashes and keypoint geometry only), plus the constants used and the entry
    (the builder's crop-match mode runs only under a section 4 approval line that names it)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    names = sorted(feats, key=lambda s: (s.split("_")[0], int(s.split("_")[1])))
    owner = np.concatenate([np.full(len(feats[n]), k, np.int32) for k, n in enumerate(names)])
    arrays = {"entry": np.asarray(entry), "names": np.asarray(names), "owner": owner,
              "xy": np.concatenate([feats[n].xy for n in names]), "sigma": np.concatenate([feats[n].sigma for n in names]),
              "hash": np.concatenate([feats[n].hash for n in names]),
              "sizes": np.asarray([feats[n].size for n in names], np.int64),
              "constants": np.asarray(json.dumps(constants(), sort_keys=True))}
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)
    return {"regions": len(names), "keypoints": int(len(owner)), "path": str(path)}


def load_query(path: Path = QUERY_NPZ) -> dict[str, cm.Features]:
    z = np.load(path, allow_pickle=False)
    names, owner = [str(n) for n in z["names"]], z["owner"]
    out = {}
    for k, n in enumerate(names):
        m = owner == k
        out[n] = cm.Features(z["xy"][m], z["sigma"][m], z["hash"][m], tuple(int(v) for v in z["sizes"][k]))
    return out


# ---- calibration (training images only) --------------------------------------------------------------------------
_W: dict = {}


def _init(regions: dict[str, np.ndarray], feats: dict[str, cm.Features]) -> None:
    names = sorted(feats)
    _W.update(regions=regions, feats=feats, names=names,
              hash=np.concatenate([feats[n].hash for n in names]),
              owner=np.concatenate([np.full(len(feats[n]), k, np.int32) for k, n in enumerate(names)]))


def _jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def mosaic(regions: dict[str, np.ndarray], group: list[str]) -> tuple[Image.Image, dict[str, tuple[int, int]]]:
    """Regions side by side in two rows on a slide-white canvas, 64 px apart; returns the image and each region's
    top-left corner."""
    rows = [group[:(len(group) + 1) // 2], group[(len(group) + 1) // 2:]]
    gap = 64
    widths = [sum(regions[s].shape[1] for s in row) + gap * (len(row) + 1) for row in rows]
    heights = [max((regions[s].shape[0] for s in row), default=0) for row in rows]
    canvas = np.empty((sum(heights) + gap * 3, max(widths), 3), np.uint8)
    canvas[:] = MOSAIC_BG
    where, y = {}, gap
    for row, hgt in zip(rows, heights):
        x = gap
        for s in row:
            h, w = regions[s].shape[:2]
            canvas[y:y + h, x:x + w] = regions[s]
            where[s] = (x, y)
            x += w + gap
        y += hgt + gap
    return Image.fromarray(canvas), where


def _reference(spec: dict) -> tuple[Image.Image, dict[str, tuple[float, float, float]]]:
    """(reference image, {region: (scale, x shift, y shift) of the true transform ref = scale * region + shift})."""
    regions, rng = _W["regions"], np.random.default_rng([SEED, spec["k"]])
    degrade = spec.get("degrade")
    if spec["kind"] == "mosaic":
        img, where = mosaic(regions, spec["group"])
        g = spec["scale"]
        size = (max(1, round(img.width * g)), max(1, round(img.height * g)))
        sx, sy = size[0] / img.width, size[1] / img.height
        img = img.resize(size, {"nearest": Image.NEAREST, "bilinear": Image.BILINEAR}.get(degrade, Image.LANCZOS))
        if degrade == "grey":
            img = img.convert("L").convert("RGB")
        elif degrade == "gamma":
            img = Image.fromarray((255.0 * (np.asarray(img) / 255.0) ** 0.7).round().astype(np.uint8))
        if spec["outline"]:
            draw = ImageDraw.Draw(img)
            for s, (x, y) in where.items():
                h, w = regions[s].shape[:2]
                cx, cy = (x + w * rng.uniform(0.3, 0.7)) * sx, (y + h * rng.uniform(0.3, 0.7)) * sy
                rx, ry = w * sx * rng.uniform(0.15, 0.35), h * sy * rng.uniform(0.15, 0.35)
                colour = OUTLINE_COLOURS[int(rng.integers(len(OUTLINE_COLOURS)))]
                draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), outline=colour, width=OUTLINE_WIDTH)
        truth = {s: ((sx + sy) / 2, x * sx, y * sy) for s, (x, y) in where.items()}
    else:
        reg = regions[spec["region"]]
        h, w = reg.shape[:2]
        tw, th = round(w * spec["frac"]), round(h * spec["frac"])
        x0, y0 = int(rng.integers(0, w - tw + 1)), int(rng.integers(0, h - th + 1))
        img = Image.fromarray(np.ascontiguousarray(reg[y0:y0 + th, x0:x0 + tw]))
        g = spec["scale"]
        size = (max(1, round(tw * g)), max(1, round(th * g)))
        img = img.resize(size, Image.LANCZOS) if g != 1.0 else img
        sx, sy = size[0] / tw, size[1] / th
        truth = {spec["region"]: ((sx + sy) / 2, -x0 * sx, -y0 * sy)}
    return _jpeg(img, 50 if degrade == "jpeg50" else spec["quality"]), truth


def _calibrate_one(spec: dict) -> dict:
    t = time.time()
    img, truth = _reference(spec)
    rf = cm.features(img)
    i, j = cm.candidate_pairs(_W["hash"], rf.hash)
    by = defaultdict(list)
    for a, b in zip(i.tolist(), j.tolist()):
        by[int(_W["owner"][a])].append((a, b))
    offsets = np.cumsum([0] + [len(_W["feats"][n]) for n in _W["names"]])
    out = {}
    for k, n in enumerate(_W["names"]):
        pr = by.get(k)
        if not pr:
            out[n] = (0, 0.0, 0.0, 0.0, 0)
            continue
        qi = np.asarray([p[0] for p in pr]) - offsets[k]
        rj = np.asarray([p[1] for p in pr])
        fit = cm.match(_W["feats"][n], rf, (qi, rj))
        out[n] = (fit.score, fit.scale, fit.shift[0], fit.shift[1], fit.pairs)
    return {"spec": {k: v for k, v in spec.items() if k != "group"}, "members": sorted(truth),
            "truth": truth, "scores": out, "ref_keypoints": len(rf), "ref_size": list(img.size),
            "seconds": round(time.time() - t, 2)}


def calibration_specs(names: list[str]) -> list[dict]:
    rng = np.random.default_rng(SEED)
    order = [names[i] for i in rng.permutation(len(names))]
    groups = [order[i:i + MOSAIC_SIZE] for i in range(0, len(order), MOSAIC_SIZE)]
    if len(groups) > 1 and len(groups[-1]) < MOSAIC_SIZE:
        last = groups.pop()                  # (groups[-2] += groups.pop() would store into the wrong slot)
        groups[-1] = groups[-1] + last
    if sorted(s for g in groups for s in g) != sorted(names):
        raise AssertionError("every region must be in exactly one mosaic")
    specs = []
    for gi, grp in enumerate(groups):
        for g in MOSAIC_SCALES:
            for outline in (False, True):
                specs.append({"kind": "mosaic", "group": grp, "group_id": gi, "scale": g, "outline": outline,
                              "quality": JPEG_QUALITY})
        for g, q in EXTRA_QUALITY:
            specs.append({"kind": "mosaic", "group": grp, "group_id": gi, "scale": g, "outline": False, "quality": q})
        for g, d in DEGRADE:
            specs.append({"kind": "mosaic", "group": grp, "group_id": gi, "scale": g, "outline": False,
                          "quality": JPEG_QUALITY, "degrade": d})
    for n in names:
        for frac in TILE_FRACS:
            for g in TILE_SCALES:
                specs.append({"kind": "tile", "region": n, "frac": frac, "scale": g, "outline": False,
                              "quality": JPEG_QUALITY})
    for k, s in enumerate(specs):
        s["k"] = k
    return specs


def _localised(fit: tuple, truth: tuple[float, float, float], region_size: tuple[int, int]) -> bool:
    """The match recovered the true transform: scale within 10 % and the region's centre within 5 % of its size."""
    score, sc, sx, sy, _ = fit
    g, tx, ty = truth
    if score == 0 or sc <= 0:
        return False
    cx, cy = region_size[0] / 2, region_size[1] / 2
    err = np.hypot(sc * cx + sx - (g * cx + tx), sc * cy + sy - (g * cy + ty))
    return abs(sc / g - 1) <= 0.1 and err <= 0.05 * g * max(region_size)


def summarise(results: list[dict], sizes: dict[str, tuple[int, int]], cutoffs=range(4, 41, 2)) -> dict:
    pos, neg = defaultdict(list), []
    for r in results:
        sp = r["spec"]
        setting = (f"{sp['kind']} scale {sp['scale']}" + (f" frac {sp['frac']}" if sp["kind"] == "tile" else "")
                   + (" outline" if sp["outline"] else "") + (f" q{sp['quality']}" if sp["quality"] != JPEG_QUALITY else "")
                   + (f" {sp['degrade']}" if sp.get("degrade") else ""))
        for n, fit in r["scores"].items():
            if n in r["truth"]:
                pos[setting].append((fit[0], _localised(tuple(fit), tuple(r["truth"][n]), sizes[n])))
            else:
                neg.append(fit[0])
    neg = np.asarray(neg)
    out = {"negative_pairs": int(len(neg)), "negative_score_max": int(neg.max()) if len(neg) else 0,
           "negative_score_hist": {str(k): int(v) for k, v in sorted(Counter(neg.tolist()).items())},
           "negatives_at_or_above": {str(c): int((neg >= c).sum()) for c in cutoffs}, "settings": {}}
    for setting, v in sorted(pos.items()):
        sc = np.asarray([s for s, _ in v])
        loc = np.asarray([ok for _, ok in v])
        out["settings"][setting] = {
            "positives": int(len(v)), "score_median": float(np.median(sc)), "score_min": int(sc.min()),
            "localised": int(loc.sum()),
            "recall_at": {str(c): int(((sc >= c) & loc).sum()) for c in cutoffs}}
    return out


def calibrate(workers: int = WORKERS, log: Path = CALIBRATION_LOG) -> dict:
    t0 = time.time()
    entry = load_entry()
    regions = kept_regions(entry)
    feats = region_features(regions)
    names = sorted(regions)
    specs = calibration_specs(names)
    from data_engine.adapters.custom.brats2021 import mp_context
    with ProcessPoolExecutor(workers, mp_context=mp_context(), initializer=_init, initargs=(regions, feats)) as ex:
        results = list(ex.map(_calibrate_one, specs, chunksize=2))
    sizes = {n: feats[n].size for n in names}
    summary = summarise(results, sizes)
    kp = np.asarray([len(feats[n]) for n in names])
    doc = {"date": dt.date.today().isoformat(), "data": "training images only: the kept Lizard regions (no benchmark image)",
           "regions": len(names), "query_keypoints": {"min": int(kp.min()), "median": float(np.median(kp)), "max": int(kp.max())},
           "constants": constants(), "mosaic_size": MOSAIC_SIZE, "mosaic_scales": list(MOSAIC_SCALES),
           "jpeg_quality": JPEG_QUALITY, "extra_quality": [list(x) for x in EXTRA_QUALITY],
           "degrade": [list(x) for x in DEGRADE], "tile_fracs": list(TILE_FRACS),
           "tile_scales": list(TILE_SCALES), "references": len(specs),
           "reference_seconds_median": float(np.median([r["seconds"] for r in results])),
           "summary": summary, "seconds": round(time.time() - t0, 1)}
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps(doc, indent=1))
    return doc


# ---- apply the builder's results ----------------------------------------------------------------------------------
ENTRY_ID = "lizard"
REQUIRED_SETS = ("gmai_val", "gmai_test")    # reference-set ids of the approved check (docs/compliance.md section 4)


def region_key(name: str) -> tuple[str, int]:
    """Sort key of a source region name ('dpath_12' -> ('dpath', 12))."""
    cohort, num = name.split("_")
    return cohort, int(num)


def apply(results: list[Path], drop_list: Path = DROP_LIST) -> dict:
    """Merge the builder's crop-match results into DROP_LIST: the regions at or above the cutoff in any set, with
    per-set counts. Written only from exactly one result per REQUIRED_SETS set, each computed for this entry from the
    current QUERY_NPZ at the current cutoff, with every image of the set read (unreadable 0) and processed
    (unprocessable 0): a set that was not checked completely never yields a drop list. Nothing is written on a refusal."""
    docs = [json.loads(Path(p).read_text()) for p in results]
    zq = np.load(QUERY_NPZ, allow_pickle=False)
    names = sorted(str(n) for n in zq["names"])
    query_entry = str(zq["entry"]) if "entry" in zq.files else ""
    if query_entry != ENTRY_ID:
        raise SystemExit(f"{QUERY_NPZ}: query file of entry {query_entry!r}, not {ENTRY_ID}")
    want = hashlib_file(QUERY_NPZ)
    ids, per_set, best = set(), {}, {}
    for d in docs:
        s = d.get("set")
        if s not in REQUIRED_SETS:
            raise SystemExit(f"{s}: not a set of this check (one result per set of {list(REQUIRED_SETS)})")
        if s in per_set:
            raise SystemExit(f"{s}: given twice (one result per set of {list(REQUIRED_SETS)})")
        if d.get("entry") != ENTRY_ID:
            raise SystemExit(f"{s}: result of entry {d.get('entry')!r}, not {ENTRY_ID}")
        if d.get("query_sha256") != want:
            raise SystemExit(f"{s}: result computed from another query file ({d.get('query_sha256')})")
        if d.get("cutoff") != cm.MIN_INLIERS:
            raise SystemExit(f"{s}: result cutoff {d.get('cutoff')!r} is not crop_match.MIN_INLIERS ({cm.MIN_INLIERS})")
        for k in ("unreadable", "unprocessable"):
            if k not in d:
                raise SystemExit(f"{s}: {k!r} missing from the result, so the check cannot be shown complete")
        if d["unreadable"]:
            raise SystemExit(f"{s}: {d['unreadable']} image(s) of the set could not be read "
                             f"({d.get('unreadable_reasons')}), so the check is incomplete; fix that and run the set again")
        if d["unprocessable"]:
            raise SystemExit(f"{s}: {d['unprocessable']} images could not be processed, so the check is "
                             "incomplete; fix that and run the set again")
        if not d.get("images"):
            raise SystemExit(f"{s}: no image was checked")
        if sorted(d["best_score"]) != names or not set(d["matched"]) <= set(names):
            raise SystemExit(f"{s}: result regions differ from QUERY_NPZ")
        if set(d["matched"]) != {n for n, v in d["best_score"].items() if v >= d["cutoff"]}:
            raise SystemExit(f"{s}: matched regions inconsistent with best_score at the cutoff")
        ids |= set(d["matched"])
        per_set[s] = {"images": d["images"], "unreadable": d["unreadable"], "regions_matched": len(d["matched"])}
        for n in names:
            best[n] = max(best.get(n, 0), int(d["best_score"][n]))
    missing = [s for s in REQUIRED_SETS if s not in per_set]
    if missing:
        raise SystemExit(f"no result for {', '.join(missing)}: apply needs one result per set of {list(REQUIRED_SETS)}")
    doc = {"ids": sorted(ids, key=region_key),
           "pattern": TRAINING_EXCLUDE_PATTERN, "regions_checked": len(names),
           "per_set": {s: per_set[s] for s in REQUIRED_SETS}, "cutoff": cm.MIN_INLIERS, "query_sha256": want,
           "best_score": {n: best[n] for n in sorted(names, key=region_key)},  # per region, the higher of the two sets
           "date": dt.date.today().isoformat(),
           "source": "data_engine/decontam/build_reference_hashes.py crop-match mode + lizard_crop_check apply"}
    drop_list.write_text(json.dumps(doc, indent=1) + "\n")
    return doc


def hashlib_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["query", "calibrate", "apply"])
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--result", action="append", default=[])
    a = ap.parse_args(argv)
    if a.workers > WORKERS:
        raise SystemExit(f"--workers {a.workers}: at most {WORKERS} (shared node)")
    if a.cmd == "query":
        res = save_query(region_features(kept_regions(load_entry())))
        res["sha256"] = hashlib_file(QUERY_NPZ)
        print(json.dumps(res))
    elif a.cmd == "calibrate":
        doc = calibrate(a.workers)
        print(json.dumps({k: doc[k] for k in ("regions", "references", "seconds")}))
        print(json.dumps(doc["summary"]["negatives_at_or_above"]))
    else:
        if not a.result:
            raise SystemExit("apply needs --result <builder result json> (one per reference set)")
        print(json.dumps(apply([Path(p) for p in a.result]), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
