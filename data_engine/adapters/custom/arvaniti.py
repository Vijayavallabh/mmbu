"""Arvaniti prostate TMA Gleason adapter (registry entry arvaniti_tma_gleason, download_group arvaniti): the H&E spots of
the official training tissue microarrays (TMA 111, 199 and 204; Arvaniti et al., Sci Rep 8:12054, 2018, Table 1) with
the first pathologist's Gleason-pattern masks, cut into tiles for grounded_mask (the pattern regions) and
ungrounded_classification (one label per tile). Core tiling happens here, so no render code changes.

Layout (written before the ledger stamp, so UNVERIFIED: NA-11 forbids reading archive members before it). The eight
archives are extracted only through the member list adapter_args.members_list (data_engine/fetch_lists/
arvaniti_members.json), which data_engine.fetch_lists.arvaniti_members builds after the stamp, one archive at a time,
from the archives' member names. The list records, per archive, the members selected (by_archive: those of
Gleason_masks_train.tar.gz are masks, those of the ZT*.tar.gz archives spot images) and the folder each archive was
extracted into (into: <archive stem>, fetch_config arvaniti.extract.into_stem), so a member is read from
<raw>/<into>/<member name>. The adapter refuses a list that is not complete (some archive not yet listed). A member's
spot id and TMA come from adapter_args.spot_regex (re.search on the file-name stem; groups 'spot' and 'tma'), so the
mask and the image of a spot pair up by spot id whatever their prefixes, folders or extensions.

Split (from the file name, before any file of the spot is opened): TMA in train_tmas -> 'train', val_tmas -> 'val',
test_tmas -> 'test', anything else -> 'unknown'. Only official training spots are used (registry split.use [train]); a
spot of any other TMA is never opened (none is extracted: the member list selects training TMAs only).

Per spot (worker processes): mask and image must have the same size. Mask encoding (record description: 'pixel indices
correspond to classes as follows: 0=Benign (green), 1=Gleason_3 (blue), 2=Gleason_4 (yellow), 3=Gleason_5 (red),
4=unlabelled (white)'): a mode L / I mask holds the index; a mode P mask holds the index, and the palette colour of each
index present must be nearest to that index's documented colour (adapter_args.mask_colors); a mode RGB / RGBA mask is
mapped to the index of the nearest documented colour within mask_color_tol. Any other mode, an index outside mask_values
or a colour beyond the tolerance raises AdapterError. Pattern values are those mapped to a Gleason_* native; the benign
value is the one mapped to 'Benign'; a value mapped to null (unlabelled) is never a label.
Spot class: a spot with any pattern pixel is a pattern spot; a spot without one whose mask holds the benign value is a
benign spot (the pathologists marked spots without a cancerous region benign, paper Results); a spot with neither is
skipped (stat skip:spot_unlabelled). The RGB image is reduced by `scale` (box filter) and the mask subsampled (nearest,
every scale-th pixel). Tiles partition the spot as in bcss (per axis n = max(1, round(length / tile.size)) tiles of
length // n px, at most tile.max_side, centred). Tissue = pixels whose mean RGB value is at most tissue_gray_max; a tile
with less than min_tissue_frac tissue is skipped. Regions: 8-connected components of each pattern value with at least
min_region_area px; the tile's label map keeps the region pixels only (the pattern value, 0 elsewhere; 0 is then not in
the record's mask_values), so mask_values / mask_labels list exactly the patterns with a region. 'Benign' is a
spot-level mark, never outlined, and in a pattern spot the benign and unlabelled values are never labels. Tile label
(ungrounded_classification): every tile of a benign spot -> ['Benign'] (no mask: mask and mask_values None); a tile of
a pattern spot -> [pattern] when the region pixels cover at least min_annotated_frac of its tissue pixels and one
pattern covers at least tile_label_purity of the region pixels, else []. A tile with neither a label nor a region is
skipped. Group = holdout_group(spot, adapter_args.holdout_unit), per TMA: 'spot', 'row_pair' (rows 1-2, 3-4, ... of one
slide part) or 'column' (one grid column over all parts of the TMA); train / holdout = ctx.assign(group). The release
names no patient, and the spots' grid layout shows several cores per patient in TMA 199 (registry split.notes), so the
units there are wider than a spot; all tiles of a spot always sit on one side. Not counting-capable (count None: Gleason regions are not
countable objects), so no count_answers_question test applies (E8).
Tiles are written once to <raw>/_derived/tiles/<spot>__x<X>_y<Y>.jpg (JPEG, 4:4:4) and their label maps (tiles with a
region only) to _derived/masks/<same>.png; a per-spot JSON (_derived/spots/<spot>.json) caches the tile fields while
this module's source, the parameters and the two source files are unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.tcga_common import atomic_save, atomic_write_text, run_pool, workers_arg
from data_engine.guard import assert_not_quarantined

EIGHT = np.ones((3, 3), dtype=bool)
CACHE_VERSION = 1
CODE_DIGEST = hashlib.sha1(Path(__file__).read_bytes()).hexdigest()   # any edit of this module invalidates the spot caches
LIST_ROOT = Path(__file__).resolve().parents[2]                       # data_engine/: members_list is relative to it
MASK_ARCHIVE = "Gleason_masks_train.tar.gz"
BENIGN = "Benign"
PATTERN = re.compile(r"^Gleason_[345]$")
GRID_SPOT = re.compile(r"^(?P<block>ZT\d+_\d+)_(?P<part>[A-Z])_(?P<row>\d+)_(?P<col>\d+)$")


def spot_of(name: str, spot_regex: str) -> tuple[str, str] | None:
    """(spot id, TMA) from a member's file name (the stem of its last path part), or None when it has no spot id."""
    base = name.rstrip("/").rsplit("/", 1)[-1]
    stem = base.rsplit(".", 1)[0] if "." in base else base
    m = re.search(spot_regex, stem)
    if not m or m.groupdict().get("spot") is None or m.groupdict().get("tma") is None:
        return None
    return m.group("spot"), m.group("tma")


def holdout_group(spot: str, tma: str, units: dict) -> str:
    """The holdout group of a spot <TMA>_<n>_<part>_<row>_<column> under the unit its TMA has in holdout_unit."""
    unit = units.get(tma)
    if unit == "spot":
        return spot
    m = GRID_SPOT.match(spot)
    if unit not in ("row_pair", "column") or not m:
        raise AdapterError(f"spot {spot}: no usable holdout_unit for {tma} ({unit!r})")
    row, col = int(m["row"]), int(m["col"])
    if row < 1 or col < 1:
        raise AdapterError(f"spot {spot}: grid positions count from 1")
    if unit == "row_pair":
        first = row - (row + 1) % 2                  # 1-2 -> 1, 3-4 -> 3, ...
        return f"{m['block']}_{m['part']}_rows{first}-{first + 1}"
    return f"{m['block']}_col{col}"


def split_of(tma: str, args: dict) -> str:
    """Official role of a TMA (paper Table 1): train / val / test, or 'unknown' for a TMA the paper does not name."""
    for split, key in (("train", "train_tmas"), ("val", "val_tmas"), ("test", "test_tmas")):
        if tma in set(args.get(key) or ()):
            return split
    return "unknown"


def grid(length: int, size: int, max_side: int) -> list[tuple[int, int]]:
    """[(offset, extent)] of tiles partitioning an axis: n = max(1, round(length / size)) tiles of extent
    min(length // n, max_side), centred (as bcss.grid)."""
    if length <= 0:
        return []
    n = max(1, int(round(length / size)))
    ext = min(length // n, max_side)
    start = (length - n * ext) // 2
    return [(start + i * ext, ext) for i in range(n)]


def _nearest(colours: np.ndarray, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(index of the nearest documented colour, its Euclidean distance) for each RGB row."""
    d = np.sqrt(((rgb[:, None, :].astype(np.float64) - colours[None, :, :]) ** 2).sum(-1))
    return d.argmin(1), d.min(1)


def decode_mask(im: Image.Image, values: dict[int, str | None], colours: dict[int, tuple[int, int, int]],
                tol: float, name: str = "mask") -> np.ndarray:
    """The class-index map of one mask image (see the module docstring for the encodings); raises AdapterError on an
    unexpected mode, index or colour."""
    idx = np.array(sorted(colours), dtype=np.int64)
    table = np.array([colours[i] for i in sorted(colours)], dtype=np.float64)
    if im.mode in ("L", "I", "I;16", "I;16L", "I;16B", "P"):
        lm = np.asarray(im).astype(np.int64)
        present = sorted(int(v) for v in np.unique(lm))
        unknown = [v for v in present if v not in values]
        if unknown:
            raise AdapterError(f"{name}: mask values {unknown} are not in mask_values {sorted(values)}")
        if im.mode == "P":
            pal = im.getpalette() or []
            for v in present:
                rgb = np.array([pal[3 * v:3 * v + 3]], dtype=np.int64)
                if rgb.shape[1] != 3:
                    raise AdapterError(f"{name}: the palette has no colour for index {v}")
                k, _ = _nearest(table, rgb)
                if int(idx[k[0]]) != v:
                    raise AdapterError(f"{name}: palette colour {tuple(int(c) for c in rgb[0])} of index {v} is nearest "
                                       f"the documented colour of index {int(idx[k[0]])}, not its own (the encoding "
                                       "differs from the record description)")
        return lm
    if im.mode in ("RGB", "RGBA"):
        rgb = np.asarray(im.convert("RGB")).reshape(-1, 3)
        uniq, inv = np.unique(rgb, axis=0, return_inverse=True)
        k, dist = _nearest(table, uniq)
        far = dist > tol
        if far.any():
            bad = [tuple(int(c) for c in u) for u in uniq[far][:5]]
            raise AdapterError(f"{name}: {int(far.sum())} mask colour(s) farther than {tol} from every documented "
                               f"colour, e.g. {bad}")
        return idx[k][inv.reshape(-1)].reshape(im.size[1], im.size[0])
    raise AdapterError(f"{name}: unexpected mask mode {im.mode}")


def tile_fields(rgb: np.ndarray, lm: np.ndarray, p: dict, benign_spot: bool) -> tuple[np.ndarray | None, dict] | None:
    """(cleaned label map or None when the tile has no region, record fields) of one tile, or None when the tile is
    skipped (too little tissue, or neither a tile label nor a region). rgb: HxWx3 uint8; lm: HxW class indices."""
    h, w = lm.shape
    tissue = rgb.astype(np.int32).mean(-1) <= p["tissue_gray_max"]
    n_tissue = int(tissue.sum())
    if n_tissue < p["min_tissue_frac"] * w * h:
        return None
    clean = np.zeros((h, w), dtype=np.uint8)
    region_px: dict[int, int] = {}
    for v in p["pattern_values"]:
        sel = lm == v
        if int(sel.sum()) < p["min_region_area"]:
            continue
        lab, _ = ndimage.label(sel, structure=EIGHT)
        areas = np.bincount(lab.ravel())
        areas[0] = 0
        big = np.flatnonzero(areas >= p["min_region_area"])
        if not len(big):
            continue
        keep = np.isin(lab, big)
        clean[keep] = v
        region_px[v] = int(keep.sum())
    natives = p["natives"]
    if benign_spot:
        labels = [natives[p["benign_value"]]]
    else:
        total = sum(region_px.values())
        labels = []
        if total and total >= p["min_annotated_frac"] * n_tissue:
            top = max(region_px, key=lambda v: (region_px[v], -v))
            if region_px[top] >= p["tile_label_purity"] * total:
                labels = [natives[top]]
    present = sorted(region_px)
    if not labels and not present:
        return None
    fields = {"labels": labels, "mask_values": {str(v): natives[v] for v in present} if present else None,
              "mask_labels": sorted({natives[v] for v in present}), "boxes": [], "box_labels": [], "count": None,
              "size": [int(w), int(h)], "tissue_frac": round(n_tissue / (w * h), 4)}
    return (clean if present else None), fields


def _params(a: dict, values: dict[int, str | None]) -> dict:
    t = a.get("tile") or {}
    benign = [v for v, n in values.items() if n == BENIGN]
    patterns = sorted(v for v, n in values.items() if n and PATTERN.match(n))
    others = [n for n in values.values() if n and n != BENIGN and not PATTERN.match(n)]
    if len(benign) != 1 or len(patterns) != 3 or others:
        raise AdapterError(f"mask_values must map one value to {BENIGN!r} and three to Gleason_3/4/5 (others null): {values}")
    p = {"scale": int(a.get("scale", 2)), "size": int(t.get("size", 1024)), "max_side": int(t.get("max_side", 1280)),
         "tissue_gray_max": float(a.get("tissue_gray_max", 220)), "min_tissue_frac": float(a.get("min_tissue_frac", 0.25)),
         "min_region_area": int(a.get("min_region_area", 1024)),
         "tile_label_purity": float(a.get("tile_label_purity", 0.9)),
         "min_annotated_frac": float(a.get("min_annotated_frac", 0.5)), "jpeg_quality": int(a.get("jpeg_quality", 95)),
         "pattern_values": patterns, "benign_value": benign[0],
         "natives": {int(v): n for v, n in values.items() if n is not None}}
    if p["scale"] < 1 or not 0 < p["min_tissue_frac"] <= 1 or not 0.5 < p["tile_label_purity"] <= 1 \
            or not 0 < p["min_annotated_frac"] <= 1 or p["min_region_area"] < 1:
        raise AdapterError(f"adapter_args out of range: {p}")
    return p


def _cache_key(job: dict) -> str:
    src = [(os.stat(job[k]).st_size, int(os.stat(job[k]).st_mtime)) for k in ("image", "mask")]
    payload = {"v": CACHE_VERSION, "code": CODE_DIGEST, "p": job["params"], "values": job["values"],
               "colours": job["colours"], "tol": job["tol"], "src": src}
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def process_spot(job: dict) -> tuple[list[dict], dict]:
    """One training spot -> ([tile result], stats). Pure function of the job (runs in a worker process)."""
    stats: Counter = Counter()
    key = _cache_key(job)
    cache = Path(job["cache"])
    if cache.exists():
        got = json.loads(cache.read_text())
        if got.get("key") == key and all(Path(t["image"]).exists() and (t["mask"] is None or Path(t["mask"]).exists())
                                         for t in got["tiles"]):
            stats["spot_cache_hits"] += 1
            stats.update(got.get("stats") or {})
            return got["tiles"], dict(stats)
    p = job["params"]
    values = {int(k): v for k, v in job["values"].items()}
    colours = {int(k): tuple(c) for k, c in job["colours"].items()}
    with Image.open(job["mask"]) as im:
        lm = decode_mask(im, values, colours, float(job["tol"]), Path(job["mask"]).name)
    with Image.open(job["image"]) as im:
        if im.size != (lm.shape[1], lm.shape[0]):
            raise AdapterError(f"{job['spot']}: image size {im.size} differs from its mask {lm.shape[::-1]}")
        rgb = im.convert("RGB")
    tstats: Counter = Counter()
    has_pattern = bool(np.isin(lm, p["pattern_values"]).any())
    benign_spot = not has_pattern and bool((lm == p["benign_value"]).any())
    if not has_pattern and not benign_spot:
        tstats["skip:spot_unlabelled"] += 1
        atomic_write_text(json.dumps({"key": key, "tiles": [], "stats": dict(tstats)}), cache)
        return [], dict(stats + tstats)
    tstats["spots_benign" if benign_spot else "spots_pattern"] += 1
    s = p["scale"]
    if s > 1:
        w2, h2 = rgb.size[0] // s, rgb.size[1] // s
        rgb = rgb.crop((0, 0, w2 * s, h2 * s)).reduce(s)
        lm = np.ascontiguousarray(lm[0:h2 * s:s, 0:w2 * s:s])
    arr = np.asarray(rgb)
    W, H = rgb.size
    tiles = []
    for y, th in grid(H, p["size"], p["max_side"]):
        for x, tw in grid(W, p["size"], p["max_side"]):
            got = tile_fields(arr[y:y + th, x:x + tw], lm[y:y + th, x:x + tw], p, benign_spot)
            if got is None:
                tstats["skip:tile_without_label_or_region"] += 1
                continue
            clean, fields = got
            base = f"{job['spot']}__x{x}_y{y}"
            ipath, mpath = Path(job["tiles_dir"]) / f"{base}.jpg", Path(job["masks_dir"]) / f"{base}.png"
            atomic_save(rgb.crop((x, y, x + tw, y + th)), ipath, format="JPEG", quality=p["jpeg_quality"], subsampling=0)
            if clean is not None:
                atomic_save(Image.fromarray(clean), mpath, format="PNG")
            tiles.append({"x": x, "y": y, "image": str(ipath), "mask": str(mpath) if clean is not None else None,
                          **fields})
            tstats["tiles_written"] += 1
            tstats[f"tile_label:{fields['labels'][0] if fields['labels'] else 'none'}"] += 1
            for lab in fields["mask_labels"]:
                tstats[f"tile_region:{lab}"] += 1
    atomic_write_text(json.dumps({"key": key, "tiles": tiles, "stats": dict(tstats)}), cache)
    return tiles, dict(stats + tstats)


def load_list(ctx: Context) -> dict:
    """The member list of adapter_args.members_list (relative to data_engine/), checked: complete, with by_archive
    (the mask archive and at least one image archive) and the extraction folder of every listed archive."""
    rel = ctx.args.get("members_list")
    if not rel:
        raise AdapterError("adapter_args.members_list is required (the archives are extracted only through it)")
    path = LIST_ROOT / rel
    if not path.exists():
        raise AdapterError(f"{path} does not exist yet: build it after the stamp (data_engine.fetch_lists."
                           "arvaniti_members)")
    doc = json.loads(path.read_text())
    by, into = doc.get("by_archive"), doc.get("into")
    if not doc.get("complete"):
        raise AdapterError(f"{path.name} is not complete: some archive is not listed yet (run the downloader and the "
                           "builder until `arvaniti_members status` shows every archive extracted)")
    if not isinstance(by, dict) or MASK_ARCHIVE not in by or len(by) < 2:
        raise AdapterError(f"{path.name}: by_archive must list the members of {MASK_ARCHIVE} and of the image archives")
    if not isinstance(into, dict) or set(by) - set(into):
        raise AdapterError(f"{path.name}: 'into' must give the extraction folder of every listed archive")
    return doc


def pair_spots(doc: dict, args: dict, stats: Counter) -> list[dict]:
    """[{spot, tma, split, image, mask}] in spot order, image / mask paths relative to <raw>, from the member list
    alone (no file is opened). Raises when two members claim one spot in one role or a pair names two TMAs."""
    rx = args["spot_regex"]
    masks, images = {}, {}
    for archive, members in sorted(doc["by_archive"].items()):
        role = masks if archive == MASK_ARCHIVE else images
        folder = str(doc["into"][archive]).strip("/")
        for name in members:
            got = spot_of(name, rx)
            if got is None:
                stats["skip:member_without_spot_id"] += 1
                continue
            spot, tma = got
            rel = name.lstrip("/") if folder in ("", ".") else f"{folder}/{name.lstrip('/')}"
            if spot in role:
                raise AdapterError(f"two members of spot {spot}: {role[spot][0]!r} and {rel!r}")
            role[spot] = (rel, tma)
    out = []
    for spot in sorted(set(images) | set(masks)):
        img, msk = images.get(spot), masks.get(spot)
        if img is None:
            stats["skip:mask_without_image"] += 1
            continue
        if msk is None:
            stats["skip:image_without_mask"] += 1
            continue
        if img[1] != msk[1]:
            raise AdapterError(f"spot {spot}: image TMA {img[1]} differs from mask TMA {msk[1]}")
        out.append({"spot": spot, "tma": img[1], "split": split_of(img[1], args), "image": img[0], "mask": msk[0]})
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    values = {int(k): v for k, v in (a.get("mask_values") or {}).items()}
    if {v for v in values.values() if v is not None} != natives:
        raise AdapterError(f"mask_values must cover exactly the registry natives {sorted(natives)}")
    colours = {int(k): tuple(int(c) for c in v) for k, v in (a.get("mask_colors") or {}).items()}
    if set(colours) != set(values):
        raise AdapterError("mask_colors must give the documented colour of every mask value")
    params = _params(a, values)
    if not a.get("spot_regex"):
        raise AdapterError("adapter_args.spot_regex is required")
    units = a.get("holdout_unit") or {}
    derived = ctx.raw / "_derived"
    spots = pair_spots(load_list(ctx), a, ctx.stats)
    per_tma = Counter(s["tma"] for s in spots if s["split"] == "train")
    expected = a.get("expected_spots")
    if expected is not None and dict(per_tma) != {k: int(v) for k, v in expected.items()}:
        raise AdapterError(f"training spots per TMA {dict(per_tma)} differ from adapter_args.expected_spots {expected}")
    jobs, missing = [], []
    for s in spots:
        if not ctx.usable(s["split"]):                 # validation / test / unknown TMA: never opened
            continue
        image, mask = ctx.raw / s["image"], ctx.raw / s["mask"]
        missing += [str(p.relative_to(ctx.raw)) for p in (image, mask) if not p.is_file()]
        jobs.append({"spot": s["spot"], "group": holdout_group(s["spot"], s["tma"], units), "split": s["split"], "image": str(image), "mask": str(mask),
                     "relpath": s["image"], "params": params, "values": {str(k): v for k, v in values.items()},
                     "colours": {str(k): list(c) for k, c in colours.items()}, "tol": float(a.get("mask_color_tol", 80)),
                     "tiles_dir": str(derived / "tiles"), "masks_dir": str(derived / "masks"),
                     "cache": str(derived / "spots" / f"{s['spot']}.json")})
    if missing:
        raise AdapterError(f"{len(missing)} listed members are not on disk, e.g. {missing[:3]} (extraction incomplete?)")
    for job, (tiles, st) in run_pool(process_spot, jobs, workers_arg(a)):
        ctx.stats.update(st)
        for t in tiles:
            rel = f"{job['relpath']}#x{t['x']}_y{t['y']}"
            fields = {k: v for k, v in t.items() if k not in ("x", "y", "image", "mask", "tissue_frac")}
            rec = ctx.record(Path(t["image"]), rel, job["split"], mask=t["mask"], group_override=job["group"], **fields)
            rec["tissue_frac"] = t["tissue_frac"]
            yield rec
