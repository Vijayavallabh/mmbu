"""SegPC-2021 adapter (registry entry segpc2021_plasma_cells, download_group segpc2021; IEEE DataPort
doi:10.21227/7np1-2q42, CC BY 4.0).

Layout (verified 2026-11-27 on the coordinator's extraction of TCIA_SegPC_dataset.zip, sha256 d63fb56b...; member list
_downloads/TCIA_SegPC_dataset.zip.members.txt). <raw>/TCIA_SegPC_dataset/ holds three inner zips, read in place:
  train.zip       train/x/<id>.bmp      298 RGB BMPs, ids 106-9909: 265 of 2040 x 1536 px and 33 of 2560 x 1920 px (the
                                        readme's Olympus and Nikon cameras)
                  train/y/<id>_<k>.bmp  1,643 per-instance masks, one per marked plasma cell, each the size of its image:
                                        972 grey 2040 x 1536, 126 grey 2560 x 1920 and 545 24-bit RGB 2040 x 1536 whose
                                        three channels are equal. 1-14 masks per image, every image has at least one; k
                                        counts from 1 in 275 images, from 2-5 in 23, with gaps in 58 (the index is a name
                                        only).
                  train/show_markers.py~  an editor backup of a script: never read, extracted or run (ignore_members)
  validation.zip  validation/x/<id>.bmp 200 (178 of 2040 x 1536, 22 of 2560 x 1920); validation/y/<id>_<k>.bmp 990 masks
                                        of 199 images (validation/x/610.bmp has none)
  submission_and_evaluation_scripts_and_readme.zip  organiser code (never run, never opened here); its readme.md was read:
                                        the two cameras, 'GT is provided for only cells of interest', and the submission
                                        codes background 0 / cytoplasm 1 / nucleus 2.
  test.zip (277 images, ground truth withheld) was never extracted: if test.zip or a test/ folder appears next to the
  inner zips, the adapter raises before anything is listed (name check only). The outer archive in _downloads/ is never
  opened.

Mask semantics (all 2,633 masks of both zips measured): every mask holds exactly the values {0, 20, 40}; 40 is the
nucleus and 20 the cytoplasm (adapter_args.mask_values):
  * 40 is one 8-connected component in every mask (one nucleus per cell), while 20 falls into 2 or more pieces in 62 %
    of the masks (the cytoplasm ring is cut where the eccentric nucleus reaches the cell edge);
  * 40 lies inside 20: a median 10 % of the 40-region's outline touches background, against 66 % for the 20-region;
  * 40 is darker than 20 in the image in 2,630 of 2,633 masks (median -50 grey levels: Jenner-Giemsa chromatin against
    cytoplasm);
  * the readme's submission codes (cytoplasm 1, nucleus 2) are the mask values divided by 20.
Contact sheets show the 40-region on the dark nuclei and the 20-region on the paler cytoplasm around them.

Label map (one per image): the instance masks are painted in adapter_args.paint_order [cytoplasm, nucleus], so a pixel
is nucleus when any instance marks it nucleus. Instances overlap in 148 train images (278,476 px, 55,868 of them
nucleus in one instance and cytoplasm in another). Two cases set the rule: binucleate cells are annotated as two
instances with one cell outline, each marking one of the two nuclei (validation 2122_4 / 2122_5, IoU 0.999; train
9424_5 lies inside 9424_6), and painting nucleus last keeps both nuclei; one cell annotated twice (train 2044_3 /
2044_5, IoU 0.92) agrees pixel for pixel. The other train overlaps are touching cells (at most 0.17 of the smaller mask).
Label maps are written once (atomic rename) as 8-bit PNG with the source values 0 / 20 / 40 to
<raw>/_derived/labelmaps_<paint order, last first>/<zip folder>/<id>.png, each with a JSON sidecar (mask members, size,
values present, overlap / conflict pixels, same-cell pairs at IoU >= 0.5); the sidecar must name the zip's current
mask members, or the map is rebuilt. Images are copied byte-identical (zipfile checks the CRC) to <raw>/_derived/<member>.
Both are produced by up to MAX_WORKERS processes on the first run.

Records: one per image with at least one instance mask (skip:no_instance_masks: validation 610): mask, mask_values
{"20": "cytoplasm", "40": "nucleus"} (values present), mask_labels, size [w, h], image_id, instance_masks (masks merged).
labels stay empty, there are no boxes and count is None: only the oncologist-selected cells of interest are annotated
(readme), so other plasma cells in the field carry no mask and neither detection nor counting is defined (registry
needs_human item 3: grounded_mask only).

Splits: the official split is the inner zip (train.zip = train, validation.zip = val), decided before a zip is opened.
With split.use [train], validation.zip is never opened (skipped_split:val). When split.use names val, its records carry
official_split 'val': evaluation only, never trained on (build_shards trains on official train; user decision
2026-11-27).

Groups (split.group_key image: no patient, slide or capture metadata is published). Fields of view overlap: the same
cells appear in two images, shifted (consecutive ids are mostly neighbouring fields, e.g. train 2111 / 2112) or
re-captured with another focus and colour (train 2141 / 2340). Measured 2026-11-27 with --overlaps (fov_overlaps())
over the 498 train + validation images: 47 pairs, pinned in adapter_args.fov_overlaps as [relpath a, relpath b, dx, dy]
(b shifted by dx, dy pixels lands on a). 11 pairs lie inside train, 27 join a train image to a validation image (e.g.
train 2308 = validation 2295 shifted by 73 x 141 px: official validation is not independent of train) and 9 lie inside
validation. A group is the union-find cluster over the pinned pairs whose two images are both usable, named by its
smallest relpath; an image without a pair is its own group. With split.use [train] the 11 pairs make 9 groups of 20
images (7 pairs, plus 2042 + 2044 + 2308 and 9455 + 9458 + 9459): 298 images in 287 groups. The holdout is core's group
hash keyed by the download group (holdout_frac 0.08).

Overlap measurement (fov_overlaps, per pair of images of equal size). Grey thumbnails without the bottom 5 % of rows
(the burnt-in magnification text and scale bar) at 160 px width: the masked normalized cross-correlation (Padfield)
scores EVERY shift with at least 5 % overlap; the best NCC x sqrt(overlap) and the best NCC among shifts overlapping
>= 20 % are refined (when their NCC there is >= 0.6) +-2 px at 320 and 640 px width, where the grey NCC and the NCC of
the high-pass images (minus a Gaussian blur, sigma 2 px) are measured. Accepted: overlap >= 0.25 with NCC >= 0.90 (a
re-captured field with another focus and colour normalization keeps its grey levels but loses fine structure: train
2191 / validation 1948 at 0.914, 2141 / 2340 at 0.941 with high-pass 0.19), or NCC >= 0.965 with high-pass NCC >= 0.35
at any overlap (identical pixels). Calibrated on the 15,681 pairs whose refined NCC reached 0.6 and checked by eye on
both sides of both cuts: the accepted pairs
reach NCC >= 0.914 (large overlaps) and NCC >= 0.972 with high-pass >= 0.488 (small ones, e.g. train 2042 / 2308 at a
6 % corner), while the closest rejected candidates show different cells: NCC 0.813 at overlap >= 0.25; train 2185 /
2271 at NCC 0.960 with high-pass 0.25 (one dark nucleus on smooth background), train 2185 / validation 1863 at 0.950
with 0.48. Phase-correlation peaks alone missed small overlaps (train 2187 / validation 2186, 17 %). Overlaps below 5 %
of the frame are not searched.
  uv run python -m data_engine.adapters.custom.segpc2021 --overlaps [--workers 6]   (reads train.zip and validation.zip;
                                                                                     prints the pairs to pin; ~2 min)
"""
from __future__ import annotations

import io
import json
import multiprocessing
import os
import re
import shutil
import threading
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

ROOT = "TCIA_SegPC_dataset"
SPLIT_ZIPS = {"train": "train.zip", "val": "validation.zip"}       # official split -> inner zip (test.zip: never)
NEVER_ON_DISK = ("test.zip", "test")                               # name check only: never listed or opened
MEMBER = re.compile(r"^(?P<top>[a-z]+)/(?P<kind>[xy])/(?P<id>[1-9]\d*)(?:_(?P<k>[1-9]\d*))?\.bmp$")
MAX_WORKERS = 6                                                    # shared node: at most 6 processes per adapter run
SAME_CELL_IOU = 0.5

# field-of-view overlap measurement (fov_overlaps; module docstring)
OVERLAY_CROP = 0.05            # bottom rows cropped first: the burnt-in magnification text and scale bar
LO_WIDTH = 160                 # every shift is scored at this width; candidates are refined at 2x and 4x
MIN_OVERLAP = 0.05             # overlap fraction of the cropped frame below which a shift is not scored
CANDIDATE_OVERLAP = 0.20       # second candidate per pair: the best NCC among shifts overlapping at least this much
REFINE_MIN = 0.6               # low-resolution NCC a candidate needs to be refined
HP_SIGMA = 2.0                 # high-pass = high thumbnail minus its Gaussian blur (px at the high size)
LARGE_OVERLAP, LARGE_NCC = 0.25, 0.90    # accepted: overlap >= 0.25 and NCC >= 0.90 (re-captured or shifted fields), or
SMALL_NCC, SMALL_HP = 0.965, 0.35        # NCC >= 0.965 and high-pass NCC >= 0.35 at any overlap >= MIN_OVERLAP


def zip_folder(split: str) -> str:
    """Top folder of an official split's members inside its zip (train.zip -> 'train', validation.zip -> 'validation')."""
    return SPLIT_ZIPS[split].removesuffix(".zip")


def guard_test(base: Path) -> None:
    for name in NEVER_ON_DISK:
        if (base / name).exists():
            raise AdapterError(f"segpc2021: official test material {base / name} is on disk (it must never be extracted)")


def list_split(zip_path: Path, split: str, ignore: set[str]) -> tuple[dict[int, zipfile.ZipInfo], dict[int, list[str]]]:
    """({image id: ZipInfo of <folder>/x/<id>.bmp}, {image id: [<folder>/y/<id>_<k>.bmp, ...] in k order}) from the
    zip's central directory (nothing is read). Raises on any other member (directories and `ignore` excepted), on a
    repeated name and on a mask whose image is missing."""
    folder = zip_folder(split)
    images: dict[int, zipfile.ZipInfo] = {}
    masks: dict[int, list[tuple[int, str]]] = defaultdict(list)
    seen: set[str] = set()
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename
            if name in seen:
                raise AdapterError(f"segpc2021: {zip_path.name} lists {name!r} twice")
            seen.add(name)
            if name.endswith("/") or name in ignore:
                continue
            m = MEMBER.match(name)
            if not m or m["top"] != folder or (m["kind"] == "x") != (m["k"] is None):
                raise AdapterError(f"segpc2021: unexpected member {name!r} in {zip_path.name}")
            if m["kind"] == "x":
                images[int(m["id"])] = info
            else:
                masks[int(m["id"])].append((int(m["k"]), name))
    orphans = sorted(set(masks) - set(images))
    if orphans:
        raise AdapterError(f"segpc2021: {zip_path.name}: masks without an image for ids {orphans[:10]}")
    return images, {i: [n for _, n in sorted(v)] for i, v in sorted(masks.items())}


def check_expected(split: str, images: dict, masks: dict, expected: dict | None) -> None:
    if not expected:
        return
    got = {"images": len(images), "masks": sum(len(v) for v in masks.values())}
    want = {k: int(v) for k, v in expected.items()}
    if got != want:
        raise AdapterError(f"segpc2021: {SPLIT_ZIPS[split]} holds {got}, adapter_args.expected says {want}")


# ---- label maps (worker side) ---------------------------------------------------------------------------------------
_ZIPS: dict[tuple[int, str], zipfile.ZipFile] = {}


def _zip(path: str) -> zipfile.ZipFile:
    """This process's open handle of a zip (keyed by pid: a forked worker never shares its parent's file offset)."""
    key = (os.getpid(), path)
    z = _ZIPS.get(key)
    if z is None:
        z = _ZIPS[key] = zipfile.ZipFile(path)
    return z


def _close_zips() -> None:
    for key in [k for k in _ZIPS if k[0] == os.getpid()]:
        _ZIPS.pop(key).close()


def _atomic(dst: Path, write) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp{dst.suffix}")
    try:
        write(tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def extract_member(z: zipfile.ZipFile, info: zipfile.ZipInfo, dst: Path) -> bool:
    """Byte-identical copy of one member (zipfile verifies the CRC at the end of the stream); False when a copy of the
    member's size is already there."""
    if dst.exists() and dst.stat().st_size == info.file_size:
        return False

    def write(tmp: Path) -> None:
        with z.open(info) as src, open(tmp, "wb") as out:
            shutil.copyfileobj(src, out, 1 << 20)
    _atomic(dst, write)
    return True


def read_mask(z: zipfile.ZipFile, name: str, size: tuple[int, int], allowed: set[int]) -> np.ndarray:
    """One instance mask as an HxW uint8 array. Grey masks as they are, RGB masks only when their channels are equal;
    another mode, another size or a value outside `allowed` | {0} raises."""
    with Image.open(io.BytesIO(z.read(name))) as im:
        im.load()
        mode, msize, a = im.mode, im.size, np.asarray(im)
    if msize != tuple(size):
        raise AdapterError(f"segpc2021: mask {name} is {msize[0]} x {msize[1]}, its image {size[0]} x {size[1]}")
    if mode == "RGB":
        if not (np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 0], a[..., 2])):
            raise AdapterError(f"segpc2021: RGB mask {name} has unequal channels")
        a = a[..., 0]
    elif mode != "L":
        raise AdapterError(f"segpc2021: mask {name} has mode {mode}, expected L or RGB")
    extra = sorted(set(np.unique(a).tolist()) - allowed - {0})
    if extra:
        raise AdapterError(f"segpc2021: mask {name} holds values {extra} outside adapter_args.mask_values")
    return np.ascontiguousarray(a)


def merge_instances(insts: list[np.ndarray], paint: list[int]) -> tuple[np.ndarray, dict]:
    """Label map from instance masks, painted value by value in `paint` order (a later value wins where instances
    overlap), with overlap statistics."""
    lm = np.zeros(insts[0].shape, np.uint8)
    for v in paint:
        for a in insts:
            lm[a == v] = v
    cover = np.zeros(lm.shape, np.uint8)
    for a in insts:
        cover += a > 0
    claims = [np.logical_or.reduce([a == v for a in insts]) for v in paint]
    conflict = np.zeros(lm.shape, bool)
    for i in range(len(claims)):
        for j in range(i + 1, len(claims)):
            conflict |= claims[i] & claims[j]
    boxes = []
    for a in insts:
        ys, xs = np.nonzero(a)
        boxes.append((ys.min(), ys.max(), xs.min(), xs.max()) if len(ys) else None)
    same = 0
    for i in range(len(insts)):
        for j in range(i + 1, len(insts)):
            bi, bj = boxes[i], boxes[j]
            if bi is None or bj is None or bi[1] < bj[0] or bj[1] < bi[0] or bi[3] < bj[2] or bj[3] < bi[2]:
                continue
            fi, fj = insts[i] > 0, insts[j] > 0
            inter = int(np.count_nonzero(fi & fj))
            if inter and inter / int(np.count_nonzero(fi | fj)) >= SAME_CELL_IOU:
                same += 1
    stats = {"overlap_px": int(np.count_nonzero(cover >= 2)), "conflict_px": int(np.count_nonzero(conflict)),
             "same_cell_pairs": same}
    return lm, stats


def build_item(job: tuple) -> dict:
    """Extract one image and write its label map + sidecar (whichever is missing). Runs in a worker process."""
    zip_path, info, image_dst, masks, paint, png, meta = job
    z = _zip(zip_path)
    extracted = extract_member(z, info, Path(image_dst))
    with Image.open(image_dst) as im:
        size = im.size
    out = {"extracted": extracted, "built": False}
    if Path(png).exists() and Path(meta).exists():
        return out
    insts = [read_mask(z, n, size, set(paint)) for n in masks]
    lm, stats = merge_instances(insts, paint)
    _atomic(Path(png), lambda p: Image.fromarray(lm).save(p, format="PNG"))
    side = {"masks": masks, "size": list(size), "present": sorted(int(v) for v in np.unique(lm) if v), **stats}
    _atomic(Path(meta), lambda p: p.write_text(json.dumps(side)))
    out["built"] = True
    return out


def mp_context():
    """'fork' while this process runs a single Python thread, else 'forkserver' (a child forked from a multi-threaded
    process can deadlock; compact feeds the records to its own pool)."""
    return multiprocessing.get_context("fork" if threading.active_count() == 1 else "forkserver")


def run_jobs(fn, jobs: list, workers: int) -> list:
    if workers <= 1 or len(jobs) <= 1:
        try:
            return [fn(j) for j in jobs]
        finally:
            _close_zips()                               # inline runs leave no open handle behind
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=mp_context()) as ex:
        return list(ex.map(fn, jobs, chunksize=2))


# ---- groups ---------------------------------------------------------------------------------------------------------
def check_pairs(pairs: list) -> list[tuple[str, str]]:
    """[(relpath a, relpath b)] of adapter_args.fov_overlaps; each entry is [a, b, dx, dy] with image relpaths."""
    out = []
    for p in pairs or []:
        if not (isinstance(p, (list, tuple)) and len(p) == 4 and all(isinstance(v, int) for v in p[2:])):
            raise AdapterError(f"segpc2021: fov_overlaps entry {p!r} is not [relpath a, relpath b, dx, dy]")
        for r in p[:2]:
            m = MEMBER.match(str(r))
            if not m or m["kind"] != "x" or m["top"] not in {zip_folder(s) for s in SPLIT_ZIPS}:
                raise AdapterError(f"segpc2021: fov_overlaps names {r!r}, not a train / validation image")
        if p[0] == p[1]:
            raise AdapterError(f"segpc2021: fov_overlaps pairs {p[0]!r} with itself")
        out.append((str(p[0]), str(p[1])))
    return out


def overlap_groups(relpaths: list[str], pairs: list[tuple[str, str]]) -> dict[str, str]:
    """{relpath: group}: union-find over the pairs whose two images are both in `relpaths`; a group is named by its
    smallest relpath."""
    parent = {r: r for r in relpaths}

    def find(r: str) -> str:
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        return r

    for a, b in pairs:
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return {r: find(r) for r in relpaths}


# ---- adapter ----------------------------------------------------------------------------------------------------------
def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    base = ctx.raw / a.get("root", ROOT)
    guard_test(base)                                   # before anything is listed
    splits = [s for s in SPLIT_ZIPS if ctx.usable(s)]  # decided before a zip is opened
    if not splits:
        return
    values = {int(k): v for k, v in (a.get("mask_values") or {}).items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if not values or set(values.values()) != natives:
        raise AdapterError(f"segpc2021: adapter_args.mask_values {values} must map onto the natives {sorted(natives)}")
    value_of = {v: k for k, v in values.items()}
    paint = [value_of[n] for n in a.get("paint_order") or []]
    if sorted(paint) != sorted(values):
        raise AdapterError("segpc2021: adapter_args.paint_order must list every native once")
    ignore = set(a.get("ignore_members") or [])
    expected = a.get("expected") or {}
    derived = ctx.raw / "_derived"
    lm_dir = derived / ("labelmaps_" + "_over_".join(values[v] for v in reversed(paint)))
    items = []                                          # (split, image id, ZipInfo, mask members)
    jobs = []
    listed: set[str] = set()                            # every image member of the usable zips
    for split in splits:
        zpath = base / SPLIT_ZIPS[split]
        images, masks = list_split(zpath, split, ignore)
        check_expected(split, images, masks, expected.get(split))
        listed |= {info.filename for info in images.values()}
        folder = zip_folder(split)
        for i, info in sorted(images.items()):
            names = masks.get(i, [])
            if not names:
                ctx.stats["skip:no_instance_masks"] += 1
                continue
            items.append((split, i, info, names))
            png, meta = lm_dir / folder / f"{i}.png", lm_dir / folder / f"{i}.json"
            image_dst = derived / info.filename
            fresh = image_dst.exists() and image_dst.stat().st_size == info.file_size and png.exists() and meta.exists() \
                and json.loads(meta.read_text()).get("masks") == names
            if not fresh:
                meta.unlink(missing_ok=True)            # a stale sidecar (other mask members) forces a rebuild
                jobs.append((str(zpath), info, str(image_dst), names, paint, str(png), str(meta)))
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    done = run_jobs(build_item, jobs, workers)
    ctx.stats["images_extracted"] += sum(d["extracted"] for d in done)
    ctx.stats["labelmaps_built"] += sum(d["built"] for d in done)

    rels = [info.filename for _, _, info, _ in items]
    pairs = check_pairs(a.get("fov_overlaps"))
    for r in sorted({r for p in pairs for r in p}):
        split = next(s for s in SPLIT_ZIPS if r.startswith(zip_folder(s) + "/"))
        if split in splits and r not in listed:
            raise AdapterError(f"segpc2021: fov_overlaps names {r!r}, which is not an image of {SPLIT_ZIPS[split]}")
    groups = overlap_groups(rels, pairs)
    ctx.stats["fov_pairs_used"] += sum(1 for x, y in pairs if x in groups and y in groups)
    size_of = Counter(groups.values())
    for split, i, info, names in items:
        rel = info.filename
        folder = zip_folder(split)
        side = json.loads((lm_dir / folder / f"{i}.json").read_text())
        image = derived / rel
        with Image.open(image) as im:
            size = list(im.size)
        if side["size"] != size:
            raise AdapterError(f"segpc2021: label map of {rel} is {side['size']}, the image {size}")
        present = [v for v in side["present"] if v in values]
        if not present:
            ctx.stats["skip:empty_labelmap"] += 1
            continue
        for k in ("overlap_px", "conflict_px", "same_cell_pairs"):
            ctx.stats[f"{k}:{split}"] += side[k]
        ctx.stats[f"images:{split}:{size[0]}x{size[1]}"] += 1
        ctx.stats[f"instance_masks:{split}"] += len(names)
        if size_of[groups[rel]] > 1:
            ctx.stats["images_in_fov_groups"] += 1
        yield ctx.record(image, rel, split, mask=str(lm_dir / folder / f"{i}.png"),
                         mask_values={str(v): values[v] for v in present},
                         mask_labels=sorted(values[v] for v in present), size=size, group_override=groups[rel],
                         image_id=i, instance_masks=len(names))
    ctx.stats["groups"] += len(size_of)


# ---- field-of-view overlaps (measurement; the adapter reads the pinned result) ---------------------------------------
def thumbnails(img: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(low, middle, high) grey thumbnails of an image without its bottom OVERLAY_CROP rows: LO_WIDTH wide (float32),
    then exactly twice and four times that size (uint8)."""
    g = img.convert("L")
    w, h = g.size
    g = g.crop((0, 0, w, int(round(h * (1 - OVERLAY_CROP)))))
    lw, lh = LO_WIDTH, int(round(LO_WIDTH * g.size[1] / w))
    lo = np.asarray(g.resize((lw, lh), Image.BILINEAR), np.float32)
    mid = np.asarray(g.resize((2 * lw, 2 * lh), Image.BILINEAR), np.uint8)
    hi = np.asarray(g.resize((4 * lw, 4 * lh), Image.BILINEAR), np.uint8)
    return lo, mid, hi


def ncc_at(a: np.ndarray, b: np.ndarray, dx: int, dy: int, min_frac: float = MIN_OVERLAP) -> tuple[float, float]:
    """(NCC, overlap fraction) of a[y, x] against b[y - dy, x - dx] over their overlap; NCC -1 below min_frac."""
    h, w = a.shape
    ys, xs = slice(max(0, dy), min(h, h + dy)), slice(max(0, dx), min(w, w + dx))
    yb, xb = slice(max(0, -dy), min(h, h - dy)), slice(max(0, -dx), min(w, w - dx))
    pa, pb = a[ys, xs].astype(np.float64), b[yb, xb].astype(np.float64)
    frac = pa.size / (h * w)
    if frac < min_frac:
        return -1.0, frac
    pa, pb = pa - pa.mean(), pb - pb.mean()
    den = np.sqrt((pa * pa).sum() * (pb * pb).sum())
    return (float((pa * pb).sum() / den) if den > 0 else -1.0), frac


_ONES: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _ones(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """(FFT of the frame mask, overlap pixel count for every shift) of an h x w frame zero-padded to 2h x 2w."""
    if (h, w) not in _ONES:
        s = (2 * h, 2 * w)
        one = np.fft.rfft2(np.ones((h, w)), s=s)
        _ONES[(h, w)] = (one, np.rint(np.fft.irfft2(one * np.conj(one), s=s)))
    return _ONES[(h, w)]


def ncc_terms(lo: np.ndarray) -> dict:
    """FFT terms of one low thumbnail for masked_ncc(): the thumbnail normalized to zero mean and unit variance and
    zero-padded to twice its size, and its sum / sum of squares over the overlap for every shift, as the fixed (a) and
    as the moving (b) image (single precision; the overlap count n is shared by all thumbnails of one size)."""
    h, w = lo.shape
    s = (2 * h, 2 * w)
    one, n = _ones(h, w)
    z = (lo.astype(np.float64) - lo.mean()) / (lo.std() + 1e-6)
    fz, fz2 = np.fft.rfft2(z, s=s), np.fft.rfft2(z * z, s=s)

    def f32(x: np.ndarray) -> np.ndarray:
        return np.fft.irfft2(x, s=s).astype(np.float32)
    return {"fz": fz.astype(np.complex64), "sa": f32(fz * np.conj(one)), "sa2": f32(fz2 * np.conj(one)),
            "sb": f32(one * np.conj(fz)), "sb2": f32(one * np.conj(fz2)), "n": n}


def masked_ncc(ta: dict, tb: dict, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(NCC, overlap fraction) of b shifted onto a for EVERY shift (Padfield's masked normalized cross-correlation):
    index (uy, ux) is the shift dy = uy (uy < h) or uy - 2h, dx likewise. NCC is -1 where the overlap is below
    MIN_OVERLAP or flat."""
    h, w = shape
    n = ta["n"]
    sab = np.fft.irfft2(ta["fz"].astype(np.complex128) * np.conj(tb["fz"]), s=n.shape)
    nn = np.maximum(n, 1.0)
    sa, sb = ta["sa"].astype(np.float64), tb["sb"].astype(np.float64)
    num = sab - sa * sb / nn
    den = (ta["sa2"] - sa ** 2 / nn) * (tb["sb2"] - sb ** 2 / nn)
    frac = n / (h * w)
    ok = (frac >= MIN_OVERLAP) & (den > (1e-3 * nn) ** 2)
    ncc = np.full(n.shape, -1.0)
    ncc[ok] = num[ok] / np.sqrt(den[ok])
    return ncc, frac


def _shift(u: int, shape2: tuple[int, int]) -> tuple[int, int]:
    uy, ux = divmod(int(u), shape2[1])
    h, w = shape2[0] // 2, shape2[1] // 2
    return (ux if ux < w else ux - 2 * w), (uy if uy < h else uy - 2 * h)


def _refine(a: np.ndarray, b: np.ndarray, dx: int, dy: int) -> tuple[float, float, int, int]:
    """Best (NCC, overlap fraction, dx, dy) within +-2 px of (dx, dy)."""
    best = (-1.0, 0.0, dx, dy)
    for ddx in range(-2, 3):
        for ddy in range(-2, 3):
            n, f = ncc_at(a, b, dx + ddx, dy + ddy)
            if n > best[0]:
                best = (n, f, dx + ddx, dy + ddy)
    return best


def high_pass(hi: np.ndarray) -> np.ndarray:
    """A high thumbnail minus its Gaussian blur (HP_SIGMA): the fine structure (chromatin, debris, cell edges)."""
    g = hi.astype(np.float32)
    return g - ndimage.gaussian_filter(g, HP_SIGMA)


def score_pair(ta: dict, tb: dict, lo_shape, mid_a, mid_b, hi_a, hi_b, hp_a, hp_b) -> tuple:
    """(low NCC, refined NCC, refined overlap fraction, dx, dy at the high size, high-pass NCC) of b onto a. Every
    shift is scored at the low size (masked_ncc); two candidates, the best NCC x sqrt(overlap) and the best NCC among
    shifts overlapping at least CANDIDATE_OVERLAP, are refined +-2 px at twice and then four times the low size when
    their low NCC reaches REFINE_MIN, and the high-pass images are compared at the refined shift. Without a refined
    candidate the refined values are -1."""
    ncc, frac = masked_ncc(ta, tb, lo_shape)
    cands = {int(np.argmax(ncc * np.sqrt(frac))), int(np.argmax(np.where(frac >= CANDIDATE_OVERLAP, ncc, -1.0)))}
    best_lo = max(float(ncc.flat[u]) for u in cands)
    out = (best_lo, -1.0, 0.0, 0, 0, -1.0)
    for u in sorted(cands):
        if ncc.flat[u] < REFINE_MIN:
            continue
        dx, dy = _shift(u, ncc.shape)
        _, _, mx, my = _refine(mid_a, mid_b, 2 * dx, 2 * dy)
        n, f, hx, hy = _refine(hi_a, hi_b, 2 * mx, 2 * my)
        if n > out[1]:
            out = (float(ncc.flat[u]), n, f, hx, hy, ncc_at(hp_a, hp_b, hx, hy)[0])
    return out


def accept(ncc: float, frac: float, hp: float) -> bool:
    """The overlap rule (module docstring): a large overlap whose grey levels agree, or any overlap whose grey levels
    agree closely AND whose fine structure coincides (a lone dark nucleus on smooth background is not enough)."""
    return (frac >= LARGE_OVERLAP and ncc >= LARGE_NCC) or (ncc >= SMALL_NCC and hp >= SMALL_HP)


_FOV: dict = {}


def _fov_chunk(pairs: list[tuple[int, int]]) -> list[tuple]:
    t, lo, mid, hi, hp = _FOV["terms"], _FOV["lo"], _FOV["mid"], _FOV["hi"], _FOV["hp"]
    out = []
    for i, j in pairs:
        r = score_pair(t[i], t[j], lo[i].shape, mid[i], mid[j], hi[i], hi[j], hp[i], hp[j])
        if r[1] >= 0:
            out.append((i, j) + r)
    return out


def fov_overlaps(keys: list[str], sizes: list[tuple[int, int]], lo: list[np.ndarray], mid: list[np.ndarray],
                 hi: list[np.ndarray], workers: int = 1) -> list[dict]:
    """Overlapping fields of view among images of equal pixel size: every pair is scored (score_pair) and accepted by
    accept(). Returns [{a, b, dx, dy, ncc, hp, overlap, ncc_low}] with dx, dy in full-size pixels (b shifted by dx, dy
    lands on a), sorted by key. Uses fork workers when this process runs a single thread, else one process."""
    _FOV.update(terms=[ncc_terms(g) for g in lo], lo=lo, mid=mid, hi=hi, hp=[high_pass(h) for h in hi])
    pairs = [(i, j) for i in range(len(keys)) for j in range(i + 1, len(keys)) if sizes[i] == sizes[j]]
    chunks = [pairs[k:k + 400] for k in range(0, len(pairs), 400)]
    try:
        if workers > 1 and len(chunks) > 1 and threading.active_count() == 1:
            with ProcessPoolExecutor(max_workers=min(workers, len(chunks)),
                                     mp_context=multiprocessing.get_context("fork")) as ex:
                scored = [r for part in ex.map(_fov_chunk, chunks) for r in part]
        else:
            scored = [r for c in chunks for r in _fov_chunk(c)]
    finally:
        _FOV.clear()
    out = []
    for i, j, n_lo, n, frac, dx, dy, hp in scored:
        if not accept(n, frac, hp):
            continue
        w0, h0 = sizes[i]
        sx, sy = w0 / hi[i].shape[1], round(h0 * (1 - OVERLAY_CROP)) / hi[i].shape[0]
        a, b, dx, dy = (keys[i], keys[j], dx, dy) if keys[i] < keys[j] else (keys[j], keys[i], -dx, -dy)
        out.append({"a": a, "b": b, "dx": int(round(dx * sx)), "dy": int(round(dy * sy)), "ncc": round(n, 4),
                    "hp": round(hp, 4), "overlap": round(frac, 3), "ncc_low": round(n_lo, 4)})
    return sorted(out, key=lambda r: (r["a"], r["b"]))


def _load_thumbs(job: tuple[str, str]) -> tuple:
    zip_path, name = job
    with Image.open(io.BytesIO(_zip(zip_path).read(name))) as im:
        im.load()
        return (name, im.size) + thumbnails(im)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m data_engine.adapters.custom.segpc2021")
    ap.add_argument("--overlaps", action="store_true", help="measure field-of-view overlaps among the train and "
                    "validation images and print the pairs for adapter_args.fov_overlaps (the only action)")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    a = ap.parse_args(argv)
    if not a.overlaps:
        ap.error("nothing to do: pass --overlaps")
    from data_engine.download import raw_dir
    from data_engine.registry.ledger import load_entries
    entry = load_entries()["segpc2021_plasma_cells"]
    raw = raw_dir(entry)
    assert_not_quarantined(raw)
    args = entry.get("adapter_args") or {}
    base = raw / args.get("root", ROOT)
    guard_test(base)
    jobs = []
    for split in SPLIT_ZIPS:
        zpath = base / SPLIT_ZIPS[split]
        images, _ = list_split(zpath, split, set(args.get("ignore_members") or []))
        jobs += [(str(zpath), info.filename) for _, info in sorted(images.items())]
    workers = max(1, min(MAX_WORKERS, a.workers))
    loaded = run_jobs(_load_thumbs, jobs, workers)
    keys, sizes, lo, mid, hi = (list(t) for t in zip(*loaded))
    found = fov_overlaps(keys, sizes, lo, mid, hi, workers)
    print(json.dumps({"images": len(keys), "pairs": len(found), "overlaps": found}, indent=1))
    print("# adapter_args.fov_overlaps:")
    for r in found:
        print(f"  - [{r['a']}, {r['b']}, {r['dx']}, {r['dy']}]")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    raise SystemExit(main())
