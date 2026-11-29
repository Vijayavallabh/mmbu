"""SegSperm adapter (registry segsperm_parts; download_group segsperm).

Layout (verified 2026-11-28 on SegSperm.zip, 28,704,325 bytes, sha256 339a66bd...: 1,333 file members, of which the 865
listed 'keep' were extracted after the member review recorded in fetch_config segsperm.extract), below <raw>/SegSperm/:
  README.txt               the archive's own description (test 119, test_small 23 three-rater images, train 432)
  train/images/<n>.png     432 grey (mode L) 512 x 512 frames, n = 0..431; the names carry no video id
  train/GT1_full/<n>.png   the first rater's full-sperm masks, same names: mode L (362) or LA (70; alpha is 255 wherever
                           L > 0, so L is the mask). Foreground is 255 (381 masks) or 244 (51); six masks also hold a few
                           stray low values (3, 4 or 7: 15-41 px blobs in five masks, a 1,403 px band along the top edge of
                           429.png) that are not annotation and count as background.
The official test set (test/, 119 images of 9 videos) and its three-rater subset (test_small/, 23 test images with head /
tail / full masks of raters GT1-GT3) were never extracted. Anything below the root other than README.txt and train/{images,
GT1_full}/<n>.png, any path matching adapter_args.never_open, an image without a mask (or the reverse) or a count other
than expected_images raises before an image is opened.

Split: every record is official 'train' (decided from the folder, ctx.usable, before any file is read).
Labels: one native, 'full sperm' (README.txt: 'segmentation masks of head, tail and full sperm'; the folder GT1_full). Per
mask: foreground = L >= 128; 8-connected pieces under speck_area px are erased (one 11 px piece in 183.png); the label map
(value 1 = 'full sperm') goes to <raw>/_derived/masks/<n>.png (atomic writes, rewritten on every run). No training image
has a head or tail mask (those exist for the 23 test_small images only), so the registry's head / tail label space is
not available. Boxes: one per remaining 8-connected piece (>= box_min_area px). Sperm whose outlines touch or cross form
one piece, so a piece is not always one sperm: detection_ok is False and count None (no detection or counting task).

Copies: frames whose PNG bytes are identical (md5) are copies of one image. When the copies' label maps are equal, the
lowest file id is kept and the others are dropped (skip:identical_copy). When they differ, nothing tells which mask is
right, so every copy is dropped (skip:conflicting_mask_copy). Both cases are found from the data (image md5, then the
label maps compared), never from a list. On the release (checked 2026-11-29): 11 byte-identical pairs. In 10 of them the
first rater's two masks differ (IoU 0.53-0.77: 5/397, 10/364, 100/405, 106/379, 133/375, 162/377, 193/366, 202/376,
261/400, 413/422), so those 20 frames are dropped; in 56/367 the mask files differ only in their encoding (L vs LA) and the
label maps are equal, so 56 is kept and 367 is dropped. 411 records remain. Dropped frames still take part in the links
below, so the groups are the clusters of all 432 frames.

Groups (split.group_key near_duplicate_cluster): 432 frames come from 40 videos (DataCite description), but no video id is
published and the frame numbers are shuffled (one scene's frames are spread over the whole range). Frames are joined by
union-find over three links, calibrated on all 93,096 pairs (2026-11-28; pairs in every band viewed):
  T1  long-hash distance (data_engine.decontam.hashing.long_hash, normalized Hamming) <= hash_max (0.41): every pair viewed
      at 0.38-0.41 is one scene (same background, sperm moved);
  T2  long-hash distance <= hash_mad[0] (0.45) and 64 x 64 grey thumbnail MAD <= hash_mad[1] (1.0): the pairs at hash
      0.41-0.45 with MAD < 1 are one scene; with MAD 1-2 they include different fields of similar illumination;
  T3  background similarity >= bg_min (0.45): masked normalized cross-correlation (Padfield) of the static background,
      sperm masked out (GT1_full dilated by bg_dilate px), on band-passed (Gaussian 0.7 minus 5.0) 128 x 128 box
      thumbnails z-scored over the unmasked pixels, best over shifts up to bg_shift px of the thumbnail (96 px of the
      frame) with >= half of the smaller unmasked area in common. It joins shifted crops and exposure changes of one
      field that the hash misses (e.g. 22~327 0.71, 122~69 0.69, 139~10 0.55); different fields score 0.05-0.2, and the
      histogram has its valley at 0.40-0.50.
Result on the release: 35 clusters of the 432 frames (the largest 116 frames of fields that overlap in a chain, then 45,
34, 32, 30, 28, 27, 25, 24, 23, 7, four of 4, two of 3, one of 2 and 17 single frames). The 411 records left after the copy
drops fall in the same 35 groups (110, 45, 34, 32, 29, 25, 24, 23, 22, 21, 7, four of 4, one of 3, one of 2 and 18 single
records). The links are cached in <raw>/_derived/near_dup_pairs.json, keyed by every image's relpath and md5 and by the
settings. A group is named by the smallest relpath among its records. A group with more than one label would be dropped
and counted (conflicting_label_clusters); with one native there is none.
The links do not join every crop of one field: the frames are 512 px crops of larger video frames, and two crops of one
video frame can overlap at shifts up to about 400 px, beyond the 96 px that T3 searches. The 2026-11-28 verification found
9 of the 38 frames of the former hash-order holdout (holdout_frac 0.08) overlapping training frames that way (>= 15% of
the frame in common). Such crops could not be grouped reliably, so the entry keeps no holdout (below); the groups still
drive whole-group drops in the reference-set dedup.
Holdout: none on the release (registry holdout_frac 0: every record is 'train', so the entry gives no MSV-ID items; user
decision 2026-11-29). For a positive holdout_frac, groups are taken in core's group-hash order (sha1('segsperm::<group>'),
lowest first) until they hold >= holdout_frac of the records, skipping a group that would lift the share above
holdout_max_share (required with a positive holdout_frac).
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import fft as sfft
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.near_dup_tiers import _atomic_write, union_groups
from data_engine.adapters.masks import EIGHT
from data_engine.decontam.hashing import long_hash
from data_engine.guard import assert_not_quarantined

ROOT = "SegSperm"
NATIVE = "full sperm"
NAME = re.compile(r"^(0|[1-9]\d*)\.png$")
FG_MIN = 128                       # mask foreground threshold on the L channel
THUMB = 64                         # thumbnail side for the MAD
BG_SIDE, BG_SIGMAS, BG_BORDER, BG_OVERLAP = 128, (0.7, 5.0), 3, 0.5
FFT_WORKERS = 8


# ---- layout ------------------------------------------------------------------------------------------------------------
def list_frames(root: Path, expected: int, never_open) -> list[str]:
    """Names '<n>.png' of the training frames, sorted by n. Raises on anything else below the root (test material or an
    unexpected file), on a path matching a never_open glob, on unpaired images / masks and on a count other than expected."""
    if not root.is_dir():
        raise AdapterError(f"segsperm: {root} does not exist")
    top = sorted(p.name for p in root.iterdir())
    if top != ["README.txt", "train"]:
        raise AdapterError(f"segsperm: {root} holds {top}; expected exactly README.txt and train/ (test/ and test_small/ "
                           "are official test material and must not be on disk)")
    for p in root.rglob("*"):
        rel = f"{ROOT}/{p.relative_to(root).as_posix()}"
        if any(fnmatch.fnmatch(rel, g) or fnmatch.fnmatch(rel, g.rstrip("/") + "/*") for g in never_open or []):
            raise AdapterError(f"segsperm: {rel} matches adapter_args.never_open; delete it")
    train = root / "train"
    sub = sorted(p.name for p in train.iterdir())
    if sub != ["GT1_full", "images"]:
        raise AdapterError(f"segsperm: {train} holds {sub}; expected exactly GT1_full/ and images/")
    names = {}
    for d in sub:
        entries = sorted((train / d).iterdir())
        bad = [p.name for p in entries if not (p.is_file() and NAME.match(p.name))]
        if bad:
            raise AdapterError(f"segsperm: unexpected entries in train/{d}/: {bad[:5]}")
        names[d] = {p.name for p in entries}
    if names["images"] != names["GT1_full"]:
        diff = sorted(names["images"] ^ names["GT1_full"])
        raise AdapterError(f"segsperm: images and GT1_full masks are not paired: {diff[:5]}")
    if len(names["images"]) != int(expected):
        raise AdapterError(f"segsperm: {len(names['images'])} training frames, expected {expected}")
    return sorted(names["images"], key=lambda n: int(n[:-4]))


def label_map(mask_path: Path, speck_area: int) -> np.ndarray:
    """uint8 label map (1 = full sperm) of a GT1_full mask: L >= FG_MIN, 8-connected pieces < speck_area px erased."""
    with Image.open(mask_path) as mm:
        fg = np.asarray(mm.convert("L")) >= FG_MIN     # LA masks: L carries the mask (alpha 255 wherever L > 0)
    cc, n = ndimage.label(fg, structure=EIGHT)
    if n:
        sizes = np.bincount(cc.ravel())
        small = np.nonzero(sizes < int(speck_area))[0]
        small = small[small > 0]
        if len(small):
            fg = fg & ~np.isin(cc, small)
    return fg.astype(np.uint8)


def piece_boxes(lm: np.ndarray, min_area: int) -> list[list[float]]:
    """[x, y, w, h] of every 8-connected piece of the label map with >= min_area px, in raster order of the pieces."""
    cc, n = ndimage.label(lm > 0, structure=EIGHT)
    out = []
    for i, sl in enumerate(ndimage.find_objects(cc), start=1):
        if sl is None or int((cc[sl] == i).sum()) < int(min_area):
            continue
        ys, xs = sl
        out.append([float(xs.start), float(ys.start), float(xs.stop - xs.start), float(ys.stop - ys.start)])
    return out


def copy_drops(names: list[str], md5_of: dict[str, str], maps: dict[str, np.ndarray]) -> dict[str, str]:
    """{name: skip reason} for byte-identical frames (same md5): when every copy's label map equals the first's, the lowest
    file id is kept and the others get 'skip:identical_copy'; when any differs, every copy gets 'skip:conflicting_mask_copy'.
    `names` are sorted by file id."""
    sets = defaultdict(list)
    for n in names:
        sets[md5_of[n]].append(n)
    drop = {}
    for ns in sets.values():
        if len(ns) < 2:
            continue
        if all(np.array_equal(maps[ns[0]], maps[k]) for k in ns[1:]):
            drop.update({k: "skip:identical_copy" for k in ns[1:]})
        else:
            drop.update({k: "skip:conflicting_mask_copy" for k in ns})
    return drop


# ---- near-duplicate links ------------------------------------------------------------------------------------------------
def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _bg_features(img_path: Path, mask_path: Path, dilate: int) -> tuple[np.ndarray, np.ndarray]:
    """Band-passed, z-scored BG_SIDE x BG_SIDE thumbnail of the frame with the sperm (mask dilated) and a border masked to 0,
    and the float valid-pixel mask."""
    with Image.open(img_path) as im:
        g = np.asarray(im.convert("L"), np.float32)
    with Image.open(mask_path) as mm:
        fg = np.asarray(mm.convert("L")) >= FG_MIN
    fg = ndimage.binary_dilation(fg, iterations=int(dilate))
    small = np.asarray(Image.fromarray(g).resize((BG_SIDE, BG_SIDE), Image.BOX), np.float64)
    valid = np.asarray(Image.fromarray((~fg).astype(np.uint8) * 255).resize((BG_SIDE, BG_SIDE), Image.BOX)) > 250
    valid[:BG_BORDER, :] = valid[-BG_BORDER:, :] = False
    valid[:, :BG_BORDER] = valid[:, -BG_BORDER:] = False
    bp = ndimage.gaussian_filter(small, BG_SIGMAS[0]) - ndimage.gaussian_filter(small, BG_SIGMAS[1])
    v = bp[valid]
    if v.size < 16:
        return np.zeros_like(bp), np.zeros_like(bp)
    bp = np.where(valid, (bp - v.mean()) / (v.std() + 1e-9), 0.0)
    return bp, valid.astype(np.float64)


def background_ncc(feats: list[tuple[np.ndarray, np.ndarray]], max_shift: int) -> np.ndarray:
    """Symmetric matrix of the best masked normalized cross-correlation over shifts |dx|, |dy| <= max_shift with an overlap
    of >= BG_OVERLAP x the smaller valid area (-1 where no shift qualifies)."""
    n = len(feats)
    pad = BG_SIDE + int(max_shift)                     # zero padding: no wrap-around for the shifts read
    A = np.stack([f[0] for f in feats])
    M = np.stack([f[1] for f in feats])
    area = M.sum(axis=(1, 2))
    FA = sfft.rfft2(A, s=(pad, pad), workers=FFT_WORKERS)
    FA2 = sfft.rfft2(A * A, s=(pad, pad), workers=FFT_WORKERS)
    FM = sfft.rfft2(M, s=(pad, pad), workers=FFT_WORKERS)
    sh = np.r_[0:max_shift + 1, pad - max_shift:pad]
    out = np.full((n, n), -1.0, np.float32)

    def corr(F1, F2):
        return sfft.irfft2(F1 * np.conj(F2), s=(pad, pad), workers=FFT_WORKERS)[:, sh][:, :, sh]
    for i in range(n):
        sl = slice(i, n)
        num = corr(FA[i][None], FA[sl])
        ov = corr(FM[i][None], FM[sl])
        ea = corr(FA2[i][None], FM[sl])
        eb = corr(FM[i][None], FA2[sl])
        need = BG_OVERLAP * np.minimum(area[i], area[sl])[:, None, None]
        ok = (ov >= need) & (ea > 1e-6) & (eb > 1e-6)
        ncc = np.where(ok, num / np.sqrt(np.maximum(ea * eb, 1e-12)), -1.0)
        out[i, sl] = ncc.reshape(len(ncc), -1).max(axis=1)
    out = np.maximum(out, out.T)
    np.fill_diagonal(out, 1.0)
    return out


def near_dup_links(raw: Path, rels: list[str], md5s: dict[str, str], masks: dict[str, Path], args: dict,
                   cache: Path) -> list[list]:
    """[[relpath a, relpath b, hash distance, MAD, background NCC, tier], ...] (a < b) of every linked pair; cached in `cache`,
    keyed by (relpath, md5) of every image (md5s: {relpath: md5 of the image bytes}) and by the settings."""
    rels = sorted(rels)
    settings = {"method": "segsperm T1 hash | T2 hash+MAD | T3 masked background NCC",
                "hash_max": float(args["hash_max"]), "hash_mad": [float(v) for v in args["hash_mad"]],
                "bg_min": float(args["bg_min"]), "bg_shift": int(args["bg_shift"]), "bg_dilate": int(args["bg_dilate"]),
                "thumb": THUMB, "bg_side": BG_SIDE, "bg_sigmas": list(BG_SIGMAS), "bg_border": BG_BORDER,
                "bg_overlap": BG_OVERLAP, "fg_min": FG_MIN}
    images = [[r, md5s[r]] for r in rels]
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("images") == images and c.get("settings") == settings:
            return c["pairs"]
    bits, thumbs, feats = [], [], []
    for r in rels:
        with Image.open(raw / r) as im:
            rgb = im.convert("RGB")
        bits.append(long_hash(rgb))
        thumbs.append(np.asarray(rgb.convert("L").resize((THUMB, THUMB), Image.BILINEAR), dtype=np.float32))
        feats.append(_bg_features(raw / r, masks[r], settings["bg_dilate"]))
    signs = np.where(np.stack(bits), 1.0, -1.0).astype(np.float32)
    nb = signs.shape[1]
    dist = (nb - signs @ signs.T) / (2 * nb)
    T = np.stack(thumbs)
    bg = background_ncc(feats, settings["bg_shift"])
    pairs = []
    for i in range(len(rels)):
        mad = np.abs(T[i + 1:] - T[i]).mean(axis=(1, 2))
        for k, j in enumerate(range(i + 1, len(rels))):
            d, m, b = float(dist[i, j]), float(mad[k]), float(bg[i, j])
            tier = ("T1" if d <= settings["hash_max"] else
                    "T2" if d <= settings["hash_mad"][0] and m <= settings["hash_mad"][1] else
                    "T3" if b >= settings["bg_min"] else None)
            if tier:
                pairs.append([rels[i], rels[j], round(d, 4), round(m, 3), round(b, 4), tier])
    _atomic_write(cache, json.dumps({"settings": settings, "images": images, "pairs": pairs}, indent=0))
    return pairs


def _h(key: str, group: str) -> float:
    return int(hashlib.sha1(f"{key}::{group}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def holdout_groups(key: str, sizes: dict[str, int], frac: float, max_share: float) -> set[str]:
    """Groups in core's hash order (sha1('<key>::<group>'), lowest first) until they hold >= frac of the records; a group
    that would lift the share above max_share is skipped."""
    total = sum(sizes.values())
    chosen, n = set(), 0
    for g in sorted(sizes, key=lambda g: (_h(key, g), g)):
        if n >= frac * total:
            break
        if n + sizes[g] > max_share * total:
            continue
        chosen.add(g)
        n += sizes[g]
    return chosen


# ---- records ----------------------------------------------------------------------------------------------------------
def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if "holdout_frac" in a and float(a["holdout_frac"]) > 0 and "holdout_max_share" not in a:
        raise AdapterError("segsperm: a positive holdout_frac needs holdout_max_share (hash-order holdout, see the module "
                           "docstring)")
    if not ctx.usable("train"):              # every frame is official train (the test folders were never extracted)
        return
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if natives != {NATIVE}:
        raise AdapterError(f"segsperm: the registry natives {sorted(natives)} must be exactly ['{NATIVE}']")
    root = ctx.raw / ROOT
    names = list_frames(root, int(a["expected_images"]), a.get("never_open"))
    rel_of = {n: f"{ROOT}/train/images/{n}" for n in names}
    mask_of = {rel_of[n]: root / "train" / "GT1_full" / n for n in names}
    speck, box_min = int(a.get("speck_area", 20)), int(a.get("box_min_area", 20))
    md5_of = {n: _md5(ctx.raw / rel_of[n]) for n in names}
    maps = {n: label_map(mask_of[rel_of[n]], speck) for n in names}
    drop = copy_drops(names, md5_of, maps)
    out_dir = ctx.raw / "_derived" / "masks"
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = {}
    for n in names:
        if n in drop:
            ctx.stats[drop[n]] += 1
            continue
        lm = maps[n]
        if not lm.any():
            ctx.stats["skip:empty_mask"] += 1
            continue
        mpath = out_dir / n
        tmp = mpath.with_name(f".{mpath.stem}.tmp.png")
        Image.fromarray(lm).save(tmp)
        tmp.replace(mpath)
        boxes = piece_boxes(lm, box_min)
        ctx.stats["pieces"] += len(boxes)
        fields[rel_of[n]] = {"mask": str(mpath), "boxes": boxes, "size": [int(lm.shape[1]), int(lm.shape[0])]}
    ctx.stats["byte_identical_sets"] += len({md5_of[n] for n in drop})
    all_rels = [rel_of[n] for n in names]                # every frame links, dropped copies included (module docstring)
    pairs = near_dup_links(ctx.raw, all_rels, {rel_of[n]: md5_of[n] for n in names}, mask_of, a,
                           ctx.raw / "_derived" / "near_dup_pairs.json")
    comp = union_groups(all_rels, [(x, y) for x, y, *_ in pairs])
    rels = sorted(fields)
    name_of = {}
    for r in rels:
        name_of.setdefault(comp[r], r)                   # a group is named by the smallest relpath among its records
    root_of = {r: name_of[comp[r]] for r in rels}
    labels_of = defaultdict(set)
    for r in rels:
        labels_of[root_of[r]].add(NATIVE)                                   # one native: no conflicting cluster possible
    conflicted = {g for g, labs in labels_of.items() if len(labs) > 1}
    size = Counter(root_of[r] for r in rels if root_of[r] not in conflicted)
    key = (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]
    held = holdout_groups(key, dict(size), float(a.get("holdout_frac", 0.08)), float(a.get("holdout_max_share", 0.15)))
    ctx.stats["near_dup_pairs"] += len(pairs)
    ctx.stats.update(f"near_dup_tier:{t}" for *_, t in pairs)
    ctx.stats["conflicting_label_clusters"] += len(conflicted)
    ctx.stats["groups"] += len(size)
    ctx.stats["holdout_groups"] += len(held)
    ctx.stats["largest_group"] = max(ctx.stats["largest_group"], max(size.values(), default=0))
    for r in rels:
        g = root_of[r]
        if g in conflicted:
            ctx.stats["skip:conflicting_label_cluster"] += 1
            continue
        f = fields[r]
        rec = ctx.record(ctx.raw / r, r, "train", group_override=g, labels=[NATIVE], mask=f["mask"],
                         mask_values={"1": NATIVE}, mask_labels=[NATIVE], boxes=f["boxes"],
                         box_labels=[NATIVE] * len(f["boxes"]), count=None, size=f["size"], detection_ok=False,
                         cluster_size=size[g])
        rec["split"] = "holdout" if g in held else "train"
        yield rec
