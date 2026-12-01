"""FOCUS four-chamber view adapter (registry entry focus_fetal_heart, download_group focus_fetal_heart).

Layout (verified 2026-12-01 on FOCUS-dataset.zip, Zenodo 14597550, md5 as registered): the archive holds training/,
validation/ and testing/, each with images/<NNN>.png, annfiles_ellipse/<NNN>.txt, annfiles_rectangle/<NNN>.txt and
annfiles_mask/<NNN>-cardiac.png + <NNN>-thorax.png. Only training/ is extracted (fetch_config focus_fetal_heart): 200 images
001-200, 8-bit L, 959 x 661 (152), 1137 x 787 (18), 961 x 663 (15), 740 x 448 (10) and 640 x 392 (5), the FETAL_PLANES_DB
frame sizes. annfiles_ellipse: one line 'cx cy a b angle label' per structure, label 'cardiac' or 'thorax' (the registry
natives). annfiles_rectangle (the rotated boxes' corners) is not read. Masks: RGB PNGs with equal channels, values
{0, 255}, one 8-connected component, the image's size; each is its filled ellipse (IoU 0.974-0.999, median 0.994 over the
400 masks; the angle turns clockwise in image coordinates), and every cardiac mask lies inside its thorax mask (measured
2026-12-01).
Split: the official patient-level partition (paper section 3.1: 200 training / 50 validation / 50 test images of 217
subjects). Only <root>/images (training/) is listed; a validation or test folder on disk is never opened (counted).

Records: one per image. Label map <raw>/_derived/masks_v1/<NNN>.png painted in paint_order (thorax = 1, then cardiac = 2 on
top), so the map's thorax region excludes the heart, the larger structure losing the overlap as in chexmask and drac2022;
mask_values, mask_labels, one box per structure from its own full mask (pixel-inclusive extent), box_labels, size.
labels [] and count None (two fixed structures, not a counting task). Guards (AdapterError): an image without exactly one
ellipse line per structure, an unknown label, a missing, wrong-size, non-binary or multi-component mask, a mask whose IoU
with its ellipse is below min_ellipse_iou, a cardiac mask reaching outside the thorax mask by more than max_outside_frac,
or counts that differ from expected_counts.

Groups and sides (registry split.notes): every FOCUS image is a FETAL_PLANES_DB image (README: 'sourced from public
FETAL_PLANE database'). Each image is matched to the FETAL_PLANES_DB TRAINING images (source_match: the compact caches of
source_entries, long-hash distance <= max_match_dist). A matched image takes the FETAL_PLANES_DB patient group, as
'fetal_planes_db:<patient>' (patients filed twice under two numbers are one group, source_match.components), and that
patient's side (core's hash under holdout_namespace fetal_planes_db with source_holdout_frac 0.08), so it is held out here
exactly when its source is held out in fetal_planes_db_*. Measured 2026-12-01: 122 of the 200 images are byte-identical to
a FETAL_PLANES_DB training image (all 'Fetal thorax', 86 patients, 113 train / 9 holdout); the other 78 are farther than
0.35 from every one of them. Those are FETAL_PLANES_DB test images, which the fpdb_test reference set removes at shard build
(docs/compliance.md section 4), or images outside the cached training planes. They train (holdout_frac 0), each in its own
group 'focus_fetal_heart:<NNN>', unless near-copies (<= max_match_dist) link FOCUS images: linked images share one group
and side (a matched member's), and a linked set whose matched members disagree on the side is skipped.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.longhash_groups import link_pairs, long_hashes, union_groups
from data_engine.adapters.custom.source_match import SourceMatcher, cross_side_near_dups
from data_engine.adapters.masks import EIGHT
from data_engine.guard import assert_not_quarantined

DERIVED = "_derived/masks_v1"


def ellipse_mask(w: int, h: int, cx: float, cy: float, a: float, b: float, angle_deg: float) -> np.ndarray:
    """Pixels whose centres lie inside the ellipse (semi-axis a along the direction angle_deg, clockwise on screen)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    t = np.deg2rad(angle_deg)
    dx, dy = xx - cx, yy - cy
    u = dx * np.cos(t) + dy * np.sin(t)
    v = -dx * np.sin(t) + dy * np.cos(t)
    return (u / a) ** 2 + (v / b) ** 2 <= 1.0


def read_ellipses(path: Path) -> dict[str, tuple[float, float, float, float, float]]:
    out = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 6:
            raise AdapterError(f"focus: {path.name}: unexpected line {line!r}")
        if parts[5] in out:
            raise AdapterError(f"focus: {path.name}: two '{parts[5]}' ellipses")
        out[parts[5]] = tuple(float(v) for v in parts[:5])
    return out


def read_mask(path: Path, size: tuple[int, int]) -> np.ndarray:
    if not path.exists():
        raise AdapterError(f"focus: mask {path.name} missing")
    a = np.asarray(Image.open(path))
    if a.ndim == 3:
        if not (np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 1], a[..., 2])):
            raise AdapterError(f"focus: {path.name}: channels differ")
        a = a[..., 0]
    if (a.shape[1], a.shape[0]) != size:
        raise AdapterError(f"focus: {path.name}: size {a.shape[::-1]} differs from the image's {size}")
    if not set(np.unique(a).tolist()) <= {0, 255}:
        raise AdapterError(f"focus: {path.name}: values other than 0 / 255")
    m = a == 255
    if ndimage.label(m, structure=EIGHT)[1] != 1:
        raise AdapterError(f"focus: {path.name}: not one connected region")
    return m


def extent(m: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]


def _atomic_png(arr: np.ndarray, dst: Path) -> None:
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    Image.fromarray(arr).save(tmp, format="PNG")
    tmp.replace(dst)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    root = ctx.raw / a.get("root", "training")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    order = list(a.get("paint_order", ["thorax", "cardiac"]))
    if set(order) != natives:
        raise AdapterError(f"focus: paint_order {order} differs from the registry natives {sorted(natives)}")
    min_iou, max_out = float(a.get("min_ellipse_iou", 0.95)), float(a.get("max_outside_frac", 0.01))
    for p in sorted(ctx.raw.iterdir()):
        if p.is_dir() and not p.name.startswith("_") and p != root:
            ctx.stats[f"never_read_folder:{p.name}"] += 1
    images = sorted((root / "images").glob("*.png"))
    if not images:
        raise AdapterError(f"focus: no images in {root / 'images'}")
    derived = ctx.raw / DERIVED
    derived.mkdir(parents=True, exist_ok=True)
    items = {}
    for img in images:
        rel = img.relative_to(ctx.raw).as_posix()
        split = ctx.official_split(rel)
        if not ctx.usable(split):
            continue
        stem = img.stem
        with Image.open(img) as im:
            size = im.size
        ell = read_ellipses(root / "annfiles_ellipse" / f"{stem}.txt")
        if set(ell) != natives:
            raise AdapterError(f"focus: {stem}: ellipse labels {sorted(ell)}, expected {sorted(natives)}")
        masks = {}
        for lab in order:
            m = read_mask(root / "annfiles_mask" / f"{stem}-{lab}.png", size)
            e = ellipse_mask(size[0], size[1], *ell[lab])
            iou = float((e & m).sum() / max(1, (e | m).sum()))
            if iou < min_iou:
                raise AdapterError(f"focus: {stem}-{lab}: mask vs ellipse IoU {iou:.3f} < {min_iou}")
            ctx.stats["mask_ellipse_iou>=0.99" if iou >= 0.99 else "mask_ellipse_iou<0.99"] += 1
            masks[lab] = m
        if "cardiac" in masks and "thorax" in masks:
            out = float((masks["cardiac"] & ~masks["thorax"]).sum() / masks["cardiac"].sum())
            if out > max_out:
                raise AdapterError(f"focus: {stem}: {out:.1%} of the cardiac mask lies outside the thorax mask")
        lm = np.zeros((size[1], size[0]), np.uint8)
        for v, lab in enumerate(order, 1):
            lm[masks[lab]] = v
        dst = derived / f"{stem}.png"
        if not dst.exists() or not np.array_equal(np.asarray(Image.open(dst)), lm):
            _atomic_png(lm, dst)
        items[rel] = {"image": img, "split": split, "size": size, "mask": dst,
                      "mask_values": {str(v): lab for v, lab in enumerate(order, 1) if (lm == v).any()},
                      "boxes": [extent(masks[lab]) for lab in sorted(masks)], "box_labels": sorted(masks)}
    expected = a.get("expected_counts") or {}
    if expected.get("images") not in (None, len(items)):
        raise AdapterError(f"focus: {len(items)} training images, expected {expected['images']}")

    # ---- groups and sides from the FETAL_PLANES_DB training images --------------------------------------------------
    workers = int(a.get("workers", 6))
    max_dist = float(a["max_match_dist"])
    bits = long_hashes({r: it["image"] for r, it in items.items()}, ctx.raw / "_derived" / "longhash_images.json",
                       workers=workers)
    matcher = SourceMatcher(ctx, a["source_entries"], a["holdout_namespace"], float(a["source_holdout_frac"]), max_dist,
                            ctx.raw / "_derived" / f"longhash_pool_{a['holdout_namespace']}.json", workers=workers)
    matches = {}
    for rel in sorted(items):
        m, reason = matcher.match(bits[rel])
        matches[rel] = m
        ctx.stats["fpdb_training_match" if m else reason] += 1
    linked = union_groups(sorted(items), link_pairs(bits, max_dist))
    members_of: dict[str, list[str]] = {}
    for r in sorted(linked):
        members_of.setdefault(linked[r], []).append(r)
    ctx.stats["focus_near_copy_sets"] = sum(len(v) > 1 for v in members_of.values())
    ns = a["holdout_namespace"]
    group, side = {}, {}
    for comp, members in sorted(members_of.items()):
        found = sorted({(matches[r]["group"], matches[r]["split"]) for r in members if matches[r]})
        if len({s for _, s in found}) > 1:
            ctx.stats["skip:near_copies_on_both_sides"] += len(members)
            continue
        for r in members:
            if matches[r]:
                group[r], side[r] = f"{ns}:{matches[r]['group']}", matches[r]["split"]
            elif found:                                      # a near-copy of a matched FOCUS image: its patient and side
                group[r], side[r] = f"{ns}:{found[0][0]}", found[0][1]
                ctx.stats["unmatched_linked_to_matched"] += 1
            else:
                group[r] = f"{ctx.entry['id']}:{Path(comp).stem}"
                side[r] = ctx.assign(group[r])               # holdout_frac 0: train
                ctx.stats["unmatched_own_group"] += 1
    for x, y, _ in cross_side_near_dups({r: bits[r] for r in side}, side, max_dist):
        for r in (x, y):                                     # near-copies on both sides of the holdout: drop both
            if side.pop(r, None) is not None:
                ctx.stats["skip:near_copies_on_both_sides"] += 1
    if expected.get("matched") not in (None, sum(bool(matches[r]) for r in side)):
        raise AdapterError(f"focus: {sum(bool(matches[r]) for r in side)} images matched FETAL_PLANES_DB training images, "
                           f"expected {expected['matched']}")
    for rel in sorted(side):
        it, m = items[rel], matches[rel]
        rec = ctx.record(it["image"], rel, it["split"], group_override=group[rel], mask=str(it["mask"]),
                         mask_values=it["mask_values"], mask_labels=sorted(it["mask_values"].values()),
                         boxes=it["boxes"], box_labels=it["box_labels"], size=[it["size"][0], it["size"][1]])
        rec["split"] = side[rel]
        if m:
            rec.update(source_entry_relpath=m["source_relpath"], source_distance=m["distance"])
        yield rec
