"""Large-scale fetal head biometry adapter (registry entry fetal_head_biometry, download_group fetal_head_biometry).

Layout (verified 2026-12-01 on the four plane-group zips of Zenodo 8265464, md5 as registered; fetch_config
fetal_head_biometry writes only these members, fetch_lists/fetal_head_biometry_members.py):
  Trans-thalamic/Trans-thalamic/<name>.png (1,565), Trans-cerebellum/Trans-cerebellum/<name>.png (684),
  Trans-ventricular/Trans-ventricular/<name>.png (584): FETAL_PLANES_DB file names (Patient<5 digits>_Plane3_<i>_of_<n>,
  two with an extra '_<k>'), 959 x 661 after the authors' resize (data article section 3.1)
  Diverse Fetal Head Images/Orginal_train_images_to_959_661/<name>.png (999): HC18 training file names (<NNN>_[<k>]HC)
  <group folder>/<group>-CVAT.zip and 'Diverse Fetal Head Images/Test-Dataset-CVAT.zip' ('Test-Dataset' is the annotation
  tool's task name, not a split: the release has none): annotations.xml in 'CVAT for images 1.1' form, one <image> per
  image of the group (name, width 959, height 661), each with an ellipse 'Brain' (cx, cy, rx, ry, rotation) and boxes
  'CSP' / 'LV' (xtl, ytl, xbr, ybr, rotation), the registry natives. Every image carries at least one shape (the authors
  discarded images without any class).
Geometry: rotation in degrees, clockwise on screen, about the shape's centre. Checked 2026-12-01 against the release's own
'Segmentation mask 1.1' exports (read in memory, never extracted; 586 images, up to 150 per group): the Brain ellipse
rasterized this way matches the released class mask with IoU >= 0.983 (median 0.995) outside the boxes, the CSP / LV boxes
with median IoU 0.973 / 0.977 (the opposite rotation sign gives medians 0.948 / 0.773 / 0.681). The export is not used:
where a box and the ellipse share one z-order it paints the brain over the box, which hides every CSP box of the diverse
group (491 of 491) and 16 of its 526 LV boxes, and 111 of the 2,360 boxes of the three plane groups (all images).
Label map (<raw>/_derived/masks_v1/<group>/<stem>.png): each shape's filled polygon (ellipse as a 720-gon) in paint_order,
Brain first and CSP, LV on top, so both stay visible inside the brain (the brain region of the map excludes them, as the
larger structure loses the overlap in chexmask and drac2022). mask_labels = the classes left with pixels. Boxes: one per
shape, the pixel-inclusive extent of its own full region (clipped to the frame); a shape with no pixel in the frame is
dropped (counted). labels [] and count None (no counting task).

Splits and groups (registry split.notes; the independent verification of the registration, 2026-11-30): the release
defines no split, and it re-annotates FETAL_PLANES_DB images of both of that set's partitions (plane groups) and the HC18
training set (diverse group). An image is kept only when it matches a TRAINING image of its source (source_match: compact
caches of the source entries; 1023-bit long-hash distance <= max_match_dist, which ignores the non-uniform resize; when
the file name names a source training image, that image must be among the matches): FETAL_PLANES_DB training images
(fetal_planes_db_plane / fetal_planes_db_brain_plane) for the plane groups, hc18_fetal_head training images for the
diverse group (HC18's official test images reuse the same file names, so the name alone proves nothing). Every other
image is dropped, before and independently of the standard fpdb_test dedup at shard build. A kept image takes its
source's group ('fetal_planes_db:<patient>' with FETAL_PLANES_DB patients filed twice joined, or 'hc18:<examination>')
and side (core's hash under holdout_namespace fetal_planes_db / hc18 with the source's holdout_frac), so it is held out
here exactly when its source is held out. Kept images within max_match_dist of each other on different sides are both
dropped (counted). Diagnostics: the plane group vs the matched image's FETAL_PLANES_DB brain-plane label, and file-name
agreement.
Measured 2026-12-01 (max_match_dist 0.10 sits in a wide gap): 1,483 of the 2,833 plane-group images are within 0.014
(median 0.002) of a FETAL_PLANES_DB training image, and the file name names one of the matches for all but two (both
renamed copies, '..._10_of_13_2' / '..._11_of_13_1', matched by content); the other 1,350 are 0.26 or more from every
FETAL_PLANES_DB training image and are dropped. All 999 diverse images are within 0.008 of the hc18_fetal_head training
image of the same name (images of different HC18 examinations are >= 0.28 apart). Kept: 2,482 images, 200 on the holdout
side; the plane group agrees with the matched image's FETAL_PLANES_DB brain-plane label for all 1,483 plane-group images.
"""
from __future__ import annotations

import io
import os
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.longhash_groups import long_hashes
from data_engine.adapters.custom.source_match import SourceMatcher, cross_side_near_dups
from data_engine.guard import assert_not_quarantined

DERIVED = "_derived/masks_v1"


def ellipse_polygon(cx: float, cy: float, rx: float, ry: float, rotation: float, n: int = 720) -> list[tuple[float, float]]:
    t = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    th = np.deg2rad(rotation)
    x = cx + rx * np.cos(t) * np.cos(th) - ry * np.sin(t) * np.sin(th)
    y = cy + rx * np.cos(t) * np.sin(th) + ry * np.sin(t) * np.cos(th)
    return list(zip(x.tolist(), y.tolist()))


def box_polygon(xtl: float, ytl: float, xbr: float, ybr: float, rotation: float) -> list[tuple[float, float]]:
    cx, cy, th = (xtl + xbr) / 2, (ytl + ybr) / 2, np.deg2rad(rotation)
    out = []
    for x, y in ((xtl, ytl), (xbr, ytl), (xbr, ybr), (xtl, ybr)):
        dx, dy = x - cx, y - cy
        out.append((cx + dx * np.cos(th) - dy * np.sin(th), cy + dx * np.sin(th) + dy * np.cos(th)))
    return out


def fill(poly: list[tuple[float, float]], w: int, h: int) -> np.ndarray:
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).polygon(poly, fill=1, outline=1)
    return np.asarray(im).astype(bool)


def read_cvat(zip_path: Path) -> dict[str, dict]:
    """{image name: {"size": (w, h), "shapes": [(label, kind, polygon)]}} from the CVAT sub-zip's annotations.xml."""
    with zipfile.ZipFile(zip_path) as z:
        root = ET.fromstring(z.read("annotations.xml"))
    out = {}
    for im in root.iter("image"):
        name = im.get("name")
        if name in out:
            raise AdapterError(f"biometry: {zip_path.name}: image {name!r} annotated twice")
        shapes = []
        for s in im:
            rot = float(s.get("rotation") or 0.0)
            if s.tag == "ellipse":
                poly = ellipse_polygon(*(float(s.get(k)) for k in ("cx", "cy", "rx", "ry")), rot)
            elif s.tag == "box":
                poly = box_polygon(*(float(s.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")), rot)
            else:
                raise AdapterError(f"biometry: {zip_path.name}: {name}: unexpected shape <{s.tag}>")
            shapes.append((s.get("label"), s.tag, poly))
        out[name] = {"size": (int(im.get("width")), int(im.get("height"))), "shapes": shapes}
    return out


def extent(m: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]


def _atomic_png(arr: np.ndarray, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    Image.fromarray(arr).save(tmp, format="PNG")
    tmp.replace(dst)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    order = list(a.get("paint_order", ["Brain", "CSP", "LV"]))
    if set(order) != natives:
        raise AdapterError(f"biometry: paint_order {order} differs from the registry natives {sorted(natives)}")
    shape_kind = a.get("shape_kinds", {"Brain": "ellipse", "CSP": "box", "LV": "box"})
    expected = a.get("expected_counts") or {}
    items = {}
    for g in a["groups"]:
        folder = ctx.raw / g["folder"]
        images = sorted(folder.glob("*.png"))
        ann = read_cvat(ctx.raw / g["cvat"])
        names = {p.name for p in images}
        if names != set(ann):
            raise AdapterError(f"biometry: {g['folder']}: {len(names - set(ann))} images without and "
                               f"{len(set(ann) - names)} annotations without a partner")
        want = (expected.get("images") or {}).get(g["name"])
        if want not in (None, len(images)):
            raise AdapterError(f"biometry: {g['name']}: {len(images)} images, expected {want}")
        for img in images:
            rel = img.relative_to(ctx.raw).as_posix()
            split = ctx.official_split(rel)
            if not ctx.usable(split):
                continue
            with Image.open(img) as im:
                size = im.size
            info = ann[img.name]
            if info["size"] != size:
                raise AdapterError(f"biometry: {rel}: image {size} vs annotation {info['size']}")
            if not info["shapes"]:
                ctx.stats["skip:no_shape"] += 1
                continue
            items[rel] = {"image": img, "split": split, "size": size, "group": g, "shapes": info["shapes"]}
            ctx.stats[f"images:{g['name']}"] += 1

    # ---- keep only images matched to a TRAINING image of their source -----------------------------------------------
    workers = int(a.get("workers", 6))
    max_dist = float(a["max_match_dist"])
    bits = long_hashes({r: it["image"] for r, it in items.items()}, ctx.raw / "_derived" / "longhash_images.json",
                       workers=workers)
    matchers = {}
    for name, src in sorted(a["sources"].items()):
        matchers[name] = SourceMatcher(ctx, src["entries"], src["holdout_namespace"], float(src["holdout_frac"]), max_dist,
                                       ctx.raw / "_derived" / f"longhash_pool_{src['holdout_namespace']}.json",
                                       workers=workers)
    kept = {}
    for rel in sorted(items):
        g = items[rel]["group"]
        src = a["sources"][g["source"]]
        m, reason = matchers[g["source"]].match(bits[rel], hint=src.get("name_prefix", "") + Path(rel).name)
        if m is None:
            ctx.stats[f"{reason}:{g['name']}"] += 1
            continue
        ctx.stats[f"kept:{g['name']}"] += 1
        ctx.stats["file_name_names_the_match" if m["name_agrees"] else "content_match_only"] += 1
        if g.get("plane"):
            ctx.stats["plane_agrees" if g["plane"] in m["source_labels"] else "plane_differs"] += 1
        kept[rel] = {**m, "group": f"{src['holdout_namespace']}:{m['group']}"}
    side = {r: kept[r]["split"] for r in kept}
    for x, y, _ in cross_side_near_dups({r: bits[r] for r in kept}, side, max_dist):
        for r in (x, y):
            if kept.pop(r, None) is not None:
                ctx.stats["skip:near_copies_on_both_sides"] += 1
    for gname, n in (expected.get("kept") or {}).items():
        got = sum(items[r]["group"]["name"] == gname for r in kept)
        if got != n:
            raise AdapterError(f"biometry: {gname}: {got} images kept, expected {n}")

    # ---- masks and boxes -----------------------------------------------------------------------------------------------
    derived = ctx.raw / DERIVED
    for rel in sorted(kept):
        it, m = items[rel], kept[rel]
        w, h = it["size"]
        lm = np.zeros((h, w), np.uint8)
        boxes, box_labels = [], []
        regions = []
        for lab, kind, poly in it["shapes"]:
            if lab not in natives or shape_kind.get(lab) != kind:
                raise AdapterError(f"biometry: {rel}: unexpected shape {kind} {lab!r}")
            region = fill(poly, w, h)
            if not region.any():
                ctx.stats["skip_shape:outside_frame"] += 1
                continue
            regions.append((order.index(lab), lab, region))
            boxes.append(extent(region))
            box_labels.append(lab)
        if not regions:
            ctx.stats["skip:no_shape_in_frame"] += 1
            continue
        for _, lab, region in sorted(regions, key=lambda t: t[0]):
            lm[region] = order.index(lab) + 1
        values = {str(order.index(lab) + 1): lab for lab in order if (lm == order.index(lab) + 1).any()}
        hidden = {lab for _, lab, _ in regions} - set(values.values())
        if hidden:
            ctx.stats["shape_hidden_in_map"] += len(hidden)
        dst = derived / it["group"]["name"] / f"{Path(rel).stem}.png"
        if not dst.exists() or not np.array_equal(np.asarray(Image.open(dst)), lm):
            _atomic_png(lm, dst)
        for lab in box_labels:
            ctx.stats[f"instances:{lab}"] += 1
        rec = ctx.record(it["image"], rel, it["split"], group_override=m["group"], mask=str(dst), mask_values=values,
                         mask_labels=sorted(values.values()), boxes=boxes, box_labels=box_labels, size=[w, h],
                         plane_group=it["group"]["name"], source_entry_relpath=m["source_relpath"],
                         source_distance=m["distance"])
        rec["split"] = m["split"]
        yield rec
