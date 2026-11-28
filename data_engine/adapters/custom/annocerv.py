"""AnnoCerv adapter (registry entries annocerv_features and annocerv_image_type; download_group annocerv).

Layout (verified 2026-11-27 on the GitHub source archive of commit eb910d5, extracted by data_engine.download without the
two notebooks: 833 files, matching the commit's git tree), below <raw>/<root>/ with root
'AnnoCerv-eb910d50554f25436f9c95de4c44618b76aef94d/dataset':
  Case <N>/C<N><type> (<k>).jpg      532 RGB JPEGs in 100 case folders (N = 1..100), type Aceto 297, Iod 211 (94 cases),
                                     Green 24 (11 cases); 504 are 2976 x 1984 and 28 are 6000 x 4000
  Case <N>/C<N>Aceto (<k>).png       297 RGBA annotations, one per Aceto JPEG and the same size (except the swaps below)
  swede_scores.csv                   per-case Swede scores: not a label of either entry, never read
Any other entry in dataset/ or in a case folder, a file name outside the pattern (or with another case number than its
folder), an Aceto JPEG without its PNG (or the reverse) or a PNG of another type raises. There is no official split:
every image is official 'train', decided before any file is opened.

Annotation encoding (measured on all 297 PNGs; README 'Annotation Encoding' plus the paper's Fig. 2 for green): the
experts drew OUTLINES and MARKS, not filled regions: closed or image-border-cut contours (aceto-white areas, the
squamocolumnar junction, Naboth cysts, cuffed gland openings, polyps), red dots on punctation and red strokes along
vessels, brown '#' symbols on mosaic. Strokes are anti-aliased (alpha 1-254 at their edges) and each class has one to
four exact colours, picked per case (adapter_args.colour_map; e.g. aceto-white is (255, 0, 255) in most cases and (204,
0, 255) in cases 79-81, never both in one image). The mask of a class is its strokes as drawn: pixels with alpha >=
alpha_min (128) whose RGB is within colour_tol (60, max channel difference) of one of the class's colours (nearest
colour wins); opaque pixels near no colour (blends where two strokes cross: 3,087 px in 102 images) stay background
(stat unmapped_px). 8-connected components under min_area (64) px are erased: 212 remnants of soft brush edges, 195 of
them 1-3 px (mostly brown specks around the '#' symbols), none above 39 px.
Regions are not filled: most aceto-white outlines run off the frame or close against another class's line (88 of the
240 large aceto-white strokes are closed), and the junction is a line by definition. The label map (uint8, value =
1 + position of the class in colour_map) is written once to <raw>/_derived/labelmaps_<tag>/Case_<N>_<stem>.png
(<tag> = hash of the colour settings, min_area and the swaps).

Swapped annotations (adapter_args.annotation_swaps): in cases 3 and 53 the PNGs of images (1) and (4) are exchanged.
Each PNG has the other image's size (6000 x 4000 vs 2976 x 1984, the only size mismatches), and once exchanged the
contours fit the anatomy (the junction outline encircles each image's os; overlays inspected 2026-11-27), so each image
reads the listed PNG. Any other PNG whose size differs from its JPEG raises.

Duplicates (md5 of every JPEG): 28 byte-identical copies. Five pairs of cases share images (1 = 23: 5 images, 16 = 26: 8,
21 = 28: 6, 55 = 87: 4, 98 = 100: 4) and Case 27 holds Aceto (2) = (3). The copies' annotations were drawn separately
(stroke overlap 1-9%), with the same classes except Case 21 vs Case 28, whose four Aceto copies differ by the red
punctation marks drawn only in Case 28. A set of copies yields one record, the first in (case number, Aceto/Iod/Green,
index) order, when the copies agree (image_type: the same type, always; features: the same class set after cleaning);
otherwise none of them does (skip:duplicate_conflict: the 8 Case 21/28 Aceto files in features). No two cases share a
near-copy: the closest pair of different images from different cases is farther than 0.30 (1023-bit long hash).

Groups: the case folder, merged (union-find) over cases sharing a byte-identical image and named by its cases in number
order joined by '+' ('Case 21+Case 28'): 95 groups. Core's holdout hash is keyed by the download group 'annocerv', so
both entries hold out the same groups: cases 13, 17, 37, 45 and 58.

Records. image_type: one per unique image, labels [label_values[type]]: Aceto 280, Iod 200, Green 24 (504). features:
one per unique Aceto image with at least one class after cleaning (257): mask + mask_values (present classes) +
mask_labels; labels = mask_labels; size [w, h]; detection_ok False (no detection task: one region's outline is often
several strokes and punctation is a field of dots, so the components are no instance set).

Boxes (rule revised 2026-11-28 after the audit: a box must show the extent of the feature its label names): only CLOSED
CONTOURS of the outline classes (adapter_args.box_classes: junction, aceto-white areas, Naboth cysts, cuffed gland
openings, polyp) get a box, the box around the region the contour encloses. A stroke component (8-connected, >= min_area
px) is closed when the background it encloses as drawn (scipy binary_fill_holes: background not reachable from outside
the stroke) is at least closed_min_frac (0.05) of its filled area. Its box is the box of that enclosed background grown on
each side by the stroke's width (twice its largest distance to the background) and clipped to the component's box: the
outline around the enclosed region, without a pen tail that leaves the loop (the '6'-shaped cuffed gland marks of cases
69 and 73 trail up to 72 px). The box must also have a shorter side of at least box_min_side_frac (0.01) of the image's
longer side; largest stroke first. Measured on the 297 label maps (components >= 64 px): open strokes enclose at most
0.012 of their filled area (a pinhole), closed outlines at least 0.115 (a cuffed gland ring), so 0.05 sits in a clear
gap; closed: junction 181 of 395 components, aceto-white 84 of 415, Naboth cysts 40 of 52, cuffed gland openings 103 of
139, polyp 11 of 11. Closure is judged as drawn, without bridging pen lifts: a 4-px bridge (binary closing, disk radius
2) closes 25 more strokes, but one of them is no outline (an open aceto-white line in Case 79 Aceto (2) whose narrow
hairpin it seals into a sliver), and neither the sliver's enclosed fraction (0.069, against 0.114 for the smallest gland
ring) nor its width (1.5 stroke widths, as wide as small gland rings) sets it apart by a safe margin. Never boxed: the
red class (punctation dots and vessel strokes) and the mosaic '#' symbols
(their centre square is enclosed, but a symbol marks a pattern, not its extent). Open outlines get no box: most
aceto-white outlines run off the frame or end against another class's line, and a fragment's box is not the region's
extent. Every class keeps its mask. One union box per class and image was rejected: Naboth cysts and cuffed gland
openings come as several small marks per image (cuffed openings about ten) and aceto-white areas as several regions, so
their union box would span the tissue between them and other classes' regions.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import EIGHT
from data_engine.guard import assert_not_quarantined

MODES = ("features", "image_type")
CASE = re.compile(r"^Case (?P<n>[1-9]\d*)$")
NAME = re.compile(r"^C(?P<n>[1-9]\d*)(?P<t>Aceto|Iod|Green) \((?P<k>[1-9]\d*)\)\.(?P<ext>jpg|png)$")
TYPE_ORDER = ("Aceto", "Iod", "Green")
NOT_RECORDS = {"swede_scores.csv"}       # in dataset/: allowed, never read


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write(dst: Path, write) -> None:
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp{dst.suffix}")
    write(tmp)
    tmp.replace(dst)


def list_images(root: Path) -> list[dict]:
    """Every JPEG below <root>/Case <N>/ as {case, type, k, rel, jpg, png}, in (case, type, index) order; png is the
    same-stem annotation of an Aceto JPEG, else None. Layout drift raises (module docstring)."""
    if not root.is_dir():
        raise AdapterError(f"annocerv: {root} is not on disk")
    items = []
    for d in sorted(root.iterdir()):
        if d.name in NOT_RECORDS and d.is_file():
            continue
        m = CASE.match(d.name)
        if not m or not d.is_dir():
            raise AdapterError(f"annocerv: unexpected entry {d}")
        n = int(m["n"])
        jpgs, pngs = {}, {}
        for p in d.iterdir():
            mm = NAME.match(p.name)
            if not mm or int(mm["n"]) != n or not p.is_file():
                raise AdapterError(f"annocerv: unexpected entry {p}")
            if mm["ext"] == "png":
                if mm["t"] != "Aceto":
                    raise AdapterError(f"annocerv: {p} annotates a {mm['t']} image (only Aceto images are annotated)")
                pngs[p.stem] = p
            else:
                jpgs[p.stem] = (mm["t"], int(mm["k"]), p)
        aceto = {s for s, (t, _, _) in jpgs.items() if t == "Aceto"}
        if aceto != set(pngs):
            raise AdapterError(f"annocerv: {d.name}: Aceto images without a PNG {sorted(aceto - set(pngs))}, "
                               f"PNGs without an image {sorted(set(pngs) - aceto)}")
        for stem, (t, k, p) in jpgs.items():
            items.append({"case": n, "type": t, "k": k, "rel": p.relative_to(root).as_posix(), "jpg": p,
                          "png": pngs.get(stem)})
    items.sort(key=lambda it: (it["case"], TYPE_ORDER.index(it["type"]), it["k"]))
    return items


def merge_cases(copy_sets: list[list[int]], cases) -> dict[int, str]:
    """{case: group}: union-find over the cases of each set of byte-identical images; a group is named by its cases in
    number order, 'Case 21+Case 28'; a case linked to no other is 'Case <N>'."""
    parent = {c: c for c in cases}

    def find(c: int) -> int:
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c

    for s in copy_sets:
        for c in s[1:]:
            ra, rb = find(s[0]), find(c)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    members: dict[int, list[int]] = defaultdict(list)
    for c in parent:
        members[find(c)].append(c)
    return {c: "+".join(f"Case {x}" for x in sorted(members[find(c)])) for c in parent}


def stroke_map(png: Path, colours: list[list[tuple[int, int, int]]], tol: int, alpha_min: int,
               min_area: int) -> tuple[np.ndarray, int, int]:
    """(label map, unmapped px, erased components): value i + 1 where alpha >= alpha_min and the RGB is within tol (max
    channel difference) of a colour of class i (nearest colour wins); then 8-connected components under min_area are
    erased."""
    with Image.open(png) as im:
        rgba = np.asarray(im.convert("RGBA"))
    on = rgba[..., 3] >= alpha_min
    lm = np.zeros(rgba.shape[:2], np.uint8)
    ys, xs = np.nonzero(on)
    rgb = rgba[ys, xs, :3].astype(np.int16)
    best = np.full(len(ys), tol + 1, np.int16)
    lab = np.zeros(len(ys), np.uint8)
    for i, cols in enumerate(colours):
        for c in cols:
            d = np.abs(rgb - np.array(c, np.int16)).max(axis=1)
            hit = d < best
            best[hit] = d[hit]
            lab[hit] = i + 1
    lm[ys, xs] = lab
    unmapped = int((lab == 0).sum())
    erased = 0
    for v in range(1, len(colours) + 1):
        cl, k = ndimage.label(lm == v, structure=EIGHT)
        if not k:
            continue
        areas = np.bincount(cl.ravel())
        small = np.nonzero(areas < min_area)[0]
        small = small[small > 0]
        if len(small):
            lm[np.isin(cl, small)] = 0
            erased += len(small)
    return lm, unmapped, erased


def closed_contours(label_map: np.ndarray, value: int, min_area: int,
                    closed_min_frac: float) -> tuple[list[tuple[int, int, int, int]], int]:
    """([(x, y, w, h)] of the closed contours of `label_map == value`, largest stroke first; number of open strokes).
    An 8-connected stroke component of at least min_area px is closed when the background it encloses as drawn
    (binary_fill_holes: background not 4-connected to the outside of its box) is at least closed_min_frac of its filled
    area. Its box is that of the enclosed background grown on each side by the stroke's width (2 x the largest distance
    of a stroke pixel to the background) and clipped to the component's box: the outline around the enclosed region, with
    a pen tail that leaves the loop cut off."""
    lab, _ = ndimage.label(label_map == value, structure=EIGHT)
    found, n_open = [], 0
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        comp = lab[sl] == i
        area = int(comp.sum())
        if area < min_area:
            continue
        holes = ndimage.binary_fill_holes(comp) & ~comp
        enclosed = int(holes.sum())
        if enclosed < closed_min_frac * (area + enclosed):
            n_open += 1
            continue
        pen = int(np.ceil(2 * ndimage.distance_transform_edt(np.pad(comp, 1)).max()))
        ys, xs = np.nonzero(holes)
        x0, y0 = max(0, int(xs.min()) - pen), max(0, int(ys.min()) - pen)
        x1, y1 = min(comp.shape[1], int(xs.max()) + 1 + pen), min(comp.shape[0], int(ys.max()) + 1 + pen)
        found.append((area, (sl[1].start + x0, sl[0].start + y0, x1 - x0, y1 - y0)))
    found.sort(key=lambda t: (-t[0], t[1][1], t[1][0]))
    return [b for _, b in found], n_open


def _colours(colour_map: dict) -> tuple[list[str], list[list[tuple[int, int, int]]]]:
    names, cols = [], []
    for native, cs in colour_map.items():
        names.append(native)
        cols.append([tuple(int(v) for v in c) for c in cs])
        if not cols[-1] or any(len(c) != 3 or not all(0 <= v <= 255 for v in c) for c in cols[-1]):
            raise AdapterError(f"annocerv: colour_map[{native!r}] must list RGB triples")
    return names, cols


def _swaps(a: dict) -> dict[str, str]:
    """annotation_swaps {jpg rel: png rel}: each PNG named once, within the JPEG's case, and the swaps closed (a
    permutation of the PNGs involved)."""
    sw = {str(k): str(v) for k, v in (a.get("annotation_swaps") or {}).items()}
    if len(set(sw.values())) != len(sw) or {Path(v).with_suffix(".jpg").as_posix() for v in sw.values()} != set(sw):
        raise AdapterError("annocerv: annotation_swaps must exchange PNGs among the listed images")
    if any(Path(k).parent != Path(v).parent for k, v in sw.items()):
        raise AdapterError("annocerv: annotation_swaps must stay within a case folder")
    return sw


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    mode = a["mode"]
    if mode not in MODES:
        raise AdapterError(f"annocerv: adapter_args.mode must be one of {MODES}, not {mode!r}")
    if not ctx.usable("train"):              # no official split: every image is official train, decided before any read
        return
    root = ctx.raw / a["root"]
    items = list_images(root)
    found = Counter(it["type"] for it in items)
    want = {str(k): int(v) for k, v in (a.get("expected_files") or {}).items()}
    if want and dict(found) != want:
        raise AdapterError(f"annocerv: JPEGs per type {dict(found)} differ from expected_files {want}")
    copies: dict[str, list[int]] = defaultdict(list)
    for i, it in enumerate(items):
        copies[_md5(it["jpg"])].append(i)                  # items are in record order, so copies[...][0] is the first
    sets = [idx for idx in copies.values() if len(idx) > 1]
    group_of = merge_cases([sorted({items[i]["case"] for i in idx}) for idx in sets], {it["case"] for it in items})
    ctx.stats["groups"] += len(set(group_of.values()))
    ctx.stats["merged_groups"] += sum("+" in g for g in set(group_of.values()))

    if mode == "image_type":
        labels = {str(k): v for k, v in a["label_values"].items()}
        drop: set[int] = set()
        for idx in sets:
            ctx.stats["duplicate_sets"] += 1
            if len({items[i]["type"] for i in idx}) == 1:
                drop.update(idx[1:])
                ctx.stats["skip:duplicate_image"] += len(idx) - 1
            else:
                drop.update(idx)
                ctx.stats["skip:duplicate_conflict"] += len(idx)
        for i, it in enumerate(items):
            if i in drop:
                continue
            with Image.open(it["jpg"]) as im:
                w, h = im.size
            ctx.stats[f"images:{it['type']}"] += 1
            yield ctx.record(it["jpg"], f"{a['root']}/{it['rel']}", "train", labels=[labels[it["type"]]], size=[w, h],
                             group_override=group_of[it["case"]], case=it["case"], image_type=it["type"])
        return

    names, cols = _colours(a["colour_map"])
    tol, alpha_min, min_area = int(a["colour_tol"]), int(a["alpha_min"]), int(a["min_area"])
    side_frac, closed_min_frac = float(a["box_min_side_frac"]), float(a["closed_min_frac"])
    box_classes = list(a["box_classes"])
    if not set(box_classes) <= set(names) or len(set(box_classes)) != len(box_classes):
        raise AdapterError(f"annocerv: box_classes must name colour_map classes once each: {box_classes}")
    swaps = _swaps(a)
    settings = {"colour_map": a["colour_map"], "colour_tol": tol, "alpha_min": alpha_min, "min_area": min_area,
                "annotation_swaps": swaps, "method": "strokes_v1"}
    tag = hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:10]
    derived = ctx.raw / "_derived" / f"labelmaps_{tag}"
    derived.mkdir(parents=True, exist_ok=True)
    aceto = [i for i, it in enumerate(items) if it["type"] == "Aceto"]
    unknown = set(swaps) - {items[i]["rel"] for i in aceto}
    if unknown:
        raise AdapterError(f"annocerv: annotation_swaps names images not on disk: {sorted(unknown)}")

    def label_map(i: int) -> tuple[np.ndarray, Path]:
        it = items[i]
        dst = derived / (re.sub(r"[^A-Za-z0-9_.()-]+", "_", Path(it["rel"]).with_suffix("").as_posix()) + ".png")
        if dst.exists():
            return np.asarray(Image.open(dst)), dst
        png = root / swaps[it["rel"]] if it["rel"] in swaps else it["png"]
        with Image.open(it["jpg"]) as im, Image.open(png) as an:
            if im.size != an.size:
                raise AdapterError(f"annocerv: {png.name} is {an.size}, its image {it['rel']} is {im.size} (a swap not "
                                   "listed in annotation_swaps?)")
        lm, unmapped, erased = stroke_map(png, cols, tol, alpha_min, min_area)
        ctx.stats["unmapped_px"] += unmapped
        ctx.stats["erased_components"] += erased
        _atomic_write(dst, lambda p: Image.fromarray(lm).save(p, format="PNG"))
        return lm, dst

    present = {}                             # i -> (classes present, label map path); maps are reloaded one at a time
    for i in aceto:
        lm, dst = label_map(i)
        present[i] = (tuple(sorted(int(v) for v in np.unique(lm) if v)), dst)
    drop = set()
    for idx in sets:
        idx = [i for i in idx if i in present]
        if len(idx) < 2:
            continue
        ctx.stats["duplicate_sets"] += 1
        if len({present[i][0] for i in idx}) == 1:
            drop.update(idx[1:])
            ctx.stats["skip:duplicate_image"] += len(idx) - 1
        else:
            drop.update(idx)
            ctx.stats["skip:duplicate_conflict"] += len(idx)
    for i in aceto:
        if i in drop:
            continue
        it = items[i]
        vals, dst = present[i]
        if not vals:
            ctx.stats["skip:no_feature"] += 1
            continue
        lm = np.asarray(Image.open(dst))
        h, w = lm.shape
        min_side = side_frac * max(w, h)
        boxes, box_labels = [], []
        for v in vals:
            if names[v - 1] not in box_classes:           # punctation dots, vessel strokes, mosaic symbols: mask only
                ctx.stats[f"unboxed_class:{names[v - 1]}"] += 1
                continue
            found, n_open = closed_contours(lm, v, min_area, closed_min_frac)
            ctx.stats["unboxed_open_strokes"] += n_open
            for b in found:
                if min(b[2], b[3]) >= min_side:
                    boxes.append([float(t) for t in b])
                    box_labels.append(names[v - 1])
                else:
                    ctx.stats["unboxed_small_contours"] += 1
        for lab in set(box_labels):
            ctx.stats[f"images_with_box:{lab}"] += 1
        labs = sorted(names[v - 1] for v in vals)
        for lab in labs:
            ctx.stats[f"images_with:{lab}"] += 1
        if it["rel"] in swaps:
            ctx.stats["annotation_swapped"] += 1
        yield ctx.record(it["jpg"], f"{a['root']}/{it['rel']}", "train", labels=labs, mask=str(dst),
                         mask_values={str(v): names[v - 1] for v in vals}, mask_labels=labs, boxes=boxes,
                         box_labels=box_labels, size=[w, h], detection_ok=False, group_override=group_of[it["case"]],
                         case=it["case"], image_type="Aceto",
                         annotation=(swaps.get(it["rel"]) or Path(it["rel"]).with_suffix(".png").as_posix()))
