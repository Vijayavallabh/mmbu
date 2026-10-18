"""DMID adapter (registry entries dmid_abnormality, dmid_pathology, dmid_density; download_group dmid).

Layout (verified 2026-10-04) under <raw>:
  'TIFF Images/IMG001.tif' ... 'IMG510.tif'  8-bit grey mammograms (mostly ~4750 x 6000 px) stored as RGBA (LZW), RGB or L;
      the folder also holds a stale 'IMG279 - Copy.tif', the authors' 'Info.txt' and a helper script (all ignored).
  'ROI Masks/IMG###.tif'  269 binary white-on-black ROI masks, same size as their image, one component per outlined
      abnormality (touching abnormalities merge into one component). Every RGBA mask carries a malformed SampleFormat
      tag (3 values for 4 samples) that libtiff rejects; the tag is repaired in memory before decoding.
  'Reports/Img###.txt'  one radiology report per image (breast composition with ACR letter, BI-RADS, findings).
  Metadata.xlsx, unpacked in place by the downloader (xl/sharedStrings.xml, xl/worksheets/sheet1.xml): legend in rows
      1-30, data from row 32 (A image, B view, C background tissue, D abnormality type, E class, F x, G y, H radius);
      647 rows on 510 images.

Splits: there is no official split, so every image is 'train' and the MSV holdout is the case-group hash slice.
Case groups (registry group_key case_id; group_from: reports). Exams are stored as consecutive IMG numbers, either as
same-side pairs (IMG024 CCRT / IMG025 MLORT) or interleaved four-view runs (IMG007-010 = CCLT, CCRT, MLOLT, MLORT, where
the right CC and MLO, IMG008/IMG010, show the same benign mass). Per-image reports of one breast often differ in the ACR
letter or BI-RADS subcategory (IMG014/IMG015: 4b vs 4c, same spiculated malignant mass), so reports alone miss pairs.
Images are joined (union-find) when
  - adjacent (n, n+1): reports identical after case/whitespace normalisation, or same ACR letter(s), same BI-RADS
    categories and word-set Jaccard >= report_jaccard (view_join: false keeps only this rule), or CC and MLO of one side;
  - two apart (n, n+2): CC and MLO of one side that show the same abnormality (type and class, combined types split) or
    are both normal with the same background-tissue code.
The rule depends only on the shared source files (never on per-entry label mappings), so all three entries get the same
groups and the download-group holdout keeps both views of a breast on one side. Over-merging is the accepted failure
mode: runs of alternating same-side views chain (largest group 21 images; 156 groups for 510 images); the registry's
alternative (runs of equal laterality) chains up to 29 images and still splits the interleaved four-view exams.

Geometry: an abnormality row (x, y, radius in image pixels, origin top-left; verified against the masks) is matched to
an ROI component (8-connected, area >= min_component_area): the component containing (x, y), else the only component
whose box contains it; then one leftover row and one leftover component of an image are paired (a few rows carry
coordinate typos, e.g. IMG068 y=35561). A component matched by one row gives the row its box; a component shared by
several rows (merged ROI) gives each row its circle box [x - r, y - r, 2r, 2r] clipped to the component box. Rows of
an image without an ROI mask use the circle box (registry 'circle_to_box'). Rows that cannot be placed in an image
that has a mask are dropped.

Label spaces (adapter_args.label_space; one per entry):
  abnormality  type column; combined types are split on type_separator ('MISC + CALC' -> MISC, CALC) and label_values
      fixes typos ('CLAC' -> CALC); one box per type (a combined ROI carries one box per type with the same geometry).
      Detection targets stay complete: an unplaceable row also drops every box of its types in that image, and an image
      with an ROI component that no row explains is skipped.
  pathology    class column (B / M per ROI); NORM images get the image label NORM. Rows of undefined_class (N) are
      dropped and an image with any such row is skipped (its image-level class is undefined: 34 N-only images and one
      B+N image). Label map: value 1 = B, 2 = M on ROI components whose rows agree on one class.
  density      background tissue column (F / G / D), one per image; other values ('-') are skipped.

Derived files (shared by the three entries) under <raw>/_derived/: images/IMG###.png (8-bit grey, longest side <=
max_side, LANCZOS), roi/IMG###.json + roi/IMG###.png (ROI components at full resolution and their id map in the
derived frame) and labelmaps/pathology/IMG###.png. Boxes are scaled into the derived frame.
"""
from __future__ import annotations

import io
import json
import re
import struct
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context, clip_box

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
NAME = re.compile(r"IMG(\d{3})")
DEFAULT_COLUMNS = {"image": "A", "view": "B", "tissue": "C", "type": "D", "class": "E", "x": "F", "y": "G", "radius": "H"}
EIGHT = np.ones((3, 3), dtype=bool)
Image.MAX_IMAGE_PIXELS = None          # 4.7k x 6k mammograms (trusted local files)


# ---- source files ------------------------------------------------------------------------------------------------
def _sheet_rows(ctx: Context) -> list[dict]:
    """Data rows of the unpacked Metadata.xlsx sheet as {column letter: stripped string}."""
    a = ctx.args
    sst = ET.parse(ctx.raw / a.get("shared_strings", "xl/sharedStrings.xml")).getroot()
    strings = ["".join(t.text or "" for t in si.iter(f"{NS}t")) for si in sst.findall(f"{NS}si")]
    first = int(a.get("first_data_row", 32))
    out = []
    for row in ET.parse(ctx.raw / a.get("sheet", "xl/worksheets/sheet1.xml")).getroot().iter(f"{NS}row"):
        if int(row.get("r")) < first:
            continue
        cells = {}
        for c in row.findall(f"{NS}c"):
            col = re.match(r"[A-Z]+", c.get("r")).group(0)
            v = c.find(f"{NS}v")
            if c.get("t") == "s":
                val = strings[int(v.text)]
            elif c.get("t") == "inlineStr":
                val = "".join(t.text or "" for t in c.iter(f"{NS}t"))
            else:
                val = v.text if v is not None else ""
            cells[col] = (val or "").strip()
        if any(cells.values()):
            out.append(cells)
    return out


def open_tiff(path: Path) -> Image.Image:
    """Open a TIFF, repairing in memory a SampleFormat entry with fewer values than SamplesPerPixel (ROI masks)."""
    im = Image.open(path)
    sf, spp = im.tag_v2.get(339), int(im.tag_v2.get(277, 1))
    if sf is None or len(sf) == spp:
        return im
    data = bytearray(path.read_bytes())
    end = "<" if data[:2] == b"II" else ">"
    ifd = struct.unpack(end + "I", data[4:8])[0]
    for i in range(struct.unpack(end + "H", data[ifd:ifd + 2])[0]):
        e = ifd + 2 + 12 * i
        tag, typ = struct.unpack(end + "HH", data[e:e + 4])
        if tag == 339 and typ == 3:                                  # SHORT values: point at a full-length copy
            data += b"\0" * ((-len(data)) % 4)
            off = len(data)
            data += struct.pack(end + "H" * spp, *([int(sf[0])] * spp))
            data[e + 4:e + 12] = struct.pack(end + "II", spp, off)
            return Image.open(io.BytesIO(bytes(data)))
    raise AdapterError(f"cannot repair SampleFormat of {path}")


def _num(v: str) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ---- case groups -------------------------------------------------------------------------------------------------
BIRADS = re.compile(r"birads\s*[:\-]?\s*([0-6][abc]?(?:\s*(?:,|and|&|/)\s*[0-6][abc]?)*)")
VIEW = re.compile(r"(CC|MLO)(RT|LT)")
TYPE_FIXES = {"CLAC": "CALC"}       # typo in one Metadata row; fixed here so groups never depend on entry args


def _report(path: Path):
    """(normalised text, ACR letters, BI-RADS categories, word set). The BI-RADS line is read as category tokens
    ('3 and 5' -> ('3', '5')) because several reports lack a 'Findings:' header after it."""
    norm = re.sub(r"\s+", " ", path.read_text(errors="replace").lower()).strip() if path.exists() else ""
    acr = tuple(re.findall(r"acr\s*-?\s*([a-d])", norm))
    bi = BIRADS.search(norm)
    cats = tuple(sorted(set(re.findall(r"[0-6][abc]?", bi.group(1))))) if bi else None
    return norm, acr, cats, set(re.findall(r"[a-z]+", norm))


def _view(code: str) -> tuple[str, str] | None:
    """(side, projection) of a legend view code ('MLORT' -> ('RT', 'MLO')); None for codes outside the legend
    ('CCLRT' on IMG060)."""
    m = VIEW.fullmatch(code.strip().upper())
    return (m.group(2), m.group(1)) if m else None


def _findings(rows: list[dict]) -> frozenset:
    """(type, class) pairs of an image's abnormality rows, combined types split on '+'; empty for a normal image."""
    out = set()
    for r in rows:
        if r["type"].strip().upper() == "NORM":
            continue
        for t in r["type"].upper().split("+"):
            if t.strip():
                out.add((TYPE_FIXES.get(t.strip(), t.strip()), r["class"].strip().upper()))
    return frozenset(out)


def _case_groups(ctx: Context, by_image: dict[int, list[dict]]) -> dict[int, str]:
    numbers = sorted(by_image)
    jac = float(ctx.args.get("report_jaccard", 0.6))
    view_join = bool(ctx.args.get("view_join", True))
    rep = {n: _report(ctx.raw / ctx.args.get("reports_dir", "Reports") / f"Img{n:03d}.txt") for n in numbers}
    view = {n: _view(by_image[n][0]["view"]) for n in numbers}
    found = {n: _findings(by_image[n]) for n in numbers}
    tissue = {n: by_image[n][0]["tissue"].strip().upper() for n in numbers}
    parent = {n: n for n in numbers}

    def find(n: int) -> int:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    def join(a: int, b: int) -> None:
        parent[find(b)] = find(a)

    def similar_reports(a, b) -> bool:
        if not a[0] or not b[0]:
            return False
        return a[0] == b[0] or (a[1] == b[1] and a[2] == b[2] and len(a[3] & b[3]) / max(1, len(a[3] | b[3])) >= jac)

    def cc_mlo_one_side(a: int, b: int) -> bool:
        return view[a] is not None and view[b] is not None and view[a][0] == view[b][0] and view[a][1] != view[b][1]

    for n in numbers:
        if n + 1 in rep and (similar_reports(rep[n], rep[n + 1]) or (view_join and cc_mlo_one_side(n, n + 1))):
            join(n, n + 1)
        if view_join and n + 2 in rep and cc_mlo_one_side(n, n + 2):
            fa, fb = found[n], found[n + 2]
            if (fa & fb) or (not fa and not fb and tissue[n] == tissue[n + 2]):
                join(n, n + 2)
    first = {}
    for n in numbers:
        first.setdefault(find(n), n)
    return {n: f"case:IMG{first[find(n)]:03d}" for n in numbers}


# ---- derived files -----------------------------------------------------------------------------------------------
def _derived_image(ctx: Context, src: Path, stem: str) -> tuple[Path, tuple[int, int], tuple[int, int]]:
    """(derived PNG, its size, original size)."""
    max_side = int(ctx.args.get("max_side", 1280))
    out = ctx.raw / "_derived" / "images" / f"{stem}.png"
    with Image.open(src) as head:
        orig = head.size
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        im = open_tiff(src).convert("L")
        s = min(1.0, max_side / max(im.size))
        if s < 1.0:
            im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
        tmp = out.with_name(out.stem + ".tmp.png")
        im.save(tmp)
        tmp.replace(out)
        ctx.stats["derived_image_written"] += 1
    with Image.open(out) as d:
        return out, d.size, orig


def _roi(ctx: Context, mask: Path, stem: str, orig: tuple[int, int], size: tuple[int, int]):
    """ROI components (full-resolution boxes) and their id map in the derived frame, cached under _derived/roi/."""
    min_area = int(ctx.args.get("min_component_area", 100))
    jpath = ctx.raw / "_derived" / "roi" / f"{stem}.json"
    ppath = jpath.with_suffix(".png")
    if jpath.exists() and ppath.exists():
        cached = json.loads(jpath.read_text())
        if cached.get("min_area") == min_area and tuple(cached.get("size", ())) == tuple(size):
            return cached["components"], np.asarray(Image.open(ppath)).astype(np.int32)
    m = np.asarray(open_tiff(mask).convert("RGB")).max(axis=2) > 127
    if m.shape[::-1] != tuple(orig):
        raise AdapterError(f"ROI mask size {m.shape[::-1]} != image size {orig} for {stem}")
    lab, _ = ndimage.label(m, structure=EIGHT)
    areas = np.bincount(lab.ravel())
    comps, remap = [], np.zeros(len(areas), np.uint8)
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None or areas[i] < min_area:
            continue
        if len(comps) >= 255:
            raise AdapterError(f"too many ROI components in {stem}")
        ys, xs = sl
        comps.append({"id": len(comps) + 1, "box": [int(xs.start), int(ys.start), int(xs.stop - xs.start),
                                                     int(ys.stop - ys.start)], "area": int(areas[i])})
        remap[i] = len(comps)
    idmap = Image.fromarray(remap[lab]).resize(tuple(size), Image.NEAREST)
    jpath.parent.mkdir(parents=True, exist_ok=True)
    idmap.save(ppath)
    jpath.write_text(json.dumps({"min_area": min_area, "size": list(size), "components": comps}))
    ctx.stats["roi_analysed"] += 1
    return comps, np.asarray(idmap).astype(np.int32)


# ---- geometry ----------------------------------------------------------------------------------------------------
def _inside(box, x, y) -> bool:
    return box[0] <= x < box[0] + box[2] and box[1] <= y < box[1] + box[3]


def _circle(x, y, r):
    return [x - r, y - r, 2 * r, 2 * r]


def _intersect(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    return [x0, y0, x1 - x0, y1 - y0] if x1 > x0 and y1 > y0 else None


def _place(rows: list[dict], comps: list[dict] | None, idmap, scale) -> tuple[list, dict, set]:
    """Full-resolution box per row (None = unplaceable), component id -> matched row indices, unexplained comps."""
    sx, sy = scale
    match: dict[int, int] = {}
    if comps:
        by_id = {c["id"]: c for c in comps}
        for i, r in enumerate(rows):
            if r["x"] is None or r["y"] is None:
                continue
            px, py = int(r["x"] * sx), int(r["y"] * sy)
            cid = int(idmap[py, px]) if 0 <= py < idmap.shape[0] and 0 <= px < idmap.shape[1] else 0
            if cid in by_id:
                match[i] = cid
                continue
            hits = [c["id"] for c in comps if _inside(c["box"], r["x"], r["y"])]
            if len(hits) == 1:
                match[i] = hits[0]
        left_rows = [i for i in range(len(rows)) if i not in match]
        left_comps = [c["id"] for c in comps if c["id"] not in match.values()]
        if len(left_rows) == 1 and len(left_comps) == 1:
            match[left_rows[0]] = left_comps[0]
    users = defaultdict(list)
    for i, cid in match.items():
        users[cid].append(i)
    boxes = []
    for i, r in enumerate(rows):
        circle = _circle(r["x"], r["y"], r["r"]) if None not in (r["x"], r["y"], r["r"]) else None
        if i in match:
            cbox = next(c["box"] for c in comps if c["id"] == match[i])
            shared = len(users[match[i]]) > 1
            boxes.append((_intersect(circle, cbox) or cbox) if (shared and circle) else cbox)
        elif not comps and circle:                                    # no ROI mask (or an empty one)
            boxes.append(circle)
        else:
            boxes.append(None)
    unexplained = {c["id"] for c in comps or [] if c["id"] not in users}
    return boxes, users, unexplained


def _scaled(box, scale, size):
    sx, sy = scale
    return clip_box([box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy], size[0], size[1])


# ---- records -----------------------------------------------------------------------------------------------------
def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    space = a.get("label_space") or ctx.entry["id"].removeprefix("dmid_")
    if space not in ("abnormality", "pathology", "density"):
        raise AdapterError(f"unknown dmid label_space {space!r}")
    if a.get("group_from", "reports") != "reports":
        raise AdapterError("dmid adapter_args.group_from must be 'reports' (case groups from the radiology reports)")
    if not ctx.usable("train"):                 # no official split: every image is 'train'
        return
    cols = {**DEFAULT_COLUMNS, **(a.get("columns") or {})}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    sep = a.get("type_separator", "+")
    undefined = a.get("undefined_class", "N")
    by_image: dict[int, list[dict]] = defaultdict(list)
    for c in _sheet_rows(ctx):
        m = NAME.fullmatch(c.get(cols["image"], ""))
        if not m:
            ctx.stats["skip:bad_image_ref"] += 1
            continue
        by_image[int(m.group(1))].append({
            "view": c.get(cols["view"], ""), "tissue": c.get(cols["tissue"], ""), "type": c.get(cols["type"], ""),
            "class": c.get(cols["class"], ""), "x": _num(c.get(cols["x"])), "y": _num(c.get(cols["y"])),
            "r": _num(c.get(cols["radius"]))})
    images_dir = ctx.raw / a.get("images_dir", "TIFF Images")
    masks_dir = ctx.raw / a.get("masks_dir", "ROI Masks")
    groups = _case_groups(ctx, by_image)
    for n in sorted(by_image):
        stem, rows = f"IMG{n:03d}", by_image[n]
        src = images_dir / f"{stem}.tif"
        if not src.exists():
            ctx.stats["skip:missing_image"] += 1
            continue
        rel = src.relative_to(ctx.raw).as_posix()
        abn = [r for r in rows if r["type"].upper() != "NORM"]
        if space == "density":
            tissues = {ctx.map_value(r["tissue"]) for r in rows}
            if len(tissues) != 1 or not tissues <= natives:
                ctx.stats["skip:tissue_value"] += 1
                continue
            image, size, _ = _derived_image(ctx, src, stem)
            yield ctx.record(image, rel, "train", labels=sorted(tissues), size=list(size), group_override=groups[n])
            continue
        if space == "pathology":
            if not abn:
                if "NORM" in natives:
                    image, size, _ = _derived_image(ctx, src, stem)
                    yield ctx.record(image, rel, "train", labels=["NORM"], size=list(size), group_override=groups[n])
                continue
            if any(r["class"] == undefined for r in abn):
                ctx.stats["skip:undefined_class_roi"] += 1
                continue
        elif not abn:
            continue                               # normal image: no abnormality to localise
        image, size, orig = _derived_image(ctx, src, stem)
        scale = (size[0] / orig[0], size[1] / orig[1])
        mask = masks_dir / f"{stem}.tif"
        comps, idmap = _roi(ctx, mask, stem, orig, size) if mask.exists() else (None, None)
        if not comps:
            ctx.stats["no_roi_mask" if comps is None else "empty_roi_mask"] += 1
        boxes_full, users, unexplained = _place(abn, comps, idmap, scale)
        ctx.stats["rows_unplaced"] += sum(1 for b in boxes_full if b is None)
        if space == "abnormality":
            if unexplained:
                ctx.stats["skip:roi_without_row"] += 1
                continue
            types = [[ctx.map_value(t.strip().upper()) for t in r["type"].split(sep) if t.strip()] for r in abn]
            unknown = {t for ts in types for t in ts if t not in natives}
            if unknown:
                ctx.stats.update(f"skip:unknown_type:{t}" for t in unknown)
                continue
            tainted = {t for ts, b in zip(types, boxes_full) if b is None for t in ts}
            boxes, box_labels = [], []
            for ts, b in zip(types, boxes_full):
                if b is None:
                    continue
                for t in ts:
                    if t in tainted:
                        continue
                    sb = _scaled(b, scale, size)
                    if sb[2] >= 1 and sb[3] >= 1:
                        boxes.append(sb)
                        box_labels.append(t)
            if tainted:
                ctx.stats["types_dropped_unplaced_row"] += len(tainted)
            if not boxes:
                ctx.stats["skip:no_placed_abnormality"] += 1
                continue
            yield ctx.record(image, rel, "train", labels=sorted(set(box_labels)), boxes=boxes, box_labels=box_labels,
                             count=len(boxes), size=list(size), group_override=groups[n])
            continue
        # pathology: B / M per ROI
        classes = [ctx.map_value(r["class"]) for r in abn]
        if not set(classes) <= natives:
            ctx.stats.update(f"skip:unknown_class:{c}" for c in set(classes) - natives)
            continue
        boxes, box_labels = [], []
        for c, b in zip(classes, boxes_full):
            if b is None:
                continue
            sb = _scaled(b, scale, size)
            if sb[2] >= 1 and sb[3] >= 1:
                boxes.append(sb)
                box_labels.append(c)
        fields = {"labels": sorted(set(classes)), "size": list(size), "boxes": boxes, "box_labels": box_labels,
                  "count": len(boxes) or None}
        values = {"B": 1, "M": 2}
        painted = {}
        for cid, idx in users.items():
            cls = {classes[i] for i in idx}
            if len(cls) == 1 and next(iter(cls)) in values:
                painted[cid] = values[next(iter(cls))]
            else:
                ctx.stats["roi_mixed_class_not_painted"] += 1
        if painted:
            lm = np.zeros(idmap.shape, np.uint8)
            for cid, v in painted.items():
                lm[idmap == cid] = v
            present = sorted({lab for lab, v in values.items() if (lm == v).any()})
            if present:
                mpath = ctx.raw / "_derived" / "labelmaps" / "pathology" / f"{stem}.png"
                mpath.parent.mkdir(parents=True, exist_ok=True)
                tmp = mpath.with_name(mpath.stem + ".tmp.png")
                Image.fromarray(lm).save(tmp)
                tmp.replace(mpath)
                fields.update(mask=str(mpath), mask_values={str(values[lab]): lab for lab in present}, mask_labels=present)
        yield ctx.record(image, rel, "train", group_override=groups[n], **fields)
