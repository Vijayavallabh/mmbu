"""Generic adapters (MMBU_PLAN.md WS3): imagefolder, csv, coco, yolo, image_mask, nifti_seg.

Each adapter decides an item's official split from its path/table row and calls ctx.usable() before
opening any of the item's files (see core.py). Args are documented per adapter.
"""
from __future__ import annotations

import csv
import fnmatch
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
import yaml
from PIL import Image

from data_engine.adapters.core import Context, clip_box, image_size, register, walk_images
from data_engine.adapters.masks import components, load_label_map

TRUTHY = {"1", "1.0", "true", "yes", "y", "t", "x"}


def _rel(prefix: str, rel: str) -> str:
    return (Path(prefix) / rel).as_posix() if prefix not in ("", ".") else rel


@register("imagefolder")
def imagefolder(ctx: Context) -> Iterator[dict]:
    """root: dir; label_level: index into the parent folders (-1 = leaf folder); ignore_labels: [...];
    image_glob: optional fnmatch filter on the relative path."""
    a = ctx.args
    prefix = a.get("root", ".")
    root = ctx.raw / prefix
    level = int(a.get("label_level", -1))
    ignore = set(a.get("ignore_labels") or [])
    for rel_in in walk_images(root):
        if a.get("image_glob") and not fnmatch.fnmatch(rel_in, a["image_glob"]):
            continue
        parts = Path(rel_in).parent.parts
        if not parts:
            ctx.stats["skip:no_label_dir"] += 1
            continue
        rel = _rel(prefix, rel_in)
        split = ctx.official_split(rel)
        if not ctx.usable(split):
            continue
        label = ctx.map_value(parts[level])
        if label is None or label in ignore:
            continue
        yield ctx.record(root / rel_in, rel, split, labels=[label])


def _row_labels(ctx: Context, row: dict) -> list[str]:
    a = ctx.args
    out: list[str] = []
    if a.get("label_col"):
        v = (row.get(a["label_col"]) or "").strip()
        pieces = [p.strip() for p in v.split(a["multi_sep"])] if a.get("multi_sep") else [v]
        out += [ctx.map_value(p) for p in pieces if p != ""]
    for col in a.get("label_cols") or []:            # one-hot / multi-hot columns
        if str(row.get(col, "")).strip().lower() in TRUTHY:
            out.append(ctx.map_value(col))
    return [x for x in out if x is not None]


@register("csv")
def csv_table(ctx: Context) -> Iterator[dict]:
    """table: glob of csv/tsv files; image_col; image_root; image_suffix; label_col (+ multi_sep) or
    label_cols (multi-hot); label_values: {raw: native}; box_cols: [x, y, w, h] (+ box_format xywh|xyxy,
    box_label_col); sep; encoding."""
    a = ctx.args
    rows_by_image: dict[str, list[dict]] = {}
    for path in ctx.glob(a["table"]):
        sep = a.get("sep") or ("\t" if path.suffix.lower() in (".tsv", ".txt") else ",")
        with open(path, newline="", encoding=a.get("encoding", "utf-8-sig")) as f:
            for row in csv.DictReader(f, delimiter=sep):
                rows_by_image.setdefault(row[a["image_col"]].strip(), []).append(row)
    prefix = a.get("image_root", ".")
    for key, rows in rows_by_image.items():
        rel_in = key + a.get("image_suffix", "")
        rel = _rel(prefix, rel_in)
        split = ctx.official_split(rel, rows[0])
        if not ctx.usable(split):
            continue
        path = ctx.raw / prefix / rel_in
        labels: list[str] = []
        boxes, box_labels = [], []
        for row in rows:
            for lab in _row_labels(ctx, row):
                if lab not in labels:
                    labels.append(lab)
            if a.get("box_cols"):
                vals = [row.get(c, "") for c in a["box_cols"]]
                if any(str(v).strip() == "" for v in vals):
                    continue
                b = [float(v) for v in vals]
                if a.get("box_format", "xywh") == "xyxy":
                    b = [b[0], b[1], b[2] - b[0], b[3] - b[1]]
                lab = ctx.map_value(row[a["box_label_col"]]) if a.get("box_label_col") else (labels[-1] if labels else None)
                if lab is not None:
                    boxes.append(b)
                    box_labels.append(lab)
        fields = {"labels": labels if not a.get("box_cols") else sorted(set(box_labels))}
        if a.get("box_cols"):
            if not path.exists():
                ctx.stats["skip:missing_image"] += 1
                continue
            w, h = image_size(path)
            fields.update(boxes=[clip_box(b, w, h) for b in boxes], box_labels=box_labels, size=[w, h], count=len(boxes))
        yield ctx.record(path, rel, split, row=rows[0], **fields)


@register("coco")
def coco(ctx: Context) -> Iterator[dict]:
    """annotations: glob of COCO json files (split decided from the json path); images_root;
    segmentation: true to keep polygons/RLE; keep_empty: false; label_values: {category name: native}."""
    a = ctx.args
    prefix = a.get("images_root", ".")
    for ann_path in ctx.glob(a["annotations"]):
        split = ctx.official_split(ann_path.relative_to(ctx.raw).as_posix())
        if not ctx.usable(split):
            continue
        data = json.loads(ann_path.read_text())
        cats = {c["id"]: c["name"] for c in data["categories"]}
        by_img = defaultdict(list)
        for an in data.get("annotations", []):
            by_img[an["image_id"]].append(an)
        for im in sorted(data["images"], key=lambda m: m["file_name"]):
            rel = _rel(prefix, im["file_name"])
            path = ctx.raw / rel
            w, h = im.get("width"), im.get("height")
            if not (w and h):
                w, h = image_size(path)
            boxes, box_labels, segments = [], [], []
            for an in by_img.get(im["id"], []):
                lab = ctx.map_value(cats[an["category_id"]])
                if lab is None:
                    continue
                if an.get("iscrowd"):
                    ctx.stats["skip:crowd_annotation"] += 1
                    continue
                boxes.append(clip_box(an["bbox"], w, h))
                box_labels.append(lab)
                if a.get("segmentation") and an.get("segmentation"):
                    segments.append({"label": lab, "segmentation": an["segmentation"]})
            if not boxes and not a.get("keep_empty"):
                ctx.stats["skip:no_annotations"] += 1
                continue
            yield ctx.record(path, rel, split, labels=sorted(set(box_labels)), boxes=boxes, box_labels=box_labels,
                             segments=segments or None, count=len(boxes), size=[w, h])


def _yolo_label_path(ctx: Context, image_path: Path) -> Path:
    if ctx.args.get("labels_root"):
        rel = image_path.relative_to(ctx.raw / ctx.args.get("images_root", "."))
        return (ctx.raw / ctx.args["labels_root"] / rel).with_suffix(".txt")
    parts = list(image_path.parts)
    idx = max(i for i, p in enumerate(parts) if p == "images")   # Ultralytics convention images/ -> labels/
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


@register("yolo")
def yolo(ctx: Context) -> Iterator[dict]:
    """images_root; labels_root (default: sibling 'labels' dir); names: list/dict or data_yaml: path;
    keep_empty: false. Box lines 'cls cx cy w h' (normalized); YOLO-seg polygon lines are kept as segments."""
    a = ctx.args
    names = a.get("names")
    if names is None:
        names = yaml.safe_load((ctx.raw / a["data_yaml"]).read_text())["names"]
    names = {int(k): v for k, v in (dict(enumerate(names)) if isinstance(names, list) else names).items()}
    prefix = a.get("images_root", ".")
    root = ctx.raw / prefix
    for rel_in in walk_images(root):
        rel = _rel(prefix, rel_in)
        split = ctx.official_split(rel)
        if not ctx.usable(split):
            continue
        lab_path = _yolo_label_path(ctx, root / rel_in)
        lines = lab_path.read_text().splitlines() if lab_path.exists() else []
        w, h = image_size(root / rel_in)
        boxes, box_labels, segments = [], [], []
        for line in lines:
            vals = line.split()
            if not vals:
                continue
            lab = ctx.map_value(names[int(float(vals[0]))])
            if lab is None:
                continue
            nums = [float(v) for v in vals[1:]]
            if len(nums) == 4:
                cx, cy, bw, bh = nums
                box = [(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h]
            else:
                poly = [v * (w if i % 2 == 0 else h) for i, v in enumerate(nums)]
                xs, ys = poly[0::2], poly[1::2]
                box = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
                segments.append({"label": lab, "segmentation": [poly]})
            boxes.append(clip_box(box, w, h))
            box_labels.append(lab)
        if not boxes and not a.get("keep_empty"):
            ctx.stats["skip:no_annotations"] += 1
            continue
        yield ctx.record(root / rel_in, rel, split, labels=sorted(set(box_labels)), boxes=boxes,
                         box_labels=box_labels, segments=segments or None, count=len(boxes), size=[w, h])


def _mask_record_fields(lm: np.ndarray, values: dict[int, str], min_area: int) -> dict:
    present = [v for v in sorted(values) if (lm == v).any()]
    boxes, box_labels = [], []
    for v in present:
        for b in components(lm, v, min_area):
            boxes.append([float(t) for t in b])
            box_labels.append(values[v])
    mask_labels = sorted({values[v] for v in present})
    return {"mask_values": {str(v): values[v] for v in present}, "mask_labels": mask_labels, "labels": mask_labels,
            "boxes": boxes, "box_labels": box_labels, "count": len(boxes), "size": [int(lm.shape[1]), int(lm.shape[0])]}


@register("image_mask")
def image_mask(ctx: Context) -> Iterator[dict]:
    """images_root; masks_root; mask_name: template with {stem} {name} {suffix} (default '{stem}.png');
    image_glob / exclude_glob (fnmatch on relative path); mask_values: {pixel: native} or
    mask_colors: {"r,g,b": native} (+ color_tol); binarize: threshold for JPEG/0-255 masks (-> value 1);
    min_area: minimum component area in pixels for derived boxes (default 16)."""
    a = ctx.args
    prefix = a.get("images_root", ".")
    root = ctx.raw / prefix
    mroot = ctx.raw / a.get("masks_root", prefix)
    template = a.get("mask_name", "{stem}.png")
    values = ctx.mask_value_map()
    palette = sorted(values) if a.get("mask_colors") else None
    for rel_in in walk_images(root):
        if a.get("image_glob") and not fnmatch.fnmatch(rel_in, a["image_glob"]):
            continue
        if a.get("exclude_glob") and fnmatch.fnmatch(rel_in, a["exclude_glob"]):
            continue
        rel = _rel(prefix, rel_in)
        split = ctx.official_split(rel)
        if not ctx.usable(split):
            continue
        p = Path(rel_in)
        mpath = mroot / p.parent / template.format(stem=p.stem, name=p.name, suffix=p.suffix)
        if not mpath.exists():
            ctx.stats["skip:no_mask"] += 1
            continue
        lm = load_label_map(mpath, binarize=a.get("binarize"), palette=palette, color_tol=int(a.get("color_tol", 0)))
        if tuple(lm.shape[::-1]) != image_size(root / rel_in):
            ctx.stats["skip:mask_size_mismatch"] += 1
            continue
        vals = values
        if palette is not None or a.get("binarize") is not None:      # store a plain integer label map
            index = {v: i + 1 for i, v in enumerate(sorted(values))}
            norm = np.zeros(lm.shape, dtype=np.uint8 if len(index) < 255 else np.uint16)
            for v, i in index.items():
                norm[lm == v] = i
            lm, vals = norm.astype(np.int32), {i: values[v] for v, i in index.items()}
            mpath = ctx.work / "masks" / (re.sub(r"[^A-Za-z0-9_.-]+", "_", rel) + ".png")
            mpath.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(norm).save(mpath)
        elif Image.open(mpath).mode not in ("1", "L", "P", "I", "I;16", "I;16B", "I;16L"):
            # multi-channel grey label mask (e.g. the class id repeated in R, G and B): store it as one channel so
            # that every consumer reads an HxW label map
            mpath = ctx.work / "masks" / (re.sub(r"[^A-Za-z0-9_.-]+", "_", rel) + ".png")
            mpath.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(lm.astype(np.uint8 if lm.max(initial=0) <= 255 else np.uint16)).save(mpath)
        fields = _mask_record_fields(lm, vals, int(a.get("min_area", 16)))
        if not fields["mask_labels"] and not a.get("keep_empty"):
            ctx.stats["skip:empty_mask"] += 1
            continue
        yield ctx.record(root / rel_in, rel, split, mask=str(mpath), **fields)


# ---- volumes ------------------------------------------------------------------------------------------
AXES = {"sagittal": 0, "coronal": 1, "axial": 2}
CT_WINDOWS = [(40, 400), (50, 350), (60, 300), (40, 350)]


def _pair_path(rel: str, pair: dict) -> str:
    out = rel.replace(pair.get("from", ""), pair.get("to", ""), 1) if pair.get("from") else rel
    if pair.get("strip_suffix"):
        out = re.sub(re.escape(pair["strip_suffix"]) + r"(\.nii(\.gz)?)$", r"\1", out)
    return out


def _display(slice2d: np.ndarray) -> np.ndarray:
    """RAS-canonical slice (axes = remaining volume axes) -> radiological display (superior/anterior up,
    patient right on viewer's left; sagittal anterior left)."""
    return slice2d.T[::-1, ::-1]


def _to_uint8(img2d: np.ndarray, kind: str, rng: random.Random, windows) -> np.ndarray:
    x = img2d.astype(np.float32)
    if kind == "ct":
        c, w = rng.choice(windows)
        lo, hi = c - w / 2, c + w / 2
    else:
        nz = x[x > x.min()] if (x > x.min()).any() else x.ravel()
        lo = float(np.percentile(nz, rng.uniform(0.0, 1.0)))
        hi = float(np.percentile(nz, rng.uniform(99.0, 99.9)))
        hi = hi if hi > lo else lo + 1.0
    return (np.clip((x - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)


def _square_pixels(img: np.ndarray, lab: np.ndarray, row_sp: float, col_sp: float):
    t = min(row_sp, col_sp)
    nh, nw = max(1, round(img.shape[0] * row_sp / t)), max(1, round(img.shape[1] * col_sp / t))
    if (nh, nw) == img.shape:
        return img, lab
    im = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
    lb = np.asarray(Image.fromarray(lab.astype(np.int32)).resize((nw, nh), Image.NEAREST)).astype(np.int32)
    return im, lb


@register("nifti_seg")
def nifti_seg(ctx: Context) -> Iterator[dict]:
    """images: glob of NIfTI volumes; label_pair: {from, to, strip_suffix} mapping image path -> label path;
    mask_values: {voxel value: native}; intensity: ct | mri; ct_windows: [[center, width], ...];
    axes: [axial, coronal, sagittal]; channel: index for 4D volumes; max_slices: per case and axis (12);
    min_area: voxels of foreground for a slice to qualify (30); box_min_area: pixels per component (16).
    Slices are reoriented to RAS, resampled to square pixels and written to <work>/slices as PNG."""
    import nibabel as nib
    a = ctx.args
    out_dir = ctx.work / "slices"
    out_dir.mkdir(parents=True, exist_ok=True)
    values = ctx.mask_value_map()
    vals_arr = np.array(sorted(values), dtype=np.int32)
    windows = [tuple(w) for w in a.get("ct_windows", CT_WINDOWS)]
    for img_path in ctx.glob(a["images"]):
        rel = img_path.relative_to(ctx.raw).as_posix()
        split = ctx.official_split(rel)
        if not ctx.usable(split):
            continue
        lab_path = ctx.raw / _pair_path(rel, a.get("label_pair") or {})
        if not lab_path.exists():
            ctx.stats["skip:no_label_volume"] += 1
            continue
        vol = nib.as_closest_canonical(nib.load(str(img_path)))
        seg = nib.as_closest_canonical(nib.load(str(lab_path)))
        data = np.asanyarray(vol.dataobj).astype(np.float32)
        if data.ndim == 4:
            data = data[..., int(a.get("channel", 0))]
        lab = np.asanyarray(seg.dataobj).astype(np.int32)
        if data.shape != lab.shape:
            ctx.stats["skip:shape_mismatch"] += 1
            continue
        zooms = [float(z) for z in vol.header.get_zooms()[:3]]
        case = ctx.group(rel)
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", case)
        rng = random.Random(f"{ctx.entry['id']}::{case}")
        fg = np.isin(lab, vals_arr)
        for axis_name in a.get("axes", ["axial"]):
            ax = AXES[axis_name]
            area = fg.sum(axis=tuple(d for d in range(3) if d != ax))
            idx = [i for i in range(data.shape[ax]) if area[i] >= int(a.get("min_area", 30))]
            k = int(a.get("max_slices", 12))
            if len(idx) > k:
                idx = [idx[round(j * (len(idx) - 1) / (k - 1))] for j in range(k)] if k > 1 else [idx[len(idx) // 2]]
            rem = [d for d in range(3) if d != ax]
            for i in idx:
                img2d = _display(np.take(data, i, axis=ax))
                lab2d = _display(np.take(lab, i, axis=ax))
                img8 = _to_uint8(img2d, a.get("intensity", "mri"), rng, windows)
                img8, lab2d = _square_pixels(np.ascontiguousarray(img8), np.ascontiguousarray(lab2d),
                                             row_sp=zooms[rem[1]], col_sp=zooms[rem[0]])
                lab2d = np.where(np.isin(lab2d, vals_arr), lab2d, 0).astype(np.int32)
                stem = f"{safe}_{axis_name[:3]}{i:04d}"
                ipath, mpath = out_dir / f"{stem}.png", out_dir / f"{stem}_mask.png"
                Image.fromarray(img8).save(ipath)
                Image.fromarray(lab2d.astype(np.uint16 if lab2d.max() > 255 else np.uint8)).save(mpath)
                fields = _mask_record_fields(lab2d, values, int(a.get("box_min_area", 16)))
                if not fields["mask_labels"]:
                    continue
                rec = ctx.record(ipath, f"{rel}#{axis_name}{i}", split, mask=str(mpath), **fields)
                rec["group"], rec["split"] = case, ctx.assign(case)
                yield rec
