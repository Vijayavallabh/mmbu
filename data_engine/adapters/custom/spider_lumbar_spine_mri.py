"""SPIDER lumbar spine MRI adapter (registry entry spider_lumbar_spine_mri, download_group spider_lumbar_spine_mri).

Layout (Zenodo 10159290, verified 2026-10-04): images/ and masks/ hold 447 MetaImage volumes each, with identical names
<study>_<t1|t2|t2_SPACE>.mha (196 t1, 210 t2, 41 t2_SPACE; 218 studies, one per patient). Files are zlib-compressed;
images are MET_SHORT (402) or MET_USHORT (45), masks MET_SHORT. Image and mask headers agree (size, spacing, offset,
direction) for every series. SimpleITK is not a project dependency, so read_mha() parses MetaImage with numpy + zlib.

Split: overview.csv (_downloads/e6505c7654_content) lists exactly the 447 released series: subset 'training' has 360
series / 179 studies and 'validation' 87 / 39, with no study in both. The hidden challenge test set (39 studies) is not
in the release. split_from col:subset looks a series up by file name before any of its files is opened; a series
missing from the table would be skipped as 'unknown'. Groups are study numbers (re:^images/(?P<g>\\d+)_), which a
study's t1 / t2 / t2_SPACE series share.

Orientation: 374 series have an identity TransformMatrix (AnatomicalOrientation RAI: voxel axes -> L, P, S) and 73 a
permutation (ASL: -> P, I, R); 44 are slightly oblique (up to 6.3 degrees) and are treated as axis-aligned. The thick
slice axis is L-R in every series. to_lps() reorders and flips the voxel axes to (L, P, S) from the header (ITK
convention: the TransformMatrix rows are the voxel axes' direction cosines in LPS), and display() shows sagittal slices
superior up, anterior left. Checked on all 447 masks:
  - vertebra and disc values ascend caudal -> cranial;
  - disc 200+k lies between vertebrae k-1 and k (13 series deviate only for the topmost structures cut by the field of view);
  - every disc lies anterior of the spinal canal at its own level;
  - per-series label counts equal overview.csv num_vertebrae / num_discs;
  - the highest vertebra label reaches the top of the field of view (median gap 0 mm, max 27 mm).

Slices: per series, up to max_slices (5) sagittal slices, evenly spaced among those whose spinal canal area is at least
canal_frac (0.5) of the series maximum, i.e. the mid-sagittal slice and its near neighbours. Each slice is cropped to
the acquired field of view (rows / columns without data in any slice are dropped) and windowed to 8 bit (0-1 / 99-99.9
percentiles). It is then resampled to square pixels of the finer in-plane spacing, coarsened so that the longer side
is at most max_side_px (1024): a few series were resampled upstream to 0.08-0.25 mm along S. Some volumes, resampled
upstream from oblique acquisitions, carry genuine black corners or bands without data. Label maps are resampled
nearest-neighbour and cleaned: components under min_component_mm2 (5 mm^2) and instances with under min_instance_mm2
(30 mm^2) visible are erased, so masks, labels, boxes and counts agree. Image and label PNGs plus a per-series JSON go
to <raw>/_derived/slices/. The JSON stores the recipe (RECIPE and the RECIPE_KEYS args) and the label values that are
'partial' on each slice (less than partial_frac = 0.3 of that instance's largest sagittal cross-section in the series,
measured on the native grid). A series is re-derived when its recipe changes.

Mode anatomy (this entry): label_ranges map mask values 1-25 -> 'vertebrae', 100 -> 'spinal canal' and 201-225 ->
'intervertebral discs' (values present: 1-9, 100, 201-209). Each slice gives one record with:
  - the label map and its mask_values;
  - one box per label value, i.e. per instance (vertebra k, disc k, the canal). A vertebra mask covers the body and
    posterior elements, so its box spans the canal between them;
  - count = number of instances of the most frequent box label among count_labels (vertebrae / discs), whose boxes come
    first so that the renderer's counting question names the same objects.
On scoliotic or rotated spines the plane can graze an instance (a lamina without its body, the rim of a disc), which
makes 'how many' ambiguous. count is therefore left None when the most frequent label has a partial instance on the
slice and no equally frequent count label is whole; the masks and boxes still keep every instance.

Mode gradings (not used by any entry yet: this registry entry mixes the anatomy label space with the grading label
spaces, which need entries of their own). It joins radiological_gradings.csv on Patient == study number and IVD label
k -> mask value 200 + k: 3,135 of the 3,143 graded (study, disc, series) triples match, the 8 misses are discs above
the field of view, and the 2 rows with IVD label 0 are dropped. It emits one single-box record per graded disc on the
grading_slices (1) slices with the largest canal area. grading_columns + grading_rule: 'value' gives
'<column>=<value>' of one column (Pfirrman grade, Modic); 'single_positive' gives '<column>=1' when exactly one
configured binary column is 1 and the others are 0.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import zlib
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.generic import _to_uint8
from data_engine.adapters.masks import EIGHT

MET_TYPES = {"MET_UCHAR": "u1", "MET_CHAR": "i1", "MET_USHORT": "u2", "MET_SHORT": "i2", "MET_UINT": "u4",
             "MET_INT": "i4", "MET_FLOAT": "f4", "MET_DOUBLE": "f8"}
RECIPE = 3                      # bump when the derived-slice recipe changes (invalidates the per-series caches)
RECIPE_KEYS = ("label_ranges", "canal_label", "max_slices", "canal_frac", "min_component_mm2", "min_instance_mm2",
               "max_side_px", "partial_frac")


# ---- MetaImage ------------------------------------------------------------------------------------------
def read_mha(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MetaImage with local data -> (array indexed [x, y, z], 3x3 direction matrix whose columns are the voxel axes
    in ITK's LPS world, voxel spacing in mm)."""
    buf = Path(path).read_bytes()
    pos = buf.find(b"ElementDataFile")
    if pos < 0:
        raise AdapterError(f"{path}: no MetaImage header")
    end = buf.index(b"\n", pos) + 1
    h = {}
    for line in buf[:end].decode("ascii").splitlines():
        k, _, v = line.partition("=")
        h[k.strip()] = v.strip()
    if h.get("ElementDataFile") != "LOCAL" or h.get("NDims") != "3":
        raise AdapterError(f"{path}: unsupported MetaImage (NDims {h.get('NDims')}, data {h.get('ElementDataFile')})")
    dims = [int(v) for v in h["DimSize"].split()]
    msb = (h.get("BinaryDataByteOrderMSB") or h.get("ElementByteOrderMSB")) == "True"
    dt = np.dtype(MET_TYPES[h["ElementType"]]).newbyteorder(">" if msb else "<")
    data = zlib.decompress(buf[end:]) if h.get("CompressedData") == "True" else buf[end:]
    arr = np.frombuffer(data, dtype=dt, count=math.prod(dims)).reshape(dims[::-1]).transpose(2, 1, 0)
    direction = np.array([float(v) for v in h.get("TransformMatrix", "1 0 0 0 1 0 0 0 1").split()]).reshape(3, 3).T
    return arr, direction, np.array([float(v) for v in h["ElementSpacing"].split()])


def to_lps(arr: np.ndarray, direction: np.ndarray, spacing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reorder and flip voxel axes so that axis 0 points to the patient's left, 1 posterior and 2 superior."""
    world = [int(np.argmax(np.abs(direction[:, a]))) for a in range(3)]
    if sorted(world) != [0, 1, 2]:
        raise AdapterError(f"degenerate direction matrix {direction.tolist()}")
    perm = [world.index(w) for w in range(3)]
    out = arr.transpose(perm)
    for w, a in enumerate(perm):
        if direction[w, a] < 0:
            out = np.flip(out, axis=w)
    return out, spacing[perm]


def display(sagittal: np.ndarray) -> np.ndarray:
    """(P, S) sagittal slice -> rows superior to inferior, columns anterior to posterior (anterior on the left)."""
    return sagittal.T[::-1, :]


# ---- derived slices ---------------------------------------------------------------------------------------
def value_map(ranges: dict) -> dict[int, str]:
    return {v: native for native, (lo, hi) in ranges.items() for v in range(int(lo), int(hi) + 1)}


def select_slices(seg: np.ndarray, canal_values: list[int], fg_values: list[int], frac: float, k: int) -> list[int]:
    """Sagittal indices (axis 0) where the spinal canal area reaches `frac` of its maximum (mid-sagittal and its
    neighbours), thinned to at most k evenly spaced slices. Volumes without a canal label use labelled anatomy."""
    area = np.isin(seg, canal_values).sum(axis=(1, 2)) if canal_values else np.zeros(seg.shape[0])
    if area.max() == 0:
        area = np.isin(seg, fg_values).sum(axis=(1, 2))
    if area.max() == 0:
        return []
    idx = [i for i in range(len(area)) if area[i] >= frac * area.max()]
    if len(idx) > k:
        idx = sorted({idx[round(j * (len(idx) - 1) / (k - 1))] for j in range(k)}) if k > 1 else [int(np.argmax(area))]
    return idx


def clean_label_map(lab: np.ndarray, values: dict[int, str], min_component: int, min_instance: int) -> np.ndarray:
    """Zero values outside `values`, components smaller than min_component pixels, and then label values whose
    remaining area is below min_instance pixels (so masks, label sets, boxes and counts agree)."""
    lab = np.where(np.isin(lab, list(values)), lab, 0).astype(np.int32)
    for v in [int(u) for u in np.unique(lab) if u]:
        region = lab == v
        cc, n = ndimage.label(region, structure=EIGHT)
        if n > 1 or region.sum() < min_component:
            sizes = np.bincount(cc.ravel())
            small = np.nonzero(sizes < min_component)[0]
            small = small[small > 0]
            if len(small):
                lab[np.isin(cc, small)] = 0
        if (lab == v).sum() < min_instance:
            lab[lab == v] = 0
    return lab


def _crop_box(vol: np.ndarray, seg: np.ndarray) -> tuple[int, int, int, int]:
    """Display-frame rows/cols that hold image data in any slice: drops the constant fill (e.g. -1000) that some
    series carry around the acquired field of view. Labelled pixels are always kept."""
    keep = display((vol > vol.min()).any(axis=0) | (seg > 0).any(axis=0))
    rows, cols = np.nonzero(keep.any(axis=1))[0], np.nonzero(keep.any(axis=0))[0]
    if not len(rows):
        return 0, keep.shape[0], 0, keep.shape[1]
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def pixel_mm(shape_rc: tuple[int, int], row_sp: float, col_sp: float, max_side: int | None) -> float:
    """Square output pixel size (mm): the finer in-plane spacing, coarsened so that the longer side stays within
    max_side pixels (a few series were resampled upstream to 0.08-0.25 mm along S, which would give slices of up to
    3,500 px of interpolated data; the renderer stores images at <= 512 px)."""
    t = min(row_sp, col_sp)
    if max_side:
        t = max(t, max(shape_rc[0] * row_sp, shape_rc[1] * col_sp) / int(max_side))
    return float(t)


def resample(img8: np.ndarray, lab: np.ndarray, row_sp: float, col_sp: float, t: float):
    """Image (bilinear, antialiased when shrinking) and label map (nearest) to square pixels of t mm."""
    nh, nw = max(1, round(img8.shape[0] * row_sp / t)), max(1, round(img8.shape[1] * col_sp / t))
    if (nh, nw) == img8.shape:
        return img8, lab
    im = np.asarray(Image.fromarray(img8).resize((nw, nh), Image.BILINEAR))
    lb = np.asarray(Image.fromarray(lab.astype(np.int32)).resize((nw, nh), Image.NEAREST)).astype(np.int32)
    return im, lb


def _save_png(arr: np.ndarray, path: Path) -> None:
    tmp = path.with_name(f".{os.getpid()}.{path.name}")
    Image.fromarray(arr).save(tmp, format="PNG")
    tmp.replace(path)


def _derive_series(ctx: Context, name: str, img_path: Path, mask_path: Path, values: dict[int, str],
                   out: Path) -> list[dict]:
    """Write the selected sagittal slices (8-bit image + cleaned uint8 label map) of one series to `out`."""
    a = ctx.args
    canal = [v for v, n in values.items() if n == a.get("canal_label", "spinal canal")]
    seg, d_seg, sp_seg = read_mha(mask_path)
    seg, sp = to_lps(seg, d_seg, sp_seg)
    idx = select_slices(seg, canal, list(values), float(a.get("canal_frac", 0.25)), int(a.get("max_slices", 5)))
    if not idx:
        return []
    vol, d_vol, sp_vol = read_mha(img_path)
    vol, sp_v = to_lps(vol, d_vol, sp_vol)
    if vol.shape != seg.shape or np.abs(sp_v - sp).max() > 1e-3:
        raise AdapterError(f"{name}: image and mask grids differ ({vol.shape} vs {seg.shape})")
    # per sagittal slice and label value: area on the native grid; an instance is 'partial' on a slice when it shows less
    # than partial_frac of its largest sagittal cross-section in the series (the plane only grazes it: a lamina or facet
    # of a vertebra whose body lies outside the plane, the lateral rim of a disc)
    top = max(values) + 1
    areas = np.stack([np.bincount(np.where((sl > 0) & (sl < top), sl, 0).ravel().astype(np.int64), minlength=top)
                      for sl in seg])                          # (sagittal slices, label value) -> voxels
    largest = areas.max(axis=0)
    frac_partial = float(a.get("partial_frac", 0.3))
    r0, r1, c0, c1 = _crop_box(vol, seg)
    t = pixel_mm((r1 - r0, c1 - c0), sp[2], sp[1], a.get("max_side_px"))    # rows run along S, columns along P
    min_component = max(1, math.ceil(float(a.get("min_component_mm2", 5.0)) / t ** 2))
    min_instance = max(1, math.ceil(float(a.get("min_instance_mm2", 30.0)) / t ** 2))
    slices = []
    for i in idx:
        img2d = display(np.asarray(vol[i], dtype=np.float32))[r0:r1, c0:c1]
        lab2d = display(np.asarray(seg[i], dtype=np.int32))[r0:r1, c0:c1]
        img8 = _to_uint8(img2d, "mri", random.Random(f"spider::{name}::{i}"), None)   # entry-independent cache
        img8, lab2d = resample(np.ascontiguousarray(img8), np.ascontiguousarray(lab2d), sp[2], sp[1], t)
        lab2d = clean_label_map(lab2d, values, min_component, min_instance)
        stem = f"{name}_sag{i:03d}"
        _save_png(img8, out / f"{stem}.png")
        _save_png(lab2d.astype(np.uint8 if lab2d.max() < 256 else np.uint16), out / f"{stem}_mask.png")
        partial = [int(v) for v in sorted(values) if 0 < areas[i, v] < frac_partial * largest[v]]
        slices.append({"index": int(i), "image": f"{stem}.png", "mask": f"{stem}_mask.png", "pixel_mm": round(float(t), 5),
                       "partial": partial})
    return slices


def _series_slices(ctx: Context, name: str, img_path: Path, mask_path: Path, values: dict[int, str], out: Path) -> list[dict]:
    """Derived slices of one series, from the per-series cache when its recipe matches the current adapter_args."""
    recipe = {"recipe": RECIPE, **{k: ctx.args.get(k) for k in RECIPE_KEYS}}
    side = out / f"{name}.json"
    cached = json.loads(side.read_text()) if side.exists() else None
    if cached and cached.get("recipe") == recipe and all((out / s["mask"]).exists() and (out / s["image"]).exists()
                                                          for s in cached["slices"]):
        return cached["slices"]
    slices = _derive_series(ctx, name, img_path, mask_path, values, out)
    keep = {s[k] for s in slices for k in ("image", "mask")}
    for stale in out.glob(f"{name}_sag*.png"):                 # slices of an older recipe that are no longer selected
        if stale.name not in keep:
            stale.unlink()
    tmp = side.with_name(f".{os.getpid()}.{side.name}")
    tmp.write_text(json.dumps({"recipe": recipe, "slices": slices}))
    tmp.replace(side)
    return slices


def _box(lab: np.ndarray, v: int) -> list[float]:
    ys, xs = np.nonzero(lab == v)
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]


# ---- mode anatomy -----------------------------------------------------------------------------------------
def anatomy_fields(lab: np.ndarray, values: dict[int, str], count_labels: list[str], tie_key: str,
                   partial: set[int] = frozenset()) -> dict:
    """One box per label value (an instance: vertebra k, disc k, the canal). The renderer's counting question names the
    most frequent box label (Counter.most_common keeps insertion order on ties), so the counted label must have the most
    boxes on the slice; among tied count_labels one without a partial instance is taken (ties broken by `tie_key`) and
    its boxes come first. When every candidate has a partial instance (the plane only grazes a vertebra or disc, so
    'how many' is ambiguous) count stays None; masks and boxes keep every instance."""
    present = [int(v) for v in np.unique(lab) if v and int(v) in values]
    boxes_by_label: dict[str, list[list[float]]] = {}
    for v in present:
        boxes_by_label.setdefault(values[v], []).append(_box(lab, v))
    has_partial = {n: any(values[v] == n and v in partial for v in present) for n in boxes_by_label}
    top = max((len(b) for b in boxes_by_label.values()), default=0)
    tied = [n for n in count_labels if len(boxes_by_label.get(n, ())) == top and top > 0]
    whole = [n for n in tied if not has_partial[n]]
    pick = whole or tied
    count_label = pick[int(hashlib.sha1(tie_key.encode()).hexdigest(), 16) % len(pick)] if pick else None
    order = ([count_label] if count_label else []) + [n for n in boxes_by_label if n != count_label]
    boxes, box_labels = [], []
    for n in order:
        boxes += boxes_by_label[n]
        box_labels += [n] * len(boxes_by_label[n])
    natives = sorted(boxes_by_label)
    return {"labels": natives, "mask_labels": natives, "mask_values": {str(v): values[v] for v in present},
            "boxes": boxes, "box_labels": box_labels, "size": [int(lab.shape[1]), int(lab.shape[0])],
            "count": top if whole else None}


# ---- mode gradings ----------------------------------------------------------------------------------------
def load_gradings(ctx: Context) -> dict[tuple[str, int], dict]:
    """radiological_gradings.csv -> {(study number, IVD label): row}. IVD label 0 names no disc and is dropped."""
    with open(ctx.raw / ctx.args["gradings_csv"], newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        k = int(r["IVD label"])
        if k <= 0:
            ctx.stats["gradings:ivd_label_0"] += 1
            continue
        out[(r["Patient"].strip(), k)] = r
    return out


def grading_label(row: dict, columns: list[str], rule: str) -> str | None:
    """'value': '<column>=<value>' of the single configured column. 'single_positive': '<column>=1' when exactly one
    configured binary column is 1 at that disc (the others verified 0), else None."""
    if rule == "value":
        if len(columns) != 1:
            raise AdapterError("grading_rule 'value' takes exactly one grading column")
        v = str(row[columns[0]]).strip()
        return f"{columns[0]}={v}" if v != "" else None
    if rule == "single_positive":
        pos = [c for c in columns if str(row[c]).strip() == "1"]
        rest_ok = all(str(row[c]).strip() == "0" for c in columns if c not in pos)
        return f"{pos[0]}=1" if len(pos) == 1 and rest_ok else None
    raise AdapterError(f"unknown grading_rule {rule!r}")


def grading_records(ctx: Context, grades: dict, study: str, rel: str, split: str, series: str, slices: list[dict],
                    out: Path, values: dict[int, str]) -> Iterator[dict]:
    """One single-box record per graded disc on the `grading_slices` slices with the largest spinal canal area."""
    a = ctx.args
    disc_label, canal_label = a.get("disc_label", "intervertebral discs"), a.get("canal_label", "spinal canal")
    disc_base = int(a.get("disc_base", 200))
    columns, rule = list(a["grading_columns"]), a.get("grading_rule", "value")
    maps = [(s, np.asarray(Image.open(out / s["mask"])).astype(np.int32)) for s in slices]
    canal = [v for v, n in values.items() if n == canal_label]
    maps.sort(key=lambda t: (-int(np.isin(t[1], canal).sum()), t[0]["index"]))
    for s, lab in sorted(maps[:int(a.get("grading_slices", 1))], key=lambda t: t[0]["index"]):
        for v in [int(u) for u in np.unique(lab) if u and values.get(int(u)) == disc_label]:
            row = grades.get((study, v - disc_base))
            if row is None:
                ctx.stats["gradings:disc_without_row"] += 1
                continue
            native = grading_label(row, columns, rule)
            if native is None:
                ctx.stats["gradings:no_single_label"] += 1
                continue
            ctx.stats[f"series:{series}"] += 1
            yield ctx.record(out / s["image"], f"{rel}#sagittal{s['index']}#ivd{v - disc_base}", split, boxes=[_box(lab, v)],
                             box_labels=[native], size=[int(lab.shape[1]), int(lab.shape[0])], series=series,
                             ivd_label=v - disc_base)


# ---- entry point ------------------------------------------------------------------------------------------
def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode", "anatomy")
    if mode not in ("anatomy", "gradings"):
        raise AdapterError(f"unknown mode {mode!r}")
    values = value_map(a["label_ranges"])
    count_labels = list(a.get("count_labels") or [])
    keep_series = set(a.get("series") or [])
    images_root, masks_root = a.get("images_root", "images"), a.get("masks_root", "masks")
    with open(ctx.raw / a["overview_csv"], newline="", encoding="utf-8-sig") as f:
        rows = {r["new_file_name"].strip(): r for r in csv.DictReader(f)}
    grades = load_gradings(ctx) if mode == "gradings" else None
    out = ctx.raw / "_derived" / "slices"
    out.mkdir(parents=True, exist_ok=True)
    for img_path in sorted((ctx.raw / images_root).glob("*.mha")):
        name = img_path.name[:-len(".mha")]
        rel = f"{images_root}/{img_path.name}"
        split = ctx.official_split(rel, rows.get(name))
        if not ctx.usable(split):                              # decided from overview.csv before any file is read
            continue
        series = name.split("_", 1)[1] if "_" in name else ""
        if keep_series and series not in keep_series:
            ctx.stats["skip:series_filter"] += 1
            continue
        mask_path = ctx.raw / masks_root / img_path.name
        if not mask_path.exists():
            ctx.stats["skip:no_mask"] += 1
            continue
        slices = _series_slices(ctx, name, img_path, mask_path, values, out)
        if mode == "gradings":
            yield from grading_records(ctx, grades, ctx.group(rel), rel, split, series, slices, out, values)
            continue
        for s in slices:
            lab = np.asarray(Image.open(out / s["mask"])).astype(np.int32)
            relpath = f"{rel}#sagittal{s['index']}"
            fields = anatomy_fields(lab, values, count_labels, relpath, set(s.get("partial") or []))
            if not fields["mask_labels"]:
                ctx.stats["skip:no_label_on_slice"] += 1
                continue
            ctx.stats[f"series:{series}"] += 1
            if fields["count"] is None:
                ctx.stats["count_withheld"] += 1                # partial instance (or no vertebra / disc on the slice)
            yield ctx.record(out / s["image"], relpath, split, mask=str(out / s["mask"]), series=series, **fields)
