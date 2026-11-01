"""Firat lumbar axial MRI adapter (download_group firat_lumbar_axial_mri): one module for the three role msv_ood entries
firat_lumbar_mri_anatomy (adapter_args.mode 'anatomy'), firat_lumbar_mri_stenosis_grade (mode 'grade') and
firat_lumbar_mri_stenosis_region (mode 'region'). Each entry yields only its own label space. The data are evaluation
only (MSV-OOD): build_shards refuses role msv_ood, and build_msv uses every record of an msv_ood entry whatever its
group-hash side.

Layout (Mendeley Data doi:10.17632/wjxkrkxhb8.1, 'Medical_Lumbar_Spine_3D_Axial_MRI_Dataset V0.1.zip', sha256 b7d21190...,
fetched by data_engine.download and extracted completely to <raw> = /home/prachh/work/mmbu/raw/firat_lumbar_axial_mri:
33,683 zip entries = 32,179 files + 1,504 folders, nothing else on disk). Every fact below was checked on all files on
2026-10-25:
  <root>/DICOM/<pppp>/IM<NNNNNN>.dcm       12,345 single-frame axial T2 MR slices, pppp = 0001 ... 0500 (15-35 slices per
                                           folder, one study and one series per folder). Never opened here: the headers
                                           keep identifying fields (registry adapter_args.privacy).
  <root>/Localization_and_Severity_Classification/<pppp>/IM<NNNNNN>.png    one 8-bit PNG per DICOM slice (12,345; mode L,
                                           or RGB with three equal channels; square, 224-512 px), the DICOM pixels with no
                                           flip (unflipped correlation with the DICOM array best of the four flips on every
                                           slice, r >= 0.98). Every header has row direction +x (x component >= 0.97) and
                                           column direction towards +y (disc-angled obliques up to 45 degrees; head first
                                           supine), so image right = patient left and image bottom = posterior.
  <root>/Localization_and_Severity_Classification/<pppp>/IM<NNNNNN>.xml    2,491 Pascal VOC files (LabelImg layout), one
                                           per graded slice = one disc level: 5 per patient for 492 patients, 4 for 7, 3
                                           for 1. <filename> is the PNG beside it and <size> its size (all 2,491). 12,445
                                           <object>s, 5 per file but for 5 files (1, 3, 3, 4, 4 objects): <name>
                                           '<REGION>_<grade>' (REGION CCS / LLS / RLS / LFS / RFS, grade normal / stenosis /
                                           severe_stenosis), <bndbox> integer corners xmin, ymin, xmax, ymax, <level> (L1-L2
                                           ... L5-S1, one per file, rising with the slice's patient z in all 500 patients) and
                                           <ap_diameter> ('<float>mm', parseable on every object).
                                           The five boxes of a slice are abutting vertical strips over the canal, image
                                           left to right RFS, RLS, CCS, LLS, LFS (7,728 of 9,954 neighbouring pairs share an
                                           edge); median width 8-9 px. The grade is the AP diameter cut at fixed thresholds
                                           with no exception: CCS severe below 10 mm, stenosis 10-12 mm, normal above 12 mm;
                                           lateral recess (LLS, RLS) severe up to 3 mm, stenosis 3-5 mm, normal above 5 mm;
                                           foraminal (LFS, RFS) severe below 2 mm, stenosis 2-4 mm, normal above 4 mm (no
                                           value lies on a cut point but one 3.0 mm recess, graded severe). 272 severe
                                           objects measure 0.0 mm.
  <root>/Segmentation/<pppp>/IM<NNNNNN>.png + IM<NNNNNN>_M.png    2,499 image / label-map pairs (5 per patient, 4 for
                                           0152), both 8-bit L and the same size; label map values exactly {0, 50, 100, 150,
                                           200} (record legend 50 PE, 100 CC, 150 AAP, 200 IVD; 0029/IM000011 has no 100).
                                           The images are other slices than the graded ones (15 coincide), from the same
                                           DICOM series: Segmentation/0497 is numbered 5 above its DICOM slices, and
                                           Segmentation/0283 holds 352 x 352 slices of another axial series of that patient
                                           that the release has no DICOM for. Each map is aligned with its own image.

Splits: the dataset has no official split, so every record is official 'train' (core split_default; no split_from) and is
decided from the path before any file of the item is opened. Groups: the 4-digit patient folder (one examination per
patient), the same id in all three folders; core's group hash is keyed by the download group, so the three entries treat
each patient alike. Only folders adapter_args.patient_range names are opened; a missing one raises (an incomplete
extraction must not shrink the entries); any other folder or file is counted and ignored. Before any XML or mask is
read, the number of annotation files (grade/region) or mask pairs (anatomy) must equal expected_annotations / expected_masks.

Modes grade and region: one record per graded slice, image = the Localization PNG.
  - Object names are parsed strictly ('<REGION>_<grade>'); a region code not in adapter_args.region_values or a grade code
    not in grade_values raises: unknown values fail the adapter.
  - A slice is skipped (counted) when the XML names another file or size than the PNG, when its objects carry several or
    unknown levels, when a region occurs twice, or when the box centres are not ordered as adapter_args.lr_order from
    image left to image right (RFS, RLS, CCS, LLS, LFS: patient right on the image left). That order holds on all 2,491
    slices; with the header orientation above it is the check that 'Left' means the patient's left.
  - Boxes are [xmin, ymin, xmax - xmin, ymax - ymin], clipped to the image; a box under 1 px is dropped (counted).
    The corners are edge coordinates: neighbouring strips share xmax = xmin, so the boxes tile without overlap.
  - adapter_args.drop_ap_zero (bool, default false): an object whose stored AP diameter is exactly 0.0 mm gives no box
    in either mode (counted as drop:ap_zero:<name>). All 272 such objects are graded severe by the threshold rule, 4
    of them central canals, and they cluster on dark or noisy slices (up to five per slice), so a 0.0 mm reading is
    more likely a failed measurement than an obliterated canal; the registry entries set it true.
  - grade: every remaining object gives a box labelled grade_values[grade] (Normal / Stenosis / Severe Stenosis).
    detection_ok False: a grade is a property of a region, not an object to detect.
  - region: only objects whose mapped grade is in adapter_args.keep_grades (Stenosis, Severe Stenosis) give a box,
    labelled region_values[region]; a region box graded Normal is not a stenosis. Slices with no such object give no
    record. detection_ok True: a region occurs at most once per slice, so the boxes of a class are complete (a
    dropped object's region is simply absent from the record and is never a detection target on it).
  Records keep the stored object names (box_codes), AP diameters in mm (ap_diameter_mm, None when unparseable) and the
  disc level, aligned with the boxes; labels [] (a slice is never an ungrounded item); count None.
Mode anatomy: one record per mask pair, image = the Segmentation PNG, mask = the _M.png label map (stored unchanged).
  The map must be mode L; values outside 0 and adapter_args.mask_values raise. A class is present when it covers >=
  min_region_area px; smaller ones are dropped from mask_labels and mask_values (counted), so no consumer draws them. A
  pair whose image and map sizes differ is skipped. labels [], no boxes, count None; class_area_px gives the area of
  each present class.
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, clip_box
from data_engine.guard import assert_not_quarantined

MODES = ("anatomy", "grade", "region")
PATIENT = re.compile(r"^\d{4}$")
SLICE_XML = re.compile(r"^IM(?P<n>\d{6})\.xml$")
MASK_PNG = re.compile(r"^IM(?P<n>\d{6})_M\.png$")
SLICE_PNG = re.compile(r"^IM(?P<n>\d{6})\.png$")
OBJECT_NAME = re.compile(r"^(?P<region>[A-Z]+)_(?P<grade>[a-z]+(?:_[a-z]+)*)$")
AP_MM = re.compile(r"^(?P<v>\d+(?:\.\d+)?)\s*mm$")
ANNOTATIONS_DIR = "Localization_and_Severity_Classification"
SEGMENTATION_DIR = "Segmentation"


# ---- configuration ------------------------------------------------------------------------------------------------------
def patient_ids(spec) -> list[str]:
    """['0001', ..., '0500'] from adapter_args.patient_range [first, last] (inclusive)."""
    if not isinstance(spec, (list, tuple)) or len(spec) != 2 or not all(isinstance(v, int) for v in spec) \
            or not 1 <= spec[0] <= spec[1] <= 9999:
        raise AdapterError(f"firat: adapter_args.patient_range must be [first, last] with 1 <= first <= last <= 9999, got {spec!r}")
    return [f"{i:04d}" for i in range(spec[0], spec[1] + 1)]


def _unique_map(m, name: str) -> dict[str, str]:
    out = {str(k): str(v) for k, v in (m or {}).items() if v is not None}
    if not out or len(out) != len(m or {}):
        raise AdapterError(f"firat: adapter_args.{name} must map every code to a native string")
    if len(set(out.values())) != len(out):
        raise AdapterError(f"firat: adapter_args.{name} maps two codes to one native")
    return out


def label_maps(a: dict, mode: str, natives: set[str]) -> tuple[dict[str, str], dict[str, str], list[str], set[str]]:
    """(region_values, grade_values, lr_order, keep) checked against the entry: the entry's own attribute must map onto
    exactly its natives; lr_order is a permutation of the region codes; keep (region mode) is a non-empty grade subset."""
    regions = _unique_map(a.get("region_values"), "region_values")
    grades = _unique_map(a.get("grade_values"), "grade_values")
    order = [str(c) for c in a.get("lr_order") or []]
    if sorted(order) != sorted(regions):
        raise AdapterError(f"firat: adapter_args.lr_order {order} must list each region code of region_values once")
    own = set(grades.values()) if mode == "grade" else set(regions.values())
    if own != natives:
        raise AdapterError(f"firat: mode {mode} maps onto {sorted(own)}, but the entry's natives are {sorted(natives)}")
    keep: set[str] = set()
    if mode == "region":
        keep = {str(g) for g in a.get("keep_grades") or []}
        if not keep or not keep <= set(grades.values()):
            raise AdapterError(f"firat: adapter_args.keep_grades {sorted(keep)} must be a non-empty subset of {sorted(grades.values())}")
    return regions, grades, order, keep


def mask_value_map(a: dict, natives: set[str]) -> dict[int, str]:
    """{pixel value: native} from adapter_args.mask_values; one value per native, every native present, 0 excluded."""
    out: dict[int, str] = {}
    for k, v in (a.get("mask_values") or {}).items():
        if v is None:
            continue
        val = int(k)
        if val == 0 or not 0 < val < 256:
            raise AdapterError(f"firat: mask value {val} is not an 8-bit foreground value")
        out[val] = str(v)
    if sorted(out.values()) != sorted(natives):
        raise AdapterError(f"firat: mask_values must give each native one value: {sorted(out.values())} vs {sorted(natives)}")
    return out


# ---- annotation files ---------------------------------------------------------------------------------------------------
@dataclass
class Obj:
    name: str                       # stored <name>, e.g. 'LFS_stenosis'
    region: str                     # region code, e.g. 'LFS'
    grade: str                      # grade code, e.g. 'stenosis'
    corners: tuple[float, float, float, float]   # xmin, ymin, xmax, ymax
    level: str | None
    ap_mm: float | None


@dataclass
class Annotation:
    filename: str | None
    width: int | None
    height: int | None
    objects: list[Obj]


def parse_object_name(name: str, regions: dict[str, str], grades: dict[str, str]) -> tuple[str, str]:
    """'LFS_severe_stenosis' -> ('LFS', 'severe_stenosis'); any other form or an unmapped code raises."""
    m = OBJECT_NAME.match(name or "")
    if not m or m.group("region") not in regions or m.group("grade") not in grades:
        raise AdapterError(f"firat: object name {name!r} is not '<region>_<grade>' with region in {sorted(regions)} "
                           f"and grade in {sorted(grades)}")
    return m.group("region"), m.group("grade")


def parse_ap(text: str | None) -> float | None:
    m = AP_MM.match((text or "").strip())
    return float(m.group("v")) if m else None


def _int(text: str | None) -> int | None:
    try:
        return int(float(text)) if text is not None and text.strip() else None
    except ValueError:
        return None


def read_annotation(path: Path, regions: dict[str, str], grades: dict[str, str]) -> Annotation:
    root = ET.parse(path).getroot()
    if root.tag != "annotation":
        raise AdapterError(f"firat: {path.name} is not a Pascal VOC annotation (root <{root.tag}>)")
    objs = []
    for o in root.findall("object"):
        name = (o.findtext("name") or "").strip()
        region, grade = parse_object_name(name, regions, grades)
        bb = o.find("bndbox")
        try:
            corners = tuple(float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        except (AttributeError, TypeError, ValueError):
            raise AdapterError(f"firat: {path.name}: object {name!r} has no numeric <bndbox>") from None
        if not all(math.isfinite(v) for v in corners):
            raise AdapterError(f"firat: {path.name}: object {name!r} has a non-finite box")
        level = (o.findtext("level") or "").strip() or None
        objs.append(Obj(name, region, grade, corners, level, parse_ap(o.findtext("ap_diameter"))))
    return Annotation((root.findtext("filename") or "").strip() or None, _int(root.findtext("size/width")),
                      _int(root.findtext("size/height")), objs)


def lr_order_ok(objects: list[Obj], order: list[str]) -> bool:
    """Box centres strictly increase along `order` (image left -> right) over the regions present."""
    rank = {c: i for i, c in enumerate(order)}
    centres = sorted(((rank[o.region], (o.corners[0] + o.corners[2]) / 2) for o in objects))
    return all(a[1] < b[1] for a, b in zip(centres, centres[1:]))


def slice_fields(ann: Annotation, width: int, height: int, mode: str, regions: dict[str, str], grades: dict[str, str],
                 order: list[str], keep: set[str], levels: set[str], stats: Counter,
                 drop_ap_zero: bool = False) -> dict | None:
    """Record fields of one graded slice (module docstring), or None when the slice is skipped or keeps no box."""
    lv = {o.level for o in ann.objects}
    if not ann.objects:
        stats["skip:no_objects"] += 1
        return None
    if len(lv) != 1 or not lv <= levels:
        stats["skip:level"] += 1
        return None
    if len({o.region for o in ann.objects}) != len(ann.objects):
        stats["skip:duplicate_region"] += 1
        return None
    if not lr_order_ok(ann.objects, order):
        stats["skip:lr_order"] += 1
        return None
    boxes, labels, codes, aps = [], [], [], []
    for o in ann.objects:
        stats[f"objects:{o.name}"] += 1
        if drop_ap_zero and o.ap_mm == 0.0:
            stats[f"drop:ap_zero:{o.name}"] += 1
            continue
        if mode == "grade":
            native = grades[o.grade]
        elif grades[o.grade] in keep:
            native = regions[o.region]
        else:
            stats[f"not_kept:{o.name}"] += 1
            continue
        x0, y0, x1, y1 = o.corners
        box = clip_box([x0, y0, x1 - x0, y1 - y0], width, height)
        if box[2] < 1 or box[3] < 1:
            stats[f"box_skip:degenerate:{o.name}"] += 1
            continue
        if box != [x0, y0, x1 - x0, y1 - y0]:
            stats["box_clipped"] += 1
        if o.ap_mm is None:
            stats["ap_unparsed"] += 1
        boxes.append(box)
        labels.append(native)
        codes.append(o.name)
        aps.append(o.ap_mm)
    if not boxes:
        stats["skip:no_stenotic_box" if mode == "region" else "skip:no_box"] += 1
        return None
    return {"labels": [], "boxes": boxes, "box_labels": labels, "box_codes": codes, "ap_diameter_mm": aps,
            "level": lv.pop(), "detection_ok": mode == "region", "count": None}


# ---- masks -----------------------------------------------------------------------------------------------------------------
def mask_fields(lm: np.ndarray, values: dict[int, str], min_area: int, stats: Counter, source: str) -> dict | None:
    """mask_labels / mask_values / class_area_px of one label map, or None when no class reaches min_area."""
    found = set(np.unique(lm).tolist())
    bad = sorted(found - {0} - set(values))
    if bad:
        raise AdapterError(f"firat: {source} holds values {bad} outside 0 and mask_values {sorted(values)}")
    present, areas = {}, {}
    for v, native in sorted(values.items()):
        area = int(np.count_nonzero(lm == v))
        if area == 0:
            stats[f"absent:{native}"] += 1
            continue
        if area < min_area:
            stats[f"drop_class:small:{native}"] += 1
            continue
        present[str(v)] = native
        areas[native] = area
    if not present:
        stats["skip:no_class_left"] += 1
        return None
    return {"labels": [], "mask_values": present, "mask_labels": sorted(present.values()), "class_area_px": areas,
            "count": None}


# ---- entry point ---------------------------------------------------------------------------------------------------------
def _patient_dirs(base: Path, patients: list[str], stats: Counter) -> None:
    if not base.is_dir():
        raise AdapterError(f"firat: {base} is missing")
    on_disk = {p.name for p in base.iterdir() if p.is_dir()}
    missing = sorted(set(patients) - on_disk)
    if missing:
        raise AdapterError(f"firat: {len(missing)} patient folders missing under {base.name}/ (e.g. {missing[:5]})")
    for d in sorted(on_disk - set(patients)):
        stats[f"skip:unlisted_folder:{d}"] += 1                 # never opened
    for f in sorted(p.name for p in base.iterdir() if not p.is_dir()):
        stats["skip:stray_file"] += 1


def _check_count(found: int, expected, what: str) -> None:
    if expected is not None and found != int(expected):
        raise AdapterError(f"firat: found {found} {what}, adapter_args expects {expected} (incomplete or changed extraction?)")


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"firat: adapter_args.mode must be one of {MODES}, not {mode!r}")
    assert_not_quarantined(ctx.raw)
    root_name = str(a.get("root") or "")
    if not root_name:
        raise AdapterError("firat: adapter_args.root is required")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    patients = patient_ids(a.get("patient_range"))
    if mode == "anatomy":
        yield from _iter_anatomy(ctx, a, root_name, patients, natives)
    else:
        yield from _iter_slices(ctx, a, mode, root_name, patients, natives)


def _iter_slices(ctx: Context, a: dict, mode: str, root_name: str, patients: list[str], natives: set[str]) -> Iterator[dict]:
    regions, grades, order, keep = label_maps(a, mode, natives)
    levels = {str(v) for v in a.get("levels") or []}
    if not levels:
        raise AdapterError("firat: adapter_args.levels is required")
    drop_ap_zero = a.get("drop_ap_zero", False)
    if not isinstance(drop_ap_zero, bool):
        raise AdapterError(f"firat: adapter_args.drop_ap_zero must be true or false, not {drop_ap_zero!r}")
    sub = str(a.get("annotations_dir") or ANNOTATIONS_DIR)
    base = ctx.raw / root_name / sub
    _patient_dirs(base, patients, ctx.stats)
    listing = []                                                 # names only: nothing is opened before the count check
    for pid in patients:
        for f in sorted((base / pid).iterdir()):
            m = SLICE_XML.match(f.name)
            if m:
                listing.append((pid, m.group("n")))
            elif not SLICE_PNG.match(f.name):
                ctx.stats["skip:stray_file"] += 1
    _check_count(len(listing), a.get("expected_annotations"), "annotation XMLs")
    for pid, n in listing:
        rel = f"{root_name}/{sub}/{pid}/IM{n}.png"
        split = ctx.official_split(rel)                          # no official split: 'train' (split_default)
        if not ctx.usable(split):
            continue
        png, xml = base / pid / f"IM{n}.png", base / pid / f"IM{n}.xml"
        if not png.is_file():
            ctx.stats["skip:image_missing"] += 1
            continue
        assert_not_quarantined(xml)
        ann = read_annotation(xml, regions, grades)
        if ann.filename != png.name:
            ctx.stats["skip:xml_filename_mismatch"] += 1
            continue
        with Image.open(png) as im:
            w, h = im.size
        if (ann.width, ann.height) != (w, h):
            ctx.stats["skip:xml_size_mismatch"] += 1
            continue
        fields = slice_fields(ann, w, h, mode, regions, grades, order, keep, levels, ctx.stats, drop_ap_zero)
        if fields is None:
            continue
        rec = ctx.record(png, rel, split, size=[w, h], patient=pid, slice=f"IM{n}", **fields)
        if rec["group"] != pid:
            raise AdapterError(f"firat: group_from gave {rec['group']!r} for {rel!r}, expected {pid!r}")
        ctx.stats[f"boxes:{mode}"] += len(fields["boxes"])
        yield rec


def _iter_anatomy(ctx: Context, a: dict, root_name: str, patients: list[str], natives: set[str]) -> Iterator[dict]:
    values = mask_value_map(a, natives)
    min_area = int(a.get("min_region_area", 32))
    sub = str(a.get("segmentation_dir") or SEGMENTATION_DIR)
    base = ctx.raw / root_name / sub
    _patient_dirs(base, patients, ctx.stats)
    listing = []
    for pid in patients:
        names = {f.name for f in (base / pid).iterdir()}
        for name in sorted(names):
            m = MASK_PNG.match(name)
            if m:
                listing.append((pid, m.group("n")))
            elif SLICE_PNG.match(name):
                if f"{name[:-4]}_M.png" not in names:
                    ctx.stats["skip:image_without_mask"] += 1
            else:
                ctx.stats["skip:stray_file"] += 1
    _check_count(len(listing), a.get("expected_masks"), "label maps")
    for pid, n in listing:
        rel = f"{root_name}/{sub}/{pid}/IM{n}.png"
        split = ctx.official_split(rel)
        if not ctx.usable(split):
            continue
        img, mpath = base / pid / f"IM{n}.png", base / pid / f"IM{n}_M.png"
        if not img.is_file():
            ctx.stats["skip:image_missing"] += 1
            continue
        assert_not_quarantined(mpath)
        with Image.open(mpath) as mi:
            if mi.mode != "L":
                raise AdapterError(f"firat: {pid}/{mpath.name} is mode {mi.mode}, expected an 8-bit L label map")
            lm = np.asarray(mi)
        with Image.open(img) as ii:
            w, h = ii.size
        if (lm.shape[1], lm.shape[0]) != (w, h):
            ctx.stats["skip:size_mismatch"] += 1
            continue
        fields = mask_fields(lm, values, min_area, ctx.stats, f"{pid}/{mpath.name}")
        if fields is None:
            continue
        rec = ctx.record(img, rel, split, mask=str(mpath), size=[w, h], patient=pid, slice=f"IM{n}", **fields)
        if rec["group"] != pid:
            raise AdapterError(f"firat: group_from gave {rec['group']!r} for {rel!r}, expected {pid!r}")
        yield rec
