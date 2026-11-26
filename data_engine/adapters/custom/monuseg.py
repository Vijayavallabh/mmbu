"""MoNuSeg 2018 adapter (registry entry monuseg_nuclei, download_group monuseg).

Layout (verified 2026-11-26 on the files fetched by data_engine.download; the gdrive fetcher does not extract archives,
so members are read in place): <raw>/_fetch/gdrive/MoNuSeg 2018 Training Data.zip (125,778,974 bytes, Drive file
1ZgqFJomqQGNnsx7w7QBzQQMVA16lbVCA, the Data page's 'MoNuSeg 2018 Training data') and 'Training Patient Organ
information.pdf' (65,894 bytes). The zip holds 'MoNuSeg 2018 Training Data/{Tissue Images/<slide>.tif, Annotations/<slide>.xml}'
for 37 slides (one 1000 x 1000 RGB TIFF crop per TCGA patient), a .DS_Store and __MACOSX/ AppleDouble entries (never read).
check_listing() verifies this from the member NAMES before any member is opened and refuses any other archive (a name
mentioning test material, a member outside these folders, an unpaired tif/xml, other counts than adapter_args.archive_check).
The official test release is a separate Drive file that is never fetched.

Documented vs undocumented images: the organ PDF ('MoNuSeg 2018 Patient Organ information') lists exactly the 30 training
slides of the Data page and of Kumar et al. 2020 Table II (6 breast, 6 'liver', 6 kidney, 6 prostate, 2 bladder, 2 colon,
2 stomach); adapter_args.organ_info holds its rows (organ, disease type). The zip also holds 7 slides the PDF, the Data page
and the paper do not mention (TCGA-BC-A217, -F9-A8NY, -FG-A87N, -MH-A561, -UZ-A9PJ, -UZ-A9PN, -XS-A8TJ: TIFFs of 2019-07-18
instead of 2019-07-13, uncompressed, annotation layers without attributes). Their split is adapter_args.undocumented_split
(default 'val', which split.use does not include, so they are skipped unread until a ruling says otherwise).

Test patients: slides of patients on the shared TCGA test-patient list (adapter_args.test_patients =
data_engine/fetch_lists/tcga_test_patients.json, patients U extra_patients, sha256-pinned by test_patients_sha256; the
contract of tcga_common.excluded_patients, implemented by monusac2020.load_test_patients) are skipped by name before any
member is opened. On this release that is 6 slides: TCGA-A7-A13E, TCGA-A7-A13F, TCGA-CH-5767, TCGA-DK-A2I6, TCGA-RD-A8N9
(documented) and TCGA-F9-A8NY (undocumented; also a MoNuSAC 2020 test slide).

Annotations (Aperio ImageScope XML): every <Region> of every <Annotation> layer is one nucleus outline (Type 0 freehand,
float vertices in the 1000 x 1000 pixel grid). The layers carry ImageScope's default attribute 'Description' (documented
slides) or none (undocumented slides); any other attribute name raises. Empty layers are skipped (TCGA-HE-7129 has one).
NegativeROA="1" regions (1 in the documented slides read, 20 in TCGA-XS-A8TJ) lie inside no other region: ordinary outlines,
kept (stat negative_roa_regions), as in monusac2020. Polygons are rasterised and filtered by monusac2020.prepare_nuclei
(dropped: < 3 vertices (5 two-vertex regions), < min_area px, pen strokes thinner than min_width px, no pixel inside the
image, same-label double outlines overlapping by >= dup_frac). Vertices up to 3 px outside the image are kept (clipped).

Records (official split 'train'; window crops written once as JPEG q<jpeg_quality> 4:4:4 to
<raw>/_derived/crops_q<q>/<slide>_<x>_<y>_<w>_<h>.jpg):
  mask   one record per window of an even grid (monusac2020.grid_windows, mask_tile 512 -> 2 x 2 windows of 500 px); label
         map (<raw>/_derived/labelmaps_ma<min_area>/...png, rewritten every run) 1 = nucleus in XML order, 255 = ignore for a
         nucleus with < min_area px inside the window (monusac2020.label_map). grounded_mask only.
  count  windows chosen by monusac2020.select_windows (count_windows: sizes, stride, in_frac, out_frac, max_count = K = 10,
         max_per_image, max_iou, margin, max_tries): every nucleus is >= in_frac inside (counted; box = its pixel extent in
         the window) or <= out_frac inside (ignored). Kumar et al. 2020: 'Both epithelial and stromal nuclei were manually
         annotated', but overlays show missed nuclei (dark spindle-shaped stromal nuclei, some pale or out-of-focus ones), so
         candidate windows holding >= window_frac of the box of an unannotated dark blob (unannotated_blobs(): hematoxylin
         optical density at or above the pct-th percentile of the slide's annotated nucleus pixels, >= min_frac x the median
         nucleus area, < max_cover inside the dilated annotations) are removed before the choice (stats unannotated_blobs,
         count_candidates_blocked). Faint nuclei are not found, so counts can still be low by one or two in some windows.
         Eligible for detection and counting.
Group = TCGA patient barcode (one slide per patient). The train/holdout side is core's group hash under holdout_namespace
'tcga' (holdout_frac 0.08), as tcga_ut, bcss, nucls and monusac2020_*: 31 of the 37 patients also have TCGA-UT patches.
Per record: organ and disease_type (organ PDF; the PDF's 'Liver' rows TCGA-18-5592, -21-5784, -21-5786, -38-6178, -49-4488,
-50-5931 give lung carcinoma as the disease type and come from TCGA lung tissue source sites), mpp (XML MicronsPerPixel:
0.2468-0.2527, 0.5005 for the three TCGA-HE slides, absent for three TS slides).
"""
from __future__ import annotations

import io
import os
import random
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path, PurePosixPath
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.monusac2020 import (IGNORE, box_in_window, candidate_windows, grid_windows,
                                                     label_map, load_test_patients, prepare_nuclei, select_windows)

LIST_DIR = Path(__file__).resolve().parents[2] / "fetch_lists"
ARCHIVE = "_fetch/gdrive/MoNuSeg 2018 Training Data.zip"
ROOT = "MoNuSeg 2018 Training Data"
SLIDE_RE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-\d{2}[A-Z]-\d{2}-[A-Z]{2}[A-Z0-9]")   # ...-01Z-00-DX1, -01A-02-TSB
BARCODE_RE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}")
TEST_NAME_RE = re.compile(r"test", re.I)
FOLDERS = {"Tissue Images": ".tif", "Annotations": ".xml"}
COUNT_DEFAULTS = {"sizes": [128, 160, 192, 256, 384], "stride": 16, "in_frac": 0.7, "out_frac": 0.2, "max_count": 10,
                  "max_per_image": 8, "max_iou": 0.3, "margin": 6, "max_tries": 400}
Window = tuple[int, int, int, int]


def check_listing(names: list[str], root: str = ROOT, expect: dict | None = None) -> list[str]:
    """Slide stems of the documented training layout, from member names alone (no member is opened)."""
    found: dict[str, set[str]] = {}
    for name in names:
        if TEST_NAME_RE.search(name):
            raise AdapterError(f"archive member {name!r} names test material; refusing to read the archive")
        parts = PurePosixPath(name).parts
        if parts and parts[0] == "__MACOSX":
            continue                                        # AppleDouble resource forks, never read
        if not parts or parts[0] != root:
            raise AdapterError(f"archive member {name!r} is outside {root}/")
        if name.endswith("/") and (len(parts) == 1 or (len(parts) == 2 and parts[1] in FOLDERS)):
            continue
        if len(parts) == 2 and parts[1] == ".DS_Store":
            continue
        stem, ext = PurePosixPath(name).stem, PurePosixPath(name).suffix.lower()
        if len(parts) != 3 or parts[1] not in FOLDERS or ext != FOLDERS[parts[1]] or not SLIDE_RE.fullmatch(stem):
            raise AdapterError(f"unexpected archive member {name!r}")
        found.setdefault(stem, set()).add(ext)
    broken = sorted(s for s, e in found.items() if e != {".tif", ".xml"})
    if broken:
        raise AdapterError(f"unpaired tif/xml in the archive: {broken[:5]}")
    counts = {"images": len(found)}
    for key, want in (expect or {}).items():
        if counts.get(key) != want:
            raise AdapterError(f"archive {key} = {counts.get(key)}, expected {want}: not the documented training release")
    return sorted(found)


def parse_regions(xml: bytes, stats=None, label: str = "nucleus") -> tuple[list[tuple[str, np.ndarray, bool]], str | None]:
    """([(label, vertices N x 2 (x, y), NegativeROA)] for every Region of every layer, MicronsPerPixel or None)."""
    root = ET.fromstring(xml)
    if root.tag != "Annotations":
        raise AdapterError(f"unexpected XML root <{root.tag}>")
    out = []
    for ann in root.findall("Annotation"):
        names = [a.get("Name") for a in ann.findall("Attributes/Attribute")]
        if any(n != "Description" for n in names):
            raise AdapterError(f"<Annotation Id={ann.get('Id')}> carries attributes {names}; MoNuSeg layers have only "
                               "'Description' or none (every region is a nucleus)")
        regions = ann.findall("Regions/Region")
        if not regions:
            if stats is not None:
                stats["empty_annotation_layer"] += 1
            continue
        for reg in regions:
            pts = np.array([(float(v.get("X")), float(v.get("Y"))) for v in reg.findall("Vertices/Vertex")],
                           float).reshape(-1, 2)
            out.append((label, pts, reg.get("NegativeROA") == "1"))
    return out, root.get("MicronsPerPixel")


def _test_patients(ctx: Context) -> frozenset[str]:
    name, want = ctx.args.get("test_patients"), ctx.args.get("test_patients_sha256")
    if not name or not want:
        raise AdapterError("adapter_args.test_patients and test_patients_sha256 are required (shared TCGA test-patient list)")
    path = LIST_DIR / name
    if Path(name).name != name or not path.is_file():
        raise AdapterError(f"{path} is missing or not a file name in data_engine/fetch_lists/")
    digest, pats = load_test_patients(path.read_bytes())
    if digest != want:
        raise AdapterError(f"{path.name}: sha256 {digest} != adapter_args.test_patients_sha256 {want}; the list changed: "
                           "update test_patients_sha256 in monuseg_nuclei.yaml and rebuild its compact cache")
    return pats


# Ruifrok & Johnston (2001) H&E-DAB stain vectors (rows: hematoxylin, eosin, DAB optical-density directions)
_RGB_FROM_HED = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
_HED_FROM_RGB = np.linalg.inv(_RGB_FROM_HED / np.linalg.norm(_RGB_FROM_HED, axis=1, keepdims=True))


def unannotated_blobs(rgb: np.ndarray, nuclei: list, pct: float = 30.0, min_frac: float = 0.5,
                      max_cover: float = 0.1) -> list[tuple[int, int, int, int]]:
    """[x0, y0, x1, y1) boxes of dark nucleus-like blobs that no annotated outline covers: pixels whose hematoxylin optical
    density reaches the pct-th percentile of the annotated nucleus pixels of the same slide (opened twice), components of
    at least min_frac x the median annotated nucleus area, less than max_cover of them inside the annotations dilated by
    2 px. Faint or out-of-focus nuclei are not found; this catches the conspicuous misses (e.g. dark stromal nuclei)."""
    h, w = rgb.shape[:2]
    ann = np.zeros((h, w), bool)
    for n in nuclei:
        x0, y0, x1, y1 = max(n.x0, 0), max(n.y0, 0), min(n.x1, w), min(n.y1, h)
        if x1 > x0 and y1 > y0:
            ann[y0:y1, x0:x1] |= n.mask[y0 - n.y0:y1 - n.y0, x0 - n.x0:x1 - n.x0]
    if not ann.any():
        return []
    od = -np.log(np.clip(rgb.astype(np.float64), 1, 255) / 255.0)
    hem = (od.reshape(-1, 3) @ _HED_FROM_RGB[:, 0]).reshape(h, w)
    lab, k = ndimage.label(ndimage.binary_opening(hem >= np.percentile(hem[ann], pct), iterations=2))
    if not k:
        return []
    sizes = np.bincount(lab.ravel(), minlength=k + 1)
    cover = np.bincount(lab.ravel(), weights=ndimage.binary_dilation(ann, iterations=2).ravel(), minlength=k + 1)
    min_px = min_frac * float(np.median([n.area for n in nuclei]))
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is not None and sizes[i] >= min_px and cover[i] < max_cover * sizes[i]:
            out.append((sl[1].start, sl[0].start, sl[1].stop, sl[0].stop))
    return out


def free_of(windows: list[Window], blobs: list[tuple[int, int, int, int]], frac: float = 0.25) -> list[Window]:
    """The windows that hold less than `frac` of every blob's box."""
    keep = []
    for win in windows:
        x, y, w, h = win
        if not any((min(b[2], x + w) - max(b[0], x)) > 0 and (min(b[3], y + h) - max(b[1], y)) > 0 and
                   (min(b[2], x + w) - max(b[0], x)) * (min(b[3], y + h) - max(b[1], y)) >= frac * (b[2] - b[0]) * (b[3] - b[1])
                   for b in blobs):
            keep.append(win)
    return keep


def _save_atomic(img: Image.Image, path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    img.save(tmp, **kw)
    os.replace(tmp, path)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    label = a.get("label", "nucleus")
    if {lab["native"] for lab in ctx.entry["labels"]} != {label}:
        raise AdapterError(f"monuseg: adapter_args.label {label!r} must be the entry's only native")
    if a.get("holdout_namespace") != "tcga":
        raise AdapterError("monuseg: holdout_namespace must be 'tcga' (patients shared with tcga_ut, bcss, nucls, monusac2020)")
    archive = ctx.raw / a.get("archive", ARCHIVE)
    if not archive.is_file():
        raise AdapterError(f"{archive} is missing; run `uv run python -m data_engine.download {ctx.entry['id']}`")
    root = a.get("root", ROOT)
    organ_info = {str(k): v for k, v in (a.get("organ_info") or {}).items()}
    undocumented = a.get("undocumented_split", "val")
    test_patients = _test_patients(ctx)
    ns = Context({"id": a["holdout_namespace"]}, ctx.raw, ctx.work, a)
    with zipfile.ZipFile(archive) as z:
        stems = check_listing(z.namelist(), root, a.get("archive_check"))
        missing = sorted(set(organ_info) - set(stems))
        if missing:
            raise AdapterError(f"organ_info slides missing from the archive: {missing}")
        for stem in stems:
            barcode = BARCODE_RE.match(stem).group(0)
            if barcode in test_patients:                     # decided from the name; no member of the slide is opened
                ctx.stats[f"skip:tcga_test_patient:{barcode}"] += 1
                continue
            split = "train" if stem in organ_info else undocumented
            if stem not in organ_info:
                ctx.stats["undocumented_slides"] += 1
            if not ctx.usable(split):
                continue
            for rec in _slide_records(ctx, z, root, stem, split, label, organ_info.get(stem)):
                rec["split"] = ns.assign(rec["group"])
                yield rec


def _slide_records(ctx: Context, z: zipfile.ZipFile, root: str, stem: str, split: str, label: str,
                   organ: list | None) -> Iterator[dict]:
    a = ctx.args
    min_area = int(a.get("min_area", 16))
    cw = {**COUNT_DEFAULTS, **(a.get("count_windows") or {})}
    quality = int(a.get("jpeg_quality", 95))
    regions, mpp = parse_regions(z.read(f"{root}/Annotations/{stem}.xml"), ctx.stats, label)
    tif = z.read(f"{root}/Tissue Images/{stem}.tif")
    with Image.open(io.BytesIO(tif)) as im:
        width, height = im.size
    ctx.stats["negative_roa_regions_read"] += sum(1 for _, _, neg in regions if neg)
    nuclei = prepare_nuclei(regions, width, height, min_area, float(a.get("dup_frac", 0.8)), ctx.stats,
                            float(a.get("min_width", 1.5)))
    ctx.stats["slides"] += 1
    ctx.stats["nuclei"] += len(nuclei)
    pixels: list[np.ndarray] = []

    def crop(win: Window) -> Path:
        x, y, w, h = win
        path = ctx.raw / "_derived" / f"crops_q{quality}" / f"{stem}_{x}_{y}_{w}_{h}.jpg"
        if not path.exists():
            if not pixels:
                with Image.open(io.BytesIO(tif)) as im:
                    pixels.append(np.asarray(im.convert("RGB")))
            _save_atomic(Image.fromarray(pixels[0][y:y + h, x:x + w]), path, quality=quality, subsampling=0)
        return path

    rel = f"{root}/Tissue Images/{stem}.tif"
    common = {"source_image": rel, "organ": (organ or [None, None])[0], "disease_type": (organ or [None, None])[1],
              "mpp": float(mpp) if mpp else None, "sub_image_size": [width, height]}
    values = {label: 1}
    for win in grid_windows(width, height, int(a.get("mask_tile", 512))):
        lm = label_map(nuclei, win, values, min_area)
        if not (lm == 1).any():
            ctx.stats["skip:mask_window_without_nuclei"] += 1
            continue
        x, y, w, h = win
        mpath = ctx.raw / "_derived" / f"labelmaps_ma{min_area}" / f"{stem}_{x}_{y}_{w}_{h}.png"
        _save_atomic(Image.fromarray(lm), mpath)
        ctx.stats["records:mask"] += 1
        ctx.stats["mask_ignore_px"] += int((lm == IGNORE).sum())
        yield ctx.record(crop(win), f"{rel}#mask@{x},{y},{w},{h}", split, labels=[label], mask=str(mpath),
                         mask_values={"1": label}, mask_labels=[label], size=[w, h], window=list(win),
                         record_kind="mask", group_override=stem[:12], **common)
    cands = candidate_windows(width, height, [int(s) for s in cw["sizes"]], int(cw["stride"]))
    ub = a.get("unannotated_blobs") or {}
    if ub.get("enabled", True):
        if not pixels:
            with Image.open(io.BytesIO(tif)) as im:
                pixels.append(np.asarray(im.convert("RGB")))
        blobs = unannotated_blobs(pixels[0], nuclei, float(ub.get("pct", 30)), float(ub.get("min_frac", 0.5)),
                                  float(ub.get("max_cover", 0.1)))
        kept = free_of(cands, blobs, float(ub.get("window_frac", 0.25)))
        ctx.stats["unannotated_blobs"] += len(blobs)
        ctx.stats["count_candidates_blocked"] += len(cands) - len(kept)
        cands = kept
    rng = random.Random(f"{rel}|{label}")
    for win, counted in select_windows(nuclei, cands, rng, float(cw["in_frac"]), float(cw["out_frac"]),
                                       int(cw["max_count"]), int(cw["max_per_image"]), float(cw["max_iou"]),
                                       int(cw["margin"]), int(cw["max_tries"])):
        x, y, w, h = win
        boxes = [box_in_window(nuclei[i], win) for i in counted]
        ctx.stats["records:count"] += 1
        yield ctx.record(crop(win), f"{rel}#{label}@{x},{y},{w},{h}", split, labels=[label], boxes=boxes,
                         box_labels=[label] * len(boxes), count=len(boxes), count_label=label, size=[w, h],
                         window=list(win), record_kind="count", group_override=stem[:12], **common)
