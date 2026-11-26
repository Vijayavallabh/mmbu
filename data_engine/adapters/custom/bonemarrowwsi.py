"""BoneMarrowWSI-PediatricLeukemia (BMDeep) adapters: one module for bonemarrowwsi_cell_type (adapter_args.mode
'cell_type') and bonemarrowwsi_leukemia_type (mode 'leukemia_type'), download_group bonemarrowwsi.

Layout (fetched 2026-11-26 by data_engine.download with fetch_config bonemarrowwsi: the three metadata refs, then the
two 'idc' refs through fetchers.idc_fetch; only OFFICIAL-TRAIN patients' series were ever requested):
  /home/prachh/work/mmbu/raw/bonemarrowwsi/
    _downloads/idc_index_25.0.5.parquet, sm_instance_index_25.0.5.parquet, bonemarrowwsi_pediatricleukemia-idc_v25-aws.s5cmd
    _fetch/idc/series.json            the fetched annotation series (PatientID, SeriesDescription, crdc uuid, key, bytes,
                                      path below _fetch/idc)
    _fetch/idc/<PatientID>/<crdc_series_uuid>/<crdc_instance_uuid>.dcm
                                      DICOM Microscopy Bulk Simple Annotations (one instance per series): 'Monolayer regions
                                      of interest for cell classification' (every train patient: one group
                                      'region_of_interest', RECTANGLE, measurement 'Image Region' = ROI id) and 'Consensus:
                                      cell bounding boxes with cell type labels' (71 train patients: one group per label,
                                      RECTANGLE, measurements 'single cell identifier' and, for boxes inside a ROI,
                                      'Referenced Region of Interest Identifier'; a second group of the same label holds the
                                      boxes outside every ROI, without that measurement). Coordinates are (column, row) in
                                      the level-0 total pixel matrix of the referenced image (corner convention: a box
                                      [x0, x1) x [y0, y1)).
    _fetch/idc/frame_plan.json        level-0 windows per train patient (plan_windows: ROI rectangles + cell crop windows)
    _fetch/idc/<PatientID>/level0/instance.json + frames/<k>.jpg
                                      the level-0 SM instance's header fields and the JPEG frames (TILED_FULL, row-major
                                      frame k at column (k % ntx) * Columns, row (k // ntx) * Rows) that intersect the plan's
                                      windows, read by HTTP range requests (fetchers.idc_fetch_frames; byte ranges recorded)
    _derived/                         records' images (written once): crops/<PID>/<PID>_cell<id>.jpg, tiles/<PID>/
                                      <PID>_roi<id>_q<k>.jpg, rois/<PID>/<PID>_roi<id>_<mpp>.jpg (JPEG q95, 4:4:4)

Split: the official patient split of the preprint's Supplemental Table 3 (adapter_args train_patients / val_patients /
test_patients, identical in both entries); the split of a patient is decided from the PatientID alone before any of its
files is opened. Validation and test patients were never fetched; any file of such a patient on disk raises. Group =
PatientID (one slide per patient); core's group hash keyed by the download group holds out the same patients in both
entries.

Mode 'cell_type' (patients with a Consensus series; ROI geometry from the ROI series):
  crops: one ungrounded record per consensus box (inside or outside a ROI) whose label is a registry native outside
    no_item_labels: a square window centred on the box, side max(crops.min_size, ceil(crops.scale x longer box side))
    level-0 px, shifted inward at the slide border, resized to crops.out_size when larger. Labels in ignore_labels
    ('no_consensus_found') are skipped and counted; any other label outside the natives raises.
  tiles: the four 1024 px quadrants of each ROI (tiles.size; a ROI of another size gets a centred grid of
    max(1, side // 1024) tiles per axis, wholly inside the ROI). Per tile and class one record (relpath
    '<PID>/roi<id>_q<k>#<label>') with the boxes of that class whose centre lies in the tile, clipped, kept when at least
    min_inside (0.75) of the box area lies inside the tile; labels [] (crops carry the ungrounded task). detection_ok
    and count (detection_rule) only when the tile is fully labelled (every box, of any group, whose centre lies in the
    tile has a label other than an ignore label), the class is outside non_exhaustive_labels and no_item_labels, no
    box of the class reaching into the tile was left out (< min_inside inside), and 1..max_boxes boxes remain.
    no_item_labels never become a record (they still count as labelled for completeness).
Mode 'leukemia_type': one ungrounded record per ROI of every train patient: the whole ROI rendered with its longer side
  at roi_image.max_side (2048 -> 1024 px, 0.222 um/px), label = train_leukemia_type[PatientID] (a train patient missing
  from the table raises). diagnosis_check: the level-0 header's AdmittingDiagnosesDescription must map to the same type
  through adapter_args.diagnosis_terms (exact NCIt strings); a disagreement drops the patient (counted), an empty or
  unmapped description is counted and kept.
Both modes: the annotation instances must reference the level-0 instance (ReferencedSOPInstanceUID = its SOP Instance
UID), else the patient is skipped and counted. A window with a missing frame is skipped and counted.

CLI:
  uv run python -m data_engine.adapters.custom.bonemarrowwsi plan    # writes _fetch/idc/frame_plan.json from the
                                                                     # annotation objects (train patients only)
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

RAW = Path("/home/prachh/work/mmbu/raw/bonemarrowwsi")
GROUP = "bonemarrowwsi"
FETCH = "_fetch/idc"
ANN_SOP_CLASS = "1.2.840.10008.5.1.4.1.1.91.1"
MODES = ("cell_type", "leukemia_type")


# ---- splits ------------------------------------------------------------------------------------------------------------
def split_lists(args: dict) -> dict[str, set[str]]:
    lists = {k: set(args.get(f"{k}_patients") or ()) for k in ("train", "val", "test")}
    if not lists["train"] or lists["train"] & (lists["val"] | lists["test"]) or lists["val"] & lists["test"]:
        raise AdapterError("train_patients / val_patients / test_patients must be non-empty and disjoint")
    return lists


def patient_split(pid: str, lists: dict[str, set[str]]) -> str:
    for k in ("train", "val", "test"):
        if pid in lists[k]:
            return k
    return "unknown"


# ---- annotation objects ------------------------------------------------------------------------------------------------
def _floats(item, kw: str):
    return np.frombuffer(getattr(item, kw), "<f4" if kw == "FloatingPointValues" else "<f8")


def read_ann(path: Path) -> dict:
    """{"referenced": [SOP Instance UIDs], "groups": [{"label", "boxes" (n x 4: x0, y0, x1, y1), "measurements" {name:
    values}}]} of a Bulk Simple Annotations instance with RECTANGLE groups in 2D image coordinates (else AdapterError)."""
    import pydicom
    ds = pydicom.dcmread(path)
    if str(ds.SOPClassUID) != ANN_SOP_CLASS or str(ds.get("AnnotationCoordinateType", "")) != "2D":
        raise AdapterError(f"{path.name}: not a 2D Microscopy Bulk Simple Annotations instance")
    refs = [str(i.ReferencedSOPInstanceUID) for s in ds.get("ReferencedSeriesSequence", [])
            for i in s.get("ReferencedInstanceSequence", [])]
    groups = []
    for g in ds.AnnotationGroupSequence:
        if str(g.GraphicType) != "RECTANGLE" or "LongPrimitivePointIndexList" in g:
            raise AdapterError(f"{path.name}: group {g.AnnotationGroupLabel!r} is {g.GraphicType}, not fixed RECTANGLEs")
        n = int(g.NumberOfAnnotations)
        if "PointCoordinatesData" in g:
            pts = np.frombuffer(g.PointCoordinatesData, "<f4")
        else:
            pts = np.frombuffer(g.DoublePointCoordinatesData, "<f8")
        pts = pts.astype(np.float64).reshape(n, 4, 2)
        boxes = np.concatenate([pts.min(axis=1), pts.max(axis=1)], axis=1)
        meas = {}
        for m in g.get("MeasurementsSequence", []):
            v = m.MeasurementValuesSequence[0]
            vals = _floats(v, "FloatingPointValues")
            if "AnnotationIndexList" in v or len(vals) != n:
                raise AdapterError(f"{path.name}: sparse measurement {m.ConceptNameCodeSequence[0].CodeMeaning!r}")
            meas[str(m.ConceptNameCodeSequence[0].CodeMeaning)] = vals.astype(np.float64)
        groups.append({"label": str(g.AnnotationGroupLabel), "boxes": boxes, "measurements": meas})
    return {"referenced": refs, "groups": groups}


def read_rois(path: Path) -> tuple[list[dict], list[str]]:
    """([{"id", "box"}], referenced UIDs) of a 'Monolayer regions of interest' instance."""
    ann = read_ann(path)
    out = []
    for g in ann["groups"]:
        if g["label"] != "region_of_interest" or "Image Region" not in g["measurements"]:
            raise AdapterError(f"{path.name}: unexpected ROI group {g['label']!r}")
        for box, rid in zip(g["boxes"], g["measurements"]["Image Region"]):
            out.append({"id": int(rid), "box": tuple(int(round(v)) for v in box)})
    if len({r["id"] for r in out}) != len(out):
        raise AdapterError(f"{path.name}: repeated ROI ids")
    return out, ann["referenced"]


def read_cells(path: Path) -> tuple[list[dict], list[str]]:
    """([{"label", "box" (x0, y0, x1, y1), "cell", "roi" (id or None)}], referenced UIDs) of a Consensus instance."""
    ann = read_ann(path)
    out = []
    for g in ann["groups"]:
        cid = g["measurements"].get("single cell identifier")
        if cid is None:
            raise AdapterError(f"{path.name}: group {g['label']!r} has no cell identifiers")
        rid = g["measurements"].get("Referenced Region of Interest Identifier")
        for j, box in enumerate(g["boxes"]):
            out.append({"label": g["label"], "box": tuple(float(v) for v in box), "cell": int(cid[j]),
                        "roi": None if rid is None else int(rid[j])})
    if len({c["cell"] for c in out}) != len(out):
        raise AdapterError(f"{path.name}: repeated cell identifiers")
    return out, ann["referenced"]


def load_series(raw: Path) -> dict[str, dict[str, Path]]:
    """{PatientID: {SeriesDescription: path}} from _fetch/idc/series.json."""
    side = raw / FETCH / "series.json"
    if not side.exists():
        raise AdapterError(f"{side} missing: run data_engine.download for the group first")
    out: dict[str, dict[str, Path]] = {}
    for s in json.loads(side.read_text())["series"]:
        if s["SeriesDescription"] in out.setdefault(s["PatientID"], {}):
            raise AdapterError(f"patient {s['PatientID']}: two series {s['SeriesDescription']!r}")
        out[s["PatientID"]][s["SeriesDescription"]] = raw / FETCH / s["path"]
    return out


# ---- geometry ----------------------------------------------------------------------------------------------------------
def crop_window(box, crops: dict, width: int, height: int) -> tuple[int, int, int, int]:
    """Square level-0 window centred on the box, side max(min_size, ceil(scale x longer side)), shifted inward at the
    slide border (half-open)."""
    x0, y0, x1, y1 = box
    s = max(int(crops["min_size"]), int(math.ceil(float(crops["scale"]) * max(x1 - x0, y1 - y0))))
    s = min(s, width, height)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    wx = int(min(max(0, round(cx - s / 2)), width - s))
    wy = int(min(max(0, round(cy - s / 2)), height - s))
    return wx, wy, wx + s, wy + s


def roi_tiles(box, size: int) -> list[tuple[int, int, int, int]]:
    """The tiles of a ROI: a centred grid of max(1, side // size) tiles of `size` px per axis, wholly inside the ROI
    (2 x 2 quadrants for the 2048 px ROIs); a ROI smaller than one tile on an axis gives no tile."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w < size or h < size:
        return []
    nx, ny = w // size, h // size
    ox, oy = x0 + (w - nx * size) // 2, y0 + (h - ny * size) // 2
    return [(ox + i * size, oy + j * size, ox + (i + 1) * size, oy + (j + 1) * size) for j in range(ny) for i in range(nx)]


def inside_fraction(box, tile) -> float:
    x0, y0, x1, y1 = box
    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if area <= 0:
        return 0.0
    ix = max(0.0, min(x1, tile[2]) - max(x0, tile[0]))
    iy = max(0.0, min(y1, tile[3]) - max(y0, tile[1]))
    return ix * iy / area


def _centre_in(box, tile) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return tile[0] <= cx < tile[2] and tile[1] <= cy < tile[3]


def crop_labels(args: dict, natives: set[str]) -> set[str]:
    """Labels that yield crop / box records: registry natives outside no_item_labels."""
    return natives - set(args.get("no_item_labels") or {})


def is_cell_roi(roi: dict, roi_size: int) -> bool:
    """A cell-classification ROI is a square of exactly roi_size px; any other ROI is a monolayer region."""
    x0, y0, x1, y1 = roi["box"]
    return (x1 - x0, y1 - y0) == (roi_size, roi_size)


def region_windows(pid: str, roi: dict, size: int, per_region: int) -> list[tuple[int, int, int, int]]:
    """Up to per_region windows of size px from the centred grid of whole windows inside a monolayer region, drawn by
    random.Random seeded with (download group, patient, ROI id); in grid order."""
    import random
    grid = roi_tiles(roi["box"], size)
    if len(grid) <= per_region:
        return grid
    pick = sorted(random.Random(f"{GROUP}::{pid}::{roi['id']}").sample(range(len(grid)), per_region))
    return [grid[i] for i in pick]


def roi_windows(pid: str, rois: list[dict], args: dict) -> list[tuple[dict, tuple[int, int, int, int], str]]:
    """(ROI, level-0 window, kind) of the ROI images: every cell-classification ROI whole ('roi'), and region_windows of
    each monolayer region ('region')."""
    rcfg = args.get("region_windows") or {}
    roi_size = int((args.get("tiles") or {}).get("roi_size", 2048))
    out = []
    for r in rois:
        if is_cell_roi(r, roi_size):
            out.append((r, tuple(r["box"]), "roi"))
        else:
            out += [(r, w, "region") for w in region_windows(pid, r, int(rcfg.get("size", roi_size)),
                                                             int(rcfg.get("per_region", 2)))]
    return out


def plan_windows(pid: str, rois: list[dict], cells: list[dict] | None, cell_args: dict, leuk_args: dict,
                 natives: set[str], width: int, height: int) -> list[list[int]]:
    """Level-0 windows a patient's records read: the cell-classification ROIs (tiles of cell_type), the ROI images of
    leukemia_type (roi_windows), and the crop window of every consensus box with a crop label (cell_type)."""
    roi_size = int((cell_args.get("tiles") or {}).get("roi_size", 2048))
    wins = {tuple(r["box"]) for r in rois if is_cell_roi(r, roi_size)}
    wins |= {w for _, w, _ in roi_windows(pid, rois, leuk_args)}
    keep = crop_labels(cell_args, natives)
    for c in cells or []:
        if c["label"] in keep and not too_large(c["box"], cell_args["crops"]):
            wins.add(crop_window(c["box"], cell_args["crops"], width, height))
    return [list(w) for w in sorted(wins)]


def too_large(box, crops: dict) -> bool:
    """A box whose longer side exceeds crops.max_box_side gets no crop (bone marrow spicules of up to 3.8 mm)."""
    lim = crops.get("max_box_side")
    return lim is not None and max(box[2] - box[0], box[3] - box[1]) > float(lim)


# ---- level-0 frames ----------------------------------------------------------------------------------------------------
class Level0:
    """The fetched frames of one level-0 instance (instance.json + frames/<k>.jpg)."""

    def __init__(self, inst_dir: Path, cache: int = 64):
        self.dir = inst_dir
        self.meta = json.loads((inst_dir / "instance.json").read_text())
        m = self.meta
        self.cols, self.rows = int(m["Columns"]), int(m["Rows"])
        self.width, self.height = int(m["TotalPixelMatrixColumns"]), int(m["TotalPixelMatrixRows"])
        self.ntx = -(-self.width // self.cols)
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._max = cache

    @property
    def mpp(self) -> float | None:
        ps = self.meta.get("PixelSpacing_mm")
        return round(float(ps[1]) * 1000, 4) if ps else None          # PixelSpacing = (row, column) spacing in mm

    def frame(self, k: int) -> np.ndarray:
        if k in self._cache:
            self._cache.move_to_end(k)
            return self._cache[k]
        p = self.dir / "frames" / f"{k}.jpg"
        if not p.exists():
            raise FileNotFoundError(p)
        with Image.open(p) as im:
            a = np.asarray(im.convert("RGB"))
        if a.shape[:2] != (self.rows, self.cols):
            raise AdapterError(f"{p}: frame of {a.shape[1]} x {a.shape[0]} px, expected {self.cols} x {self.rows}")
        self._cache[k] = a
        if len(self._cache) > self._max:
            self._cache.popitem(last=False)
        return a

    def region(self, win) -> np.ndarray:
        """RGB pixels of the level-0 window (x0, y0, x1, y1), white outside the total pixel matrix."""
        x0, y0, x1, y1 = (int(v) for v in win)
        out = np.full((y1 - y0, x1 - x0, 3), 255, np.uint8)
        for ty in range(max(0, y0) // self.rows, (min(y1, self.height) - 1) // self.rows + 1):
            for tx in range(max(0, x0) // self.cols, (min(x1, self.width) - 1) // self.cols + 1):
                f = self.frame(ty * self.ntx + tx)
                fx0, fy0 = tx * self.cols, ty * self.rows
                ax0, ay0 = max(x0, fx0), max(y0, fy0)
                ax1, ay1 = min(x1, fx0 + self.cols, self.width), min(y1, fy0 + self.rows, self.height)
                if ax1 > ax0 and ay1 > ay0:
                    out[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = f[ay0 - fy0:ay1 - fy0, ax0 - fx0:ax1 - fx0]
        return out


def glass_fraction(rgb: np.ndarray) -> float:
    """Fraction of bright, unsaturated (empty glass) pixels: all channels >= 220 and max - min <= 18."""
    a = rgb.astype(np.int16)
    return float(((a.min(axis=2) >= 220) & (a.max(axis=2) - a.min(axis=2) <= 18)).mean())


def save_once(img: Image.Image, path: Path, quality: int) -> bool:
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.jpg")
    img.save(tmp, format="JPEG", quality=quality, subsampling=0)
    os.replace(tmp, path)
    return True


# ---- adapter -----------------------------------------------------------------------------------------------------------
def _patients(ctx: Context) -> Iterator[tuple[str, str, dict[str, Path]]]:
    """(PatientID, official split, its series) for the usable patients; the split is decided from the PatientID before
    any file of the patient is opened. A validation, test or unlisted patient's file on disk raises (never fetched)."""
    lists = split_lists(ctx.args)
    series = load_series(ctx.raw)
    for pid in sorted(series):
        split = patient_split(pid, lists)
        if split != "train":
            raise AdapterError(f"patient {pid} ({split}) has fetched files: only official-train patients may be fetched")
        if not ctx.usable(split):
            continue
        yield pid, split, series[pid]


def _check_reference(ctx: Context, pid: str, refs: list[str], level0: Level0) -> bool:
    if refs != [level0.meta.get("SOPInstanceUID")]:
        ctx.stats["skip_patient:annotation_references_another_instance"] += 1
        return False
    return True


def iter_records(ctx: Context) -> Iterator[dict]:
    assert_not_quarantined(ctx.raw)
    mode = ctx.args.get("mode")
    if mode not in MODES:
        raise AdapterError(f"unknown mode {mode!r} (one of {MODES})")
    yield from (_iter_cell_type if mode == "cell_type" else _iter_leukemia)(ctx)


def _level0(ctx: Context, pid: str) -> Level0 | None:
    d = ctx.raw / FETCH / pid / "level0"
    if not (d / "instance.json").exists():
        ctx.stats["skip_patient:no_level0_frames"] += 1
        return None
    lv = Level0(d)
    if lv.meta.get("PatientID") != pid:
        raise AdapterError(f"{d}: instance.json is of patient {lv.meta.get('PatientID')}")
    return lv


def _region(ctx: Context, lv: Level0, win) -> np.ndarray | None:
    try:
        return lv.region(win)
    except FileNotFoundError:
        ctx.stats["skip:missing_frame"] += 1
        return None


def _iter_cell_type(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    ignore = set(a.get("ignore_labels") or {})
    no_item = set(a.get("no_item_labels") or {})
    non_exh = set(a.get("non_exhaustive_labels") or [])
    if (no_item | non_exh) - natives:
        raise AdapterError(f"no_item_labels / non_exhaustive_labels not natives: {sorted((no_item | non_exh) - natives)}")
    keep = crop_labels(a, natives)
    crops, tcfg = a["crops"], a.get("tiles") or {}
    size, min_inside, max_boxes = int(tcfg.get("size", 1024)), float(a.get("min_inside", 0.75)), int(a.get("max_boxes", 10))
    q = int(a.get("jpeg_quality", 95))
    s_rois, s_cons = a["ann_series"]["rois"], a["ann_series"]["consensus"]
    for pid, split, series in _patients(ctx):
        if s_cons not in series:
            ctx.stats["patients_without_consensus_series"] += 1
            continue
        lv = _level0(ctx, pid)
        if lv is None:
            continue
        rois, r_refs = read_rois(series[s_rois])
        cells, c_refs = read_cells(series[s_cons])
        if not (_check_reference(ctx, pid, r_refs, lv) and _check_reference(ctx, pid, c_refs, lv)):
            continue
        unknown = sorted({c["label"] for c in cells} - natives - ignore)
        if unknown:
            raise AdapterError(f"patient {pid}: consensus labels outside the registry: {unknown}")
        roi_ids = {r["id"] for r in rois}
        ctx.stats["patients_with_consensus"] += 1
        # crops: every consensus box with a crop label
        for c in cells:
            lab = c["label"]
            if lab in ignore:
                ctx.stats[f"skip_box:ignore_label:{lab}"] += 1
                continue
            if lab not in keep:
                ctx.stats[f"skip_box:no_item_label:{lab}"] += 1
                continue
            if c["roi"] is not None and c["roi"] not in roi_ids:
                raise AdapterError(f"patient {pid}: cell {c['cell']} names unknown ROI {c['roi']}")
            if too_large(c["box"], crops):
                ctx.stats[f"skip_box:larger_than_max_box_side:{lab}"] += 1
                continue
            win = crop_window(c["box"], crops, lv.width, lv.height)
            arr = _region(ctx, lv, win)
            if arr is None:
                continue
            img = Image.fromarray(arr)
            side = win[2] - win[0]
            if side > int(crops["out_size"]):
                img = img.resize((int(crops["out_size"]),) * 2, Image.Resampling.LANCZOS)
            path = ctx.raw / "_derived" / "crops" / pid / f"{pid}_cell{c['cell']}.jpg"
            ctx.stats["images_written"] += save_once(img, path, q)
            rec = ctx.record(path, f"{pid}/cell{c['cell']}", split, group_override=pid, labels=[lab], size=list(img.size))
            rec.update(view="cell_crop", cell_id=c["cell"], roi_id=c["roi"], box_level0=[round(v, 1) for v in c["box"]],
                       window_level0=list(win), mpp=round(lv.mpp * side / img.size[0], 4) if lv.mpp else None)
            ctx.stats["records:crop"] += 1
            yield rec
        # tiles: per quadrant of each cell-classification ROI and class (monolayer regions hold no boxes)
        roi_size = int(tcfg.get("roi_size", 2048))
        for r in rois:
            if not is_cell_roi(r, roi_size):
                ctx.stats["monolayer_regions_without_tiles"] += 1
                if any(c["roi"] == r["id"] for c in cells):
                    raise AdapterError(f"patient {pid}: monolayer region {r['id']} holds cell boxes")
                continue
            for k, tile in enumerate(roi_tiles(r["box"], size)):
                near = [c for c in cells if inside_fraction(c["box"], tile) > 0]
                centred = [c for c in near if _centre_in(c["box"], tile)]
                full = all(c["label"] not in ignore for c in centred)
                ctx.stats[f"tiles:{'fully_labelled' if full else 'not_fully_labelled'}"] += 1
                by_label: dict[str, list[dict]] = {}
                for c in near:
                    by_label.setdefault(c["label"], []).append(c)
                img_path = ctx.raw / "_derived" / "tiles" / pid / f"{pid}_roi{r['id']}_q{k}.jpg"
                written = False
                for lab in sorted(by_label):
                    if lab not in keep:
                        continue
                    inside = [c for c in by_label[lab] if inside_fraction(c["box"], tile) >= min_inside]
                    cut = len(by_label[lab]) - len(inside)
                    if not inside:
                        continue
                    if not written:
                        arr = _region(ctx, lv, tile)
                        if arr is None:
                            break
                        ctx.stats["images_written"] += save_once(Image.fromarray(arr), img_path, q)
                        written = True
                    boxes = []
                    for c in sorted(inside, key=lambda c: c["cell"]):
                        x0, y0 = max(c["box"][0], tile[0]), max(c["box"][1], tile[1])
                        x1, y1 = min(c["box"][2], tile[2]), min(c["box"][3], tile[3])
                        boxes.append([round(x0 - tile[0], 1), round(y0 - tile[1], 1), round(x1 - x0, 1), round(y1 - y0, 1)])
                    det = full and lab not in non_exh and lab not in no_item and not cut and 1 <= len(boxes) <= max_boxes
                    rec = ctx.record(img_path, f"{pid}/roi{r['id']}_q{k}#{lab}", split, group_override=pid, labels=[],
                                     boxes=boxes, box_labels=[lab] * len(boxes), count=len(boxes) if det else None,
                                     size=[tile[2] - tile[0], tile[3] - tile[1]])
                    rec.update(view="roi_tile", roi_id=r["id"], tile_level0=list(tile), detection_ok=det,
                               fully_labelled=full, mpp=lv.mpp)
                    ctx.stats["records:tile_class"] += 1
                    ctx.stats["tile_class_detection_ok"] += det
                    yield rec


def diagnosis_type(descriptions: list[str], terms: dict) -> str | None:
    """The leukemia type whose diagnosis_terms list holds the header description; None when empty or unmapped."""
    hits = {t for t, names in terms.items() for d in descriptions if d in set(names)}
    if len(hits) > 1:
        raise AdapterError(f"diagnosis {descriptions} maps to several types {sorted(hits)}")
    return next(iter(hits)) if hits else None


def _iter_leukemia(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    table = a.get("train_leukemia_type") or {}
    if set(table.values()) - natives:
        raise AdapterError(f"train_leukemia_type values outside the natives: {sorted(set(table.values()) - natives)}")
    terms = a.get("diagnosis_terms") or {}
    max_side = int((a.get("roi_image") or {}).get("max_side", 1024))
    q = int(a.get("jpeg_quality", 95))
    s_rois = a["ann_series"]["rois"]
    for pid, split, series in _patients(ctx):
        if pid not in table:
            raise AdapterError(f"train patient {pid} is missing from train_leukemia_type")
        lab = table[pid]
        if s_rois not in series:
            ctx.stats["skip_patient:no_roi_series"] += 1
            continue
        lv = _level0(ctx, pid)
        if lv is None:
            continue
        rois, refs = read_rois(series[s_rois])
        if not _check_reference(ctx, pid, refs, lv):
            continue
        dtype = diagnosis_type(lv.meta.get("AdmittingDiagnosesDescription") or [], terms)
        if dtype is None:
            ctx.stats["diagnosis_check:empty_or_unmapped"] += 1
        elif dtype != lab:
            ctx.stats["skip_patient:diagnosis_disagrees"] += 1
            continue
        else:
            ctx.stats["diagnosis_check:agrees"] += 1
        max_glass = float((a.get("region_windows") or {}).get("max_glass_frac", 0.9))
        for r, win, kind in roi_windows(pid, rois, a):
            arr = _region(ctx, lv, win)
            if arr is None:
                continue
            if kind == "region" and glass_fraction(arr) > max_glass:
                ctx.stats["skip:region_window_mostly_glass"] += 1
                continue
            img = Image.fromarray(arr)
            f = max_side / max(img.size)
            if f < 1:
                img = img.resize((max(1, round(img.size[0] * f)), max(1, round(img.size[1] * f))), Image.Resampling.LANCZOS)
            mpp = round(lv.mpp * (win[2] - win[0]) / img.size[0], 4) if lv.mpp else None
            name = f"{pid}_roi{r['id']}" + ("" if kind == "roi" else f"_x{win[0]}_y{win[1]}")
            path = ctx.raw / "_derived" / "rois" / pid / f"{name}_{mpp}.jpg"
            ctx.stats["images_written"] += save_once(img, path, q)
            rel = f"{pid}/roi{r['id']}" + ("" if kind == "roi" else f"#x{win[0]}_y{win[1]}")
            rec = ctx.record(path, rel, split, group_override=pid, labels=[lab], size=list(img.size))
            rec.update(view=kind, roi_id=r["id"], roi_level0=list(r["box"]), window_level0=list(win), mpp=mpp)
            ctx.stats[f"records:{kind}"] += 1
            yield rec


# ---- frame plan ----------------------------------------------------------------------------------------------------------
def build_plan(raw: Path = RAW, entries: dict | None = None) -> dict:
    """{"patients": {PatientID: [[x0, y0, x1, y1], ...]}}: the level-0 windows the two entries read (ROI rectangles of
    every fetched train patient, crop windows of its consensus boxes); slide sizes from the pinned instance index."""
    import pyarrow.parquet as pq
    if entries is None:
        from data_engine.registry.ledger import load_entries
        entries = load_entries()
    cell = entries["bonemarrowwsi_cell_type"]
    a = cell["adapter_args"]
    la = entries["bonemarrowwsi_leukemia_type"]["adapter_args"]
    natives = {lab["native"] for lab in cell["labels"]}
    lists = split_lists(a)
    if split_lists(la) != lists:
        raise AdapterError("the two entries' patient split lists differ")
    series = load_series(raw)
    idx = pq.read_table(raw / a["series_index"], columns=["collection_id", "PatientID", "Modality",
                                                          "SeriesInstanceUID"]).to_pylist()
    sm = {r["SeriesInstanceUID"]: r["PatientID"] for r in idx
          if r["collection_id"] == a["idc_collection"] and r["Modality"] == "SM" and r["PatientID"] in lists["train"]}
    inst = pq.read_table(raw / a["instance_index"], columns=["SeriesInstanceUID", "ImageType", "PixelSpacing_0",
                                                             "TotalPixelMatrixColumns", "TotalPixelMatrixRows"]).to_pylist()
    dims: dict[str, tuple] = {}
    for i in inst:
        pid = sm.get(i["SeriesInstanceUID"])
        if pid and tuple(i["ImageType"] or ()) == ("ORIGINAL", "PRIMARY", "VOLUME", "NONE"):
            if pid not in dims or i["PixelSpacing_0"] < dims[pid][0]:
                dims[pid] = (i["PixelSpacing_0"], int(i["TotalPixelMatrixColumns"]), int(i["TotalPixelMatrixRows"]))
    plan, stats = {}, Counter()
    for pid in sorted(series):
        if patient_split(pid, lists) != "train":
            raise AdapterError(f"patient {pid} is not official-train")
        s = series[pid]
        rois, _ = read_rois(s[a["ann_series"]["rois"]])
        cells = read_cells(s[a["ann_series"]["consensus"]])[0] if a["ann_series"]["consensus"] in s else None
        _, w, h = dims[pid]
        plan[pid] = plan_windows(pid, rois, cells, a, la, natives, w, h)
        stats["rois"] += len(rois)
        stats["cell_rois"] += sum(is_cell_roi(r, int(a["tiles"].get("roi_size", 2048))) for r in rois)
        stats["windows"] += len(plan[pid])
        stats["window_px"] += sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in plan[pid])
    return {"patients": plan, "stats": dict(stats)}


def main(argv: list[str]) -> int:
    if argv[:1] != ["plan"]:
        print(__doc__.split("CLI:")[1])
        return 2
    out = RAW / FETCH / "frame_plan.json"
    plan = build_plan()
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(plan))
    os.replace(tmp, out)
    print(json.dumps({"patients": len(plan["patients"]), **plan["stats"], "path": str(out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
