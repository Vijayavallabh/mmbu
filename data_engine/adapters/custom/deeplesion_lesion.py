"""DeepLesion adapter (registry entry deeplesion_lesion; download_group deeplesion_lesion, shared with
deeplesion_lesion_type, which is out of scope: its coarse types exist only in the official validation split, and the
organizer clarification of 2026-10-19 (docs/compliance.md section 4) limits training to official TRAINING splits).

Layout (verified 2026-10-24) under <raw> = /home/prachh/work/mmbu/raw/deeplesion_lesion:
  _downloads/DL_info.csv        the official table, one row per lesion (32,735 rows, header CSV_COLUMNS; coordinates,
                                boxes, windows, spacing and sizes are quoted comma lists). The official split is
                                Train_Val_Test (1 train, 2 val, 3 test), patient-level: no Patient_index in two splits.
  _downloads/MD5_checksums.txt  md5 of the 56 Images_png zips (equal to the registry refs' md5, checked on download)
  Images_png/<patient>_<study>_<series>/<slice>.png    16-bit grayscale PNG, pixel = HU + 32768 (readme)
      Only the KEY SLICES of official TRAINING rows are on disk. The 56 zips (238 GB; each mixes the series folders of
      all three splits with every context slice) were downloaded one at a time by data_engine.download, which wrote
      only the members listed in fetch_config deeplesion_lesion.extract.include_from (fetch_lists/
      deeplesion_lesion_members.json = train_members() of DL_info.csv), checked the md5 and deleted the zip.
  _derived/windowed_v<RENDER_VERSION>/<patient>_<study>_<series>/<slice>_w<lo>_<hi>.png   8-bit slices written here

Splits: the table is read first and rows of official TEST patients are dropped as they are read (only their patient
index is kept, for the disk guard below); a key slice's split comes from its rows and ctx.usable() is called before its
image is touched. split.use is [train] (2026-10-19 rule): official val slices are skipped unread (they are not on disk
either). Disk guard (names only, nothing is opened): any file under Images_png/ whose folder belongs to a test patient
raises; other files that are not a usable key slice (val, context or unknown slices) are counted as unlisted_files.

Key slices (one record each; rows grouped by File_name, which agree on patient, study, series, slice, image size,
spacing and window in the released table): a slice is dropped when any of its rows has Possibly_noisy == 1 (FAQ Q10:
'possibly noisy', some are imaging phantoms; in the released table noisy rows never share a slice with clean rows, so
this equals dropping the 18 noisy train rows). File_name '<patient>_<study>_<series>_<slice>.png' (slice: 3 digits, 4
above 999) must agree with Patient_index, Study_index, Series_ID and Key_slice_index.

Image: HU = int32(pixel) - 32768, windowed with the slice's DICOM_windows 'A, B' as FAQ Q3 gives it, I = min(255,
max(0, (HU - A) / (B - A) * 255)) (rounded), into an 8-bit grayscale PNG written once by atomic rename (reused when it
exists). The PNG must be 16-bit, its size must equal the table's Image_size (the frame of the boxes), and its
99th-percentile HU must reach NO_TISSUE_HU (-500; an empty slice or a PNG without the offset fails); otherwise the slice
is skipped and counted. Slices are rendered by a process pool (adapter_args.workers, capped at 6: shared node).

Boxes: Bounding_boxes 'x1, y1, x2, y2' (float pixels on the key slice; exactly the RECIST endpoint extents + 5 px on
every side, checked on all train and val rows). DL_info.csv coordinates start from 1 (pixel centres at 1..N): the
authors' loaders subtract 1 to get 0-based pixel indices (CADLab MULAN maskrcnn/data/datasets/DeepLesion.py: 'self.boxes
-= 1  # coordinates in info file start from 1'). Records use the 0-based pixel-edge frame (pixel k spans [k, k+1)), where
a 1-based position p sits at p - 0.5, so -> [x1 - 0.5, y1 - 0.5, x2 - x1, y2 - y1] (EDGE_SHIFT; widths unchanged),
clipped to the image (5 train boxes of edge lesions reach past the border).
Every lesion row of the slice is one box labelled 'lesion' (1-3 per slice). Annotation is incomplete (readme: only
representative lesions are marked), so count stays None; detection_ok comes from adapter_args.detection_ok (registry
decision, default true). Records keep relpath = the raw member 'Images_png/<series>/<slice>.png' and group = the
6-digit patient index (core's holdout hash keyed by the download group); extra fields: ct_window [A, B], pixel_mm,
slice_mm, key_slice, series.
"""
from __future__ import annotations

import csv
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, clip_box
from data_engine.guard import assert_not_quarantined

CSV_COLUMNS = ("File_name", "Patient_index", "Study_index", "Series_ID", "Key_slice_index", "Measurement_coordinates",
               "Bounding_boxes", "Lesion_diameters_Pixel_", "Normalized_lesion_location", "Coarse_lesion_type",
               "Possibly_noisy", "Slice_range", "Spacing_mm_px_", "Image_size", "DICOM_windows", "Patient_sex",
               "Patient_age", "Train_Val_Test")
SPLITS = {"1": "train", "2": "val", "3": "test"}
NAME = re.compile(r"^(\d{6})_(\d{2})_(\d{2})_(\d{3,4})\.png$")
SERIES_DIR = re.compile(r"^(\d{6})_\d{2}_\d{2}$")
IMAGES_ROOT = "Images_png"
HU_OFFSET = 32768
EDGE_SHIFT = 0.5             # DL_info 1-based coordinate (pixel centres at 1..N) -> 0-based pixel-edge frame: p - 0.5
NO_TISSUE_HU = -500         # a key slice whose 99th-percentile HU is below this shows no tissue: skipped
LESION = "lesion"
MODES = ("lesion",)
RENDER_VERSION = 1
MAX_WORKERS = 6
SIXTEEN_BIT = ("I;16", "I;16L", "I;16B", "I")
SLICE_FIELDS = ("Patient_index", "Study_index", "Series_ID", "Key_slice_index", "Image_size", "Spacing_mm_px_",
                "DICOM_windows", "Train_Val_Test")


# ---- table ---------------------------------------------------------------------------------------------------------
def member_name(file_name: str, root: str = IMAGES_ROOT) -> str:
    """'000001_01_01_109.png' -> 'Images_png/000001_01_01/109.png' (readme column 1: the last underscore separates the
    series folder from the slice file). Any other name raises."""
    m = NAME.match(file_name)
    if not m:
        raise AdapterError(f"deeplesion: unexpected File_name {file_name!r}")
    return f"{root}/{m.group(1)}_{m.group(2)}_{m.group(3)}/{m.group(4)}.png"


def floats(text: str, n: int) -> list[float]:
    """'a, b, c' -> [a, b, c] with exactly n values (ValueError otherwise)."""
    vals = [float(v) for v in str(text).split(",")]
    if len(vals) != n:
        raise ValueError(f"expected {n} values, got {len(vals)} in {text!r}")
    return vals


def row_split(row: dict) -> str:
    return SPLITS.get(str(row.get("Train_Val_Test", "")).strip(), "unknown")


def read_table(path: Path, stats: Counter | None = None) -> tuple[list[dict], dict[int, str]]:
    """(rows of the train and val splits, {Patient_index: split} of every patient) from DL_info.csv. The header must
    be CSV_COLUMNS. Rows of test (or unknown-split) patients are dropped as they are read; only their patient index is
    kept. A patient in two splits raises (the split is documented as patient-level)."""
    stats = stats if stats is not None else Counter()
    rows, patients = [], {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = tuple(c.strip() for c in next(reader))
        if header != CSV_COLUMNS:
            raise AdapterError(f"deeplesion: {path.name} header {header} != {CSV_COLUMNS}")
        for values in reader:
            if not values or not "".join(values).strip():
                continue
            if len(values) != len(CSV_COLUMNS):
                raise AdapterError(f"deeplesion: {path.name} row with {len(values)} fields: {values[:1]}")
            row = dict(zip(CSV_COLUMNS, values))
            split, pid = row_split(row), int(row["Patient_index"])
            if patients.setdefault(pid, split) != split:
                raise AdapterError(f"deeplesion: patient {pid} occurs in splits {patients[pid]} and {split}")
            stats[f"table_rows:{split}"] += 1
            if split in ("test", "unknown"):
                continue
            rows.append(row)
    return rows, patients


def key_slices(rows: list[dict]) -> dict[str, list[dict]]:
    """{File_name: its rows} in File_name order. All rows of one slice must agree on SLICE_FIELDS."""
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["File_name"], []).append(r)
    for name, rs in out.items():
        for k in SLICE_FIELDS:
            if len({r[k].strip() for r in rs}) > 1:
                raise AdapterError(f"deeplesion: rows of {name} disagree on {k}")
    return dict(sorted(out.items()))


def slice_problem(name: str, rows: list[dict]) -> str | None:
    """Why a key slice is not used (None when it is)."""
    m = NAME.match(name)
    if not m:
        return "unparsed_file_name"
    r = rows[0]
    ids = tuple(int(g) for g in m.groups())
    if ids != (int(r["Patient_index"]), int(r["Study_index"]), int(r["Series_ID"]), int(r["Key_slice_index"])):
        return "file_name_differs_from_index_columns"
    if any(x["Possibly_noisy"].strip() != "0" for x in rows):
        return "possibly_noisy"
    try:
        lo, hi = floats(r["DICOM_windows"], 2)
        w, h = floats(r["Image_size"], 2)
        floats(r["Spacing_mm_px_"], 3)
        for x in rows:
            floats(x["Bounding_boxes"], 4)
    except ValueError:
        return "unparsed_values"
    if not lo < hi:
        return "bad_window"
    if w < 1 or h < 1 or w != int(w) or h != int(h):
        return "bad_image_size"
    return None


def info_box(text: str) -> list[float]:
    """Bounding_boxes 'x1, y1, x2, y2' (1-based, pixel centres at 1..N) -> [x, y, w, h] in the 0-based pixel-edge
    frame of the records: corners shift by -EDGE_SHIFT, widths stay x2 - x1 and y2 - y1 (not clipped here)."""
    x1, y1, x2, y2 = floats(text, 4)
    return [x1 - EDGE_SHIFT, y1 - EDGE_SHIFT, x2 - x1, y2 - y1]


def train_members(rows: list[dict]) -> list[str]:
    """Archive members to extract (fetch_lists/deeplesion_lesion_members.py): the key slice of every official TRAINING
    slice the adapter uses (no noisy row), in name order."""
    return sorted(member_name(name) for name, rs in key_slices([r for r in rows if row_split(r) == "train"]).items()
                  if slice_problem(name, rs) is None)


# ---- rendering -----------------------------------------------------------------------------------------------------
def to_hu(png: np.ndarray) -> np.ndarray:
    """16-bit PNG values -> Hounsfield units (readme: 'subtract 32768 from the pixel intensity')."""
    return np.asarray(png).astype(np.int32) - HU_OFFSET


def window_u8(hu: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """FAQ Q3: I = min(255, max(0, (HU - A) / (B - A) * 255)) for the DICOM window [A, B], rounded to uint8."""
    return (np.clip((np.asarray(hu, np.float32) - lo) / (hi - lo), 0.0, 1.0) * 255.0).round().astype(np.uint8)


def render_path(out_dir: Path, name: str, window: tuple[float, float]) -> Path:
    """<out_dir>/<patient>_<study>_<series>/<slice>_w<A>_<B>.png for File_name `name`."""
    series, png = member_name(name).split("/")[1:]
    return out_dir / series / f"{Path(png).stem}_w{window[0]:g}_{window[1]:g}.png"


def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


def render_slice(job: tuple[str, str, tuple[float, float], tuple[int, int]]) -> str:
    """Write the windowed 8-bit PNG of one key slice (src, out, window, (width, height) from the table) unless it
    exists. Returns 'reused', 'written' or 'skip:<reason>'. A skipped slice is never written, so reruns re-check it."""
    src, out, window, size = job
    if Path(out).exists():
        return "reused"
    with Image.open(src) as im:
        if im.mode not in SIXTEEN_BIT:
            return f"skip:not_16bit_{im.mode}"
        if im.size != tuple(size):
            return "skip:size_differs_from_table"
        px = np.asarray(im)
    hu = to_hu(px)
    if float(np.percentile(hu, 99)) < NO_TISSUE_HU:    # empty slice or an image without the 32768 offset
        return "skip:no_tissue_hu"
    _write_png(window_u8(hu, *window), Path(out))
    return "written"


def _render_all(jobs: list, workers: int) -> list[str]:
    if workers <= 1 or len(jobs) < 2:
        return [render_slice(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(render_slice, jobs, chunksize=64))


# ---- disk guard ----------------------------------------------------------------------------------------------------
def disk_guard(raw: Path, patients: dict[int, str], wanted: set[str], stats: Counter) -> None:
    """Names only, nothing is opened: a file under Images_png/ of an official TEST patient raises; files that are not
    usable key slices (val, context or unknown slices) are counted (unlisted_files)."""
    root = raw / IMAGES_ROOT
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        folder = Path(dirpath).name
        m = SERIES_DIR.match(folder)
        split = patients.get(int(m.group(1)), "unknown") if m else "unknown"
        for fn in sorted(filenames):
            rel = Path(dirpath, fn).relative_to(raw).as_posix()
            if split == "test":
                raise AdapterError(f"deeplesion: official test material on disk ({rel}); remove it unopened")
            if rel not in wanted:
                stats[f"unlisted_files:{split}"] += 1


# ---- entry point ---------------------------------------------------------------------------------------------------
def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"deeplesion: adapter_args.mode must be one of {MODES}, not {mode!r} (deeplesion_lesion_type "
                           "is out of scope: its labels exist only in the official val split; organizer clarification "
                           "2026-10-19)")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if natives != {LESION}:
        raise AdapterError(f"deeplesion: mode lesion needs the single native {LESION!r}, got {sorted(natives)}")
    assert_not_quarantined(ctx.raw)
    table = ctx.raw / a.get("label_file", "_downloads/DL_info.csv")
    assert_not_quarantined(table)
    rows, patients = read_table(table, ctx.stats)
    slices = key_slices(rows)
    out_dir = ctx.raw / "_derived" / f"windowed_v{RENDER_VERSION}"
    detection_ok = bool(a.get("detection_ok", True))
    todo = []
    for name, rs in slices.items():
        split = row_split(rs[0])
        if not ctx.usable(split):                            # decided from the table, before the image is touched
            continue
        why = slice_problem(name, rs)
        if why:
            ctx.stats[f"skip:{why}"] += 1
            ctx.stats[f"skip_lesions:{why}"] += len(rs)
            continue
        rel = member_name(name)
        src = ctx.raw / rel
        if not src.exists():
            ctx.stats["skip:missing_image"] += 1
            continue
        todo.append((name, rs, split, rel, src))
    disk_guard(ctx.raw, patients, {t[3] for t in todo}, ctx.stats)
    jobs = []
    for name, rs, split, rel, src in todo:
        window = tuple(floats(rs[0]["DICOM_windows"], 2))
        size = tuple(int(v) for v in floats(rs[0]["Image_size"], 2))
        jobs.append((str(src), str(render_path(out_dir, name, window)), window, size))
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    status = _render_all(jobs, workers)
    for (name, rs, split, rel, src), job, st in zip(todo, jobs, status):
        ctx.stats[f"render:{st}"] += 1
        if st.startswith("skip:"):
            ctx.stats[st] += 1
            continue
        w, h = job[3]
        boxes = []
        for r in rs:
            x, y, bw, bh = info_box(r["Bounding_boxes"])
            if x < 0 or y < 0 or x + bw > w or y + bh > h:
                ctx.stats["boxes_clipped"] += 1
            box = clip_box([x, y, bw, bh], w, h)
            if box[2] < 1 or box[3] < 1:
                ctx.stats["skip_box:degenerate"] += 1
                continue
            boxes.append(box)
        if not boxes:
            ctx.stats["skip:no_usable_box"] += 1
            continue
        ctx.stats[f"slices_with_{len(boxes)}_lesions"] += 1
        ctx.stats["lesions_used"] += len(boxes)
        sx, _, sz = floats(rs[0]["Spacing_mm_px_"], 3)
        m = NAME.match(name)
        yield ctx.record(Path(job[1]), rel, split, group_override=m.group(1), labels=[LESION], boxes=boxes,
                         box_labels=[LESION] * len(boxes), count=None, size=[w, h], detection_ok=detection_ok,
                         ct_window=list(job[2]), pixel_mm=sx, slice_mm=sz, key_slice=int(rs[0]["Key_slice_index"]),
                         series=rel.split("/")[1])
