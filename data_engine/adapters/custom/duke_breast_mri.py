"""Duke-Breast-Cancer-MRI adapter (registry entries duke_breast_mri_tumor and duke_breast_mri_molecular_subtype;
download_group duke_breast_mri). One module serves both entries: adapter_args.mode (tumor | molecular_subtype) selects
the label space, and each entry emits only its own labels. Both modes share the series selection, the slice mapping,
the display transform, the per-volume window and the rendered slice PNGs, so a slice looks identical in both entries.
The series / mapping / image / window args must therefore be kept identical across the two YAMLs.

Layout (verified 2026-10-18) under <raw> = /home/prachh/work/mmbu/raw/duke_breast_mri:
  _fetch/tcia/<PatientID>/<SeriesInstanceUID>/NNNNNNNN.dcm   1,824 series of 912 patients, each with a .done marker:
      exactly the fat-saturated pre-contrast ('pre') and first post-contrast ('post_1') series of the fetch allowlist
      data_engine/fetch_lists/duke_breast_mri_series.json (rules in duke_breast_mri_series.py). The 10 patients the
      allowlist lists as 'unmatched' (065, 120, 279, 596, 652, 661, 700, 853, 881, 882) were not fetched. MR, 1 sample
      per pixel, MONOCHROME2, uncompressed, RescaleSlope 1 / Intercept 0, square pixels; 512 x 512 (GE), 448 x 448 or
      320 x 320 (Siemens); 80-250 slices per series. The on-disk names are the NBIA download order, NOT the slice order.
  _downloads/Breast-Cancer-MRI-filepath_filename-mapping.xlsx   773,127 rows (sop_instance_UID,
      original_path_and_filename, classic_path, descriptive_path): e.g. 'DICOM_Images/Breast_MRI_001/post_1/
      Breast_MRI_001_post_1_050.dcm' <-> 'Duke-Breast-Cancer-MRI/Breast_MRI_001/<study>/<series>/1-050.dcm'. The folder of
      the original path is the sequence role (pre, post_1..post_4, T1); the number after the hyphen of the classic name
      (= the trailing number of the original name, for every row) is the slice number the boxes use. Rows of the roles
      pre/post_1 are cached once as <raw>/_derived/mapping_index.json.gz (keyed by the workbook's size and sha256).
  _downloads/Annotation_Boxes.xlsx   922 rows: Patient ID, Start Row, End Row, Start Column, End Column, Start Slice,
      End Slice (integers, start <= end, all inside their series for the 912 fetched patients).
  _downloads/Clinical_and_Other_Features.xlsx   sheet 'Data': row 1 group headers, row 2 column names, row 3 legends,
      rows 4-925 one patient each. Columns are found by name: 'Mol Subtype' (AA), 'Multicentric/Multifocal' (AW),
      'Contralateral Breast Involvement' (AX), and 'Bilateral breast cancer?' (AM; first legend line under the merged
      'Bilateral Information' header; values 0 / 1 / NC).

Series selection: the allowlist names one 'pre' and one 'post_1' series per patient; the mapping table must assign the
same role and patient to each (true for all 1,824), every file's SOPInstanceUID must be in the mapping, and the series
must hold exactly the slices 1..N the mapping lists for it. A patient without both series, or with a failing series,
is counted (stats skip:...) and skipped. Pre and post_1 must share slice count, matrix, orientation and per-slice z;
an in-plane ImagePositionPatient offset is counted but kept (Breast_MRI_394 and 679: 14.5 and 16.8 mm along x, yet
their post-minus-pre images show no misregistration, so the pixel grids coincide).
Slice mapping: a file's slice number is the mapping number of its SOPInstanceUID (InstanceNumber equals it in every
fetched series; differences would be counted). Start/End Slice name these file-name slice numbers ('1-050.dcm' = slice
50; TCIA page, IMAGE ANNOTATIONS). The page's slice-order rule (convert A, B to M - B + 1, M - A + 1 when the volume
is loaded bottom-up) applies only to readers that reorder slices by z; slices are picked here by file-name number, so
no conversion is made. File-name order runs head-to-feet (descending z) in 1,652 series and feet-to-head in 172; the
direct mapping was checked on both (stats slice_order:*): on post-minus-pre images of 33 patients from every vendor /
orientation / z-order group the box sits on the enhancing lesion, and the box side agrees with the clinical side of
cancer ('Side Annotated' for bilateral patients) for 643 of 646 patients (088, 546, 558 disagree, but their boxes
cover an obvious enhancing mass).
Boxes: rows -> y, columns -> x, 1-based inclusive indices of the stored DICOM grid (pixel_array[row - 1, column - 1]),
so [x, y, w, h] = [Start Column - 1, Start Row - 1, End Column - Start Column + 1, End Row - Start Row + 1]. The same
2D box is put on every rendered slice of the range.
Display: slices are shown in radiological convention (anterior up, patient right on the viewer's left) from
ImageOrientationPatient: rows running toward the patient's right (row cosine x < 0) are flipped left-right, columns
running toward anterior (column cosine y < 0) up-down. GE series ([-1,0,0,0,-1,0], 1,244) are rotated 180 degrees,
Siemens series ([1,0,0,0,1,0], some tilted ~2 degrees; 578) are kept, Breast_MRI_127 ([-1,0,0,0,1,0]) is mirrored.
Boxes follow the image. Non-axial series would be skipped (none).
Slice sampling (per patient): drop floor(edge_frac x L) slices at each end of the L-slice box range (coarse 3D boxes:
the end slices hold little tumor), then take up to max_slices slices at the centres of equal parts of the rest (all of
them when fewer remain).
Image and window: adapter_args.image 'post_1' (default: the first post-contrast series, which the question context
describes) or 'subtraction' (post_1 minus pre). One window per volume: window_slices slices spread evenly over the
whole series are read, and lo / hi are percentiles of their voxels above the minimum (post_1; subtraction: lo = 0 and
hi over the positive voxels), drawn once per patient from mri_percentiles with a seed of download group + patient +
image kind, so both entries render a slice identically. The window is cached as window_<hash>.json and slices as
s<NNN>_<image>[_fx|_fy|_rot180]_<hash>.png under <raw>/_derived/slices/<PatientID>/<post_1 SeriesInstanceUID>/
(written once by atomic rename; <hash> covers the render args, so changed args write new files).

Modes:
  tumor              one record per sampled slice: label 'tumor', the box (grounded_box, detection). Detection is
                     registered only for patients with one annotated lesion context (Multicentric/Multifocal == 0,
                     Contralateral Breast Involvement == 0, Bilateral breast cancer? != 1; NC passes). The shard
                     builder makes every record with boxes a detection target (build_shards.eligible), so with
                     single_lesion_only (default true) the other patients are left out of this entry entirely; records
                     carry detection_ok for a future per-record gate.
  molecular_subtype  one record per sampled slice: the patient's 'Mol Subtype' code mapped through label_values (the
                     header legend is checked against label_values at run time); patients with Bilateral breast
                     cancer? == 1 are dropped (exclude_bilateral), NC is kept. No boxes (the entry has no box task);
                     records carry tumor_box (display frame) for auditing or cropping.
Patients in exclude_patients are skipped before any of their files is read.
Splits and groups: no official split (registry split.official none), so every patient is train/val and the holdout
is core's group hash over the patient ID, keyed by download_group: both entries hold out the same patients. Patients
are processed by a process pool (adapter_args.workers, capped at 12: the node is shared) and yielded in sorted order.
"""
from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import math
import os
import random
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

MODES = ("tumor", "molecular_subtype")
IMAGES = ("post_1", "subtraction")
ROLES = ("pre", "post_1")
TUMOR = "tumor"
MAX_WORKERS = 12
AXIAL_MIN = 0.9                       # |row cosine x| and |column cosine y| of an axial slice
INDEX_VERSION = 1
RENDER_VERSION = 1
PATIENT = re.compile(r"^Breast_MRI_\d{3}$")
DATA_ENGINE = Path(__file__).resolve().parents[2]

_M = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PR = "http://schemas.openxmlformats.org/package/2006/relationships"

BOX_HEADER = ("Patient ID", "Start Row", "End Row", "Start Column", "End Column", "Start Slice", "End Slice")
MAP_HEADER = ("sop_instance_UID", "original_path_and_filename", "classic_path")
ORIGINAL = re.compile(r"^DICOM_Images/(Breast_MRI_\d{3})/([^/]+)/(Breast_MRI_\d{3})_(.+)_(\d+)\.dcm$")
CLASSIC = re.compile(r"^Duke-Breast-Cancer-MRI/(Breast_MRI_\d{3})/[\d.]+/([\d.]+)/1-(\d+)\.dcm$")
CLINICAL_COLUMNS = {"subtype": "Mol Subtype", "bilateral": "Bilateral breast cancer?",
                    "multifocal": "Multicentric/Multifocal", "contralateral": "Contralateral Breast Involvement"}


# ---- xlsx (minimal reader: zipfile + ElementTree, no spreadsheet library) ------------------------------------------
def col_index(ref: str) -> int:
    """0-based column of a cell reference ('A1' -> 0, 'AA3' -> 26)."""
    m = re.match(r"[A-Z]+", ref or "")
    if not m:
        raise AdapterError(f"bad cell reference {ref!r}")
    n = 0
    for ch in m.group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def _sheet_part(z: zipfile.ZipFile, sheet: str | None) -> str:
    sheets = ET.fromstring(z.read("xl/workbook.xml")).findall(f"{{{_M}}}sheets/{{{_M}}}sheet")
    hit = next((s for s in sheets if sheet in (None, s.get("name"))), None)
    if hit is None:
        raise AdapterError(f"no worksheet {sheet!r} (have {[s.get('name') for s in sheets]})")
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels")).findall(f"{{{_PR}}}Relationship")
    target = next(r.get("Target") for r in rels if r.get("Id") == hit.get(f"{{{_R}}}id"))
    return target.lstrip("/") if target.startswith("/") else f"xl/{target}"


def _shared(z: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in z.namelist():
        return []
    out = []
    with z.open("xl/sharedStrings.xml") as f:
        for _, el in ET.iterparse(f):
            if el.tag == f"{{{_M}}}si":
                out.append("".join(t.text or "" for t in el.iter(f"{{{_M}}}t")))
                el.clear()
    return out


def _cell_text(c: ET.Element, shared: list[str]) -> str | None:
    t, v = c.get("t"), c.find(f"{{{_M}}}v")
    if t == "inlineStr":
        return "".join(x.text or "" for x in c.iter(f"{{{_M}}}t"))
    if v is None or v.text is None:
        return None
    return shared[int(v.text)] if t == "s" else v.text


def read_cells(path: Path, sheet: str | None = None) -> dict[tuple[int, int], str]:
    """{(row, column): text} of one worksheet (default: the first); rows 1-based as in Excel, columns 0-based; shared
    strings, inline strings and numbers as stored, stripped; empty cells are left out."""
    out: dict[tuple[int, int], str] = {}
    with zipfile.ZipFile(path) as z:
        part, shared = _sheet_part(z, sheet), _shared(z)
        for r in ET.fromstring(z.read(part)).iter(f"{{{_M}}}row"):
            for c in r.findall(f"{{{_M}}}c"):
                text = _cell_text(c, shared)
                if text is None or not text.strip():
                    continue
                ref = c.get("r") or ""
                out[(int(re.sub(r"^[A-Z]+", "", ref)), col_index(ref))] = text.strip()
    return out


def _int(text: str) -> int:
    f = float(text)
    if not f.is_integer():
        raise ValueError(f"not an integer: {text!r}")
    return int(f)


def _code(text: str | None) -> str | None:
    """Spreadsheet code as text: '0', '1.0' -> '1'; other values ('NC', 'NP') unchanged; None when empty."""
    if text is None or not str(text).strip():
        return None
    s = str(text).strip()
    return str(int(float(s))) if re.fullmatch(r"-?\d+(\.0+)?", s) else s


def parse_legend(text: str) -> dict[str, str]:
    """Header legend -> {code: text}: '{0 = luminal-like,\\n1 = ER/PR pos, HER2 pos,\\n2 = her2,\\n3 = trip neg}' ->
    {'0': 'luminal-like', '1': 'ER/PR pos, HER2 pos', '2': 'her2', '3': 'trip neg'}; '{ 0=no 1=yes}' -> {'0': 'no',
    '1': 'yes'}. A code is an integer followed by '=' at the start or after a comma, newline or space."""
    body = text.strip()
    body = body[body.find("{") + 1:body.rfind("}")] if "{" in body and "}" in body else body
    out = {}
    for part in re.split(r"(?:^|[,\s])\s*(?=-?\d+\s*=)", body):
        m = re.match(r"\s*(-?\d+)\s*=\s*(.*?)[\s,]*$", part, re.S)
        if m:
            out[m.group(1)] = " ".join(m.group(2).split())
    return out


# ---- tables ---------------------------------------------------------------------------------------------------------
def read_boxes(path: Path) -> dict[str, tuple[int, int, int, int, int, int]]:
    """Annotation_Boxes.xlsx -> {patient: (start row, end row, start column, end column, start slice, end slice)}."""
    cells = read_cells(path)
    header = tuple(cells.get((1, j), "") for j in range(len(BOX_HEADER)))
    if header != BOX_HEADER:
        raise AdapterError(f"{path.name}: header {header} is not {BOX_HEADER}")
    out = {}
    for r in sorted({r for r, _ in cells if r > 1}):
        pid = cells.get((r, 0), "")
        if not PATIENT.match(pid):
            raise AdapterError(f"{path.name} row {r}: patient id {pid!r}")
        try:
            v = tuple(_int(cells[(r, j)]) for j in range(1, 7))
        except (KeyError, ValueError) as e:
            raise AdapterError(f"{path.name} row {r}: {e}") from e
        if pid in out:
            raise AdapterError(f"{path.name}: {pid} has two boxes")
        out[pid] = v
    return out


def box_xywh(r0: int, r1: int, c0: int, c1: int) -> list[float]:
    """Rows -> y, columns -> x, 1-based inclusive (pixel_array[row - 1, column - 1]) -> [x, y, w, h], 0-based pixels."""
    return [float(c0 - 1), float(r0 - 1), float(c1 - c0 + 1), float(r1 - r0 + 1)]


def read_clinical(path: Path, sheet: str, columns: dict[str, str]) -> tuple[dict[str, dict[str, str | None]], dict]:
    """({patient: {key: code}}, {key: legend text}) for the named columns of the clinical sheet. A column is found by
    its name in row 2 or by the first line of its row-3 legend, and must be unique."""
    cells = read_cells(path, sheet)
    idx = {}
    for key, name in columns.items():
        hits = sorted({j for (r, j), v in cells.items() if r in (2, 3) and v.split("\n")[0].strip() == name})
        if len(hits) != 1:
            raise AdapterError(f"{path.name}: column {name!r} found {len(hits)} times in the header rows")
        idx[key] = hits[0]
    legends = {key: cells.get((3, j), "") for key, j in idx.items()}
    rows = {}
    for r in sorted({r for r, j in cells if r >= 4 and j == 0}):
        pid = cells[(r, 0)]
        if not PATIENT.match(pid):
            continue
        if pid in rows:
            raise AdapterError(f"{path.name}: {pid} has two rows")
        rows[pid] = {key: _code(cells.get((r, j))) for key, j in idx.items()}
    return rows, legends


def single_lesion_context(row: dict) -> tuple[bool, str]:
    """Registry detection filter: Multicentric/Multifocal == 0, Contralateral Breast Involvement == 0 and Bilateral
    breast cancer? != 1 ('NC' passes). Returns (ok, first failing reason)."""
    if row.get("multifocal") != "0":
        return False, "multicentric_multifocal"
    if row.get("contralateral") != "0":
        return False, "contralateral_involvement"
    if row.get("bilateral") == "1":
        return False, "bilateral"
    return True, "ok"


def load_allowlist(path: Path) -> tuple[dict[str, dict[str, str]], set[str]]:
    """({patient: {role: series uid}}, patients the allowlist lists as unmatched) from the fetch allowlist JSON."""
    d = json.loads(path.read_text())
    out: dict[str, dict[str, str]] = {}
    for s in d["series"]:
        roles = out.setdefault(s["patient"], {})
        if s["role"] in roles:
            raise AdapterError(f"{path.name}: two {s['role']} series for {s['patient']}")
        roles[s["role"]] = s["uid"]
    return out, {u["patient"] for u in d.get("unmatched") or []}


# ---- mapping table --------------------------------------------------------------------------------------------------
def parse_mapping_row(sop: str, original: str, classic: str) -> tuple[str, str, str, int] | None:
    """(patient, role, series uid, slice number) of one mapping row, or None when the paths do not parse or disagree.
    The slice number is the number after the hyphen of the classic file name ('1-050.dcm' = 50); the original name
    ('Breast_MRI_001_post_1_050.dcm') must repeat it, the role (its folder) and the patient."""
    mo, mc = ORIGINAL.match(original or ""), CLASSIC.match(classic or "")
    if not (sop and mo and mc):
        return None
    pid, role, pid2, role2, n_orig = mo.groups()
    pid3, uid, n = mc.groups()
    if not (pid == pid2 == pid3 and role == role2 and int(n_orig) == int(n)):
        return None
    return pid, role, uid, int(n)


def build_mapping_index(path: Path, roles: tuple[str, ...] = ROLES) -> tuple[dict, Counter]:
    """{series uid: {"patient", "role", "slices": {sop: slice number}}} for the rows of `roles`, streamed from the
    mapping workbook (its shared-string table, ~3.1 M strings, is held in memory once)."""
    series: dict[str, dict] = {}
    stats: Counter = Counter()
    with zipfile.ZipFile(path) as z:
        part, shared = _sheet_part(z, None), _shared(z)
        header = None
        with z.open(part) as f:
            for _, el in ET.iterparse(f):
                if el.tag != f"{{{_M}}}row":
                    continue
                vals = {}
                for c in el.findall(f"{{{_M}}}c"):
                    j = col_index(c.get("r"))
                    if j < 3:
                        vals[j] = (_cell_text(c, shared) or "").strip()
                el.clear()
                row = tuple(vals.get(j, "") for j in range(3))
                if header is None:
                    header = row
                    if header != MAP_HEADER:
                        raise AdapterError(f"{path.name}: header {header} is not {MAP_HEADER}")
                    continue
                parsed = parse_mapping_row(*row)
                if parsed is None:
                    stats["mapping_rows_unparsed"] += 1
                    continue
                pid, role, uid, n = parsed
                if role not in roles:
                    continue
                s = series.setdefault(uid, {"patient": pid, "role": role, "slices": {}})
                if s["patient"] != pid or s["role"] != role or row[0] in s["slices"]:
                    s["conflict"] = True
                    stats["mapping_rows_conflicting"] += 1
                    continue
                s["slices"][row[0]] = n
    stats["mapping_series"] = len(series)
    return series, stats


def mapping_index(raw: Path, rel: str, stats: Counter) -> dict:
    """The mapping index, cached as <raw>/_derived/mapping_index.json.gz (rebuilt when the workbook changes)."""
    src = raw / rel
    if not src.exists():
        raise AdapterError(f"mapping table {src} is missing")
    marker = src.with_name(src.name + ".done")
    sha = json.loads(marker.read_text()).get("sha256") if marker.exists() else None
    key = {"version": INDEX_VERSION, "file": src.name, "bytes": src.stat().st_size,
           "sha256": sha, "mtime_ns": None if sha else src.stat().st_mtime_ns, "roles": list(ROLES)}
    dst = raw / "_derived" / "mapping_index.json.gz"
    if dst.exists():
        try:
            data = json.loads(gzip.decompress(dst.read_bytes()))
            if data.get("key") == key:
                stats["mapping_index:cached"] += 1
                return data["series"]
        except (OSError, ValueError):
            pass
    series, st = build_mapping_index(src)
    stats.update(st)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    tmp.write_bytes(gzip.compress(json.dumps({"key": key, "series": series}).encode(), 6))
    os.replace(tmp, dst)
    stats["mapping_index:built"] += 1
    return series


# ---- DICOM series ---------------------------------------------------------------------------------------------------
def index_series(series_dir: Path, sop_to_slice: dict[str, int]) -> dict:
    """Header-only read of one series -> {"slices": {slice number: {"file", "ipp"}}, "iop", "shape",
    "instance_mismatch"} or {"error": reason}. A file's slice number is the mapping number of its SOPInstanceUID (the
    on-disk names are the download order); the series must hold exactly the slices 1..N of the mapping."""
    import pydicom
    slices: dict[int, dict] = {}
    geo, mismatch = None, 0
    for p in sorted(series_dir.glob("*.dcm")):
        ds = pydicom.dcmread(p, stop_before_pixels=True)
        n = sop_to_slice.get(str(ds.get("SOPInstanceUID", "")))
        if n is None:
            return {"error": "sop_not_in_mapping"}
        if n in slices:
            return {"error": "duplicate_slice"}
        ipp, iop = ds.get("ImagePositionPatient"), ds.get("ImageOrientationPatient")
        if not (ipp and iop and len(ipp) == 3 and len(iop) == 6):
            return {"error": "slice_without_geometry"}
        if int(ds.get("SamplesPerPixel", 1) or 1) != 1 or str(ds.get("PhotometricInterpretation", "")) != "MONOCHROME2":
            return {"error": "not_monochrome2"}
        g = (tuple(round(float(x), 4) for x in iop), int(ds.Rows), int(ds.Columns))
        if geo is None:
            geo = g
        elif g != geo:
            return {"error": "mixed_geometry"}
        if int(ds.get("InstanceNumber") or -1) != n:
            mismatch += 1
        slices[n] = {"file": p.name, "ipp": [float(x) for x in ipp]}
    if not slices:
        return {"error": "no_slices"}
    if sorted(slices) != list(range(1, len(sop_to_slice) + 1)):
        return {"error": "incomplete_vs_mapping"}
    return {"slices": slices, "iop": geo[0], "shape": (geo[1], geo[2]), "instance_mismatch": mismatch}


def pair_mismatch(pre: dict, post: dict, z_tol: float) -> str | None:
    """Why the pre and post_1 series do not share one slice grid (count, matrix, orientation, per-slice z), or None."""
    if len(pre["slices"]) != len(post["slices"]):
        return "slice_count_differs"
    if pre["shape"] != post["shape"]:
        return "matrix_differs"
    if max(abs(a - b) for a, b in zip(pre["iop"], post["iop"])) > 1e-3:
        return "orientation_differs"
    if max(abs(pre["slices"][n]["ipp"][2] - post["slices"][n]["ipp"][2]) for n in post["slices"]) > z_tol:
        return "slice_positions_differ"
    return None


def inplane_offset(pre: dict, post: dict) -> float:
    """Largest in-plane (x, y) ImagePositionPatient difference between same-numbered pre and post_1 slices, in mm."""
    return max(math.hypot(pre["slices"][n]["ipp"][0] - post["slices"][n]["ipp"][0],
                          pre["slices"][n]["ipp"][1] - post["slices"][n]["ipp"][1]) for n in post["slices"])


def display_flips(iop) -> tuple[bool, bool] | None:
    """(flip_x, flip_y) bringing a stored axial slice into radiological display (anterior up, patient right on the
    viewer's left), or None for a non-axial slice. DICOM LPS: the row cosine must run mostly along x and the column
    cosine mostly along y; rows running toward the patient's right (x < 0) need a left-right flip, columns running
    toward anterior (y < 0) an up-down flip ([-1,0,0,0,-1,0]: both, i.e. 180 degrees)."""
    r, c = [float(x) for x in iop[:3]], [float(x) for x in iop[3:6]]
    if abs(r[0]) < AXIAL_MIN or abs(c[1]) < AXIAL_MIN:
        return None
    return r[0] < 0, c[1] < 0


def display_tag(flip_x: bool, flip_y: bool) -> str:
    return {(False, False): "", (True, False): "_fx", (False, True): "_fy", (True, True): "_rot180"}[(flip_x, flip_y)]


def flip_image(a: np.ndarray, flip_x: bool, flip_y: bool) -> np.ndarray:
    if flip_x:
        a = a[:, ::-1]
    if flip_y:
        a = a[::-1, :]
    return np.ascontiguousarray(a)


def flip_box(box: list[float], size: tuple[int, int], flip_x: bool, flip_y: bool) -> list[float]:
    """[x, y, w, h] in the stored frame -> the same pixels after flip_image; size = (width, height)."""
    x, y, w, h = box
    if flip_x:
        x = size[0] - (x + w)
    if flip_y:
        y = size[1] - (y + h)
    return [float(x), float(y), float(w), float(h)]


def pick_slices(start: int, end: int, k: int, edge_frac: float) -> list[int]:
    """Up to k slice numbers of [start, end] (inclusive): floor(edge_frac x length) slices are dropped at each end,
    then the centres of k equal parts of the rest are taken (all of them when at most k remain)."""
    core = list(range(start + int(edge_frac * (end - start + 1)), end - int(edge_frac * (end - start + 1)) + 1))
    if len(core) <= k:
        return core
    return [core[int((j + 0.5) * len(core) / k)] for j in range(k)]


def spread(n: int, k: int) -> list[int]:
    """k slice numbers spread evenly over 1..n (all of them when n <= k)."""
    if n <= k:
        return list(range(1, n + 1))
    return sorted({int(round(1 + j * (n - 1) / (k - 1))) for j in range(k)})


def volume_window(sample: np.ndarray, image: str, pct: list[tuple[float, float]], rng: random.Random) -> tuple[float, float]:
    """(lo, hi) of one volume: percentiles drawn from pct[0] / pct[1] over the voxels above the sample minimum
    (post_1), or lo = 0 and hi over the positive voxels (subtraction)."""
    p_lo, p_hi = rng.uniform(*pct[0]), rng.uniform(*pct[1])
    vals = sample[sample > 0] if image == "subtraction" else sample[sample > sample.min()]
    if vals.size == 0:
        raise ValueError("constant volume")
    lo = 0.0 if image == "subtraction" else float(np.percentile(vals, p_lo))
    hi = float(np.percentile(vals, p_hi))
    return lo, hi if hi > lo else lo + 1.0


def render_hash(p: dict) -> str:
    keys = ("image", "window_slices", "mri_percentiles", "seed_key")
    return hashlib.sha1(json.dumps({"v": RENDER_VERSION, **{k: p[k] for k in keys}}, sort_keys=True).encode()).hexdigest()[:10]


def _write_atomic(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    write(tmp)
    os.replace(tmp, path)


# ---- per-patient worker ---------------------------------------------------------------------------------------------
def process_patient(job: dict) -> tuple[dict | None, dict]:
    """Series checks, slice mapping, sampled slices and their PNGs for one patient (runs in a worker process)."""
    import pydicom
    p, stats = job["params"], Counter()
    idx = {}
    for role in ROLES:
        ix = index_series(Path(job["dirs"][role]), job["sops"][role])
        if "error" in ix:
            stats[f"skip:{role}_series_{ix['error']}"] += 1
            return None, dict(stats)
        if ix["instance_mismatch"]:
            stats["slices_instance_number_differs_from_mapping"] += ix["instance_mismatch"]
        idx[role] = ix
    pre, post = idx["pre"], idx["post_1"]
    why = pair_mismatch(pre, post, p["z_tol_mm"])
    if why:
        stats[f"skip:pre_post_{why}"] += 1
        return None, dict(stats)
    if inplane_offset(pre, post) > p["inplane_tol_mm"]:
        stats["pre_post_inplane_offset_kept"] += 1
    flips = display_flips(post["iop"])
    if flips is None:
        stats["skip:series_not_axial"] += 1
        return None, dict(stats)
    h, w = post["shape"]
    n_slices = len(post["slices"])
    r0, r1, c0, c1, s0, s1 = job["box"]
    if not (1 <= r0 <= r1 <= h and 1 <= c0 <= c1 <= w and 1 <= s0 <= s1 <= n_slices):
        stats["skip:box_outside_series"] += 1
        return None, dict(stats)
    z1, zn = post["slices"][1]["ipp"][2], post["slices"][n_slices]["ipp"][2]
    stats["slice_order:file_names_head_to_feet" if z1 > zn else "slice_order:file_names_feet_to_head"] += 1
    tag = display_tag(*flips)
    stats[f"display:{tag.strip('_') or 'as_stored'}"] += 1

    def pixels(role: str, n: int) -> np.ndarray:
        ds = pydicom.dcmread(Path(job["dirs"][role]) / idx[role]["slices"][n]["file"])
        return ds.pixel_array.astype(np.float32)

    def image(n: int) -> np.ndarray:
        return pixels("post_1", n) - pixels("pre", n) if p["image"] == "subtraction" else pixels("post_1", n)

    out_dir = Path(job["out_dir"]) / job["patient"] / job["uids"]["post_1"]
    rh = render_hash(p)
    wpath = out_dir / f"window_{rh}.json"
    window = None
    if wpath.exists():
        try:
            window = json.loads(wpath.read_text())["window"]
        except (OSError, ValueError, KeyError):
            window = None
    if window is None:
        sample = np.stack([image(n) for n in spread(n_slices, p["window_slices"])])
        rng = random.Random(f"{p['seed_key']}::{job['patient']}::{p['image']}")
        try:
            window = list(volume_window(sample, p["image"], p["mri_percentiles"], rng))
        except ValueError:
            stats["skip:constant_volume"] += 1
            return None, dict(stats)
        _write_atomic(wpath, lambda t: t.write_text(json.dumps({"window": window, "render_hash": rh})))
        stats["windows_computed"] += 1
    lo, hi = window
    slices = []
    for n in pick_slices(s0, s1, p["max_slices"], p["edge_frac"]):
        ipath = out_dir / f"s{n:03d}_{p['image']}{tag}_{rh}.png"
        if not ipath.exists():
            img = (np.clip((image(n) - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)
            arr = flip_image(img, *flips)
            _write_atomic(ipath, lambda t: Image.fromarray(arr).save(t))
            stats["slice_pngs_written"] += 1
        slices.append({"slice": n, "image": str(ipath), "file": post["slices"][n]["file"]})
    res = {"size": [w, h], "box": flip_box(box_xywh(r0, r1, c0, c1), (w, h), *flips), "slices": slices,
           "window": [lo, hi], "display": tag.strip("_") or "as_stored"}
    return res, dict(stats)


def _run(jobs: list[dict], workers: int):
    """(job, process_patient(job)) in job order; at most 2 x workers patients in flight, the rest cancelled on exit."""
    if workers <= 1:
        for job in jobs:
            yield job, process_patient(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(process_patient, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(process_patient, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


# ---- entry point ----------------------------------------------------------------------------------------------------
def _params(ctx: Context, mode: str) -> dict:
    a = ctx.args
    p = {"image": a.get("image", "post_1"), "edge_frac": float(a.get("edge_frac", 0.2)),
         "max_slices": int(a.get("max_slices", 5 if mode == "tumor" else 3)),
         "window_slices": int(a.get("window_slices", 24)),
         "mri_percentiles": [[float(x) for x in r] for r in a.get("mri_percentiles", [[0.0, 1.0], [99.0, 99.9]])],
         "z_tol_mm": float(a.get("z_tol_mm", 0.05)), "inplane_tol_mm": float(a.get("inplane_tol_mm", 0.5)),
         "seed_key": (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]}
    pct = p["mri_percentiles"]
    if p["image"] not in IMAGES:
        raise AdapterError(f"duke_breast_mri: adapter_args.image must be one of {IMAGES}")
    if not 0.0 <= p["edge_frac"] < 0.5 or p["max_slices"] < 1 or p["window_slices"] < 2:
        raise AdapterError("duke_breast_mri: need 0 <= edge_frac < 0.5, max_slices >= 1 and window_slices >= 2")
    if len(pct) != 2 or any(len(r) != 2 or not 0 <= r[0] <= r[1] <= 100 for r in pct) or pct[0][1] >= pct[1][0]:
        raise AdapterError("duke_breast_mri: mri_percentiles must be [[lo_min, lo_max], [hi_min, hi_max]] in 0-100")
    return p


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"duke_breast_mri: adapter_args.mode must be one of {MODES}, not {mode!r}")
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):                    # no official split: every patient is train/val
        return
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    label_values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    if mode == "tumor" and TUMOR not in natives:
        raise AdapterError(f"duke_breast_mri: {TUMOR!r} is not a label of {ctx.entry['id']}")
    if mode == "molecular_subtype" and (not label_values or set(label_values.values()) != natives):
        raise AdapterError("duke_breast_mri: molecular_subtype mode needs label_values naming exactly the entry's labels")
    params = _params(ctx, mode)
    boxes = read_boxes(ctx.raw / a.get("boxes_table", "_downloads/Annotation_Boxes.xlsx"))
    columns = {**CLINICAL_COLUMNS, **(a.get("clinical_columns") or {})}
    clinical, legends = read_clinical(ctx.raw / a.get("clinical_table", "_downloads/Clinical_and_Other_Features.xlsx"),
                                      a.get("clinical_sheet", "Data"), columns)
    if mode == "molecular_subtype" and parse_legend(legends["subtype"]) != label_values:
        raise AdapterError(f"duke_breast_mri: '{columns['subtype']}' legend {parse_legend(legends['subtype'])} differs "
                           f"from label_values {label_values}")
    for key in ("bilateral", "multifocal", "contralateral"):    # the filters read 0 = no, 1 = yes
        if {k: v for k, v in parse_legend(legends[key]).items() if k in ("0", "1")} != {"0": "no", "1": "yes"}:
            raise AdapterError(f"duke_breast_mri: unexpected '{columns[key]}' legend {legends[key]!r}")
    allow_path = DATA_ENGINE / a.get("series_allowlist", "fetch_lists/duke_breast_mri_series.json")
    assert_not_quarantined(allow_path)
    allow, unmatched = load_allowlist(allow_path)
    mapping = mapping_index(ctx.raw, a.get("mapping_table",
                                           "_downloads/Breast-Cancer-MRI-filepath_filename-mapping.xlsx"), ctx.stats)
    exclude = set(a.get("exclude_patients") or [])
    series_root = ctx.raw / a.get("series_root", "_fetch/tcia")
    out_dir = ctx.raw / "_derived" / "slices"
    exclude_bilateral = bool(a.get("exclude_bilateral", True))
    single_only = bool(a.get("single_lesion_only", True))
    jobs = []
    for pid in sorted(boxes):
        ctx.stats["patients:annotation_boxes"] += 1
        if pid in exclude:                         # before any file of the patient is read
            ctx.stats["skip:excluded_patient"] += 1
            continue
        row = clinical.get(pid)
        if row is None:
            ctx.stats["skip:no_clinical_row"] += 1
            continue
        det_ok, why = single_lesion_context(row)
        label = None
        if mode == "tumor":
            if single_only and not det_ok:
                ctx.stats[f"skip:not_single_lesion:{why}"] += 1
                continue
            label = TUMOR
        else:
            if exclude_bilateral and row.get("bilateral") == "1":
                ctx.stats["skip:bilateral"] += 1
                continue
            label = label_values.get(row.get("subtype") or "")
            if label is None:
                ctx.stats[f"skip:subtype_code:{row.get('subtype')}"] += 1
                continue
        roles = allow.get(pid, {})
        if set(roles) != set(ROLES):
            ctx.stats["skip:series_not_fetched_unmatched" if pid in unmatched else "skip:series_not_in_allowlist"] += 1
            continue
        bad = None
        for role, uid in roles.items():
            m = mapping.get(uid)
            if m is None or m.get("conflict"):
                bad = "series_not_in_mapping"
            elif m["role"] != role or m["patient"] != pid:
                bad = "mapping_role_mismatch"
            elif not (series_root / pid / uid / ".done").exists():
                bad = "series_not_downloaded"
            if bad:
                break
        if bad:
            ctx.stats[f"skip:{bad}"] += 1
            continue
        jobs.append({"patient": pid, "label": label, "detection_ok": det_ok, "box": boxes[pid],
                     "subtype_code": row.get("subtype"), "uids": dict(roles),
                     "dirs": {r: str(series_root / pid / u) for r, u in roles.items()},
                     "sops": {r: mapping[u]["slices"] for r, u in roles.items()},
                     "params": params, "out_dir": str(out_dir)})
    ctx.stats["patients:jobs"] = len(jobs)
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", 8))))
    for job, (res, st) in _run(jobs, workers):
        ctx.stats.update(st)
        if res is None:
            continue
        pid, label = job["patient"], job["label"]
        ctx.stats["patients:with_records"] += 1
        ctx.stats[f"patients:{label}"] += 1
        rel = (series_root / pid / job["uids"]["post_1"]).relative_to(ctx.raw).as_posix()
        for sl in res["slices"]:
            relpath = f"{rel}/{sl['file']}" + ("#subtraction" if params["image"] == "subtraction" else "")
            extra = {"series_uid": job["uids"]["post_1"], "pre_series_uid": job["uids"]["pre"], "slice": sl["slice"],
                     "slice_range": list(job["box"][4:]), "box_3d": list(job["box"]), "display": res["display"],
                     "window": res["window"], "image_kind": params["image"], "detection_ok": job["detection_ok"]}
            if mode == "tumor":
                rec = ctx.record(Path(sl["image"]), relpath, "train", group_override=pid, labels=[TUMOR],
                                 boxes=[res["box"]], box_labels=[TUMOR], count=None, size=res["size"])
            else:
                rec = ctx.record(Path(sl["image"]), relpath, "train", group_override=pid, labels=[label],
                                 count=None, size=res["size"])
                extra.update(subtype_code=job["subtype_code"], tumor_box=res["box"])
            rec.update(extra)
            yield rec
