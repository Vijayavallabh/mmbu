"""León NCCT stroke adapter (download_group leon_ncct_stroke): entry leon_ncct_stroke, role msv_ood (evaluation only,
never trained on; build_shards refuses it).

Layout (Zenodo record 21162781: 'NCCT Images.zip' was fetched 2026-10-24 by data_engine.download with its md5 equal to the
registry ref, extracted and deleted; all 7,966 extracted files re-read 2026-10-25) under
<raw> = /home/prachh/work/mmbu/raw/leon_ncct_stroke:
  NCCT Images/<PPPPPP>_<N>.jpg   7,965 JPEGs: 99 six-digit patient codes 000001-000099 and a slice index N from 1 (no zero
                                 padding, contiguous in every patient) that runs from the skull base to the vertex (most
                                 series start at the foramen magnum or the upper neck). Each file is 8-bit RGB with
                                 R = G = B, in one of 22 frame sizes (649-1608 x 413-893 px), with a JFIF header only (no
                                 EXIF, ICC profile or comment). No burned-in text was seen.
  NCCT Images/CAULE-ANOM.xlsx    one sheet 'Hoja1'. Row 1 holds only B1 = 'CLASS'. Rows 2-7966 give column A = the image
                                 id '<PPPPPP>_<N>' (text) and column B = the class code (adapter_args.table).

Labels: column B holds numeric class codes. The single-class codes '1', '2', '3' and '4' are the entry's natives,
verbatim. '1.2' (54 rows), '1.4' (18) and '2.4' (69) name two classes on one slice: in a Spanish-locale sheet the
comma typed in '2,4' becomes a decimal point. Those slices are skipped (skip:multi_label:<code>), because an ungrounded
row carries exactly one label. Any other value raises before an image is opened. The authors do not document what the
codes mean: the registry targets ('1' posterior ischemic stroke, '2' anterior ischemic stroke, '3' no stroke, '4'
hemorrhagic stroke) are a reading derived from the table and the images, and the registry labels' provenance gives the
evidence.

Join: a JPEG is matched to the table row with exactly its id. A file without a row is skipped (skip:no_table_row). On
disk, the table lists 000036_28..35, whose files do not exist (patient 36 has 27 files), and omits 000037_28..35, whose
files do exist (patient 37 has 35). The images confirm the exact join for slices 1-27 of both patients: patient 37's
lesion rows 11-17 match a visible lesion on 37's own slices, and 36's slices are normal. The 8 unmatched rows are counted
(table_rows_without_file) and never applied to other files.

Patient-level rules (adapter_args; each named patient must exist, otherwise the adapter raises):
  exclude_patients   {patient: reason}: patients whose labels cannot be trusted. None of their files is opened
                     (skip:excluded_patient:<p>). 000019 interleaves two series: its odd slices 1-73 are byte-identical
                     to patient 000041's slices 1-37, and its single lesion range (code 1 on files 43-109) spans both
                     series, so it contradicts 000041's labels for the same images. 000029 is a second study of the
                     person in 000030 (same calcifications, skull and ventricles; 34 vs 28 slices, other frame size).
                     Every row of 000029 says code 3, although its slices show the right occipital infarct that
                     000030's rows 10-17 label code 1. 000046's only lesion range (code 2, slices 7-11) shows
                     bilateral cerebellar infarcts; every other cerebellar lesion seen carries code 1. 000099's
                     slices 11-27 show large hyperdense haematomas under codes 1.2 and 2 (000089's similar picture
                     is code 4).
  duplicate_series   {copy: original}: one study exported under two patient codes, with slice n of the copy showing
                     slice n of the original. The two series must have equal lengths, and every slice pair must match
                     (both blank, or a head-crop thumbnail correlation of at least copy_min_corr); otherwise the
                     adapter raises. Copy slices are never emitted (skip:duplicate_series_copy:<copy>). An original
                     slice whose copy carries another label is dropped as well
                     (skip:duplicate_series_label_conflict:<original>).
Every other exact pixel duplicate between two patients raises (an undocumented copy). Within one patient, the first
copy in slice order is kept and the others are skipped (skip:duplicate_image).

Images: a uniform frame (every pixel equal: blank exports past the vertex or between series) is skipped
(skip:blank_image). msv_ok is False when the slice shows (almost) no brain: bone caps above the brain, the lowest neck
slices and near-empty frames. The measure is the largest connected soft-tissue region (grey SOFT_LO..SOFT_HI-1 after a
3x3 opening) at least DEEP_PX px inside the head outline (the holes-filled largest region of grey above HEAD_LO), at
longest side TISSUE_SIDE px. msv_ok is False below min_tissue_ratio of the largest such region in the same patient's
series. The depth leaves out the scalp, which would otherwise read as tissue on a bone cap. Such slices are still
emitted with their labels, but build_msv never asks about them (the context sentence says the slice shows the brain).
No rule reads a label except the multi-label skip and the copy label-conflict check.

Splits and groups: there is no official split, so every record is official 'train' (core split_default; no
split_from). role msv_ood means the MSV builder uses every record, whatever its group-hash side. The group is the
six-digit patient code; copies and the excluded second study are never emitted, so each person keeps one group. No
other registry entry holds these patients.

Records: one per kept slice. image = the raw JPEG, labels = [code], size = [w, h], plus patient (the six-digit code),
slice (N) and msv_ok. There are no boxes or masks (the entry has one ungrounded classification task).
"""
from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

NAME = re.compile(r"^(?P<p>\d{6})_(?P<n>[1-9]\d*)\.jpg$")
ID = re.compile(r"^(?P<p>\d{6})_(?P<n>[1-9]\d*)$")
MULTI = re.compile(r"^\d(?:[.,]\d)+$")
SOFT_LO, SOFT_HI = 40, 230          # soft-tissue grey band of the exported brain-window JPEGs
HEAD_LO = 15                        # grey above this is the head; air and the black frame are 0-15
TISSUE_SIDE = 256                   # tissue measure at this longest side (scale-free: ratios within one series)
DEEP_PX = 12                        # soft tissue counts only this far (px at TISSUE_SIDE) inside the head outline
THUMB = 48

_M = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PR = "http://schemas.openxmlformats.org/package/2006/relationships"


# ---- names, ids, codes ---------------------------------------------------------------------------------------------
def parse_name(name: str) -> tuple[str, int]:
    """'000001_10.jpg' -> ('000001', 10). Any other name raises."""
    m = NAME.match(name)
    if not m:
        raise AdapterError(f"leon_ncct_stroke: unexpected file name {name!r} (expected '<6 digits>_<slice>.jpg')")
    return m.group("p"), int(m.group("n"))


def parse_id(value: str) -> tuple[str, int]:
    """'000001_10' (table column A) -> ('000001', 10). Any other value raises."""
    m = ID.match(str(value).strip())
    if not m:
        raise AdapterError(f"leon_ncct_stroke: unexpected image id {value!r} in the label table")
    return m.group("p"), int(m.group("n"))


def classify_code(code: str, natives: set[str]) -> tuple[str | None, str | None]:
    """(native, None) for a single-class code, (None, 'skip:multi_label:<code>') for a code naming two or more classes
    ('2.4' = classes 2 and 4). Any other value, including a multi-class code with a digit outside the natives, raises."""
    c = str(code).strip()
    if c in natives:
        return c, None
    if MULTI.match(c):
        digits = re.split(r"[.,]", c)
        if all(d in natives for d in digits) and len(set(digits)) == len(digits):
            return None, f"skip:multi_label:{c}"
    raise AdapterError(f"leon_ncct_stroke: class code {code!r} is neither a native {sorted(natives)} nor a "
                       "multi-class code of them")


def patient_code(value) -> str:
    s = str(value).strip()
    if not re.fullmatch(r"\d{6}", s):
        raise AdapterError(f"leon_ncct_stroke: {value!r} is not a six-digit patient code")
    return s


def exclude_patients(args: dict) -> dict[str, str]:
    """adapter_args.exclude_patients {patient: reason} -> {six-digit code: reason}. A list or a missing reason raises."""
    raw = args.get("exclude_patients") or {}
    if not isinstance(raw, dict):
        raise AdapterError("leon_ncct_stroke: exclude_patients must map each patient code to the reason it is excluded")
    out = {}
    for k, v in raw.items():
        if not str(v or "").strip():
            raise AdapterError(f"leon_ncct_stroke: exclude_patients {k!r} gives no reason")
        out[patient_code(k)] = str(v).strip()
    return out


def duplicate_series(args: dict) -> dict[str, str]:
    """{copy: original}; a chain, a self-copy or an original that is also a copy raises."""
    m = {patient_code(k): patient_code(v) for k, v in (args.get("duplicate_series") or {}).items()}
    if any(k == v or v in m for k, v in m.items()):
        raise AdapterError(f"leon_ncct_stroke: duplicate_series {m} must map copies onto originals that are no copies")
    return m


# ---- label table ---------------------------------------------------------------------------------------------------
def _col(ref: str) -> str:
    m = re.match(r"[A-Z]+", ref or "")
    if not m:
        raise AdapterError(f"leon_ncct_stroke: cell without a column reference ({ref!r})")
    return m.group(0)


def read_sheet(path: Path) -> list[tuple[int, dict[str, str]]]:
    """(row number, {column letter: cell text}) for every row of the first worksheet. Shared and inline strings give
    their text and numeric cells their stored value verbatim ('3', '2.4'), stripped; empty cells are left out.
    openpyxl is not a project dependency."""
    with zipfile.ZipFile(path) as z:
        sheet = ET.fromstring(z.read("xl/workbook.xml")).find(f"{{{_M}}}sheets/{{{_M}}}sheet")
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels")).findall(f"{{{_PR}}}Relationship")
        target = next(r.get("Target") for r in rels if r.get("Id") == sheet.get(f"{{{_R}}}id"))
        part = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            shared = ["".join(t.text or "" for t in si.iter(f"{{{_M}}}t"))
                      for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{{{_M}}}si")]
        rows = []
        for r in ET.fromstring(z.read(part)).iter(f"{{{_M}}}row"):
            cells: dict[str, str] = {}
            for c in r.findall(f"{{{_M}}}c"):
                t, v = c.get("t"), c.find(f"{{{_M}}}v")
                if t == "s":
                    val = shared[int(v.text)]
                elif t == "inlineStr":
                    val = "".join(x.text or "" for x in c.iter(f"{{{_M}}}t"))
                else:
                    val = v.text if v is not None else ""
                val = (val or "").strip()
                if val:
                    cells[_col(c.get("r"))] = val
            rows.append((int(r.get("r")), cells))
    return rows


def read_table(path: Path, spec: dict) -> dict[str, str]:
    """{image id: class code} from the label table. spec: {id_col, label_col, header}: the first row must hold `header`
    in label_col and nothing in id_col. A missing id or code, a malformed id or an id listed twice raises."""
    id_col, label_col, header = spec.get("id_col", "A"), spec.get("label_col", "B"), spec.get("header", "CLASS")
    rows = read_sheet(path)
    if not rows or rows[0][1].get(label_col) != header or rows[0][1].get(id_col):
        raise AdapterError(f"leon_ncct_stroke: {path.name}: row 1 must hold only {header!r} in column {label_col}")
    out: dict[str, str] = {}
    for num, cells in rows[1:]:
        if set(cells) - {id_col, label_col}:
            raise AdapterError(f"leon_ncct_stroke: {path.name} row {num}: unexpected columns {sorted(cells)}")
        if not cells:
            continue
        if id_col not in cells or label_col not in cells:
            raise AdapterError(f"leon_ncct_stroke: {path.name} row {num}: missing id or class ({cells})")
        p, n = parse_id(cells[id_col])
        key = f"{p}_{n}"
        if key in out:
            raise AdapterError(f"leon_ncct_stroke: {path.name}: image id {key} is listed twice")
        out[key] = cells[label_col]
    if not out:
        raise AdapterError(f"leon_ncct_stroke: {path.name}: no labelled rows")
    return out


# ---- images --------------------------------------------------------------------------------------------------------
def tissue_area(gray: np.ndarray) -> int:
    """Pixels of the largest connected soft-tissue region (grey SOFT_LO..SOFT_HI-1 after a 3x3 opening) at least DEEP_PX
    px inside the head outline (the holes-filled largest region of grey above HEAD_LO), measured at longest side
    TISSUE_SIDE. Bone caps (the scalp lies outside the depth), air and near-empty frames give (almost) 0; slices
    through the brain give the brain's area."""
    h, w = gray.shape
    s = min(1.0, TISSUE_SIDE / max(h, w))
    g = gray if s == 1.0 else np.asarray(Image.fromarray(gray).resize((max(1, round(w * s)), max(1, round(h * s))),
                                                                      Image.BILINEAR))
    lab, n = ndi.label(g > HEAD_LO)
    if not n:
        return 0
    head = ndi.binary_fill_holes(lab == int(np.bincount(lab.ravel())[1:].argmax()) + 1)
    deep = ndi.distance_transform_edt(head) >= DEEP_PX
    soft = ndi.binary_opening((g >= SOFT_LO) & (g < SOFT_HI), structure=np.ones((3, 3), bool)) & deep
    lab, n = ndi.label(soft)
    return int(np.bincount(lab.ravel())[1:].max()) if n else 0


def head_thumb(gray: np.ndarray) -> np.ndarray | None:
    """Zero-mean unit-norm THUMB x THUMB thumbnail of the head's bounding box (pixels > 20), or None for a frame with
    almost nothing in it. Equal for the same slice exported at another frame size or zoom."""
    ys, xs = np.nonzero(gray > 20)
    if ys.size < 50:
        return None
    crop = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    t = np.asarray(Image.fromarray(crop).resize((THUMB, THUMB), Image.BILINEAR), dtype=np.float32).ravel()
    t -= t.mean()
    nrm = float(np.linalg.norm(t))
    return t / nrm if nrm > 0 else None


@dataclass
class Scan:
    size: tuple[int, int]
    mode: str
    blank: bool
    pixels: str                      # sha1 of mode, size and decoded pixels
    tissue: int
    thumb: np.ndarray | None


def scan_image(path: Path, want_thumb: bool = False) -> Scan:
    """Decode one JPEG completely (a truncated file raises) and measure it."""
    with Image.open(path) as im:
        if im.format != "JPEG" or im.mode not in ("RGB", "L"):
            raise AdapterError(f"leon_ncct_stroke: {path.name} is {im.format} {im.mode}, expected an 8-bit JPEG")
        im.load()
        size, mode = im.size, im.mode
        digest = hashlib.sha1(f"{mode}|{size}|".encode() + im.tobytes()).hexdigest()
        gray = np.asarray(im.convert("L"))
    blank = int(gray.min()) == int(gray.max())
    return Scan(size, mode, blank, digest, 0 if blank else tissue_area(gray),
                head_thumb(gray) if want_thumb and not blank else None)


def same_slice(a: Scan, b: Scan, min_corr: float) -> bool:
    """Two scans show the same slice: both blank, both near-empty (no thumbnail), or thumbnails correlating at least
    min_corr."""
    if a.blank or b.blank:
        return a.blank and b.blank
    if a.thumb is None or b.thumb is None:
        return a.thumb is None and b.thumb is None
    return float(a.thumb @ b.thumb) >= min_corr


# ---- record iteration ----------------------------------------------------------------------------------------------
def list_files(img_dir: Path, table_name: str) -> list[tuple[str, str, int]]:
    """(file name, patient, slice) of every JPEG in patient / slice order. Any other file except the label table, or a
    subfolder, raises."""
    out = []
    for f in img_dir.iterdir():
        if f.name == table_name:
            continue
        if not f.is_file():
            raise AdapterError(f"leon_ncct_stroke: unexpected folder {f.name!r} in {img_dir.name}")
        p, n = parse_name(f.name)
        out.append((f.name, p, n))
    if not out:
        raise AdapterError(f"leon_ncct_stroke: no JPEGs in {img_dir}")
    return sorted(out, key=lambda t: (t[1], t[2]))


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    assert_not_quarantined(ctx.raw)
    img_dir = ctx.raw / a.get("root", "NCCT Images")
    spec = a.get("table") or {}
    table_path = ctx.raw / spec.get("path", "NCCT Images/CAULE-ANOM.xlsx")
    for p in (img_dir, table_path):
        assert_not_quarantined(p)
    if not table_path.is_file():
        raise AdapterError(f"leon_ncct_stroke: label table {table_path} is missing")
    table = read_table(table_path, spec)
    for code, k in sorted(Counter(table.values()).items()):
        ctx.stats[f"table:code:{code}"] = k
        classify_code(code, natives)                             # stop on any unmapped value before reading images
    ctx.stats["table:rows"] = len(table)

    files = list_files(img_dir, table_path.name)
    by_patient: dict[str, list[tuple[str, int]]] = {}
    for name, p, n in files:
        by_patient.setdefault(p, []).append((name, n))
    ctx.stats["files"] = len(files)
    ctx.stats["patients_on_disk"] = len(by_patient)
    stems = {name[:-4] for name, _, _ in files}
    ctx.stats["table_rows_without_file"] = len(set(table) - stems)

    excluded, copies = exclude_patients(a), duplicate_series(a)
    for p in sorted(set(excluded) | set(copies) | set(copies.values())):
        if p not in by_patient:
            raise AdapterError(f"leon_ncct_stroke: adapter_args names patient {p}, which has no files")
    if set(excluded) & (set(copies) | set(copies.values())):
        raise AdapterError("leon_ncct_stroke: a patient is both excluded and part of duplicate_series")
    min_corr = float(a.get("copy_min_corr", 0.98))
    min_ratio = float(a.get("min_tissue_ratio", 0.02))
    thumbs_for = set(copies) | set(copies.values())

    scans: dict[str, Scan] = {}
    splits: dict[str, str] = {}
    for name, p, n in files:
        relpath = f"{img_dir.name}/{name}"
        split = ctx.official_split(relpath)                      # no official split: 'train' (split_default)
        if not ctx.usable(split):                                # decided from the name, before the file is opened
            continue
        if p in excluded:
            ctx.stats[f"skip:excluded_patient:{p}"] += 1
            continue
        path = img_dir / name
        assert_not_quarantined(path)
        s = scan_image(path, want_thumb=p in thumbs_for)
        scans[name], splits[name] = s, split
        ctx.stats[f"image:{s.mode}:{s.size[0]}x{s.size[1]}"] += 1

    conflicts: set[str] = set()                                  # original file names dropped for a copy label conflict
    for copy, orig in sorted(copies.items()):
        sc, so = by_patient[copy], by_patient[orig]
        if [n for _, n in sc] != [n for _, n in so]:
            raise AdapterError(f"leon_ncct_stroke: duplicate_series {copy} -> {orig}: slice lists differ "
                               f"({len(sc)} vs {len(so)} files)")
        for (cname, n), (oname, _) in zip(sc, so):
            if cname not in scans or oname not in scans:
                continue
            if not same_slice(scans[cname], scans[oname], min_corr):
                raise AdapterError(f"leon_ncct_stroke: duplicate_series {copy} -> {orig}: slice {n} differs")
            if table.get(cname[:-4]) != table.get(oname[:-4]):
                conflicts.add(oname)

    tissue_max: dict[str, int] = {}
    for name, s in scans.items():
        p = name[:6]
        tissue_max[p] = max(tissue_max.get(p, 0), s.tissue)

    kept: list[tuple[str, str, int, str]] = []                   # (file name, patient, slice, native)
    for name, p, n in files:
        if name not in scans:
            continue
        stem = name[:-4]
        if stem not in table:
            ctx.stats["skip:no_table_row"] += 1
            continue
        if p in copies:
            ctx.stats[f"skip:duplicate_series_copy:{p}"] += 1
            continue
        if name in conflicts:
            ctx.stats[f"skip:duplicate_series_label_conflict:{p}"] += 1
            continue
        if scans[name].blank:
            ctx.stats["skip:blank_image"] += 1
            continue
        native, why = classify_code(table[stem], natives)
        if native is None:
            ctx.stats[why] += 1
            continue
        kept.append((name, p, n, native))

    first: dict[str, tuple[str, str]] = {}                       # pixel digest -> (file name, patient)
    unique = []
    for name, p, n, native in kept:
        prev = first.setdefault(scans[name].pixels, (name, p))
        if prev[0] == name:
            unique.append((name, p, n, native))
        elif prev[1] != p:
            raise AdapterError(f"leon_ncct_stroke: {name} is a pixel copy of {prev[0]} (another patient); "
                               "document the copy in adapter_args.duplicate_series or exclude_patients")
        else:
            ctx.stats["skip:duplicate_image"] += 1

    patients: dict[str, set[str]] = {}
    for name, p, n, native in unique:
        s = scans[name]
        ok = tissue_max[p] > 0 and s.tissue / tissue_max[p] >= min_ratio
        if not ok:
            ctx.stats["msv_ok_false:no_brain_tissue"] += 1
        patients.setdefault(native, set()).add(p)
        yield ctx.record(img_dir / name, f"{img_dir.name}/{name}", splits[name], labels=[native], size=list(s.size),
                         group_override=p, patient=p, slice=n, msv_ok=ok)
    for native, ps in sorted(patients.items()):
        ctx.stats[f"label_patients:{native}"] = len(ps)
    ctx.stats["groups"] = len({p for ps in patients.values() for p in ps})
