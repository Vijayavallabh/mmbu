"""OLIVES adapter (download_group olives): one module for the eight OLIVES registry entries. adapter_args.mode selects
the label space, and each entry emits only its own labels:
  biomarker      olives_irhrf, olives_pavf, olives_favf, olives_irf, olives_drt_me, olives_vitreous_debris: one record per
                 labelled B-scan row of the biomarker table, label = label_values[<label_col cell>]; a blank cell is
                 skipped, and so is a positive cell whose exclusive_with column is positive in the same row;
  oct_diagnosis  olives_oct_diagnosis: the labelled B-scans of the first labelled visit of every study eye (an eye of
                 the all-scans table, see Study eyes) with 'Scan (n/49)' inside adapter_args.slices, label =
                 label_values[<trial folder>] (the trial cohort of the eye);
  nir_diagnosis  olives_nir_diagnosis: the near-infrared fundus image of every Visit/Eye folder listed in the all-scans
                 table, label as above.

Layout (verified on disk 2026-10-19) under <raw> = /home/prachh/work/mmbu/raw/olives:
  OLIVES_Dataset_Labels/ml_centric_labels/Biomarker_Clinical_Data_Images.csv (byte-identical copy in full_labels/):
      9,408 rows. Columns 'Path (Trial/Arm/Folder/Visit/Eye/Image Name)', 'Scan (n/49)', the 16 biomarker columns (cells
      '0', '1' or blank), Eye_ID, BCVA, CST, Patient_ID. 192 volumes = 96 eyes x 2 labelled visits (the first and the
      last), each holding Scan 1..49 once; the image index in the file name is Scan - 1. 87 Patient_IDs: 78 patients
      with one eye and 9 TREX-DME patients with both eyes (each eye in its own arm folder); no patient is in both trials.
  OLIVES_Dataset_Labels/ml_centric_labels/Clinical_Data_Images.xlsx: 78,185 rows (File_Path, BCVA, CST, Eye_ID,
      Patient_ID), every B-scan of the 1,594 Visit/Eye folders of the 96 study eyes (read by oct_diagnosis and
      nir_diagnosis).
  OLIVES/TREX_DME.zip (19.5 GB, 96,051 files under 'TREX DME/') and OLIVES/Prime_FULL.zip (14.4 GB, 66,813 files under
      'Prime_FULL/'): the inner archives of the record's OLIVES.zip. download.py extracts OLIVES.zip one level; the inner
      archives are never extracted whole. Trees: 'TREX DME/<arm GILA|Monthly|TREX>/<folder>/<Vn>/<OD|OS>/' and
      'Prime_FULL/<folder>/<Wn>/<OD|OS>/' (adapter_args.path_depth counts these components plus the file name). Each
      Visit/Eye folder holds the B-scans (504 x 496 8-bit grey TIFF; a few volumes are JPEG or PNG) and one near-infrared
      fundus image 'fundus_<eye>_<visit>.tif' (768 x 768 8-bit grey, a 200 um scale bar and no scan-line overlay), often
      with a volume_*.npy. The archives also hold folders that no table lists (fellow eyes, repeat acquisitions such as
      '.../V13/OD 2/'), RGB re-encodings of the fundus image (PRIME 'fundus_<visit>.tif|.png', TREX '*_001.tif') and
      .npy stacks; none of these is read.
  All 9,408 labelled paths and all 78,185 all-scans paths exist in the archives. Nothing in the record is test material
  (no split files; the VIP Cup 2023 test sets are separate Zenodo records and were never downloaded).

Study eyes: the two tables agree on 95 of the 96 eyes. For PRIME patient 79 (folder 02-016) the biomarker table's paths
name the right eye (W0/OD, W52/OD) while the all-scans table lists the left eye (W0-W52/OS); both carry the same Eye_ID,
BCVA and CST, and full_labels/OCT-DR.xlsx (sheets Demographics, Data, CST, BCVA, DRSS) names OS as the study eye. The
archive holds distinct images in both folders (the optic disc sits on the anatomically correct side in each), and the
grades match the OD images, not the OS ones: the OS B-scans of W0 show large intraretinal cysts and clustered
hyperreflective foci at Scans 38 and 42 that the table marks as absent (IRF is marked on Scans 29-30 only, DRT/ME
nowhere). So the 98 rows are fellow-eye grades of the images at their own paths: the biomarker entries keep them as they
are, while oct_diagnosis, whose label is the cohort of the study eye, skips label-table eyes that the all-scans table
does not list (skip:not_study_eye). nir_diagnosis takes its folders from the all-scans table, i.e. the OS study eye.

Images: a member named by a table is read from its inner zip (zipfile checks the CRC) and written once, by atomic rename,
to <raw>/_derived/images/<relpath>, shared by every entry. A TIFF member is stored as a lossless PNG named
'<relpath>.png' (the 8-bit pixels unchanged, about 40% smaller than the uncompressed TIFF, and data_engine.compact then
copies its bytes unchanged); JPEG and PNG members keep their bytes and name. The record's relpath stays the archive
member path.

Splits and groups: there is no official split, so every record is official train (core split_default) and the
train/holdout side is core's group hash of the Patient_ID, keyed by the download group: all eight entries hold out the
same patients, and both eyes of a patient stay on one side. The Patient_ID is normalised to a bare integer string
('61', never '61.0'), so the CSV-based and the xlsx-based entries name every patient identically. No other registry entry
holds OLIVES patients, so there is no holdout_namespace.

Duplicates: within one eye, a file byte-identical (zip CRC-32 and size) to one already emitted for an earlier visit is
skipped (skip:identical_to_earlier_visit). On disk this removes two repeated fundus images (PRIME Patient 61 W12 = W8,
TREX-DME 0203GOS V12 = V11); no labelled B-scan repeats.
"""
from __future__ import annotations

import csv
import io
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

MODES = ("biomarker", "oct_diagnosis", "nir_diagnosis")
PATH_COL = "Path (Trial/Arm/Folder/Visit/Eye/Image Name)"
SCAN_COL = "Scan (n/49)"
PATIENT_COL = "Patient_ID"
XLSX_PATH_COL = "File_Path"
SCANS = 49
VISIT = re.compile(r"^[VW](\d+)$")
EYES = ("OD", "OS")
KEEP_BYTES = {".jpg", ".jpeg", ".png"}     # members stored with their own bytes; any other image becomes a lossless PNG

_M = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PR = "http://schemas.openxmlformats.org/package/2006/relationships"


# ---- paths, patients, visits ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class OlivesPath:
    """One image path of the label tables, e.g. '/TREX DME/GILA/0201GOD/V1/OD/TREXJ_000000.tif'."""
    trial: str            # 'TREX DME' | 'Prime_FULL'
    eye_dir: str          # '<trial>/(<arm>/)<folder>': one eye of one patient
    visit: str            # 'V1' ... (TREX DME), 'W0' ... (Prime_FULL)
    eye: str              # 'OD' | 'OS'
    name: str             # image file name

    @property
    def visit_dir(self) -> str:
        return f"{self.eye_dir}/{self.visit}/{self.eye}"

    @property
    def relpath(self) -> str:
        return f"{self.visit_dir}/{self.name}"

    @property
    def eye_key(self) -> tuple[str, str]:
        return self.eye_dir, self.eye


def parse_path(path: str, depths: dict[str, int]) -> OlivesPath:
    """Split a label-table path; `depths` gives the component count per trial folder (TREX DME has an arm level)."""
    parts = path.strip().lstrip("/").split("/")
    if parts[0] not in depths:
        raise AdapterError(f"olives: unknown trial folder in {path!r} (known: {sorted(depths)})")
    if len(parts) != int(depths[parts[0]]) or not all(parts):
        raise AdapterError(f"olives: {path!r} does not have {depths[parts[0]]} path components")
    *eye_dir, visit, eye, name = parts
    if not VISIT.match(visit) or eye not in EYES:
        raise AdapterError(f"olives: unexpected visit or eye folder in {path!r}")
    return OlivesPath(parts[0], "/".join(eye_dir), visit, eye, name)


def visit_number(visit: str) -> int:
    """'V1' -> 1, 'W104' -> 104 (TREX-DME visit number, PRIME study week)."""
    m = VISIT.match(visit)
    if not m:
        raise AdapterError(f"olives: unexpected visit folder {visit!r}")
    return int(m.group(1))


def patient_key(value) -> str:
    """Patient_ID cell -> bare integer string: '61', '61.0' and ' 61 ' all give '61' (one patient, one group)."""
    s = str(value).strip()
    try:
        f = float(s)
    except ValueError:
        raise AdapterError(f"olives: Patient_ID {value!r} is not a number") from None
    if not f.is_integer() or f < 0:
        raise AdapterError(f"olives: Patient_ID {value!r} is not a non-negative integer")
    return str(int(f))


def first_visits(paths: Iterable[OlivesPath]) -> dict[tuple[str, str], str]:
    """(eye_dir, eye) -> the eye's earliest visit folder among `paths`."""
    out: dict[tuple[str, str], str] = {}
    for p in paths:
        cur = out.get(p.eye_key)
        if cur is None or visit_number(p.visit) < visit_number(cur):
            out[p.eye_key] = p.visit
    return out


def eye_patients(items: Iterable[tuple[OlivesPath, str]], source: str) -> dict[tuple[str, str], str]:
    """(eye_dir, eye) -> patient key; an eye listed under two patients raises."""
    out: dict[tuple[str, str], str] = {}
    for p, pid in items:
        if out.setdefault(p.eye_key, pid) != pid:
            raise AdapterError(f"olives: {source}: eye {p.eye_dir}/{p.eye} has Patient_IDs {out[p.eye_key]} and {pid}")
    return out


# ---- tables --------------------------------------------------------------------------------------------------------
def read_csv_table(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [{(k or "").strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


def _col(ref: str | None, fallback: int) -> int:
    if not ref:
        return fallback
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path: Path) -> list[dict[str, str]]:
    """Rows of the first worksheet as {header: cell text} (shared/inline strings and numbers, stripped). openpyxl is not
    a project dependency."""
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
            cells: dict[int, str] = {}
            for c in r.findall(f"{{{_M}}}c"):
                t, v = c.get("t"), c.find(f"{{{_M}}}v")
                if t == "s":
                    val = shared[int(v.text)]
                elif t == "inlineStr":
                    val = "".join(x.text or "" for x in c.iter(f"{{{_M}}}t"))
                else:
                    val = v.text if v is not None else ""
                cells[_col(c.get("r"), max(cells, default=-1) + 1)] = (val or "").strip()
            if cells:
                rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
    if not rows:
        return []
    header = rows[0]
    return [dict(zip(header, row + [""] * (len(header) - len(row)))) for row in rows[1:]]


def require_columns(rows: list[dict], columns: Iterable[str], name: str) -> None:
    missing = [c for c in columns if rows and c not in rows[0]]
    if not rows or missing:
        raise AdapterError(f"olives: {name}: {'no rows' if not rows else f'missing columns {missing}'}")


# ---- labels --------------------------------------------------------------------------------------------------------
def biomarker_label(row: dict, column: str, values: dict[str, str], exclusive: Iterable[str] = (),
                    positive: str = "1") -> tuple[str | None, str | None]:
    """(native, None) or (None, stats key). A cell outside label_values (blank in the table) is skipped; so is a
    positive cell when an exclusive_with column of the same row is positive as well (contradictory grading)."""
    v = (row.get(column) or "").strip()
    if v not in values:
        return None, f"skip:label_value:{v or 'blank'}"
    if v == positive and any((row.get(c) or "").strip() == positive for c in exclusive):
        return None, "skip:exclusive_with_conflict"
    return values[v], None


# ---- images: members of the inner trial zips -----------------------------------------------------------------------
def derived_name(relpath: str) -> str:
    """File name under the derived image root for an archive member: JPEG and PNG members keep their name (and bytes);
    any other member (the TIFF B-scans and fundus images) is stored as a lossless PNG named '<relpath>.png'."""
    return relpath if Path(relpath).suffix.lower() in KEEP_BYTES else f"{relpath}.png"


def store_member(data: bytes, out: Path, to_png: bool) -> None:
    """Write one member's image to `out` through a temporary file and an atomic rename: re-encoded as a lossless PNG
    (to_png; a single-frame image only) or byte for byte."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    try:
        if to_png:
            with Image.open(io.BytesIO(data)) as im:
                if getattr(im, "n_frames", 1) != 1:
                    raise AdapterError(f"olives: {out.name}: {im.n_frames} frames, expected one image")
                im.load()
                im.save(tmp, format="PNG")
        else:
            tmp.write_bytes(data)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


class TrialArchives:
    """Image access for the label-table paths. download.py extracts OLIVES.zip one level, to the inner trial zips; their
    members are read here and written once to <out_root>/<derived_name(relpath)> (atomic rename), where every entry
    shares them. spec: {trial folder: {zip: <path under raw>, root: <member-name prefix of that trial's tree>}}."""

    def __init__(self, raw: Path, spec: dict, out_root: Path):
        self.out_root = out_root
        self.zips: dict[str, zipfile.ZipFile] = {}
        self.index: dict[str, dict[str, zipfile.ZipInfo]] = {}
        for trial, s in (spec or {}).items():
            zp = raw / s["zip"]
            assert_not_quarantined(zp)
            if not zp.is_file():
                raise AdapterError(f"olives: inner archive {zp} for trial {trial!r} is missing")
            z = zipfile.ZipFile(zp)
            root = s.get("root", "")
            idx = {}
            for info in z.infolist():
                name = info.filename.replace("\\", "/")
                if not info.is_dir() and name.startswith(root):
                    idx[name[len(root):]] = info
            if not idx:
                raise AdapterError(f"olives: no member of {zp.name} starts with {root!r}")
            self.zips[trial], self.index[trial] = z, idx

    def info(self, p: OlivesPath) -> zipfile.ZipInfo | None:
        if p.trial not in self.index:
            raise AdapterError(f"olives: no archive configured for trial {p.trial!r}")
        return self.index[p.trial].get(p.relpath[len(p.trial) + 1:])

    def folder_files(self, trial: str, depth: int) -> dict[str, list[str]]:
        """'<trial>/.../<Visit>/<Eye>' -> file names directly inside it, for the members `depth` components deep."""
        out: dict[str, list[str]] = defaultdict(list)
        for rest in self.index[trial]:
            parts = rest.split("/")
            if len(parts) == depth - 1:
                out[f"{trial}/{'/'.join(parts[:-1])}"].append(parts[-1])
        return {k: sorted(v) for k, v in out.items()}

    def extract(self, p: OlivesPath) -> Path:
        """The derived image file of `p`, written on first use. Files appear only by atomic rename, so an existing one
        is complete."""
        info = self.info(p)
        if info is None:
            raise AdapterError(f"olives: {p.relpath} is not in the {p.trial} archive")
        name = derived_name(p.relpath)
        out = self.out_root / name
        if not out.is_file():
            store_member(self.zips[p.trial].read(info), out, to_png=name != p.relpath)   # read() checks the CRC
        return out

    def close(self) -> None:
        for z in self.zips.values():
            z.close()


# ---- record iteration ----------------------------------------------------------------------------------------------
def _depths(a: dict) -> dict[str, int]:
    d = {str(k): int(v) for k, v in (a.get("path_depth") or {}).items()}
    if not d:
        raise AdapterError("olives: adapter_args.path_depth must give the path component count per trial folder")
    return d


def _label_values(ctx: Context) -> dict[str, str]:
    values = {str(k): v for k, v in (ctx.args.get("label_values") or {}).items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if not values or set(values.values()) != natives:
        raise AdapterError(f"olives: label_values {values} must map onto exactly the natives {sorted(natives)}")
    return values


def _size(ctx: Context, path: Path) -> list[int]:
    """[width, height] of a derived image; mode and size are counted in the stats as image:<mode>:<w>x<h>."""
    with Image.open(path) as im:
        ctx.stats[f"image:{im.mode}:{im.size[0]}x{im.size[1]}"] += 1
        return list(im.size)


def _seen_before(seen: dict, p: OlivesPath, info: zipfile.ZipInfo) -> bool:
    """True when a byte-identical file (CRC-32 and size) was already emitted for the same eye at another visit."""
    key = (p.eye_key, info.CRC, info.file_size)
    prev = seen.setdefault(key, p.visit)
    return prev != p.visit


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"olives: adapter_args.mode must be one of {MODES}, not {mode!r}")
    assert_not_quarantined(ctx.raw)
    depths, values = _depths(a), _label_values(ctx)
    archives = TrialArchives(ctx.raw, a.get("archives") or {}, ctx.raw / "_derived" / "images")
    try:
        if mode == "nir_diagnosis":
            yield from _iter_fundus(ctx, archives, depths, values)
        else:
            yield from _iter_bscans(ctx, archives, depths, values, mode)
    finally:
        archives.close()


def _table_rows(ctx: Context, depths: dict[str, int], extra_cols: list[str]) -> list[tuple[OlivesPath, dict, str]]:
    """(path, row, patient key) for every row of the biomarker table; checks the table's structure."""
    table = ctx.raw / ctx.args["label_table"]
    assert_not_quarantined(table)
    rows = read_csv_table(table)
    require_columns(rows, [PATH_COL, SCAN_COL, PATIENT_COL] + extra_cols, table.name)
    items = [(parse_path(r[PATH_COL], depths), r, patient_key(r[PATIENT_COL])) for r in rows]
    eye_patients(((p, pid) for p, _, pid in items), table.name)          # one Patient_ID per eye, else AdapterError
    by_volume: dict[str, list[int]] = defaultdict(list)
    for p, r, _ in items:
        by_volume[p.visit_dir].append(int(r[SCAN_COL]))
    bad = [vd for vd, scans in by_volume.items() if sorted(scans) != list(range(1, SCANS + 1))]
    if bad:
        raise AdapterError(f"olives: {len(bad)} labelled volumes do not hold Scan 1..{SCANS} once each, e.g. {bad[:3]}")
    return items


def _all_scans_folders(ctx: Context, depths: dict[str, int],
                       csv_items: list[tuple[OlivesPath, dict, str]]) -> dict[str, tuple[OlivesPath, str]]:
    """Visit/Eye folder -> (a path in it, patient key) for every folder of the all-scans table (the trial study eyes).
    A folder with two Patient_IDs, or an eye whose Patient_ID differs from the label table's, raises."""
    table = ctx.raw / ctx.args["all_scans_table"]
    assert_not_quarantined(table)
    rows = read_xlsx(table)
    require_columns(rows, [XLSX_PATH_COL, PATIENT_COL], table.name)
    folders: dict[str, tuple[OlivesPath, str]] = {}
    for r in rows:
        p, pid = parse_path(r[XLSX_PATH_COL], depths), patient_key(r[PATIENT_COL])
        if folders.setdefault(p.visit_dir, (p, pid))[1] != pid:
            raise AdapterError(f"olives: {table.name}: folder {p.visit_dir} has Patient_IDs {folders[p.visit_dir][1]} and {pid}")
    csv_eyes = eye_patients(((p, pid) for p, _, pid in csv_items), ctx.args["label_table"])
    for p, pid in folders.values():
        if p.eye_key in csv_eyes and csv_eyes[p.eye_key] != pid:
            raise AdapterError(f"olives: eye {p.eye_dir}/{p.eye}: Patient_ID {pid} in {table.name}, "
                               f"{csv_eyes[p.eye_key]} in {ctx.args['label_table']}")
    return folders


def _iter_bscans(ctx: Context, archives: TrialArchives, depths: dict[str, int], values: dict[str, str],
                 mode: str) -> Iterator[dict]:
    a = ctx.args
    exclusive = [str(c) for c in a.get("exclusive_with") or []]
    items = _table_rows(ctx, depths, [a["label_col"]] + exclusive if mode == "biomarker" else [])
    first = first_visits(p for p, _, _ in items)
    lo, hi = (int(x) for x in (a.get("slices") or [1, SCANS]))
    # oct_diagnosis: the cohort label belongs to the trial's study eye, i.e. an eye of the all-scans table
    study = {p.eye_key for p, _ in _all_scans_folders(ctx, depths, items).values()} \
        if mode == "oct_diagnosis" and a.get("all_scans_table") else None
    seen: dict = {}
    items.sort(key=lambda t: (t[0].eye_key, visit_number(t[0].visit), int(t[1][SCAN_COL])))   # earliest visit first
    for p, row, pid in items:
        split = ctx.official_split(p.relpath)                  # no official split: 'train' (split_default)
        if not ctx.usable(split):
            continue
        scan = int(row[SCAN_COL])
        if mode == "oct_diagnosis":
            if study is not None and p.eye_key not in study:
                ctx.stats["skip:not_study_eye"] += 1
                continue
            if a.get("visits", "first") == "first" and p.visit != first[p.eye_key]:
                ctx.stats["skip:not_first_visit"] += 1
                continue
            if not lo <= scan <= hi:
                ctx.stats["skip:outside_slices"] += 1
                continue
            label, why = values.get(p.trial), f"unknown_label:{p.trial}"
        else:
            label, why = biomarker_label(row, a["label_col"], values, exclusive)
        if label is None:
            ctx.stats[why] += 1
            continue
        info = archives.info(p)
        if info is None:
            raise AdapterError(f"olives: image {p.relpath} of the label table is not in the archive")
        if _seen_before(seen, p, info):
            ctx.stats["skip:identical_to_earlier_visit"] += 1
            continue
        img = archives.extract(p)
        yield ctx.record(img, p.relpath, split, row={PATIENT_COL: pid}, labels=[label], size=_size(ctx, img),
                         visit=p.visit, scan=scan)


def _iter_fundus(ctx: Context, archives: TrialArchives, depths: dict[str, int], values: dict[str, str]) -> Iterator[dict]:
    a = ctx.args
    folders = _all_scans_folders(ctx, depths, _table_rows(ctx, depths, []))
    pattern = re.compile(a.get("fundus_name", r"^fundus_(?P<eye>OD|OS)_(?P<visit>[VW]\d+)\.tif$"))
    listing: dict[str, list[str]] = {}
    for trial, depth in depths.items():
        listing.update(archives.folder_files(trial, depth))
    ctx.stats["archive_visit_folders_not_in_table"] = len(set(listing) - set(folders))     # fellow eyes and others
    seen: dict = {}
    for vd in sorted(folders, key=lambda k: (folders[k][0].eye_key, visit_number(folders[k][0].visit))):
        p0, pid = folders[vd]
        names = [n for n in listing.get(vd, []) if pattern.match(n)]
        if len(names) != 1:
            ctx.stats[f"skip:fundus_images_in_folder:{len(names)}"] += 1
            continue
        m = pattern.match(names[0])
        if m.groupdict().get("eye", p0.eye) != p0.eye or m.groupdict().get("visit", p0.visit) != p0.visit:
            ctx.stats["skip:fundus_name_mismatch"] += 1
            continue
        p = OlivesPath(p0.trial, p0.eye_dir, p0.visit, p0.eye, names[0])
        split = ctx.official_split(p.relpath)
        if not ctx.usable(split):
            continue
        label = values.get(p.trial)
        if label is None:
            ctx.stats[f"unknown_label:{p.trial}"] += 1
            continue
        info = archives.info(p)
        if _seen_before(seen, p, info):
            ctx.stats["skip:identical_to_earlier_visit"] += 1
            continue
        img = archives.extract(p)
        yield ctx.record(img, p.relpath, split, row={PATIENT_COL: pid}, labels=[label], size=_size(ctx, img),
                         visit=p.visit)
