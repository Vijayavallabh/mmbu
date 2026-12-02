"""PAPILA adapter (figshare 14798004, version 2, GPL 3.0+); registry entry papila_diagnosis, download_group papila.

Layout (central directory of PAPILA.zip, read 2026-12-02 by HTTP range requests; besides it only the members README.md
and HelpCode/utils.py were read, no image, workbook or contour): one top folder, adapter_args.root
('PapilaDB-PAPILA-17f8fa7746adb20275b5b6a0d99dc9dfe3007e9f'), holding
  FundusImages/RET<nnn><OD|OS>.jpg      488 photographs, both eyes of 244 patients (descriptor, Data Records)
  ClinicalData/patient_data_od.xlsx, patient_data_os.xlsx
                                         one row per patient and eye: ID, age, gender, diagnosis (0 healthy,
                                         1 glaucoma, 2 suspicious), refractive error, ... (descriptor, Data Records)
  ExpertsSegmentations/Contours/RET<nnn><OD|OS>_<cup|disc>_exp<1|2>.txt   optic disc / cup contours (not used here)
  HelpCode/kfold/Test 1|2/{tr,te}_Test<k>_index_fold_<f>.xlsx             the paper's 5-fold cross-validation indices
ExpertsSegmentations/ImagesWithContours/ (contours burned into copies of the photographs) and the HelpCode programs are
never extracted (fetch_config papila.extract.exclude).

Workbooks: the authors' HelpCode/utils.py reads each one with pandas.read_excel(index_col=0), drops the row indexed 'ID',
uses the next row as the header and drops the row indexed NaN; the diagnosis is df.iloc[:, 2] (the third column after
the ID column) and the patient number is int(ID without '#'). This adapter reads the first worksheet with the standard
library: a row is a patient when its first cell is '#<digits>' (or '<digits>'); the diagnosis is the cell at
adapter_args.diagnosis_col (3: column D, the iloc[:, 2] of utils.py); values such as '1.0' count as '1'.

Checks before any record is yielded (scan): both workbooks list the same expected_patients patients once each; every
diagnosis is a key of adapter_args.label_values; every patient has both photographs and no other photograph exists;
the per-eye class counts equal adapter_args.expected_counts (descriptor Table 4: OD healthy 170 / glaucoma 40 / suspect
34, OS 163 / 47 / 34); a folder named like a test or validation split below <raw> raises.

Identical files (keep_distinct, after the split check; the rule is in identical_files.py): every photograph is hashed
(sha256) and the groups of byte-identical photographs must equal adapter_args.identical_groups (keys: the file names
under FundusImages/). The central directory shows none (no two of the 488 photographs share size and CRC-32, and no two
non-empty files of the whole archive do), so the registry records [] and any identical pair found at build time stops
the build.

Group: the patient ('papila_patient_<nnn>'), so both eyes land on one side of the group-hash holdout.
"""
from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.identical_files import apply_rule, components, sha256_file

IMAGE = re.compile(r"^RET(?P<n>\d{3})(?P<eye>OD|OS)\.jpg$")
PATIENT = re.compile(r"^#?(?P<n>\d{1,3})$")
SPLIT_DIR = re.compile(r"^(test|testing|val|valid|validation)$", re.I)
EYES = {"OD": "patient_data_od.xlsx", "OS": "patient_data_os.xlsx"}
_M = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PR = "http://schemas.openxmlformats.org/package/2006/relationships"


def _col(ref: str | None, fallback: int) -> int:
    if not ref:
        return fallback
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_rows(path: Path) -> list[dict[int, str]]:
    """Cells of the first worksheet, one {column index: text} per non-empty row (shared / inline strings, numbers)."""
    try:
        z = zipfile.ZipFile(path)
    except zipfile.BadZipFile as e:
        raise AdapterError(f"papila: {path.name} is not an xlsx workbook") from e
    with z:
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
            if any(cells.values()):
                rows.append(cells)
    return rows


def _code(value: str) -> str:
    """'1', '1.0' -> '1'; anything else unchanged."""
    return str(int(float(value))) if re.fullmatch(r"\d+(\.0+)?", value) else value


def read_diagnoses(path: Path, col: int) -> dict[int, str]:
    """{patient number: diagnosis code} from one workbook (module docstring)."""
    out: dict[int, str] = {}
    for cells in read_rows(path):
        m = PATIENT.match(cells.get(0, ""))
        if not m:
            continue
        n = int(m["n"])
        if n in out:
            raise AdapterError(f"papila: {path.name}: patient {n} listed twice")
        out[n] = _code(cells.get(col, ""))
    return out


def _guard_no_split_dirs(raw: Path) -> None:
    for dirpath, dirnames, _ in os.walk(raw):
        for d in dirnames:
            if SPLIT_DIR.match(d):
                raise AdapterError(f"papila: {Path(dirpath, d)} is named like a test / validation split; the release "
                                   "has none, so this is not the registered layout")


def scan(ctx: Context) -> list[tuple[str, int, str, str]]:
    """[(relpath, patient, eye, native)] of the 488 photographs, after the checks in the module docstring."""
    a = ctx.args
    top = a.get("root", ".")
    root = ctx.raw / top
    values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    if not values:
        raise AdapterError("papila: adapter_args.label_values (diagnosis code -> native) is required")
    images, clinical = root / "FundusImages", root / "ClinicalData"
    for p in (images, *(clinical / f for f in EYES.values())):
        if not p.exists():
            raise AdapterError(f"papila: {p} is missing (extract PAPILA.zip first)")
    _guard_no_split_dirs(ctx.raw)
    col = int(a.get("diagnosis_col", 3))
    diag = {eye: read_diagnoses(clinical / f, col) for eye, f in EYES.items()}
    if set(diag["OD"]) != set(diag["OS"]):
        raise AdapterError(f"papila: the two workbooks list different patients: "
                           f"{sorted(set(diag['OD']) ^ set(diag['OS']))[:5]}")
    if a.get("expected_patients") is not None and len(diag["OD"]) != int(a["expected_patients"]):
        raise AdapterError(f"papila: {len(diag['OD'])} patients in the workbooks, expected {a['expected_patients']}")
    files = {}
    for p in sorted(images.iterdir()):
        if p.name in (".DS_Store", "Thumbs.db") or p.name.startswith("._"):
            continue
        m = IMAGE.match(p.name)
        if not p.is_file() or not m:
            raise AdapterError(f"papila: unexpected member FundusImages/{p.name} (expected RET<nnn><OD|OS>.jpg)")
        files[(int(m["n"]), m["eye"])] = p.name
    want = {(n, eye) for eye in EYES for n in diag[eye]}
    if set(files) != want:
        raise AdapterError(f"papila: photographs and workbook rows differ: {sorted(set(files) ^ want)[:5]}")
    out = []
    for (n, eye), name in sorted(files.items()):
        code = diag[eye][n]
        if code not in values:
            raise AdapterError(f"papila: RET{n:03d}{eye}: unknown diagnosis {code!r} (registered: {sorted(values)})")
        out.append(((Path(top) / "FundusImages" / name).as_posix(), n, eye, values[code]))
    expected = a.get("expected_counts")
    if expected:
        for eye in EYES:
            got = Counter(native for _, _, e, native in out if e == eye)
            if dict(got) != {k: int(v) for k, v in (expected.get(eye) or {}).items()}:
                raise AdapterError(f"papila: {eye} class counts {dict(got)} differ from expected_counts "
                                   f"{expected.get(eye)}")
    return out


def keep_distinct(ctx: Context, items: list[tuple[str, int, str, str]]) -> list[tuple[str, str, str, str]]:
    """[(relpath, eye, native, holdout group)] of the photographs that the identical-file rule keeps (module docstring);
    every photograph is hashed. Patients that shared an identical photograph would form one group, as in hygd.py."""
    name = {rel: Path(rel).name for rel, _, _, _ in items}
    digests = {name[rel]: sha256_file(ctx.raw / rel) for rel, _, _, _ in items}
    kept, groups = apply_rule(ctx, "papila", digests, {name[rel]: (native,) for rel, _, _, native in items})
    linked = components({name[rel]: f"{n:03d}" for rel, n, _, _ in items}, groups)
    return [(rel, eye, native, "papila_patient_" + "+".join(linked[f"{n:03d}"]))
            for rel, n, eye, native in items if name[rel] in kept]


def iter_records(ctx: Context) -> Iterator[dict]:
    split = "train"                                       # cross-validation folds only, all trained on (registry split)
    if not ctx.usable(split):                             # before keep_distinct, which reads every photograph
        return
    for rel, eye, native, group in keep_distinct(ctx, scan(ctx)):
        path = ctx.raw / rel
        with Image.open(path) as im:
            size = list(im.size)
        ctx.stats[f"class:{native}"] += 1
        ctx.stats[f"eye:{eye}"] += 1
        yield ctx.record(path, rel, split, labels=[native], size=size, group_override=group)
