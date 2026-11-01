"""Shiraz [18F]-FDG PET/CT lung adapter (download_group shiraz_petct_lung): entry shiraz_petct_lung, role msv_ood
(evaluation only, never trained on; build_shards refuses it).

Layout (Zenodo record 22065809: the five files were fetched 2026-10-24 by data_engine.download with md5 verified, and the
four RAR5 archives were extracted by libarchive; verified on disk 2026-10-24) under
<raw> = /home/prachh/work/mmbu/raw/shiraz_petct_lung:
  Normal Cases/<case> (<slice>).tif                         933 slices, 21 case IDs ('Normal Cases.rar')
  Normal Cases_part2/<case> (<slice>).tif                   980 slices, 21 case IDs ('Normal Cases_part2.rar', a separate
                                                            archive with its own top folder, not a volume of the first)
  Non-Small Cell Lung Cancer (NSCLC)/<case> (<slice>).tif   612 slices, 28 case IDs
  Small Cell Lung Cancer (SCLC)/<case> (<slice>).tif        536 slices, 24 case IDs
  _downloads/c2cf9984d3_content                             PETCTPatients_Metadata.xlsx. download.py names a file whose
      URL ends in '/content' after a hash of the URL. The xlsx has one sheet: rows 2-95 are 94 patients with columns 'Patient
      Case ID' (a number), 'Gender', 'Age (yrs)' and 'Class' ('Normal', 'Non-small Cell Lung Cancer (NSCLC)' or 'Small
      Cell Lung Cancer (SCLC)'), plus two summary tables in G2:H6 that are not read.
Every slice is an uncompressed 8-bit RGB TIFF (one frame, 457 x 245 px) saved by Adobe Photoshop 21.2. Each is a crop of
the scanner's 657 or 658 x 363 'Fused Transverse' export (colour PET over grey CT). Case IDs are zero-padded
inconsistently ('0001', '00012', '003355'), so they are compared as integers ('1', '12', '3355').

Labels: the class folder decides the label, through adapter_args.folder_labels (both Normal folders map to 'Normal
Cases'). Any other folder, or a file name that does not match '<digits> (<digits>).tif', raises. The metadata table
(adapter_args.metadata_table) is only a cross-check, never a label source. Every case ID must be listed there with the
class of its folder (adapter_args.table_classes maps the table's strings to natives), otherwise the adapter raises.

Embedded DICOM identifiers: every TIFF's XMP packet carries DICOM header fields of its source slice. Only PatientID,
StudyInstanceUID and SOPInstanceUID are read, in memory, to check duplicates, studies and groups. No other field is read,
and none is stored or emitted (see Privacy). On disk the embedded PatientID equals the case ID for 91 of the 94 case IDs. The other
three are packaging errors in the release, all in 'Normal Cases_part2':
  - Case 25 (42 slices) is a pixel-identical copy of case 24 (same study, SOP instances and slice numbers; embedded
    PatientID 24). The table's patient 25 has no images of its own.
  - Case 38 (40 slices): slices 1-39 are pixel-identical copies of case 36's slices 1-39. Slice 40 is one more slice of
    patient 36's study (embedded PatientID 36). The table's patient 38 has no images of its own.
  - Case 46 (93 slices) holds 58 slices of patient 46 and 35 slices (34-68) of a second study scanned the same day, with
    embedded PatientID 45 and a different patient name and accession number. Patient 45 is not in the table.

Duplicates: files whose decoded pixels are identical form one cluster. The file kept is the one whose embedded PatientID
equals its case ID, else the first in folder/case/slice order. The others are skipped and counted as
skip:duplicate_image:<case>. A cluster that spans two labels raises. On disk there are 81 clusters of two: case 25 x 42
and case 38 x 39. They are exactly the repeated SOP instances (stat sop_instance_repeated).

Splits and groups: there is no official split, so every record is official 'train' (core split_default; no split_from).
role msv_ood means the MSV builder uses every record, whatever its group-hash side. The group is the embedded PatientID as
an integer string (the case ID when a file has no XMP PatientID), then mapped through adapter_args.group_aliases, which
lists patients judged to be one person: '3355' -> '335'. A group with two labels, an alias whose source or target patient
is absent, or an alias that joins two labels raises. On disk there are 92 groups: Normal 41, NSCLC 27, SCLC 24.
Studies (embedded StudyInstanceUID, checked on the kept slices): one study under two labels, or one study in two groups,
raises (stat studies). On disk there are 93 studies, one per embedded PatientID: 335 and 3355 are two studies 129 days
apart, and the patient-45 slices inside case 46 are a study of their own.

Exclusions: adapter_args.exclude_patients ({embedded PatientID: reason}, unset on disk) drops every kept slice of the
named patients, counted as skip:excluded_patient:<patient>. It exists so that a decision to drop patient 45 (the
unlisted second study inside case 46) is a registry edit. A patient without slices, an empty reason, or a patient that
group_aliases also names raises.

Records: one per kept slice, image = the raw TIFF, labels = [native], size = [w, h], plus case_id (the integer case ID
from the file name) and slice (the number in parentheses). count stays None and there are no boxes or masks (the entry
has one ungrounded classification task).

Privacy: the XMP also holds patient initials, accession numbers, study dates and UIDs. None of them leaves this module.
data_engine.compact re-encodes the TIFFs as PNG, and Pillow writes no XMP (tests/test_shiraz_petct_lung_adapter.py checks
this), so the cache and the MSV JPEGs carry no header field.
"""
from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

NAME = re.compile(r"^(?P<case>\d+) \((?P<slice>\d+)\)\.tif$")
DICOM_FIELDS = ("PatientID", "StudyInstanceUID", "SOPInstanceUID")      # the only XMP fields ever read
TABLE_ID_COL = "Patient Case ID"
TABLE_CLASS_COL = "Class"

_M = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PR = "http://schemas.openxmlformats.org/package/2006/relationships"


# ---- names, ids, labels --------------------------------------------------------------------------------------------
def case_key(value) -> str:
    """Case or patient ID -> integer string: '0001' -> '1', '003355' -> '3355', 95.0 -> '95'. Anything else raises."""
    s = str(value).strip()
    if re.fullmatch(r"\d+", s):
        return str(int(s))
    if re.fullmatch(r"\d+\.0+", s):                    # a numeric xlsx cell
        return str(int(float(s)))
    raise AdapterError(f"shiraz_petct_lung: {value!r} is not a numeric case/patient ID")


def parse_name(name: str) -> tuple[str, int]:
    """'00012 (10).tif' -> ('12', 10). A name of any other form raises."""
    m = NAME.match(name)
    if not m:
        raise AdapterError(f"shiraz_petct_lung: unexpected file name {name!r} (expected '<case> (<slice>).tif')")
    return case_key(m.group("case")), int(m.group("slice"))


def folder_labels(args: dict, natives: set[str]) -> dict[str, str]:
    """adapter_args.folder_labels ({class folder: native}); its values must cover exactly the entry's natives."""
    m = {str(k): v for k, v in (args.get("folder_labels") or {}).items()}
    if not m or set(m.values()) != natives:
        raise AdapterError(f"shiraz_petct_lung: folder_labels {m} must map onto exactly the natives {sorted(natives)}")
    return m


def table_classes(args: dict, natives: set[str]) -> dict[str, str]:
    m = {str(k): v for k, v in (args.get("table_classes") or {}).items()}
    if set(m.values()) - natives:
        raise AdapterError(f"shiraz_petct_lung: table_classes {m} name labels outside the natives {sorted(natives)}")
    return m


def group_aliases(args: dict) -> dict[str, str]:
    """{patient: patient it is merged into}, both as integer strings; chains and self-aliases raise."""
    m = {case_key(k): case_key(v) for k, v in (args.get("group_aliases") or {}).items()}
    if any(k == v or v in m for k, v in m.items()):
        raise AdapterError(f"shiraz_petct_lung: group_aliases {m} must map patients onto non-aliased other patients")
    return m


def excluded_patients(args: dict, aliases: dict[str, str]) -> dict[str, str]:
    """adapter_args.exclude_patients: {patient: reason}, patients as integer strings. An empty reason, or a patient that
    group_aliases also names (either side), raises."""
    m = {case_key(k): str(v or "").strip() for k, v in (args.get("exclude_patients") or {}).items()}
    if any(not v for v in m.values()):
        raise AdapterError(f"shiraz_petct_lung: exclude_patients needs a reason for every patient: {m}")
    both = sorted(set(m) & (set(aliases) | set(aliases.values())), key=int)
    if both:
        raise AdapterError(f"shiraz_petct_lung: patients {both} are both excluded and named in group_aliases")
    return m


# ---- embedded DICOM identifiers ------------------------------------------------------------------------------------
def dicom_ids(xmp: str) -> dict[str, str | None]:
    """PatientID / StudyInstanceUID / SOPInstanceUID from an XMP packet (element or attribute form); never other fields."""
    out: dict[str, str | None] = {}
    for f in DICOM_FIELDS:
        m = re.search(rf"<DICOM:{f}>([^<]*)</DICOM:{f}>", xmp) or re.search(rf'\bDICOM:{f}="([^"]*)"', xmp)
        out[f] = (m.group(1).strip() or None) if m else None
    return out


def _xmp_text(im: Image.Image) -> str:
    raw = im.info.get("xmp")
    if raw is None and hasattr(im, "tag_v2"):
        raw = im.tag_v2.get(700)
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw).decode("utf-8", "replace")
    return raw if isinstance(raw, str) else ""


# ---- metadata table ------------------------------------------------------------------------------------------------
def _col(ref: str | None, fallback: int) -> int:
    if not ref:
        return fallback
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path: Path) -> list[dict[str, str]]:
    """Rows of the first worksheet as {header: cell text} (shared/inline strings and numbers, stripped); columns beyond
    the header row are dropped. openpyxl is not a project dependency."""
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


def read_table(path: Path, classes: dict[str, str]) -> dict[str, str]:
    """{case ID: native} from the metadata table (rows with an empty ID are ignored). A class string outside
    table_classes, or an ID listed twice, raises."""
    rows = read_xlsx(path)
    if not rows or any(c not in rows[0] for c in (TABLE_ID_COL, TABLE_CLASS_COL)):
        raise AdapterError(f"shiraz_petct_lung: {path.name}: no rows or missing '{TABLE_ID_COL}' / '{TABLE_CLASS_COL}'")
    out: dict[str, str] = {}
    for r in rows:
        if not r[TABLE_ID_COL]:
            continue
        cid, cls = case_key(r[TABLE_ID_COL]), r[TABLE_CLASS_COL]
        if cls not in classes:
            raise AdapterError(f"shiraz_petct_lung: {path.name}: class {cls!r} of case {cid} is not in table_classes")
        if cid in out:
            raise AdapterError(f"shiraz_petct_lung: {path.name}: case {cid} is listed twice")
        out[cid] = classes[cls]
    return out


# ---- slices --------------------------------------------------------------------------------------------------------
@dataclass
class Slice:
    relpath: str                 # '<class folder>/<file name>'
    folder: str
    case: str                    # integer case ID from the file name
    slice: int
    label: str
    patient: str                 # embedded DICOM PatientID (integer string), else the case ID
    xmp_patient: bool            # the patient came from the XMP
    sop: str | None
    pixels: str                  # sha1 of mode, size and decoded pixels
    size: tuple[int, int]
    mode: str
    study: str | None = None     # embedded StudyInstanceUID (in memory only; never emitted)


def scan_slice(path: Path, relpath: str, folder: str, label: str) -> Slice:
    case, num = parse_name(Path(relpath).name)
    with Image.open(path) as im:
        if getattr(im, "n_frames", 1) != 1:
            raise AdapterError(f"shiraz_petct_lung: {relpath}: {im.n_frames} frames, expected one image")
        ids = dicom_ids(_xmp_text(im))
        im.load()
        digest = hashlib.sha1(f"{im.mode}|{im.size}|".encode() + im.tobytes()).hexdigest()
        size, mode = im.size, im.mode
    patient = case_key(ids["PatientID"]) if ids["PatientID"] else case
    return Slice(relpath, folder, case, num, label, patient, bool(ids["PatientID"]), ids["SOPInstanceUID"], digest, size,
                 mode, ids["StudyInstanceUID"])


def list_slices(raw: Path, labels: dict[str, str]) -> list[tuple[Path, str, str, str]]:
    """(path, relpath, folder, native) of every file in the class folders, in folder / case / slice order. A top-level
    folder that folder_labels does not name raises (folders starting with '_' are download bookkeeping)."""
    out = []
    for d in sorted(p for p in raw.iterdir() if p.is_dir() and not p.name.startswith("_")):
        if d.name not in labels:
            raise AdapterError(f"shiraz_petct_lung: unexpected folder {d.name!r} (folder_labels: {sorted(labels)})")
        files = list(d.iterdir())
        if any(not f.is_file() for f in files):
            raise AdapterError(f"shiraz_petct_lung: {d.name} holds a subfolder; expected only slice files")
        keyed = sorted(((parse_name(f.name), f) for f in files), key=lambda t: (int(t[0][0]), t[0][1], t[1].name))
        out += [(f, f"{d.name}/{f.name}", d.name, labels[d.name]) for _, f in keyed]
    return out


def keep_unique(slices: list[Slice], stats) -> list[Slice]:
    """One slice per identical-pixel cluster: the one whose embedded PatientID equals its case ID, else the first in
    order; the others are counted as skip:duplicate_image:<case>. A cluster with two labels raises."""
    clusters: dict[str, list[Slice]] = {}
    for s in slices:
        clusters.setdefault(s.pixels, []).append(s)
    keep: set[str] = set()
    for members in clusters.values():
        if len({s.label for s in members}) > 1:
            raise AdapterError(f"shiraz_petct_lung: identical pixels under two labels: {[s.relpath for s in members]}")
        best = next((s for s in members if s.patient == s.case), members[0])
        keep.add(best.relpath)
        for s in members:
            if s is not best:
                stats[f"skip:duplicate_image:{s.case}"] += 1
    return [s for s in slices if s.relpath in keep]


def resolve_groups(slices: Iterable[Slice], aliases: dict[str, str]) -> dict[str, str]:
    """{patient: group}. A patient with two labels, an alias whose source or target patient does not occur, or an alias
    that joins two labels raises."""
    labels: dict[str, set[str]] = {}
    for s in slices:
        labels.setdefault(s.patient, set()).add(s.label)
    mixed = {p: sorted(v) for p, v in labels.items() if len(v) > 1}
    if mixed:
        raise AdapterError(f"shiraz_petct_lung: patients under two labels: {mixed}")
    for src, dst in aliases.items():
        if src not in labels or dst not in labels:
            raise AdapterError(f"shiraz_petct_lung: group alias {src} -> {dst} names a patient with no slices")
        if labels[src] != labels[dst]:
            raise AdapterError(f"shiraz_petct_lung: group alias {src} -> {dst} joins two labels")
    return {p: aliases.get(p, p) for p in labels}


def check_studies(slices: Iterable[Slice], groups: dict[str, str], stats) -> None:
    """One study, one label, one group. Slices sharing an embedded StudyInstanceUID under two labels raise, and so do
    slices of one study in two groups (one person under two PatientIDs: merge them with group_aliases). A slice without
    a StudyInstanceUID is counted (study_uid_missing). Messages name relpaths, never UIDs."""
    def first_file(members: list[Slice], key) -> dict[str, str]:      # {label or group: its first relpath}
        out: dict[str, str] = {}
        for s in sorted(members, key=lambda t: t.relpath):
            out.setdefault(key(s), s.relpath)
        return out

    by: dict[str, list[Slice]] = {}
    for s in slices:
        if s.study:
            by.setdefault(s.study, []).append(s)
        else:
            stats["study_uid_missing"] += 1
    for members in by.values():
        labs = first_file(members, lambda s: s.label)
        if len(labs) > 1:
            raise AdapterError(f"shiraz_petct_lung: one study under two labels: {labs}")
        grps = first_file(members, lambda s: groups[s.patient])
        if len(grps) > 1:
            raise AdapterError(f"shiraz_petct_lung: one study in groups {sorted(grps)} (merge them with group_aliases): "
                               f"{grps}")
    stats["studies"] = len(by)


# ---- record iteration ----------------------------------------------------------------------------------------------
def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    labels = folder_labels(a, natives)
    aliases = group_aliases(a)
    excluded = excluded_patients(a, aliases)
    assert_not_quarantined(ctx.raw)
    table = None
    if a.get("metadata_table"):
        path = ctx.raw / a["metadata_table"]
        assert_not_quarantined(path)
        if not path.is_file():
            raise AdapterError(f"shiraz_petct_lung: metadata table {path} is missing")
        table = read_table(path, table_classes(a, natives))
        ctx.stats["table:cases"] = len(table)

    slices, splits = [], {}
    for path, relpath, folder, label in list_slices(ctx.raw, labels):
        split = ctx.official_split(relpath)                    # no official split: 'train' (split_default)
        if not ctx.usable(split):                             # decided from the path, before the file is opened
            continue
        assert_not_quarantined(path)
        s = scan_slice(path, relpath, folder, label)
        splits[relpath] = split
        ctx.stats[f"files:{folder}"] += 1
        ctx.stats[f"image:{s.mode}:{s.size[0]}x{s.size[1]}"] += 1
        if not s.xmp_patient:
            ctx.stats["xmp_patient_id_missing"] += 1
        elif s.patient != s.case:
            ctx.stats[f"xmp_patient_differs:case{s.case}:patient{s.patient}"] += 1
        slices.append(s)
    if not slices:
        raise AdapterError(f"shiraz_petct_lung: no slices under {ctx.raw}")

    if table is not None:                                      # cross-check only: never a label source
        for case in sorted({s.case for s in slices}, key=int):
            got = {s.label for s in slices if s.case == case}
            if case not in table:
                raise AdapterError(f"shiraz_petct_lung: case {case} is not in {a['metadata_table']}")
            if got != {table[case]}:
                raise AdapterError(f"shiraz_petct_lung: case {case}: folder label {sorted(got)} but table class "
                                   f"{table[case]!r}")
        ctx.stats["table:cases_without_files"] = len(set(table) - {s.case for s in slices})

    sops: dict[str, set[str]] = {}
    for s in slices:
        if s.sop:
            sops.setdefault(s.sop, set()).add(s.pixels)
    ctx.stats["sop_instance_repeated"] = sum(1 for s in slices if s.sop) - len(sops)
    ctx.stats["sop_instance_repeated_pixels_differ"] = sum(1 for v in sops.values() if len(v) > 1)

    kept = keep_unique(slices, ctx.stats)
    absent = sorted(set(excluded) - {s.patient for s in kept}, key=int)
    if absent:
        raise AdapterError(f"shiraz_petct_lung: exclude_patients names patients with no slices: {absent}")
    for s in kept:
        if s.patient in excluded:
            ctx.stats[f"skip:excluded_patient:{s.patient}"] += 1
    kept = [s for s in kept if s.patient not in excluded]
    groups = resolve_groups(kept, aliases)
    check_studies(kept, groups, ctx.stats)
    if table is not None:
        own = {s.patient for s in kept}
        for case in sorted(set(table) - own - set(excluded), key=int):
            ctx.stats[f"table_case_without_own_slices:{case}"] += 1
        for p in sorted(own - set(table), key=int):
            ctx.stats[f"patient_not_in_table:{p}"] = sum(1 for s in kept if s.patient == p)
    for src, dst in sorted(aliases.items()):
        ctx.stats[f"group_alias:{src}->{dst}"] = sum(1 for s in kept if s.patient == src)
    ctx.stats["groups"] = len(set(groups.values()))
    for s in kept:
        yield ctx.record(ctx.raw / s.relpath, s.relpath, splits[s.relpath], labels=[s.label], size=list(s.size),
                         group_override=groups[s.patient], case_id=s.case, slice=s.slice)
