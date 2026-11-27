"""BRACS RoI adapter (registry entries bracs_roi_subtype and bracs_roi_lesion_type; download_group bracs_roi).

Layout (verified 2026-11-27 on the coordinator's drop: the team's copy of the official RoI train split and the summary
workbook, placed in <raw>/_downloads/ from the team's HF repo with every sha256 equal to the upload; download_log.jsonl,
fetch_config bracs_roi.extract), below <raw>/<root> with root '_downloads' (nothing to extract):
  train/<k>_<code>/BRACS_<wsi>_<code>_<n>.png   3,657 RoIs in the seven subtype folders 0_N, 1_PB, 2_UDH, 3_FEA, 4_ADH,
      5_DCIS, 6_IC (357 / 714 / 389 / 624 / 387 / 665 / 521 files). The code in every file name equals its folder's
      code, and RoI numbers are unique within a WSI (1..k per WSI; BRACS_773 numbers its 119 RoIs 1..120). There are
      no Benign / Atypical / Malignant group folders (BT / AT / MT, as the paper describes its release) in this tree.
      Every file is an 8-bit RGB PNG (IHDR colour type 2, not interlaced) of 127 x 137 to 17,611 x 9,842 px: median
      long side 1,797 px, 1,105 files at most 1,280 px, 4 above PIL's 89.5 Mpx warning limit, none above its 179 Mpx
      error limit (largest BRACS_1003672_PB_1.png, 173.3 Mpx). The 45 WSIs with 7-digit ids (BRACS_100xxxx) give one
      RoI each.
  BRACS.xlsx   sheet 'WSI_Information' (read here): 'WSI Filename', 'Patient Id', 'RoI ' (RoI count), 'WSI label', 'Set'
      (Training / Validation / Testing) for 547 WSIs of 189 patients (395 / 65 / 87 WSIs). Sheet
      'WSI_with_RoI_Distribution' (not read): per-WSI RoI counts by subtype for the 387 WSIs with RoIs (281 / 37 / 69).
  The val and test folders, 'previous_versions', the WSI set (.svs) and the .qpdata annotations were never copied. If a
  test or previous_versions folder is ever below the root, the adapter raises before anything is listed or read (name
  check only).

Splits: the folder is the official split, decided before the folder is listed: train, and val only when split.use
names it (records tagged official_split 'val', which build_shards never trains on); a val folder is never listed
while split.use is [train]. Every RoI's WSI must be in WSI_Information with the folder's Set ('Training' for train/,
'Validation' for val/); an unlisted WSI or another Set raises (val or test material in the wrong folder). Only the
WSI name, 'Patient Id' and 'Set' of the table rows are used; the other columns ('RoI ', 'WSI label') are parsed with
the sheet and never used.

Groups (split.group_key patient_id): the 'Patient Id' of the RoI's WSI ('BRACS_<wsi>' from the file name), so all WSIs
of a patient fall on one side of core's group-hash holdout, keyed by the download group: both entries hold out the same
patients. A patient with RoIs in two usable splits raises. Measured 2026-11-27: the 3,657 train RoIs come from 281 WSIs
of 106 patients (paper Table 6: 106), all 281 WSIs are 'Training'. Patients with RoIs per Set are 106 / 15 / 30 and
disjoint (151, as in the paper); patient 67 also has two 'Validation' WSIs without RoIs (BRACS_1614, BRACS_1632), so
only the WSI-level table spans two sets. The distribution sheet matches the files of 279 of the 281 train WSIs; it puts
4 UDH RoIs in BRACS_1771 (patient 103) that are the files BRACS_1667_UDH_{1,2,3,5}.png (patient 74). The file names are
taken as correct: BRACS_1667 numbers its six files 1..6 (UDH 1, 2, 3, 5; PB 4, 6), BRACS_1771 numbers its 101 files
1..101 without a gap, and the table's own WSI label of BRACS_1667 is UDH. Both WSIs are 'Training'.

Labels: the subtype code (file name third '_' field = folder code; adapter_args.class_folders), mapped through
adapter_args.label_values when given: bracs_roi_subtype uses the code itself (N, PB, UDH, FEA, ADH, DCIS, IC);
bracs_roi_lesion_type maps N, PB, UDH -> BT; FEA, ADH -> AT; DCIS, IC -> MT (website details page). Every code must
map onto a registry native and every native must be reached. adapter_args.expected_counts / expected_wsis /
expected_patients pin the measured train composition: any difference raises.

Records: one per RoI: labels [label], size [w, h] from the PNG header (no pixel is decoded here; every header is read
before the first record is yielded), wsi, patient, roi (number) and subtype (code). The image is the whole RoI (its
label covers the whole region); compact caps the long side at its max_side (1280) as for every entry.
"""
from __future__ import annotations

import re
import struct
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

SPLIT_SETS = {"train": "Training", "val": "Validation"}   # split folder (= official split) -> WSI_Information 'Set'
SETS = {"Training", "Validation", "Testing"}
NEVER_COPIED = ("test", "previous_versions")              # refused by name below the root; never listed
NAME = re.compile(r"^(?P<wsi>BRACS_\d+)_(?P<code>[A-Z]+)_(?P<n>[1-9]\d*)\.png$")
WSI = re.compile(r"^BRACS_\d+$")
PATIENT = re.compile(r"^\d+$")
SHEET = "WSI_Information"
COLUMNS = ("WSI Filename", "Patient Id", "Set")           # the only columns used; headers stripped ('RoI ' -> 'RoI')
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_SIDE = 1280                                           # = data_engine.compact.MAX_SIDE (stat long_side only)

_M = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PR = "http://schemas.openxmlformats.org/package/2006/relationships"


# ---- summary workbook (stdlib xlsx reader: openpyxl is not a project dependency) ------------------------------------
def _col(ref: str | None, fallback: int) -> int:
    if not ref:
        return fallback
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_sheet(path: Path, name: str) -> list[dict[str, str]]:
    """Rows of the worksheet called `name` as {header: cell text} (shared and inline strings, numbers; headers and cells
    stripped). Rows whose cells are all empty are dropped; a missing sheet raises."""
    with zipfile.ZipFile(path) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            shared = ["".join(t.text or "" for t in si.iter(f"{{{_M}}}t"))
                      for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{{{_M}}}si")]
        rels = {r.get("Id"): r.get("Target")
                for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels")).findall(f"{{{_PR}}}Relationship")}
        sheets = {s.get("name"): rels[s.get(f"{{{_R}}}id")]
                  for s in ET.fromstring(z.read("xl/workbook.xml")).findall(f"{{{_M}}}sheets/{{{_M}}}sheet")}
        if name not in sheets:
            raise AdapterError(f"bracs_roi: {path.name} has no sheet {name!r} (sheets {sorted(sheets)})")
        target = sheets[name]
        part = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
        rows: list[list[str]] = []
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
                rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
    if not rows:
        return []
    header = rows[0]
    return [dict(zip(header, row + [""] * (len(header) - len(row)))) for row in rows[1:]]


def wsi_table(path: Path) -> dict[str, tuple[str, str]]:
    """{WSI name: (patient id, Set)} from the WSI_Information sheet. Raises on a missing column, a WSI name other than
    BRACS_<digits>, a WSI listed twice, a patient id that is not an integer, or a Set outside Training / Validation /
    Testing."""
    rows = read_sheet(path, SHEET)
    if not rows or any(c not in rows[0] for c in COLUMNS):
        raise AdapterError(f"bracs_roi: {path.name}/{SHEET} lacks the columns {COLUMNS}")
    out: dict[str, tuple[str, str]] = {}
    for r in rows:
        wsi, patient, st = (r[c] for c in COLUMNS)
        if not WSI.match(wsi) or not PATIENT.match(patient) or st not in SETS:
            raise AdapterError(f"bracs_roi: {path.name}/{SHEET}: unexpected row {wsi!r} / {patient!r} / {st!r}")
        if wsi in out:
            raise AdapterError(f"bracs_roi: {path.name}/{SHEET} lists {wsi} twice")
        out[wsi] = (patient, st)
    return out


# ---- RoI files ------------------------------------------------------------------------------------------------------
def png_size(path: Path) -> tuple[int, int]:
    """(width, height) from the IHDR chunk of an 8-bit RGB PNG; anything else raises. No pixel is decoded."""
    with open(path, "rb") as f:
        head = f.read(26)
    if len(head) < 26 or head[:8] != PNG_SIGNATURE or head[12:16] != b"IHDR":
        raise AdapterError(f"bracs_roi: {path} is not a PNG")
    w, h, depth, colour = struct.unpack(">IIBB", head[16:26])
    if (depth, colour) != (8, 2):
        raise AdapterError(f"bracs_roi: {path} is not 8-bit RGB (bit depth {depth}, colour type {colour})")
    return w, h


def list_rois(split_root: Path, class_folders: dict[str, str]) -> list[tuple[str, str, int, Path]]:
    """[(wsi, code, number, path)] below one split folder, in folder and file-name order. Raises on layout drift: a
    missing split folder, an entry other than the class folders, a name outside BRACS_<wsi>_<code>_<n>.png (also a
    leftover .part file), a code other than the folder's, or an RoI number repeated within a WSI."""
    if not split_root.is_dir():
        raise AdapterError(f"bracs_roi: {split_root} is missing")
    found = sorted(p.name for p in split_root.iterdir())
    if found != sorted(class_folders):
        raise AdapterError(f"bracs_roi: {split_root.name}/ holds {found}, expected the class folders "
                           f"{sorted(class_folders)}")
    out, seen = [], {}
    for folder in sorted(class_folders):
        code = class_folders[folder]
        for p in sorted((split_root / folder).iterdir()):
            m = NAME.match(p.name)
            if not m or m["code"] != code or not p.is_file():
                raise AdapterError(f"bracs_roi: unexpected entry {split_root.name}/{folder}/{p.name}")
            key = (m["wsi"], int(m["n"]))
            if key in seen:
                raise AdapterError(f"bracs_roi: RoI {key[1]} of {key[0]} occurs twice ({seen[key]}, {p.name})")
            seen[key] = p.name
            out.append((m["wsi"], code, int(m["n"]), p))
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    root = ctx.raw / a.get("root", "_downloads")
    for name in NEVER_COPIED:                # name check only: such a folder is never listed or opened
        if (root / name).exists():
            raise AdapterError(f"bracs_roi: {root / name} is on disk (official test material or an earlier release; "
                               "it must never be copied)")
    splits = []
    for split in SPLIT_SETS:                 # decided before any split folder is listed
        if split != "train" and not (root / split).exists():
            continue
        if ctx.usable(split):
            splits.append(split)
    if not splits:
        return
    class_folders = {str(k): str(v) for k, v in a["class_folders"].items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    label_of = {code: ctx.map_value(code) for code in class_folders.values()}
    if set(label_of.values()) != natives:
        raise AdapterError(f"bracs_roi: class_folders / label_values give {sorted(set(label_of.values()))}, "
                           f"expected the registry natives {sorted(natives)}")
    table = wsi_table(root / a.get("table", "BRACS.xlsx"))
    items = []
    for split in splits:
        for wsi, code, n, path in list_rois(root / split, class_folders):
            if wsi not in table:
                raise AdapterError(f"bracs_roi: {split}/{path.parent.name}/{path.name}: {wsi} is not in {SHEET}")
            patient, st = table[wsi]
            if st != SPLIT_SETS[split]:
                raise AdapterError(f"bracs_roi: {split}/{path.parent.name}/{path.name}: {wsi} is listed under Set "
                                   f"{st!r}, not {SPLIT_SETS[split]!r}")
            items.append((split, wsi, patient, code, n, path, png_size(path)))
    splits_of: dict[str, set[str]] = defaultdict(set)
    for split, _, patient, *_ in items:
        splits_of[patient].add(split)
    mixed = sorted(p for p, s in splits_of.items() if len(s) > 1)
    if mixed:
        raise AdapterError(f"bracs_roi: patients with RoIs in two splits: {mixed[:5]}")
    if "train" in splits:
        train = [it for it in items if it[0] == "train"]
        counts = dict(Counter(it[3] for it in train))
        expected = {str(k): int(v) for k, v in (a.get("expected_counts") or {}).items()}
        if expected and counts != expected:
            raise AdapterError(f"bracs_roi: train RoIs per subtype {counts} differ from expected {expected}")
        wsis, patients = len({it[1] for it in train}), len({it[2] for it in train})
        if a.get("expected_wsis") is not None and wsis != int(a["expected_wsis"]):
            raise AdapterError(f"bracs_roi: {wsis} train WSIs, expected {a['expected_wsis']}")
        if a.get("expected_patients") is not None and patients != int(a["expected_patients"]):
            raise AdapterError(f"bracs_roi: {patients} train patients, expected {a['expected_patients']}")
    for split in splits:
        ctx.stats[f"wsis:{split}"] += len({it[1] for it in items if it[0] == split})
        ctx.stats[f"patients:{split}"] += len({it[2] for it in items if it[0] == split})
    for split, wsi, patient, code, n, path, (w, h) in items:
        ctx.stats[f"long_side:{'<=' if max(w, h) <= MAX_SIDE else '>'}{MAX_SIDE}"] += 1
        yield ctx.record(path, path.relative_to(ctx.raw).as_posix(), split, labels=[label_of[code]], size=[w, h],
                         group_override=patient, wsi=wsi, patient=patient, roi=n, subtype=code)
