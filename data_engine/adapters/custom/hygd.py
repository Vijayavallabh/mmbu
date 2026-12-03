"""HYGD adapter: Hillel Yaffe Glaucoma Dataset (PhysioNet hillel-yaffe-glaucoma-dataset, version 1.1.0, ODC-By 1.0);
registry entry hygd_gon, download_group hygd.

Layout (central directory of the project zip, read 2026-12-02 by HTTP range requests on PhysioNet's open S3 copy, no
member data; the project's SHA256SUMS.txt listing): one top folder, adapter_args.root, with
  Images/<patient>_<k>.jpg   747 colour fundus photographs, <patient> = patient id, <k> = image number of that patient
  Labels.csv                 'Image Name', 'Patient', 'Label' (GON+ / GON-), 'Quality Score' (README.md, Labels File)
  README.md, LICENSE.txt (ODC-By 1.0), SHA256SUMS.txt (sha256 of every other file)

Checks before any record is yielded (scan):
- SHA256SUMS.txt has the sha256 pinned in adapter_args.sha256sums_sha256 (that of version 1.1.0, read 2026-12-02), every
  file it lists exists with its sha256 (each image is hashed before it is used), and no image outside the list exists;
- Labels.csv has the four documented columns and exactly one row per image (no row without its image, no image without
  its row); the patient id in the file name equals the 'Patient' column; 'Label' is a key of adapter_args.label_values.
  In 1.1.0 every line, the header too, ends with a comma (read 2026-12-03): the unnamed fifth column this makes must be
  empty in every row, and any other column layout raises;
- per-class image counts equal adapter_args.expected_counts (README.md's counts: all 747 images, copies included) and the
  number of patients equals expected_patients;
- a folder named like a test or validation split below <raw> raises (the release has no split).
'Quality Score' comes from an algorithm (FundusQ-Net), not from a person: it is not a label of this entry and is not read.

Identical files (select; the rule is in identical_files.py): the sha256 of every image (hashed in scan and equal to its
SHA256SUMS.txt line) groups the byte-identical images, and the groups must equal adapter_args.identical_groups (keys:
the file names under Images/). SHA256SUMS.txt of 1.1.0 lists 10 identical pairs (737 distinct images among 747): 4 inside
one patient (56_0 = 56_1, 86_0 = 86_1, 94_0 = 94_1, 148_0 = 148_1) and 6 across patient ids (65_5 = 110_0, 81_0 = 110_2,
81_1 = 110_1, 81_2 = 180_2, 187_0 = 197_0, 239_0 = 257_0); the central directory agrees (equal sizes and CRC-32). A pair
whose two Labels.csv rows carry the same Label keeps its first image (natural order) and drops the other; a pair whose
Labels differ is dropped whole. adapter_args.expected_kept_counts, when set, checks the counts after the rule.

Group: the patient ('hygd_patient_<id>'), except that patients who share an identical image form one group
('hygd_patient_<id>+<id>...': 65+81+110+180, 187+197 and 239+257), whatever their labels, so one photograph filed under
two patient ids cannot sit on both sides of the group-hash holdout. The number of groups over all patients must equal
adapter_args.expected_holdout_groups (283 for the 288 patients).
"""
from __future__ import annotations

import csv
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.identical_files import apply_rule, components, sha256_file

NAME = re.compile(r"^(?P<patient>\d+)_(?P<k>\d+)\.jpg$")
SPLIT_DIR = re.compile(r"^(test|testing|val|valid|validation)$", re.I)
COLUMNS = ("Image Name", "Patient", "Label", "Quality Score")


def read_sums(path: Path) -> dict[str, str]:
    """{relative path: sha256} of a PhysioNet SHA256SUMS.txt ('<sha256> <path>' per line)."""
    out = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        m = re.fullmatch(r"([0-9a-f]{64})\s+\*?(\S.*)", line.strip())
        if not m:
            raise AdapterError(f"hygd: unreadable SHA256SUMS line {line[:80]!r}")
        if m.group(2) in out:
            raise AdapterError(f"hygd: {m.group(2)} listed twice in SHA256SUMS.txt")
        out[m.group(2)] = m.group(1)
    return out


def _guard_no_split_dirs(raw: Path) -> None:
    for dirpath, dirnames, _ in os.walk(raw):
        for d in dirnames:
            if SPLIT_DIR.match(d):
                raise AdapterError(f"hygd: {Path(dirpath, d)} is named like a test / validation split; the release "
                                   "has none, so this is not the registered layout")


def scan(ctx: Context) -> list[tuple[str, str, str, str]]:
    """[(relpath, patient, native, sha256)] of every image, copies included, after the checks in the module docstring
    (the sha256 is the file's, checked against its SHA256SUMS.txt line)."""
    a = ctx.args
    root = ctx.raw / a.get("root", ".")
    values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    if not values:
        raise AdapterError("hygd: adapter_args.label_values (Label value -> native) is required")
    sums_path, labels_path, images = root / "SHA256SUMS.txt", root / "Labels.csv", root / "Images"
    for p in (sums_path, labels_path, images):
        if not p.exists():
            raise AdapterError(f"hygd: {p} is missing (extract the project zip first)")
    _guard_no_split_dirs(ctx.raw)
    pinned = a.get("sha256sums_sha256")
    if not pinned:
        raise AdapterError("hygd: adapter_args.sha256sums_sha256 is required (the checksum list of the registered "
                           "version)")
    if sha256_file(sums_path) != pinned:
        raise AdapterError("hygd: SHA256SUMS.txt is not the one of the registered version (sha256 differs)")
    sums = read_sums(sums_path)
    on_disk = {p.name for p in images.iterdir() if p.is_file()}
    listed = {k.split("/", 1)[1] for k in sums if k.startswith("Images/")}
    if on_disk != listed:
        raise AdapterError(f"hygd: Images/ differs from SHA256SUMS.txt: {sorted(on_disk ^ listed)[:5]}")
    for rel, digest in sorted(sums.items()):
        p = root / rel
        if not p.is_file() or sha256_file(p) != digest:
            raise AdapterError(f"hygd: {rel} is missing or its sha256 differs from SHA256SUMS.txt")
    with open(labels_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = tuple(c.strip() for c in reader.fieldnames or ())
        # 1.1.0 ends every line, the header too, with a comma (read 2026-12-03): one unnamed column, empty in every row
        if fields not in (COLUMNS, COLUMNS + ("",)):
            raise AdapterError(f"hygd: Labels.csv columns {reader.fieldnames} differ from {list(COLUMNS)}")
        rows = []
        for r in reader:
            if None in r or None in r.values():                       # more or fewer cells than the header
                raise AdapterError(f"hygd: Labels.csv row {r} does not have the header's {len(fields)} cells")
            row = {k.strip(): (v or "").strip() for k, v in r.items()}
            if row.pop("", ""):
                raise AdapterError(f"hygd: Labels.csv row {row} has a value in the unnamed last column")
            rows.append(row)
    out, seen = [], set()
    for r in rows:
        name, patient, label = r["Image Name"], r["Patient"], r["Label"]
        m = NAME.match(name)
        if not m:
            raise AdapterError(f"hygd: Labels.csv names {name!r}, expected <patient>_<k>.jpg")
        if name in seen:
            raise AdapterError(f"hygd: {name} has two rows in Labels.csv")
        seen.add(name)
        if name not in on_disk:
            raise AdapterError(f"hygd: Labels.csv row {name} has no image")
        if not re.fullmatch(r"\d+", patient) or int(patient) != int(m["patient"]):
            raise AdapterError(f"hygd: {name}: Patient column {patient!r} differs from the file name")
        if label not in values:
            raise AdapterError(f"hygd: {name}: unknown Label {label!r} (registered: {sorted(values)})")
        out.append((f"{(Path(a.get('root', '.')) / 'Images' / name).as_posix()}", str(int(patient)), values[label],
                    sums[f"Images/{name}"]))
    if seen != on_disk:
        raise AdapterError(f"hygd: images without a Labels.csv row: {sorted(on_disk - seen)[:5]}")
    expected = a.get("expected_counts")
    if expected:
        got = Counter(native for _, _, native, _ in out)
        if dict(got) != {k: int(v) for k, v in expected.items()}:
            raise AdapterError(f"hygd: per-class counts {dict(got)} differ from expected_counts {expected}")
    if a.get("expected_patients") is not None and len({p for _, p, _, _ in out}) != int(a["expected_patients"]):
        raise AdapterError(f"hygd: {len({p for _, p, _, _ in out})} patients, expected {a['expected_patients']}")
    return sorted(out, key=lambda t: (int(t[1]), t[0]))


def select(ctx: Context, items: list[tuple[str, str, str, str]]) -> list[tuple[str, str, str]]:
    """[(relpath, native, holdout group)] of the images that the identical-file rule keeps, with the patients that share
    an identical image merged into one group (module docstring)."""
    name = {rel: Path(rel).name for rel, _, _, _ in items}
    kept, groups = apply_rule(ctx, "hygd", {name[rel]: digest for rel, _, _, digest in items},
                              {name[rel]: (native,) for rel, _, native, _ in items})
    linked = components({name[rel]: patient for rel, patient, _, _ in items}, groups)
    n_groups = len(set(linked.values()))
    want = ctx.args.get("expected_holdout_groups")
    if want is not None and n_groups != int(want):
        raise AdapterError(f"hygd: {n_groups} holdout groups after merging the patients that share an identical image, "
                           f"expected {want}")
    ctx.stats["holdout_groups"] += n_groups
    ctx.stats["holdout_groups_merged"] += sum(1 for c in set(linked.values()) if len(c) > 1)
    return [(rel, native, "hygd_patient_" + "+".join(linked[patient]))
            for rel, patient, native, _ in items if name[rel] in kept]


def iter_records(ctx: Context) -> Iterator[dict]:
    split = "train"                                       # no official split (registry split.official)
    if not ctx.usable(split):                             # before scan, which hashes every file
        return
    for rel, native, group in select(ctx, scan(ctx)):
        path = ctx.raw / rel
        with Image.open(path) as im:
            size = list(im.size)
        ctx.stats[f"class:{native}"] += 1
        yield ctx.record(path, rel, split, labels=[native], size=size, group_override=group)
