"""CE-NBI adapter (registry cenbi_histopathology, cenbi_lesion_type, cenbi_leukoplakia; download_group cenbi; one module,
adapter_args.mode histopathology | lesion_type | leukoplakia).

Layout (verified 2026-11-28 on Larynx_CE-NBI_Dataset.zip, Zenodo 6674034: 11,145 file members, all extracted after the
member review recorded in fetch_config cenbi.extract), below <raw>/:
  Patients_List_Updated_Final.xlsx   sheet 'Final': one row per patient (Patient, Histopathology, Type of Lesion,
      Leukoplakia, Number of Images, Image Size) and a total row (Number of Images 11144)
  {Benign,Malignant}/<class folder>/Patient<NNN>/P<NNN> (<k>).jpg   11,144 RGB JPEGs of 210 patients (Patient001-210),
      every patient in exactly one class folder (13 benign, 3 malignant)
The file names carry the patient number (the descriptor's 'random name' does not hold for this release). Anything else
(another folder or file, a name that is not P<NNN> (<k>).jpg of its own patient, a patient missing from the workbook or
the folders, a count other than its 'Number of Images', a class folder whose workbook value is not its
adapter_args.folder_classes value, a per-label count other than expected_counts) raises before an image is opened.

Labels (all per patient: one biopsy diagnosis and one visual leukoplakia call for all images of a patient):
  histopathology: the workbook 'Histopathology' value (natives = its verbatim strings, e.g. 'Reinke’s edema' with a
      typographic apostrophe, 'Papilloma', 'Squamous hyperplasia', 'Bamboo nodes'); the class folder ('Reinkes_edema',
      'Papillomatosis', 'Hyperplasia', 'Namboo_node', ...) must give the same value through folder_classes.
  lesion_type: the top folder ('Benign' / 'Malignant'), cross-checked against the workbook 'Type of Lesion'. A patient
      whose two sources disagree is dropped (skip:label_source_conflict); the set of such patients must equal
      adapter_args.expected_source_conflicts (Patient092: Malignant/SCC/ in the archive and an SCC biopsy, but 'Benign'
      in the workbook).
  leukoplakia: the workbook 'Leukoplakia' value through label_values ('Yes' -> leukoplakia, 'No' -> no leukoplakia).
expected_counts: images per native as read from the mode's label source over all 11,144 images, before any drop.

Groups (split.group_key patient_id): the patient, merged by union-find with every patient that shares a copy of an image
with it. Copies across patients are searched on all 11,144 images: byte-identical files (md5) and near-duplicates by
group_links.cross_group_pairs (whole-frame long hash + 64 x 64 grey thumbnail MAD, tiers adapter_args.near_dup_tiers;
cached in <raw>/_derived/near_dup_pairs.json). Calibration (2026-11-28, all cross-patient pairs up to long-hash 0.36,
closest pairs viewed): three patient pairs share copies, Patient060 / Patient061 (36 pairs, one byte-identical),
Patient148 / Patient166 (86 pairs, 26 byte-identical) and Patient155 / Patient178 (62 pairs, re-encoded copies), all
with a thumbnail MAD of 0.0-0.4 at their closest; every other patient pair has its smallest MAD at 7.2 or more (blurred,
low-contrast frames of different patients, and the octagonal field of the 720 x 544 px recordings, which pulls the
hashes of different patients to 0.18). Tier [0.25, 4.0] links exactly the three pairs. A group is named after its
smallest patient id, so the three entries hold out the same patients (core's group hash, keyed by download_group cenbi).
Conflicting labels: a group whose patients carry more than one label of the entry's mode is dropped whole and counted
(conflicting_label_clusters, skip:conflicting_label_cluster): histopathology drops 060/061 (Hyperkeratosis vs Reinke’s
edema) and 148/166 (High grade dysplasia vs Reinke’s edema); lesion_type drops 148/166 (Malignant vs Benign);
leukoplakia drops all three pairs (Yes vs No).
Byte-identical copies inside a kept group keep the smallest relpath (skip:duplicate_image): 4 pairs inside one patient
(Patient006, Patient017, Patient018 twice) and, in lesion_type, the copy shared by Patient060 and Patient061.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.bmcells49 import read_xlsx
from data_engine.adapters.custom.group_links import cross_group_pairs, union
from data_engine.guard import assert_not_quarantined

MODES = ("histopathology", "lesion_type", "leukoplakia")
PATIENT = re.compile(r"^Patient(?P<n>\d{3})$")
TOPS = ("Benign", "Malignant")
ALLOWED_TOP_LEVEL = {"Benign", "Malignant", "_downloads", "_derived", "download_log.jsonl"}


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def read_patients(path: Path, sheet: str) -> dict[str, dict[str, str]]:
    """{patient: workbook row} from the label sheet; the one row without a patient must be the total of 'Number of
    Images'. Raises on a missing sheet or column, a duplicate patient or a wrong total."""
    book = read_xlsx(path)
    if sheet not in book:
        raise AdapterError(f"cenbi: {path.name} has no sheet {sheet!r} (sheets {sorted(book)})")
    rows = book[sheet]
    need = {"Patient", "Histopathology", "Type of Lesion", "Leukoplakia", "Number of Images"}
    if not rows or not need <= set(rows[0]):
        raise AdapterError(f"cenbi: sheet {sheet!r} lacks the columns {sorted(need - set(rows[0] if rows else {}))}")
    out: dict[str, dict[str, str]] = {}
    totals = []
    for r in rows:
        p = r["Patient"].strip()
        if not p:
            totals.append(r["Number of Images"])
            continue
        if p in out:
            raise AdapterError(f"cenbi: patient {p} listed twice in {path.name}")
        out[p] = r
    if totals != [str(sum(int(r["Number of Images"]) for r in out.values()))]:
        raise AdapterError(f"cenbi: total row(s) {totals} do not match the per-patient 'Number of Images'")
    return out


def list_layout(raw: Path, table: str, folder_classes: dict[str, str]) -> dict[str, tuple[str, list[Path]]]:
    """{patient: ('<top>/<class folder>', [image paths, sorted])}. Raises on any entry outside the expected layout."""
    top_level = {p.name for p in raw.iterdir()}
    extra = sorted(top_level - ALLOWED_TOP_LEVEL - {table})
    if extra or table not in top_level or not set(TOPS) <= top_level:
        raise AdapterError(f"cenbi: {raw} holds {sorted(top_level)}; expected {sorted(TOPS)} and {table!r} "
                           f"(unexpected: {extra})")
    folders = sorted(f"{t}/{c.name}" for t in TOPS for c in (raw / t).iterdir())
    if folders != sorted(folder_classes):
        raise AdapterError(f"cenbi: class folders {folders} differ from adapter_args.folder_classes {sorted(folder_classes)}")
    out: dict[str, tuple[str, list[Path]]] = {}
    for folder in folders:
        for pdir in sorted((raw / folder).iterdir()):
            m = PATIENT.match(pdir.name)
            if not (m and pdir.is_dir()):
                raise AdapterError(f"cenbi: unexpected entry {folder}/{pdir.name}")
            if pdir.name in out:
                raise AdapterError(f"cenbi: {pdir.name} is in {out[pdir.name][0]} and in {folder}")
            name = re.compile(rf"^P{m['n']} \(\d+\)\.jpg$")
            files = sorted(pdir.iterdir())
            bad = [f.name for f in files if not (f.is_file() and name.match(f.name))]
            if bad or not files:
                raise AdapterError(f"cenbi: unexpected or missing files in {folder}/{pdir.name}: {bad[:5]}")
            out[pdir.name] = (folder, files)
    return out


def check_tables(layout: dict, rows: dict, folder_classes: dict[str, str]) -> None:
    """The workbook and the folders describe the same patients, image counts and histopathology."""
    if set(layout) != set(rows):
        raise AdapterError(f"cenbi: patients only in the folders {sorted(set(layout) - set(rows))[:5]}, only in the "
                           f"workbook {sorted(set(rows) - set(layout))[:5]}")
    for p, (folder, files) in sorted(layout.items()):
        r = rows[p]
        if int(r["Number of Images"]) != len(files):
            raise AdapterError(f"cenbi: {p} has {len(files)} images, the workbook says {r['Number of Images']}")
        if folder_classes[folder] != r["Histopathology"]:
            raise AdapterError(f"cenbi: {p} is in {folder} ({folder_classes[folder]!r}) but its workbook histopathology "
                               f"is {r['Histopathology']!r}")


def source_value(mode: str, folder: str, row: dict) -> tuple[str, str | None]:
    """(value of the mode's label source, reason when a second source disagrees, else None) for one patient."""
    if mode == "histopathology":
        return row["Histopathology"], None          # the folder agrees (check_tables)
    if mode == "lesion_type":
        top = folder.split("/")[0]
        why = None if row["Type of Lesion"] == top else f"top folder {top!r}, workbook 'Type of Lesion' {row['Type of Lesion']!r}"
        return top, why
    if mode == "leukoplakia":
        return row["Leukoplakia"], None
    raise AdapterError(f"cenbi: unknown mode {mode!r} (expected one of {MODES})")


def patient_groups(patients: list[str], patient_of: dict[str, str], md5s: dict[str, str],
                   pairs: list) -> tuple[dict[str, str], int]:
    """({patient: group}, number of linked patient pairs): union-find over patients joined by a near-duplicate pair
    or a byte-identical file; a group is named after its smallest patient id."""
    links = {tuple(sorted((patient_of[a], patient_of[b]))) for a, b, _, _ in pairs}
    by_md5 = defaultdict(set)
    for rel, h in md5s.items():
        by_md5[h].add(patient_of[rel])
    for ps in by_md5.values():
        ps = sorted(ps)
        links |= {(ps[0], q) for q in ps[1:]}
    links = sorted((a, b) for a, b in links if a != b)
    return union(sorted(patients), links), len(links)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    mode = a["mode"]
    if mode not in MODES:
        raise AdapterError(f"cenbi: unknown mode {mode!r} (expected one of {MODES})")
    if not ctx.usable("train"):              # no official split: every image is official train
        return
    folder_classes = dict(a["folder_classes"])
    rows = read_patients(ctx.raw / a["label_table"], a.get("label_sheet", "Final"))
    layout = list_layout(ctx.raw, a["label_table"], folder_classes)
    check_tables(layout, rows, folder_classes)

    label_values = {str(k): v for k, v in a["label_values"].items()}
    native_of, conflicts, counts = {}, {}, Counter()
    for p, (folder, files) in sorted(layout.items()):
        value, why = source_value(mode, folder, rows[p])
        if value not in label_values:
            raise AdapterError(f"cenbi: {mode} value {value!r} of {p} is not in adapter_args.label_values")
        counts[label_values[value]] += len(files)
        if why:
            conflicts[p] = why
        else:
            native_of[p] = label_values[value]
    want = {str(k): int(v) for k, v in a["expected_counts"].items()}
    if dict(counts) != want:
        raise AdapterError(f"cenbi: images per label {dict(sorted(counts.items()))} differ from expected_counts "
                           f"{dict(sorted(want.items()))}")
    if sorted(conflicts) != sorted(a.get("expected_source_conflicts") or []):
        raise AdapterError(f"cenbi: label-source conflicts {conflicts} differ from expected_source_conflicts "
                           f"{a.get('expected_source_conflicts')}")

    paths = {f"{folder}/{p}/{f.name}": f for p, (folder, files) in layout.items() for f in files}
    patient_of = {rel: rel.split("/")[2] for rel in paths}
    md5s = {rel: _md5(path) for rel, path in sorted(paths.items())}
    pairs = cross_group_pairs(paths, patient_of, md5s, a["near_dup_tiers"], int(a.get("near_dup_thumb", 64)),
                              ctx.raw / "_derived" / "near_dup_pairs.json", int(a.get("workers", 8)))
    group_of, n_links = patient_groups(list(layout), patient_of, md5s, pairs)
    labels_in = defaultdict(set)
    for p, nat in native_of.items():
        labels_in[group_of[p]].add(nat)
    conflicted = {g for g, labs in labels_in.items() if len(labs) > 1}

    first: dict[str, str] = {}
    copies = set()
    for rel in sorted(paths):                # byte copies inside kept groups: keep the smallest relpath
        p = patient_of[rel]
        if p not in native_of or group_of[p] in conflicted:
            continue
        if md5s[rel] in first:
            copies.add(rel)
        else:
            first[md5s[rel]] = rel
    sizes = Counter(group_of.values())
    ctx.stats["patients"] += len(layout)
    ctx.stats["near_dup_pairs_cross_patient"] += len(pairs)
    ctx.stats["cross_patient_links"] += n_links
    ctx.stats["merged_patient_groups"] += sum(1 for k in sizes.values() if k > 1)
    ctx.stats["label_source_conflict_patients"] += len(conflicts)
    ctx.stats["conflicting_label_clusters"] += len(conflicted)
    ctx.stats["groups"] += len({group_of[p] for p in native_of} - conflicted)
    for rel in sorted(paths):
        p = patient_of[rel]
        if p in conflicts:
            ctx.stats["skip:label_source_conflict"] += 1
            continue
        if group_of[p] in conflicted:
            ctx.stats["skip:conflicting_label_cluster"] += 1
            continue
        if rel in copies:
            ctx.stats["skip:duplicate_image"] += 1
            continue
        with Image.open(paths[rel]) as im:
            w, h = im.size
        yield ctx.record(paths[rel], rel, "train", labels=[native_of[p]], size=[w, h], group_override=group_of[p],
                         patient=p)
