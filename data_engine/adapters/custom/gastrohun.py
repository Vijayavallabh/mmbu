"""GastroHUN adapter (registry gastrohun_stations; download_group gastrohun).

Release: figshare 27308133 version 1 (the only version; Bravo D et al., 'GastroHUN an Endoscopy Dataset of Complete
Systematic Screening Protocol for the Stomach', Sci Data 12:102, 2025, doi:10.1038/s41597-025-04401-5): 8,834 still
images of 387 patients, each labelled by four gastroenterologists with one of the 22 photo-documentation stations of
Kenshi Yao's systematic screening protocol for the stomach (SSS) or NA, with agreement columns, and an official split by
patient in image_classification.csv (column set_type; Train 270 patients / 6,165 images, Validation 58 / 1,316, Test
59 / 1,353, of which 803 with complete agreement; paper Tables 4-5 and the file).

On disk after the stamp (fetch_config gastrohun.extract: range_members, into_stem; only the members of
fetch_lists/gastrohun_members.json, which data_engine.fetch_lists.gastrohun_members builds from the split file):
  <raw>/official_splits/<...>/image_classification.csv   the official split file (official_splits.zip)
  <raw>/metadata/<...>/gastrohun-image-metadata.json     the image metadata (metadata.zip; not read here)
  <raw>/Labeled Images/<...>/<uuid>.jpg                  only the images of Train rows that carry a station label
Nothing of the Validation or Testing rows, the sequences or the videos is fetched.

Rows (training_rows): a row's split comes from its set_type value (adapter_args.split_values: Train,
Validation, Test); an unknown value raises. A Validation or Testing row is set aside at once: its patient and file
name are used only for the consistency checks below (every file name once, every patient in one split), and its label
columns are never used or counted. A Train row's consensus value (adapter_args.columns.label, 'Complete agreement': all
four experts agree; paper Table 3 'Agreement Types') is a station code (the registry natives, G1 ... P6), a drop value
(adapter_args.drop_values: 'OTHERCLASS', the paper's NA, the 'unqualified' class: 'Images where the intended category is not clearly visible, or
a documented lesion is present', Fig. 1), or a no-agreement value (adapter_args.no_agreement_values, the column's value
when the four experts disagree, recorded at the member review); any other value raises.

Refusals (AdapterError), all before any image is opened:
  - the member review is not recorded yet (adapter_args.no_agreement_values is null);
  - the registry natives are not the 22 station codes; a configured column is missing from the split file;
  - a file name on two rows, a patient in two splits, or a count other than adapter_args.expected (the paper's numbers);
  - an archive or folder of adapter_args.never_open below <raw> (e.g. the whole 'Labeled Images.zip', which holds the
    Validation and Testing images, or any sequence or video archive);
  - an image file below images_root whose name is not a Train row with a station label (evaluation material or an
    unlisted member on disk), two image files with one name, or a selected Train image that is missing.
Records: one per selected Train row: labels [station code], no boxes, no count (this entry cannot count). Group: the
patient (num_patient), so the 8% holdout (holdout_frac 0.08) holds out whole patients.
"""
from __future__ import annotations

import csv
import fnmatch
import io
from collections import Counter
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context, walk_images
from data_engine.guard import assert_not_quarantined

# The 22 SSS station codes in photo order (paper, Methods 'Endoscopy procedure': photos 1-22; Fig. 1 caption: 'L for
# lesser curvature, A for anterior wall, G for greater curvature, and P for posterior wall').
STATIONS = ("G1", "A1", "L1", "P1", "G2", "A2", "L2", "P2", "G3", "A3", "L3", "P3",
            "G4", "A4", "L4", "P4", "A5", "L5", "P5", "A6", "L6", "P6")
COLUMN_KEYS = ("patient", "image", "split", "label")
SPLITS = ("train", "val", "test")


def _value(v) -> str:
    return "" if v is None else str(v).strip()


def _basename(name: str) -> str:
    return name.replace("\\", "/").rsplit("/", 1)[-1]


def review_missing(args: dict) -> list[str]:
    """adapter_args that only the member review (after the stamp) can set; non-empty means 'not reviewed yet'."""
    return [k for k in ("no_agreement_values",) if args.get(k) is None]


def training_rows(text: str, args: dict, natives) -> tuple[dict[str, dict], dict]:
    """Parse the split table (the text of image_classification.csv). Returns ({file name: {"patient", "label"}} of the
    Train rows whose consensus value is a station code, counts). Raises AdapterError on drift (see the module doc)."""
    cols = dict(args.get("columns") or {})
    if sorted(cols) != sorted(COLUMN_KEYS) or not all(_value(c) for c in cols.values()):
        raise AdapterError(f"gastrohun: adapter_args.columns must name {list(COLUMN_KEYS)}")
    split_values = {str(k): str(v) for k, v in (args.get("split_values") or {}).items()}
    if not split_values or set(split_values.values()) - set(SPLITS):
        raise AdapterError(f"gastrohun: adapter_args.split_values must map set_type values to {list(SPLITS)}")
    stations = set(natives)
    drop = {_value(v) for v in args.get("drop_values") or []}
    no_agreement = {_value(v) for v in args.get("no_agreement_values") or []}
    if drop & stations or no_agreement & stations or drop & no_agreement:
        raise AdapterError("gastrohun: drop_values, no_agreement_values and the station codes must not overlap")
    suffix = str(args.get("filename_suffix") or "")
    reader = csv.DictReader(io.StringIO(text), delimiter=str(args.get("sep") or ","))
    header = [h.strip() if h else h for h in (reader.fieldnames or [])]
    reader.fieldnames = header
    missing = [c for c in cols.values() if c not in header]
    if missing:
        raise AdapterError(f"gastrohun: split table lacks columns {missing} (header {header[:20]})")
    counts: Counter = Counter()
    seen: set[str] = set()
    split_of_patient: dict[str, str] = {}
    patients: dict[str, set] = {s: set() for s in SPLITS}
    out: dict[str, dict] = {}
    for row in reader:
        raw_split = _value(row.get(cols["split"]))
        if raw_split not in split_values:
            raise AdapterError(f"gastrohun: unknown {cols['split']} value {raw_split!r} (adapter_args.split_values)")
        split = split_values[raw_split]
        patient, name = _value(row.get(cols["patient"])), _basename(_value(row.get(cols["image"])))
        if not patient or not name:
            raise AdapterError(f"gastrohun: a {raw_split} row without a patient or a file name")
        name += suffix
        if name in seen:
            raise AdapterError(f"gastrohun: file name {name!r} is on two rows of the split table")
        seen.add(name)
        if split_of_patient.setdefault(patient, split) != split:
            raise AdapterError(f"gastrohun: patient {patient!r} is in two splits ({split_of_patient[patient]}, {split})")
        patients[split].add(patient)
        counts[f"rows:{split}"] += 1
        if split != "train":                       # evaluation rows: no label column is used or counted
            continue
        value = _value(row.get(cols["label"]))
        if value in stations:
            out[name] = {"patient": patient, "label": value}
            counts["train:station"] += 1
            counts[f"train_label:{value}"] += 1
        elif value in drop:
            counts["train:dropped"] += 1
            counts[f"train_drop:{value}"] += 1
        elif value in no_agreement:
            counts["train:no_agreement"] += 1
        else:
            raise AdapterError(f"gastrohun: Train row {name!r}: {cols['label']} value {value!r} is no station code, "
                               "drop value or no-agreement value")
    for s in SPLITS:
        counts[f"patients:{s}"] = len(patients[s])
    counts["train:labelled"] = counts["train:station"] + counts["train:dropped"]
    expected = {str(k): int(v) for k, v in (args.get("expected") or {}).items()}
    got = {"train_rows": counts["rows:train"], "train_patients": counts["patients:train"],
           "val_patients": counts["patients:val"], "test_patients": counts["patients:test"],
           "train_labelled_rows": counts["train:labelled"]}
    unknown = set(expected) - set(got)
    if unknown:
        raise AdapterError(f"gastrohun: adapter_args.expected has unknown keys {sorted(unknown)}")
    wrong = {k: (got[k], v) for k, v in expected.items() if got[k] != v}
    if wrong:
        raise AdapterError(f"gastrohun: counts differ from adapter_args.expected (got, expected): {wrong}")
    return out, dict(sorted(counts.items()))


def split_table(raw: Path, args: dict) -> Path:
    pattern = str(args.get("split_csv_glob") or "")
    hits = sorted(raw.glob(pattern)) if pattern else []
    if len(hits) != 1:
        raise AdapterError(f"gastrohun: adapter_args.split_csv_glob {pattern!r} matches {len(hits)} files, not one")
    return hits[0]


def check_never_open(raw: Path, patterns) -> None:
    for pat in patterns or []:
        hits = sorted(raw.glob(str(pat)))
        if hits:
            raise AdapterError(f"gastrohun: {hits[0]} is outside the training material (adapter_args.never_open); "
                               "it is never read")


def image_index(root: Path, args: dict) -> dict[str, str]:
    """{file name: path relative to root} of the image files below root; two files with one name raise."""
    out: dict[str, str] = {}
    skip = [str(p) for p in args.get("ignore_names") or []]
    for rel in walk_images(root):
        name = _basename(rel)
        if any(fnmatch.fnmatch(name, p) for p in skip):
            continue
        if name in out:
            raise AdapterError(f"gastrohun: two image files named {name!r} ({out[name]}, {rel})")
        out[name] = rel
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    if natives != list(STATIONS):
        raise AdapterError("gastrohun: the registry natives must be the 22 SSS station codes in photo order")
    todo = review_missing(a)
    if todo:
        raise AdapterError(f"gastrohun: adapter_args {todo} are set at the member review (after the stamp); "
                           "run data_engine.fetch_lists.gastrohun_members --review first")
    if not ctx.usable("train"):                   # only official Train rows are ever on disk
        return
    check_never_open(ctx.raw, a.get("never_open"))
    table = split_table(ctx.raw, a)
    assert_not_quarantined(table)
    rows, counts = training_rows(table.read_text(encoding=a.get("encoding", "utf-8-sig")), a, natives)
    ctx.stats.update({f"table:{k}": v for k, v in counts.items() if not k.startswith("train_label:")})
    prefix = str(a.get("images_root") or "")
    if not prefix:
        raise AdapterError("gastrohun: adapter_args.images_root missing")
    root = ctx.raw / prefix
    on_disk = image_index(root, a)
    extra = sorted(set(on_disk) - set(rows))
    if extra:
        raise AdapterError(f"gastrohun: {len(extra)} image file(s) below {prefix}/ are not Train rows with a station "
                           f"label (evaluation material or unlisted members never belong on disk), e.g. {extra[:3]}")
    missing = sorted(set(rows) - set(on_disk))
    if missing:
        raise AdapterError(f"gastrohun: {len(missing)} selected Train image(s) are not on disk, e.g. {missing[:3]}")
    for name in sorted(rows, key=lambda n: on_disk[n]):
        path = root / on_disk[name]
        assert_not_quarantined(path)
        info = rows[name]
        ctx.stats[f"station:{info['label']}"] += 1
        yield ctx.record(path, f"{prefix}/{on_disk[name]}", "train", labels=[info["label"]],
                         group_override=f"patient_{info['patient']}")
