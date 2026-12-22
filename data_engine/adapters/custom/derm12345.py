"""DERM12345 adapter (registry entry derm12345_main_class, download_group derm12345).

Release (Harvard Dataverse doi:10.7910/DVN/DAXZ7P, version 2.1; Yilmaz et al., Sci Data 11:1302, 2024): 12,345 dermoscopic
JPEGs of 1,627 patients with an official patient-level split, training 9,860 and test 2,485 images (paper, Data Records).
The training images come in derm12345_train_part_1.zip and derm12345_train_part_2.zip (record description: 'please merge
derm12345_train_part_1 and derm12345_train_part_2 in one folder'), the training metadata in derm12345_metadata_train.csv,
fetched in its original CSV form (Dataverse ingested it as derm12345_metadata_train.tab). The test zip and the test
metadata are never fetched. The paper's metadata columns: Unique Image ID, Patient ID, Image Type, Copyright License,
Split, Super Class, Malignancy, Main Class 1, Main Class 2, Sub Class, Label.

Nothing of the release was read before the ledger stamp (NA-11 of docs/overhaul_addendum_newdata_2026-12-21.md), so
column names, value spellings and the zips' folder layout are the paper's until the builder confirms them, and this
module checks them strictly instead of guessing:
- each role (id, patient, split, label) must match exactly one header field (adapter_args.columns lists the accepted
  names, compared without case, spaces or punctuation);
- the table must have adapter_args.expected_table_rows rows (the paper's 9,860) and unique, non-empty ids and patients;
- the label column is the Super Class (plan section 3.2 row 2: the main classes are nevus subtypes, so the super-class
  column is used); every value must name exactly one registry native (same comparison) or be listed in
  adapter_args.label_values; anything else raises with the value counts;
- the released file splits the paper's Super Class over two columns, super_class ('melanocytic', 'nonmelanocytic') and
  malignancy ('benign', 'indeterminate', 'malignant'); with adapter_args.label_join the value compared is the two joined
  ('melanocytic benign' = the paper's 'Melanocytic Benign'); no classes are merged or split;
- rows whose Split is not a training value are skipped before any file is looked up (ctx.usable);
- ids on adapter_args.exclude_ids_file (data_engine/fetch_lists/derm12345_v1_nontrain.json, written by
  data_engine.fetch_lists.derm12345_members ids: version-2.1 training ids that were not version-1.0 training ids, NA-10)
  are skipped before any file is looked up; the module refuses to run until that file exists;
- rows of the subclasses in adapter_args.exclude_sub_classes (dfsp and mpd: the paper did not split these two by lesion,
  so a training image may show a lesion of the official test split; coordinator's decision of 2026-12-22) are skipped
  before any file is looked up; their number must equal adapter_args.expected_sub_class_rows, or, before that is
  recorded, lie between 1 and the paper's 13 images;
- images are found by file stem anywhere under the raw folder (both zips, whatever their folders); a stem that occurs
  twice raises, and a kept id without an image raises unless adapter_args.allow_missing names it.
All checks run on the table and the file listing before the first record is yielded; no image file is opened here.
Records: one label (the super class) per image, group = Patient ID, holdout by the core group hash (holdout_frac 0.08).
"""
from __future__ import annotations

import csv
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import IMG_EXTS, AdapterError, Context

FETCH_LISTS = Path(__file__).resolve().parents[2] / "fetch_lists"
ROLES = ("id", "patient", "split", "label", "sub_class")
DEFAULT_COLUMNS = {"id": ["Unique Image ID"], "patient": ["Patient ID"], "split": ["Split"], "label": ["Super Class"],
                   "sub_class": ["Sub Class"], "malignancy": ["Malignancy"]}
MAX_SUB_CLASS_ROWS = 13                  # paper Table 2, both splits: dfsp 4 + mpd 9
SKIP_DIRS = {"_downloads", "_derived", "__MACOSX"}


def norm(s) -> str:
    """Comparison key for header names and label values: lower case, letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def id_key(value: str) -> str:
    """An image id as the table gives it, without an image-file extension (the files are matched by stem)."""
    v = str(value).strip()
    p = Path(v)
    return p.stem if p.suffix.lower() in IMG_EXTS else v


def resolve_columns(header: list[str], columns: dict | None, roles=ROLES, optional=()) -> dict[str, str]:
    """role -> the one header field whose comparison key equals that of an accepted name; raises for a required role
    that matches no field or several. An optional role that does not match exactly one field is left out."""
    columns = {**DEFAULT_COLUMNS, **(columns or {})}
    out = {}
    for role in tuple(roles) + tuple(optional):
        want = {norm(n) for n in columns[role]}
        hits = [h for h in header if norm(h) in want]
        if len(hits) == 1:
            out[role] = hits[0]
        elif role not in optional:
            raise AdapterError(f"derm12345: column {role!r} must match exactly one header field of {header!r} "
                               f"(accepted: {columns[role]!r}; found {hits!r})")
    return out


def read_table(path: Path, args: dict, expected_rows: int | None = None, roles=ROLES,
               optional=()) -> tuple[list[dict], dict[str, str]]:
    """Rows of a training metadata table and the resolved columns. Raises on a missing file, an unresolvable required
    column, an empty or duplicate id, an empty patient id (when 'patient' is a required role), or a row count other than
    expected_rows (when given)."""
    if not path.is_file():
        raise AdapterError(f"derm12345: metadata table {path} not found")
    with open(path, newline="", encoding=args.get("encoding", "utf-8-sig")) as fh:
        reader = csv.DictReader(fh, delimiter=args.get("sep", ","))
        header = [h for h in (reader.fieldnames or [])]
        cols = resolve_columns(header, args.get("columns"), roles, optional)
        rows = list(reader)
    if expected_rows is not None and len(rows) != int(expected_rows):
        raise AdapterError(f"derm12345: {path.name} has {len(rows)} rows, expected {expected_rows} "
                           "(adapter_args.expected_table_rows)")
    keys = Counter()
    for i, row in enumerate(rows):
        key = id_key(row.get(cols["id"]) or "")
        if not key:
            raise AdapterError(f"derm12345: {path.name} row {i + 2} has no image id")
        if "patient" in roles and not str(row.get(cols["patient"]) or "").strip():
            raise AdapterError(f"derm12345: {path.name} row {i + 2} ({key}) has no patient id")
        keys[key] += 1
    dup = sorted(k for k, c in keys.items() if c > 1)
    if dup:
        raise AdapterError(f"derm12345: {path.name} lists {len(dup)} image id(s) more than once, e.g. {dup[:5]}")
    return rows, cols


def label_roles(args: dict) -> tuple[str, ...]:
    """The extra column role that adapter_args.label_join appends to the label value (checked), or none."""
    join = args.get("label_join")
    if join not in (None, "malignancy"):
        raise AdapterError(f"derm12345: adapter_args.label_join must be 'malignancy' or absent, not {join!r}")
    return (join,) if join else ()


def label_value(row: dict, cols: dict, args: dict) -> str:
    return " ".join(str(row.get(cols[r]) or "").strip() for r in ("label", *label_roles(args)))


def label_map(entry: dict, args: dict) -> dict[str, str]:
    """comparison key -> registry native: each native under its own key, plus adapter_args.label_values (exact file
    spellings, added by the builder when the file does not spell a class as the paper does)."""
    natives = [lab["native"] for lab in entry["labels"]]
    out: dict[str, str] = {}
    for n in natives:
        if norm(n) in out:
            raise AdapterError(f"derm12345: natives {out[norm(n)]!r} and {n!r} compare equal")
        out[norm(n)] = n
    for raw, native in (args.get("label_values") or {}).items():
        if native not in natives:
            raise AdapterError(f"derm12345: label_values maps {raw!r} to {native!r}, which is not a registry native")
        if out.get(norm(raw), native) != native:
            raise AdapterError(f"derm12345: label_values {raw!r} conflicts with native {out[norm(raw)]!r}")
        out[norm(raw)] = native
    return out


def load_exclusion(args: dict) -> set[str]:
    """The NA-10 list (version-2.1 training ids that were not version-1.0 training ids). Refuses to run without it."""
    name = args.get("exclude_ids_file")
    if not name or Path(name).name != name:
        raise AdapterError("derm12345: adapter_args.exclude_ids_file must name a file in data_engine/fetch_lists/")
    path = FETCH_LISTS / name
    if not path.is_file():
        raise AdapterError(f"derm12345: {path} does not exist yet; run `uv run python -m "
                           "data_engine.fetch_lists.derm12345_members ids` after the metadata download (NA-10)")
    data = json.loads(path.read_text())
    ids = data["ids"]
    if not isinstance(ids, list) or data.get("count") != len(ids):
        raise AdapterError(f"derm12345: {path.name} must hold an 'ids' list and its 'count'")
    return {id_key(i) for i in ids}


def sub_class_excluded(rows: list[dict], cols: dict, args: dict) -> dict[str, str]:
    """image id -> subclass code for the rows whose Sub Class is named in adapter_args.exclude_sub_classes ({code:
    [accepted spellings]}). `rows` are the training rows. Raises when the numbers per code are not
    adapter_args.expected_sub_class_rows or, while that is not recorded, when none or more than the paper's 13 match."""
    names: dict[str, str] = {}
    for code, spellings in (args.get("exclude_sub_classes") or {}).items():
        for s in [code, *spellings]:
            names[norm(s)] = code
    if not names:
        return {}
    out = {id_key(r[cols["id"]]): names[norm(r.get(cols["sub_class"]) or "")] for r in rows
           if norm(r.get(cols["sub_class"]) or "") in names}
    counts = {code: sum(c == code for c in out.values()) for code in args["exclude_sub_classes"]}
    expected = args.get("expected_sub_class_rows")
    if counts != expected if expected is not None else not 1 <= len(out) <= MAX_SUB_CLASS_ROWS:
        raise AdapterError(f"derm12345: rows per excluded subclass are {counts}, expected "
                           f"{expected or f'1 to {MAX_SUB_CLASS_ROWS} in all'} (adapter_args.exclude_sub_classes)")
    return out


def index_images(raw: Path) -> dict[str, str]:
    """file stem -> path relative to raw, for every image file below raw (the downloader's _downloads/ and
    _derived/ folders, __MACOSX and hidden files excluded). A stem that occurs twice raises."""
    index: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(raw):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for fn in sorted(filenames):
            if fn.startswith(".") or Path(fn).suffix.lower() not in IMG_EXTS:
                continue
            rel = Path(dirpath, fn).relative_to(raw).as_posix()
            stem = Path(fn).stem
            if stem in index:
                raise AdapterError(f"derm12345: image stem {stem!r} occurs twice ({index[stem]}, {rel})")
            index[stem] = rel
    return index


def scan(ctx: Context) -> tuple[list[tuple[dict, str, str, str]], dict[str, str]]:
    """(items, columns): validated (row, relpath, official split, native) for every usable training row, in table
    order, and the resolved columns; raises on any deviation listed in the module docstring. Rows of another split and
    excluded ids are skipped (counted) before any file is looked up."""
    a = ctx.args
    rows, cols = read_table(ctx.raw / a["table"], a, a.get("expected_table_rows"), ROLES + label_roles(a))
    excluded = load_exclusion(a)
    labels = label_map(ctx.entry, a)
    sub = sub_class_excluded([r for r in rows if ctx._alias(str(r.get(cols["split"]) or "").strip()) == "train"], cols, a)
    index = index_images(ctx.raw)
    allow_missing = {id_key(i) for i in (a.get("allow_missing") or [])}
    unknown, missing, items, seen = Counter(), [], [], set()
    for row in rows:
        key = id_key(row[cols["id"]])
        split = ctx._alias(str(row.get(cols["split"]) or "").strip()) or "unknown"
        if not ctx.usable(split):                       # test or unknown split: never looked up
            continue
        if key in excluded:
            ctx.stats["skip:not_v1_training_id"] += 1
            continue
        if key in sub:
            ctx.stats[f"skip:sub_class:{sub[key]}"] += 1
            continue
        value = label_value(row, cols, a)
        native = labels.get(norm(value))
        if native is None:
            unknown[value] += 1
            continue
        rel = index.get(key)
        if rel is None:
            if key not in allow_missing:
                missing.append(key)
            ctx.stats["skip:missing_image"] += 1
            continue
        seen.add(key)
        items.append((row, rel, split, native))
    if unknown:
        raise AdapterError(f"derm12345: label values that name no registry native: {dict(unknown)} "
                           "(add the file's spelling to adapter_args.label_values after checking it)")
    if missing:
        raise AdapterError(f"derm12345: {len(missing)} kept training id(s) have no image file, e.g. {missing[:5]}")
    stale = allow_missing & seen
    if stale:
        raise AdapterError(f"derm12345: adapter_args.allow_missing names ids that have an image: {sorted(stale)[:5]}")
    ctx.stats["image_without_kept_row"] += len(set(index) - seen)
    return items, cols


def iter_records(ctx: Context) -> Iterator[dict]:
    items, cols = scan(ctx)
    for row, rel, split, native in items:
        ctx.stats[f"class:{native}"] += 1
        yield ctx.record(ctx.raw / rel, rel, split, row=row, labels=[native],
                         group_override=str(row[cols["patient"]]).strip())
