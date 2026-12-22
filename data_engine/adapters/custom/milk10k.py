"""MILK10k adapter (registry entry milk10k_diagnosis, download_group milk10k).

Release (ISIC challenge data page, MILK10k table; ISIC Archive collection 425, doi:10.34970/648456; CC BY-NC 4.0): the
official training set of the MILK10k challenge, 10,480 JPEG images of 5,240 lesions. Every lesion has one clinical
close-up and one dermoscopic image (landing page: 'Each lesion is composed of one clinical close-up image and one
dermoscopic image'; ISIC image facets of collection 425: image_type 'dermoscopic' 5,240 and 'clinical: close-up' 5,240).
Training files (data page): MILK10k_Training_Input.zip (the images), MILK10k_Training_GroundTruth.csv ('5,240 lesion
diagnoses'), MILK10k_Training_Metadata.csv ('10,480 metadata entries, for 5,240 lesions') and
MILK10k_Training_Supplement.csv (read only by data_engine/fetch_lists/milk10k_linked_lesions.py). The MILK10k Benchmark
test files are never fetched.

Nothing of the release was read before the ledger stamp (NA-11 of docs/overhaul_addendum_newdata_2026-12-21.md), so the
column names, value spellings and the zip layout are those of the public documents until the builder confirms them. This
module checks them strictly instead of guessing:
- ground truth: one header field for the role 'lesion' (adapter_args.columns lists accepted names in priority order,
  compared without case or punctuation) and exactly one header field per registry native (the 11 category codes, the
  landing page's response columns); every category cell is the number 0 or 1 (e.g. '1.0'); every row has exactly one 1;
  lesion ids are unique and non-empty; the row count equals adapter_args.expected_lesions;
- metadata: one header field per role 'lesion', 'image' and 'image_type'; image ids are unique and non-empty; the row count
  equals adapter_args.expected_images; every image's lesion is a ground-truth lesion, and every ground-truth lesion has
  exactly one image of each type of adapter_args.image_types (types compared without case or punctuation; an unknown
  type raises);
- lesions on the linked-lesion list (adapter_args.linked_lesions_file in data_engine/fetch_lists/, written after the stamp
  by data_engine.fetch_lists.milk10k_linked_lesions: lesions whose metadata name an earlier ISIC image or lesion, and
  lesions whose ISIC lesion id has public images outside MILK10k) are skipped with both images before any image file is
  looked up. The module refuses to run until that list exists with its ISIC API step done (READY item 17's cautious
  default of the addendum's section 3.3 row 7);
- images are found by file stem (the image id) anywhere under the raw folder outside _downloads/ and _derived/. A stem
  that occurs twice raises, a kept image without a file raises, and an image file whose stem is not a training-metadata
  image raises (the include list writes only listed training images, so such a file means the layout differs).
All checks run on the tables and the file listing before the first record is yielded; no image file is opened here.

Records: one per image; labels = [the lesion's category]; group = the lesion id (both images of a lesion fall on the
same side of the holdout; the release has no patient id); split by the core group hash (holdout_frac 0.08, keyed by the
download group); image_type (the metadata value), metadata_overrides {submodality: ...} and context_override from
adapter_args.image_types, for consumers that honour record-level overrides (the registry card has no entry-wide
submodality: metadata.submodality_note). adapter_args.use_image_types (optional) yields only the named types, e.g. the
dermoscopic images alone; the pairing checks above still run on both types.
"""
from __future__ import annotations

import csv
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import IMG_EXTS, AdapterError, Context

FETCH_LISTS = Path(__file__).resolve().parents[2] / "fetch_lists"
DEFAULT_COLUMNS = {"lesion": ["lesion_id", "lesion"], "image": ["isic_id", "image_id", "image", "image_name"],
                   "image_type": ["image_type"]}
SKIP_DIRS = {"_downloads", "_derived", "__MACOSX"}


def norm(s) -> str:
    """Comparison key for header names, category codes and image types: lower case, letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def id_key(value) -> str:
    """An image id as a table gives it, without an image-file extension (files are matched by stem)."""
    v = str(value or "").strip()
    p = Path(v)
    return p.stem if p.suffix.lower() in IMG_EXTS else v


def pick_column(header: list[str], role: str, columns: dict | None, table: str, required: bool = True) -> str | None:
    """The header field of a role: the first accepted name (adapter_args.columns, else DEFAULT_COLUMNS) that some header
    field equals under norm(). Raises when a required role matches nothing or when one accepted name matches two
    fields."""
    names = (columns or {}).get(role) or DEFAULT_COLUMNS[role]
    for name in names:
        hits = [h for h in header if norm(h) == norm(name)]
        if len(hits) > 1:
            raise AdapterError(f"milk10k: {table}: header fields {hits!r} both match {role!r} name {name!r}")
        if hits:
            return hits[0]
    if required:
        raise AdapterError(f"milk10k: {table}: no header field for {role!r} (accepted: {names!r}; header {header!r})")
    return None


def read_csv(path: Path, encoding: str = "utf-8-sig") -> tuple[list[str], list[dict]]:
    if not path.is_file():
        raise AdapterError(f"milk10k: table {path} not found")
    with open(path, newline="", encoding=encoding) as fh:
        reader = csv.DictReader(fh)
        header = list(reader.fieldnames or [])
        return header, list(reader)


def unit_cell(value, where: str) -> int:
    try:
        x = float(str(value).strip())
    except ValueError:
        raise AdapterError(f"milk10k: {where}: category cell {value!r} is not a number") from None
    if x not in (0.0, 1.0):
        raise AdapterError(f"milk10k: {where}: category cell {value!r} is neither 0 nor 1")
    return int(x)


def read_ground_truth(path: Path, natives: list[str], args: dict) -> tuple[dict[str, str], dict]:
    """lesion id -> registry native, and the columns used. One-hot rows over the registry natives (see module doc)."""
    header, rows = read_csv(path, args.get("encoding", "utf-8-sig"))
    lesion_col = pick_column(header, "lesion", args.get("columns"), path.name)
    cat_cols = {}
    for n in natives:
        hits = [h for h in header if norm(h) == norm(n)]
        if len(hits) != 1:
            raise AdapterError(f"milk10k: {path.name}: category {n!r} must match exactly one header field of {header!r} "
                               f"(found {hits!r})")
        cat_cols[n] = hits[0]
    expected = args.get("expected_lesions")
    if expected is not None and len(rows) != int(expected):
        raise AdapterError(f"milk10k: {path.name} has {len(rows)} rows, expected {expected} "
                           "(adapter_args.expected_lesions)")
    out: dict[str, str] = {}
    for i, row in enumerate(rows):
        lesion = str(row.get(lesion_col) or "").strip()
        if not lesion:
            raise AdapterError(f"milk10k: {path.name} row {i + 2} has no lesion id")
        if lesion in out:
            raise AdapterError(f"milk10k: {path.name} lists lesion {lesion!r} twice")
        hot = [n for n, col in cat_cols.items() if unit_cell(row.get(col), f"{path.name} row {i + 2} ({lesion})")]
        if len(hot) != 1:
            raise AdapterError(f"milk10k: {path.name} row {i + 2} ({lesion}) has {len(hot)} positive categories "
                               f"{hot!r}, expected exactly one")
        out[lesion] = hot[0]
    return out, {"lesion": lesion_col, "categories": cat_cols}


def type_map(args: dict) -> dict[str, tuple[str, dict]]:
    """norm(image type) -> (the configured type name, its {submodality, context})."""
    out = {}
    for name, spec in (args.get("image_types") or {}).items():
        if norm(name) in out:
            raise AdapterError(f"milk10k: image_types {out[norm(name)][0]!r} and {name!r} compare equal")
        out[norm(name)] = (name, dict(spec or {}))
    if not out:
        raise AdapterError("milk10k: adapter_args.image_types is empty")
    return out


def read_metadata(path: Path, lesions: dict[str, str], args: dict) -> tuple[list[dict], dict]:
    """[{image, lesion, type, row}] in table order, and the columns used. Checks the pairing (see module doc)."""
    header, rows = read_csv(path, args.get("encoding", "utf-8-sig"))
    cols = {r: pick_column(header, r, args.get("columns"), path.name) for r in ("lesion", "image", "image_type")}
    expected = args.get("expected_images")
    if expected is not None and len(rows) != int(expected):
        raise AdapterError(f"milk10k: {path.name} has {len(rows)} rows, expected {expected} "
                           "(adapter_args.expected_images)")
    types = type_map(args)
    items, seen, unknown = [], set(), Counter()
    per_lesion: dict[str, Counter] = defaultdict(Counter)
    for i, row in enumerate(rows):
        image, lesion = id_key(row.get(cols["image"])), str(row.get(cols["lesion"]) or "").strip()
        raw_type = str(row.get(cols["image_type"]) or "").strip()
        if not image or not lesion:
            raise AdapterError(f"milk10k: {path.name} row {i + 2} has no image id or no lesion id")
        if image in seen:
            raise AdapterError(f"milk10k: {path.name} lists image {image!r} twice")
        seen.add(image)
        if lesion not in lesions:
            raise AdapterError(f"milk10k: {path.name} row {i + 2}: lesion {lesion!r} of {image!r} has no ground-truth row")
        if norm(raw_type) not in types:
            unknown[raw_type] += 1
            continue
        per_lesion[lesion][types[norm(raw_type)][0]] += 1
        items.append({"image": image, "lesion": lesion, "type": raw_type, "row": row})
    if unknown:
        raise AdapterError(f"milk10k: {path.name}: image types not in adapter_args.image_types: {dict(unknown)}")
    want = Counter({name: 1 for name, _ in types.values()})
    bad = sorted(les for les in lesions if per_lesion.get(les, Counter()) != want)
    if bad:
        raise AdapterError(f"milk10k: {len(bad)} lesion(s) do not have exactly one image of each type "
                           f"{sorted(want)}, e.g. {[(b, dict(per_lesion.get(b, {}))) for b in bad[:3]]}")
    return items, cols


def load_linked(args: dict) -> set[str]:
    """The linked-lesion list (lesion ids). Refuses to run without it, or before its ISIC API step is done."""
    name = args.get("linked_lesions_file")
    if not name or Path(name).name != name:
        raise AdapterError("milk10k: adapter_args.linked_lesions_file must name a file in data_engine/fetch_lists/")
    path = FETCH_LISTS / name
    if not path.is_file():
        raise AdapterError(f"milk10k: {path} does not exist yet; run `uv run python -m "
                           "data_engine.fetch_lists.milk10k_linked_lesions build` and `... api` after the download of the "
                           "training tables (READY item 17)")
    data = json.loads(path.read_text())
    ids = data.get("ids")
    if not isinstance(ids, list) or data.get("count") != len(ids):
        raise AdapterError(f"milk10k: {path.name} must hold an 'ids' list and its 'count'")
    if not data.get("api"):
        raise AdapterError(f"milk10k: {path.name}: the ISIC API step has not run (`... milk10k_linked_lesions api`); "
                           "lesions sharing an ISIC lesion id with earlier images are not yet known")
    return {str(i).strip() for i in ids}


def index_images(raw: Path) -> dict[str, str]:
    """file stem -> path relative to raw, for every image file below raw (the downloader's _downloads/ and _derived/
    folders, __MACOSX and hidden files excluded). A stem that occurs twice raises."""
    index: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(raw):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for fn in sorted(filenames):
            if fn.startswith(".") or Path(fn).suffix.lower() not in IMG_EXTS:
                continue
            rel = Path(dirpath, fn).relative_to(raw).as_posix()
            stem = Path(fn).stem
            if stem in index:
                raise AdapterError(f"milk10k: image stem {stem!r} occurs twice ({index[stem]}, {rel})")
            index[stem] = rel
    return index


def scan(ctx: Context) -> list[tuple[dict, str, str]]:
    """(metadata item, relpath, native) for every image of every kept lesion, in metadata order; raises on any deviation
    listed in the module docstring. Linked lesions are skipped (counted) before any file is looked up."""
    a = ctx.args
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    lesions, _ = read_ground_truth(ctx.raw / a["ground_truth"], natives, a)
    items, _ = read_metadata(ctx.raw / a["metadata_table"], lesions, a)
    linked = load_linked(a)
    stale = linked - set(lesions)
    if stale:
        raise AdapterError(f"milk10k: the linked-lesion list names {len(stale)} lesion(s) that are not training lesions, "
                           f"e.g. {sorted(stale)[:3]}")
    index = index_images(ctx.raw)
    out, missing = [], []
    for it in items:
        if it["lesion"] in linked:
            ctx.stats["skip:linked_lesion_image"] += 1
            continue
        rel = index.get(it["image"])
        if rel is None:
            missing.append(it["image"])
            continue
        out.append((it, rel, lesions[it["lesion"]]))
    if missing:
        raise AdapterError(f"milk10k: {len(missing)} kept training image(s) have no file, e.g. {missing[:5]}")
    unlisted = sorted(set(index) - {it["image"] for it in items})
    if unlisted:
        raise AdapterError(f"milk10k: {len(unlisted)} image file(s) are not training-metadata images, e.g. "
                           f"{[index[s] for s in unlisted[:5]]}")
    ctx.stats["lesions_linked_skipped"] += len(linked)
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    types = type_map(ctx.args)
    use = ctx.args.get("use_image_types")               # optional: yield only these types (e.g. dermoscopic only)
    use = None if use is None else {norm(u) for u in use}
    if use is not None and not use <= set(types):
        raise AdapterError(f"milk10k: use_image_types {ctx.args['use_image_types']!r} names a type that "
                           "adapter_args.image_types does not define")
    for it, rel, native in scan(ctx):
        split = ctx.official_split(rel, it["row"])      # only official training files exist on disk: 'train'
        if not ctx.usable(split):
            continue
        if use is not None and norm(it["type"]) not in use:
            ctx.stats["skip:image_type_not_used"] += 1
            continue
        name, spec = types[norm(it["type"])]
        extra = {"image_type": it["type"]}
        if spec.get("submodality"):
            extra["metadata_overrides"] = {"submodality": spec["submodality"]}
        if spec.get("context"):
            extra["context_override"] = spec["context"]
        ctx.stats[f"class:{native}"] += 1
        ctx.stats[f"image_type:{name}"] += 1
        yield ctx.record(ctx.raw / rel, rel, split, row=it["row"], labels=[native], group_override=it["lesion"],
                         **extra)
