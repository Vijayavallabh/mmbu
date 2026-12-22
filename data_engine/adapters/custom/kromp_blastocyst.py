"""Kromp human blastocyst adapter (figshare 20123153 v3, CC BY 4.0): registry entries kromp_blastocyst_expansion,
kromp_blastocyst_icm and kromp_blastocyst_te, download_group kromp_blastocyst (one raw folder, one holdout).

Source: Kromp F et al., 'An annotated human blastocyst dataset to benchmark deep learning architectures for in vitro
fertilization', Sci Data 10:271 (2023), doi:10.1038/s41597-023-02182-3. 2,344 PNG images of day-5 human blastocysts; the
paper's Table 1 names the annotation files: GTS = 'Gardner train silver.csv' (the silver-standard TRAINING set, graded
by one senior embryologist, the Gardner-expert), GTG = 'Gardner test gold.xlsx' (the 300-image gold-standard TEST set)
and CA = 'Clinical annotations.csv'.

Only the official training split is ever read, and of it only what data_engine/fetch_lists/kromp_blastocyst_members.py
put on fetch_lists/kromp_blastocyst_members.json after the ledger stamp: the current training CSV and the training images
that were also training images of figshare versions 1 and 2 (NA-10; the others are on
kromp_blastocyst_training_exclude.json and are never fetched). data_engine.download range-fetches exactly those members
into <raw>/kromp_blastocyst/ (fetch_config kromp_blastocyst.extract.range_members).

Before any record is yielded:
  - adapter_args.member_review must record the member review (set after the stamp, once the member list is built and the
    training CSV's header and value set are checked); until then the adapter refuses;
  - the member list must exist and name the training CSV, its image column and the kept images;
  - every file below <raw> other than download state (_downloads/, _derived/, download_log.jsonl) must be a listed
    member: a test file, a clinical or prediction file or an unlisted image on disk stops the adapter, unread;
  - the training CSV must name exactly the member list's train_images images, each once, apart from the names on its
    repeated_in_train_csv (838_02.png, two rows with different grades), which are on the exclusion list;
  - adapter_args.label_values must equal the paper's Table 1 decoding for the entry's criterion (TABLE1).
Per row: an image not on the member list (NA-10 exclusion) or on the training_exclude ids is skipped and counted; an
empty or NA grade is skipped and counted; ICM / TE code 3 ('not defined': no grade at expansion grades 1-2, paper) is
dropped and counted; any other value outside TABLE1 raises. Numeric codes written as floats ('2.0') are read as '2'.

Records: one per kept training image, image-level label = the decoded Gardner grade; relpath = the member path (so the
three entries hold out the same images: core.Context.assign keys the hash by the download group); official split
'train' for every row. Group: the release has no patient id (split.notes), so the image, or, with
adapter_args.near_dup_max_dist, its near-duplicate cluster: long-hash links (custom.longhash_groups) and a shared
file-name number (group_from) over ALL kept images, not only those with a grade of this criterion, so that the three
entries share one grouping. Byte-identical kept images (member list byte_copies): one is used, or none when their grades for
the criterion differ (copy_skips). No boxes, masks or counts.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context

FETCH_LISTS = Path(__file__).resolve().parents[2] / "fetch_lists"
DELIMITERS = (",", ";", "\t")
STATE_DIRS = ("_downloads", "_derived")
STATE_FILES = ("download_log.jsonl",)
MISSING = {"", "na", "nan", "none", "null"}
# Paper Table 1 (PMC10175281): 'EXP silver ... 0 = 1, 1 = 2, 2 = 3, 3 = 4, 4 = 5'; 'ICM silver ... 0 = A, 1 = B, 2 = C,
# 3 = not defined'; 'TE silver ... 0 = A, 1 = B, 2 = C, 3 = not defined'. 'not defined' (code 3) is no grade: ICM and TE
# 'are not yet clearly identifiable and thus, not defined' at expansion grades 1 and 2 (paper, Gardner criteria).
TABLE1 = {"expansion": {"0": "1", "1": "2", "2": "3", "3": "4", "4": "5"},
          "icm": {"0": "A", "1": "B", "2": "C", "3": None},
          "te": {"0": "A", "1": "B", "2": "C", "3": None}}
# Header strings accepted for the criterion's column when adapter_args.grade_column is not set: paper Table 1 names the
# criteria 'EXP silver', 'ICM silver' and 'TE silver' and abbreviates them 'EXP', 'ICM' and 'TE'.
GRADE_COLUMNS = {"expansion": ("expsilver", "exp", "expansion"), "icm": ("icmsilver", "icm", "innercellmass"),
                 "te": ("tesilver", "te", "trophectoderm")}


def _norm_header(h: str) -> str:
    return re.sub(r"[\s_\-]+", "", h).casefold()


def _code(v: str) -> str:
    """'2', '2.0' and ' 2 ' -> '2'; other strings stripped."""
    v = v.strip()
    m = re.fullmatch(r"(\d+)(?:\.0+)?", v)
    return str(int(m.group(1))) if m else v


def read_table(path: Path) -> tuple[list[str], list[dict]]:
    """(header, rows as dicts) of the training CSV; the delimiter is the one of DELIMITERS that splits the header into
    the most fields (at least two)."""
    from data_engine.fetch_lists.kromp_blastocyst_members import decode_table
    text = decode_table(path.read_bytes())
    first = text.splitlines()[0] if text.strip() else ""
    counts = {d: len(next(csv.reader([first], delimiter=d))) for d in DELIMITERS}
    best = max(counts.values())
    if best < 2 or list(counts.values()).count(best) > 1:
        raise AdapterError(f"{path.name}: cannot tell the delimiter of the header {first[:120]!r}")
    delim = next(d for d, c in counts.items() if c == best)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delim)
    header = [h.strip() for h in next(reader)]
    if len(set(header)) != len(header):
        raise AdapterError(f"{path.name}: repeated column names in {header}")
    rows = [dict(zip(header, (c for c in r))) for r in reader if any(c.strip() for c in r)]
    return header, rows


def grade_column(header: list[str], criterion: str, configured: str | None) -> str:
    if configured:
        if configured not in header:
            raise AdapterError(f"adapter_args.grade_column {configured!r} is not in the header {header}")
        return configured
    hits = [h for h in header if _norm_header(h) in GRADE_COLUMNS[criterion]]
    if len(hits) != 1:
        raise AdapterError(f"no single {criterion} column in {header}; set adapter_args.grade_column at the member review")
    return hits[0]


def load_member_list(args: dict) -> dict:
    name = args.get("member_list") or ""
    if Path(name).name != name or not name:
        raise AdapterError(f"adapter_args.member_list must name a file in {FETCH_LISTS}")
    path = FETCH_LISTS / name
    if not path.is_file():
        raise AdapterError(f"{path.name} is not built yet: run data_engine.fetch_lists.kromp_blastocyst_members after the "
                           "ledger stamp")
    data = json.loads(path.read_text())
    for k in ("train_csv", "image_column", "train_images", "repeated_in_train_csv", "byte_copies", "images", "members"):
        if k not in data:
            raise AdapterError(f"{path.name}: missing {k!r}")
    if set(data["members"]) != {data["train_csv"], *data["images"].values()}:
        raise AdapterError(f"{path.name}: members are not exactly the training CSV and the kept images")
    return data


def load_exclude_ids(entry: dict) -> set[str]:
    te = entry.get("training_exclude")
    if not te:
        return set()
    name = te.get("ids_file") or ""
    if Path(name).name != name or not (FETCH_LISTS / name).is_file():
        raise AdapterError(f"training_exclude.ids_file must name a file in {FETCH_LISTS}")
    return set(json.loads((FETCH_LISTS / name).read_text())["ids"])


def check_disk(raw: Path, members: set[str]) -> int:
    """Every file below raw, download state aside, is a listed member; returns the number of listed files present."""
    present = 0
    for dirpath, dirnames, filenames in os.walk(raw):
        rel_dir = Path(dirpath).relative_to(raw)
        if rel_dir.parts and rel_dir.parts[0] in STATE_DIRS:
            dirnames[:] = []
            continue
        for fn in filenames:
            rel = (rel_dir / fn).as_posix()
            if rel in STATE_FILES:
                continue
            if rel not in members:
                raise AdapterError(f"{rel} is on disk but not on the member list (only the training CSV and the listed "
                                   "training images may be placed; nothing else of the archive is ever extracted)")
            present += 1
    return present


def copy_skips(byte_copies: list[list[str]], codes: dict[str, str]) -> dict[str, str]:
    """{image name: skip reason} for the kept images whose files are byte-identical (member list byte_copies): when their
    grade codes for this criterion differ, none is used; otherwise only the first name is."""
    out = {}
    for names in byte_copies:
        names = sorted(n for n in names if n in codes)
        if len({codes[n] for n in names}) > 1:
            out.update({n: "skip:byte_copies_with_different_grades" for n in names})
        else:
            out.update({n: "skip:byte_copy" for n in names[1:]})
    return out


def near_dup_groups(ctx: Context, images: dict[str, str]) -> dict[str, str]:
    """{member path: group} over every kept image: clusters of 1023-bit long DCT hashes within
    adapter_args.near_dup_max_dist, joined with the images of one base group (adapter_args.group_from: the number before
    '_' in the file name), named by their smallest member; {} when near_dup_max_dist is not set (group = group_from)."""
    max_dist = ctx.args.get("near_dup_max_dist")
    if max_dist is None:
        return {}
    from data_engine.adapters.custom.longhash_groups import link_pairs, long_hashes, union_groups
    paths = {}
    for member in images.values():
        paths[member] = ctx.raw / member
        if not paths[member].is_file():
            raise AdapterError(f"{member} is on the member list but not on disk (download incomplete?)")
    hashes = long_hashes(paths, ctx.raw / "_derived" / "longhash_cache.json", workers=1 if len(paths) < 64 else 6)
    pairs = link_pairs(hashes, float(max_dist))
    ctx.stats["near_dup_pairs"] += len(pairs)
    first = {}
    for member in sorted(paths):
        base = ctx.group(member)
        if base in first:
            pairs.append((first[base], member))
        first.setdefault(base, member)
    return union_groups(list(paths), pairs)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    criterion = a.get("criterion")
    if criterion not in TABLE1:
        raise AdapterError(f"adapter_args.criterion must be one of {sorted(TABLE1)}")
    values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    if values != TABLE1[criterion]:
        raise AdapterError(f"adapter_args.label_values {values} differ from the paper's Table 1 decoding "
                           f"{TABLE1[criterion]}")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if natives != {v for v in TABLE1[criterion].values() if v is not None}:
        raise AdapterError(f"registry labels {sorted(natives)} differ from the decoded Table 1 grades")
    if not a.get("member_review"):
        raise AdapterError("member review pending: set adapter_args.member_review after the stamp, once "
                           "fetch_lists/kromp_blastocyst_members.json is built and the training CSV's header and values "
                           "are checked")
    ml = load_member_list(a)
    if not ctx.usable("train"):                    # every row of the training CSV is the official training split
        return
    check_disk(ctx.raw, set(ml["members"]))
    header, rows = read_table(ctx.raw / ml["train_csv"])
    if ml["image_column"] not in header:
        raise AdapterError(f"image column {ml['image_column']!r} is not in the header {header}")
    col = grade_column(header, criterion, a.get("grade_column"))
    repeated = set(ml["repeated_in_train_csv"])
    if repeated & set(ml["images"]):
        raise AdapterError(f"{sorted(repeated & set(ml['images']))}: repeated in the training CSV but on the member list")
    exclude = load_exclude_ids(ctx.entry)
    images = ml["images"]
    groups = near_dup_groups(ctx, images)
    found, seen = [], set()                            # [(name, member, raw grade code)] of the images to use
    for row in rows:
        name = (row.get(ml["image_column"]) or "").strip()
        if name in seen and name in repeated:
            continue
        if not name or name in seen:
            raise AdapterError(f"{ml['train_csv']}: empty or repeated image name {name!r}")
        seen.add(name)
        member = images.get(name)
        if member is None:
            ctx.stats["skip:not_on_member_list"] += 1      # NA-10: not a training image of versions 1 and 2
            continue
        if PurePosixPath(member).name in exclude:
            ctx.stats["skip:training_exclude"] += 1
            continue
        found.append((name, member, _code(row.get(col) or "")))
    if len(seen) != int(ml["train_images"]):
        raise AdapterError(f"{ml['train_csv']}: {len(seen)} images, the member list says {ml['train_images']}")
    missing = set(images) - seen
    if missing:
        raise AdapterError(f"{len(missing)} listed images are not rows of the training CSV, e.g. {sorted(missing)[:3]}")
    skip = copy_skips(ml["byte_copies"], {n: v for n, _, v in found})
    for name, member, raw_value in found:
        if name in skip:
            ctx.stats[skip[name]] += 1
            continue
        if raw_value.casefold() in MISSING:
            ctx.stats["skip:missing_grade"] += 1
            continue
        if raw_value not in values:
            raise AdapterError(f"{name}: {col} value {raw_value!r} is not in the paper's Table 1 coding {sorted(values)}")
        native = values[raw_value]
        if native is None:
            ctx.stats["skip:not_defined"] += 1
            continue
        path = ctx.raw / member
        if not path.is_file():
            raise AdapterError(f"{member} is on the member list but not on disk (download incomplete?)")
        ctx.stats[f"grade:{native}"] += 1
        yield ctx.record(path, member, "train", labels=[native], group_override=groups.get(member))


def grade_counts(records) -> dict[str, int]:
    """Per-grade record counts (for the member review and the registry's verified counts)."""
    return dict(sorted(Counter(r["labels"][0] for r in records).items()))
