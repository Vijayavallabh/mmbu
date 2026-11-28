"""CystoDS adapter (registry cystods_class, cystods_subclass, cystods_morphology; download_group cystods; adapter_args.mode).

Layout (verified 2026-11-28) below <raw>/_fetch/osf/ (adapter_args.root), the osfstorage mirror of OSF project xvdhy:
  cystods.csv            the label table, OSF version 2 (494,137 bytes, sha256 789eb367..., adapter_args.label_table_sha256):
                         header filename,pid,visit,lesion,multifocal,bca,class,subclass,subclass2,stage,morphology,modality,
                         json; 8,067 rows, one per image, filename = the 8-hex-digit image stem without extension, pid = the
                         random participant number (160), 'NA' for every empty cell.
  images/<stem>.png      only 3,844 of the 8,067 images: the manual drop xvdhy-osfstorage-archive.zip is OSF's on-the-fly
                         project zip cut short (no central directory; data_engine.download truncated_zip walked it by its
                         local headers, CRC-checked every member and wrote the complete ones; the stream ends inside
                         images/4894e921.png). adapter_args.images_on_disk pins the count; a PNG without a table row raises.
  cystods_dictionary.csv, README.txt, segmentations/ (205 of the 768 LabelMe JSONs, from the OSF fetch stopped by HTTP 429
                         on 2026-11-27): not read here; masks wait for the complete set.
The release has no split column, list or folder, so every row is official 'train' material (registry split.official none).
Only rows whose image is on disk become records (skip:image_not_in_drop counts the rest).

Labels (verbatim table strings; adapter_args.mode):
  class       column 'class' through label_values (Malignant, Non-malignant, Anatomical landmarks, Foreign bodies, Normal
              mucosa); any other value raises.
  subclass    column 'subclass' (an entry native); 'NA' only on 'Normal mucosa' rows, which take the native 'Normal mucosa'
              (normal_rule; 'NA' on another class raises). A row whose subclass2 is set (two subclasses) is skipped
              (skip:two_subclasses); a subclass whose class differs from subclass_class raises.
  morphology  column 'morphology' through label_values (Papillary, Non-papillary) on rows of allowed_classes (Malignant,
              Non-malignant); 'NA' is skipped (skip:no_morphology) and a morphology on another class (33 ResectionBed rows)
              is skipped (skip:morphology_on_other_class).
expected_counts pins each mode's label counts over the whole table (all 8,067 rows), so a changed table stops the adapter.

Groups (split.group_key pid): 'pid<n>', so every visit of a patient takes the same side of core's group-hash holdout
(keyed by the download group: the three entries hold out the same patients). Joined across patients by near-duplicate
links over every image on disk (long-hash + thumbnail tiers, adapter_args.near_dup_tiers, near_dup_tiers.tiered_pairs,
cached in <raw>/_derived/near_dup_pairs.json; the links do not depend on the mode, so the three entries keep identical
groups) and by byte-identical copies (md5; the smallest stem is kept, skip:duplicate_image). A near-duplicate cluster whose
records carry more than one label of the entry's space is dropped whole and counted (conflicting_label_clusters,
skip:conflicting_label_cluster). WLC rows carry metadata_overrides {submodality: 'white-light endoscopy'}
(per_image_metadata; blue-light cystoscopy has no taxonomy value), for consumers that honour record-level overrides.
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
from collections import Counter, defaultdict
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.near_dup_tiers import tiered_pairs, union_groups
from data_engine.guard import assert_not_quarantined

COLUMNS = ["filename", "pid", "visit", "lesion", "multifocal", "bca", "class", "subclass", "subclass2", "stage",
           "morphology", "modality", "json"]
NA = "NA"
STEM = re.compile(r"^[0-9a-f]{8}$")
MODES = ("class", "subclass", "morphology")


def read_table(data: bytes) -> list[dict]:
    """Rows of cystods.csv; raises on another header, a repeated or malformed filename or a non-numeric pid."""
    rows = list(csv.reader(io.StringIO(data.decode("utf-8"))))
    if not rows or rows[0] != COLUMNS:
        raise AdapterError(f"cystods: label table header {rows[0] if rows else None} != {COLUMNS}")
    out, seen = [], set()
    for i, r in enumerate(rows[1:], start=2):
        if len(r) != len(COLUMNS):
            raise AdapterError(f"cystods: label table line {i} has {len(r)} fields")
        row = dict(zip(COLUMNS, r))
        if not STEM.match(row["filename"]) or row["filename"] in seen or not row["pid"].isdigit():
            raise AdapterError(f"cystods: label table line {i}: bad or repeated filename / pid {r[:2]}")
        seen.add(row["filename"])
        out.append(row)
    return out


def label_of(row: dict, mode: str, args: dict, natives: set[str]) -> tuple[str | None, str | None]:
    """(native, None) or (None, skip reason) for one table row under the entry's mode; raises on unexpected values."""
    if mode == "class":
        values = args["label_values"]
        if row["class"] not in values:
            raise AdapterError(f"cystods: class {row['class']!r} of {row['filename']} is not in adapter_args.label_values")
        return values[row["class"]], None
    if mode == "subclass":
        if row[args.get("skip_if_set", "subclass2")] != NA:
            return None, "two_subclasses"
        sub = row["subclass"]
        if sub == NA:
            if row["class"] != "Normal mucosa":
                raise AdapterError(f"cystods: subclass NA on a {row['class']!r} row ({row['filename']})")
            return "Normal mucosa", None
        if sub not in natives or args["subclass_class"].get(sub) != row["class"]:
            raise AdapterError(f"cystods: subclass {sub!r} with class {row['class']!r} ({row['filename']}) does not "
                               "match adapter_args.subclass_class")
        return sub, None
    if mode == "morphology":
        mo = row["morphology"]
        if mo == NA:
            return None, "no_morphology"
        if row["class"] not in args["allowed_classes"]:
            return None, "morphology_on_other_class"
        if mo not in args["label_values"]:
            raise AdapterError(f"cystods: morphology {mo!r} of {row['filename']} is not in adapter_args.label_values")
        return args["label_values"][mo], None
    raise AdapterError(f"cystods: unknown adapter_args.mode {mode!r}")


def check_expected(rows: list[dict], mode: str, args: dict, natives: set[str]) -> None:
    """Each mode's label counts over the WHOLE table (every row, image on disk or not) against expected_counts."""
    expected = args.get("expected_counts")
    if expected is None:
        return
    got = Counter(lab for lab, _ in (label_of(r, mode, args, natives) for r in rows) if lab is not None)
    if dict(sorted(got.items())) != {str(k): int(v) for k, v in sorted(expected.items())}:
        raise AdapterError(f"cystods: label table counts {dict(got)} differ from adapter_args.expected_counts")


def _md5(path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):                  # no official split: every row is training material
        return
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"cystods: unknown adapter_args.mode {mode!r}")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    root = ctx.raw / a["root"]
    data = (root / a["label_table"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != a["label_table_sha256"]:
        raise AdapterError(f"cystods: {a['label_table']} sha256 differs from adapter_args.label_table_sha256")
    rows = read_table(data)
    check_expected(rows, mode, a, natives)
    stems = {r["filename"] for r in rows}
    files = sorted((root / "images").iterdir())
    bad = [p.name for p in files if not (p.suffix == ".png" and p.stem in stems and p.is_file())]
    if bad:
        raise AdapterError(f"cystods: {len(bad)} files in images/ are not table images, e.g. {bad[:3]}")
    if a.get("images_on_disk") is not None and len(files) != int(a["images_on_disk"]):
        raise AdapterError(f"cystods: {len(files)} images on disk, adapter_args.images_on_disk says {a['images_on_disk']}")
    path_of = {p.stem: p for p in files}
    row_of = {r["filename"]: r for r in rows}

    md5s = {s: _md5(p) for s, p in path_of.items()}
    first: dict[str, str] = {}
    copies = {}
    for s in sorted(path_of):                    # byte-identical copies: keep the smallest stem
        if md5s[s] in first:
            copies[s] = first[md5s[s]]
        else:
            first[md5s[s]] = s
    rel = {s: p.relative_to(ctx.raw).as_posix() for s, p in path_of.items()}
    pairs = tiered_pairs({rel[s]: p for s, p in path_of.items()}, a["near_dup_tiers"], int(a.get("near_dup_thumb", 64)),
                         ctx.raw / "_derived" / "near_dup_pairs.json")
    stem_of = {v: k for k, v in rel.items()}
    dup_links = [(stem_of[x], stem_of[y]) for x, y, _, _ in pairs] + list(copies.items())
    cluster = union_groups(sorted(path_of), dup_links)           # near-duplicate clusters (all images on disk)
    by_pid = defaultdict(list)
    for s in sorted(path_of):
        by_pid[row_of[s]["pid"]].append(s)
    pid_links = [(v[0], x) for v in by_pid.values() for x in v[1:]]
    root_of = union_groups(sorted(path_of), pid_links + dup_links)
    pids_in = defaultdict(set)
    for s, g in root_of.items():
        pids_in[g].add(int(row_of[s]["pid"]))
    group_name = {g: "+".join(f"pid{p}" for p in sorted(ps)) for g, ps in pids_in.items()}

    labelled = {}
    for r in rows:
        if r["filename"] not in path_of:
            ctx.stats["skip:image_not_in_drop"] += 1
            continue
        lab, why = label_of(r, mode, a, natives)
        if lab is None:
            ctx.stats[f"skip:{why}"] += 1
            continue
        labelled[r["filename"]] = lab
    labels_of = defaultdict(set)
    for s, lab in labelled.items():
        labels_of[cluster[s]].add(lab)
    conflicted = {c for c, labs in labels_of.items() if len(labs) > 1}
    kept = [s for s in labelled if cluster[s] not in conflicted and s not in copies]
    size = Counter(group_name[root_of[s]] for s in kept)
    ctx.stats["near_dup_pairs"] += len(pairs)
    ctx.stats["near_dup_cross_pid_pairs"] += sum(row_of[stem_of[x]]["pid"] != row_of[stem_of[y]]["pid"]
                                                 for x, y, _, _ in pairs)
    ctx.stats["conflicting_label_clusters"] += len(conflicted)
    ctx.stats["groups"] += len(size)
    overrides = (a.get("per_image_metadata") or {}).get("modality") or {}
    for r in rows:
        s = r["filename"]
        if s not in labelled:
            continue
        if cluster[s] in conflicted:
            ctx.stats["skip:conflicting_label_cluster"] += 1
            continue
        if s in copies:
            ctx.stats["skip:duplicate_image"] += 1
            continue
        g = group_name[root_of[s]]
        fields = {"labels": [labelled[s]], "group_override": g, "pid": r["pid"], "visit": r["visit"], "lesion": r["lesion"],
                  "modality": r["modality"], "cluster_size": size[g]}
        meta = {k: v for k, v in (overrides.get(r["modality"]) or {}).items() if v is not None}
        if meta:
            fields["metadata_overrides"] = meta
        with Image.open(path_of[s]) as im:
            fields["size"] = list(im.size)
        ctx.stats[f"label:{labelled[s]}"] += 1
        yield ctx.record(path_of[s], rel[s], "train", **fields)
