"""EBTC adapter (registry ebtc_tissue_type; download_group ebtc): Endoscopic Bladder Tissue Classification Dataset.

Release (Zenodo 7741476, baldder_tissue_classification.zip [sic], 241,162,060 bytes, md5 f507e289...; member list read
2026-11-28): 1,756 file members below baldder_tissue_classification/:
  annotations.csv                     75,511 bytes, sha256 a59c3e39... (adapter_args.annotation_sha256). Header
      'HLY,imaging type,tissue type,sub_dataset' ('HLY' is the frame-name column), 1,754 rows: imaging type WLI 1,433 /
      NBI 321, tissue type HGC 469 / LGC 647 / NST 504 / NTL 134, sub_dataset train 1,257 / val 308 / test 189.
  <HGC|LGC|NST|NTL>/<frame>.png       1,754 frames, one folder per tissue type (the folder always equals the row's type).
  .~lock.annotations_all_images.csv#  a LibreOffice lock file (never written).
The official split is only the sub_dataset column, so fetch_config ebtc.extract skips the frames of every 'val' and
'test' row by exact member name (the list is built by data_engine.fetch_lists.ebtc_members from the same two things,
the archive's names and its annotation file): only the 1,257 'train' frames and annotations.csv are on disk. The adapter
decides each row's split from the table before any image is opened, raises if a frame of a 'val' or 'test' row is on
disk (name check only), and yields 'train' rows only (registry split.use [train]; official validation is evaluation-only,
organizer clarification 2026-10-19).

Row -> member: <tissue type>/<HLY>, except 37 NST rows (case_012 7, case_025 30) whose name reads '..._NST_...' where the
archive's file says '..._HLT_...' (member_for; a row with no member or two raises, and so does a frame without a row).

Labels: the tissue type column through adapter_args.label_values (the table's verbatim strings HGC, LGC, NST, NTL; any
other value raises); expected_counts pins the 'train' rows per type. WLI rows carry metadata_overrides {submodality:
'white-light endoscopy'} (adapter_args.per_image_metadata; NBI has no taxonomy value), for consumers that honour
record-level overrides; every record keeps imaging_type.

Groups (split.group_key case_id): the frame names hold a case number in three families: 'case_<nnn>_pt_<p>_...' (20
numbers, among them the four test patients 006, 011, 017 and 021, which are the only cases with test rows),
'cys_case_<n>[_pt<p>]_...' and 'case_<n>_cys_pt<p>_...' (11 numbers, NST and NTL frames only). The families are joined on
the number (group 'case<nnn>'): 20 + 11 numbers give 22 distinct ones against the paper's 23 patients, so they are one
patient numbering, and joining can only merge groups. Joined further by near-duplicate links (long-hash + thumbnail
tiers, adapter_args.near_dup_tiers, near_dup_tiers.tiered_pairs, cached in <raw>/_derived/near_dup_pairs.json) and by
byte-identical copies (md5; the smallest relpath is kept, skip:duplicate_image). A near-duplicate cluster whose frames
carry more than one tissue type is dropped whole and counted (conflicting_label_clusters, skip:conflicting_label_cluster).
Holdout (MSV-ID): core's group hash over these groups, keyed by the download group.
The official split keeps a few 'train' rows of test patients (case_017: 3 NST frames; and, if the 'cys' numbering is the
patient numbering, the NST frames of cys_case_011 and case_6_cys): they are official training rows and are used.
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.near_dup_tiers import tiered_pairs, union_groups
from data_engine.guard import assert_not_quarantined

ROOT = "baldder_tissue_classification"
ANNOTATION = "annotations.csv"
HEADER = ["HLY", "imaging type", "tissue type", "sub_dataset"]
TISSUES = ("HGC", "LGC", "NST", "NTL")
IMAGING = ("WLI", "NBI")
SPLITS = ("train", "val", "test")
# case number of a frame name, per naming family (group_of)
FAMILIES = (
    ("case", re.compile(r"^case_(?P<case>\d{3})_pt_\d{2,3}_(?:(?:NST|HLT)_{1,2})?frame_\d{4}\.png$")),
    ("cys", re.compile(r"^case_(?P<case>\d{1,3})_cys_pt\d{1,2}_\d{3,4}\.png$")),
    ("cys", re.compile(r"^cys_case_(?P<case>\d{1,3})(?:_pt\d{1,2})?_(?:frame_)?\d{3,4}(?: \(copy\))?\.png$")),
)


def read_annotations(text: str) -> list[dict]:
    """[{name, imaging, tissue, split}] in file order; raises on any structural surprise."""
    rows = list(csv.reader(io.StringIO(text)))
    if not rows or rows[0] != HEADER:
        raise AdapterError(f"ebtc: {ANNOTATION} header {rows[0] if rows else None} != {HEADER}")
    out, seen = [], set()
    for i, r in enumerate(rows[1:], start=2):
        if len(r) != 4:
            raise AdapterError(f"ebtc: {ANNOTATION} line {i} has {len(r)} fields")
        name, imaging, tissue, split = r
        if imaging not in IMAGING or tissue not in TISSUES or split not in SPLITS:
            raise AdapterError(f"ebtc: {ANNOTATION} line {i}: unexpected value in {r}")
        if not name.endswith(".png") or "/" in name or name in seen:
            raise AdapterError(f"ebtc: {ANNOTATION} line {i}: bad or repeated frame name {name!r}")
        seen.add(name)
        out.append({"name": name, "imaging": imaging, "tissue": tissue, "split": split})
    return out


def candidates(row: dict) -> list[str]:
    """The member names a row may name: <ROOT>/<tissue>/<HLY>, and for a name with '_NST_' the archive's '_HLT_' file."""
    base = f"{ROOT}/{row['tissue']}/"
    out = [base + row["name"]]
    if "_NST_" in row["name"]:
        out.append(base + row["name"].replace("_NST_", "_HLT_"))
    return out


def member_for(row: dict, names) -> str:
    """The one member of `names` that a row names; raises if there is none or more than one."""
    hits = [c for c in candidates(row) if c in names]
    if len(hits) != 1:
        raise AdapterError(f"ebtc: row {row['name']!r} ({row['tissue']}, {row['split']}) matches {len(hits)} members: {hits}")
    return hits[0]


def split_members(text: str, names) -> dict[str, list[str]]:
    """{'train' | 'val' | 'test': sorted member names} of an archive's member names and its annotation file. Raises if a
    row has no member or two, or if an image member has no row."""
    names = set(names)
    out = {s: [] for s in SPLITS}
    for row in read_annotations(text):
        out[row["split"]].append(member_for(row, names))
    used = {m for v in out.values() for m in v}
    extra = sorted(n for n in names if n.lower().endswith(".png") and n not in used)
    if extra:
        raise AdapterError(f"ebtc: {len(extra)} image members without an annotation row, e.g. {extra[:3]}")
    return {s: sorted(v) for s, v in out.items()}


def group_of(name: str) -> tuple[str, str]:
    """(group 'case<nnn>', family 'case' | 'cys') of a frame name; raises outside the release's naming families."""
    for family, pat in FAMILIES:
        m = pat.match(name)
        if m:
            return f"case{int(m['case']):03d}", family
    raise AdapterError(f"ebtc: frame name outside the release's naming families: {name!r}")


def check_expected(rows: list[dict], expected: dict | None) -> None:
    if expected is None:
        return
    got = dict(sorted(Counter(r["tissue"] for r in rows if r["split"] == "train").items()))
    want = {str(k): int(v) for k, v in sorted(expected.items())}
    if got != want:
        raise AdapterError(f"ebtc: 'train' rows per tissue type {got} differ from adapter_args.expected_counts {want}")


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):                 # only 'train' rows are ever records
        return
    root = ctx.raw / a.get("root", ROOT)
    table = root / ANNOTATION
    data = table.read_bytes()
    if a.get("annotation_sha256") and hashlib.sha256(data).hexdigest() != a["annotation_sha256"]:
        raise AdapterError(f"ebtc: {table} sha256 differs from adapter_args.annotation_sha256")
    rows = read_annotations(data.decode("utf-8"))
    check_expected(rows, a.get("expected_counts"))
    for row in rows:                            # the split comes from the table; val / test frames: name check only
        if row["split"] != "train":
            ctx.stats[f"skipped_split:{row['split']}"] += 1
            on_disk = [c for c in candidates(row) if (ctx.raw / c).exists()]
            if on_disk:
                raise AdapterError(f"ebtc: frame of a '{row['split']}' row is on disk (it must never be extracted): "
                                   f"{on_disk[0]}")
    listing = sorted(p.name for p in root.iterdir())
    if listing != sorted([ANNOTATION, *TISSUES]):
        raise AdapterError(f"ebtc: {root} holds {listing}; expected {ANNOTATION} and the folders {list(TISSUES)}")
    on_disk = {f"{ROOT}/{t}/{p.name}" for t in TISSUES for p in (root / t).iterdir()}
    train = [r for r in rows if r["split"] == "train"]
    rel_of = {r["name"]: member_for(r, on_disk) for r in train}
    extra = sorted(on_disk - set(rel_of.values()))
    if extra:
        raise AdapterError(f"ebtc: {len(extra)} files on disk are not frames of 'train' rows, e.g. {extra[:3]}")
    values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    native_of, case_of, path_of = {}, {}, {}
    for r in train:
        rel = rel_of[r["name"]]
        if r["tissue"] not in values:
            raise AdapterError(f"ebtc: tissue type {r['tissue']!r} is not in adapter_args.label_values")
        native_of[rel], path_of[rel] = values[r["tissue"]], ctx.raw / rel
        case_of[rel] = group_of(Path(rel).name)[0]

    md5s = {rel: _md5(p) for rel, p in path_of.items()}
    first: dict[str, str] = {}
    copies = {}
    for rel in sorted(path_of):                 # byte-identical copies: keep the smallest relpath
        if md5s[rel] in first:
            copies[rel] = first[md5s[rel]]
        else:
            first[md5s[rel]] = rel
    pairs = tiered_pairs(path_of, a["near_dup_tiers"], int(a.get("near_dup_thumb", 64)),
                         ctx.raw / "_derived" / "near_dup_pairs.json")
    dup_links = [(x, y) for x, y, _, _ in pairs] + list(copies.items())
    cluster = union_groups(sorted(path_of), dup_links)               # near-duplicate clusters only
    labels_of = defaultdict(set)
    for rel, c in cluster.items():
        labels_of[c].add(native_of[rel])
    conflicted = {c for c, labs in labels_of.items() if len(labs) > 1}
    by_case = defaultdict(list)
    for rel in sorted(path_of):
        by_case[case_of[rel]].append(rel)
    case_links = [(v[0], x) for v in by_case.values() for x in v[1:]]
    root_of = union_groups(sorted(path_of), case_links + dup_links)  # patient cases joined by near-duplicate links
    cases_in = defaultdict(set)
    for rel, g in root_of.items():
        cases_in[g].add(case_of[rel])
    group_name = {g: "+".join(sorted(cs)) for g, cs in cases_in.items()}
    kept = [rel for rel in path_of if cluster[rel] not in conflicted and rel not in copies]
    size = Counter(group_name[root_of[rel]] for rel in kept)
    ctx.stats["near_dup_pairs"] += len(pairs)
    ctx.stats["near_dup_cross_case_pairs"] += sum(case_of[x] != case_of[y] for x, y, _, _ in pairs)
    ctx.stats["conflicting_label_clusters"] += len(conflicted)
    ctx.stats["groups"] += len(size)
    ctx.stats["cases"] += len({case_of[rel] for rel in kept})
    overrides = a.get("per_image_metadata") or {}
    for r in train:
        rel = rel_of[r["name"]]
        if cluster[rel] in conflicted:
            ctx.stats["skip:conflicting_label_cluster"] += 1
            continue
        if rel in copies:
            ctx.stats["skip:duplicate_image"] += 1
            continue
        g = group_name[root_of[rel]]
        fields = {"labels": [native_of[rel]], "group_override": g, "imaging_type": r["imaging"],
                  "case": case_of[rel], "name_family": group_of(Path(rel).name)[1], "cluster_size": size[g]}
        meta = {k: v for k, v in ((overrides.get("imaging_type") or {}).get(r["imaging"]) or {}).items() if v is not None}
        if meta:
            fields["metadata_overrides"] = meta
        with Image.open(path_of[rel]) as im:
            fields["size"] = list(im.size)
        ctx.stats[f"label:{native_of[rel]}"] += 1
        yield ctx.record(path_of[rel], rel, "train", **fields)
