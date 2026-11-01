"""Bone-Marrow-Cytomorphology_MLL_Helmholtz_Fraunhofer adapter (registry entry bone_marrow_cytomorphology_mll; the
download group is the entry id).

Layout (TCIA Faspex public package 601, received 2026-10-25 by data_engine.download -> fetchers.aspera_fetch, fetch_config
receive_dirs = the 21 class folders; the package's files are server-side symlinks and FASP delivers regular files):
  <raw>/_fetch/aspera/Bone-Marrow-Cytomorphology/jpgs/BM_cytomorphology_data/   (adapter_args.root)
    <CLS>/<CLS>_<NNNNN>.jpg              the 7 classes of at most 1,000 images
    <CLS>/<lo>-<hi>/<CLS>_<NNNNN>.jpg    the 14 larger classes: numbered sub-folders of 1,000 images ('0001-1000',
                                         '1001-2000', ..., '19001-19630'); every index lies in its sub-folder's range
    <CLS>.aspera_done                    fetcher markers next to the class folders (ignored)
  <raw>/_fetch/aspera/Bone-Marrow-Cytomorphology.sums   the package's md5 list (received 2026-10-31 by a one-off run of
                                         the fetch_config block in include mode; used only to check the download)
  <CLS> are the 21 TCIA abbreviations, equal to the registry natives verbatim; <NNNNN> is a 5-digit running index,
  1..N per class without gaps. The package holds nothing else: no table, no patient or slide list. The images are
  250 x 250 RGB baseline JFIF JPEGs with only APP0, DQT, SOF0, DHT and SOS segments (no EXIF, comment or other
  metadata).

Checks: the class folders must equal the registry natives (no missing and no extra folder) and, when
adapter_args.expected_counts is given, every class must hold exactly that many images; otherwise AdapterError, so a
partial or changed raw copy never becomes a record set. Both are checked on file names and sizes alone, before any
record is yielded. A file whose name is not <CLS>_<NNNNN>.jpg (FASP '.partial' / '.aspera-ckpt' leftovers, .DS_Store,
...), whose class prefix differs from its folder, which sits in a folder that is not a '<lo>-<hi>' sub-folder, whose
index lies outside its sub-folder's range, or which is empty (an interrupted transfer), is skipped and counted
(skip:not_jpg_name / skip:name_folder_mismatch / skip:unexpected_folder / skip:index_outside_subfolder /
skip:empty_file), and the class then fails expected_counts. A running index that occurs twice in a class raises; gaps
in a class's 1..N numbering are counted as index_gaps:<CLS>.

Dropped images (adapter_args, file stems '<CLS>_<NNNNN>'; every listed stem must be an image on disk, else AdapterError,
so a stale list cannot silently drop nothing):
  copies_conflicting  groups of crops of ONE microscope field (pixel-identical where they overlap, up to JPEG noise or
                      a sub-pixel offset; centres 0-66 px apart) filed under different classes: every member is
                      dropped (skip:copy_conflicting_label). Up to ~40 px both crops are centred on the same cell, so
                      the release gives one cell two labels; beyond, the centres may lie on neighbouring cells, but
                      the images still share most of their pixels;
  copies_same_class   groups of such crops inside one class: the first listed (the lowest index) is kept, the others
                      are dropped (skip:copy_same_class);
  corrupt             files whose JPEG data is damaged in the release itself (skip:corrupt_jpeg).
The lists come from a one-off whole-dataset analysis recorded in the registry entry (adapter_args.copies_evidence,
corrupt_evidence).

Labels: the class folder (= the file-name prefix), verbatim. No class is merged, split or dropped; the catch-all classes
ART (artefact), NIF (not identifiable) and OTH (other cell) stay classes like the other 18.
Split: there is no official split (registry split.official none), so every image is official 'train' (core
split_default) and the train/holdout side is the core group hash.
Groups: the image, except for the classes in adapter_args.smear_runs. No patient, sample, smear or slide id is
released (file names carry only the class and a running index, the JPEGs carry no metadata, and the paper says that
'Images of single cells do not allow any patient-specific tracking'), and in the 19 classes other than HAC that are
large enough to measure (ABE has 8 images) the running index is shuffled with respect to the smear, so cells of one
patient can fall on both sides of the holdout. smear_runs {CLS: [first index of each run, ...]} names classes whose
numbering does follow the smear (measured: HAC only; adapter_args.smear_evidence): image <CLS>_<n> belongs to the run
whose first index is the largest start <= n, and the group is '<CLS>_run_<first>-<last>', so a held-out run takes all
of its images (its smears' background and staining) with it.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context

DEFAULT_ROOT = "_fetch/aspera/Bone-Marrow-Cytomorphology/jpgs/BM_cytomorphology_data"
NAME = re.compile(r"^(?P<cls>[A-Z]{3})_(?P<idx>\d{5})\.jpg$")
STEM = re.compile(r"^[A-Z]{3}_\d{5}$")
SUBFOLDER = re.compile(r"^(?P<lo>\d+)-(?P<hi>\d+)$")


def class_images(cls_dir: Path, cls: str, stats) -> list[tuple[str, int]]:
    """(path relative to the class folder, running index) of the class's valid images, in index order. Files directly in
    the class folder and in its '<lo>-<hi>' sub-folders are listed from names and sizes only (no file is opened); an
    empty file (an interrupted transfer) is skipped, so expected_counts then reports the class as incomplete."""
    out: list[tuple[str, int]] = []

    def take(f: os.DirEntry, sub: str | None, lo: int | None = None, hi: int | None = None) -> None:
        m = NAME.match(f.name)
        if not m:
            stats["skip:not_jpg_name"] += 1
            return
        if m["cls"] != cls:
            stats["skip:name_folder_mismatch"] += 1
            return
        idx = int(m["idx"])
        if lo is not None and not lo <= idx <= hi:
            stats["skip:index_outside_subfolder"] += 1
            return
        if f.stat().st_size == 0:
            stats["skip:empty_file"] += 1
            return
        out.append((f"{sub}/{f.name}" if sub else f.name, idx))

    with os.scandir(cls_dir) as it:
        entries = sorted(it, key=lambda e: e.name)
    for e in entries:
        if e.is_file():
            take(e, None)
            continue
        m = SUBFOLDER.match(e.name) if e.is_dir() else None
        if not m:
            stats["skip:unexpected_folder"] += 1
            continue
        lo, hi = int(m["lo"]), int(m["hi"])
        with os.scandir(e.path) as sub_it:
            for f in sorted(sub_it, key=lambda x: x.name):
                if f.is_file():
                    take(f, e.name, lo, hi)
                else:
                    stats["skip:unexpected_folder"] += 1
    out.sort(key=lambda t: t[1])
    return out


def drop_plan(args: dict, present: set[str]) -> dict[str, str]:
    """{file stem: skip reason} from adapter_args copies_conflicting, copies_same_class and corrupt. Raises when a group
    is malformed or names a stem that is not among `present` (the stems of the images on disk)."""
    drop: dict[str, str] = {}
    named: set[str] = set()
    kept: set[str] = set()

    def stems(group, key: str) -> list[str]:
        out = [str(s) for s in (group if isinstance(group, (list, tuple)) else [group])]
        bad = [s for s in out if not STEM.match(s)]
        if bad:
            raise AdapterError(f"bone_marrow_cytomorphology_mll: {key} entries must be '<CLS>_<NNNNN>' stems: {bad}")
        named.update(out)
        return out

    for group in args.get("copies_conflicting") or []:
        g = stems(group, "copies_conflicting")
        if len(g) < 2 or len({s[:3] for s in g}) < 2:
            raise AdapterError(f"bone_marrow_cytomorphology_mll: copies_conflicting group {g} must span two classes")
        drop.update({s: "skip:copy_conflicting_label" for s in g})
    for group in args.get("copies_same_class") or []:
        g = stems(group, "copies_same_class")
        if len(g) < 2 or len({s[:3] for s in g}) != 1:
            raise AdapterError(f"bone_marrow_cytomorphology_mll: copies_same_class group {g} must lie in one class")
        kept.add(g[0])
        drop.update({s: "skip:copy_same_class" for s in g[1:]})
    for s in stems(args.get("corrupt") or [], "corrupt"):
        drop[s] = "skip:corrupt_jpeg"
    if kept & set(drop):
        raise AdapterError(f"bone_marrow_cytomorphology_mll: {sorted(kept & set(drop))} kept by copies_same_class but "
                           "dropped elsewhere")
    missing = sorted(named - present)
    if missing:
        raise AdapterError(f"bone_marrow_cytomorphology_mll: listed images are not on disk: {missing}")
    return drop


def smear_runs(args: dict, natives: list[str], last_index: dict[str, int]) -> dict[str, list[tuple[int, int]]]:
    """{class: [(first, last) index of each run]} from adapter_args.smear_runs {class: [run starts]}: the starts must
    begin at 1, increase strictly and lie inside the class's numbering."""
    out = {}
    for cls, starts in (args.get("smear_runs") or {}).items():
        cls = str(cls)
        if cls not in natives:
            raise AdapterError(f"bone_marrow_cytomorphology_mll: smear_runs names an unknown class {cls!r}")
        s = [int(x) for x in starts]
        n = last_index.get(cls, 0)
        if not s or s[0] != 1 or any(b <= a for a, b in zip(s, s[1:])) or s[-1] > n:
            raise AdapterError(f"bone_marrow_cytomorphology_mll: smear_runs[{cls}] {s} must start at 1, increase "
                               f"strictly and stay within 1..{n}")
        out[cls] = list(zip(s, [b - 1 for b in s[1:]] + [n]))
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    top = a.get("root", DEFAULT_ROOT)
    root = ctx.raw / top
    natives = sorted(lab["native"] for lab in ctx.entry["labels"])
    found = []
    if root.is_dir():
        with os.scandir(root) as it:
            found = sorted(e.name for e in it if e.is_dir())
    if found != natives:
        raise AdapterError(f"bone_marrow_cytomorphology_mll: class folders {found} in {root} differ from the registry "
                           f"natives {natives}")
    expected = {str(k): int(v) for k, v in (a.get("expected_counts") or {}).items()}
    if expected and sorted(expected) != natives:
        raise AdapterError(f"bone_marrow_cytomorphology_mll: expected_counts names {sorted(expected)}, not the natives")
    listing = {cls: class_images(root / cls, cls, ctx.stats) for cls in natives}
    wrong = {cls: f"{len(items)} (expected {expected[cls]})" for cls, items in listing.items()
             if expected and len(items) != expected[cls]}
    if wrong:
        raise AdapterError(f"bone_marrow_cytomorphology_mll: image counts differ from expected_counts: {wrong} "
                           "(partial or changed raw copy?)")
    for cls, items in listing.items():
        idxs = [i for _, i in items]
        if len(set(idxs)) != len(idxs):
            raise AdapterError(f"bone_marrow_cytomorphology_mll: {cls} repeats a running index")
        missing = len(set(range(1, max(idxs, default=0) + 1)) - set(idxs))
        if missing:
            ctx.stats[f"index_gaps:{cls}"] += missing
    drop = drop_plan(a, {Path(rel).stem for items in listing.values() for rel, _ in items})
    runs = smear_runs(a, natives, {cls: max((i for _, i in items), default=0) for cls, items in listing.items()})
    for cls in natives:
        for rel_in, idx in listing[cls]:
            reason = drop.get(Path(rel_in).stem)
            if reason:
                ctx.stats[reason] += 1
                continue
            rel = f"{top}/{cls}/{rel_in}"
            split = ctx.official_split(rel)
            if not ctx.usable(split):
                continue
            label = ctx.map_value(cls)
            if label is None:
                continue
            group = None
            if cls in runs:
                first, last = next((f, la) for f, la in runs[cls] if f <= idx <= la)
                group = f"{cls}_run_{first:05d}-{last:05d}"
            yield ctx.record(root / cls / rel_in, rel, split, labels=[label], group_override=group)
