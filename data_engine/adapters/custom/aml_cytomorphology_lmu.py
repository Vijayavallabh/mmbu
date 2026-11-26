"""AML-Cytomorphology_LMU adapter (registry entry aml_cytomorphology_lmu; the download group is the entry id).

Layout under <raw> = /home/prachh/work/mmbu/raw/aml_cytomorphology_lmu:
  annotations.dat                  TCIA Data Access row 'Annotations' (AML-CYTOMORPHOLOGY_LMU-annotations-dat.zip, http
                                   ref, extracted 2026-10-03; adapter_args.table): one line per image,
                                   '<CLS>/<CLS>_<NNNN>.tiff <gold> <re-annotation 1> <re-annotation 2>' (whitespace,
                                   no header)
  _downloads/abbreviations.txt     TCIA row 'Abbreviations': the 15 class codes, plus UNC ('Image that could not be
                                   assigned a class during re-annotation') and nan ('no re-annotation'); not read
  _fetch/aspera/                   TCIA Faspex public package 735 (adapter_args.root), received 2026-11-01 by
                                   data_engine.download -> fetchers.aspera_fetch (fetch_config include mode):
    AML-Cytomorphology.sums        the package's md5 list (used only to check the download)
    <CLS>/<CLS>_<NNNN>.tiff        the 15 class folders = the registry natives; <NNNN> is a 4-digit running index,
                                   1..N per class without gaps. Every image is a 400 x 400 uncompressed RGBA TIFF. 139
                                   have a transparent edge band (alpha 0 where the crop ran past the scanned field),
                                   which every consumer flattens on white (render.load_image). 30 carry a TIFF
                                   DocumentName tag naming their source export file (a case number and scanner slot);
                                   the others carry no metadata at all.
    <CLS>/.aspera_done, .aspera_done   fetcher markers (ignored)

Table checks (annotations.dat, before any record is yielded; AdapterError otherwise): every non-blank line has exactly
4 fields; the path is '<gold>/<gold>_<NNNN>.tiff', i.e. its folder equals the gold-standard class; gold is a registry
native; each re-annotation is a native, 'UNC' or 'nan'; no path repeats; and, when adapter_args.expected_counts is
given, the rows per class equal it.
Disk checks (names and sizes only; no image is opened): the class folders must equal the registry natives, and the
images on disk must be exactly the table's paths. A table row without its image (partial copy) or an image without a
row (a changed release) raises. A file whose name is not <CLS>_<NNNN>.tiff (FASP '.partial' / '.aspera-ckpt'
leftovers, .DS_Store, ...; the '.aspera_done' markers are ignored silently), whose class prefix differs from its
folder, which is a sub-folder, or which is empty (an interrupted transfer) is skipped and counted (skip:not_tiff_name /
skip:name_folder_mismatch / skip:unexpected_folder / skip:empty_file); an empty or misplaced image therefore leaves its
table row without an image and raises.

Labels: the gold-standard column (= the class folder), verbatim. No class is merged or split. The two re-annotation
columns are never used as labels; they are only counted (stats reannotated, reannotation_both_agree, reannotation_unc,
reannotation_differs).
Dropped images (adapter_args lists of file stems '<CLS>_<NNNN>'; every listed stem must be an image of the table, else
AdapterError, so a stale list cannot silently drop nothing):
  copies_conflicting  groups of crops centred on ONE cell (their pixels are identical where they overlap, and the crop
                      centres lie < 100 px apart) filed under different classes: every member is dropped
                      (skip:copy_conflicting_label), since the release gives that cell two labels;
  copies_same_class   groups of such crops inside one class: the first listed (the lowest index) is kept, the others
                      are dropped (skip:copy_same_class).
Split: there is no official split (registry split.official none), so every image is official 'train' (core
split_default) and the train/holdout side is the core group hash.
Groups: no patient, smear or slide id is released (annotations.dat holds only the path, the gold class and the two
re-annotations; file names hold only the class and a running index, which is shuffled with respect to the smear), so
the group is the image, by its annotations.dat path ('<CLS>/<CLS>_<NNNN>.tiff', independent of the raw layout).
Exception: adapter_args.smear_groups [[stems], ...] lists images known to come from one smear (crops whose pixels
overlap exactly, i.e. two annotated cells of one scanned field, and the DocumentName-tagged images of one case, joined
transitively); each list is one group 'smear:<lowest stem>', so a held-out smear takes all of its known images with
it. A list holds two or more stems, a stem may appear in one list only, and it must be an image of the table
(AdapterError otherwise). The drop and group lists come from a one-off whole-dataset analysis recorded in the registry
entry (adapter_args.copies_evidence, smear_evidence).
"""
from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context

DEFAULT_ROOT = "_fetch/aspera"
DEFAULT_TABLE = "annotations.dat"
NAME = re.compile(r"^(?P<cls>[A-Z]{3})_(?P<idx>\d{4})\.tiff$")
ROW = re.compile(r"^(?P<cls>[A-Z]{3})/(?P=cls)_\d{4}\.tiff$")
STEM = re.compile(r"^[A-Z]{3}_\d{4}$")
REANNOTATION_CODES = ("UNC", "nan")         # abbreviations.txt: not assignable during re-annotation / not re-annotated
IGNORED = {".aspera_done"}                  # fetchers.aspera_fetch markers


def read_table(path: Path, natives: set[str]) -> list[tuple[str, str, str, str]]:
    """(path, gold class, re-annotation 1, re-annotation 2) for every line of annotations.dat, in file order."""
    if not path.is_file():
        raise AdapterError(f"aml_cytomorphology_lmu: annotation table {path} not found")
    rows: list[tuple[str, str, str, str]] = []
    seen: set[str] = set()
    for n, line in enumerate(path.read_text(encoding="ascii").splitlines(), 1):
        if not line.strip():
            continue
        f = line.split()
        if len(f) != 4:
            raise AdapterError(f"aml_cytomorphology_lmu: {path.name} line {n} has {len(f)} fields, not 4: {line!r}")
        rel, gold, r1, r2 = f
        m = ROW.match(rel)
        if not m or m["cls"] != gold:
            raise AdapterError(f"aml_cytomorphology_lmu: {path.name} line {n}: path {rel!r} is not "
                               f"'<gold>/<gold>_<NNNN>.tiff' for gold class {gold!r}")
        if gold not in natives:
            raise AdapterError(f"aml_cytomorphology_lmu: {path.name} line {n}: unknown class {gold!r}")
        bad = [r for r in (r1, r2) if r not in natives and r not in REANNOTATION_CODES]
        if bad:
            raise AdapterError(f"aml_cytomorphology_lmu: {path.name} line {n}: unknown re-annotation {bad}")
        if rel in seen:
            raise AdapterError(f"aml_cytomorphology_lmu: {path.name} line {n} repeats {rel!r}")
        seen.add(rel)
        rows.append((rel, gold, r1, r2))
    return rows


def class_images(cls_dir: Path, cls: str, stats) -> list[str]:
    """Names of the class folder's images, from names and sizes only (no file is opened)."""
    out: list[str] = []
    with os.scandir(cls_dir) as it:
        entries = sorted(it, key=lambda e: e.name)
    for e in entries:
        if e.name in IGNORED:
            continue
        if not e.is_file():
            stats["skip:unexpected_folder"] += 1
            continue
        m = NAME.match(e.name)
        if not m:
            stats["skip:not_tiff_name"] += 1
            continue
        if m["cls"] != cls:
            stats["skip:name_folder_mismatch"] += 1
            continue
        if e.stat().st_size == 0:
            stats["skip:empty_file"] += 1
            continue
        out.append(e.name)
    return out


def stem_lists(args: dict, key: str) -> list[list[str]]:
    """adapter_args[key] as a list of lists of '<CLS>_<NNNN>' file stems (AdapterError otherwise)."""
    groups = args.get(key) or []
    if not isinstance(groups, (list, tuple)):
        raise AdapterError(f"aml_cytomorphology_lmu: {key} must be a list of lists of '<CLS>_<NNNN>' stems")
    out = []
    for group in groups:
        g = [str(s) for s in group] if isinstance(group, (list, tuple)) else [str(group)]
        bad = [s for s in g if not STEM.match(s)]
        if bad or len(g) < 2:
            raise AdapterError(f"aml_cytomorphology_lmu: each {key} entry must list two or more '<CLS>_<NNNN>' stems: "
                               f"{g}")
        out.append(g)
    return out


def _check_listed(key: str, named: list[str], present: set[str]) -> None:
    twice = sorted(s for s, n in Counter(named).items() if n > 1)
    if twice:
        raise AdapterError(f"aml_cytomorphology_lmu: {twice} listed twice in {key}")
    missing = sorted(set(named) - present)
    if missing:
        raise AdapterError(f"aml_cytomorphology_lmu: {key} names images that are not in the table: {missing}")


def drop_plan(args: dict, present: set[str]) -> dict[str, str]:
    """{file stem: skip reason} from adapter_args copies_conflicting (every member dropped) and copies_same_class (all
    but the first dropped). Raises when a group is malformed, a stem is listed twice or is not among `present`."""
    drop: dict[str, str] = {}
    named: list[str] = []
    for g in stem_lists(args, "copies_conflicting"):
        if len({s[:3] for s in g}) < 2:
            raise AdapterError(f"aml_cytomorphology_lmu: copies_conflicting group {g} must span two classes")
        named += g
        drop.update({s: "skip:copy_conflicting_label" for s in g})
    for g in stem_lists(args, "copies_same_class"):
        if len({s[:3] for s in g}) != 1:
            raise AdapterError(f"aml_cytomorphology_lmu: copies_same_class group {g} must lie in one class")
        named += g
        drop.update({s: "skip:copy_same_class" for s in g[1:]})
    _check_listed("copies_conflicting/copies_same_class", named, present)
    return drop


def smear_groups(args: dict, present: set[str]) -> dict[str, str]:
    """{file stem: 'smear:<lowest stem of its list>'} from adapter_args.smear_groups [[stems], ...] (images known to
    come from one smear). A stem may be listed once and must be an image of the table."""
    out: dict[str, str] = {}
    named: list[str] = []
    for g in stem_lists(args, "smear_groups"):
        named += g
        out.update({s: f"smear:{min(g)}" for s in g})
    _check_listed("smear_groups", named, present)
    return out


def reannotation_stats(rows, stats) -> None:
    for _, gold, r1, r2 in rows:
        if r1 == r2 == "nan":
            continue
        stats["reannotated"] += 1
        if r1 == r2 == gold:
            stats["reannotation_both_agree"] += 1
        stats["reannotation_unc"] += (r1 == "UNC") + (r2 == "UNC")
        stats["reannotation_differs"] += (r1 not in (gold, "UNC", "nan")) + (r2 not in (gold, "UNC", "nan"))


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    top = a.get("root", DEFAULT_ROOT)
    root = ctx.raw / top
    natives = sorted(lab["native"] for lab in ctx.entry["labels"])
    rows = read_table(ctx.raw / a.get("table", DEFAULT_TABLE), set(natives))
    expected = {str(k): int(v) for k, v in (a.get("expected_counts") or {}).items()}
    if expected:
        if sorted(expected) != natives:
            raise AdapterError(f"aml_cytomorphology_lmu: expected_counts names {sorted(expected)}, not the natives")
        counts = Counter(gold for _, gold, _, _ in rows)
        wrong = {c: f"{counts.get(c, 0)} (expected {n})" for c, n in expected.items() if counts.get(c, 0) != n}
        if wrong:
            raise AdapterError(f"aml_cytomorphology_lmu: annotation rows per class differ from expected_counts: {wrong}")
    found = []
    if root.is_dir():
        with os.scandir(root) as it:
            found = sorted(e.name for e in it if e.is_dir())
    if found != natives:
        raise AdapterError(f"aml_cytomorphology_lmu: class folders {found} in {root} differ from the registry natives "
                           f"{natives}")
    on_disk = {f"{cls}/{name}" for cls in natives for name in class_images(root / cls, cls, ctx.stats)}
    in_table = {rel for rel, _, _, _ in rows}
    missing, extra = sorted(in_table - on_disk), sorted(on_disk - in_table)
    if missing or extra:
        raise AdapterError(f"aml_cytomorphology_lmu: {len(missing)} annotated images missing on disk (e.g. "
                           f"{missing[:3]}; partial raw copy?) and {len(extra)} images without an annotation row (e.g. "
                           f"{extra[:3]}; changed release?)")
    reannotation_stats(rows, ctx.stats)
    present = {Path(rel).stem for rel in in_table}
    drop = drop_plan(a, present)
    smear = smear_groups(a, present)
    for rel_in, gold, _, _ in rows:
        stem = Path(rel_in).stem
        reason = drop.get(stem)
        if reason:
            ctx.stats[reason] += 1
            continue
        rel = f"{top}/{rel_in}"
        split = ctx.official_split(rel)
        if not ctx.usable(split):
            continue
        label = ctx.map_value(gold)
        if label is None:
            continue
        yield ctx.record(root / rel_in, rel, split, labels=[label], group_override=smear.get(stem, rel_in))
