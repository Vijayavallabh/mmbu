"""BreakHis adapter (registry entry breakhis, download_group breakhis).

Layout (verified 2026-10-04): BreaKHis_v1.tar.gz extracts to <raw>/BreaKHis_v1/histology_slides/breast/
{benign,malignant}/SOB/<class folder>/SOB_<B|M>_<TYPE>_<YEAR>-<SLIDE>/<MAG>X/SOB_<B|M>_<TYPE>-<YEAR>-<SLIDE>-<MAG>-<SEQ>.png
(7,909 RGB PNGs, 700 x 460 px, a few 700 x 456) plus README / *.stat.txt files; mkfold.tar.gz extracts dsfold1.txt ..
dsfold5.txt and mkfold.py into <raw>/. dsfold1.txt has one header-less row per image, 'name|mag|1|train-or-test'
(5,005 train / 2,904 test), and lists every PNG exactly once. Every file name follows the documented BNF, and its
folder (class folder, slide folder, <MAG>X) agrees with the name.

Splits: official fold 1 only (registry split.official). An image's split comes from its dsfold1.txt row, looked up by
file name before any file of the image is read; a PNG on no row is 'unknown' and skipped. Slides in
adapter_args.exclude_slides (14-13412: DC in fold-1 train, LC in fold-1 test) are skipped before reading.
Labels: the <TYPE> code of the file name (A, F, PT, TA, DC, LC, MC, PC = the registry natives, verbatim). The class
folder must be the one mkfold.py's srcfiles table gives for that code, and the <B|M> field must match the code's
benign/malignant group. Otherwise the image is skipped (stats: skip:path_label_mismatch).
Group: '<YEAR>-<SLIDE>' from the file name (adapter_args.group_from regex = split.group_key patient_id), so every
magnification and image of a slide gets one holdout assignment. Records carry `magnification` (40/100/200/400) for
an optional 'at <MAG>x magnification' context suffix.
"""
from __future__ import annotations

import re
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context

# mkfold.py srcfiles: <TYPE> code -> (benign/malignant folder, class folder)
CLASS_FOLDERS = {"A": ("benign", "adenosis"), "F": ("benign", "fibroadenoma"), "PT": ("benign", "phyllodes_tumor"),
                 "TA": ("benign", "tubular_adenoma"), "DC": ("malignant", "ductal_carcinoma"),
                 "LC": ("malignant", "lobular_carcinoma"), "MC": ("malignant", "mucinous_carcinoma"),
                 "PC": ("malignant", "papillary_carcinoma")}
NAME = re.compile(r"^SOB_(?P<bm>[BM])_(?P<type>[A-Z]+)-(?P<year>\d+)-(?P<slide>[A-Za-z0-9]+)-(?P<mag>\d+)-(?P<seq>\d+)\.png$")


def _fold_splits(ctx: Context) -> dict[str, str]:
    """file name -> official split from the fold file ('name|mag|fold|train-or-test')."""
    out: dict[str, str] = {}
    for line in (ctx.raw / ctx.args["split_file"]).read_text().splitlines():
        cols = [c.strip() for c in line.split("|")]
        if len(cols) < 4 or not cols[0]:
            continue
        split = ctx._alias(cols[3]) or "unknown"
        out[cols[0]] = "test" if "test" in (split, out.get(cols[0])) else split
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    root_rel = a.get("root", "BreaKHis_v1/histology_slides/breast")
    root = ctx.raw / root_rel
    if not root.is_dir():
        raise AdapterError(f"breakhis: missing {root}")
    splits = _fold_splits(ctx)
    excluded = {str(s) for s in a.get("exclude_slides") or []}
    for img in sorted(root.glob("*/SOB/*/*/*/*.png")):
        m = NAME.match(img.name)
        if not m:
            ctx.stats["skip:unparsed_name"] += 1
            continue
        split = splits.get(img.name, "unknown")
        if not ctx.usable(split):                                  # decided from dsfold1.txt, before any read
            continue
        if f"{m['year']}-{m['slide']}" in excluded:
            ctx.stats["skip:excluded_slide"] += 1
            continue
        rel = img.relative_to(ctx.raw).as_posix()
        bm_folder, class_folder = CLASS_FOLDERS.get(m["type"], (None, None))
        parts = img.relative_to(root).parts                        # benign|malignant, SOB, class, slide, <MAG>X, file
        if (parts[0], parts[2]) != (bm_folder, class_folder) or m["bm"] != bm_folder[0].upper() \
                or parts[4] != f"{m['mag']}X":
            ctx.stats["skip:path_label_mismatch"] += 1
            continue
        label = ctx.map_value(m["type"])
        if label is None:
            continue
        yield ctx.record(img, rel, split, labels=[label], magnification=int(m["mag"]))
