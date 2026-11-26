"""C-NMC 2019 adapter (registry entry c_nmc_2019; raw dir of the same name).

Layout (verified 2026-11-26): data_engine.download received only the training folds of the public TCIA Faspex package
(fetch_config c_nmc_2019.aspera.receive_dirs '/C-NMC_training_data/fold_*'; the package's /C-NMC_test_prelim_phase_data and
/C-NMC_test_final_phase_data folders are never browsed below the top level or received) into
<raw>/_fetch/aspera/C-NMC_training_data/fold_<k>/{all,hem}/<name>.bmp, k = 0, 1, 2 (the README's Fold1-3).
README naming: 'UID_P_N_C_all' (P = subject, N = image, C = cell) for leukaemic B-lymphoblasts and 'UID_HS_N_C_hem' (H = healthy
subject, S = its id) for normal B-lymphoid precursors. The adapter requires every file under a fold to be
<fold>/<class>/UID_<subject>_<n>_<c>_<class>.bmp with the class tag equal to the class folder and the subject id starting
with H exactly for hem; any other file or folder raises, and so does a subject found in two folds (the README: 'No two splits
overlap in terms of subject data') or in both classes, or counts other than adapter_args.expected_counts / expected_subjects.
One quirk of the release: the 36 cells of healthy subject 3 (fold_2/hem) are named 'UID_h3_...' with a lowercase h, and no
'UID_H3_' file exists, so the prefix is read case-insensitively and the subject id is upper-cased (H3; stat
lowercase_h_prefix).
Splits: the three folds are the official TRAINING data (README 'Train set composition: 73 subjects, 10,661 cells'), so every
record is official 'train' (a fold is not an official validation split); the MSV holdout is core's group-hash slice by
subject. The preliminary-test labels released as CSV are never used (official test split).
Labels: the class folder (adapter_args.class_folders: registry natives all, hem). Records: labels [class], size, subject,
fold.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context

NAME = re.compile(r"^UID_(?P<s>[Hh]?\d+)_(?P<n>\d+)_(?P<c>\d+)_(?P<cls>all|hem)\.bmp$")
FOLD = re.compile(r"^fold_\d+$")


def subject_of(name: str, folder: str) -> str:
    """Subject id of a cell file ('UID_11_10_1_all.bmp' -> '11', 'UID_H10_43_1_hem.bmp' -> 'H10', 'UID_h3_1_1_hem.bmp' ->
    'H3'); raises unless the name follows the README pattern and matches its class folder."""
    m = NAME.match(name)
    if not m or m["cls"] != folder or m["s"][:1].upper().startswith("H") != (folder == "hem"):
        raise AdapterError(f"c_nmc_2019: unexpected file {folder}/{name}")
    return m["s"].upper()


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    root = ctx.raw / a.get("root", "_fetch/aspera/C-NMC_training_data")
    folders = a["class_folders"]
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if set(folders.values()) != natives:
        raise AdapterError(f"c_nmc_2019: class_folders {folders} must map onto the registry natives {sorted(natives)}")
    if not root.is_dir():
        raise AdapterError(f"c_nmc_2019: {root} is missing; run `uv run python -m data_engine.download c_nmc_2019`")
    folds = sorted(p.name for p in root.iterdir() if p.is_dir())
    want_folds = a.get("folds")
    if (want_folds and folds != sorted(want_folds)) or not all(FOLD.match(f) for f in folds):
        raise AdapterError(f"c_nmc_2019: fold folders {folds} differ from adapter_args.folds {want_folds}")
    other = sorted(p.name for p in root.iterdir()                # fetchers.aspera_fetch leaves <fold>.aspera_done markers
                   if p.is_file() and p.name != ".DS_Store" and not p.name.endswith(".aspera_done"))
    if other:
        raise AdapterError(f"c_nmc_2019: unexpected files in {root}: {other[:3]}")
    where: dict[str, set] = defaultdict(set)
    counts: Counter = Counter()
    items = []
    for fold in folds:                                     # names only: every file is checked before any image is read
        found = sorted(p.name for p in (root / fold).iterdir() if p.name != ".DS_Store")
        if found != sorted(folders):
            raise AdapterError(f"c_nmc_2019: {fold} holds {found}, expected the class folders {sorted(folders)}")
        for folder in sorted(folders):
            for p in sorted((root / fold / folder).iterdir()):
                if p.name == ".DS_Store":
                    continue
                s = subject_of(p.name, folder)
                ctx.stats["lowercase_h_prefix"] += p.name.startswith("UID_h")
                where[s].add((fold, folder))
                counts[folders[folder]] += 1
                items.append((fold, folder, p, s))
    mixed = {s: sorted(v) for s, v in where.items() if len({f for f, _ in v}) > 1 or len({c for _, c in v}) > 1}
    if mixed:
        raise AdapterError(f"c_nmc_2019: subjects in two folds or classes: {dict(list(mixed.items())[:3])}")
    expected = {str(k): int(v) for k, v in (a.get("expected_counts") or {}).items()}
    if expected and dict(counts) != expected:
        raise AdapterError(f"c_nmc_2019: class counts {dict(counts)} differ from expected {expected}")
    if a.get("expected_subjects") is not None and len(where) != int(a["expected_subjects"]):
        raise AdapterError(f"c_nmc_2019: {len(where)} subjects, expected {a['expected_subjects']}")
    ctx.stats["subjects"] += len(where)
    for fold, folder, path, s in items:
        rel = path.relative_to(ctx.raw).as_posix()
        split = a.get("official_split", "train")
        if not ctx.usable(split):
            continue
        with Image.open(path) as im:
            size = [int(im.size[0]), int(im.size[1])]
        yield ctx.record(path, rel, split, labels=[folders[folder]], size=size, group_override=s, subject=s, fold=fold)
