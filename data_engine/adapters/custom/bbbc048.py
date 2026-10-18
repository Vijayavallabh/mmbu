"""BBBC048 adapter (registry entries bbbc048_brightfield, bbbc048_darkfield, bbbc048_fluorescence; download_group
bbbc048). One module serves the three channel entries; adapter_args.channel selects Ch3, Ch6 or Ch4.

Layout (verified 2026-10-04): the downloader extracted the outer BBBC048v1.zip into <raw>/ (CellCycle.zip plus the
unrelated scRNA.tar.gz, final.tar.gz, 1540408813.tar.gz, predictions.tar.gz, CCS_final_evaluation_scripts.tar.gz and
CellCycle.mp4, none of which is read). CellCycle.zip itself is not extracted. It holds
CellCycle/<Class>/<cellid>_Ch3|Ch4|Ch6.ome.jpg (32,266 cells x 3 channels; 66 x 66 8-bit grayscale JPEG),
<cellid>_merged.jpg composites and three label lists (img.lst, img.lst~, 66.lst~). <raw>/_downloads/ holds
Ground_truth.lst and the authors' deepflow fold-1 lists train_fold_1.lst / test_fold_1.lst, with rows
'<idx>\\t<code>\\t../data/CellCycle/<Class>/<cellid>_merged.jpg'. The integer code is not the Ground_truth.lst code,
so only the class folder is used.

Splits: a cell is official 'train' if (class folder, cell id) is on train_fold_1.lst (29,039 distinct cells; mitotic
cells repeat for oversampling) and 'test' if it is on test_fold_1.lst (3,227 cells). The lists are disjoint and
together cover every cell of the zip. A cell on neither list is 'unknown'. The split is decided from the zip's
central directory and the lists before a member is read. Test members are never read or extracted. Usable members
are extracted once to <raw>/_derived/CellCycle/<Class>/<file> and served from there.
Labels: the class folder (G1, S, G2, Prophase, Metaphase, Anaphase, Telophase: the registry natives, verbatim).
Group: the numeric cell id (split.group_key case_id; unique across classes). Holdout is class-stratified, as
split.notes requires. Within each class, the train cells on the list are ordered by sha1('<download_group>::<cell id>').
The first max(1, round(holdout_frac * n)) of them go to holdout. Rare mitotic phases (13 Anaphase, 24 Telophase train
cells) therefore keep holdout items. The assignment depends only on the cell and the lists, so all three channel
entries hold out the same cells.
"""
from __future__ import annotations

import hashlib
import os
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import DEFAULT_HOLDOUT_FRAC, AdapterError, Context

LIST_ROW = re.compile(r"(?:^|/)(?P<cls>[^/]+)/(?P<cell>\d+)_(?:merged|Ch\d+)\.(?:ome\.)?jpg$")


def _list_cells(path: Path) -> set[tuple[str, str]]:
    """(class folder, cell id) pairs named by a deepflow .lst file (last tab-separated column = image path)."""
    cells = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        m = LIST_ROW.search(line.split("\t")[-1].strip())
        if not m:
            raise AdapterError(f"bbbc048: unparsed list row in {path.name}: {line[:80]!r}")
        cells.add((m["cls"], m["cell"]))
    return cells


def _holdout_cells(key: str, train: set[tuple[str, str]], frac: float) -> set[str]:
    """Class-stratified holdout: the first max(1, round(frac * n)) train cells of each class by hash order."""
    by_class: dict[str, list[str]] = defaultdict(list)
    for cls, cell in train:
        by_class[cls].append(cell)
    out: set[str] = set()
    for cells in by_class.values():
        cells.sort(key=lambda c: (hashlib.sha1(f"{key}::{c}".encode()).hexdigest(), c))
        out.update(cells[:max(1, round(frac * len(cells)))])
    return out


def _extract(z: zipfile.ZipFile, member: str, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    tmp.write_bytes(z.read(member))
    tmp.replace(dst)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    channel = a["channel"]                                          # Ch3 | Ch4 | Ch6
    lists = a["split_lists"]
    train = _list_cells(ctx.raw / lists["train"])
    test = _list_cells(ctx.raw / lists["test"])
    if train & test:
        raise AdapterError(f"bbbc048: {len(train & test)} cells are on both fold-1 lists")
    key = (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]
    holdout = _holdout_cells(key, train, float(a.get("holdout_frac", DEFAULT_HOLDOUT_FRAC)))
    member_re = re.compile(rf"^{re.escape(a.get('root', 'CellCycle'))}/(?P<cls>[^/]+)/(?P<cell>\d+)_{re.escape(channel)}\.ome\.jpg$")
    out_root = ctx.raw / "_derived"
    with zipfile.ZipFile(ctx.raw / a["archive"]) as z:
        for member in sorted(z.namelist()):
            m = member_re.match(member)
            if not m:
                continue
            cell = (m["cls"], m["cell"])
            split = "test" if cell in test else ("train" if cell in train else "unknown")
            if not ctx.usable(split):                               # decided from the lists, before the member is read
                continue
            label = ctx.map_value(m["cls"])
            if label is None:
                continue
            dst = out_root / member
            _extract(z, member, dst)
            rec = ctx.record(dst, member, split, labels=[label], channel=channel)
            rec["split"] = "holdout" if m["cell"] in holdout else "train"
            yield rec
