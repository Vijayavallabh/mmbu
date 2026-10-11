"""OpenCell adapter (registry entry opencell, download_group opencell).

Layout (verified 2026-10-04): the s3 fetcher mirrored s3://czb-opencell/microscopy/raw/*_proj.tif to
<raw>/_fetch/s3/<gene>_<ENSG>/OC-FOV_<gene>_<ENSG>_<CID>_<FID>_proj.tif (1,311 target folders, 6,301 FOVs, 3-13 per
target; 85 targets have two cell lines). Each TIFF is an ImageJ hyperstack written by tifffile (axes=CYX): 2 pages of
600x600 uint16, page 0 = Hoechst, page 1 = the mNeonGreen2-tagged protein (portal: 'The first channel is the signal from
the Hoechst staining ... the second channel is the signal from the tagged protein itself'). The annotation tables are in
<raw>/_downloads/ (opencell-localization-annotations.csv: target_name, ensg_id, annotations_grade_3/2/1, categories
joined by ';'; 1,310 targets; exactly the 17 registry natives occur).

Join: by ensg_id. 37 image folders carry a different ENSG ID than the annotation table (mostly alternate-haplotype or
patch-scaffold gene IDs, e.g. HLA-A ENSG00000206505 vs ENSG00000206503 and the other MHC-region genes) while their gene
names match exactly one table row whose own ENSG has no folder; those are joined by gene name (stats join:gene_name). The
gene names of all 1,273 ENSG matches agree. HSP90B1_ENSG00000166598 has no annotation row and is skipped.

Labels (registry task label_source): a target yields records only if `label_from` (annotations_grade_3) holds exactly
one category and every `exclude_if_nonempty` column (annotations_grade_2) is empty; grade-1 annotations are ignored.
Other targets are skipped and counted by reason, so no record ever carries a grade-2-ambiguous single label. Any category
outside the registry natives counts as a category (it makes the target ineligible) and is reported. There is no
official split: every FOV is official 'train' and the group is the target (group_from col:ensg_id, the table's ENSG), so
all FOVs and cell lines of a target share a split.

Images: each FOV of an eligible target is rendered once to <raw>/_derived/rgb/<stem>.png: protein page -> green,
Hoechst page -> blue, red empty (question.context), each page linearly windowed to its own `contrast_percentiles`.
"""
from __future__ import annotations

import csv
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context

FOV = re.compile(r"OC-FOV_(?P<gene>.+)_(?P<ensg>ENSG\d+)_(?P<cid>CID\d+)_(?P<fid>FID\d+)_proj\.tif")
TARGET_DIR = re.compile(r"(?P<gene>.+)_(?P<ensg>ENSG\d+)")


def _cats(cell: str | None) -> list[str]:
    return [c.strip() for c in (cell or "").split(";") if c.strip()]


def _window(a: np.ndarray, lo_pct: float, hi_pct: float) -> np.ndarray:
    lo, hi = np.percentile(a, [lo_pct, hi_pct])
    hi = hi if hi > lo else lo + 1.0
    return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)


def _composite(src: Path, dst: Path, protein_page: int, nuclear_page: int, pct: tuple[float, float]) -> tuple[int, int]:
    if dst.exists():
        with Image.open(dst) as im:
            return im.size
    pages = []
    with Image.open(src) as im:
        if getattr(im, "n_frames", 1) != 2:
            raise AdapterError(f"opencell: expected 2 pages (Hoechst, protein) in {src}, got {getattr(im, 'n_frames', 1)}")
        for i in range(2):
            im.seek(i)
            pages.append(np.asarray(im).astype(np.float32))
    if pages[0].shape != pages[1].shape:
        raise AdapterError(f"opencell: page shapes differ in {src}")
    rgb = np.zeros(pages[0].shape + (3,), dtype=np.uint8)
    rgb[..., 1] = _window(pages[protein_page], *pct)
    rgb[..., 2] = _window(pages[nuclear_page], *pct)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(rgb).save(tmp)
    tmp.replace(dst)
    return rgb.shape[1], rgb.shape[0]


def _match_targets(dirs: list[Path], rows: list[dict], ctx: Context) -> dict[Path, dict]:
    """Target folder -> annotation row: by ENSG, else by a gene name that is unique on both sides and whose row's ENSG
    has no folder of its own."""
    by_ensg = {r["ensg_id"].strip(): r for r in rows}
    names = Counter(r["target_name"].strip() for r in rows)
    by_name = {r["target_name"].strip(): r for r in rows if names[r["target_name"].strip()] == 1}
    parsed = {d: TARGET_DIR.fullmatch(d.name) for d in dirs}
    dir_ensg = {m.group("ensg") for m in parsed.values() if m}
    dir_names = Counter(m.group("gene") for m in parsed.values() if m)
    out: dict[Path, dict] = {}
    for d, m in parsed.items():
        if m is None:
            ctx.stats["skip:unparsed_target_dir"] += 1
            continue
        row = by_ensg.get(m.group("ensg"))
        if row is None:
            cand = by_name.get(m.group("gene"))
            if cand is not None and dir_names[m.group("gene")] == 1 and cand["ensg_id"].strip() not in dir_ensg:
                row = cand
                ctx.stats["join:gene_name"] += 1
        elif row["target_name"].strip() != m.group("gene"):
            ctx.stats["join:ensg_name_differs"] += 1
        if row is not None:
            out[d] = row
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    with open(ctx.raw / a.get("labels_csv", "_downloads/opencell-localization-annotations.csv"), newline="",
              encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    label_col = a.get("label_from", "annotations_grade_3")
    exclude_cols = list(a.get("exclude_if_nonempty", ["annotations_grade_2"]))
    pct = tuple(float(v) for v in a.get("contrast_percentiles", [1.0, 99.9]))
    protein_page, nuclear_page = int(a.get("protein_page", 1)), int(a.get("nuclear_page", 0))
    root = ctx.raw / a.get("images_root", "_fetch/s3")
    dirs = sorted(p for p in root.iterdir() if p.is_dir())
    if not dirs:
        raise AdapterError(f"opencell: no target folders under {root}")
    matched = _match_targets(dirs, rows, ctx)
    out = ctx.raw / "_derived" / "rgb"
    out.mkdir(parents=True, exist_ok=True)
    for d in dirs:
        fovs = sorted(d.glob("*_proj.tif"))
        row = matched.get(d)
        if row is None:
            ctx.stats["skip:fov_target_without_annotation"] += len(fovs)
            continue
        cats = _cats(row.get(label_col))
        others = [c for col in exclude_cols for c in _cats(row.get(col))]
        for c in cats + others:
            if c not in natives:
                ctx.stats[f"unregistered_category:{c}"] += 1
        if not cats:
            ctx.stats["skip:fov_target_no_grade3"] += len(fovs)
            continue
        if len(cats) > 1:
            ctx.stats["skip:fov_target_multi_grade3"] += len(fovs)
            continue
        if others:
            ctx.stats["skip:fov_target_has_grade2"] += len(fovs)
            continue
        label = ctx.map_value(cats[0])
        if label is None or label not in natives:
            ctx.stats["skip:fov_unregistered_label"] += len(fovs)
            continue
        for f in fovs:
            m = FOV.fullmatch(f.name)
            if m is None or f"{m.group('gene')}_{m.group('ensg')}" != d.name:
                ctx.stats["skip:fov_name_mismatch"] += 1
                continue
            rel = f.relative_to(ctx.raw).as_posix()
            split = ctx.official_split(rel, row)          # no official split -> split_default 'train'
            if not ctx.usable(split):
                continue
            dst = out / f"{f.stem}.png"
            w, h = _composite(f, dst, protein_page, nuclear_page, pct)
            yield ctx.record(dst, rel, split, row=row, labels=[label], size=[w, h])
