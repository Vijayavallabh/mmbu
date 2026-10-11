"""PAD-UFES-20 adapter (registry entry pad_ufes_20, download_group pad_ufes_20).

Layout (Mendeley Data zr7vgbcyr2 v1, verified 2026-10-04): the three image archives were extracted to <raw>/imgs_part_1/,
imgs_part_2/ and imgs_part_3/ (911 + 659 + 728 = 2,298 PNGs, flat, named '<img_id>' = 'PAT_<patient>_<lesion>_<n>.png';
1,440 are RGBA with a fully opaque alpha channel, 858 RGB; sizes vary from 147 to 3,476 px). metadata.csv was saved by the
downloader under its URL basename as _downloads/658393aa74_file_downloaded (2,298 rows, header patient_id, lesion_id, ...,
region, diameter_1, diameter_2, diagnostic, ..., img_id, biopsed). Every img_id has exactly one image file and every image
one row; img_id always starts with '<patient_id>_<lesion_id>_'; no lesion carries two diagnoses.

The generic csv adapter takes one image_root and does not check that images exist, so this module indexes the
`image_dirs` folders by file name and joins on `image_col`. There is no official split: every image is official 'train'
(split_default) and the internal holdout is the group hash over `group_from` (col:patient_id; 1,373 patients, 179 of whom
have lesions with different diagnoses, so lesion-level grouping would leak). The label is the verbatim `label_col` value
(BCC, SCC, ACK, SEK, MEL, NEV = the registry natives), one per image.
"""
from __future__ import annotations

import csv
from typing import Iterator

from data_engine.adapters.core import IMG_EXTS, AdapterError, Context


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    index: dict[str, str] = {}
    for d in sorted(p for p in ctx.raw.glob(a.get("image_dirs", "imgs_part_*")) if p.is_dir()):
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in IMG_EXTS:
                continue
            if p.name in index:
                raise AdapterError(f"pad_ufes_20: image name {p.name!r} occurs in two image folders")
            index[p.name] = p.relative_to(ctx.raw).as_posix()
    if not index:
        raise AdapterError(f"pad_ufes_20: no images under {ctx.raw}/{a.get('image_dirs', 'imgs_part_*')}")
    table = ctx.raw / a["table"]
    with open(table, newline="", encoding=a.get("encoding", "utf-8-sig")) as fh:
        rows = list(csv.DictReader(fh))
    seen: set[str] = set()
    for row in rows:
        name = row[a.get("image_col", "img_id")].strip()
        seen.add(name)
        rel = index.get(name)
        if rel is None:
            ctx.stats["skip:row_without_image"] += 1
            continue
        split = ctx.official_split(rel, row)           # no official split -> split_default 'train'
        if not ctx.usable(split):
            continue
        label = ctx.map_value(row[a.get("label_col", "diagnostic")])
        if not label:
            ctx.stats["skip:no_label"] += 1
            continue
        yield ctx.record(ctx.raw / rel, rel, split, row=row, labels=[label])
    if set(index) - seen:
        ctx.stats["skip:image_without_row"] += len(set(index) - seen)
