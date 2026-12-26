"""BrEaST (Breast-Lesions-USG) adapter: registry entries breast_lesions_usg_diagnosis, _birads and _echogenicity,
download_group breast_lesions_usg (TCIA doi:10.7937/9WKK-Q141, CC BY 4.0).

Layout (verified 2026-12-26 on the two files of the TCIA page):
  _downloads/BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx   256 rows, one per case (first sheet), all cells text
  BrEaST-Lesions_USG-images_and_masks/case<nnn>.png              256 images
  BrEaST-Lesions_USG-images_and_masks/case<nnn>_tumor.png        252 masks (none for the four normal cases)
  BrEaST-Lesions_USG-images_and_masks/case<nnn>_other<n>.png     14 masks of other objects, never used
Any table image missing on disk, any case listed twice or a row count other than expected_rows raises.

Images are RGBA. 31 have transparent pixels outside the scan field (extended field of view), and in seven of these the
transparent area hides white pixels. Such an image is flattened on black into <raw>/_derived/images/ (render.load_image
would flatten it on white); opaque images are used as they are. Tumour masks are RGBA with equal colour channels,
background 0, foreground 255 (one mask has a few pixels of 75), one connected component each: foreground = grey > 0,
stored as <raw>/_derived/masks/<case>_tumor.png with 0 / 1.

Labels: the cell of adapter_args.label_col, verbatim; values of drop_values are skipped and counted. Mask records only if
adapter_args.mask_col is set. Group = the case, which is the patient (one image per patient). No official split.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.ram_common import read_xlsx, table_by
from data_engine.adapters.masks import components
from data_engine.guard import assert_not_quarantined


def _save(arr: np.ndarray, dst: Path) -> Path:
    """Write arr unless an identical image is there (atomic replace)."""
    if dst.exists():
        with Image.open(dst) as old:
            if np.array_equal(np.asarray(old), arr):
                return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    tmp.replace(dst)
    return dst


def flat_image(src: Path, derived: Path) -> tuple[Path, tuple[int, int], bool]:
    """(path to use, size, flattened?): an image with transparent pixels is composited on black."""
    with Image.open(src) as im:
        size = im.size
        if im.mode != "RGBA" or im.getchannel("A").getextrema()[0] == 255:
            return src, size, False
        bg = Image.new("RGB", size, (0, 0, 0))
        bg.paste(im, mask=im.getchannel("A"))
    return _save(np.asarray(bg), derived / src.name), size, True


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):                    # no official split: every case is official train
        return
    root, table = ctx.raw / a["root"], ctx.raw / a["table"]
    rows = table_by(read_xlsx(table), a["image_col"], table)
    if len(rows) != int(a["expected_rows"]):
        raise AdapterError(f"{table.name}: {len(rows)} rows, expected {a['expected_rows']}")
    drop = {str(v) for v in a.get("drop_values") or []}
    for name in sorted(rows):
        row, src = rows[name], root / name
        if not src.is_file():
            raise AdapterError(f"{name} is in the table but not on disk")
        label = row[a["label_col"]]
        if label in drop:
            ctx.stats[f"skip:dropped_value:{label}"] += 1
            continue
        path, size, flat = flat_image(src, ctx.raw / "_derived" / "images")
        ctx.stats["images_flattened_on_black"] += int(flat)
        fields: dict = {"labels": [label], "size": list(size)}
        mask_name = row[a["mask_col"]] if a.get("mask_col") else ""
        if mask_name:
            with Image.open(root / mask_name) as im:
                m = (np.asarray(im.convert("RGB")).max(axis=2) > 0).astype(np.uint8)
            if m.shape[::-1] != size:
                raise AdapterError(f"{mask_name}: size {m.shape[::-1]}, its image is {size}")
            boxes = components(m, 1)
            if len(boxes) != 1:
                raise AdapterError(f"{mask_name}: {len(boxes)} connected components, expected 1")
            fields.update(mask=str(_save(m, ctx.raw / "_derived" / "masks" / mask_name)), mask_values={"1": label},
                          mask_labels=[label], boxes=[[float(v) for v in boxes[0]]], box_labels=[label])
        yield ctx.record(path, f"{a['root']}/{name}", "train", group_override=Path(name).stem, **fields)
