"""CCM-Seg adapter (registry entry ccm_seg_nerve_plexus, download_group ccm_seg).

Layout (verified 2026-11-26 on the downloaded Zenodo record 18779434 Dataset.zip, md5 f486e486..., extracted by
data_engine.download) below <raw>/Dataset/:
  images/<SPPII>.png        410 in vivo corneal confocal images, 384 x 384 RGB with three equal channels
  annotations/<SPPII>.png   410 nerve masks with the same names, 8-bit grey 0/255 (255 = corneal nerve fibre)
  re-annotations/<SPPII>.png  20 second-annotator masks (10 images per set, inter-annotator study): never records
  data.xlsx                 clinical variables per subject and image: not a label source, never read
File names are 'SPPII' (paper, Data Records): S = set (1 = 34 healthy subjects, 2 = 27 inpatients with diabetes and 27
healthy subjects), PP = participant within the set, II = image, e.g. 25104.png = set 2, participant 51, image 04.
Measured: 210 + 200 images from 34 + 54 = 88 participants (1-15 images each), every mask non-empty (2.6-17.6% nerve
pixels, 1-20 components). Any image without its mask (or the reverse), a name outside the pattern, a mask whose size
differs from its image or whose values are not 0/255, or counts other than adapter_args.expected_counts raise.

Labels: one class, mask_values {255: 'corneal nerve fibre'} (adapter_args.mask_values). The mask file is used as the
label map as it is (record mask = the annotation PNG); boxes are not derived (the registry lists grounded_mask only:
nerve fibres form a connected plexus, not countable objects).
Splits: no official split, so every image is official 'train' (nothing is test material).
Groups: the participant 'SPP' (adapter_args.group_from), so all images of a participant stay on one side of core's
group-hash holdout.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

NAME = re.compile(r"^[12]\d{4}\.png$")


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    images_root = ctx.raw / a.get("images_root", "Dataset/images")
    masks_root = ctx.raw / a.get("masks_root", "Dataset/annotations")
    if not images_root.is_dir() or not masks_root.is_dir():
        raise AdapterError(f"{images_root} or {masks_root} missing; run "
                           f"`uv run python -m data_engine.download {ctx.entry['id']}`")
    values = {int(k): v for k, v in (a.get("mask_values") or {}).items()}
    if len(values) != 1:
        raise AdapterError(f"adapter_args.mask_values must name exactly one foreground value: {values}")
    (fg_value, native), = values.items()
    images = {p.name: p for p in sorted(images_root.iterdir())}
    masks = {p.name: p for p in sorted(masks_root.iterdir())}
    bad = sorted(n for n in set(images) | set(masks) if not NAME.match(n))
    if bad:
        raise AdapterError(f"ccm_seg: unexpected file names {bad[:5]}")
    if set(images) != set(masks):
        raise AdapterError(f"ccm_seg: images without masks {sorted(set(images) - set(masks))[:3]}, masks without "
                           f"images {sorted(set(masks) - set(images))[:3]}")
    exp = {str(k): int(v) for k, v in (a.get("expected_counts") or {}).items()}
    people = {ctx.group(p.relative_to(ctx.raw).as_posix()) for p in images.values()}
    if "images" in exp and len(images) != exp["images"]:
        raise AdapterError(f"ccm_seg: {len(images)} images, expected {exp['images']}")
    if "participants" in exp and len(people) != exp["participants"]:
        raise AdapterError(f"ccm_seg: {len(people)} participants, expected {exp['participants']}")
    sets = Counter(n[0] for n in images)
    for s, n in sets.items():
        ctx.stats[f"images:set{s}"] += n
    for name, img in images.items():
        rel = img.relative_to(ctx.raw).as_posix()
        split = ctx.official_split(rel)
        if not ctx.usable(split):
            continue
        with Image.open(img) as im:
            size = [int(im.size[0]), int(im.size[1])]
        with Image.open(masks[name]) as m:
            arr = np.asarray(m)
        if arr.ndim != 2 or [arr.shape[1], arr.shape[0]] != size:
            raise AdapterError(f"ccm_seg: mask {name} is {arr.shape}, image {size}")
        vals = set(np.unique(arr).tolist())
        if not vals <= {0, fg_value}:
            raise AdapterError(f"ccm_seg: mask {name} values {sorted(vals)[:6]} (expected 0/{fg_value})")
        if fg_value not in vals:
            ctx.stats["skip:empty_mask"] += 1
            continue
        yield ctx.record(img, rel, split, labels=[], mask=str(masks[name]), mask_values={str(fg_value): native},
                         mask_labels=[native], size=size, count=None)
