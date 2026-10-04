"""PanNuke adapter (19 registry entries pannuke_<tissue>, download_group pannuke).

Layout (verified 2026-10-03): 'Fold k/images/foldk/images.npy' (N x 256 x 256 x 3, float 0-255), 'types.npy'
(tissue per image) and 'Fold k/masks/foldk/masks.npy' (N x 256 x 256 x 6; channels 0-4 hold per-class instance
ids, channel 5 is background). Fold 1 = train, Fold 2 = val (official rotation 1); Fold 3 is never downloaded.
Images and label maps are written once to <raw>/_derived/ (PNG) and shared by all tissue entries. Boxes come from
instance ids (touching nuclei stay separate); the label map stores class index 1-5 per pixel.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import Context

FOLDS = {1: "train", 2: "val"}


def _arrays(raw: Path, k: int):
    root = raw / f"Fold {k}"
    images = np.load(root / "images" / f"fold{k}" / "images.npy", mmap_mode="r")
    masks = np.load(root / "masks" / f"fold{k}" / "masks.npy", mmap_mode="r")
    types = np.load(root / "images" / f"fold{k}" / "types.npy")
    return images, masks, types


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    tissue = a["tissue_filter"]
    channels = {int(c): lab for c, lab in a["class_channels"].items()}
    out = ctx.raw / "_derived"
    out.mkdir(parents=True, exist_ok=True)
    for k, split in FOLDS.items():
        if not ctx.usable(split):
            continue
        if not (ctx.raw / f"Fold {k}").exists():
            ctx.stats[f"skip:missing_fold{k}"] += 1
            continue
        images, masks, types = _arrays(ctx.raw, k)
        for i in np.nonzero(types == tissue)[0]:
            stem = f"fold{k}_{i:05d}"
            ipath, mpath = out / f"{stem}.png", out / f"{stem}_classes.png"
            m = np.asarray(masks[i])
            if not ipath.exists():
                Image.fromarray(np.clip(np.asarray(images[i]), 0, 255).astype(np.uint8)).save(ipath)
            boxes, box_labels, classmap = [], [], np.zeros(m.shape[:2], np.uint8)
            for c, lab in channels.items():
                inst = m[..., c]
                for iid in np.unique(inst[inst > 0]):
                    ys, xs = np.nonzero(inst == iid)
                    if len(xs) < 4:
                        continue
                    boxes.append([float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)])
                    box_labels.append(lab)
                classmap[inst > 0] = c + 1
            if not mpath.exists():
                Image.fromarray(classmap).save(mpath)
            present = sorted({box_labels[j] for j in range(len(box_labels))})
            if not present:
                ctx.stats["skip:no_nuclei"] += 1
                continue
            values = {str(c + 1): lab for c, lab in channels.items() if lab in present}
            rel = f"Fold {k}/{stem}"
            yield ctx.record(ipath, rel, split, labels=present, boxes=boxes, box_labels=box_labels, mask=str(mpath),
                             mask_values=values, mask_labels=present, count=len(boxes), size=[256, 256])
