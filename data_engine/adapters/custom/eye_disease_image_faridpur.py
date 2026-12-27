"""Eye Disease Image Dataset (Faridpur) adapter: registry eye_disease_image_faridpur, Mendeley Data s9bfhswzjb v1.

Layout (verified 2026-12-27 on 'Original Dataset.zip'): Original Dataset/<class folder>/<prefix><n>.jpg, ten folders,
5,335 RGB images of 2004 x 1690 px. The class folder name is the native label. The authors' augmented copies are not
downloaded. No split and no patient identifier.

The release files many photographs under two or three classes. Images are therefore joined over all classes before any
label is used:
  same photograph   byte copies, and pairs with a long-hash distance <= near_dup.copy_dist (re-encoded copies);
  same eye          pairs whose vessel pattern correlates at >= near_dup.min_corr (vessel_pairs).
A cluster that holds more than one class is dropped whole (skip:conflicting_label_cluster), one copy of each photograph
is kept (skip:duplicate_image), and the cluster is the group.

vessel_pairs: the centred square of an image is reduced to 336 px; its green channel, minus its local mean and divided
by its local deviation inside the eroded field, is averaged to 112 x 112 cells. The score of a pair is the largest
correlation of the central 64 rows x 44 columns of one image with the windows of the other shifted by up to 24 cells up
or down and 34 cells sideways (steps of 2). The wide sideways range is needed: many eyes were photographed twice, once
centred on the optic disc and once on the macula. Calibration on this release: matched against MIRRORED images, which are
never the same photograph, 15 of 11.8 million pairs score 0.60 or above (highest 0.690); the real pairs hold 1,623 there.
Links are cached in <raw>/_derived/near_dup_pairs.json, keyed by every image's relpath and md5 and by the settings.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from data_engine.adapters.core import AdapterError, Context, image_size
from data_engine.adapters.custom.near_dup_tiers import _atomic_write, union_groups
from data_engine.decontam.hashing import long_hash
from data_engine.guard import assert_not_quarantined

N, H, W = 112, 64, 44                       # map size; rows and columns of the template
MY, MX = (N - H) // 2, (N - W) // 2


def vessel_map(im: Image.Image) -> np.ndarray:
    """N x N locally normalised green channel of the centred square; 0 outside the eroded field of view."""
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((N * 3, N * 3), Image.BOX)
    a = np.asarray(im, np.float32)
    f = nd.binary_erosion(a.max(2) > 25, iterations=12).astype(np.float32)
    mean = nd.gaussian_filter(a[:, :, 1] * f, 9) / (nd.gaussian_filter(f, 9) + 1e-3)
    d = (a[:, :, 1] - mean) * f
    dev = np.sqrt(nd.gaussian_filter(d * d, 18) / (nd.gaussian_filter(f, 18) + 1e-3)) + 1.5
    d = np.clip(nd.gaussian_filter(d, 1.5) / dev, -2.5, 2.5) * f
    return d.reshape(N, 3, N, 3).mean((1, 3)).astype(np.float32)


def _features(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
    return long_hash(rgb), vessel_map(rgb)


def _unit(a: np.ndarray) -> np.ndarray:
    a = a.reshape(len(a), -1)
    a = a - a.mean(1, keepdims=True)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-3)


def vessel_pairs(maps: np.ndarray, min_corr: float) -> list[tuple[int, int, float]]:
    """[(i, j, score)], i < j, of the pairs that reach min_corr in either direction (see the module text)."""
    a = _unit(maps[:, MY:MY + H, MX:MX + W])
    best = np.full((len(maps), len(maps)), -1, np.float32)
    for dy in range(0, 2 * MY + 1, 2):
        for dx in range(0, 2 * MX + 1, 2):
            np.maximum(best, a @ _unit(maps[:, dy:dy + H, dx:dx + W]).T, out=best)
    best = np.maximum(best, best.T)
    return [(int(i), int(j), float(best[i, j])) for i, j in zip(*np.nonzero(best >= min_corr)) if i < j]


def find_links(paths: dict[str, Path], md5: dict[str, str], cfg: dict, cache: Path, workers: int = 8) -> dict:
    """{'copy': [[a, b, distance]], 'eye': [[a, b, correlation]]} over the images `paths` (byte-distinct)."""
    rels = sorted(paths)
    key = {"settings": {"copy_dist": float(cfg["copy_dist"]), "min_corr": float(cfg["min_corr"]), "cells": [N, H, W]},
           "images": [[r, md5[r]] for r in rels]}
    if cache.exists():
        c = json.loads(cache.read_text())
        if {k: c.get(k) for k in key} == key:
            return c["links"]
    with ThreadPoolExecutor(workers) as ex:
        feats = list(ex.map(lambda r: _features(paths[r]), rels))
    signs = np.where(np.stack([f[0] for f in feats]), 1.0, -1.0).astype(np.float32)
    dist = (signs.shape[1] - signs @ signs.T) / (2 * signs.shape[1])
    copy = [[rels[i], rels[j], round(float(dist[i, j]), 4)] for i, j in zip(*np.nonzero(dist <= float(cfg["copy_dist"]))) if i < j]
    eye = [[rels[i], rels[j], round(c, 4)] for i, j, c in vessel_pairs(np.stack([f[1] for f in feats]), float(cfg["min_corr"]))]
    links = {"copy": copy, "eye": eye}
    _atomic_write(cache, json.dumps({**key, "links": links}, indent=0))
    return links


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):                                  # no official split: every image is official train
        return
    root = ctx.raw / a["root"]
    images = {p.relative_to(ctx.raw).as_posix(): p for p in sorted(root.glob("*/*.jpg"))}
    label = {rel: p.parent.name for rel, p in images.items()}
    counts = {n: list(label.values()).count(n) for n in sorted(set(label.values()))}
    if counts != dict(a["expected_counts"]):
        raise AdapterError(f"eye_disease_image_faridpur: images per folder {counts}, expected {a['expected_counts']}")
    md5 = {rel: hashlib.md5(p.read_bytes()).hexdigest() for rel, p in images.items()}
    first: dict[str, str] = {}
    for rel in images:
        first.setdefault(md5[rel], rel)
    links = find_links({r: images[r] for r in first.values()}, md5, a["near_dup"],
                       ctx.raw / "_derived" / "near_dup_pairs.json")
    copies = [(first[md5[rel]], rel) for rel in images] + [(x, y) for x, y, _ in links["copy"]]
    photo = union_groups(images, copies)
    group = union_groups(images, copies + [(x, y) for x, y, _ in links["eye"]])
    classes = defaultdict(set)
    for rel, g in group.items():
        classes[g].add(label[rel])
    ctx.stats["conflicting_label_clusters"] += sum(len(c) > 1 for c in classes.values())
    seen = set()
    for rel, p in images.items():
        if len(classes[group[rel]]) > 1:
            ctx.stats["skip:conflicting_label_cluster"] += 1
        elif photo[rel] in seen:
            ctx.stats["skip:duplicate_image"] += 1
        else:
            seen.add(photo[rel])
            yield ctx.record(p, rel, "train", group_override=group[rel], labels=[label[rel]], size=list(image_size(p)))
