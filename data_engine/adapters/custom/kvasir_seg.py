"""Kvasir-SEG adapter (registry entry kvasir_seg, download_group kvasir_seg).

Layout (kvasir-seg.zip, verified 2026-10-04): Kvasir-SEG/images/<id>.jpg holds 1,000 RGB JPEGs (332x487 to 1920x1072).
Kvasir-SEG/masks/<id>.jpg has the same names and sizes: RGB JPEG masks, polyp white. Kvasir-SEG/kavsir_bboxes.json is
also present. There is no official split, so every image is official 'train' (split_from omitted).

Masks: thresholded at mask_threshold (128). Mask values sit at 0 or 255 (no pixel in 30-225). Thresholding leaves 143
isolated single-pixel specks, while the smallest polyp component has 553 px. Components under min_area (100) are
therefore erased. The cleaned 0/1 label map is written once to <raw>/_derived/masks/<id>.png, with mask_values
{1: <label>}. Existing files are reused, so delete that folder after changing mask_threshold or min_area.

Boxes: one per 8-connected component of the cleaned mask, and count = number of boxes. That gives 1,063 boxes: 952
images with 1 polyp, 41 with 2, 5 with 3, 1 with 4 and 1 with 10 (diminutive polyps; checked visually).
kavsir_bboxes.json is not read. Its boxes are mostly the mask components shifted by one pixel (xmin = component x - 1,
one pixel wider and taller; median IoU 0.991), but some are wrong:
  - 10 boxes are anchored at the image origin (0, 0) and overshoot the polyp: 8 with IoU 0.46-0.82 against its mask
    component (e.g. cju2raxlosl630988jdbfy9b0) and 2 at 0.87-0.90;
  - 8 extra boxes in 8 images are JPEG artifacts: slivers <= 3 px thick such as (356, 0, 129, 1) in
    cju15jr8jz8sb0855ukmkswkz, 2 x 2 px specks, and a detached 66 x 22 px rim fragment in cju7ddtz729960801uazp1knc.

Groups: split.group_key is image, and split.notes ask to cluster near-duplicates by perceptual hash. Two images are
linked when their 1023-bit long DCT hashes (data_engine.decontam.hashing.long_hash) differ in at most near_dup_max_dist
(0.20) of the bits. Linked images are joined by union-find, and each cluster takes the group of its smallest id.
Measured 2026-10-04: 4 pairs fall under 0.20 (three at <= 0.014, one at 0.168). All four are the same scene from one
procedure (visual check). The next closest pair is at 0.248 and comes from two different examinations. The clusters
are cached in <raw>/_derived/near_dup_groups.json and recomputed when the image list or the threshold changes.
Global hashing does not link every frame of one examination: cju5enq1tcn1i0755hnkon787 and cju8bn7m2rmm70817hgxpb1uq
show the same polyp 4 s apart (overlay 11/02/2015 14:14:47 / 14:14:51) at distance 0.274.

Holdout: split.notes say 'Give each image the same split as its HyperKvasir copy'. All 1,000 images are byte-identical
(md5, one-to-one) to HyperKvasir 'polyps' images, verified 2026-10-04. Hashed on their own, 162 of them fell on opposite
sides of the two entries' holdouts. So when holdout_mirror names a registry entry (hyperkvasir), that entry's own adapter
is run, and every image here takes the train/holdout side of the mirror record whose image file has the same md5. This
also follows any later change to the mirror's grouping. Then:
  - A near-dup cluster takes the side its mirrored members share.
  - If the mirror puts members of one cluster on different sides, the cluster is split into single images, so that no
    image differs from its copy. This is counted as near_dup_cluster_split_by_mirror.
  - Images with no copy fall back to core's group hash.
  - A missing mirror entry or raw dir raises an error instead of falling back silently.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context, image_size
from data_engine.adapters.masks import EIGHT, components
from data_engine.decontam.hashing import long_hash


def _atomic_write(dst: Path, write) -> None:
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp{dst.suffix}")
    write(tmp)
    tmp.replace(dst)


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_mask(src: Path, threshold: int, min_area: int) -> np.ndarray:
    """0/1 uint8 polyp map: JPEG mask >= threshold, with 8-connected components under min_area erased."""
    with Image.open(src) as m:
        fg = np.asarray(m.convert("L")) >= threshold
    lab, n = ndimage.label(fg, structure=EIGHT)
    if n:
        areas = np.bincount(lab.ravel())
        fg &= areas[lab] >= min_area
    return fg.astype(np.uint8)


def near_dup_groups(paths: dict[str, Path], max_dist: float, cache: Path) -> dict[str, str]:
    """{stem: group}: union-find over long-hash pairs within max_dist (normalized Hamming), group = smallest stem."""
    stems = sorted(paths)
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("images") == stems and c.get("max_dist") == max_dist and c.get("method") == "long_hash":
            return c["groups"]
    bits = []
    for s in stems:
        with Image.open(paths[s]) as im:
            bits.append(long_hash(im.convert("RGB")))
    signs = np.where(np.stack(bits), 1, -1).astype(np.int32)
    n_bits = signs.shape[1]
    dist = (n_bits - signs @ signs.T) / (2 * n_bits)
    parent = list(range(len(stems)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.nonzero(np.triu(dist <= max_dist, 1))):
        ri, rj = find(int(i)), find(int(j))
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)          # the root is always the smallest index = smallest stem
    groups = {s: stems[find(i)] for i, s in enumerate(stems)}
    size = Counter(groups.values())
    cache.parent.mkdir(parents=True, exist_ok=True)
    payload = {"method": "long_hash", "max_dist": max_dist, "images": stems, "groups": groups,
               "clusters": {g: sorted(s for s in stems if groups[s] == g) for g, k in sorted(size.items()) if k > 1}}
    _atomic_write(cache, lambda p: p.write_text(json.dumps(payload, indent=0)))
    return groups


def mirror_sides(ctx: Context, images: dict[str, Path]) -> dict[str, str]:
    """{stem: 'train' | 'holdout'} copied from the records of registry entry `holdout_mirror` whose image file is
    byte-identical to ours ({} when no mirror is set). Only mirror files with the size of one of ours are hashed. An image
    the mirror itself puts on both sides stays 'train' here: it is already trained on through the mirror."""
    name = ctx.args.get("holdout_mirror")
    if not name:
        return {}
    from data_engine.adapters.core import iter_dataset     # local imports: only needed when a mirror is configured
    from data_engine.download import raw_dir
    from data_engine.guard import assert_not_quarantined
    from data_engine.registry.ledger import load_entries
    entry = load_entries().get(name)
    if entry is None:
        raise AdapterError(f"{ctx.entry['id']}: holdout_mirror entry {name!r} is not in the registry")
    mraw = raw_dir(entry)
    assert_not_quarantined(mraw)
    if not mraw.is_dir():
        raise AdapterError(f"{ctx.entry['id']}: holdout_mirror raw dir {mraw} is missing (download {name} first)")
    ours: dict[str, list[str]] = defaultdict(list)
    for stem, p in images.items():
        ours[_md5(p)].append(stem)
    sizes = {p.stat().st_size for p in images.values()}
    seen: dict[str, set[str]] = defaultdict(set)
    for r in iter_dataset(entry, mraw, None, Counter()):
        p = Path(r["image"])
        if p.stat().st_size in sizes:
            for stem in ours.get(_md5(p), []):
                seen[stem].add(r["split"])
    out = {}
    for stem, sides in seen.items():
        if len(sides) > 1:
            ctx.stats["holdout_mirror:copy_on_both_sides"] += 1
        out[stem] = sides.pop() if len(sides) == 1 else "train"
    return out


def resolve_sides(ctx: Context, groups: dict[str, str], mirror: dict[str, str]) -> dict[str, str]:
    """{stem: 'train' | 'holdout'}. A near-dup cluster takes the side its mirrored members share, or core's hash of the
    cluster key when none is mirrored. A cluster whose mirrored members disagree is split into single images (groups is
    updated in place), each mirrored image keeping its copy's side."""
    members: dict[str, list[str]] = defaultdict(list)
    for stem, g in groups.items():
        members[g].append(stem)
    side: dict[str, str] = {}
    for g, stems in members.items():
        known = {mirror[s] for s in stems if s in mirror}
        if len(known) > 1:
            ctx.stats["near_dup_cluster_split_by_mirror"] += 1
            for s in stems:
                groups[s] = s
                side[s] = mirror.get(s) or ctx.assign(s)
        else:
            common = next(iter(known)) if known else ctx.assign(g)
            side.update({s: common for s in stems})
    return side


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    label = ctx.map_value(a.get("label", "polyp"))
    mroot = ctx.raw / a["masks_root"]
    template = a.get("mask_name", "{stem}.jpg")
    threshold = int(a.get("mask_threshold", 128))
    min_area = int(a.get("min_area", 100))
    derived = ctx.raw / "_derived" / "masks"
    derived.mkdir(parents=True, exist_ok=True)
    usable: dict[str, tuple[Path, str, str]] = {}
    for img in ctx.glob(a["images"]):
        rel = img.relative_to(ctx.raw).as_posix()
        split = ctx.official_split(rel)
        if not ctx.usable(split):                      # decided from the path before any file of the item is read
            continue
        usable[img.stem] = (img, rel, split)
    images = {s: v[0] for s, v in usable.items()}
    groups = near_dup_groups(images, float(a.get("near_dup_max_dist", 0.20)), ctx.raw / "_derived" / "near_dup_groups.json")
    mirror = mirror_sides(ctx, images)
    if a.get("holdout_mirror"):
        ctx.stats["holdout_mirror:matched"] += len(mirror)
        if len(images) > len(mirror):
            ctx.stats["holdout_mirror:no_copy"] += len(images) - len(mirror)
    side = resolve_sides(ctx, groups, mirror)
    cluster_size = Counter(groups.values())
    for stem, (img, rel, split) in usable.items():
        msrc = mroot / template.format(stem=stem)
        if not msrc.exists():
            ctx.stats["skip:no_mask"] += 1
            continue
        w, h = image_size(img)
        dst = derived / f"{stem}.png"
        if dst.exists():
            lm = np.asarray(Image.open(dst))
        else:
            lm = clean_mask(msrc, threshold, min_area)
            _atomic_write(dst, lambda p: Image.fromarray(lm).save(p, format="PNG"))
        if lm.shape != (h, w):
            ctx.stats["skip:mask_size_mismatch"] += 1
            continue
        boxes = [[float(t) for t in b] for b in components(lm, 1, min_area)]
        if not boxes:
            ctx.stats["skip:empty_mask"] += 1
            continue
        if cluster_size[groups[stem]] > 1:
            ctx.stats["near_dup_clustered_images"] += 1
        rec = ctx.record(img, rel, split, labels=[label], mask=str(dst), mask_values={"1": label}, mask_labels=[label],
                         boxes=boxes, box_labels=[label] * len(boxes), count=len(boxes), size=[w, h],
                         group_override=groups[stem])
        rec["split"] = side[stem]
        yield rec
