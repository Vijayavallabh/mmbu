"""Paraguay DR fundus adapter (registry entry paraguay_dr_fundus, download_group paraguay_dr_fundus).

Layout (Zenodo v0.3 zip, verified 2026-10-11): <raw>/<k>. <grade>/<N>.jpg in seven folders '1. No DR signs' ...
'7. Advanced PDR' holding 1,437 RGB JPEGs numbered 1-1437 contiguously by grade (711 / 6 / 110 / 210 / 139 / 116 / 145).
1,412 are 2124 x 2056, 20 are 1444 x 1444, 3 are 4288 x 2848 and 2 are about 1050 x 1028. 'Annotations of the
classifications.xlsx' (Image, Format, Status) gives every image the grade of its folder (0 mismatches); its Status strings
are the folder names without the 'k. ' prefix and equal the registry natives, so label_values maps folder -> native.
There is no official split, so every image is official 'train'.

Identical copies (measured 2026-10-11 with data_engine.decontam.hashing.long_hash, normalized Hamming distance): 75 pairs
are one photograph stored twice under different numbers (distance <= 0.020, mean absolute grey difference <= 0.07 at
256 px; no byte-identical files). The next pair is at 0.039 / 1.74 grey levels and is a second shot of the same eye.
Pairs within identical_max_dist (0.03) form 72 clusters (69 pairs, 3 triples). In 22 of them the copies sit in
different grade folders, e.g. 621 'No DR signs' = 822 'Moderate NPDR', 702 'No DR signs' = 1288 'PDR' and
613 'No DR signs' = 1423 'Advanced PDR' (checked visually). The grade of such a photograph is unreliable, so all of its
copies are dropped (skip:identical_copy_conflicting_grade). In the other clusters only the lowest-numbered copy is kept
(skip:identical_copy), so one photograph is not sampled twice.

Groups (split.notes: 'Split by image after perceptual-hash clustering'). The images include many repeat shots of one eye,
mostly under consecutive numbers (e.g. 507/508, 1180/1181). The long hash cannot tell these from different eyes:
featureless dark fundi of different eyes fall at 0.07-0.10, while repeat shots reach 0.125. Eyes are therefore linked
with a vessel hash (vessel_hash below). On 20 visually confirmed repeat-shot pairs it gives 0.05-0.16, and on 23
different-eye pairs 0.29-0.44. Repeat shots among consecutive numbers continue to about 0.30. Images whose vessel hashes
differ by at most same_eye_max_dist (0.30), and identical copies, are joined by union-find. This gives 162 clusters with
358 images and at most 6 images per cluster; at 0.32 a 27-image chain appears. Each image's group is the lowest-numbered
relpath of its cluster. The two eyes of one patient are not linked, because the files carry no patient ids (the registry
accepts this). Per-image hashes are cached in <raw>/_derived/fundus_hashes.json, keyed by relpath and file size.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.fft import dctn

from data_engine.adapters.core import Context
from data_engine.decontam.hashing import long_hash

HASH_VERSION = "long_hash+vessel_hash/v1"


def vessel_hash(img: Image.Image) -> np.ndarray:
    """1023-bit DCT hash of the vessel pattern: green channel at 256 px, field of view (> 8, eroded 6 px), minus a
    sigma-6 Gaussian, scaled by its in-field std and clipped to +-3, then 128 px, 32 x 32 DCT without DC, median split."""
    g = np.asarray(img.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.float32)[..., 1]
    fov = ndimage.binary_erosion(g > 8, iterations=6)
    hp = g - ndimage.gaussian_filter(g, 6)
    hp[~fov] = 0
    if fov.any():
        hp = np.clip(hp / (hp[fov].std() + 1e-6), -3, 3)
    small = np.asarray(Image.fromarray(hp.astype(np.float32)).resize((128, 128), Image.BILINEAR))
    c = dctn(small, norm="ortho")[:32, :32].ravel()[1:]
    return c > np.median(c)


def _hashes(items: dict[str, Path], cache: Path) -> dict[str, dict]:
    """{relpath: {"size": [w, h], "long": hex, "vessel": hex}}, cached by relpath and file size."""
    saved = {}
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("version") == HASH_VERSION:
            saved = c.get("images") or {}
    out, changed = {}, False
    for rel, path in items.items():
        nbytes = path.stat().st_size
        s = saved.get(rel)
        if s and s.get("bytes") == nbytes:
            out[rel] = s
            continue
        with Image.open(path) as im:
            rgb = im.convert("RGB")
        out[rel] = {"bytes": nbytes, "size": list(rgb.size), "long": np.packbits(long_hash(rgb)).tobytes().hex(),
                    "vessel": np.packbits(vessel_hash(rgb)).tobytes().hex()}
        changed = True
    if changed or set(saved) != set(out):
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"version": HASH_VERSION, "images": out}))
        tmp.replace(cache)
    return out


def _distances(hexes: list[str]) -> np.ndarray:
    bits = np.stack([np.unpackbits(np.frombuffer(bytes.fromhex(h), np.uint8))[:1023] for h in hexes]).astype(bool)
    signs = np.where(bits, 1, -1).astype(np.int32)
    return (bits.shape[1] - signs @ signs.T) / (2 * bits.shape[1])


def _union_find(n: int, pairs) -> list[int]:
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in pairs:
        ri, rj = find(int(i)), find(int(j))
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)          # the root is the smallest index = lowest image number
    return [find(i) for i in range(n)]


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    usable: dict[str, tuple[Path, str, str]] = {}
    for folder in sorted(p for p in ctx.raw.iterdir() if p.is_dir() and not p.name.startswith("_")):
        label = ctx.map_value(folder.name)
        if label is None:
            continue
        for img in sorted(folder.glob("*.jpg")):
            rel = img.relative_to(ctx.raw).as_posix()
            split = ctx.official_split(rel)
            if not ctx.usable(split):
                continue
            usable[rel] = (img, split, label)
    rels = sorted(usable, key=lambda r: (int(Path(r).stem), r))
    hashes = _hashes({r: usable[r][0] for r in rels}, ctx.raw / "_derived" / "fundus_hashes.json")
    n = len(rels)
    ident = _distances([hashes[r]["long"] for r in rels]) <= float(a.get("identical_max_dist", 0.03))
    same = _distances([hashes[r]["vessel"] for r in rels]) <= float(a.get("same_eye_max_dist", 0.30))
    ident_root = _union_find(n, zip(*np.nonzero(np.triu(ident, 1))))
    eye_root = _union_find(n, zip(*np.nonzero(np.triu(ident | same, 1))))
    copies = defaultdict(list)
    for i, r in enumerate(ident_root):
        copies[r].append(i)
    drop: dict[int, str] = {}
    for members in copies.values():
        if len(members) < 2:
            continue
        if len({usable[rels[i]][2] for i in members}) > 1:
            drop.update({i: "skip:identical_copy_conflicting_grade" for i in members})
        else:
            drop.update({i: "skip:identical_copy" for i in members[1:]})
    eye_size = defaultdict(int)
    for r in eye_root:
        eye_size[r] += 1
    for i, rel in enumerate(rels):
        if i in drop:
            ctx.stats[drop[i]] += 1
            continue
        img, split, label = usable[rel]
        if eye_size[eye_root[i]] > 1:
            ctx.stats["same_eye_clustered_images"] += 1
        yield ctx.record(img, rel, split, labels=[label], size=hashes[rel]["size"], group_override=rels[eye_root[i]])
