"""GCHTID / HMU-GC-HE-30K adapter (registry entry gchtid, download_group gchtid).

Layout (HMU-GC-HE-30K.zip, md5 as registered, extracted 2026-10-19): <raw>/all_image/<CLASS>/<CLASS>_<n>.png only.
There are 31,096 tiles, 3,887 per class with n = 1..3887 and no gaps. Every tile is a 224 x 224 8-bit RGBA PNG whose
alpha channel is 255 everywhere. The files hold only IHDR/IDAT/IEND chunks, so they carry no text metadata and no
source-slide name. There is no official split and no test material, so every tile is official 'train' (split_default).

Labels: the class folder, which is the registry native verbatim. The file-name prefix must equal the folder
(AdapterError otherwise), and each class must hold expected_per_class tiles numbered 1..N, because the slide groups
below depend on that numbering.

Exact copies: 932 groups of byte-identical tiles (md5; 2-13 copies, 2,118 files) all stay inside one class folder.
Only the lowest-numbered copy is emitted (skip:identical_copy, 1,186 files). A copy group that spanned classes would
be dropped whole (skip:identical_copy_conflicting_label); there is none.

Tiles without stained tissue: the release has no background class. Some ADI and MUC tiles show only empty glass
(grey streaks, lint, an air-bubble rim), and a few DEB, MUC and TUM tiles are covered by blue or teal marker ink. A
pixel counts as H&E-stained when its chroma (max - min over R, G, B) is at least stain_chroma and its green value does
not exceed its red value; both stains absorb green, while the inks are blue, teal or green. A tile with fewer than
min_stained_fraction such pixels is skipped (skip:no_stained_tissue). The test is label-independent; at 1% it drops
168 distinct tiles (ADI 139, MUC 21, DEB 6, TUM 2), among them a few very pale MUC fields (registry
adapter_args.stain_filter_review).

Slides (groups). File names carry no slide or patient id, but the numbering does. Measured on the extracted tiles
(registry adapter_args.slide_evidence):
  - each class is a run of 13-tile blocks, block b = (n - 1) // 13 (299 blocks per class). 931 of the 932 copy groups
    lie inside one block, against at most 746 for every other block size from 5 to 25 (471-598 for 10, 11, 12 and 14)
    and at most 774 for 13-tile blocks shifted by 1-12 numbers. In every class the stain distance between consecutive
    tiles is largest across block boundaries;
  - block b of ADI, DEB, MUC, MUS, NOR, STR and TUM is the same source: per-block stain statistics correlate across
    these classes at equal b (glass colour +0.35 to +0.80 over the 21 class pairs) and not at shifts of 1-3 blocks
    (-0.09 to +0.11). A piecewise-constant offset fit of each class against the others keeps offset 0 everywhere;
  - LYM skips three of those sources: block b maps to source b + offset, with offset 1 from block 82, 2 from block
    116 and 3 from block 186 (the same change points at every change penalty tried). Its last three blocks (296-298,
    LYM_3849-3887) have no source left; blocks 296 and 298 are as heterogeneous as random LYM tile sets, and
    LYM_3856 is a byte copy of LYM_2396 (block 184).
So the dataset is 299 sources x 8 classes x 13 tiles (31,096 = 299 x 104), and a source is taken to be one of the
paper's whole-slide images. The group of a tile is 'slide_<source index, 3 digits>'.
adapter_args.slide_offsets holds the LYM offsets (class -> [[first block, offset], ...]; offset 0 before the first
entry). Blocks within boundary_margin of an offset change are joined with both candidate slides (union-find; the
group is the smallest slide key of the component), which merges slides 81-83, 116-118 and 187-189. Tiles of
filler_blocks (LYM 296-298) have no known slide. They are grouped as '<CLASS>_filler' and always kept in training
(split forced to 'train'): as MSV items they would most likely share a slide with training tiles, since about 92% of
the slides are training. The remaining risk is the reverse and small: a few filler tiles may come from held-out
slides and train next to them.

Per-tile md5, size and stained fraction are cached in <raw>/_derived/tile_stats.json, keyed by relpath and file size.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, walk_images

STATS_VERSION = 2
TILE_RE = re.compile(r"^(?P<folder>[A-Z]+)/(?P<cls>[A-Z]+)_(?P<n>[1-9]\d*)\.png$")


def parse_tile(rel_in: str) -> tuple[str, int]:
    """'ADI/ADI_12.png' (relative to the root) -> ('ADI', 12). The file-name prefix must equal the class folder."""
    m = TILE_RE.match(rel_in)
    if not m or m.group("folder") != m.group("cls"):
        raise AdapterError(f"gchtid: unexpected tile path {rel_in!r} (expected <CLASS>/<CLASS>_<n>.png)")
    return m.group("cls"), int(m.group("n"))


def block_of(n: int, per_block: int) -> int:
    return (n - 1) // per_block


def offset_at(changes, block: int) -> int:
    """Slide offset of a block: the offset of the last [first block, offset] entry at or before it, else 0."""
    off = 0
    for first, o in sorted((int(f), int(o)) for f, o in changes or []):
        if block >= first:
            off = o
    return off


def slide_key(i: int) -> str:
    return f"slide_{i:03d}"


def slide_groups(n_blocks: dict[str, int], offsets: dict, fillers: dict, margin: int) -> dict[tuple[str, int], str]:
    """(class, block) -> group. Classes without an offset table are aligned (slide = block); the number of slides is
    their block count. Blocks within `margin` of an offset change are joined with both candidate slides."""
    aligned = {c: k for c, k in n_blocks.items() if not (offsets or {}).get(c)}
    if not aligned or len(set(aligned.values())) != 1:
        raise AdapterError(f"gchtid: classes without slide offsets must have one common block count, got {aligned}")
    n_slides = next(iter(aligned.values()))
    parent = list(range(n_slides))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)            # root = smallest slide index

    slide: dict[tuple[str, int], int | None] = {}
    for c, k in n_blocks.items():
        skip = {int(b) for b in (fillers or {}).get(c, [])}
        changes = sorted((int(f), int(o)) for f, o in (offsets or {}).get(c, []))
        for b in range(k):
            if b in skip:
                slide[(c, b)] = None
                continue
            s = b + offset_at(changes, b)
            if not 0 <= s < n_slides:
                raise AdapterError(f"gchtid: {c} block {b} maps to slide {s} outside 0..{n_slides - 1}; "
                                   "list it in filler_blocks or fix slide_offsets")
            slide[(c, b)] = s
        prev = 0
        for first, new in changes:
            for b in range(first - margin, first + margin):
                if b in skip or not 0 <= b < k:
                    continue
                pair = (b + prev, b + new)
                if all(0 <= s < n_slides for s in pair):
                    union(*pair)
            prev = new
    return {key: (f"{key[0]}_filler" if s is None else slide_key(find(s))) for key, s in slide.items()}


def stained_fraction(img: Image.Image, chroma_min: int) -> float:
    """Fraction of H&E-stained pixels: chroma (max - min over R, G, B) >= chroma_min and green <= red (marker inks
    are blue, teal or green; glass is grey)."""
    a = np.asarray(img.convert("RGB"), dtype=np.int16)
    return float((((a.max(axis=2) - a.min(axis=2)) >= chroma_min) & (a[..., 1] <= a[..., 0])).mean())


def tile_stats(raw: Path, rels: list[str], chroma_min: int) -> dict[str, dict]:
    """{relpath: {bytes, md5, size, stained}}, cached in <raw>/_derived/tile_stats.json by relpath and file size."""
    cache = raw / "_derived" / "tile_stats.json"
    saved = {}
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("version") == STATS_VERSION and c.get("chroma_min") == chroma_min:
            saved = c.get("tiles") or {}
    out, changed = {}, False
    for rel in rels:
        path = raw / rel
        nbytes = path.stat().st_size
        s = saved.get(rel)
        if s and s.get("bytes") == nbytes:
            out[rel] = s
            continue
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            out[rel] = {"bytes": nbytes, "md5": hashlib.md5(data).hexdigest(), "size": list(im.size),
                        "stained": round(stained_fraction(im, chroma_min), 6)}
        changed = True
    if changed or set(saved) != set(out):
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"version": STATS_VERSION, "chroma_min": chroma_min, "tiles": out}))
        tmp.replace(cache)
    return out


def select_copies(tiles: list[tuple[str, str, int]], md5: dict[str, str]) -> dict[str, str]:
    """{relpath: skip reason} for byte-identical copies: all but the lowest-numbered copy of a group inside one class;
    every member of a group that spans classes. `tiles` = [(relpath, class, number)]."""
    groups: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    for rel, c, n in tiles:
        groups[md5[rel]].append((c, n, rel))
    drop = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        members.sort()
        if len({c for c, _, _ in members}) > 1:
            drop.update({rel: "skip:identical_copy_conflicting_label" for _, _, rel in members})
        else:
            drop.update({rel: "skip:identical_copy" for _, _, rel in members[1:]})
    return drop


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    prefix = a.get("root", "all_image")
    root = ctx.raw / prefix
    if not root.is_dir():
        raise AdapterError(f"gchtid: missing {root}")
    per_block = int(a.get("tiles_per_block", 13))
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    tiles: list[tuple[str, str, int]] = []
    official: dict[str, str] = {}
    for rel_in in walk_images(root):
        c, n = parse_tile(rel_in)
        if c not in natives:
            raise AdapterError(f"gchtid: class folder {c!r} is not a registry native")
        rel = f"{prefix}/{rel_in}"
        split = ctx.official_split(rel)
        if not ctx.usable(split):                       # decided from the path before the tile is read
            continue
        tiles.append((rel, c, n))
        official[rel] = split
    numbers: dict[str, list[int]] = defaultdict(list)
    for _, c, n in tiles:
        numbers[c].append(n)
    expected = a.get("expected_per_class")
    for c in sorted(natives):
        ns = sorted(numbers.get(c, []))
        if ns != list(range(1, len(ns) + 1)) or (expected is not None and len(ns) != int(expected)):
            raise AdapterError(f"gchtid: class {c} holds {len(ns)} tiles numbered {ns[:1]}..{ns[-1:]}, expected "
                               f"1..{expected} without gaps (the slide groups depend on this numbering)")
    n_blocks = {c: -(-len(ns) // per_block) for c, ns in numbers.items()}
    groups = slide_groups(n_blocks, a.get("slide_offsets") or {}, a.get("filler_blocks") or {},
                          int(a.get("boundary_margin", 1)))
    chroma_min = int(a.get("stain_chroma", 15))
    stats = tile_stats(ctx.raw, [rel for rel, _, _ in tiles], chroma_min)
    drop = select_copies(tiles, {rel: stats[rel]["md5"] for rel, _, _ in tiles})
    min_stained = float(a.get("min_stained_fraction", 0.0))
    for rel, c, n in sorted(tiles, key=lambda t: (t[1], t[2])):
        if rel in drop:
            ctx.stats[drop[rel]] += 1
            continue
        s = stats[rel]
        if s["stained"] < min_stained:
            ctx.stats["skip:no_stained_tissue"] += 1
            continue
        g = groups[(c, block_of(n, per_block))]
        rec = ctx.record(ctx.raw / rel, rel, official[rel], labels=[c], size=s["size"], group_override=g)
        if g.endswith("_filler"):
            ctx.stats["filler_tiles_kept_in_train"] += 1
            rec["split"] = "train"
        yield rec
