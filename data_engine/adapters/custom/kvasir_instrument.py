"""Kvasir-Instrument adapter (registry entry kvasir_instrument, download_group kvasir_instrument).

Layout (verified 2026-10-11): <raw>/images/<id>.jpg and <raw>/masks/<id>.png hold all 590 frames (the OSF images.tar.gz
and masks.tar.gz, extracted by download.py). <raw>/kvasir-instrument/ holds the Simula zip: bboxes.json, train.txt
(472 ids) and test.txt (118 ids), plus the same two tarballs unextracted (byte sizes equal to the OSF ones; not read).
The OSF copies of the lists and of bboxes.json in _downloads/ are byte-identical to the zip's.

Splits: the lists hold bare ids (no extension), which core's split_from 'lists' cannot match, so the split is looked up
here by file stem BEFORE any file of the frame is opened. Test ids are skipped unread; an id in no list is 'unknown' and
skipped. bboxes.json covers both splits: it is parsed once and immediately reduced to the usable ids, so no test entry
is ever looked at.

Records (train only): mask = RGB PNG with values {0, 255}, thresholded at mask_threshold and written as a 0/1 PNG to
<raw>/_derived/masks_t<threshold>/<id>.png (mask_values {1: instrument}). Boxes come from bboxes.json (registry tasks): corner keys
xmin/ymin/xmax/ymax become x, y, w, h, clipped to the frame; count = number of boxes. On the train split the boxes match
the masks exactly: mask components per image equal the box count (452 x1, 16 x2, 3 x3, 1 x4) and the union of an
image's boxes has IoU >= 0.979 with the mask's extent.

Duplicates: 4 pairs of train ids are byte-identical images, annotated twice (mask IoU 0.93-0.98). Only the smallest id
of each md5 is kept (skip:duplicate_image), so one frame gives one record.

Groups: split.group_key is image. Near-duplicate frames are joined (union-find; the group is the smallest id): candidate
pairs are each frame's `match_k` nearest neighbours under two 1023-bit long DCT hashes (whole frame, and the central
half of the black-border-cropped frame), and a pair is linked when the high-pass normalised cross-correlation of one
frame's central half, searched over every offset in the other frame (`match_score`), reaches near_dup_min_ncc. Saturated
green (the ScopeGuide inset) and black pixels are zeroed first, so overlays and borders do not correlate. Measured
2026-10-11 on the train split: linked pairs score >= 0.98 (the 4 byte-identical pairs and a frame with its own crop),
unrelated pairs <= 0.46 (retroflex views sharing the scope's printed '20').

Holdout mirror: frames of this set were taken from HyperKvasir and Kvasir-SEG (registry notes), re-exported uncropped,
so copies differ in size by a few pixels of crop (and in the ScopeGuide inset, which HyperKvasir blacks out) and are
neither byte- nor hash-identical. For each entry in `holdout_mirror`, its records (served from its compact cache once
its raw files are released) are compared with the same candidate + correlation test (mirror_min_ncc). Measured
2026-10-11 against hyperkvasir and kvasir_seg: 23 matched pairs score 0.81-0.98 and every other candidate <= 0.36.
A matched frame takes the train/holdout side of its copy (a near-duplicate group takes the side its matched members
share; a group whose matches disagree is split into single frames, near_dup_group_split_by_mirror). Matches are kept by
mirror relpath in <raw>/_derived/holdout_mirror_map.json and reused while the frame list and the matched relpaths are
unchanged, so the sides keep following the mirrors without re-hashing them.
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
from scipy.ndimage import binary_dilation, gaussian_filter
from scipy.signal import fftconvolve

from data_engine.adapters.core import AdapterError, Context, clip_box, image_size
from data_engine.decontam.hashing import long_hash

MATCH_VERSION = 2
SCALE = 4                      # correlation runs on frames downsampled by this factor


def _atomic_write(dst: Path, write) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp{dst.suffix}")
    write(tmp)
    tmp.replace(dst)


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_ids(path: Path) -> set[str]:
    return {Path(t).stem for t in path.read_text().split()}


# ---- image matching ----------------------------------------------------------------------------------------------
def hash_variants(path: Path) -> np.ndarray:
    """2 x 1023 bool: long hash of the whole frame and of the central half of the black-border-cropped frame."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        g = np.asarray(im.convert("L"))
        ys, xs = np.nonzero(g > 30)
        crop = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)) if len(xs) else im
        w, h = crop.size
        centre = crop.crop((w // 4, h // 4, w - w // 4, h - h // 4))
        return np.stack([long_hash(im), long_hash(centre)])


def _hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    sa, sb = np.where(a, 1, -1).astype(np.float32), np.where(b, 1, -1).astype(np.float32)
    return (a.shape[1] - sa @ sb.T) / (2 * a.shape[1])


def candidates(qa: np.ndarray, ref: np.ndarray, k: int, same: bool = False) -> set[tuple[int, int]]:
    """(query index, reference index) pairs: each query's k nearest references under either hash variant."""
    out = set()
    for v in range(qa.shape[1]):
        d = _hamming(qa[:, v], ref[:, v])
        if same:
            np.fill_diagonal(d, 2.0)
        for i in range(len(qa)):
            out.update((i, int(j)) for j in np.argsort(d[i])[:k] if not (same and j == i))
    return out


def prep(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    """High-pass grey frame at 1/SCALE resolution with overlay-green and black pixels zeroed (optionally resized first)."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        if size and im.size != size:
            im = im.resize(size, Image.BILINEAR)
        w, h = im.size
        rgb = np.asarray(im.resize((max(8, w // SCALE), max(8, h // SCALE)), Image.BILINEAR), np.float32)
    g = rgb.mean(2)
    hp = g - gaussian_filter(g, 2.0)
    r, gr, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    hp[binary_dilation(((gr > r + 40) & (gr > b + 10)) | (g < 12), iterations=2)] = 0.0
    return hp


def _ncc_search(t: np.ndarray, b: np.ndarray, min_energy: float = 0.3) -> float:
    th, tw = t.shape
    if b.shape[0] < th or b.shape[1] < tw:
        return 0.0
    t = t - t.mean()
    tt = float((t * t).sum())
    if tt <= 0:
        return 0.0
    num = fftconvolve(b, t[::-1, ::-1], mode="valid")
    ones = np.ones_like(t)
    s1 = fftconvolve(b, ones, mode="valid")
    s2 = fftconvolve(b * b, ones, mode="valid")
    var = s2 - s1 * s1 / t.size
    ok = var >= min_energy * tt              # windows with little texture (masked overlays, borders) cannot match
    return float((num[ok] / np.sqrt(var[ok] * tt)).max()) if ok.any() else 0.0


def _central(a: np.ndarray) -> np.ndarray:
    h, w = a.shape
    return a[h // 4: h - h // 4, w // 4: w - w // 4]


def match_score(a: np.ndarray, b: np.ndarray) -> float:
    """Max NCC of either frame's central half searched over every offset in the other (crop/translation tolerant)."""
    return max(_ncc_search(_central(a), b), _ncc_search(_central(b), a))


def _ref_size(ours: tuple[int, int], theirs: tuple[int, int]) -> tuple[int, int] | None:
    """Resize target for a reference frame that may be stored at another scale (e.g. a compact-cache copy re-encoded
    smaller); only tried after the same-scale comparison failed, because crops alone can change the width by ~13%."""
    s = ours[0] / theirs[0]
    return (round(theirs[0] * s), round(theirs[1] * s)) if abs(s - 1) > 0.1 else None


# ---- groups --------------------------------------------------------------------------------------------------------
def near_dup_groups(ctx: Context, images: dict[str, Path], dups: dict[str, str]) -> dict[str, str]:
    """{stem: group}: union-find over verified near-duplicate pairs (and byte-identical copies); group = smallest stem."""
    a = ctx.args
    k, thr = int(a.get("match_k", 10)), float(a.get("near_dup_min_ncc", 0.6))
    stems = sorted(images)
    cache = ctx.raw / "_derived" / "near_dup_groups.json"
    params = {"version": MATCH_VERSION, "k": k, "min_ncc": thr, "scale": SCALE}
    links = None
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("images") == stems and c.get("params") == params:
            links = c["links"]
    if links is None:
        hv = np.stack([hash_variants(images[s]) for s in stems])
        pairs = {tuple(sorted(p)) for p in candidates(hv, hv, k, same=True)}
        hp = {}

        def get(i: int) -> np.ndarray:
            if i not in hp:
                hp[i] = prep(images[stems[i]])
            return hp[i]
        links = []
        for i, j in sorted(pairs):
            sc = match_score(get(i), get(j))
            if sc >= thr:
                links.append([stems[i], stems[j], round(sc, 4)])
        payload = {"params": params, "images": stems, "links": links}
        _atomic_write(cache, lambda p: p.write_text(json.dumps(payload, indent=0)))
    parent = {s: s for s in stems}

    def find(s: str) -> str:
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s
    for x, y, _ in links + [[d, keep, 1.0] for d, keep in dups.items() if d in parent and keep in parent]:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)
    return {s: find(s) for s in stems}


def mirror_sides(ctx: Context, images: dict[str, Path]) -> dict[str, str]:
    """{stem: 'train' | 'holdout'} copied from the matched records of the `holdout_mirror` entries ({} if none)."""
    a = ctx.args
    names = a.get("holdout_mirror") or []
    names = [names] if isinstance(names, str) else list(names)
    if not names:
        return {}
    from data_engine.adapters.core import iter_dataset      # local imports: only needed when a mirror is configured
    from data_engine.download import raw_dir
    from data_engine.guard import assert_not_quarantined
    from data_engine.registry.ledger import load_entries
    entries = load_entries()
    recs: dict[tuple[str, str], dict] = {}
    for name in names:
        entry = entries.get(name)
        if entry is None:
            raise AdapterError(f"{ctx.entry['id']}: holdout_mirror entry {name!r} is not in the registry")
        mraw = raw_dir(entry)
        assert_not_quarantined(mraw)
        for r in iter_dataset(entry, mraw, None, Counter()):
            recs[(name, r["relpath"])] = r
        if not any(key[0] == name for key in recs):
            raise AdapterError(f"{ctx.entry['id']}: holdout_mirror entry {name!r} yielded no records")
    k, thr = int(a.get("match_k", 10)), float(a.get("mirror_min_ncc", 0.6))
    stems = sorted(images)
    params = {"version": MATCH_VERSION, "k": k, "min_ncc": thr, "scale": SCALE, "mirrors": sorted(names)}
    cache = ctx.raw / "_derived" / "holdout_mirror_map.json"
    mapping = None
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("params") == params and c.get("images") == stems and \
                all((m[0], m[1]) in recs for ms in c["map"].values() for m in ms):
            mapping = c["map"]
    if mapping is None:
        keys = sorted(recs)

        def ref_file(r: dict) -> Path:
            src = r.get("image_source")
            return Path(src) if src and Path(src).exists() else Path(r["image"])
        ref_paths = [ref_file(recs[key]) for key in keys]
        rv = np.stack([hash_variants(p) for p in ref_paths])
        qv = np.stack([hash_variants(images[s]) for s in stems])
        qp, mapping = {}, defaultdict(list)
        for i, j in sorted(candidates(qv, rv, k)):
            if i not in qp:
                qp[i] = prep(images[stems[i]])
            sc = match_score(qp[i], prep(ref_paths[j]))         # same scale: copies are crops (up to ~13% narrower)
            size = _ref_size(image_size(images[stems[i]]), image_size(ref_paths[j])) if sc < thr else None
            if size:                                             # else maybe a copy stored smaller (compact re-encode)
                sc = max(sc, match_score(qp[i], prep(ref_paths[j], size)))
            if sc >= thr:
                mapping[stems[i]].append([keys[j][0], keys[j][1], round(sc, 4)])
        mapping = {s: sorted(v) for s, v in sorted(mapping.items())}
        payload = {"params": params, "images": stems, "map": mapping}
        _atomic_write(cache, lambda p: p.write_text(json.dumps(payload, indent=0)))
    out = {}
    for stem, ms in mapping.items():
        if stem not in images:
            continue
        sides = {recs[(m[0], m[1])]["split"] for m in ms}
        if len(sides) > 1:
            ctx.stats["holdout_mirror:copies_on_both_sides"] += 1
        out[stem] = sides.pop() if len(sides) == 1 else "train"
    return out


def resolve_sides(ctx: Context, groups: dict[str, str], mirror: dict[str, str]) -> dict[str, str]:
    """{stem: side}. A group takes the side its mirrored members share (core's hash of the group otherwise); a group
    whose mirrored members disagree is split into single frames (groups updated in place)."""
    members: dict[str, list[str]] = defaultdict(list)
    for stem, g in groups.items():
        members[g].append(stem)
    side: dict[str, str] = {}
    for g, stems in members.items():
        known = {mirror[s] for s in stems if s in mirror}
        if len(known) > 1:
            ctx.stats["near_dup_group_split_by_mirror"] += 1
            for s in stems:
                groups[s] = s
                side[s] = mirror.get(s) or ctx.assign(s)
        else:
            common = next(iter(known)) if known else ctx.assign(g)
            side.update({s: common for s in stems})
    return side


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    label = ctx.map_value(a.get("label", "instrument"))
    lists = {split: read_ids(ctx.raw / f) for split, f in a["split_lists"].items()}
    images_root = a.get("images_root", "images")
    usable: dict[str, tuple[Path, str, str]] = {}
    for img in sorted((ctx.raw / images_root).glob("*.jpg")):
        hits = [s for s, ids in lists.items() if img.stem in ids]
        split = hits[0] if len(hits) == 1 else ("test" if "test" in hits else "unknown")
        if not ctx.usable(split):                      # decided from the id lists before any file of the frame is read
            continue
        usable[img.stem] = (img, f"{images_root}/{img.name}", split)
    if not usable:
        raise AdapterError(f"{ctx.entry['id']}: no usable frames under {ctx.raw / images_root}")
    allboxes = json.loads((ctx.raw / a["boxes_json"]).read_text())
    boxes_json = {s: allboxes[s] for s in usable if s in allboxes}     # test entries are dropped unread
    del allboxes
    first: dict[str, str] = {}
    dups: dict[str, str] = {}
    for stem in sorted(usable):
        h = _md5(usable[stem][0])
        if h in first:
            dups[stem] = first[h]
        else:
            first[h] = stem
    groups = near_dup_groups(ctx, {s: v[0] for s, v in usable.items()}, dups)
    keep = {s: v[0] for s, v in usable.items() if s not in dups}
    mirror = mirror_sides(ctx, keep)
    if a.get("holdout_mirror"):
        ctx.stats["holdout_mirror:matched"] += len(mirror)
    kept_groups = {s: groups[s] for s in keep}
    side = resolve_sides(ctx, kept_groups, mirror)             # may split a group in kept_groups
    mroot = ctx.raw / a.get("masks_root", "masks")
    template = a.get("mask_name", "{stem}.png")
    threshold = int(a.get("mask_threshold", 128))
    derived = ctx.raw / "_derived" / f"masks_t{threshold}"          # keyed by the threshold: never reused stale
    for stem, (img, rel, split) in usable.items():
        if stem in dups:
            ctx.stats["skip:duplicate_image"] += 1
            continue
        msrc = mroot / template.format(stem=stem)
        if not msrc.exists():
            ctx.stats["skip:no_mask"] += 1
            continue
        w, h = image_size(img)
        dst = derived / f"{stem}.png"
        if dst.exists():
            with Image.open(dst) as m:
                lm = np.asarray(m)
        else:
            with Image.open(msrc) as m:
                lm = (np.asarray(m.convert("L")) >= threshold).astype(np.uint8)
            _atomic_write(dst, lambda p: Image.fromarray(lm).save(p, format="PNG"))
        if lm.shape != (h, w):
            ctx.stats["skip:mask_size_mismatch"] += 1
            continue
        if not lm.any():
            ctx.stats["skip:empty_mask"] += 1
            continue
        boxes = []
        for b in (boxes_json.get(stem) or {}).get("bbox", []):
            if ctx.map_value(b["label"]) != label:
                ctx.stats["box:other_label"] += 1
                continue
            box = clip_box([b["xmin"], b["ymin"], b["xmax"] - b["xmin"], b["ymax"] - b["ymin"]], w, h)
            if box[2] >= 1 and box[3] >= 1:
                boxes.append(box)
        if not boxes:
            ctx.stats["no_boxes"] += 1
        rec = ctx.record(img, rel, split, labels=[label], mask=str(dst), mask_values={"1": label}, mask_labels=[label],
                         boxes=boxes, box_labels=[label] * len(boxes), count=len(boxes) if boxes else None,
                         size=[w, h], group_override=kept_groups[stem])
        rec["split"] = side[stem]
        yield rec
