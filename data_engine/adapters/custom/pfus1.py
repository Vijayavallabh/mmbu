"""PFUS1 pelvic floor ultrasound adapter (registry pfus1_pelvic_floor; download_group pfus1).

Layout (Zenodo 10800787 pfus1.zip, members reviewed 2026-12-01, fetch_config pfus1.extract): <raw>/data/readme.txt and
<raw>/data/P<nnn>/frame_<nnn>.png + frame_<nnn>.json for 110 folders P000-P109, 46-229 frames each, numbered from
frame_000 without gaps. A PNG is one RGB frame cropped to the ultrasound cone (about 1,000 x 690 px; the crop, and so the
size, changes from frame to frame). Its JSON is a list of eight {'label', 'pol'} polygons in that frame's pixel
coordinates (float vertices), labels 'Pubis', 'Urethra', 'Bladder', 'Uterus', 'Vagina', 'Anus', 'Rectum', 'Levator ani
muscle' (the release's spelling; any other label, a missing structure or a changed vertex count along a folder raises).

Hand-drawn polygons. The data article (doi:10.1016/j.dib.2025.112346, Methods) says the sonographer labelled a set of
frames per video in CVAT and 'for the remaining frames, labels were computed using linear interpolation between two
labeled frames'. Only hand-drawn polygons are used. They are found from the polygons alone: every structure keeps its
vertex count through a folder, and between two drawn frames each vertex moves linearly in the uncropped video frame,
while the stored coordinates also carry that frame's integer crop offset, a translation shared by every vertex. So at
an interpolated frame f the second difference Q(f+1) - 2 Q(f) + Q(f-1) of a structure's stored vertices is one integer
vector for all its vertices, the same for every interpolated structure of the frame (minus the crop offset's second
difference). A structure is hand-drawn at f (0 < f < N - 1) when its vertices do not share one integer second
difference (tolerance adapter_args.key_tol) or share one that differs from the frame's most common one; frame 0 starts
every CVAT track (a keyframe); at the last frame a structure is hand-drawn only when it still moves there, i.e. its
first difference is not one integer vector shared by all its vertices (what the crop offset alone gives): after its
last keyframe CVAT keeps a shape still, so a shape still moving at the end ends on a keyframe. A frame where no
structure is interpolated counts all eight as drawn. On the release (2026-12-01, the 104 folders used): 1,056 frames
hold at least one hand-drawn structure (2-47 per folder), 113 hold all eight (every first frame, 8 frames within a
video and one last frame); interpolated second differences are integer to within 1e-9 and no deviation falls between
1e-9 and 1e-3 px, so key_tol 1e-3 separates the two.

Records: one per frame with a hand-drawn structure, outlining ONLY the structures drawn on that frame (an interpolated
polygon is never a label). The polygons are rasterised (PIL, outline included, as the authors' cv2.fillPoly) into one
8-bit label map per record, values 1-8 in the registry's label order, larger structures first so that a smaller one
keeps its full shape where two outlines overlap (overlaps are under 0.5 % of a structure's pixels; counted as
overlap_px), written once to <raw>/_derived/masks/P<nnn>/frame_<nnn>.png. A structure rasterised to fewer than
adapter_args.min_area pixels inside the frame is left out (counted). Box: one per structure, around its pixels in the
label map (each structure is one polygon).

Duplicate folders (adapter_args.duplicate_folders, checked 2026-12-01): six folders repeat another folder's video
byte for byte (every PNG identical, same frame numbers): P011 = P003, P022 = P013, P024 = P023, P061 = P057, P090 = P087,
P104 = P010. P024's JSON equals P023's; the other five carry a second, independent annotation of the same frames
(different vertex counts and keyframes). The duplicate is skipped and only the first folder's annotation is used: its
frames are compared with the kept folder's byte for byte first (AdapterError on any difference).

Groups (adapter_args.patient_groups): the release has no patient id and the data article counts 101 patients against
110 folders. The near-duplicate check of 2026-12-01 (1023-bit long DCT hash of every frame, closest frame pair per folder
pair) links 14 folder sets at a distance of at most 0.219 (the duplicates at 0), with the next closest folder pair at
0.305; the linked folders show the same anatomy (checked by eye), so each set is treated as one patient. The group is
'patient_<first folder of the set>', or 'patient_<folder>'; core's holdout hash (keyed by the download group) keeps a set
on one side.
"""
from __future__ import annotations

import filecmp
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

FOLDER_RE = re.compile(r"^P\d{3}$")
FRAME_RE = re.compile(r"^frame_(\d{3})\.png$")
DEFAULT_KEY_TOL = 1e-3


def _save_png(arr: np.ndarray, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, dst)


def read_folder(folder: Path, labels: list[str]) -> tuple[list[Path], dict[str, np.ndarray]]:
    """(frame PNGs in order, {label: F x V x 2 stored vertices}). Raises unless every frame holds each label once with a
    constant vertex count through the folder."""
    pngs = sorted(folder.glob("frame_*.png"))
    for i, p in enumerate(pngs):
        if p.name != f"frame_{i:03d}.png":
            raise AdapterError(f"pfus1: {folder.name}: frames not numbered 000..{len(pngs) - 1:03d} ({p.name})")
    polys: dict[str, list[np.ndarray]] = {lab: [] for lab in labels}
    for p in pngs:
        items = json.loads(p.with_suffix(".json").read_text())
        got = Counter(x["label"] for x in items)
        if got != Counter(labels):
            raise AdapterError(f"pfus1: {folder.name}/{p.stem}.json labels {dict(got)} differ from {labels}")
        for x in items:
            polys[x["label"]].append(np.asarray(x["pol"], dtype=np.float64))
    arr = {}
    for lab, seq in polys.items():
        if len({s.shape for s in seq}) != 1 or seq[0].ndim != 2 or seq[0].shape[1] != 2:
            raise AdapterError(f"pfus1: {folder.name}: '{lab}' changes its vertex count along the folder")
        arr[lab] = np.stack(seq)
    return pngs, arr


def hand_drawn(arr: dict[str, np.ndarray], tol: float = DEFAULT_KEY_TOL) -> dict[str, list[int]]:
    """{label: sorted frame indices where that structure's polygon was drawn by hand} (module docstring)."""
    labs = sorted(arr)
    n = next(iter(arr.values())).shape[0]
    key = {k: {0} for k in labs}
    d2 = {k: arr[k][2:] - 2 * arr[k][1:-1] + arr[k][:-2] for k in labs}
    for i in range(max(0, n - 2)):
        rigid = {}
        for k in labs:
            v = d2[k][i]
            c = np.round(v[0])
            if np.abs(v - c).max() <= tol:
                rigid[k] = (int(c[0]), int(c[1]))
        common = Counter(rigid.values()).most_common(1)[0][0] if rigid else None
        for k in labs:
            if rigid.get(k) is None or rigid[k] != common:
                key[k].add(i + 1)
    if n >= 2:
        for k in labs:
            if n - 1 in key[k]:
                continue
            d1 = arr[k][n - 1] - arr[k][n - 2]
            if np.abs(d1 - np.round(d1[0])).max() > tol:
                key[k].add(n - 1)
    return {k: sorted(v) for k, v in key.items()}


def _polygon_mask(pol: np.ndarray, w: int, h: int) -> np.ndarray:
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).polygon([(float(x), float(y)) for x, y in pol], fill=1, outline=1)
    return np.asarray(im, dtype=bool)


def _area(pol: np.ndarray) -> float:
    x, y = pol[:, 0], pol[:, 1]
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2.0


def _bbox(m: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]


def _groups(a: dict, folders: list[str]) -> dict[str, str]:
    out = {f: f"patient_{f}" for f in folders}
    seen: set[str] = set()
    for members in a.get("patient_groups") or []:
        members = sorted(members)
        if set(members) & seen:
            raise AdapterError(f"pfus1: folder in two patient_groups: {sorted(set(members) & seen)}")
        seen |= set(members)
        for f in members:
            out[f] = f"patient_{members[0]}"
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    values = {i + 1: n for i, n in enumerate(natives)}
    tol = float(a.get("key_tol", DEFAULT_KEY_TOL))
    min_area = int(a.get("min_area", 64))
    data = ctx.raw / str(a.get("data_dir", "data"))
    assert_not_quarantined(data)
    if not data.is_dir():
        raise AdapterError(f"pfus1: {data} missing (extract pfus1.zip first)")
    folders = sorted(p.name for p in data.iterdir() if p.is_dir())
    bad = [f for f in folders if not FOLDER_RE.match(f)]
    if bad:
        raise AdapterError(f"pfus1: unexpected folders {bad[:5]}")
    want = a.get("expected_folders")
    if want is not None and len(folders) != int(want):
        raise AdapterError(f"pfus1: {len(folders)} folders, expected {want}")
    dups = dict(a.get("duplicate_folders") or {})
    for d, kept in dups.items():
        if d not in folders or kept not in folders or kept in dups:
            raise AdapterError(f"pfus1: duplicate_folders {d} -> {kept} names a missing or dropped folder")
    groups = _groups(a, folders)
    split = ctx.official_split("")                     # no official split: 'train' for every frame (split_default)
    if not ctx.usable(split):
        return
    out = ctx.raw / "_derived" / "masks"
    for folder in folders:
        if folder in dups:                              # a byte-identical copy of another folder's video
            a_pngs = sorted((data / folder).glob("frame_*.png"))
            b_pngs = sorted((data / dups[folder]).glob("frame_*.png"))
            if [p.name for p in a_pngs] != [p.name for p in b_pngs] or \
                    not all(filecmp.cmp(x, y, shallow=False) for x, y in zip(a_pngs, b_pngs)):
                raise AdapterError(f"pfus1: {folder} is listed as a copy of {dups[folder]} but its frames differ")
            ctx.stats["skip:duplicate_folder"] += 1
            ctx.stats["skip:duplicate_folder_frames"] += len(a_pngs)
            continue
        pngs, arr = read_folder(data / folder, natives)
        key = hand_drawn(arr, tol)
        ctx.stats["folders"] += 1
        ctx.stats["frames_in_folders"] += len(pngs)
        frames = sorted(set().union(*map(set, key.values())))
        for f in frames:
            drawn = [lab for lab in natives if f in key[lab]]
            img_path = pngs[f]
            with Image.open(img_path) as im:
                w, h = im.size
            order = sorted(drawn, key=lambda lab: (-_area(arr[lab][f]), natives.index(lab)))   # larger first
            lm = np.zeros((h, w), np.uint8)
            claimed = np.zeros((h, w), np.int32)
            for lab in order:
                m = _polygon_mask(arr[lab][f], w, h)
                claimed += m
                lm[m] = natives.index(lab) + 1
            ctx.stats["overlap_px"] += int((claimed > 1).sum())
            present, boxes, box_labels = [], [], []
            for lab in natives:
                if lab not in drawn:
                    continue
                v = natives.index(lab) + 1
                m = lm == v
                if int(m.sum()) < min_area:
                    lm[m] = 0
                    ctx.stats[f"structure_below_min_area:{lab}"] += 1
                    continue
                present.append(v)
                boxes.append(_bbox(m))
                box_labels.append(lab)
            if not present:
                ctx.stats["skip:no_structure_left"] += 1
                continue
            mpath = out / folder / f"{img_path.stem}.png"
            if not mpath.exists():
                _save_png(lm, mpath)
            labels = sorted(values[v] for v in present)            # mask_labels sorted (compact stores them so)
            ctx.stats["frames_with_hand_drawn"] += 1
            ctx.stats[f"hand_drawn_structures:{len(labels)}"] += 1
            ctx.stats.update(f"hand_drawn:{lab}" for lab in labels)
            yield ctx.record(img_path, img_path.relative_to(ctx.raw).as_posix(), split,
                             group_override=groups[folder], labels=labels, mask=str(mpath),
                             mask_values={str(v): values[v] for v in present}, mask_labels=labels,
                             boxes=boxes, box_labels=box_labels, count=None, size=[int(w), int(h)],
                             folder=folder, frame_index=int(f), frames_in_folder=len(pngs))
