"""FASSD adapter (registry entry fassd_fetal_abdomen; download_group fassd).

Layout (verified 2026-11-27 on the Mendeley zip, bytes and sha256 as registered; member list reviewed before extraction,
fetch_config fassd.extract), below <raw>/:
  IMAGES/P<s>_IMG<k>.png        1,588 ultrasound images, 1024 x 768: 1,507 RGB (grey scan with coloured scanner text)
                                and 81 L; s = '0' + subject number (P01-P0169: 169 subjects, 3-17 images each)
  ARRAY_FORMAT/P<s>_IMG<k>.npy  one per image: a 0-d object array holding {'image': the PNG's pixels (RGB in reversed
                                channel order, or grey), 'structures': {'artery', 'liver', 'stomach', 'vein': HxW uint8
                                0/1 masks}}
  _downloads/                   the kept archive and its member list (manual-group rule)
No other entry may be on disk; a name outside the patterns or an image without its .npy (or the reverse) raises. The
record defines no split: every image is official 'train', decided before any file is opened.

Annotations are never unpickled in this process: data_engine/adapters/custom/fassd_npy.py runs as a separate python -I
process (restricted unpickler, numpy array globals only), checks every dictionary (keys, dtypes, 0/1 masks of the image's
size, embedded image equal to the PNG) and writes plain masks to <raw>/_derived/npz_v<CONVERTER_VERSION>/<stem>.npz;
this adapter reads only those, with numpy.load(allow_pickle=False). Files already converted from an unchanged .npy (size,
mtime) are reused.

Masks (measured on all 1,588): the structure keys are exactly artery, liver, stomach and vein in every file; empty masks:
stomach 70, artery 16, vein 6, liver 1. 8-connected components under min_area (16) px are erased (one 1-px vein speck);
the vein has a second real part in 121 of the 1,588 files (72-3,237 px; a third in one) and the stomach in one, kept.
Structures overlap at their borders (liver & vein in 568 images, a median 2.2% of the vein; stomach & vein 3, artery &
stomach 2, liver & stomach 1, artery & liver 1): the label map (uint8, value = 1 + position in label_values) gives a pixel
the first structure of mask_priority (artery, vein, stomach, liver), so a vessel on the liver border stays a vessel; it is
written once to <raw>/_derived/labelmaps_<tag>/<stem>.png. Boxes are the components of each structure's own mask (not the
priority-cut map) with at least min_area px, largest first.

Duplicates (md5 of the PNGs): 25 byte-identical pairs, 13 across subjects (P019 = P0119: 4 images, P058 = P0128: 5,
P031 = P033: 4) and 12 within a subject. A pair yields one record, the first in (subject number, image number) order,
when every structure's masks agree (IoU >= dup_min_iou, 0.5, or both empty; measured 0.56-1.0); P058_IMG5 / P0128_IMG5
disagree (artery and stomach IoU 0), so neither yields a record (skip:duplicate_conflict).

Groups: the subject token 'P<s>' of the file name, merged (union-find) over subjects sharing a byte-identical image and
named by its tokens in subject-number order joined by '+' ('P019+P0119', 'P031+P033', 'P058+P0128'): 166 groups. No
other pair of subjects shares a copy: the closest different-subject pairs (1023-bit long hash 0.19-0.23) are the same
scanner layout with other anatomy (inspected). Core's holdout hash is keyed by the download group 'fassd'.

Records: one per unique image with at least one structure (1,562): mask + mask_values (present structures) +
mask_labels; boxes + box_labels; labels = mask_labels; size [w, h]; count = number of boxes; subject and image number.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.fassd_npy import CONVERTER_VERSION
from data_engine.adapters.masks import EIGHT, components
from data_engine.guard import assert_not_quarantined

IMAGES, ARRAYS = "IMAGES", "ARRAY_FORMAT"
ALLOWED_TOP = {IMAGES, ARRAYS, "_downloads", "_derived", "download_log.jsonl"}
NAME = re.compile(r"^P(?P<s>0[1-9]\d*)_IMG(?P<k>[1-9]\d*)\.(?P<ext>png|npy)$")
CONVERTER = Path(__file__).with_name("fassd_npy.py")


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write(dst: Path, write) -> None:
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp{dst.suffix}")
    write(tmp)
    tmp.replace(dst)


def list_pairs(raw: Path) -> list[tuple[str, str, int, int]]:
    """[(stem, subject token, subject number, image number)] in (subject, image) order. Layout drift raises."""
    extra = sorted(p.name for p in raw.iterdir() if p.name not in ALLOWED_TOP)
    if extra:
        raise AdapterError(f"fassd: unexpected entries in {raw}: {extra[:5]}")
    found = {}
    for sub, ext in ((IMAGES, "png"), (ARRAYS, "npy")):
        names = {}
        for p in (raw / sub).iterdir():
            m = NAME.match(p.name)
            if not m or m["ext"] != ext or not p.is_file():
                raise AdapterError(f"fassd: unexpected entry {p}")
            names[p.stem] = m
        found[sub] = names
    if set(found[IMAGES]) != set(found[ARRAYS]):
        raise AdapterError(f"fassd: images without annotations {sorted(set(found[IMAGES]) - set(found[ARRAYS]))[:5]}, "
                           f"annotations without images {sorted(set(found[ARRAYS]) - set(found[IMAGES]))[:5]}")
    tokens = defaultdict(set)
    for m in found[IMAGES].values():
        tokens[int(m["s"])].add(m["s"])
    clash = {k: sorted(v) for k, v in tokens.items() if len(v) > 1}
    if clash:
        raise AdapterError(f"fassd: one subject number under several tokens: {clash}")
    out = [(stem, f"P{m['s']}", int(m["s"]), int(m["k"])) for stem, m in found[IMAGES].items()]
    return sorted(out, key=lambda t: (t[2], t[3]))


def convert_annotations(raw: Path, stems: list[str], out: Path, run=subprocess.run) -> dict:
    """The converter manifest ({stem: {...}}) for `stems`, converting in a separate python -I process every stem whose
    .npz is missing or whose .npy changed (size, mtime) since its conversion."""
    mf = out / "manifest.json"
    manifest = json.loads(mf.read_text()) if mf.exists() else {}
    have = manifest.get("stems", {}) if manifest.get("converter_version") == CONVERTER_VERSION else {}
    todo = []
    for s in stems:
        st = (raw / ARRAYS / f"{s}.npy").stat()
        m = have.get(s)
        if not m or m.get("npy_bytes") != st.st_size or m.get("npy_mtime_ns") != st.st_mtime_ns or \
                not (out / f"{s}.npz").exists():
            todo.append(s)
    if todo:
        out.mkdir(parents=True, exist_ok=True)
        r = run([sys.executable, "-I", str(CONVERTER), str(raw / ARRAYS), str(raw / IMAGES), str(out), *todo],
                cwd=str(out), capture_output=True, text=True, env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")})
        if r.returncode != 0:
            raise AdapterError(f"fassd: annotation converter failed ({r.returncode}): {(r.stderr or r.stdout)[-500:]}")
        manifest = json.loads(mf.read_text())
    missing = [s for s in stems if s not in manifest.get("stems", {})]
    if missing:
        raise AdapterError(f"fassd: the converter did not convert {missing[:5]}")
    return manifest["stems"]


def load_masks(path: Path, names: list[str], min_area: int) -> tuple[dict[str, np.ndarray], int]:
    """{structure: bool mask} from one converted .npz (plain arrays only), with 8-connected components under min_area
    erased, and the number erased. Keys other than `names` raise."""
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(names):
            raise AdapterError(f"fassd: {path.name} holds structures {sorted(z.files)}, expected {sorted(names)}")
        masks = {k: z[k].astype(bool) for k in names}
    erased = 0
    for k, m in masks.items():
        lab, n = ndimage.label(m, structure=EIGHT)
        if not n:
            continue
        areas = np.bincount(lab.ravel())
        small = np.nonzero(areas < min_area)[0]
        small = small[small > 0]
        if len(small):
            m[np.isin(lab, small)] = False
            erased += len(small)
    return masks, erased


def merge_subjects(copy_sets: list[list[tuple[int, str]]], subjects: dict[int, str]) -> dict[int, str]:
    """{subject number: group}: union-find over the subjects of each set of byte-identical images; a group is named by
    its tokens in number order joined by '+'."""
    parent = {s: s for s in subjects}

    def find(s: int) -> int:
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    for cs in copy_sets:
        for s, _ in cs[1:]:
            ra, rb = find(cs[0][0]), find(s)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    members: dict[int, list[int]] = defaultdict(list)
    for s in parent:
        members[find(s)].append(s)
    return {s: "+".join(subjects[x] for x in sorted(members[find(s)])) for s in parent}


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.count_nonzero(a | b))
    return int(np.count_nonzero(a & b)) / union if union else 1.0


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # no official split: every image is official train, decided before any read
        return
    names = list(a["label_values"])          # dictionary key -> native, in label-map value order
    natives = {str(k): v for k, v in a["label_values"].items()}
    priority = list(a["mask_priority"])
    if sorted(priority) != sorted(names):
        raise AdapterError("fassd: mask_priority must order exactly the label_values keys")
    min_area, dup_iou = int(a["min_area"]), float(a.get("dup_min_iou", 0.5))
    pairs = list_pairs(ctx.raw)
    subjects = {n: tok for _, tok, n, _ in pairs}
    found = {"images": len(pairs), "subjects": len(subjects)}
    for key, n in (a.get("expected_counts") or {}).items():
        if key not in found or found[key] != int(n):
            raise AdapterError(f"fassd: {found.get(key)} {key}, expected_counts says {n}")
    npz_dir = ctx.raw / "_derived" / f"npz_v{CONVERTER_VERSION}"
    manifest = convert_annotations(ctx.raw, [p[0] for p in pairs], npz_dir)
    for stem, *_ in pairs:
        m = manifest[stem]
        if sorted(m["structures"]) != sorted(names):
            raise AdapterError(f"fassd: {stem} annotates {m['structures']}, expected {sorted(names)}")
        ctx.stats[f"image_order:{m['image_order']}"] += 1

    copies: dict[str, list[int]] = defaultdict(list)
    for i, (stem, *_rest) in enumerate(pairs):
        copies[_md5(ctx.raw / IMAGES / f"{stem}.png")].append(i)
    sets = [idx for idx in copies.values() if len(idx) > 1]
    group_of = merge_subjects([[(pairs[i][2], pairs[i][1]) for i in idx] for idx in sets], subjects)
    ctx.stats["groups"] += len(set(group_of.values()))
    ctx.stats["merged_groups"] += sum("+" in g for g in set(group_of.values()))

    def masks_of(i: int) -> tuple[dict[str, np.ndarray], int]:
        return load_masks(npz_dir / f"{pairs[i][0]}.npz", names, min_area)

    drop: set[int] = set()
    for idx in sets:
        ctx.stats["duplicate_sets"] += 1
        ms = [masks_of(i)[0] for i in idx]
        if all(_iou(ms[0][k], other[k]) >= dup_iou for other in ms[1:] for k in names):
            drop.update(idx[1:])
            ctx.stats["skip:duplicate_image"] += len(idx) - 1
        else:
            drop.update(idx)
            ctx.stats["skip:duplicate_conflict"] += len(idx)

    settings = {"names": names, "priority": priority, "min_area": min_area, "converter": CONVERTER_VERSION}
    tag = hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:10]
    derived = ctx.raw / "_derived" / f"labelmaps_{tag}"
    derived.mkdir(parents=True, exist_ok=True)
    value = {k: i + 1 for i, k in enumerate(names)}
    for i, (stem, tok, subj, k) in enumerate(pairs):
        if i in drop:
            continue
        masks, erased = masks_of(i)
        ctx.stats["erased_components"] += erased
        present = [n for n in names if masks[n].any()]
        if not present:
            ctx.stats["skip:no_structure"] += 1
            continue
        img = ctx.raw / IMAGES / f"{stem}.png"
        with Image.open(img) as im:
            w, h = im.size
        if masks[names[0]].shape != (h, w):
            raise AdapterError(f"fassd: {stem} masks are {masks[names[0]].shape}, the image {w} x {h}")
        dst = derived / f"{stem}.png"
        if not dst.exists():
            lm = np.zeros((h, w), np.uint8)
            for n in reversed(priority):         # the first structure of mask_priority is painted last and wins
                lm[masks[n]] = value[n]
            _atomic_write(dst, lambda p: Image.fromarray(lm).save(p, format="PNG"))
            ctx.stats["overlap_px"] += int(sum(masks[n].sum() for n in names) - (lm > 0).sum())
        lm = np.asarray(Image.open(dst))
        shown = [n for n in present if (lm == value[n]).any()]   # a structure fully covered by a higher one is not shown
        boxes, box_labels = [], []
        for n in present:
            for b in components(masks[n].astype(np.uint8), 1, min_area):
                boxes.append([float(t) for t in b])
                box_labels.append(natives[n])
        labs = sorted(natives[n] for n in present)
        for n in present:
            ctx.stats[f"images_with:{natives[n]}"] += 1
        if len(shown) < len(present):
            ctx.stats["structure_hidden_by_priority"] += 1
        yield ctx.record(img, f"{IMAGES}/{stem}.png", "train", labels=labs, mask=str(dst),
                         mask_values={str(value[n]): natives[n] for n in shown},
                         mask_labels=sorted(natives[n] for n in shown), boxes=boxes, box_labels=box_labels,
                         count=len(boxes), size=[w, h], group_override=group_of[subj], subject=subj, image_number=k)
