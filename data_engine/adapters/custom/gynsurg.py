"""GynSurg segmentation adapter (registry gynsurg_anatomy and gynsurg_instruments; download_group gynsurg).

Layout (verified 2026-11-30 on the three archives of http://ftp.itec.aau.at/datasets/GynSurge/Semantic_Segmentation_Dataset/,
members review in fetch_config gynsurg.extract): every annotation set is a pair of trees below <raw>/<archive root>/,
  <img>/<VIDEO>_<NN>/<k>.mp4_/<k>_<frame:6>_<hh-mm-ss>.png        RGB 720 x 480 frames (the page says 750 x 480)
  <img>_mask/<VIDEO>_<NN>/<k>.mp4_/<k>_<frame:6>_<hh-mm-ss>_mask.png   8-bit grey label maps, same size
with <k>.mp4_ the recording file of the operation and <frame>/<hh-mm-ss> the frame's position in it:
  GynSurg_Anatomy_Dataset/{ganseg,ganseg_mask}/GANSEG_01-05          725 frames  85 uterus, 170 tube, 255 ovary
  GynSurg_Instrument_Dataset/{insseg,insseg_mask}/INSSEG_01-10      4,992 frames  7 merged instrument classes
  GynSurg_Auxiliary_Tool_Dataset/{tool,tool_mask}/INSSEG_01-10      1,579 frames  60/120/190/255 auxiliary tools
The masks are those of the repository's json_to_mask_*.py (github.com/Sahar-Nasiri/GynSurg @ 4226b2c7): one grey value per
merged class, a frame written only when it holds at least one annotation of the set's classes, so no mask is empty. The
released auxiliary-tool masks use 60 / 120 / 190 / 255, not the script's 60 / 85 / 170 / 255; the order is the script's
(morcellator, thread, trocar-sleeve, cannula), checked by eye on overlays of every value (registry adapter_args notes).
Any pixel value outside a set's map, an image without its mask, a size mismatch or a frame count other than
adapter_args.expected raises (AdapterError), so a changed release cannot pass silently.

Frames and videos: GANSEG_NN and INSSEG_NN are the same operation for NN = 01-05 (609 anatomy frames are byte-identical
to instrument frames, 97 to auxiliary-tool frames, always under the same video number, part and name; registry
split.notes). The group is therefore the video number ('video_NN'), the same string in both entries, so core's holdout
hash (keyed by the download group 'gynsurg') puts a shared frame on the same side in both. No official split exists (the
paper's four folds come from an unseeded random.shuffle); every frame is official 'train', decided before any file is
opened.

Sets of one entry (adapter_args.sets, in order) are merged per frame (key: video number, part, file name): the
instrument and auxiliary-tool archives share 1,115 byte-identical frames, and one record per frame carries the union
of both label sets (two records with half the labels each would give mask-grounded rows an incomplete label set). The
image of a merged frame is checked byte-identical across its sets (else AdapterError). Where two sets label one pixel
(718 of the 1,115 shared frames have such pixels), the label drawn later wins, in adapter_args.draw_order (bottom to
top; default: the sets' order). The 'cannula' annotation is the port's wall when the laparoscope sits inside it, often
drawn over the whole frame including the opening, with the instruments seen through the opening annotated in the
instrument set: it is drawn first, so those instruments stay visible (drawn on top, 13 instrument labels in 11 frames
would vanish). Thread, trocar sleeve and morcellator are drawn last: a thread held in the needle holder's jaws, a sleeve
around an instrument's shaft, a grasper inside the morcellator's channel. A label that a later one covers wholly is not
a label of the frame (counted as label_hidden_by_merge:<label>). A frame of one set keeps its released mask file
(mask_values = that set's values present); a merged frame gets a label map with values 1..n in the entry's label order,
written atomically to <raw>/_derived/merged_masks/ (adapter_args.merged_dir).

Boxes (grounded_box): one per 8-connected component of a label that has at least adapter_args.min_area pixels; a
component whose box covers more than adapter_args.max_box_frac of the frame gets no box (a box around the whole frame
grounds nothing), and labels in adapter_args.no_box_labels get none at all (the cannula: the port's wall around the view,
a ring or the whole frame, whose box frames the view rather than an object); such labels stay mask-grounded. Semantic
masks do not separate touching instances, so no detection task is registered.
"""
from __future__ import annotations

import filecmp
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import components
from data_engine.guard import assert_not_quarantined

VIDEO_RE = re.compile(r"^(?:GANSEG|INSSEG)_(\d\d)$")
PART_RE = re.compile(r"^(\d+)\.mp4_$")
NAME_RE = re.compile(r"^(\d+)_(\d{6})_(\d\d)-(\d\d)-(\d\d)\.png$")
DEFAULT_MIN_AREA = 64
DEFAULT_MAX_BOX_FRAC = 0.9


def _frames(raw: Path, s: dict) -> dict[tuple[str, str, str], tuple[str, Path, Path]]:
    """{(video number, part, name): (image relpath, image path, mask path)} of one annotation set; names only (no file is
    opened). Raises on any name outside the release pattern or an image without its mask."""
    img_root, mask_root = raw / s["images"], raw / s["masks"]
    assert_not_quarantined(img_root)
    if not img_root.is_dir() or not mask_root.is_dir():
        raise AdapterError(f"gynsurg: set {s['name']}: {img_root} or {mask_root} missing (extract the archive first)")
    out = {}
    for dirpath, dirnames, filenames in os.walk(img_root):
        dirnames.sort()
        for fn in sorted(filenames):
            p = Path(dirpath, fn)
            rel = p.relative_to(img_root)
            if len(rel.parts) != 3:
                raise AdapterError(f"gynsurg: unexpected file {p}")
            video, part, name = rel.parts
            mv, mp, mn = VIDEO_RE.match(video), PART_RE.match(part), NAME_RE.match(name)
            if not (mv and mp and mn) or mp.group(1) != mn.group(1):
                raise AdapterError(f"gynsurg: unexpected file {p}")
            mask = mask_root / video / part / f"{name[:-4]}_mask.png"
            if not mask.is_file():
                raise AdapterError(f"gynsurg: no mask for {p}")
            out[(mv.group(1), part, name)] = (p.relative_to(raw).as_posix(), p, mask)
    n_masks = sum(len(f) for _, _, f in os.walk(mask_root))
    if n_masks != len(out):
        raise AdapterError(f"gynsurg: set {s['name']}: {n_masks} mask files for {len(out)} images")
    return out


def _atomic_png(arr: np.ndarray, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, dst)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    sets = a["sets"]
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    for s in sets:
        unknown = sorted(set(s["mask_values"].values()) - set(natives))
        if unknown:
            raise AdapterError(f"gynsurg: set {s['name']} maps to labels not in the registry: {unknown}")
    split = ctx.official_split("")                     # no official split: 'train' for every frame (split_default)
    if not ctx.usable(split):
        return
    per_set = {s["name"]: _frames(ctx.raw, s) for s in sets}
    for s in sets:
        want = (a.get("expected") or {}).get(s["name"])
        if want is not None and len(per_set[s["name"]]) != int(want):
            raise AdapterError(f"gynsurg: set {s['name']}: {len(per_set[s['name']])} frames, expected {want}")
    keys = sorted(set().union(*per_set.values()))
    want = (a.get("expected") or {}).get("frames")
    if want is not None and len(keys) != int(want):
        raise AdapterError(f"gynsurg: {len(keys)} frames after merging the sets, expected {want}")
    min_area = int(a.get("min_area", DEFAULT_MIN_AREA))
    max_frac = float(a.get("max_box_frac", DEFAULT_MAX_BOX_FRAC))
    no_box = set(a.get("no_box_labels") or [])
    if no_box - set(natives):
        raise AdapterError(f"gynsurg: no_box_labels {sorted(no_box - set(natives))} are not registry labels")
    merged_dir = ctx.raw / str(a.get("merged_dir") or "_derived/merged_masks")
    ids = {n: i + 1 for i, n in enumerate(natives)}             # merged label maps: 1..n in registry label order
    mapped = [lab for s in sets for lab in s["mask_values"].values()]
    order = list(a.get("draw_order") or mapped)                # bottom to top where two sets label one pixel
    if sorted(order) != sorted(mapped) or len(set(order)) != len(order):
        raise AdapterError(f"gynsurg: draw_order {order} must list every mapped label once ({sorted(mapped)})")
    for key in keys:
        video, part, name = key
        have = [s for s in sets if key in per_set[s["name"]]]
        rel, img_path, _ = per_set[have[0]["name"]][key]
        for s in have[1:]:
            other = per_set[s["name"]][key][1]
            if not filecmp.cmp(img_path, other, shallow=False):
                raise AdapterError(f"gynsurg: {img_path} and {other} share a name but differ")
        with Image.open(img_path) as im:
            size = im.size
        masks = {}
        for s in have:
            with Image.open(per_set[s["name"]][key][2]) as mim:
                m = np.asarray(mim)
            if m.ndim != 2 or (m.shape[1], m.shape[0]) != size:
                raise AdapterError(f"gynsurg: mask of {rel} is not a {size} grey label map")
            vmap = {int(k): v for k, v in s["mask_values"].items()}
            extra = sorted(set(np.unique(m).tolist()) - {0} - set(vmap))
            if extra:
                raise AdapterError(f"gynsurg: mask of {rel} ({s['name']}) holds values {extra} outside {sorted(vmap)}")
            masks[s["name"]] = (m, vmap)
        if len(have) == 1:
            m, values = masks[have[0]["name"]]
            lm, mask_file = m.astype(np.int32), per_set[have[0]["name"]][key][2]
        else:
            lm, values, mask_file = np.zeros((size[1], size[0]), np.int32), {}, None
            own: set[str] = set()                       # labels the sets' own masks show
            for lab in order:                           # a label drawn later overwrites the pixels it shares
                for s in have:
                    m, vmap = masks[s["name"]]
                    for v in (v for v, l in vmap.items() if l == lab):
                        hit = m == v
                        if hit.any():
                            lm[hit] = ids[lab]
                            own.add(lab)
                            ctx.stats[f"merged_pixels:{s['name']}"] += int(hit.sum())
                values[ids[lab]] = lab
        present = sorted(v for v in values if (lm == v).any())
        if not present:
            raise AdapterError(f"gynsurg: empty label map for {rel}")
        if mask_file is None:
            for lab in sorted(own - {values[v] for v in present}):    # wholly covered by a label drawn later
                ctx.stats[f"label_hidden_by_merge:{lab}"] += 1
            mask_file = merged_dir / f"video_{video}" / part / name
            _atomic_png(lm.astype(np.uint8), mask_file)
            ctx.stats["frames_merged"] += 1
        boxes, box_labels = [], []
        frame_area = float(size[0] * size[1])
        for v in present:
            if values[v] in no_box:
                ctx.stats[f"no_box_label:{values[v]}"] += 1
                continue
            for b in components(lm, v, min_area):
                if b[2] * b[3] > max_frac * frame_area:
                    ctx.stats[f"box_dropped_large:{values[v]}"] += 1
                    continue
                boxes.append([float(t) for t in b])
                box_labels.append(values[v])
        labels = sorted({values[v] for v in present})
        ctx.stats.update(f"set:{s['name']}" for s in have)
        yield ctx.record(img_path, rel, split, group_override=f"video_{video}",
                         labels=labels, mask=str(mask_file), mask_values={str(v): values[v] for v in present},
                         mask_labels=labels, boxes=boxes, box_labels=box_labels, count=None, size=[size[0], size[1]],
                         video=f"video_{video}", part=part, sets=[s["name"] for s in have])


def frame_counts(raw: Path, sets: list[dict]) -> Counter:
    """Frames per set and after merging (names only), for tests and the registry's verified counts."""
    per = {s["name"]: _frames(raw, s) for s in sets}
    c = Counter({k: len(v) for k, v in per.items()})
    c["frames"] = len(set().union(*per.values()))
    return c
