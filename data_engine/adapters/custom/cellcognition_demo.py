"""CellCognition demo data adapter (registry cellcognition_golgi, cellcognition_h2b, cellcognition_pcna,
cellcognition_tubulin; download_group cellcognition_demo).

Layout (verified 2026-11-28 on the eight archives from gerlichlab.imba.oeaw.ac.at; member reviews recorded in fetch_config
cellcognition_demo.extract), below <raw>/:
  <classifier>/samples/<class>/P<pos>_T<frame>_X<x>_Y<y>__img.png   gallery crops written by CellCognition from the manual
      annotations: 8-bit grey, the bounding box of one segmented object (11-115 px a side), centred on (x, y) of frame
      <frame> of movie position <pos>; the '__msk.png' contour masks next to them are never extracted
  <classifier>/class_definition.txt, annotations/, data/   class list, marker files, features and libSVM model (not read)
  <raw-frame folder>/<position folder>/..._C{gfp,rfp}...tif   1392 x 1040 LZW TIFF frames of both channels of the
      annotated positions (8-bit for exp835 and exp911, 16-bit for exp090), used only for the channel check
      (adapter_args.channel_check)
adapter_args.classifiers lists, per entry, the classifier folder(s), their experiment and their movie positions. A class
folder other than label_values, a file that is not a '__img.png' crop with that name pattern, a crop from another position,
or a per-class count other than expected_counts[<classifier>] raises before an image is opened. The release has no split,
so every crop is official 'train'.

Labels: the class folder (the zip's own class names = class_definition.txt column 2 = natives).
Same object (adapter_args.same_object_iou): crops of one position and frame whose boxes (crop size around (x, y)) overlap
with IoU >= same_object_iou show one object (the exports hold the same object up to three times, centres mostly 0-2 px
apart, e.g. P0055_T00018_X1337_Y0853 and P0055_T00018_X1338_Y0853, and up to 17 px for exp911 P0013 apoptotic cells
segmented at two extents). One crop per object is kept (the smallest relpath; skip:same_object_duplicate); an object
whose crops carry more than one label is dropped whole and counted (conflicting_label_clusters,
skip:conflicting_label_cluster). Ten same-frame pairs whose boxes nest (91-100 % of the smaller box inside the larger,
IoU 0.22-0.50: one cell cut at two extents, e.g. one anaphase plate and both plates) stay two records each; each pair
shares its label and its movie group (registry split.notes).
Groups (split.group_key case_id): '<experiment>_P<position>', one time-lapse movie; the same cell recurs in consecutive
frames, so a movie is never split. Entries hold one to four movies, and a position-level holdout would remove whole
classes or a whole entry, so holdout_frac is 0 (every record trains; adapter_args notes).
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.near_dup_tiers import union_groups
from data_engine.guard import assert_not_quarantined

CROP = re.compile(r"^P(?P<pos>\d{4})_T(?P<t>\d{5})_X(?P<x>\d{4})_Y(?P<y>\d{4})__img\.png$")


def parse_crop(name: str) -> dict:
    """{'pos': '0055', 'frame': 18, 'x': 1337, 'y': 853} for P0055_T00018_X1337_Y0853__img.png."""
    m = CROP.match(name)
    if not m:
        raise AdapterError(f"cellcognition: unexpected crop name {name!r}")
    return {"pos": m["pos"], "frame": int(m["t"]), "x": int(m["x"]), "y": int(m["y"])}


def list_crops(raw: Path, classifier: dict, label_values: dict, expected: dict) -> list[tuple[str, Path, dict]]:
    """[(native, crop path, parsed name)] of <raw>/<root>/samples/<class>/*__img.png, sorted. Raises on a class folder set
    other than label_values, on any other entry, on a crop of a position not in classifier['positions'], and on a
    per-class count other than expected."""
    root = raw / classifier["root"] / "samples"
    if not root.is_dir():
        raise AdapterError(f"cellcognition: {root} does not exist")
    folders = sorted(p.name for p in root.iterdir())
    if folders != sorted(label_values):
        raise AdapterError(f"cellcognition: {root} holds {folders}; expected exactly {sorted(label_values)}")
    positions = {str(p) for p in classifier["positions"]}
    out = []
    for folder in folders:
        native = label_values[folder]
        files = sorted((root / folder).iterdir())
        bad = [p.name for p in files if not (p.is_file() and CROP.match(p.name))]
        if bad:
            raise AdapterError(f"cellcognition: unexpected entries in {classifier['root']}/samples/{folder}/: {bad[:5]}")
        if len(files) != int(expected[folder]):
            raise AdapterError(f"cellcognition: {classifier['root']}/samples/{folder} holds {len(files)} crops, expected "
                               f"{expected[folder]}")
        for p in files:
            info = parse_crop(p.name)
            if info["pos"] not in positions:
                raise AdapterError(f"cellcognition: {p.name} is from position {info['pos']}, not one of {sorted(positions)}")
            out.append((native, p, info))
    return out


def box_iou(a: tuple, b: tuple) -> float:
    """IoU of two crops' boxes in frame coordinates, each (x, y, w, h) with (x, y) the box centre."""
    ax0, ay0, bx0, by0 = a[0] - a[2] / 2, a[1] - a[3] / 2, b[0] - b[2] / 2, b[1] - b[3] / 2
    iw = max(0.0, min(ax0 + a[2], bx0 + b[2]) - max(ax0, bx0))
    ih = max(0.0, min(ay0 + a[3], by0 + b[3]) - max(ay0, by0))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def same_object_links(items: list[tuple[str, str, int, tuple]], min_iou: float) -> list[tuple[str, str]]:
    """[(relpath a, relpath b)] for crops of one movie (case) and frame whose boxes overlap with IoU >= min_iou;
    items = [(relpath, case, frame, (x, y, w, h))]."""
    by = defaultdict(list)
    for rel, case, frame, box in items:
        by[(case, frame)].append((rel, box))
    links = []
    for crops in by.values():
        crops.sort()
        for i in range(len(crops)):
            for j in range(i + 1, len(crops)):
                if box_iou(crops[i][1], crops[j][1]) >= min_iou:
                    links.append((crops[i][0], crops[j][0]))
    return links


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # every crop is official train (no split in the release)
        return
    label_values = dict(a["label_values"])
    crops = []                               # (native, path, info, case)
    for clf in a["classifiers"]:
        for native, p, info in list_crops(ctx.raw, clf, label_values, a["expected_counts"][clf["root"]]):
            crops.append((native, p, info, f"{clf['experiment']}_P{info['pos']}"))
    rels, native_of, size_of, items = [], {}, {}, []
    for native, p, info, case in crops:
        rel = p.relative_to(ctx.raw).as_posix()
        with Image.open(p) as im:
            w, h = im.size
        rels.append(rel)
        native_of[rel], size_of[rel] = native, (w, h)
        items.append((rel, case, info["frame"], (info["x"], info["y"], w, h)))
    links = same_object_links(items, float(a.get("same_object_iou", 0.5)))
    obj_of = union_groups(sorted(rels), links)            # object = smallest relpath of its crops
    labels_of = defaultdict(set)
    for rel, o in obj_of.items():
        labels_of[o].add(native_of[rel])
    conflicted = {o for o, labs in labels_of.items() if len(labs) > 1}
    n_crops = Counter(obj_of.values())
    ctx.stats["same_object_links"] += len(links)
    ctx.stats["objects"] += len(n_crops)
    ctx.stats["objects_with_several_crops"] += sum(1 for k in n_crops.values() if k > 1)
    ctx.stats["conflicting_label_clusters"] += len(conflicted)
    for native, p, info, case in crops:
        rel = p.relative_to(ctx.raw).as_posix()
        o = obj_of[rel]
        if o in conflicted:
            ctx.stats["skip:conflicting_label_cluster"] += 1
            continue
        if o != rel:
            ctx.stats["skip:same_object_duplicate"] += 1
            continue
        ctx.stats[f"case:{case}"] += 1
        yield ctx.record(p, rel, "train", labels=[native], size=list(size_of[rel]), group_override=case,
                         position=info["pos"], frame=info["frame"], x=info["x"], y=info["y"], object_crops=n_crops[o])
