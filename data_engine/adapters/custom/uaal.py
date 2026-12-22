"""UAAL clinical subset adapter (registry uaal_clinical_landmarks, download_group uaal): a thin wrapper of the generic
COCO reading for the official training set of the Upper Airway Anatomical Landmark dataset (figshare 26342779 v4,
coco_ins_clinical.zip; Hao R et al., Sci Data 12:1907, 2025, doi:10.1038/s41597-025-06169-0).

Release (paper, Data Records, Fig. 3 and Table 2): coco_ins_clinical/ holds annotations/ (two COCO 1.0 JSON files, the
training and the validation set, exported from CVAT), train2017/ (2,683 PNG) and val2017/ (1,131 PNG); 8 classes, boxes
for the nose, epiglottis and glottis, masks (with their minimum enclosing boxes) for the right / left nostril, the
glottic aperture and the right / left vocal fold. Only train2017/ and the training annotation file are ever fetched
(fetch_lists/uaal_members.json); val2017/ and the validation file never are.

Checks, all raising AdapterError, before any image is opened:
- never_open: any listed path below <raw> or <raw>/_downloads (the validation set, the phantom and visualisation
  archives) stops the adapter unread;
- the training annotation file is adapter_args.root/annotation and its name says 'train', never 'val';
- categories: every COCO category name (lower case, '_' and '-' read as spaces, spaces collapsed) must be a key of
  adapter_args.categories (the paper's class names and abbreviations), the file must name each of the paper's 8 classes
  exactly once (a name of adapter_args.unused_categories is allowed in the file only while no annotation uses it: the
  release's file also declares the phantom subset's 'Trachea' and 'Channel'), and adapter_args.paper_category_ids (Data Records: categories 1-3 are the right vocal fold, the left vocal
  fold and the glottic aperture) must hold;
- counts: images and annotations equal adapter_args.expected_images / expected_annotations (the paper's v4 numbers);
  every image of the file must be on disk under root/images_dir, and no other image may be there;
- the holdout grouping is configured (adapter_args.group: video_regex or near_dup); a near_dup grouping needs
  split.group_key near_duplicate_cluster, so that the disclosure names the unit actually used.

Labels (addendum E7): the class is mapped through adapter_args.merge, so the right / left nostril and the right / left
vocal fold become the natives 'nostril' and 'vocal fold'; nose, epiglottis, glottis and glottic aperture keep their names.
Every native must be a registry native. Boxes are COCO bbox (x, y, w, h), clipped to the image; a box under min_box_px on a
side after clipping is dropped (stats), not the frame. Masks: the segmentation (polygon list or RLE) of the mask classes
only (adapter_args.mask_classes); the box-only classes never give a mask. iscrowd: CVAT exports its brush masks as RLE with
iscrowd 1, so an iscrowd annotation of a mask class with an RLE segmentation is kept as one instance (stats
crowd_rle_kept:<class>); any other iscrowd annotation raises (a box class has no crowd meaning here).
Records: one per training frame with at least one kept box; official_split 'train'; count None (the entry has no counting
task, so no counting row can be planned from it: build_shards.eligible needs a count). Groups: adapter_args.group.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context, clip_box, image_size
from data_engine.guard import assert_not_quarantined

CLASSES = ("nose", "right nostril", "left nostril", "epiglottis", "glottis", "glottic aperture", "right vocal fold",
           "left vocal fold")                     # paper, Methods, Annotation: the clinical subset's 8 classes
IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def norm_name(name: str) -> str:
    """A COCO category name as compared with adapter_args.categories: lower case, '_' and '-' as spaces, collapsed."""
    return " ".join(re.sub(r"[_\-]+", " ", str(name)).lower().split())


def category_classes(categories: list[dict], aliases: dict, paper_ids: dict | None = None, unused=()) -> dict[int, str]:
    """{COCO category id: the paper's class name}, without the categories named in `unused` (declared in the file but
    outside the clinical classes; iter_records raises if an annotation uses one). Raises on a name that adapter_args.categories does not list, on a class
    named twice or missing, on a class outside the paper's 8, and on a disagreement with the paper's category ids."""
    table = {norm_name(k): str(v) for k, v in (aliases or {}).items()}
    bad_values = sorted(set(table.values()) - set(CLASSES))
    if bad_values:
        raise AdapterError(f"uaal: adapter_args.categories maps to classes outside the paper's 8: {bad_values}")
    out: dict[int, str] = {}
    unknown = []
    skip = {norm_name(u) for u in unused}
    if skip & set(table):
        raise AdapterError(f"uaal: {sorted(skip & set(table))} are both used and unused categories")
    for c in categories:
        key = norm_name(c["name"])
        if key in skip:
            continue
        if key not in table:
            unknown.append(c["name"])
            continue
        out[int(c["id"])] = table[key]
    if unknown:
        raise AdapterError(f"uaal: COCO categories {unknown} are not in adapter_args.categories; record the file's names "
                           "there at the member review (with their provenance) before the build")
    named = Counter(out.values())
    twice = sorted(k for k, n in named.items() if n > 1)
    missing = sorted(set(CLASSES) - set(named))
    if twice or missing:
        raise AdapterError(f"uaal: the categories must name each of the paper's 8 classes once (twice: {twice}, "
                           f"missing: {missing})")
    for cid, cls in (paper_ids or {}).items():
        if out.get(int(cid)) != cls:
            raise AdapterError(f"uaal: category {cid} is {out.get(int(cid))!r} in the file, but the paper's Data Records "
                               f"give {cls!r}")
    return out


def native_of(cls: str, merge: dict) -> str:
    return str((merge or {}).get(cls, cls))


NEVER_DIR = re.compile(r"^(val2017|val|valid|validation)$", re.I)          # validation folders, by name only
NEVER_FILE = re.compile(r"(^|_)val(idation)?(20\d\d)?\.json$|^instances_val", re.I)   # validation annotation files


def check_never_open(raw: Path, never_open: list[str]) -> None:
    """Names only, nothing is opened: a never_open path below <raw> or <raw>/_downloads, or any validation folder or
    validation annotation file name anywhere below <raw>, stops the adapter."""
    import os
    for name in never_open:
        for base in (raw, raw / "_downloads"):
            if (base / name).exists():
                raise AdapterError(f"uaal: {base / name} is not training material and is never read")
    for dirpath, dirnames, filenames in os.walk(raw):
        bad = [d for d in dirnames if NEVER_DIR.match(d)] + [f for f in filenames if NEVER_FILE.search(f)]
        if bad:
            raise AdapterError(f"uaal: validation material {sorted(bad)[:3]} below {dirpath}; it is never fetched or read")


def training_annotation(raw: Path, a: dict) -> Path:
    rel = Path(str(a["root"])) / str(a["annotation"])
    low = rel.name.lower()
    if "train" not in low or "val" in low:
        raise AdapterError(f"uaal: adapter_args.annotation {rel.name!r} is not a training annotation file name")
    path = raw / rel
    if not path.is_file():
        raise AdapterError(f"uaal: training annotation file {path} is missing")
    return path


def group_of(rel: str, spec: dict, near: dict[str, str] | None = None) -> str:
    if spec["by"] == "video_regex":
        m = re.search(spec["pattern"], Path(rel).name)
        if not m or not m.groupdict().get("g"):
            raise AdapterError(f"uaal: group pattern {spec['pattern']!r} found no video id (?P<g>...) in {rel!r}")
        return m["g"]
    return (near or {})[rel]


def check_group_spec(entry: dict, spec) -> dict:
    if not isinstance(spec, dict) or spec.get("by") not in ("video_regex", "near_dup"):
        raise AdapterError("uaal: adapter_args.group is not set: {by: video_regex, pattern: ...} or {by: near_dup, "
                           "max_dist: ...} is chosen at the member review (no ungrouped holdout)")
    key = (entry.get("split") or {}).get("group_key")
    if spec["by"] == "video_regex" and (not spec.get("pattern") or key != "video_id"):
        raise AdapterError("uaal: video_regex grouping needs a pattern and split.group_key video_id")
    if spec["by"] == "near_dup" and (spec.get("max_dist") is None or key != "near_duplicate_cluster"):
        raise AdapterError("uaal: near_dup grouping needs max_dist and split.group_key near_duplicate_cluster (the "
                           "disclosure names the unit)")
    return spec


def near_dup_groups(paths: dict[str, Path], cache: Path, max_dist: float, workers: int, stats: Counter) -> dict[str, str]:
    from data_engine.adapters.custom.longhash_groups import link_pairs, long_hashes, union_groups
    hashes = long_hashes(paths, cache, workers)
    pairs = link_pairs(hashes, float(max_dist))
    groups = union_groups(hashes, pairs)
    stats["near_dup_pairs"] += len(pairs)
    stats["groups"] += len(set(groups.values()))
    return groups


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    merge = dict(a.get("merge") or {})
    mask_classes = set(a.get("mask_classes") or ())
    wanted = {native_of(c, merge) for c in CLASSES}
    if wanted != natives:
        raise AdapterError(f"uaal: the merged classes {sorted(wanted)} must be exactly the registry natives {sorted(natives)}")
    if not mask_classes <= set(CLASSES):
        raise AdapterError(f"uaal: adapter_args.mask_classes outside the paper's classes: {sorted(mask_classes - set(CLASSES))}")
    assert_not_quarantined(ctx.raw)
    check_never_open(ctx.raw, list(a.get("never_open") or []))
    spec = check_group_spec(ctx.entry, a.get("group"))
    if not ctx.usable("train"):                        # only the official training set is on disk
        return
    ann_path = training_annotation(ctx.raw, a)
    data = json.loads(ann_path.read_text())
    cats = category_classes(data["categories"], a.get("categories") or {}, a.get("paper_category_ids"),
                            a.get("unused_categories") or ())
    images, anns = data["images"], data.get("annotations") or []
    if len(images) != int(a["expected_images"]) or len(anns) != int(a["expected_annotations"]):
        raise AdapterError(f"uaal: {len(images)} images and {len(anns)} annotations in {ann_path.name}, expected "
                           f"{a['expected_images']} and {a['expected_annotations']} (paper, v4)")
    stray = Counter(int(an["category_id"]) for an in anns if int(an["category_id"]) not in cats)
    if stray:
        raise AdapterError(f"uaal: annotations of categories outside the paper's 8 clinical classes: {dict(stray)}")
    img_dir = ctx.raw / str(a["root"]) / str(a["images_dir"])
    on_disk = {p.name for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS} if img_dir.is_dir() else set()
    names = [Path(im["file_name"]).name for im in images]
    if len(set(names)) != len(names) or set(names) != on_disk:
        raise AdapterError(f"uaal: {img_dir} differs from the annotation file's images: missing "
                           f"{sorted(set(names) - on_disk)[:3]}, extra {sorted(on_disk - set(names))[:3]}")
    rels = {n: Path(str(a["root"]), str(a["images_dir"]), n).as_posix() for n in names}
    near = None
    if spec["by"] == "near_dup":
        near = near_dup_groups({rels[n]: img_dir / n for n in names}, ctx.raw / "_derived" / "long_hashes.json",
                               float(spec["max_dist"]), int(spec.get("workers", 6)), ctx.stats)
    by_img: dict[int, list[dict]] = {}
    for an in anns:
        by_img.setdefault(an["image_id"], []).append(an)
    min_box = float(a.get("min_box_px", 1))
    for im in sorted(images, key=lambda m: Path(m["file_name"]).name):
        name = Path(im["file_name"]).name
        rel, path = rels[name], img_dir / name
        w, h = im.get("width"), im.get("height")
        if not (w and h):
            w, h = image_size(path)
        boxes, box_labels, segments = [], [], []
        for an in by_img.get(im["id"], []):
            cls = cats[int(an["category_id"])]
            native = native_of(cls, merge)
            seg = an.get("segmentation")
            if an.get("iscrowd"):
                if cls not in mask_classes or not isinstance(seg, dict):
                    raise AdapterError(f"uaal: iscrowd annotation {an.get('id')} of {cls!r} without an RLE mask")
                ctx.stats[f"crowd_rle_kept:{cls}"] += 1
            box = clip_box(an["bbox"], w, h)
            if box[2] < min_box or box[3] < min_box:
                ctx.stats["drop:small_box"] += 1
                continue
            boxes.append(box)
            box_labels.append(native)
            ctx.stats[f"class:{cls}"] += 1
            if cls in mask_classes and seg:
                segments.append({"label": native, "segmentation": seg})
            elif cls in mask_classes:
                ctx.stats[f"mask_missing:{cls}"] += 1
        if not boxes:
            ctx.stats["skip:no_annotations"] += 1
            continue
        group = group_of(rel, spec, near)
        yield ctx.record(path, rel, "train", labels=sorted(set(box_labels)), boxes=boxes, box_labels=box_labels,
                         segments=segments or None, count=None, size=[int(w), int(h)], group_override=group)
