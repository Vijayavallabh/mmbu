"""InSegCat dataset 2 adapter: CaDIS instrument instances (registry entry insegcat_2_cadis, download_group insegcat_2_cadis).

Layout (verified 2026-10-04, training and validation files only): insegcat-2.zip extracts to cadis/ with one COCO file
per official split (training.json, validation.json, test.json) and one PNG folder per split, named like its json
(cadis/training/ 3,584 frames, cadis/validation/ 540, cadis/test/ 614). Frames are 960 x 540 RGB, named
Video<k>_frame<nnnnnn>.png, and the COCO file_name is the bare frame name inside that folder (images_dir '{stem}').
The *_binary.json twins hold the same instances relabelled 'instrument' / 'Eye Retractors' and are not used.

Annotations: polygons only (1-8 parts per instance), iscrowd always 0, bbox = polygon extent. Each class appears at
most once per frame (all of a class's pixels in a frame form one instance). The 22 categories carry title-case names
('A/I Handpiece', 'Cap. Cystotome', ...), which are the registry natives verbatim. label_values maps the 7 categories
the registry does not list (Eye Retractors, Marker, Mendez Ring, Needle Holder, Biomarker, Water Sprayer, Vannas
Scissors) to null, which drops those instances. A frame left without a registry instance is skipped.

Annotation errors: drop_instances lists [{frames: <regex on the frame name>, label: <native>}] instances found wrong in
the visual review, which are dropped like unlisted ones. The only entry so far is every 'Primary Knife' of validation
Video7 (frames 790-890): the polygon outlines the surgeon's gloved finger at the lower left, while the knife itself is
unannotated (2026-10-04 review of the largest instances per class). min_box_side drops instances whose box is thinner
than that many pixels (4 tool-tip slivers such as a 29 x 1 px 'Bonn Forceps'), which give no visible region.

Splits: the json path decides (split_from re:), and test.json is never opened. Frames whose video is listed in
test_videos are also treated as official test and skipped before their image is used. The registry declares the
CaDIS test split as videos 2, 12 and 22 (CaDIS paper), while this release's test folder holds videos 2, 12 and 19 and
its training json includes video 22. Skipping both keeps every video that either source calls test out of training.
Validation is videos 5, 7 and 16 in both.

Groups: the video id ('Video<k>') from the frame name (group_from re:); the official splits are video-disjoint.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Iterator

from data_engine.adapters.core import Context, clip_box


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    vid_re = re.compile(a.get("video_regex", r"^Video(?P<v>\d+)_frame\d+\.png$"))
    test_videos = {int(v) for v in a.get("test_videos") or []}
    keep_seg = bool(a.get("segmentation", True))
    drops = [(re.compile(d["frames"]), d["label"]) for d in a.get("drop_instances") or []]
    min_side = float(a.get("min_box_side", 0))
    for name in a["annotations"]:
        ann_path = ctx.raw / name
        split = ctx.official_split(ann_path.relative_to(ctx.raw).as_posix())
        if not ctx.usable(split):                       # test.json is never opened
            continue
        if not ann_path.exists():
            ctx.stats[f"skip:missing_json:{name}"] += 1
            continue
        img_dir = ann_path.parent / a.get("images_dir", "{stem}").format(stem=ann_path.stem)
        data = json.loads(ann_path.read_text())
        cats = {c["id"]: c["name"] for c in data["categories"]}
        by_img = defaultdict(list)
        for an in data.get("annotations", []):
            by_img[an["image_id"]].append(an)
        for im in sorted(data["images"], key=lambda m: m["file_name"]):
            m = vid_re.match(im["file_name"])
            if not m:
                ctx.stats["skip:unparsed_frame_name"] += 1
                continue
            video = int(m.group("v"))
            item_split = "test" if video in test_videos else split
            if not ctx.usable(item_split):              # registry-declared CaDIS test video: its frame is never used
                ctx.stats[f"skip:registry_test_video:Video{video}"] += 1
                continue
            path = img_dir / im["file_name"]
            if not path.exists():
                ctx.stats["skip:missing_image"] += 1
                continue
            w, h = int(im["width"]), int(im["height"])
            boxes, box_labels, segments = [], [], []
            for an in sorted(by_img.get(im["id"], []), key=lambda t: t["id"]):
                lab = ctx.map_value(cats[an["category_id"]])
                if lab is None:
                    ctx.stats["dropped_instance:unlisted_category"] += 1
                    continue
                if an.get("iscrowd"):
                    ctx.stats["skip:crowd_annotation"] += 1
                    continue
                if any(lab == dl and rx.search(im["file_name"]) for rx, dl in drops):
                    ctx.stats["dropped_instance:annotation_error"] += 1
                    continue
                box = clip_box(an["bbox"], w, h)
                if min(box[2], box[3]) < min_side:
                    ctx.stats["dropped_instance:sliver_box"] += 1
                    continue
                boxes.append(box)
                box_labels.append(lab)
                if keep_seg and an.get("segmentation"):
                    segments.append({"label": lab, "segmentation": an["segmentation"]})
            if not boxes:
                ctx.stats["skip:no_registry_instance"] += 1
                continue
            yield ctx.record(path, path.relative_to(ctx.raw).as_posix(), item_split, labels=sorted(set(box_labels)),
                             boxes=boxes, box_labels=box_labels, segments=segments or None, count=len(boxes), size=[w, h])
