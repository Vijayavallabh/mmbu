"""SVIA / MIaMIA-SVDS adapter (registry entry svia_sperm_impurity, download_group svia).

Layout (verified 2026-11-27 on 'Data Set.rar' from figshare 15074253 v1, md5 equal to the registered one; extracted by
data_engine.download, the archive deleted after its sha256 was logged), below <raw>/Data Set/:
  readme.txt                                        the authors' readme ('Any non-commercial research work is welcome to use
                                                    the database.')
  Subset-A/S_<vvvv>_<ffff>.xml                      3,622 Pascal VOC files (labelImg style): folder S_<vvvv>, filename = the
                                                    XML's own name, path = the frame's PNG name, size 698 x 528 (2,242) or
                                                    696 x 524 (1,380), segmented 0; objects 'S' (121,401) and 'Impurity'
                                                    (4,479), every one difficult 0, pose Unspecified, 7,709 'S' and 449
                                                    'Impurity' truncated at the frame edge; no degenerate or out-of-frame box
  Frames from original videos/S_<vvvv>/S_<vvvv>_<ffff>.png   the 3,622 annotated frames (RGB, grey content, sized as the
                                                    XML), one-to-one with the XMLs
  original videos/S_<vvvv>.mp4                      101 clips at 30 fps whose frame counts equal the annotated frames, i.e.
                                                    every frame of every clip is annotated (4-100 frames per video, 33 ms
                                                    apart); never opened here
  Subset-B/S_<vvvv>/...                             sperm masks of 10 videos (25,966 files); never opened here
  Subset-C/V<vvvv>-F<ffff>-{S,I}<nnnn>.png          125,880 object crops (= the Subset-A objects); never opened here
No official split: every frame is official 'train', decided before any file is opened.

Records: one per kept frame, boxes [xmin, ymin, xmax - xmin, ymax - ymin] of every object (labelImg pixel coordinates),
box_labels = the VOC names mapped by adapter_args.label_values (any other name raises), labels = the classes present,
size, video and frame. Frames are skipped, in this order:
  - skip:xml_path_names_other_frame: the XML's <path> names another frame (S_0068_0024.xml says S_0068_0025.png and
    carries frame 25's boxes);
  - skip:frame_step: only frames with (ffff - 1) % frame_step == 0 are kept (frame_step 5, six frames per second; adjacent
    frames are near-duplicates);
  - skip:repeated_annotation: a kept frame whose box set (names and coordinates) equals that of an earlier kept frame of
    the same video. Measured: 22 sets of consecutive frames share one box set, and those frames are nearly identical (mean
    absolute grey difference 0.01-0.25 against a median of 2.3 between ordinary neighbours), e.g. S_0092_0062-0074, a
    frozen stretch of 13 frames.
An XML without its frame, an XML size that differs from the PNG, or an unexpected file name raises.
detection_ok: annotation covers only undisputed objects (license.needs_human item 2), so a record is a detection item only
when the class it is balanced on (build_shards.class_key: its rarest label, 'Impurity' whenever the frame has one) has at
most detection_k (10) boxes; frames with impurities have at most 5, frames with sperm only qualify with <= 10 sperm.

Groups: the video (S_<vvvv>), so all frames of a clip take one side of core's group-hash holdout (keyed by 'svia').
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context, clip_box
from data_engine.guard import assert_not_quarantined

XML_NAME = re.compile(r"^(?P<v>S_\d{4})_(?P<f>\d{4})\.xml$")
FRAMES = "Frames from original videos"
SUBSET_A = "Subset-A"


def parse_voc(path: Path) -> dict:
    """{path, size (w, h), objects [(name, difficult, xmin, ymin, xmax, ymax)]} of one VOC file."""
    t = ET.parse(path).getroot()
    objs = []
    for o in t.findall("object"):
        b = o.find("bndbox")
        objs.append((str(o.findtext("name")), str(o.findtext("difficult") or "0").strip(),
                     *(float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))))
    return {"path": t.findtext("path"), "size": (int(t.findtext("size/width")), int(t.findtext("size/height"))),
            "objects": objs}


def frame_records(root: Path, step: int) -> list[tuple[str, int, Path, Path]]:
    """[(video, frame, xml, png)] of Subset-A in video and frame order (step only checked here, applied later)."""
    if step < 1:
        raise AdapterError(f"svia: frame_step must be >= 1, not {step}")
    out = []
    for p in sorted((root / SUBSET_A).iterdir()):
        m = XML_NAME.match(p.name)
        if not m:
            raise AdapterError(f"svia: unexpected Subset-A member {p.name!r}")
        png = root / FRAMES / m["v"] / p.name.replace(".xml", ".png")
        if not png.is_file():
            raise AdapterError(f"svia: {p.name} has no frame {png.relative_to(root)}")
        out.append((m["v"], int(m["f"]), p, png))
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # no official split: every frame is official train
        return
    root = ctx.raw / a.get("root", "Data Set")
    lv = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if not lv or any(v is not None and v not in natives for v in lv.values()):
        raise AdapterError(f"svia: label_values must map VOC names to registry natives, got {lv}")
    step = int(a.get("frame_step", 1))
    k_max = int(a.get("detection_k", 10))
    skip_difficult = bool(a.get("skip_difficult", True))
    seen: dict[str, set] = {}
    for video, frame, xml, png in frame_records(root, step):
        voc = parse_voc(xml)
        if voc["path"] != png.name:
            ctx.stats["skip:xml_path_names_other_frame"] += 1
            continue
        if (frame - 1) % step:
            ctx.stats["skip:frame_step"] += 1
            continue
        with Image.open(png) as im:
            size = im.size
        if size != voc["size"]:
            raise AdapterError(f"svia: {png.name} is {size}, its XML says {voc['size']}")
        boxes, box_labels = [], []
        for name, difficult, x0, y0, x1, y1 in voc["objects"]:
            if name not in lv:
                raise AdapterError(f"svia: {xml.name} names class {name!r}, not in label_values (review before use)")
            if skip_difficult and difficult == "1":
                ctx.stats["skip_object:difficult"] += 1
                continue
            if lv[name] is None:
                ctx.stats[f"skip_object:unmapped:{name}"] += 1
                continue
            box = clip_box([x0, y0, x1 - x0, y1 - y0], *size)
            if box[2] < 1 or box[3] < 1:
                ctx.stats["skip_object:degenerate_box"] += 1
                continue
            boxes.append(box)
            box_labels.append(lv[name])
        signature = tuple(sorted((lab, *b) for lab, b in zip(box_labels, (tuple(b) for b in boxes))))
        if signature in seen.setdefault(video, set()):
            ctx.stats["skip:repeated_annotation"] += 1
            continue
        seen[video].add(signature)
        if not boxes:
            ctx.stats["skip:no_annotations"] += 1
            continue
        counts = Counter(box_labels)
        impurity = lv.get("Impurity")            # every frame has sperm, so 'Impurity' is the rarer class wherever it occurs
        balanced_on = impurity if impurity in counts else sorted(counts)[0]
        detection_ok = counts[balanced_on] <= k_max
        ctx.stats[f"detection_ok:{detection_ok}"] += 1
        ctx.stats["frames"] += 1
        for lab, n in counts.items():
            ctx.stats[f"boxes:{lab}"] += n
        yield ctx.record(png, png.relative_to(ctx.raw).as_posix(), "train", labels=sorted(counts), boxes=boxes,
                         box_labels=box_labels, size=list(size), group_override=video, video=video, frame=frame,
                         detection_ok=detection_ok)
