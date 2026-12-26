"""APCData cervical cytology adapter (registry apcdata_bethesda; download_group apcdata; Mendeley Data ytd568rh3p v1).

Layout (verified 2026-12-26 on the extracted zip), below adapter_args.root:
  APCData_YOLO/classes.txt   the class order, one name per line: NILM, ASCUS, ASCH, LSIL, HSIL, SCC (= the natives)
  APCData_YOLO/images/<nnnn>-<study label>-<study>-<yy>--<k>-_jpg.rf.<hash>.jpg   425 RGB fields of 2048 x 1532 px
  APCData_YOLO/labels/<same stem>.txt   'class x_center y_center width height', normalized; 3,619 boxes, no empty file
APCData_points holds the same 425 fields with one nucleus point per cell and is not read here.

One record per field with one box per labeled cell, for box-grounded classification only: detection_ok False
(adapter_args.detection_ok) and count None because not every normal cell is boxed, labels empty (a field is not a
classification unit), as in cric_cervix and riva_pap_smear. The class comes from classes.txt, which must equal
adapter_args.names (any difference raises); the label in a file name is the study's label and is never used.
No official split. Group = the study number (adapter_args.group_from; adapter_args.same_study joins numbers that are
one study under two spellings). Fields without a study number (adapter_args.exclude_stems) are skipped and counted; any
other name that the regex does not match raises.
"""
from __future__ import annotations

from typing import Iterator

from data_engine.adapters.core import AdapterError, Context, clip_box, image_size, walk_images


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    root = ctx.raw / a["root"]
    names = (root / "APCData_YOLO/classes.txt").read_text().split()
    if names != list(a["names"]):
        raise AdapterError(f"apcdata: classes.txt {names} differs from adapter_args.names {a['names']}")
    same = {str(k): str(v) for k, v in (a.get("same_study") or {}).items()}
    exclude = set(a.get("exclude_stems") or [])
    if not ctx.usable("train"):                                  # no official split: every field is official train
        return
    images = root / "APCData_YOLO/images"
    for name in walk_images(images):
        if name.split(".rf.")[0] in exclude:
            ctx.stats["skip:no_study_number"] += 1
            continue
        rel = f"{a['root']}/APCData_YOLO/images/{name}"
        study = ctx.group(rel)
        w, h = image_size(images / name)
        boxes, box_labels = [], []
        for line in (root / "APCData_YOLO/labels" / name).with_suffix(".txt").read_text().splitlines():
            if not line.strip():
                continue
            cls, cx, cy, bw, bh = line.split()                   # anything but five fields raises
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            boxes.append(clip_box([cx - bw / 2, cy - bh / 2, bw, bh], w, h))
            box_labels.append(names[int(cls)])
        if not boxes:
            ctx.stats["skip:no_annotations"] += 1
            continue
        yield ctx.record(images / name, rel, "train", boxes=boxes, box_labels=box_labels, count=None, size=[w, h],
                         detection_ok=bool(a.get("detection_ok", False)), group_override=same.get(study, study))
