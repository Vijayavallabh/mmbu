"""Dental OPG XRAY adapter (registry dental_opg_xray_conditions, Mendeley Data c4hhrkxytw v4).

Layout (verified 2026-12-26): <raw>/Dental OPG XRAY Dataset/Dental OPG (Object Detection)/Original Dataset/<number>.jpg
and <number>.txt (YOLO lines 'class cx cy w h', normalized). Only the radiographs of the official training part are on
disk (fetch_config excludes the validation and test numbers, the augmented copies and the classification folders); a
file with a validation or test number stops the adapter unread. 185 jpg and 185 txt: 178 has no box file and 177 no
image, so 184 pairs.

Class numbers: the release publishes no name list. adapter_args.class_folders names a JSON with, per classification
folder of the public record, the training numbers it lists. For every class number the set of images holding it must
equal the numbers of exactly one folder; that folder's name is the class. Images in adapter_args.drop_numbers (box file
and folder list contradict each other) are left out before the check. Any other mismatch raises.

Groups: the radiograph number (one radiograph per participant), joined over near-duplicate photographs
(near_dup_tiers.tiered_pairs, adapter_args.near_dup_tiers, and the number pairs of adapter_args.extra_links, which the
hash misses because the photographs are shifted, turned or cropped differently). A cluster whose radiographs carry different class sets shows
one radiograph under two readings and is dropped whole. Two boxes of different classes that cover the same place
(IoU >= adapter_args.ambiguous_box_iou) have no single right answer: both are left out.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context, clip_box, image_size
from data_engine.adapters.custom.near_dup_tiers import tiered_pairs, union_groups
from data_engine.guard import assert_not_quarantined

DATA_ENGINE = Path(__file__).resolve().parents[2]


def read_boxes(text: str) -> list[tuple[str, list[float]]]:
    out = []
    for line in text.splitlines():
        v = line.split()
        if not v:
            continue
        if len(v) != 5:
            raise AdapterError(f"box line with {len(v)} fields")
        out.append((v[0], [float(x) for x in v[1:]]))
    return out


def iou(a: list[float], b: list[float]) -> float:
    w = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h) if w * h else 0.0


def class_names(boxes: dict[int, list], folders: dict[str, list[int]]) -> dict[str, str]:
    """{class number: folder name}: equal image sets, one to one; raises otherwise."""
    used = {k for bs in boxes.values() for k, _ in bs}
    listed = {name: set(ns) & set(boxes) for name, ns in folders.items()}
    out = {}
    for k in sorted(used):
        have = {n for n, bs in boxes.items() if any(c == k for c, _ in bs)}
        hits = [name for name, ns in listed.items() if ns == have]
        if len(hits) != 1:
            raise AdapterError(f"class number {k} ({len(have)} images) equals {len(hits)} folder lists, not one")
        out[k] = hits[0]
    if len(set(out.values())) != len(folders):
        raise AdapterError(f"class numbers {sorted(out)} do not cover the {len(folders)} folders")
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):
        return
    root = ctx.raw / a["root"]
    jpg = {int(p.stem): p for p in root.glob("*.jpg")}
    txt = {int(p.stem): p for p in root.glob("*.txt")}
    held = {int(n) for ns in a["exclude_numbers"].values() for n in ns}
    if held & (set(jpg) | set(txt)):
        raise AdapterError("dental_opg_xray_conditions: files of official validation or test numbers are on disk")
    ctx.stats["skip:image_or_box_file_missing"] += len(set(jpg) ^ set(txt))
    drop = {int(n) for n in a.get("drop_numbers") or []}
    ctx.stats["skip:contradicting_labels"] += len(drop & set(jpg) & set(txt))
    boxes = {n: read_boxes(txt[n].read_text()) for n in sorted((set(jpg) & set(txt)) - drop)}
    names = class_names(boxes, json.loads((DATA_ENGINE / a["class_folders"]).read_text())["training_numbers"])

    rels = {n: f"{a['root']}/{n}.jpg" for n in boxes}
    pairs = tiered_pairs({rels[n]: jpg[n] for n in boxes}, a["near_dup_tiers"], int(a.get("near_dup_thumb", 64)),
                         ctx.raw / "_derived" / "near_dup_pairs.json")
    ctx.stats["near_dup_pairs"] += len(pairs)
    extra = [(int(x), int(y)) for x, y in a.get("extra_links") or []]
    if {n for link in extra for n in link} - set(boxes):
        raise AdapterError("dental_opg_xray_conditions: extra_links names a radiograph that is not there")
    group_of = union_groups(sorted(rels.values()), [(x, y) for x, y, *_ in pairs] + [(rels[x], rels[y]) for x, y in extra])
    readings = defaultdict(set)
    for n, bs in boxes.items():
        readings[group_of[rels[n]]].add(frozenset(k for k, _ in bs))
    limit = float(a["ambiguous_box_iou"])
    for n, bs in boxes.items():
        if len(readings[group_of[rels[n]]]) > 1:
            ctx.stats["skip:conflicting_label_cluster"] += 1
            continue
        w, h = image_size(jpg[n])
        out, labels = [], []
        for k, (cx, cy, bw, bh) in bs:
            out.append(clip_box([(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h], w, h))
            labels.append(names[k])
        both = {i for i in range(len(out)) for j in range(len(out))
                if labels[i] != labels[j] and iou(out[i], out[j]) >= limit}
        ctx.stats["dropped_boxes:two_classes_same_place"] += len(both)
        out, labels = ([v for i, v in enumerate(vs) if i not in both] for vs in (out, labels))
        if not out:
            ctx.stats["skip:no_annotations"] += 1
            continue
        yield ctx.record(jpg[n], rels[n], "train", labels=sorted(set(labels)), boxes=out, box_labels=labels,
                         count=len(out), size=[w, h], group_override=group_of[rels[n]])
