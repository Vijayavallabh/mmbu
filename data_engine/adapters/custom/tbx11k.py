"""TBX11K adapter (registry tbx11k_cxr_class and tbx11k_tb_area; download_group tbx11k).

Release: TBX11K.zip (the authors' Google Drive file linked from https://mmcheng.net/tb/; Liu Y, Wu Y-H, Ban Y, Wang H,
Cheng M-M, 'Rethinking Computer-aided Tuberculosis Diagnosis', CVPR 2020, extended in TPAMI 2023): 11,200 chest X-rays at
512 x 512, split train 6,600 / val 1,800 / test 2,800, folders imgs/health, imgs/sick, imgs/tb (train and val together)
and imgs/test, with the split lists in lists/ and the TB boxes in annotations/json (MS COCO; classes 'ActiveTuberculosis'
and 'ObsoletePulmonaryTuberculosis' in the authors' configs). Only the members of fetch_lists/tbx11k_members.json are
requested (HTTP range requests); that list is built after the stamp from the release's training list
(fetch_lists/tbx11k_members.py), so the validation images, imgs/test and imgs/extra are never on disk.

mode class (tbx11k_cxr_class): one record per image of lists/TBX11K_train.txt, labelled with its folder (health, sick, tb).
mode tb_area (tbx11k_tb_area): one record per training image of imgs/tb with its boxes from TBX11K_train.json.

Checks (all raise AdapterError): test or extra material, or the archive, below <raw> or <raw>/_downloads
(adapter_args.never_open); the training list names exactly adapter_args.expected per folder and no image outside the three
folders; the three folders hold exactly the listed images (a validation image on disk stops the build); the json's categories hold the registry's box natives (by name), its images are
training images, no box has another category (the test-only 'PulmonaryTuberculosis' included), every box lies inside the
image, every training tb image has a box and no health / sick image has one. Groups: the image (no patient id is
released); the hash is keyed by the download group, so both entries hold out the same images.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context, clip_box
from data_engine.guard import assert_not_quarantined

ROOT = "TBX11K"
FOLDERS = ("health", "sick", "tb")
BOX_NATIVES = ("ActiveTuberculosis", "ObsoletePulmonaryTuberculosis")


def _rel(line: str) -> str | None:
    """'health/h1.png', 'imgs/health/h1.png' or 'TBX11K/imgs/health/h1.png' -> 'health/h1.png'."""
    parts = line.strip().replace("\\", "/").split("/")
    return "/".join(parts[-2:]) if len(parts) >= 2 and parts[-2] in FOLDERS else None


def train_list(base: Path, expected: dict) -> list[str]:
    lines = [ln for ln in (base / "lists" / "TBX11K_train.txt").read_text().splitlines() if ln.strip()]
    rels = [_rel(ln.split()[0]) for ln in lines]
    if None in rels or len(set(rels)) != len(rels):
        raise AdapterError("tbx11k: TBX11K_train.txt names an image outside imgs/{health,sick,tb} or repeats one")
    got = Counter(r.split("/")[0] for r in rels)
    if dict(got) != {k: int(v) for k, v in expected.items()}:
        raise AdapterError(f"tbx11k: training list counts {dict(got)}; expected {expected}")
    on_disk = {f"{d}/{p.name}" for d in FOLDERS if (base / "imgs" / d).is_dir() for p in (base / "imgs" / d).iterdir()}
    if on_disk != set(rels):
        raise AdapterError(f"tbx11k: imgs/{{health,sick,tb}} differ from the training list: not listed "
                           f"{sorted(on_disk - set(rels))[:3]} (validation images are never fetched), missing "
                           f"{sorted(set(rels) - on_disk)[:3]}")
    return sorted(rels)


def train_boxes(base: Path, train: set[str]) -> tuple[dict, Counter]:
    doc = json.loads((base / "annotations" / "json" / "TBX11K_train.json").read_text())
    cats = {int(c["id"]): str(c["name"]) for c in doc.get("categories", [])}
    if not set(BOX_NATIVES) <= set(cats.values()):
        raise AdapterError(f"tbx11k: TBX11K_train.json categories {sorted(cats.values())} lack {BOX_NATIVES}")
    images = {}
    for im in doc.get("images", []):
        rel = _rel(str(im["file_name"]))
        if rel not in train:
            raise AdapterError(f"tbx11k: TBX11K_train.json image {im['file_name']!r} is not a training-list image")
        images[im["id"]] = (rel, int(im["width"]), int(im["height"]))
    boxes, stats = defaultdict(list), Counter()
    for an in doc.get("annotations", []):
        rel, w, h = images[an["image_id"]]
        name = cats[int(an["category_id"])]
        if name not in BOX_NATIVES:
            raise AdapterError(f"tbx11k: training box of category {name!r} on {rel}")
        x, y, bw, bh = (float(v) for v in an["bbox"])
        if bw <= 0 or bh <= 0 or x < -1 or y < -1 or x + bw > w + 1 or y + bh > h + 1:
            raise AdapterError(f"tbx11k: box {an['bbox']} of {rel} outside its {w} x {h} image")
        boxes[rel].append((clip_box([x, y, bw, bh], w, h), name, (w, h)))
        stats[f"box:{name}"] += 1
    with_box = {r.split("/")[0] for r in boxes}
    tb_train = {r for r in train if r.startswith("tb/")}
    if with_box - {"tb"} or tb_train - set(boxes):
        raise AdapterError(f"tbx11k: boxes on folders {sorted(with_box)}; {len(tb_train - set(boxes))} training tb images "
                           "without a box")
    return dict(boxes), stats


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a["mode"]
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    if natives != (list(FOLDERS) if mode == "class" else list(BOX_NATIVES)):
        raise AdapterError(f"tbx11k: mode {mode!r} with registry natives {natives}")
    for name in a.get("never_open") or []:
        for base in (ctx.raw, ctx.raw / "_downloads"):
            if (base / name).exists():
                raise AdapterError(f"tbx11k: {base / name} is outside the training material, never read")
    if not ctx.usable("train"):
        return
    base = ctx.raw / ROOT
    rels = train_list(base, a["expected"])
    if mode == "class":
        for rel in rels:
            img = base / "imgs" / rel
            assert_not_quarantined(img)
            folder = rel.split("/")[0]
            ctx.stats[f"label:{folder}"] += 1
            yield ctx.record(img, f"{ROOT}/imgs/{rel}", "train", labels=[folder])
        return
    boxes, stats = train_boxes(base, set(rels))
    ctx.stats.update(stats)
    for rel in sorted(boxes):
        img = base / "imgs" / rel
        assert_not_quarantined(img)
        items = boxes[rel]
        labels = [b[1] for b in items]
        yield ctx.record(img, f"{ROOT}/imgs/{rel}", "train", labels=sorted(set(labels)), boxes=[b[0] for b in items],
                         box_labels=labels, count=len(items), size=list(items[0][2]))
