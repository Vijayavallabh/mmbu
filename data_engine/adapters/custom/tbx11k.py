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
image, every training tb image has a box and no health / sick image has one. The one exception to 'every training tb image
has a box': the images named in adapter_args.tb_without_box (the release, read 2026-12-07: tb/tb1199.png, a training-list
TB image that TBX11K_train.json lists without any box) are skipped in mode tb_area (counted as skip:tb_without_box) and
keep their folder label in mode class; a listed image that has a box, or is not a training tb image, raises, and so does
an unlisted tb image without a box. Groups: the image (no patient id is released); the hash is keyed by the download
group, so both entries hold out the same images.

Copies (mode class; the rule of identical_files.py, as the glaucoma entries): the release's training images hold copies,
all in imgs/sick (numeric scan of 2026-12-10 over the 6,600 training images): 82 pairs of byte-identical files and 19
pairs that are pixel-identical below their top 32 rows (a burned-in strip at the top differs). Every training image is
hashed (sha256); the byte-identical groups must equal adapter_args.identical_groups, and each group of
adapter_args.header_copies is decoded and must have one size, equal pixels in rows >= adapter_args.header_rows and no two
byte-identical members (those belong to identical_groups); anything else raises. A group whose members share their
folder keeps its first file (natural order) and drops the others (stats drop:identical_copy, drop:header_copy); a group
across folders drops every member (drop:identical_label_conflict, drop:header_copy_label_conflict). The kept counts per
folder must equal adapter_args.expected_kept_counts. Keys are paths below imgs/ ('sick/s0009.png'). Mode tb_area yields
TB images only and none of them is in a copy group (the class build would stop on an unrecorded TB copy, since it hashes
every training image), so it hashes nothing.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, clip_box
from data_engine.adapters.custom.identical_files import apply_rule, natural_key, sha256_file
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


def train_boxes(base: Path, train: set[str], no_box=()) -> tuple[dict, Counter]:
    """{training image: [(box, category, size)]} from TBX11K_train.json. `no_box` (adapter_args.tb_without_box) names
    the training tb images that the json lists without a box; every other training tb image must have one."""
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
    no_box = {_rel(str(n)) or str(n) for n in no_box}
    if no_box - tb_train or no_box & set(boxes):
        raise AdapterError(f"tbx11k: tb_without_box names images that are not box-less training tb images: "
                           f"{sorted(no_box - tb_train) + sorted(no_box & set(boxes))}")
    missing = tb_train - set(boxes) - no_box
    if with_box - {"tb"} or missing:
        raise AdapterError(f"tbx11k: boxes on folders {sorted(with_box)}; {len(missing)} training tb images without a box "
                           f"(e.g. {sorted(missing)[:3]})")
    if no_box:
        stats["skip:tb_without_box"] += len(no_box)
    return dict(boxes), stats


def header_copies(groups, rows: int, paths: dict[str, Path], digests: dict[str, str],
                  labels: dict[str, tuple]) -> dict[str, str]:
    """{dropped key: reason} for adapter_args.header_copies (module docstring, 'Copies'): every recorded group is decoded
    and checked, then identical_files' step 3 applies to it."""
    if groups and rows <= 0:
        raise AdapterError("tbx11k: adapter_args.header_copies needs header_rows > 0")
    drop: dict[str, str] = {}
    seen: set[str] = set()
    for g in groups:
        keys = sorted({str(k) for k in g}, key=natural_key)
        if len(keys) < 2 or len(keys) != len(g) or seen & set(keys):
            raise AdapterError(f"tbx11k: adapter_args.header_copies group {g} is malformed (two or more keys, each once)")
        seen |= set(keys)
        missing = [k for k in keys if k not in paths]
        if missing:
            raise AdapterError(f"tbx11k: adapter_args.header_copies names images outside the training list: {missing}")
        if len({digests[k] for k in keys}) != len(keys):
            raise AdapterError(f"tbx11k: header_copies group {keys} holds byte-identical files (adapter_args.identical_groups)")
        arrays = []
        for k in keys:
            with Image.open(paths[k]) as im:
                arrays.append(np.asarray(im.convert("RGB")))
        if any(x.shape != arrays[0].shape or x.shape[0] <= rows or not np.array_equal(x[rows:], arrays[0][rows:])
               for x in arrays[1:]):
            raise AdapterError(f"tbx11k: header_copies group {keys} is not one image below its top {rows} rows")
        if len({tuple(labels[k]) for k in keys}) == 1:
            drop.update({k: "header_copy" for k in keys[1:]})
        else:
            drop.update({k: "header_copy_label_conflict" for k in keys})
    return drop


def distinct(ctx: Context, base: Path, rels: list[str]) -> set[str]:
    """The training images (keys below imgs/) that the copy rule keeps (module docstring, 'Copies')."""
    paths = {rel: base / "imgs" / rel for rel in rels}
    for p in paths.values():
        assert_not_quarantined(p)
    digests = {rel: sha256_file(p) for rel, p in paths.items()}
    labels = {rel: (rel.split("/")[0],) for rel in rels}
    groups = ctx.args.get("header_copies") or []
    near = header_copies(groups, int(ctx.args.get("header_rows") or 0), paths, digests, labels)
    ctx.stats["header_copy_groups"] += len(groups)
    kept, _ = apply_rule(ctx, "tbx11k", digests, labels, near_drop=near)
    return kept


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
        kept = distinct(ctx, base, rels)
        for rel in rels:
            if rel not in kept:                        # a copy (module docstring, 'Copies'); counted by apply_rule
                continue
            img = base / "imgs" / rel
            assert_not_quarantined(img)
            folder = rel.split("/")[0]
            ctx.stats[f"label:{folder}"] += 1
            yield ctx.record(img, f"{ROOT}/imgs/{rel}", "train", labels=[folder])
        return
    boxes, stats = train_boxes(base, set(rels), a.get("tb_without_box") or ())
    ctx.stats.update(stats)
    for rel in sorted(boxes):
        img = base / "imgs" / rel
        assert_not_quarantined(img)
        items = boxes[rel]
        labels = [b[1] for b in items]
        yield ctx.record(img, f"{ROOT}/imgs/{rel}", "train", labels=sorted(set(labels)), boxes=[b[0] for b in items],
                         box_labels=labels, count=len(items), size=list(items[0][2]))
