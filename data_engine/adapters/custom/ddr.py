"""DDR / OIA-DDR adapter (registry entries ddr_grading and ddr_lesions, download_group ddr).

Layout (verified 2026-10-04): the official archive is ONE zip split into ten byte-parts,
<raw>/_fetch/gdrive/DDR-dataset.zip.001 ... .010 (README: 'cat DDR-dataset.zip.0* > DDR-dataset.zip', then unzip).
It is read in place through a virtual concatenation of the parts (members are stored, not deflated):
  DDR-dataset/DR_grading/{train,valid,test}/<name>.jpg        + DR_grading/{train,valid,test}.txt ('<name> <grade>')
  DDR-dataset/lesion_segmentation/{split}/image/<stem>.jpg
  DDR-dataset/lesion_segmentation/{split}/label/{EX,HE,MA,SE}/<stem>.tif      ('segmentation label/' in valid)
  DDR-dataset/lesion_detection/{split}/<stem>.xml             (Pascal VOC boxes for the lesion_segmentation images;
                                                               1-based corners, exclusive max; ~58% exact duplicates)
The official split is the folder (train, valid -> val, test), resolved in code by _split() (a 'test' folder is always
'test', any other unexpected folder is 'unknown'; nothing defaults to train), and the adapter refuses to run unless
adapter_args says split_from: dir. Each item's split is decided from its member path before anything of it is read;
test members and test.txt are never opened or copied. Usable members are copied
byte-identical (CRC-checked by zipfile) to <raw>/_derived/<member path> so records point at real files; lesion label
maps are written to <raw>/_derived/lesion_labelmaps/<split>/<stem>.png.

Cross-subset rule (registry split notes): the lesion images are drawn from the graded pool under the same file names
(403 of 406 same-name train/valid pairs are byte-identical), so grading train/val images whose name sits in a lesion
test folder, and lesion train/val images whose name sits in DR_grading/test, are skipped. group_from takes the file
stem in both entries, so the download-group holdout keeps an image on the same side under both label spaces.

Grading: label_codes maps each integer grade to a native label; a code mapped to null is dropped (code 5 = ungradable,
kept out of the DR-grade answer space per the registry notes).
Visibility (lesions): fundus photos are 1.4k-4.3k px wide but stored at <= 512 px, where most lesions shrink to a pixel.
min_box_side_frac drops XML boxes whose shorter side is below that fraction of the image's longer side (0.004 ~ 2 px
at 512), and min_mask_area_frac leaves a lesion class out of the label map when its pixel count is below that fraction
of the longer side squared (6e-5 ~ 16 px at 512; NEAREST downscaling keeps that many pixels on average). Both default
to 0 (keep everything).
"""
from __future__ import annotations

import bisect
import io
import os
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path, PurePosixPath
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, clip_box

ROOT = "DDR-dataset"
FOLDER_SPLITS = {"train": "train", "valid": "val", "test": "test"}


def _split(ctx: Context, member: str) -> str:
    """Official split of an archive member from its split folder (DDR-dataset/<subset>/<folder>/...)."""
    parts = PurePosixPath(member).parts
    folder = parts[2] if len(parts) > 3 else ""
    if folder.lower() in ("test", "testing"):
        return "test"
    return {**FOLDER_SPLITS, **(ctx.args.get("split_map") or {})}.get(folder, "unknown")


class _Parts(io.RawIOBase):
    """Read-only seekable view of byte-split archive parts as one file."""

    def __init__(self, paths: list[Path]):
        self.paths = [str(p) for p in paths]
        self.sizes = [os.path.getsize(p) for p in self.paths]
        self.starts = [sum(self.sizes[:i]) for i in range(len(self.sizes))]
        self.total = sum(self.sizes)
        self.pos = 0
        self.handles: dict[int, object] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.total}[whence] + offset
        return self.pos

    def readinto(self, buf) -> int:
        view, n = memoryview(buf), 0
        while n < len(view) and self.pos < self.total:
            i = bisect.bisect_right(self.starts, self.pos) - 1
            fh = self.handles.get(i)
            if fh is None:
                fh = self.handles[i] = open(self.paths[i], "rb")
            fh.seek(self.pos - self.starts[i])
            chunk = fh.read(min(len(view) - n, self.sizes[i] - (self.pos - self.starts[i])))
            if not chunk:
                break
            view[n:n + len(chunk)] = chunk
            n += len(chunk)
            self.pos += len(chunk)
        return n

    def close(self) -> None:
        for fh in self.handles.values():
            fh.close()
        self.handles.clear()
        super().close()


def _archive(ctx: Context) -> zipfile.ZipFile:
    parts = ctx.glob(ctx.args.get("archive_parts", "_fetch/gdrive/DDR-dataset.zip.0*"))
    if not parts:
        raise AdapterError(f"no DDR archive parts under {ctx.raw}")
    return zipfile.ZipFile(io.BufferedReader(_Parts(parts), buffer_size=1 << 20))


def _extract(ctx: Context, z: zipfile.ZipFile, member: str) -> Path:
    """Byte-identical copy of one usable member under <raw>/_derived/ (reused when already complete)."""
    info = z.getinfo(member)
    out = ctx.raw / "_derived" / member
    if out.exists() and out.stat().st_size == info.file_size:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    with z.open(info) as src, open(tmp, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
    os.replace(tmp, out)
    ctx.stats["extracted"] += 1
    return out


def _stems(names: list[str], pattern: str) -> set[str]:
    rx = re.compile(pattern)
    return {PurePosixPath(n).stem for n in names if rx.fullmatch(n)}


def _iou(a, b) -> float:
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0.0, min(ax1, bx1) - max(a[0], b[0])), max(0.0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _grading(ctx: Context, z: zipfile.ZipFile, names: list[str]) -> Iterator[dict]:
    a = ctx.args
    codes = {int(k): v for k, v in a["label_codes"].items()}
    lesion_test = _stems(names, rf"{ROOT}/lesion_(segmentation/test/image|detection/test)/[^/]+\.(jpg|xml)")
    grades: dict[str, dict[str, int]] = {}
    for member in sorted(n for n in names if re.fullmatch(rf"{ROOT}/DR_grading/[^/]+/[^/]+\.jpg", n)):
        split = _split(ctx, member)
        if not ctx.usable(split):
            continue
        folder, name = PurePosixPath(member).parts[2], PurePosixPath(member).name
        if folder not in grades:                        # the usable split's own label list (never test.txt)
            rows = z.read(f"{ROOT}/DR_grading/{folder}.txt").decode("utf-8").split("\n")
            grades[folder] = {p[0]: int(p[1]) for p in (r.split() for r in rows) if len(p) == 2}
        if PurePosixPath(name).stem in lesion_test:
            ctx.stats["skip:name_in_lesion_test"] += 1
            continue
        code = grades[folder].get(name)
        if code not in codes:
            ctx.stats["skip:no_grade" if code is None else f"skip:unknown_code:{code}"] += 1
            continue
        if codes[code] is None:                         # label_codes maps a code to null: not used (e.g. ungradable)
            ctx.stats[f"skip:dropped_code:{code}"] += 1
            continue
        yield ctx.record(_extract(ctx, z, member), member, split, labels=[codes[code]])


def _lesion_boxes(ctx: Context, xml: bytes, w: int, h: int) -> tuple[list, list]:
    """VOC objects -> pixel [x, y, w, h]. DDR writes 1-based corners with an exclusive max (xmin = first column + 1,
    xmax = last column + 2 against the 4-connected mask component), so `xml_origin: 1` shifts both corners by -1."""
    names = {str(k).strip().lower(): v for k, v in ctx.args["xml_object_names"].items()}
    iou_max = float(ctx.args.get("dedupe_iou", 0.9))
    origin = float(ctx.args.get("xml_origin", 0))
    min_side = float(ctx.args.get("min_box_side_frac", 0.0)) * max(w, h)
    boxes: list[list[float]] = []
    labels: list[str] = []
    for obj in ET.fromstring(xml).iter("object"):
        raw = (obj.findtext("name") or "").strip().lower()
        lab = names.get(raw)
        if lab is None:
            ctx.stats[f"skip:xml_name:{raw}"] += 1
            continue
        bb = obj.find("bndbox")
        x0, y0, x1, y1 = (float(bb.findtext(k)) - origin for k in ("xmin", "ymin", "xmax", "ymax"))
        box = clip_box([x0, y0, x1 - x0, y1 - y0], w, h)
        if box[2] < 1 or box[3] < 1:
            ctx.stats["skip:degenerate_xml_box"] += 1
            continue
        if min(box[2], box[3]) < min_side:              # too small to see at the stored (<= 512 px) geometry
            ctx.stats[f"skip:small_xml_box:{lab}"] += 1
            continue
        if any(l == lab and _iou(b, box) > iou_max for b, l in zip(boxes, labels)):
            ctx.stats["skip:duplicate_xml_box"] += 1
            continue
        boxes.append(box)
        labels.append(lab)
    return boxes, labels


def _lesions(ctx: Context, z: zipfile.ZipFile, names: list[str]) -> Iterator[dict]:
    a = ctx.args
    classes = list(a["mask_classes"])                       # label-map value = position in this list + 1
    priority = list(a.get("mask_priority") or classes)      # overlapping pixels keep the first class listed here
    min_area = int(a.get("mask_min_area", 1))
    name_set = set(names)
    grading_test = _stems(names, rf"{ROOT}/DR_grading/test/[^/]+\.jpg")
    for member in sorted(n for n in names if re.fullmatch(rf"{ROOT}/lesion_segmentation/[^/]+/image/[^/]+\.jpg", n)):
        split = _split(ctx, member)
        if not ctx.usable(split):
            continue
        folder, stem = PurePosixPath(member).parts[2], PurePosixPath(member).stem
        if stem in grading_test:
            ctx.stats["skip:name_in_grading_test"] += 1
            continue
        image = _extract(ctx, z, member)
        with Image.open(image) as im:
            w, h = im.size
        label_dir = next((f"{ROOT}/lesion_segmentation/{folder}/{d}" for d in a.get("label_dirs", ["label"])
                          if any(f"{ROOT}/lesion_segmentation/{folder}/{d}/{c}/{stem}.tif" in name_set for c in classes)), None)
        lm = np.zeros((h, w), np.uint8)
        present: list[str] = []
        min_visible = float(a.get("min_mask_area_frac", 0.0)) * max(w, h) ** 2
        for cls in priority:
            mem = f"{label_dir}/{cls}/{stem}.tif" if label_dir else None
            if mem not in name_set:
                ctx.stats[f"missing_mask:{cls}"] += 1
                continue
            with Image.open(io.BytesIO(z.read(mem))) as mi:
                m = np.asarray(mi.convert("L")) > 0
            if m.shape != (h, w):
                ctx.stats[f"mask_size_mismatch:{cls}"] += 1
                continue
            area = int(m.sum())
            if area < min_area:
                ctx.stats[f"empty_mask:{cls}"] += 1           # never evidence of absence (repo issue #4)
                continue
            if area < min_visible:                            # lesion pixels too few to show at the stored geometry
                ctx.stats[f"small_mask:{cls}"] += 1
                continue
            lm[m & (lm == 0)] = classes.index(cls) + 1
            present.append(cls)
        fields: dict = {"size": [w, h]}
        if present:                                         # rewritten every run: depends on mask_classes/_priority
            mpath = ctx.raw / "_derived" / "lesion_labelmaps" / folder / f"{stem}.png"
            mpath.parent.mkdir(parents=True, exist_ok=True)
            tmp = mpath.with_name(mpath.stem + ".tmp.png")
            Image.fromarray(lm).save(tmp)
            tmp.replace(mpath)
            kept = sorted(c for c in present if (lm == classes.index(c) + 1).any())
            fields.update(mask=str(mpath), mask_values={str(classes.index(c) + 1): c for c in kept}, mask_labels=kept)
        xml = f"{ROOT}/lesion_detection/{folder}/{stem}.xml"
        boxes, box_labels = _lesion_boxes(ctx, z.read(xml), w, h) if xml in name_set else ([], [])
        if xml not in name_set:
            ctx.stats["missing_xml"] += 1
        if boxes:
            fields.update(boxes=boxes, box_labels=box_labels, count=len(boxes))
        labels = sorted(set(fields.get("mask_labels") or []) | set(box_labels))
        if not labels:
            ctx.stats["skip:no_lesion_annotation"] += 1
            continue
        yield ctx.record(image, member, split, labels=labels, **fields)


def iter_records(ctx: Context) -> Iterator[dict]:
    if ctx.args.get("split_from") != "dir":
        raise AdapterError("ddr adapter_args must declare split_from: dir (official split = archive folder)")
    with _archive(ctx) as z:
        names = z.namelist()
        mode = ctx.args.get("subset") or ("grading" if ctx.entry["id"] == "ddr_grading" else "lesions")
        yield from (_grading if mode == "grading" else _lesions)(ctx, z, names)
