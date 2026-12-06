"""HBFMID adapter (registry hbfmid_fracture; download_group hbfmid).

Release: Mendeley Data xwfs6xbk47 v1 (Parvin S, 'Human Bone Fractures Multi-modal Image Dataset (HBFMID)', 2024, CC BY 4.0):
a Roboflow YOLO export of 641 X-ray and MRI images (640 x 640) in 'Bone Fractures Detection/{train,valid,test}/{images,
labels}/' with data.yaml; the 449 training images were augmented three times (1,347 training files). The user places the
dataset's 'Download All' zip; --local extracts only the training files (fetch_config hbfmid).

Checks (all raise AdapterError), before any image is read: validation or test material below <raw> or <raw>/_downloads
(adapter_args.never_open); the training files are exactly those of fetch_lists/hbfmid_files.json, each with the size and
sha256 Mendeley publishes; data.yaml's names equal adapter_args.names and the registry's natives (set at intake from that
file: the provisional names fail until then); adapter_args.modality_reviewed is true (the release mixes X-ray and MRI
images and metadata is per entry: the sources whose images are MRI are listed in adapter_args.mri_sources at intake and
never used); every label line is 'cls cx cy w h' (normalized) or a polygon, with cls a data.yaml index.

Records: one per training file of a non-MRI source with at least one box: boxes in pixels (polygons as their extent),
labels the sorted set of box names, count = number of boxes. Groups: the Roboflow source stem (the file name before
'.rf.<hash>'), so the three augmentations of an image stay together; equal stems of different originals are merged, which
only coarsens the holdout.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Iterator

import yaml

from data_engine.adapters.core import AdapterError, Context, image_size
from data_engine.guard import assert_not_quarantined

FILES = Path(__file__).resolve().parents[2] / "fetch_lists" / "hbfmid_files.json"        # data_engine/fetch_lists
STEM = re.compile(r"^(?P<src>.+?)\.rf\.[0-9a-f]{32}$")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_files(path: Path | None = None) -> dict[str, tuple[int, str]]:
    """path -> (bytes, sha256) from the allow-list's '<sha256> <bytes> <path>' lines."""
    out = {}
    for line in json.loads((path or FILES).read_text())["files"]:
        sha, size, rel = line.split(" ", 2)
        out[rel] = (int(size), sha)
    return out


def check_files(raw: Path, listed: dict) -> None:
    root = next(iter(listed)).split("/")[0]
    on_disk = {p.relative_to(raw).as_posix() for p in (raw / root).rglob("*") if p.is_file()}
    if on_disk != set(listed):
        raise AdapterError(f"hbfmid: {raw / root} differs from the allow-list: extra {sorted(on_disk - set(listed))[:3]}, "
                           f"missing {sorted(set(listed) - on_disk)[:3]}")
    bad = [rel for rel, (size, sha) in listed.items() if (raw / rel).stat().st_size != size or _sha256(raw / rel) != sha]
    if bad:
        raise AdapterError(f"hbfmid: {len(bad)} file(s) differ from Mendeley's size / sha256, e.g. {bad[:3]}")


def read_boxes(path: Path, names: list[str], w: int, h: int) -> list[tuple[list[float], str]]:
    out = []
    for line in path.read_text().splitlines():
        vals = line.split()
        if not vals:
            continue
        cls = int(vals[0]) if vals[0].isdigit() else -1
        nums = [float(v) for v in vals[1:]]
        if not 0 <= cls < len(names) or len(nums) < 4 or (len(nums) > 4 and len(nums) % 2) or not all(0 <= v <= 1 for v in nums):
            raise AdapterError(f"hbfmid: {path.name}: label line {line!r} is not a box or polygon of a data.yaml class")
        if len(nums) == 4:
            cx, cy, bw, bh = nums
            x0, y0, x1, y1 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        else:
            xs, ys = nums[0::2], nums[1::2]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        x0, y0, x1, y1 = max(0.0, x0 * w), max(0.0, y0 * h), min(float(w), x1 * w), min(float(h), y1 * h)
        if x1 <= x0 or y1 <= y0:
            raise AdapterError(f"hbfmid: {path.name}: empty box in {line!r}")
        out.append(([x0, y0, x1 - x0, y1 - y0], names[cls]))
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    for name in a.get("never_open") or []:
        for base in (ctx.raw, ctx.raw / "_downloads"):
            if (base / name).exists():
                raise AdapterError(f"hbfmid: {base / name} is official validation or test material, never read")
    if not ctx.usable("train"):
        return
    if a.get("modality_reviewed") is not True:
        raise AdapterError("hbfmid: adapter_args.modality_reviewed is not true: list the MRI sources (mri_sources) at "
                           "intake first (registry adapter_args.status)")
    listed = load_files()
    check_files(ctx.raw, listed)
    root = ctx.raw / a["root"]
    names = list(yaml.safe_load((root / "data.yaml").read_text())["names"])
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    if names != list(a["names"]) or sorted(set(names)) != sorted(natives):
        raise AdapterError(f"hbfmid: data.yaml names {names} differ from adapter_args.names / the registry's natives")
    mri = set(a.get("mri_sources") or [])
    for img in sorted((root / "train" / "images").iterdir()):
        m = STEM.match(img.stem)
        if not m:
            raise AdapterError(f"hbfmid: unexpected training file name {img.name!r}")
        if m["src"] in mri:
            ctx.stats["skip:mri_source"] += 1
            continue
        assert_not_quarantined(img)
        w, h = image_size(img)
        boxes = read_boxes(root / "train" / "labels" / f"{img.stem}.txt", names, w, h)
        if not boxes:
            ctx.stats["skip:no_boxes"] += 1
            continue
        labs = [b[1] for b in boxes]
        yield ctx.record(img, f"{a['root']}/train/images/{img.name}", "train", labels=sorted(set(labs)),
                         boxes=[b[0] for b in boxes], box_labels=labs, count=len(boxes), size=[w, h],
                         group_override=m["src"])
