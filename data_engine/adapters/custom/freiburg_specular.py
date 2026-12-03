"""Freiburg specular microscopy adapter: the annotated corneal endothelium corpus of Daniel et al. 2019 (Sci Rep 9:4752,
doi:10.1038/s41598-019-41034-2; GitHub daboe01/SREP-18-33533B); registry entry freiburg_specular_gradability,
download_group freiburg_specular.

Layout (central directory of images_and_labels.zip at the pinned commit, read 2026-12-03 by HTTP range requests; no member
data; data_engine/fetch_lists/freiburg_specular_members.json records every member's size and CRC-32), extracted by
`data_engine.download` into <raw>/:
  images_and_labels/<id>.tiff   385 non-contact specular microscopy images (Topcon SP-3000, 260 x 476 px, one per patient)
  images_and_labels/<id>.txt    the centroid coordinates that one of three corneal experts dotted on that image
Paper (Methods): 'All images were 260 pixels wide and 476 pixels high', 'We picked only one image from each patient',
'385 images (from 385 patients)', 'The sole instruction was to click on the visual center (centroid) of every unambiguous
cell'; Validation: 'Ungradable images from the corpus are defined by the absence of manual dotting'; Results: '61 images
were marked ungradable because no endothelial cells were visible'.

Checks before any record is yielded (scan): every file of the member record exists with its registered size and CRC-32,
images_and_labels/ holds nothing else (apart from macOS / Windows metadata), and no folder below <raw> is named like a
test or validation split (the release has no split).

Labels (one per image): 'ungradable' when the image's label file holds no coordinate row, else 'gradable'. A coordinate
row is a line whose fields (split on commas, semicolons, tabs or spaces, quotes removed) are all numbers, at least two;
a first non-empty line that is not a row is a header (stats label_header_lines), and any later one (e.g. a flag) is
counted in stats (label_other_lines, files_with_other_lines) for the member review; neither changes the label. The label files without a coordinate row must be exactly adapter_args.
empty_label_ids (the 61 files that share one 11-byte content in the central directory), and the label counts must equal
adapter_args.expected_counts; otherwise the build stops (format drift: the label files are first read after the stamp).
Each image is opened once and must be adapter_args.expected_size.

Group: the image id; the paper gives one image per patient, so it is the patient (registry split.group_key patient_id).
"""
from __future__ import annotations

import json
import os
import re
import zlib
from collections import Counter
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context

FETCH_LISTS = Path(__file__).resolve().parents[2] / "fetch_lists"
NAME = re.compile(r"^(?P<id>\d+)\.(?P<ext>tiff|txt)$")
SPLIT_DIR = re.compile(r"^(test|testing|val|valid|validation)$", re.I)
IGNORED = {".DS_Store", "Thumbs.db"}
NUMBER = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")
FIELD_SEP = re.compile(r"[,;\s]+")


def crc32_file(path: Path) -> str:
    crc = 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            crc = zlib.crc32(block, crc)
    return f"{crc:08x}"


def load_members(ctx: Context) -> dict:
    name = ctx.args.get("members_file")
    if not name:
        raise AdapterError("freiburg_specular: adapter_args.members_file is required (the registered member record)")
    path = FETCH_LISTS / name
    if not path.exists():
        raise AdapterError(f"freiburg_specular: member record {path} is missing")
    return json.loads(path.read_text())


def _guard_no_split_dirs(raw: Path) -> None:
    for dirpath, dirnames, _ in os.walk(raw):
        for d in dirnames:
            if SPLIT_DIR.match(d):
                raise AdapterError(f"freiburg_specular: {Path(dirpath, d)} is named like a test / validation split; the "
                                   "release has none, so this is not the registered layout")


def scan(ctx: Context) -> list[str]:
    """The image ids, after the layout and member checks of the module docstring."""
    root = ctx.raw / ctx.args.get("root", "images_and_labels")
    if not root.is_dir():
        raise AdapterError(f"freiburg_specular: {root} is missing (extract images_and_labels.zip first)")
    _guard_no_split_dirs(ctx.raw)
    rec = load_members(ctx)["members"]
    prefix = root.relative_to(ctx.raw).as_posix() + "/"
    seen = set()
    for p in sorted(root.iterdir()):
        if p.name in IGNORED or p.name.startswith("._"):
            continue
        key = prefix + p.name
        if not p.is_file() or not NAME.match(p.name) or key not in rec:
            raise AdapterError(f"freiburg_specular: unexpected member {key!r} (not in the registered member record)")
        want = rec[key]
        if p.stat().st_size != int(want["bytes"]) or crc32_file(p) != want["crc32"]:
            raise AdapterError(f"freiburg_specular: {key} differs from the registered size / CRC-32 "
                               f"({want['bytes']} bytes, {want['crc32']})")
        seen.add(key)
    missing = sorted(set(rec) - seen)
    if missing:
        raise AdapterError(f"freiburg_specular: {len(missing)} registered members missing, e.g. {missing[:3]}")
    ids = sorted({NAME.match(k.rsplit("/", 1)[1])["id"] for k in rec}, key=int)
    n = ctx.args.get("expected_images")
    if n is not None and len(ids) != int(n):
        raise AdapterError(f"freiburg_specular: {len(ids)} images, expected {n}")
    return ids


def count_dots(text: str) -> tuple[int, int, int]:
    """(coordinate rows, header lines, other lines) of a label file (module docstring): a first non-empty line that is
    not a coordinate row is the header; any later line that is not a coordinate row is 'other'."""
    rows = header = other = 0
    first = True
    for line in text.splitlines():
        fields = [f for f in FIELD_SEP.split(line.replace('"', " ").replace("'", " ").strip()) if f]
        if not fields:
            continue
        if len(fields) >= 2 and all(NUMBER.match(f) for f in fields):
            rows += 1
        elif first:
            header += 1
        else:
            other += 1
        first = False
    return rows, header, other


def labels_of(ctx: Context, ids: list[str]) -> dict[str, tuple[str, int]]:
    """{id: (native, dots)}; raises unless the empty label files and the counts match the registry."""
    a = ctx.args
    natives = a.get("natives") or {}
    if set(natives) != {"gradable", "ungradable"}:
        raise AdapterError("freiburg_specular: adapter_args.natives must map 'gradable' and 'ungradable' to registry natives")
    root = ctx.raw / a.get("root", "images_and_labels")
    out, empty = {}, set()
    for i in ids:
        text = (root / f"{i}.txt").read_text(encoding="utf-8", errors="replace")
        dots, header, other = count_dots(text)
        ctx.stats["label_header_lines"] += header
        if other:
            ctx.stats["label_other_lines"] += other
            ctx.stats["files_with_other_lines"] += 1
        if dots == 0:
            empty.add(i)
        ctx.stats["dots"] += dots
        out[i] = (natives["ungradable"] if dots == 0 else natives["gradable"], dots)
    want = a.get("empty_label_ids")
    if want is None:
        raise AdapterError("freiburg_specular: adapter_args.empty_label_ids is required (the registered empty label files)")
    want = {str(x) for x in want}
    if empty != want:
        raise AdapterError(f"freiburg_specular: label files without a coordinate row {sorted(empty - want)[:5]} not "
                           f"registered, registered ones with rows {sorted(want - empty)[:5]} (label format differs from "
                           "the member review's reading)")
    expected = a.get("expected_counts")
    got = Counter(native for native, _ in out.values())
    if expected and dict(got) != {k: int(v) for k, v in expected.items()}:
        raise AdapterError(f"freiburg_specular: label counts {dict(got)} differ from expected_counts {expected}")
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    ids = scan(ctx)
    split = "train"                                       # no official split (registry split.official)
    if not ctx.usable(split):                             # before any label file or image is read
        return
    labels = labels_of(ctx, ids)
    want = tuple(a["expected_size"]) if a.get("expected_size") else None
    root = ctx.raw / a.get("root", "images_and_labels")
    for i in ids:
        path = root / f"{i}.tiff"
        with Image.open(path) as im:
            size = im.size
        if want and tuple(size) != want:
            raise AdapterError(f"freiburg_specular: {path.name} is {size[0]} x {size[1]}, expected {want[0]} x {want[1]} "
                               "(paper: 'All images were 260 pixels wide and 476 pixels high')")
        native, _ = labels[i]
        ctx.stats[f"class:{native}"] += 1
        yield ctx.record(path, path.relative_to(ctx.raw).as_posix(), split, group_override=i, labels=[native],
                         size=list(size))
