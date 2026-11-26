"""Bowen University colposcopy adapter (registry entry bowen_colposcopy, download_group bowen_colposcopy).

Layout (verified 2026-11-26 on the downloaded Mendeley Data v1 zip, sha256 11ca3393..., extracted by
data_engine.download with fetch_config bowen_colposcopy.extract.exclude ['*.DS_Store']) below
<raw>/Colposcopy_Data_In_Brief/:
  01_Normal/buth_NNN/    210 participant folders, 2,134 JPEGs
  02_Abnormal/buth_NNN/  122 participant folders, 1,222 JPEGs
Every image is a 640 x 480 RGB JPEG (the data article says 2048 x 1536: the Mendeley copy is downscaled, but complete:
3,356 images = article Table 2). Participant ids run buth_001-buth_345 with 13 numbers unused, so 332 women: the
article's 332 (210 + 122) is right and the Mendeley description's '345 individuals' is the highest folder number. No
participant folder occurs in both classes. Only two class folders exist (the Mendeley description names three
categories 'Normal, Precancerous, and Cancerous'; the files hold two), so the registry's two natives stand.
File names are '<p|po><k>[a-d].jpg' (p = before, po = after acetic acid; k = view 1-4, a few 5/7) with irregular
names such as 'p1(1).jpg', 'p.jpg', 'pb.jpg', '-2a.jpg' and 'buth_304.jpg'; they are not a label and are not parsed.
Each participant folder may also hold buth_NNN.txt (313 files, one participant has two): a free-text cervical
cytology result (Bethesda terms such as NILM, ASCUS, LSIL, HSIL / CIN II), which is NOT a registry label and is never
read here. Any other file type, a folder that is not buth_NNN, or a class folder other than class_dirs raises.

Labels: the class folder (adapter_args.class_dirs -> registry native 'Normal' / 'Abnormal'), a colposcopic impression.
Splits: no official split, so every image is official 'train' (nothing is test material; split_from omitted).
Groups: the participant folder 'buth_NNN' (about 10 images per woman, before and after acetic acid), so all images of a
woman stay on one side of core's group-hash holdout.
Duplicates: 35 files are byte-identical to another file of the same participant (34 groups, e.g. buth_161's
'p1(1).jpg' = 'p1.jpg', buth_228's 'p2.jpg' = 'po2.jpg'); one file per group is kept: a name without a '(n)' copy
suffix first, then sorted order (stat skip:byte_identical_duplicate). No file is byte-identical across participants
(checked 2026-11-26).
Counts: adapter_args.expected_counts gives the JPEG files per class folder before de-duplication and
expected_participants the folders per class; any difference raises (a partial or different archive).
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

PARTICIPANT = re.compile(r"^buth_\d{3}$")
COPY_SUFFIX = re.compile(r"\(\d+\)\.[A-Za-z]+$")          # 'p1(1).jpg': a browser-style copy of 'p1.jpg'
IMAGE_EXT = ".jpg"
TEXT_EXT = ".txt"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def keep_order(path: Path) -> tuple[bool, str]:
    """Sort key of a participant's images: names without a '(n)' copy suffix first, then by name, so that of two
    byte-identical files the original name is kept."""
    return bool(COPY_SUFFIX.search(path.name)), path.name


def scan(root: Path, class_dirs: dict[str, str]) -> dict[str, dict[str, list[Path]]]:
    """{class folder: {participant: [image paths in keep_order]}} from names only (no image is opened). Raises on a
    class folder not in class_dirs (or a missing one), a non-participant folder, a participant in two classes, or a
    file that is neither .jpg nor .txt."""
    found = sorted(p.name for p in root.iterdir())
    if found != sorted(class_dirs):
        raise AdapterError(f"bowen: {root} holds {found}, expected exactly the class folders {sorted(class_dirs)} "
                           f"(another class folder means the label space must be re-registered)")
    out: dict[str, dict[str, list[Path]]] = {}
    seen: dict[str, str] = {}
    for cls in sorted(class_dirs):
        out[cls] = {}
        for pdir in sorted((root / cls).iterdir()):
            if not pdir.is_dir() or not PARTICIPANT.match(pdir.name):
                raise AdapterError(f"bowen: unexpected entry {cls}/{pdir.name} (want buth_NNN folders only)")
            if pdir.name in seen:
                raise AdapterError(f"bowen: participant {pdir.name} in both {seen[pdir.name]} and {cls}")
            seen[pdir.name] = cls
            images = []
            for f in sorted(pdir.iterdir()):
                ext = f.suffix.lower()
                if not f.is_file() or ext not in (IMAGE_EXT, TEXT_EXT):
                    raise AdapterError(f"bowen: unexpected file {cls}/{pdir.name}/{f.name}")
                if ext == IMAGE_EXT:
                    images.append(f)
            out[cls][pdir.name] = sorted(images, key=keep_order)
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    root = ctx.raw / a.get("root", "Colposcopy_Data_In_Brief")
    if not root.is_dir():
        raise AdapterError(f"{root} not found; run `uv run python -m data_engine.download {ctx.entry['id']}`")
    class_dirs = {str(k): v for k, v in (a.get("class_dirs") or {}).items()}
    if not class_dirs:
        raise AdapterError("adapter_args.class_dirs is empty")
    layout = scan(root, class_dirs)
    exp_files = {str(k): int(v) for k, v in (a.get("expected_counts") or {}).items()}
    exp_people = {str(k): int(v) for k, v in (a.get("expected_participants") or {}).items()}
    for cls, people in layout.items():
        native = class_dirs[cls]
        n_files = sum(len(v) for v in people.values())
        if native in exp_files and n_files != exp_files[native]:
            raise AdapterError(f"bowen: {cls} holds {n_files} images, expected {exp_files[native]}")
        if native in exp_people and len(people) != exp_people[native]:
            raise AdapterError(f"bowen: {cls} holds {len(people)} participants, expected {exp_people[native]}")
        ctx.stats[f"participants:{native}"] += len(people)
    for cls in sorted(layout):
        native = class_dirs[cls]
        if native is None:
            raise AdapterError(f"bowen: class folder {cls} maps to no native")
        for pid, images in sorted(layout[cls].items()):
            if not images:
                ctx.stats["participant_without_images"] += 1
                continue
            hashes: set[str] = set()
            for img in images:
                rel = img.relative_to(ctx.raw).as_posix()
                split = ctx.official_split(rel)
                if not ctx.usable(split):
                    continue
                h = md5(img)
                if h in hashes:
                    ctx.stats["skip:byte_identical_duplicate"] += 1
                    continue
                hashes.add(h)
                with Image.open(img) as im:
                    size = [int(im.size[0]), int(im.size[1])]
                yield ctx.record(img, rel, split, labels=[native], size=size, group_override=pid)
