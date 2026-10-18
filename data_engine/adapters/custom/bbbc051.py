"""BBBC051 adapter (registry entry bbbc051, download_group bbbc051).

Layout (verified 2026-10-11): Images.zip was extracted into the raw root as F33/, F44/, F59/ (one folder per donor
kidney) plus a top-level __MACOSX/ and .DS_Store files (never read). Each donor folder holds one inner zip per class
folder (F33 and F44: 12, F59: 10; the names of adapter_args.folder_to_native), left compressed and read in place. Inside
<folder>.zip: <folder>/All_3D/object_<id>_<x>__<y>__<z>_1.tif is a 7 x 32 x 32 uint8 DAPI volume centred on one nucleus
together with its surroundings ('context'); <folder>/Mask_3D/ and <folder>/Mask_2D_Maximum/ hold the same nuclei masked
to the central one (about 2% fewer files; the 2D file equals the z maximum of the 3D mask); the CSVs are the flattened
voxel libraries, and a few PNGs are gating plots. All_3D holds 236,386 nuclei. No nucleus is in two class folders: object
ids repeat only across different source volumes (marker panels), always at other coordinates.

Rendering: the registry asks for one 2D rendering per nucleus, preferably the maximum projection with context (the best
2D input in the paper). Each record's image is the z maximum projection of the All_3D volume, upsampled by an integer
factor with bicubic interpolation to at least upsample_min_side px (32 -> 224 px; MMBU pads small images to 512, where a
raw 32 px crop would be a speck). Intensities are not windowed. Images are written once to
<raw>/_derived/maxproj_x<factor>/<donor>/<folder>/<object>.png.

Labels: class folder -> groundtruthlabels.txt class via adapter_args.folder_to_native (CD + CNT and CD_CNT -> 'CD / CNT',
CD45.0/.1/.2 -> 'CD 45', CD31_glom/CD31glom -> 'CD 31 glom', ...); an unlisted folder raises. Records keep the folder
name as 'class_folder'.

Split and groups: no official split, so every nucleus is official 'train'. Group = donor folder (split.group_key
patient_id; adapter_args group_from). The holdout is core's group hash with adapter_args.holdout_frac.

Cap: at most max_per_class_per_donor nuclei per (donor, class), chosen in sha1 order of their relative path. The choice
depends on names only, is made before any volume is read, and pools the folders of a merged class (CD with CNT, the
three CD45 subgroups) in their natural proportions.
"""
from __future__ import annotations

import hashlib
import io
import math
import os
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context

DONOR_RE = re.compile(r"^F\d+$")
SIDE = 32                                   # All_3D volumes are 7 x 32 x 32; other sizes are skipped and counted


def _factor(side: int, min_side: int, max_side: int) -> int:
    return max(1, min(math.ceil(min_side / side), max_side // side))


def _projection(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        frames = []
        for i in range(getattr(im, "n_frames", 1)):
            im.seek(i)
            frames.append(np.asarray(im.convert("L")))
    return np.max(np.stack(frames), axis=0)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    f2n = {str(k): v for k, v in a["folder_to_native"].items()}
    if a.get("view", "All_3D") != "All_3D" or a.get("projection", "max") != "max":
        raise AdapterError("bbbc051 adapter supports view 'All_3D' with projection 'max' only")
    min_side, max_side = int(a.get("upsample_min_side", 224)), int(a.get("upsample_max_side", 512))
    s = _factor(SIDE, min_side, max_side)
    out_root = ctx.raw / "_derived" / f"maxproj_x{s}"
    cap = a.get("max_per_class_per_donor")
    for donor_dir in sorted(p for p in ctx.raw.iterdir() if p.is_dir() and DONOR_RE.match(p.name)):
        donor = donor_dir.name
        pools: dict[str, list] = defaultdict(list)          # native -> [(sort key, rel, zip path, member, folder)]
        for zpath in sorted(donor_dir.glob("*.zip")):
            folder = zpath.stem
            if folder not in f2n:
                raise AdapterError(f"class folder {donor}/{folder} is not in adapter_args.folder_to_native")
            native = f2n[folder]
            with zipfile.ZipFile(zpath) as zf:
                pat = re.compile(rf"^{re.escape(folder)}/All_3D/object_[^/]+\.tif$")
                for member in zf.namelist():
                    if pat.match(member):
                        rel = f"{donor}/{zpath.name}/{member}"
                        pools[native].append((hashlib.sha1(rel.encode()).hexdigest(), rel, zpath, member, folder))
        for native in sorted(pools):
            items = sorted(pools[native])
            ctx.stats[f"nuclei:{donor}"] += len(items)
            if cap is not None and len(items) > int(cap):
                ctx.stats[f"capped:{donor}"] += len(items) - int(cap)
                items = items[:int(cap)]
            open_zips: dict[Path, zipfile.ZipFile] = {}
            try:
                for _, rel, zpath, member, folder in sorted(items, key=lambda t: t[1]):
                    split = ctx.official_split(rel)          # no official split: 'train' (split_default)
                    if not ctx.usable(split):
                        continue
                    ipath = out_root / donor / folder / f"{Path(member).stem}.png"
                    if not ipath.exists():
                        zf = open_zips.get(zpath) or open_zips.setdefault(zpath, zipfile.ZipFile(zpath))
                        proj = _projection(zf.read(member))
                        if proj.shape != (SIDE, SIDE):
                            ctx.stats[f"skip:unexpected_size:{proj.shape[1]}x{proj.shape[0]}"] += 1
                            continue
                        ipath.parent.mkdir(parents=True, exist_ok=True)
                        tmp = ipath.with_name(f".{ipath.stem}.{os.getpid()}.tmp.png")
                        Image.fromarray(proj).resize((SIDE * s, SIDE * s), Image.BICUBIC).save(tmp)
                        tmp.replace(ipath)
                    yield ctx.record(ipath, rel, split, labels=[native], size=[SIDE * s, SIDE * s], class_folder=folder)
            finally:
                for zf in open_zips.values():
                    zf.close()
