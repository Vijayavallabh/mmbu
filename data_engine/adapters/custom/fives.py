"""FIVES adapter (registry entries fives_diagnosis and fives_vessels, download_group fives).

Layout (member list of the figshare RAR, reviewed 2026-11-30; fetch_config fives.extract): only the official training
folder is extracted, <raw>/fives/<root>/Original/<n>_<L>.png (600 RGB PNGs, 2048 x 2048) and <root>/Ground truth/<same
name> (600 vessel masks, 2048 x 2048; RGB or RGBA with three equal channels and opaque alpha, grey values 0 / 255 only),
for n = 1..600 and the diagnosis letter L in label_values (A 1-150, D 151-300, G 301-450, N 451-600). The official test
folder, Quality Assessment.xlsx and Thumbs.db are never written (exclude globs), so every record is official 'train'.

Checks before any record is yielded: every name matches '<n>_<L>.png' with L in label_values, the Original and Ground truth
folders hold the same names, the per-class counts equal adapter_args.expected_counts and the numbers 1..N appear once each;
a folder named like a test, validation or Testing split below <raw> raises, so test material can never be read.

Corner black-out (adapter_args.corner_blackout, required): 399 of the 600 training photographs carry a burned-in white
Chinese character in the top-left corner, outside the circular field of view, cut off at the frame edge (probably the end
of a patient's name), and its presence follows the label (AMD 147 / 150, DR 120 / 150, glaucoma 127 / 150, normal 5 / 150;
measured 2026-11-30). As in DeepDRiD (coordinator decision 2026-10-24), EVERY yielded photograph gets the same treatment,
so a black corner is no cue: the top-left region outside the field of view is set to 0 by the deepdrid adapter's
CornerBlackout (same geometry rules, guard band and derived-file reuse; see data_engine/adapters/custom/deepdrid.py). The
derived copy is a JPEG q95 4:4:4 file below <raw>/_derived/corner_blackout/<key>/, named like the raw PNG with the suffix
.jpg; records keep the raw relpath (group, split and compact key unchanged) and `image` points to the derived file, so the
compact cache and every render see the black corner while the raw files stay untouched.

Modes (adapter_args.mode):
- diagnosis: one ungrounded record per photograph, label = label_values[L] (descriptor, Data Records).
- vessels: the Ground truth PNG's first channel >= mask_threshold is vessel; the 0/1 label map is written once to
  <raw>/_derived/masks/<n>_<L>.png (rewritten when the threshold changes) with mask_values {1: 'vessel'}. A mask whose size
  differs from its photograph raises. Two training masks are empty (447_G, 448_G: very dark photographs, measured
  2026-11-30); a photograph with an empty mask yields no vessels record (skip:empty_mask) and stays in fives_diagnosis.
  No box is derived: the vessels form one branching network.

Groups: the image (no patient id is released; split.notes). holdout_frac 0 (registry), so core's assign puts every record
on 'train'.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.deepdrid import CornerBlackout

NAME = re.compile(r"^(?P<n>\d+)_(?P<letter>[A-Z])\.png$")
SPLIT_DIR = re.compile(r"^(test|testing|val|valid|validation)$", re.I)


def _atomic_write(dst: Path, write) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp{dst.suffix}")
    write(tmp)
    os.replace(tmp, dst)


def _guard_no_split_dirs(raw: Path) -> None:
    """Refuse to run if any folder below <raw> is named like an official test or validation split (never extracted)."""
    for dirpath, dirnames, _ in os.walk(raw):
        for d in dirnames:
            if SPLIT_DIR.match(d):
                raise AdapterError(f"fives: {Path(dirpath, d)} looks like official test / validation material; it must "
                                   "not be extracted (fetch_config fives.extract.exclude)")


def scan(ctx: Context) -> list[tuple[str, int, str]]:
    """[(file name, n, native)] of the training photographs, after the layout checks in the module docstring."""
    a = ctx.args
    root = ctx.raw / a.get("root", "train")
    orig, gt = root / a.get("images_dir", "Original"), root / a.get("masks_dir", "Ground truth")
    if not orig.is_dir() or not gt.is_dir():
        raise AdapterError(f"fives: {orig} or {gt} is missing (extract the reviewed training members first)")
    _guard_no_split_dirs(ctx.raw)
    values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    names = sorted(p.name for p in orig.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    masks = sorted(p.name for p in gt.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    if names != masks:
        raise AdapterError(f"fives: Original and Ground truth differ: {sorted(set(names) ^ set(masks))[:5]}")
    out, numbers = [], Counter()
    for name in names:
        m = NAME.match(name)
        if not m or m["letter"] not in values:
            raise AdapterError(f"fives: unexpected file name {name!r} (expected <n>_<{'|'.join(sorted(values))}>.png)")
        out.append((name, int(m["n"]), values[m["letter"]]))
        numbers[int(m["n"])] += 1
    if sorted(numbers) != list(range(1, len(names) + 1)) or any(c != 1 for c in numbers.values()):
        raise AdapterError("fives: image numbers are not 1..N, each once")
    expected = a.get("expected_counts")
    if expected:
        got = Counter(native for _, _, native in out)
        if dict(got) != {k: int(v) for k, v in expected.items()}:
            raise AdapterError(f"fives: per-class counts {dict(got)} differ from expected_counts {expected}")
    return sorted(out, key=lambda t: t[1])


def vessel_map(src: Path, dst: Path, threshold: int) -> tuple[np.ndarray, tuple[int, int]]:
    """0/1 uint8 vessel map of one Ground truth PNG (first channel >= threshold), cached as dst; the cache is reused
    while its JSON sidecar matches the threshold and the source file's size and mtime."""
    meta = dst.with_suffix(".json")
    st = src.stat()
    want = {"threshold": threshold, "source": src.name, "src_bytes": st.st_size, "src_mtime_ns": st.st_mtime_ns}
    if dst.exists() and meta.exists():
        try:
            same = json.loads(meta.read_text()) == want
        except ValueError:
            same = False
        if same:
            with Image.open(dst) as m:
                lm = np.asarray(m)
            return lm, (lm.shape[1], lm.shape[0])
    with Image.open(src) as m:
        arr = np.asarray(m)
    grey = arr[..., 0] if arr.ndim == 3 else arr
    lm = (grey >= threshold).astype(np.uint8)
    _atomic_write(dst, lambda p: Image.fromarray(lm).save(p, format="PNG"))
    _atomic_write(meta, lambda p: p.write_text(json.dumps(want)))
    return lm, (lm.shape[1], lm.shape[0])


def derived_rel(rel: str) -> str:
    """The relpath under which CornerBlackout stores the JPEG copy of a raw PNG: same path, suffix .jpg."""
    return PurePosixPath(rel).with_suffix(".jpg").as_posix()


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in ("diagnosis", "vessels"):
        raise AdapterError(f"fives: adapter_args.mode must be diagnosis or vessels, not {mode!r}")
    if not a.get("corner_blackout"):
        raise AdapterError("fives: adapter_args.corner_blackout is required (burned-in corner text on 399 of the 600 "
                           "training photographs; module docstring)")
    root = ctx.raw / a.get("root", "train")
    orig, gt = root / a.get("images_dir", "Original"), root / a.get("masks_dir", "Ground truth")
    items = scan(ctx)
    split = "train"                                      # only the official train folder exists below <raw>
    if not ctx.usable(split):
        return
    blackout = CornerBlackout(ctx, a["corner_blackout"])
    threshold = int(a.get("mask_threshold", 128))
    for name, _n, native in items:
        raw_image = orig / name
        rel = raw_image.relative_to(ctx.raw).as_posix()
        image, size = blackout.apply(raw_image, derived_rel(rel))
        if mode == "diagnosis":
            ctx.stats[f"class:{native}"] += 1
            yield ctx.record(image, rel, split, labels=[native], size=size)
            continue
        lm, msize = vessel_map(gt / name, ctx.raw / "_derived" / "masks" / name, threshold)
        if list(msize) != list(size):
            raise AdapterError(f"fives: mask {name} is {msize}, its photograph {size}")
        if not lm.any():
            ctx.stats["skip:empty_mask"] += 1
            continue
        ctx.stats["vessel_masks"] += 1
        yield ctx.record(image, rel, split, mask=str(ctx.raw / "_derived" / "masks" / name), mask_values={"1": "vessel"},
                         mask_labels=["vessel"], labels=["vessel"], size=size)
