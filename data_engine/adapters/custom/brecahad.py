"""BreCaHAD adapter (registry entries brecahad_nuclei and brecahad_tubule; download_group brecahad). One module serves
both entries: adapter_args.class_keys maps every groundTruth JSON key to the entry's native label or to null, so each
entry emits only its own label space, and adapter_args.mode ('nuclei' | 'tubule') names the entry's crop set.

Layout (verified 2026-10-19) under <raw> = /home/prachh/work/mmbu/raw/brecahad (BreCaHAD.zip, figshare v3 file 14062469,
md5 9ca0562f20f9ec8f72666d77040a8392, extracted at the raw root):
  images/Case_<n>-<mm>.tif        162 fields, 8-bit RGB 1360 x 1024, LZW-compressed TIFF in every case (Case_1-6 only
                                  compress less, hence their larger files).
  groundTruth/Case_<n>-<mm>.json  162 files with the same stems. Every file holds exactly the seven keys of JSON_KEYS, each
                                  a list of {"x", "y"} centroids divided by the field width and height. README.md
                                  documents six classes 'mitosis, apoptosis, tumor, non_tumor, tubule, non_tubule'; the
                                  files store tubule / non_tubule as lumen / non_lumen, and non_mitosis is empty in all
                                  162. Totals mitosis 115, apoptosis 271, tumor 20,155, non_tumor 1,905, lumen 493,
                                  non_lumen 610 equal _downloads/annotation_details.xlsx (Mitosis, Apoptosis, Tumor nuclei,
                                  Non-tumor nuclei, Tubule, Non-tubule).
  groundTruth_display/*.png       the same fields with the annotations drawn on them. Never read here (label leakage); used
                                  once for QA, where points mapped with col = x * width, row = y * height fell on the
                                  drawn dots.
  README.md, LICENSE (Apache-2.0), _downloads/annotation_details.xlsx (per-class totals, read only for the check above).
There is no official split and no test material: every field is official 'train' (split_default).

Groups and holdout: group = 'Case_<n>' (adapter_args.group_from on the relpath 'images/Case_<n>-<mm>.tif#<key>/<i>'); one
case is taken as one patient (17 cases, 4-13 fields each). The train/holdout side is core's group hash under
holdout_namespace ('brecahad', the download group), so both entries hold out the same cases.

Records: one per kept point of an emitted key, labelled class_keys[key]. The image is the crop_side x crop_side crop of
the field centred on the point (top-left corner floor(col - side / 2 + 0.5), floor(row - side / 2 + 0.5)), upscaled with
bicubic interpolation by the integer factor that brings the side to at least display_min_side without passing
display_max_side (MMBU pads smaller images to 512 px, where a native 128 px crop would be a speck). Crops are written as
JPEG (jpeg_quality, 4:4:4) to <raw>/_derived/crops/<mode>_s<side>_x<factor>_q<quality>/<stem>/<key>_<i>.jpg by atomic
rename, rewritten on every run. A point is skipped when
  - its crop would cross the field border (skip:border:<key>);
  - a point of another key in ambiguity_keys lies closer than min_other_dist px (skip:ambiguous:<key>);
  - its key has a per-field cap max_per_image[key] and the cap is full, or an already chosen point of the same key in the
    field lies closer than min_spacing px (skip:cap:<key>). Candidates are visited in sha1 order of '<stem>:<key>:<i>',
    so the choice is deterministic and never depends on pixels;
  - with max_white_frac set: more than that share of the native crop's pixels have every RGB channel above white_min
    (default 200), i.e. the crop shows only empty space, e.g. the inside of a lumen or mucin pool much larger than the
    crop (skip:blank:<key>). The rule ignores the label.
Records carry 'point' ([col, row] in the field, px) and 'crop' ([x0, y0, side] in the field, px); count is None. No
counting windows are emitted: the fields are not exhaustively annotated (Case_12-01, for one, holds unannotated nuclei,
among them a clumped-chromatin cell in a clear halo near col 225, row 230), so a mitosis count per window is unreliable.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, image_size

JSON_KEYS = ("mitosis", "non_mitosis", "apoptosis", "tumor", "non_tumor", "lumen", "non_lumen")
MODES = ("nuclei", "tubule")
STEM_RE = re.compile(r"^(?P<case>Case_\d+)-\d+$")


def read_points(path: Path) -> dict[str, list[tuple[float, float]]]:
    """{key: [(x, y), ...]} from one groundTruth JSON (x, y = fractions of the field width and height). The file must
    hold exactly the keys of JSON_KEYS, each a list of {"x", "y"} points with both values in [0, 1]; anything else raises."""
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or set(data) != set(JSON_KEYS):
        got = sorted(data) if isinstance(data, dict) else type(data).__name__
        raise AdapterError(f"{path.name}: expected exactly the keys {list(JSON_KEYS)}, got {got}")
    out = {}
    for key in JSON_KEYS:
        if not isinstance(data[key], list):
            raise AdapterError(f"{path.name}: {key} is not a list")
        pts = []
        for p in data[key]:
            ok = isinstance(p, dict) and set(p) == {"x", "y"} and all(
                isinstance(p[c], (int, float)) and not isinstance(p[c], bool) and 0.0 <= p[c] <= 1.0 for c in "xy")
            if not ok:
                raise AdapterError(f"{path.name}: bad {key} point {p!r}")
            pts.append((float(p["x"]), float(p["y"])))
        out[key] = pts
    return out


def crop_origin(col: float, row: float, side: int, width: int, height: int) -> tuple[int, int] | None:
    """Top-left corner of the side x side crop centred on (col, row), or None when the crop would cross the border."""
    x0, y0 = math.floor(col - side / 2 + 0.5), math.floor(row - side / 2 + 0.5)
    if x0 < 0 or y0 < 0 or x0 + side > width or y0 + side > height:
        return None
    return x0, y0


def display_factor(side: int, min_side: int, max_side: int) -> int:
    """Smallest integer k >= 1 with side * k >= min_side, reduced while side * k > max_side."""
    k = max(1, math.ceil(min_side / side))
    while k > 1 and side * k > max_side:
        k -= 1
    return k


def check_class_keys(class_keys, natives: set[str]) -> dict[str, str]:
    """{JSON key: native} of the emitted keys. Every JSON key must be listed (native or null) and every native must be
    one of the entry's labels."""
    if not isinstance(class_keys, dict) or set(class_keys) != set(JSON_KEYS):
        raise AdapterError(f"class_keys must list exactly the JSON keys {list(JSON_KEYS)} (null = not emitted)")
    emit = {k: v for k, v in class_keys.items() if v is not None}
    bad = sorted(set(emit.values()) - natives)
    if bad or not emit:
        raise AdapterError(f"class_keys natives {bad or '(none)'} are not usable labels of this entry")
    return emit


def plan_field(stem: str, points: dict[str, list[tuple[float, float]]], width: int, height: int, args: dict
               ) -> tuple[list[dict], Counter]:
    """Crops of one field for the emitted keys (adapter_args class_keys, crop_side, ambiguity_keys, min_other_dist,
    max_per_image, min_spacing): [{key, index, col, row, x0, y0}] by key in JSON_KEYS order, then point index; plus
    point and skip counts."""
    side = int(args["crop_side"])
    emit = [k for k in JSON_KEYS if (args.get("class_keys") or {}).get(k)]
    amb = list(args.get("ambiguity_keys") or [])
    if set(amb) - set(JSON_KEYS):
        raise AdapterError(f"ambiguity_keys {sorted(set(amb) - set(JSON_KEYS))} are not JSON keys")
    min_other = float(args.get("min_other_dist", 0))
    caps = {k: int(v) for k, v in (args.get("max_per_image") or {}).items()}
    if set(caps) - set(emit):
        raise AdapterError(f"max_per_image keys {sorted(set(caps) - set(emit))} are not emitted keys")
    spacing = float(args.get("min_spacing", 0))
    px = {k: np.array([(x * width, y * height) for x, y in points[k]], dtype=np.float64).reshape(-1, 2)
          for k in JSON_KEYS}
    stats: Counter = Counter()
    out: list[dict] = []
    for key in emit:
        others = [px[k] for k in amb if k != key]
        others = np.concatenate(others) if others else np.zeros((0, 2))
        cands = []
        for i, (col, row) in enumerate(px[key].tolist()):
            stats[f"points:{key}"] += 1
            origin = crop_origin(col, row, side, width, height)
            if origin is None:
                stats[f"skip:border:{key}"] += 1
                continue
            if len(others) and np.hypot(others[:, 0] - col, others[:, 1] - row).min() < min_other:
                stats[f"skip:ambiguous:{key}"] += 1
                continue
            cands.append({"key": key, "index": i, "col": col, "row": row, "x0": origin[0], "y0": origin[1]})
        if key in caps:
            chosen: list[dict] = []
            for c in sorted(cands, key=lambda c: hashlib.sha1(f"{stem}:{key}:{c['index']}".encode()).hexdigest()):
                if len(chosen) >= caps[key] or any(
                        math.hypot(c["col"] - o["col"], c["row"] - o["row"]) < spacing for o in chosen):
                    stats[f"skip:cap:{key}"] += 1
                    continue
                chosen.append(c)
            cands = sorted(chosen, key=lambda c: c["index"])
        out += cands
    return out, stats


def white_fraction(crop: Image.Image, white_min: int) -> float:
    """Share of pixels whose smallest RGB channel exceeds white_min (empty glass, fat, mucin or lumen)."""
    a = np.asarray(crop.convert("RGB"))
    return float((a.min(axis=2) > white_min).mean())


def save_crop(crop: Image.Image, path: Path, factor: int, quality: int) -> None:
    """Upscale by `factor` (bicubic) and write as JPEG 4:4:4 by atomic rename."""
    if factor > 1:
        crop = crop.resize((crop.width * factor, crop.height * factor), Image.BICUBIC)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    crop.save(tmp, format="JPEG", quality=quality, subsampling=0)
    os.replace(tmp, path)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"unknown mode {mode!r} ({' or '.join(MODES)})")
    emit = check_class_keys(a.get("class_keys"), {lab["native"] for lab in ctx.entry["labels"]})
    side = int(a["crop_side"])
    factor = display_factor(side, int(a.get("display_min_side", side)), int(a.get("display_max_side", side)))
    quality = int(a.get("jpeg_quality", 95))
    max_white = a.get("max_white_frac")
    white_min = int(a.get("white_min", 200))
    ns = a.get("holdout_namespace")
    out_root = ctx.raw / "_derived" / "crops" / f"{mode}_s{side}_x{factor}_q{quality}"
    for js in sorted((ctx.raw / "groundTruth").glob("*.json")):
        m = STEM_RE.match(js.stem)
        if not m:
            raise AdapterError(f"unexpected annotation file name {js.name}")
        rel_img = f"images/{js.stem}.tif"
        split = ctx.official_split(rel_img)
        if not ctx.usable(split):
            continue
        tif = ctx.raw / rel_img
        if not tif.exists():
            ctx.stats["skip:missing_image"] += 1
            continue
        width, height = image_size(tif)
        plan, st = plan_field(js.stem, read_points(js), width, height, a)
        ctx.stats.update(st)
        ctx.stats["fields"] += 1
        if not plan:
            continue
        with Image.open(tif) as im:
            if im.mode != "RGB":
                raise AdapterError(f"{tif.name}: mode {im.mode}, expected 8-bit RGB")
            field = im.convert("RGB")
        for c in plan:
            crop = field.crop((c["x0"], c["y0"], c["x0"] + side, c["y0"] + side))
            if max_white is not None and white_fraction(crop, white_min) > float(max_white):
                ctx.stats[f"skip:blank:{c['key']}"] += 1
                continue
            path = out_root / js.stem / f"{c['key']}_{c['index']:04d}.jpg"
            save_crop(crop, path, factor, quality)
            ctx.stats["crops_written"] += 1
            rec = ctx.record(path, f"{rel_img}#{c['key']}/{c['index']}", split, labels=[emit[c["key"]]],
                             size=[side * factor, side * factor], point=[round(c["col"], 1), round(c["row"], 1)],
                             crop=[c["x0"], c["y0"], side])
            if rec["group"] != m.group("case"):
                raise AdapterError(f"group_from gave {rec['group']!r} for {rec['relpath']!r}, expected {m.group('case')!r}")
            if ns:          # hash under the shared namespace, so both BreCaHAD entries hold out the same cases
                rec["split"] = Context({"id": ns}, ctx.raw, ctx.work, a).assign(rec["group"])
            yield rec
