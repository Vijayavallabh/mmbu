"""S7 overlay-style stress test (docs/strategy_update_2026-12-04.md row S7: "Trigger for A1: any style costs >= 5 pts").

Our own held-out MSV-ID items only (v1cu items_f_f2, the filtered file; never a dev item). Every grounded row of the
item file (task "fine-grained classification (from detection)": one box drawn; "... (from segmentation)": one mask
drawn) is re-rendered from its clean source image in five styles, with the region and the stored geometry kept exactly.
Variant spec (fixed by the coordinator on 2026-12-07 before any S7 result existed):
  - every variant is drawn on the clean source image resized to the stored geometry (data_engine.harness_view
    storage_resize with ViewConfig(native_prob=0.0), as data_engine.msv.build_msv stores it) and saved as JPEG with
    quality q = random.Random("s7-q|" + id).randint(70, 95), the same q for all variants of a row; per-row thickness
    t = random.Random("s7-t|" + id).choice([1, 2, 2, 3, 4]) (box rows) or .choice([1, 2, 2, 3]) (mask rows);
  - control: the training distribution, data_engine.overlay.sample_box_style / sample_mask_style with
    random.Random("s7-control|" + id), drawn with data_engine.overlay.draw_boxes / draw_mask;
  - white (colour axis): box -> white rectangle outline of thickness t; mask -> white contour only
    (data_engine.overlay._contour(mask, t)), no fill;
  - dashed (line axis): the red outline (box, PIL's rectangle of width t, as draw_boxes draws it) or contour (mask,
    _contour(mask, t)), kept only on pixels where ((x // d) + (y // d)) % 2 == 0, d = max(4, round(0.02 * max(W, H)))
    of the stored image; no fill;
  - cyanfill (fill axis): cyan translucent fill, alpha 0.35 (data_engine.overlay.draw_mask's fill rule), of the box
    rectangle (every pixel PIL's filled rectangle covers; no outline) or of the mask (no contour);
  - yellowouter (partial-marking axis): box -> yellow corner brackets: the pixels of the width-t outline within the arm
    length max(3, round(0.25 * side)) of a corner along each side (side = the drawn rectangle's width for the top and
    bottom arms, its height for the left and right arms); mask -> a yellow band of width k = max(2, 2 * t) immediately
    outside the mask (dilation by a Euclidean disk of radius k minus the mask), mask pixels untouched.

Region reconstruction (the item rows store only the rendered JPEG). A row is matched to the record(s) of its dataset
(data_engine.adapters.core.iter_dataset, the compact cache) by build_msv's key sha1(f"{entry}|{relpath}|{kind}")[:16].
Excluded, counted by reason x dataset: record_not_found; not_holdout (the record's current split is not 'holdout', unless
the entry's role is msv_ood); size_mismatch (the clean image at storage geometry is not the stored JPEG's size); and the
region reasons: no_candidate (no box / mask label of the record renders to the row's answer), empty_mask, low_evidence,
ambiguous (several candidates the evidence cannot separate), no_background; whole datasets: no_registry_entry,
ledger_not_approved, records_unavailable (no compact cache and the adapter fails). Evidence: d = mean |stored - clean| over the
three channels of each pixel, averaged over a region. Box rows: candidates = the record's boxes whose label renders
(build_msv.label_variants(entry, label)[0]) to the answer (boxes PIL would refuse to draw, w or h < 1 px, are skipped; boxes
that PIL rasterizes to the same rectangle count once); the region of a candidate is the 3-px band centred on its rectangle
outline (the rectangle's boundary rows and columns, +-1 px); ratio = d(band) / d(background), background = the pixels
farther than 8 px (Chebyshev) from every candidate's region (all pixels outside the regions when fewer than 256 remain;
no_background when fewer than 256 remain then). Pick the largest ratio; excluded when it is < 2.0, or with more than one
candidate when best / second < 1.5. Mask rows: one candidate per record label that renders to the answer, its mask at
the stored geometry (build_msv: _resize_mask(_region_mask(r, {label}, raw size), stored size)); region = the mask plus
its 3-px contour band (the 3x3 dilation of _contour(mask, 1)); background and selection as for boxes with the cut 1.5
(and best / second >= 1.5 when several labels render to the answer). Every row's evidence numbers go to
<out>/evidence.jsonl.

Outputs (umask 077): <out>/<variant>/items.jsonl for the five variants: rows identical to the base row except "image" ->
<out>/<variant>/images/<dataset_id>/<key>.jpg, plus "s7": {variant, kind, thickness, jpeg_q, style}; ids unchanged.
<out>/<variant>/msv_source.json records the filtered source (eval.msv.write_provenance), so run_official reads each
variant as a derived MSV set. <out>/build_report.json: input sha256, code commit, counts (base, built, excluded by
reason x dataset), evidence quantiles, per-variant counts, the style spec.

  # 1. CPU build
  uv run python -m eval.overlay_stress build --items /home/prachh/work/mmbu/msv/v1cu/items_f_f2.jsonl \
      --out /home/prachh/work/mmbu/scratch/s7
  # 2. GPU, Pass 1 only (no --meta-items / --meta-out: Pass 2 is skipped), per run and variant
  source envs/train/env.sh && CUDA_VISIBLE_DEVICES=<gpu> uv run --project envs/train --no-sync \
      python -m eval.harness_replica.run_official --model /home/prachh/work/mmbu/ckpt/<run>/export \
      --items /home/prachh/work/mmbu/scratch/s7/<variant>/items.jsonl \
      --out /home/prachh/work/mmbu/eval/<run>/official_s7_<variant>/preds.jsonl
  # 3. judge prompts never judged (S7 variants and the 'original' predictions eval/<run>/official_v1cu_f restricted to
  #    the built ids), then the local judge, then the report (refused while a verdict is missing)
  uv run python -m eval.overlay_stress pending --runs R1 [R2 ...] [--verdicts req.jsonl,verdicts.jsonl ...] --out p.jsonl
  uv run python -m eval.overlay_stress report --runs R1 [R2 ...] --verdicts p.jsonl,v.jsonl ... [--out report.json]

Scoring is proxy_score.py's (scratch/coordinator): official parser (strict, last JSON object), normalized exact or
documented-synonym match, else the local judge's verdict looked up by the exact judge prompt; the verdict cache holds
the run's stored judge pairs (eval.strict_rescore.build_cache), its strict/ and strict_1205/ pairs and the --verdicts
pairs. S7 rule: cost(v) = Pass-1 strict accuracy(control) - accuracy(v), paired over the ids every reported variant
predicted (all of them built ids); tripped iff any stress variant's overall cost point estimate is >= 0.05; kind cells
(box / mask) with cost >= 0.05 and a paired 95% CI lower bound > 0 are flags. fidelity = acc(control) - acc(original).
Bootstrap: 4,000 draws, items resampled, a fixed seed per cell. Aggregates only; the items are our own validation data.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from data_engine.guard import assert_not_quarantined
from data_engine.overlay import OverlayStyle, _contour, draw_boxes, draw_mask, sample_box_style, sample_mask_style

ITEMS = Path("/home/prachh/work/mmbu/msv/v1cu/items_f_f2.jsonl")
S7_ROOT = Path("/home/prachh/work/mmbu/scratch/s7")
RAW_ROOT = Path("/home/prachh/work/mmbu/raw")
REPO = Path(__file__).resolve().parents[1]
VARIANTS = ("control", "white", "dashed", "cyanfill", "yellowouter")
STRESS = VARIANTS[1:]
REPORTED = ("original",) + VARIANTS
KINDS = ("box", "mask")
TASK_KIND = {"fine-grained classification (from detection)": "box",
             "fine-grained classification (from segmentation)": "mask"}
BUILD_KIND = {"box": "grounded_box", "mask": "grounded_mask"}      # data_engine.msv.build_msv task kinds (item key)
THICKNESS = {"box": (1, 2, 2, 3, 4), "mask": (1, 2, 2, 3)}
WHITE, RED, CYAN, YELLOW = (255, 255, 255), (255, 0, 0), (0, 255, 255), (255, 255, 0)
CYAN_ALPHA = 0.35
MIN_RATIO = {"box": 2.0, "mask": 1.5}
MIN_SEP = 1.5
BG_MARGIN = 8
MIN_BG_PX = 256
TRIGGER = 0.05
N_BOOT = 4000
QUANTILES = (0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)
REASONS = ("record_not_found", "not_holdout", "size_mismatch", "no_candidate", "empty_mask", "low_evidence", "ambiguous",
           "no_background", "no_registry_entry", "ledger_not_approved", "records_unavailable")
STYLE_SPEC = {
    "fixed": "by the coordinator on 2026-12-07, before any S7 result existed (docs/strategy_update_2026-12-04.md row S7)",
    "common":"clean source image at the stored geometry (storage_resize, ViewConfig(native_prob=0.0)); JPEG quality "
              "q = random.Random('s7-q|'+id).randint(70, 95), one q per row; t = random.Random('s7-t|'+id)"
              ".choice([1,2,2,3,4]) for box rows, .choice([1,2,2,3]) for mask rows",
    "control": "data_engine.overlay.sample_box_style / sample_mask_style with random.Random('s7-control|'+id), drawn with "
               "draw_boxes / draw_mask (the training distribution)",
    "white": "box: white (255,255,255) rectangle outline of thickness t (draw_boxes); mask: white _contour(mask, t), no fill",
    "dashed": "red (255,0,0) outline of thickness t (box: PIL rectangle of width t; mask: _contour(mask, t)) kept only "
              "where ((x // d) + (y // d)) % 2 == 0, d = max(4, round(0.02 * max(W, H))); no fill",
    "cyanfill": "cyan (0,255,255) fill, alpha 0.35 (draw_mask fill rule), of the box rectangle (PIL filled rectangle, no "
                "outline) or of the mask (no contour)",
    "yellowouter": "box: yellow (255,255,0) corner brackets = outline pixels (width t) within max(3, round(0.25 * side)) "
                   "of a corner along each side (side = drawn rectangle width for top/bottom arms, height for left/right "
                   "arms); mask: yellow band of width k = max(2, 2t) outside the mask (Euclidean dilation by k minus the "
                   "mask), mask pixels untouched",
}


# --- per-row parameters -----------------------------------------------------------------------------------------------
def row_kind(row: dict) -> str | None:
    """'box' / 'mask' for a grounded row (one box / one mask drawn), else None."""
    return TASK_KIND.get(str(row.get("task", "")).split("|")[0].strip())


def item_key(entry_id: str, relpath: str, kind: str) -> str:
    """data_engine.msv.build_msv's image key (the item id is f'{entry_id}-{key}')."""
    return hashlib.sha1(f"{entry_id}|{relpath}|{BUILD_KIND[kind]}".encode()).hexdigest()[:16]


def jpeg_quality(item_id: str) -> int:
    return random.Random("s7-q|" + item_id).randint(70, 95)


def stress_thickness(item_id: str, kind: str) -> int:
    return random.Random("s7-t|" + item_id).choice(THICKNESS[kind])


def control_style(item_id: str, kind: str) -> OverlayStyle:
    rng = random.Random("s7-control|" + item_id)
    return sample_box_style(rng) if kind == "box" else sample_mask_style(rng)


def dash_period(size: tuple[int, int]) -> int:
    return max(4, round(0.02 * max(size)))


# --- geometry (PIL's own rasterization, as data_engine.overlay.draw_boxes draws) -------------------------------------
def rect_xy(box) -> list[float]:
    x, y, w, h = box
    return [x, y, x + w - 1, y + h - 1]


def drawable(box) -> bool:
    """PIL refuses a rectangle with x1 < x0 or y1 < y0, so build_msv could not have drawn such a box."""
    x0, y0, x1, y1 = rect_xy(box)
    return x1 >= x0 and y1 >= y0


def _raster(size: tuple[int, int], **kw) -> np.ndarray:
    xy = kw.pop("xy")
    im = Image.new("L", size, 0)
    ImageDraw.Draw(im).rectangle(xy, **kw)
    return np.asarray(im) > 0


def box_fill(box, size: tuple[int, int]) -> np.ndarray:
    """Pixels of PIL's filled rectangle for the box (the rectangle interior, boundary included)."""
    return _raster(size, xy=rect_xy(box), fill=255)


def box_outline(box, size: tuple[int, int], t: int) -> np.ndarray:
    """Pixels draw_boxes paints for the box at thickness t."""
    return _raster(size, xy=rect_xy(box), outline=255, width=t)


def bounds(m: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(m)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(xs) else None


def checker(size: tuple[int, int], d: int) -> np.ndarray:
    yy, xx = np.indices((size[1], size[0]))
    return ((xx // d) + (yy // d)) % 2 == 0


def corner_brackets(box, size: tuple[int, int], t: int) -> tuple[np.ndarray, tuple[int, int]]:
    """(pixels, (horizontal arm, vertical arm)): the width-t outline near the four corners."""
    o = box_outline(box, size, t)
    b = bounds(box_fill(box, size))
    if b is None:
        return np.zeros_like(o), (0, 0)
    x0, y0, x1, y1 = b
    aw, ah = max(3, round(0.25 * (x1 - x0 + 1))), max(3, round(0.25 * (y1 - y0 + 1)))
    yy, xx = np.indices(o.shape)
    horiz = (yy < y0 + t) | (yy > y1 - t)
    vert = (xx < x0 + t) | (xx > x1 - t)
    near_x = (xx - x0 < aw) | (x1 - xx < aw)
    near_y = (yy - y0 < ah) | (y1 - yy < ah)
    return o & ((horiz & near_x) | (vert & near_y)), (aw, ah)


def outer_band(mask: np.ndarray, k: int) -> np.ndarray:
    """Pixels outside the mask whose Euclidean distance to it is <= k."""
    from scipy.ndimage import distance_transform_edt
    m = np.asarray(mask, bool)
    if not m.any():
        return np.zeros_like(m)
    return ~m & (distance_transform_edt(~m) <= k)


def paint(img: Image.Image, sel: np.ndarray, color) -> Image.Image:
    arr = np.array(img.convert("RGB"))
    arr[sel] = color
    return Image.fromarray(arr)


def render_variant(clean: Image.Image, kind: str, region, variant: str, item_id: str) -> tuple[Image.Image, dict]:
    """(image, s7 fields thickness/style) of one variant. region: [x, y, w, h] in the stored frame (box) or a bool mask
    of the stored size (mask)."""
    size = clean.size
    t = stress_thickness(item_id, kind)
    if variant == "control":
        st = control_style(item_id, kind)
        img = draw_boxes(clean, [region], st) if kind == "box" else draw_mask(clean, region, st)
        style = {"color": list(st.color), "mode": st.mode}
        if kind == "mask":
            style["alpha"] = round(st.alpha, 6)
        return img, {"thickness": st.thickness, "style": style}
    if variant == "white":
        if kind == "box":
            return draw_boxes(clean, [region], OverlayStyle(WHITE, t, "outline", 1.0)), \
                {"thickness": t, "style": {"color": list(WHITE), "mode": "outline"}}
        return paint(clean, _contour(region, t), WHITE), {"thickness": t, "style": {"color": list(WHITE), "mode": "contour"}}
    if variant == "dashed":
        d = dash_period(size)
        line = box_outline(region, size, t) if kind == "box" else _contour(region, t)
        mode = "dashed outline" if kind == "box" else "dashed contour"
        return paint(clean, line & checker(size, d), RED), {"thickness": t, "style": {"color": list(RED), "mode": mode,
                                                                                       "dash_px": d}}
    if variant == "cyanfill":
        sel = box_fill(region, size) if kind == "box" else np.asarray(region, bool)
        return draw_mask(clean, sel, OverlayStyle(CYAN, t, "fill", CYAN_ALPHA)), \
            {"thickness": None, "style": {"color": list(CYAN), "mode": "fill", "alpha": CYAN_ALPHA}}
    if variant == "yellowouter":
        if kind == "box":
            sel, arms = corner_brackets(region, size, t)
            return paint(clean, sel, YELLOW), {"thickness": t, "style": {"color": list(YELLOW), "mode": "corner brackets",
                                                                         "arm_px": list(arms)}}
        k = max(2, 2 * t)
        return paint(clean, outer_band(region, k), YELLOW), \
            {"thickness": t, "style": {"color": list(YELLOW), "mode": "outer band", "band_px": k}}
    raise ValueError(f"unknown variant {variant!r}")


def encode_jpeg(img: Image.Image, q: int) -> bytes:
    """As build_msv._store: RGB, JPEG at quality q (PIL defaults otherwise)."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=q)
    return buf.getvalue()


# --- evidence ---------------------------------------------------------------------------------------------------------
def diff_map(stored: np.ndarray, clean: np.ndarray) -> np.ndarray:
    """Per pixel mean |stored - clean| over the three channels (a region mean of it = the mean over all channels)."""
    return np.abs(stored.astype(np.int16) - clean.astype(np.int16)).mean(axis=2)


def rect_band(b: tuple[int, int, int, int], shape: tuple[int, int]) -> np.ndarray:
    """3-px band centred on the rectangle outline: its boundary rows and columns, +-1 px (clipped to the image)."""
    h, w = shape
    x0, y0, x1, y1 = b
    m = np.zeros((h, w), bool)
    xa, xb, ya, yb = max(0, x0 - 1), min(w, x1 + 2), max(0, y0 - 1), min(h, y1 + 2)
    for yc in (y0, y1):
        m[max(0, yc - 1):min(h, yc + 2), xa:xb] = True
    for xc in (x0, x1):
        m[ya:yb, max(0, xc - 1):min(w, xc + 2)] = True
    return m


def mask_region(mask: np.ndarray) -> np.ndarray:
    """The mask plus its 3-px contour band (the 3x3 dilation of its 1-px contour)."""
    from scipy.ndimage import binary_dilation
    m = np.asarray(mask, bool)
    return m | binary_dilation(_contour(m, 1), structure=np.ones((3, 3), bool))


def background(sel: np.ndarray) -> tuple[np.ndarray, bool]:
    """(pixels farther than BG_MARGIN px from sel, True), or (pixels outside sel, False) when fewer than MIN_BG_PX
    remain with the margin."""
    from scipy.ndimage import maximum_filter
    near = maximum_filter(sel.astype(np.uint8), size=2 * BG_MARGIN + 1, mode="constant") > 0
    bg = ~near
    if bg.sum() >= MIN_BG_PX:
        return bg, True
    return ~sel, False


def choose(ratios: list[float], min_ratio: float, min_sep: float = MIN_SEP) -> tuple[int | None, str, float | None]:
    """(index of the drawn candidate or None, exclusion reason, best / second)."""
    order = sorted(range(len(ratios)), key=lambda i: -ratios[i])
    best = ratios[order[0]]
    sep = None
    if len(ratios) > 1:
        second = ratios[order[1]]
        sep = best / second if second > 0 else float("inf")
    if best < min_ratio:
        return None, "low_evidence", sep
    if sep is not None and sep < min_sep:
        return None, "ambiguous", sep
    return order[0], "", sep


def region_mask(region, shape: tuple[int, int]) -> np.ndarray:
    """A candidate's evidence region: a bool mask, or rectangle bounds (x0, y0, x1, y1) -> its 3-px outline band (built
    on demand: a record can hold hundreds of same-label boxes)."""
    return rect_band(region, shape) if isinstance(region, tuple) else region


def evidence(stored: np.ndarray, cleans: list[np.ndarray], regions: list, owners: list[int], kind: str) -> dict:
    """Ratios of the candidates (region i belongs to the clean image cleans[owners[i]]) and the selection."""
    shape = stored.shape[:2]
    union = np.zeros(shape, bool)
    for r in regions:
        union |= region_mask(r, shape)
    bg, margin = background(union)
    n_bg = int(bg.sum())
    if n_bg < MIN_BG_PX:
        return {"status": "no_background", "n_candidates": len(regions), "bg_px": n_bg, "bg_margin": margin}
    diffs = [diff_map(stored, c) for c in cleans]
    dens = [float(d[bg].mean()) for d in diffs]
    nums, sizes = [], []
    for r, o in zip(regions, owners):
        m = region_mask(r, shape)
        nums.append(float(diffs[o][m].mean()))
        sizes.append(int(m.sum()))
    ratios = [n / max(dens[o], 1e-6) for n, o in zip(nums, owners)]
    i, why, sep = choose(ratios, MIN_RATIO[kind])
    best = max(range(len(ratios)), key=lambda j: ratios[j])
    ev = {"n_candidates": len(regions), "ratios": [round(x, 4) for x in sorted(ratios, reverse=True)[:20]],
          "best_ratio": round(ratios[best], 4), "sep": None if sep is None else round(min(sep, 1e9), 4),
          "num": round(nums[best], 4), "den": round(dens[owners[best]], 4), "bg_px": n_bg, "bg_margin": margin,
          "region_px": sizes[best]}
    if i is None:
        return {"status": why, **ev}
    return {"status": "ok", "chosen": i, **ev}


# --- records and rows -------------------------------------------------------------------------------------------------
def match_records(rows: list[dict], records, entry_id: str) -> dict[str, list[dict]]:
    """row id -> the records whose build_msv key (relpath, the row's kind) gives that id."""
    want = defaultdict(set)
    for r in rows:
        want[row_kind(r)].add(r["id"])
    out = defaultdict(list)
    for rec in records:
        for kind, ids in want.items():
            i = f"{entry_id}-{item_key(entry_id, rec['relpath'], kind)}"
            if i in ids:
                out[i].append(rec)
    return out


def _clean(rec: dict):
    from data_engine.harness_view import ViewConfig, storage_resize
    from data_engine.render import load_image
    assert_not_quarantined(rec["image"])
    img = load_image(rec["image"])
    raw_size = img.size
    boxes = [tuple(b) for b in rec.get("boxes") or []]
    clean, sboxes = storage_resize(img, boxes, ViewConfig(native_prob=0.0), random.Random(0))   # deterministic
    return clean.convert("RGB"), sboxes, raw_size


def _candidates(kind: str, row: dict, rec: dict, entry: dict, clean: Image.Image, sboxes, raw_size,
                seen: set) -> tuple[list, int]:
    """([(evidence region, region to draw, description)], labels rendering to the answer) of one record. Box rows: a
    box PIL would refuse to draw or that falls off the image is no candidate, and boxes PIL rasterizes to the same
    rectangle count once; mask rows: an empty mask is no candidate, and identical masks count once."""
    from data_engine.msv.build_msv import label_variants
    from data_engine.render import _region_mask, _resize_mask
    out, hits = [], 0
    if kind == "box":
        for i, lab in enumerate(rec.get("box_labels") or []):
            if label_variants(entry, lab)[0] != row["answer"]:
                continue
            hits += 1
            if not drawable(sboxes[i]):
                continue
            b = bounds(box_fill(sboxes[i], clean.size))
            if b is None or b in seen:
                continue
            seen.add(b)
            out.append((b, list(sboxes[i]), {"box": [round(v, 3) for v in sboxes[i]], "label": lab, "rect": list(b)}))
        return out, hits
    present = sorted(set(rec.get("mask_labels") or [s["label"] for s in rec.get("segments") or []]))
    for lab in present:
        if label_variants(entry, lab)[0] != row["answer"]:
            continue
        hits += 1
        if rec.get("mask"):
            assert_not_quarantined(rec["mask"])
        m = _resize_mask(_region_mask(rec, {lab}, raw_size), clean.size)
        if not m.any():
            continue
        h = hashlib.sha1(np.packbits(m).tobytes() + str(m.shape).encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append((mask_region(m), m, {"label": lab, "mask_px": int(m.sum())}))
    return out, hits


def process_row(row: dict, kind: str, recs: list[dict], entry: dict, out: Path | None) -> dict:
    """Reconstruct the row's region and (out given) write its five variants. Returns {id, dataset_id, kind, status,
    reason?, evidence, rows?}."""
    res = {"id": row["id"], "dataset_id": row["dataset_id"], "kind": kind, "n_records": len(recs)}
    if not recs:
        return {**res, "status": "excluded", "reason": "record_not_found"}
    ood = entry.get("role") == "msv_ood"
    recs = [r for r in recs if ood or r.get("split") == "holdout"]
    if not recs:
        return {**res, "status": "excluded", "reason": "not_holdout"}
    assert_not_quarantined(row["image"])
    with Image.open(row["image"]) as im:
        stored_size = im.size
        stored = np.asarray(im.convert("RGB"))
    cleans, imgs, regions, draws, desc, owners, seen, sizes, hits = [], [], [], [], [], [], set(), [], 0
    for rec in recs:
        clean, sboxes, raw_size = _clean(rec)
        sizes.append(list(clean.size))
        if clean.size != stored_size:
            continue
        cands, h = _candidates(kind, row, rec, entry, clean, sboxes, raw_size, seen)
        hits += h
        if cands:
            owners += [len(cleans)] * len(cands)
            cleans.append(np.asarray(clean))
            imgs.append(clean)
            for reg, drw, dsc in cands:
                regions.append(reg)
                draws.append(drw)
                desc.append(dsc)
    res["stored_size"] = list(stored_size)
    if not any(s == list(stored_size) for s in sizes):
        return {**res, "status": "excluded", "reason": "size_mismatch", "clean_sizes": sizes}
    if not regions:
        why = "empty_mask" if kind == "mask" and hits else "no_candidate"
        return {**res, "status": "excluded", "reason": why, "label_hits": hits}
    ev = evidence(stored, cleans, regions, owners, kind)
    res["evidence"] = ev
    if ev["status"] != "ok":
        return {**res, "status": "excluded", "reason": ev["status"]}
    i = ev["chosen"]
    res["region"] = desc[i]
    if out is None:
        return {**res, "status": "built"}
    clean, region = imgs[owners[i]], draws[i]
    key = row["id"][len(row["dataset_id"]) + 1:]
    q = jpeg_quality(row["id"])
    rows = {}
    for v in VARIANTS:
        img, s7 = render_variant(clean, kind, region, v, row["id"])
        path = out / v / "images" / row["dataset_id"] / f"{key}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(encode_jpeg(img, q))
        rows[v] = {**row, "image": str(path), "s7": {"variant": v, "kind": kind, "thickness": s7["thickness"],
                                                     "jpeg_q": q, "style": s7["style"]}}
    return {**res, "status": "built", "rows": rows}


def dataset_records(entry: dict, raw_root: Path, work_root: Path, stats: Counter) -> tuple[list[dict], str, Path | None]:
    """(records, source, work dir to delete): the compact cache; the adapter on raw files ('auto', with a work dir
    under work_root) only when no compact cache matches the entry's configuration."""
    from data_engine.adapters.core import AdapterError, iter_dataset
    from data_engine.download import raw_dir
    rd = raw_dir(entry, raw_root)
    try:
        return list(iter_dataset(entry, rd, None, stats, source="compact")), "compact", None
    except AdapterError:
        pass
    work = work_root / entry["id"]
    created = not work.exists()
    try:
        recs = list(iter_dataset(entry, rd, work, stats, source="auto"))
    except Exception as e:                            # no records: every row of the entry is excluded, the error kept
        if created and work.exists():
            shutil.rmtree(work)
        return [], f"unavailable: {type(e).__name__}: {e}"[:300], None
    return recs, "auto", work if created else None


def _dataset_job(args) -> dict:
    entry, rows, out, raw_root, work_root = args
    stats = Counter()
    recs, source, work = dataset_records(entry, Path(raw_root), Path(work_root), stats)
    try:
        if source.startswith("unavailable"):
            results = [{"id": r["id"], "dataset_id": r["dataset_id"], "kind": row_kind(r), "status": "excluded",
                        "reason": "records_unavailable"} for r in rows]
        else:
            matched = match_records(rows, recs, entry["id"])
            results = [process_row(r, row_kind(r), matched.get(r["id"], []), entry, Path(out)) for r in rows]
    finally:
        if work is not None and work.exists():
            shutil.rmtree(work)                       # the extraction work dir this build created
    return {"dataset_id": entry["id"], "source": source, "records": len(recs), "results": results,
            "adapter_stats": {k: v for k, v in stats.items() if k in ("records", "compact_cache", "invalid_records")}}


# --- build ------------------------------------------------------------------------------------------------------------
def code_commit() -> dict:
    def git(*a):
        return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
    rel = Path(__file__).resolve().relative_to(REPO).as_posix()
    return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "module_dirty": bool(git("status", "--porcelain", "--", rel))}


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def quantiles(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    a = np.asarray(xs, float)
    return {"n": len(xs), **{f"q{int(round(q * 100)):02d}": round(float(np.quantile(a, q)), 4) for q in QUANTILES}}


def build(items: Path, out: Path, workers: int = 8, force: bool = False, raw_root: Path = RAW_ROOT,
          datasets: list[str] | None = None) -> dict:
    old = os.umask(0o077)                                # every file and directory of the build: owner only
    try:
        return _build(Path(items), Path(out), workers, force, Path(raw_root), datasets)
    finally:
        os.umask(old)


def _build(items: Path, out: Path, workers: int, force: bool, raw_root: Path, datasets: list[str] | None) -> dict:
    from data_engine.registry.ledger import load_entries, load_ledger
    from eval.msv import is_filtered, resolve, write_provenance
    assert_not_quarantined(str(items))
    src = resolve(Path(items))                           # a raw MSV name -> its filtered copy; refused without one
    assert_not_quarantined(str(src))
    if not is_filtered(src):
        raise SystemExit(f"{src}: S7 sets are built only from a filtered MSV file (<stem>_f2.jsonl)")
    owned = [out / v for v in VARIANTS] + [out / "build_report.json", out / "evidence.jsonl"]
    if any(p.exists() for p in owned):
        if not force:
            raise SystemExit(f"{out} already holds an S7 build; pass --force to replace it")
        for p in owned:
            shutil.rmtree(p) if p.is_dir() else p.unlink(missing_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    sha = file_sha256(src)
    rows = [json.loads(line) for line in open(src) if line.strip()]
    base = [r for r in rows if row_kind(r)]
    if datasets:
        base = [r for r in base if r["dataset_id"] in set(datasets)]
    by_ds = defaultdict(list)
    for r in base:
        by_ds[r["dataset_id"]].append(r)
    entries, ledger = load_entries(), load_ledger()
    results, jobs, sources = {}, [], {}
    for ds, rs in by_ds.items():
        why = "no_registry_entry" if ds not in entries else \
            None if (ledger.get(ds) or {}).get("status") == "approved" else "ledger_not_approved"
        if why:
            for r in rs:
                results[r["id"]] = {"id": r["id"], "dataset_id": ds, "kind": row_kind(r), "status": "excluded",
                                    "reason": why}
            continue
        jobs.append((entries[ds], rs, str(out), str(raw_root), str(out / "work")))
    jobs.sort(key=lambda j: -len(j[1]))
    with ProcessPoolExecutor(max(1, workers), initializer=os.umask, initargs=(0o077,)) as ex:
        for done in ex.map(_dataset_job, jobs):
            sources[done["dataset_id"]] = {"source": done["source"], "records": done["records"], **done["adapter_stats"]}
            for res in done["results"]:
                results[res["id"]] = res
            print(f"{done['dataset_id']}: {sum(r['status'] == 'built' for r in done['results'])}/{len(done['results'])} "
                  f"built ({done['source']})", flush=True)
    if (out / "work").exists() and not any((out / "work").iterdir()):
        (out / "work").rmdir()
    built = [results[r["id"]] for r in base if results[r["id"]]["status"] == "built"]
    for v in VARIANTS:
        (out / v).mkdir(parents=True, exist_ok=True)
        with open(out / v / "items.jsonl", "w") as f:
            f.writelines(json.dumps(res["rows"][v]) + "\n" for res in built)
        write_provenance(out / v, {"items.jsonl": src}, "eval.overlay_stress.build")
    with open(out / "evidence.jsonl", "w") as f:
        for r in base:
            res = {k: v for k, v in results[r["id"]].items() if k != "rows"}
            f.write(json.dumps(res) + "\n")
    report = build_report(src, sha, base, results, sources, out)
    (out / "build_report.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def build_report(src: Path, sha: str, base: list[dict], results: dict, sources: dict, out: Path) -> dict:
    res = [results[r["id"]] for r in base]
    built = [r for r in res if r["status"] == "built"]
    excl = defaultdict(Counter)
    for r in res:
        if r["status"] == "excluded":
            excl[r["reason"]][r["dataset_id"]] += 1
    if set(excl) - set(REASONS):
        raise ValueError(f"unknown exclusion reasons {sorted(set(excl) - set(REASONS))}")
    ev = {}
    for kind in KINDS:
        ev[kind] = {"built_best_ratio": quantiles([r["evidence"]["best_ratio"] for r in built if r["kind"] == kind]),
                    "evaluated_best_ratio": quantiles([r["evidence"]["best_ratio"] for r in res
                                                       if r["kind"] == kind and "best_ratio" in r.get("evidence", {})]),
                    "built_sep_multi_candidate": quantiles([r["evidence"]["sep"] for r in built if r["kind"] == kind
                                                            and r["evidence"]["sep"] is not None]),
                    "built_multi_candidate": sum(r["kind"] == kind and r["evidence"]["n_candidates"] > 1 for r in built),
                    "built_bg_without_margin": sum(r["kind"] == kind and not r["evidence"]["bg_margin"] for r in built),
                    # numerator (region) and denominator (background: JPEG and re-render noise floor) in grey levels
                    "built_num": quantiles([r["evidence"]["num"] for r in built if r["kind"] == kind]),
                    "built_den": quantiles([r["evidence"]["den"] for r in built if r["kind"] == kind])}
    per_variant = {}
    for v in VARIANTS:
        s7 = [res_["rows"][v]["s7"] for res_ in built]
        per_variant[v] = {"rows": len(s7), "by_kind": dict(Counter(x["kind"] for x in s7)),
                          "thickness": {k: dict(sorted(Counter(str(x["thickness"]) for x in s7 if x["kind"] == k).items()))
                                        for k in KINDS},
                          "style_modes": dict(Counter(f"{x['kind']}:{x['style']['mode']}:{tuple(x['style']['color'])}"
                                                      for x in s7))}
    qs = [res_["rows"]["control"]["s7"]["jpeg_q"] for res_ in built]
    return {
        "items_source": str(src), "input_sha256": sha, "code": code_commit(), "out": str(out),
        "counts": {"base": len(base), "base_by_kind": dict(Counter(r["kind"] for r in res)), "built": len(built),
                   "built_by_kind": dict(Counter(r["kind"] for r in built)),
                   "excluded": sum(r["status"] == "excluded" for r in res),
                   "excluded_by_reason": {k: sum(c.values()) for k, c in sorted(excl.items())},
                   "excluded_by_reason_dataset": {k: dict(c.most_common()) for k, c in sorted(excl.items())},
                   "built_by_dataset": dict(Counter(r["dataset_id"] for r in built).most_common()),
                   "datasets_base": len({r["dataset_id"] for r in res}),
                   "datasets_built": len({r["dataset_id"] for r in built})},
        "evidence": ev, "evidence_rules": {"min_ratio": MIN_RATIO, "min_sep": MIN_SEP, "bg_margin_px": BG_MARGIN,
                                           "min_bg_px": MIN_BG_PX, "band_px": 3},
        "per_variant": per_variant, "jpeg_q": quantiles(qs), "record_sources": sources, "style_spec": STYLE_SPEC,
    }


# --- scoring ----------------------------------------------------------------------------------------------------------
def preds_path(run: str, variant: str) -> Path:
    from eval.strict_rescore import EVAL
    return EVAL / run / ("official_v1cu_f" if variant == "original" else f"official_s7_{variant}") / "preds.jsonl"


def load_built(s7: Path, variants=REPORTED) -> tuple[dict, Path]:
    """variant -> {id: row}; 'original' = the filtered source's rows of the built ids. Every variant set is read through
    eval.msv (a derived set whose filtered source is unchanged)."""
    from eval.msv import read_items, require_derived
    src = require_derived(s7 / "control" / "items.jsonl")
    items = {v: {r["id"]: r for r in read_items(s7 / v / "items.jsonl")} for v in VARIANTS}
    ids = set(items["control"])
    if any(set(items[v]) != ids for v in VARIANTS):
        raise SystemExit("the S7 variant sets do not hold the same ids: rebuild")
    if "original" in variants:
        items["original"] = {r["id"]: r for r in read_items(src) if r["id"] in ids}
        for i, r in items["original"].items():
            c = items["control"][i]
            if any(r.get(k) != c.get(k) for k in ("task", "question", "options", "answer", "synonyms")):
                raise SystemExit(f"{i}: the source row differs from the built rows (source changed?): rebuild")
    return {v: items[v] for v in variants}, src


def run_cache(run: str, verdicts: list[str], strict_dirs=("strict", "strict_1205")):
    """The run's stored judge pairs (eval.strict_rescore.build_cache), its strict pairs, then the --verdicts pairs."""
    from eval.strict_rescore import EVAL, build_cache
    extra = []
    for d in strict_dirs:
        req, ver = EVAL / run / d / "pending.jsonl", EVAL / run / d / "verdicts.jsonl"
        if req.exists() and ver.exists() and ver.stat().st_size:
            extra.append(f"{req},{ver}")
    return build_cache([run], extra + list(verdicts))


def score_preds(items: dict, preds: list[dict], cache, pending: dict | None) -> tuple[dict, int]:
    """({id: (correct 0/1, parsed)}, verdicts missing); missing judge prompts go to pending (prompt -> id)."""
    from eval.harness_replica.official_parse import parse_pass1
    from eval.harness_replica.official_score import judge_prompt, needs_judge, pass1_correct
    from eval.harness_replica.prompts import PASS1_ANSWER_KEY
    out, missing = {}, 0
    for p in preds:
        it = items.get(p["id"])
        if it is None:
            continue
        x = parse_pass1(p["raw"], PASS1_ANSWER_KEY, bool(p.get("opened_think")))
        v = None
        if needs_judge(it, x):
            pr = judge_prompt(it, x)
            v = cache.get(pr)
            if v is None:
                missing += 1
                if pending is not None:
                    pending.setdefault(pr, p["id"])
        out[p["id"]] = (int(bool(pass1_correct(it, x, v))), x.status == "ok")
    return out, missing


def _rows(p: Path) -> list[dict]:
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def boot_ci(d: list[float], seed: str, n_boot: int = N_BOOT) -> list[float]:
    """95% percentile interval of the mean of d, items resampled (n_boot draws, numpy generator seeded from `seed`)."""
    a = np.asarray(d, float)
    n = len(a)
    rng = np.random.default_rng(int(hashlib.sha256(seed.encode()).hexdigest()[:16], 16))
    means = np.concatenate([a[rng.integers(0, n, size=(min(500, n_boot - i), n))].mean(axis=1)
                            for i in range(0, n_boot, 500)])
    means.sort()
    return [round(float(means[int(0.025 * n_boot)]), 5), round(float(means[int(0.975 * n_boot) - 1]), 5)]


def paired(c: list[int], v: list[int], seed: str, n_boot: int = N_BOOT) -> dict:
    """cost = mean(c) - mean(v) over paired items, with its bootstrap CI; exact counts beside the rates."""
    n = len(c)
    if not n:
        return {"n": 0}
    d = [a - b for a, b in zip(c, v)]
    return {"n": n, "control_correct": sum(c), "variant_correct": sum(v), "acc_control": round(sum(c) / n, 5),
            "acc_variant": round(sum(v) / n, 5), "cost": round(sum(d) / n, 5), "cost_x_n": sum(d),
            "ci95": boot_ci(d, seed, n_boot), "lost": sum(a == 1 and b == 0 for a, b in zip(c, v)),
            "gained": sum(a == 0 and b == 1 for a, b in zip(c, v))}


def at_least(cell: dict, thr: float = TRIGGER) -> bool:
    """cost >= thr, decided on exact counts (cost_x_n / n >= thr)."""
    return cell.get("n", 0) > 0 and cell["cost_x_n"] >= thr * cell["n"] - 1e-9


def s7_decision(paired_cells: dict, thr: float = TRIGGER) -> dict:
    """paired_cells: {variant: {"overall": cell, "box": cell, "mask": cell}} for the stress variants (cost = control -
    variant). Tripped iff any stress variant's overall cost >= thr; flags = kind cells with cost >= thr and CI lower
    bound > 0."""
    costs = {v: cells["overall"].get("cost") for v, cells in paired_cells.items()}
    tripped = [v for v, cells in paired_cells.items() if at_least(cells["overall"], thr)]
    flags = [{"variant": v, "kind": k, "cost": cells[k]["cost"], "ci95": cells[k]["ci95"], "n": cells[k]["n"]}
             for v, cells in paired_cells.items() for k in KINDS
             if k in cells and at_least(cells[k], thr) and cells[k]["ci95"][0] > 0]
    return {"tripped": bool(tripped), "tripping_variants": tripped, "overall_costs": costs,
            "max_overall_cost": max((c for c in costs.values() if c is not None), default=None),
            "flags": flags, "threshold": thr,
            "rule": "tripped iff any stress variant's overall cost point estimate >= 0.05 (A1 trigger); flags: kind "
                    "cells with cost >= 0.05 and paired-CI lower bound > 0"}


def summarize_run(scores: dict, kinds: dict, datasets: dict, n_boot: int = N_BOOT) -> dict:
    """scores: {variant: {id: (correct, parsed)}} of one run; kinds / datasets: id -> kind / dataset."""
    out = {"variants": {}}
    for v, sc in scores.items():
        n = len(sc)
        corr = sum(c for c, _ in sc.values())
        ok = sum(p for _, p in sc.values())
        by_kind, by_ds = defaultdict(list), defaultdict(list)
        for i, cp in sc.items():
            by_kind[kinds[i]].append(cp)
            by_ds[datasets[i]].append(cp)

        def cell(x):
            return len(x), sum(c for c, _ in x), sum(p for _, p in x)
        out["variants"][v] = {
            "n": n, "correct": corr, "acc": round(corr / n, 5) if n else None, "parse_ok": ok,
            "parse_rate": round(ok / n, 5) if n else None,
            "by_kind": {k: dict(zip(("n", "correct", "parse_ok"), cell(x)), acc=round(cell(x)[1] / len(x), 5))
                        for k, x in sorted(by_kind.items())},
            "by_dataset_cols": ["n", "correct", "acc", "parse_ok"],
            "by_dataset": {d: [len(x), cell(x)[1], round(cell(x)[1] / len(x), 4), cell(x)[2]] for d, x in sorted(by_ds.items())}}
    common = sorted(set.intersection(*(set(sc) for sc in scores.values()))) if scores else []
    out["n_common"] = len(common)
    out["not_common"] = {v: len(sc) - len(common) for v, sc in scores.items()}
    cells = {}
    if "control" in scores:
        ctl = scores["control"]
        for v in [x for x in scores if x != "control"]:
            sv = scores[v]
            cells[v] = {}
            for k in ("overall",) + KINDS:
                ids = [i for i in common if k == "overall" or kinds[i] == k]
                if not ids:
                    continue
                c = [ctl[i][0] for i in ids]
                x = [sv[i][0] for i in ids]
                if v == "original":                   # fidelity = acc(control) - acc(original): the same orientation
                    cells[v][k] = paired(c, x, f"s7-fidelity|{k}", n_boot)
                else:
                    cells[v][k] = paired(c, x, f"s7-cost|{v}|{k}", n_boot)
        out["fidelity"] = cells.pop("original", None)
        out["cost"] = cells
        stress = {v: cells[v] for v in STRESS if v in cells}
        out["s7"] = s7_decision(stress) if len(stress) == len(STRESS) else {
            "tripped": None, "note": f"needs all four stress variants, got {sorted(stress)}"}
    return out


def collect(runs: list[str], items: dict, variants, verdicts: list[str], pending: dict | None) -> tuple[dict, dict, dict]:
    """({run: {variant: scores}}, {run: {variant: missing verdicts}}, {run: [missing prediction files]}); items from
    load_built."""
    scores, missing, absent = {}, {}, {}
    for run in runs:
        cache = run_cache(run, verdicts)
        scores[run], missing[run], absent[run] = {}, {}, []
        for v in variants:
            p = preds_path(run, v)
            if not p.exists():
                absent[run].append(str(p))
                continue
            scores[run][v], missing[run][v] = score_preds(items[v], _rows(p), cache, pending)
    return scores, missing, absent


def report(runs: list[str], s7: Path, verdicts: list[str], variants=REPORTED, n_boot: int = N_BOOT) -> dict:
    variants = tuple(dict.fromkeys(("control",) + tuple(variants)))       # every cost is paired with the control
    items, src = load_built(s7, variants)
    scores, missing, absent = collect(runs, items, variants, verdicts, None)
    n_missing = sum(n for m in missing.values() for n in m.values())
    if any(absent.values()):
        raise SystemExit("prediction files missing: " + ", ".join(p for a in absent.values() for p in a))
    if n_missing:
        raise SystemExit(f"{n_missing} judge verdicts missing ({json.dumps(missing)}): run `pending`, judge, and pass "
                         "the pair with --verdicts")
    ref = items["control"]
    kinds = {i: r["s7"]["kind"] for i, r in ref.items()}
    datasets = {i: r["dataset_id"] for i, r in ref.items()}
    build = json.loads((s7 / "build_report.json").read_text()) if (s7 / "build_report.json").exists() else {}
    out = {"s7_dir": str(s7), "items_source": str(src), "input_sha256": build.get("input_sha256"),
           "build_code": build.get("code"), "n_built": len(ref), "variants": list(variants), "n_boot": N_BOOT,
           "verdict_pairs": list(verdicts), "runs": {}}
    for run in runs:
        out["runs"][run] = summarize_run(scores[run], kinds, datasets, n_boot)
    return out


def _cell(c: dict) -> str:
    return f"{c['cost']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] n={c['n']}" if c.get("n") else "n=0"


def format_report(rep: dict) -> str:
    lines = [f"S7 overlay-style stress test: {rep['n_built']} built rows ({rep['items_source']})"]
    for run, r in rep["runs"].items():
        lines.append(f"\n{run}: paired n={r['n_common']}")
        for v, s in r["variants"].items():
            if not s["n"]:
                lines.append(f"  {v:12s} n=0")
                continue
            kinds = " ".join(f"{k} {x['acc']:.4f} (n={x['n']})" for k, x in s["by_kind"].items())
            lines.append(f"  {v:12s} n={s['n']:5d} acc {s['acc']:.4f}  parse {s['parse_ok']}/{s['n']}  | {kinds}")
        for v, cells in (r.get("cost") or {}).items():
            lines.append(f"  cost {v:11s} " + "  ".join(f"{k} {_cell(c)}" for k, c in cells.items()))
        if r.get("fidelity"):
            lines.append("  fidelity (control - original) " + "  ".join(f"{k} {_cell(c)}" for k, c in r["fidelity"].items()))
        s = r.get("s7") or {}
        if s.get("tripped") is not None:
            lines.append(f"  S7 {'TRIPS (A1 trigger)' if s['tripped'] else 'does not trip'}: max overall cost "
                         f"{s['max_overall_cost']:+.4f}; tripping {s['tripping_variants']}; flags "
                         + (", ".join(f"{f['variant']}/{f['kind']} {f['cost']:+.4f}" for f in s["flags"]) or "none"))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--items", type=Path, default=ITEMS)
    b.add_argument("--out", type=Path, default=S7_ROOT)
    b.add_argument("--workers", type=int, default=8)
    b.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    b.add_argument("--force", action="store_true", help="replace an earlier S7 build in --out")
    b.add_argument("--datasets", nargs="*", default=None, help="restrict to these dataset ids (trial builds)")
    for name in ("pending", "report"):
        p = sub.add_parser(name)
        p.add_argument("--runs", nargs="+", required=True)
        p.add_argument("--variants", nargs="+", default=list(REPORTED), choices=list(REPORTED))
        p.add_argument("--verdicts", nargs="*", default=[], help="req.jsonl,verdicts.jsonl pairs")
        p.add_argument("--s7", type=Path, default=S7_ROOT)
        p.add_argument("--out", type=Path, default=None, required=name == "pending")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        rep = build(a.items, a.out, a.workers, a.force, a.raw_root, a.datasets)
        print(json.dumps({k: rep[k] for k in ("input_sha256", "code", "counts")}, indent=1))
        return 0
    if a.cmd == "pending":
        pending: dict[str, str] = {}
        items, _ = load_built(a.s7, tuple(a.variants))
        _, missing, absent = collect(a.runs, items, a.variants, a.verdicts, pending)
        with open(a.out, "w") as f:
            for i, (pr, item_id) in enumerate(pending.items()):
                f.write(json.dumps({"id": f"{item_id}#{i}", "prompt": pr}) + "\n")
        print(json.dumps({"pending": len(pending), "out": str(a.out), "missing_by_run_variant": missing,
                          "prediction_files_missing": {r: x for r, x in absent.items() if x}}, indent=1))
        return 0
    rep = report(a.runs, a.s7, a.verdicts, tuple(a.variants))
    if a.out:
        a.out.write_text(json.dumps(rep, indent=1) + "\n")
    print(format_report(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
