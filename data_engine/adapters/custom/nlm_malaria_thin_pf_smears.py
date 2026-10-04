"""NIH-NLM-ThinBloodSmearsPf adapter (registry entry nlm_malaria_thin_pf_smears, download_group of the same name).

Layout (verified 2026-10-04): the zip extracts without a top-level folder into '<Polygon Set|Point Set>/<patient>/
{Img/<stem>.jpg, GT/<stem>.txt}' (+ Thumbs.db, ReadMe.pdf, Dataset_statistics.xlsx, Data License Agreement.docx).
Polygon Set: 33 patients / 165 images / 34,264 polygons; Point Set: 160 patients / 800 images / 162,670 points;
every image is 5312 x 2988 with EXIF orientation 1. GT line 1 = '<n>,<width>,<height>' (n always equals the number of
lines; three Point Set headers say height 29888 for 2988, a typo: all their points lie inside the real frame, so
they are kept, stats header_size_typo); then '<id>,<label>,<comment>,<Polygon|Point>,<k>,x1,y1,...'. Only the three
registry labels occur (Uninfected 188,711 / Parasitized 7,952 / White_Blood_Cell 271); any other string raises.

No official split: every item is train (split_default) and the MSV holdout is the group-hash slice. Group = the
patient token after the leading counter of the folder name (adapter_args group_from), e.g. 143C39P4thinF_original
-> C39P4, 302C210ThinF -> C210; 193 folders give 192 tokens because C47P8 was imaged on two microscopes.

Fields are 5312 x 2988 with ~200 cells, but stored images are <= 512 px, so the adapter emits CROPS (written once to
<raw>/_derived/{polygon,point}/<patient>/ as JPEG q95 4:4:4 + label-map PNG) chosen so that every answer is complete
and unambiguous:
  * annotators skipped the vignetted rim of the circular field, so a crop must lie inside the convex hull of the
    image's annotated cell centres shrunk by hull_margin px;
  * annotators also missed a few interior cells (e.g. ~6 RBCs in 323C231ThinF/IMG_20151112_153041), so cell-like
    pixels are found at 1/4 scale (darker than the field background by blob_delta grey levels, opened) and any
    blob of >= blob_min_area native px not covered by an annotation (Polygon Set: polygons dilated by 12 px; Point
    Set: blob components holding no point) blocks every crop it overlaps;
  * cell visibility f = visible fraction of the cell's box (polygon extent; for points a box of point_box px):
    Parasitized / White_Blood_Cell cells must be fully inside (f >= rare_in) or outside (f <= rare_out) every crop,
    and a crop holds at most max_per_class of each; Uninfected cells count when f >= uninfected_in.
Polygon Set crops: seeded on each not-yet-covered Parasitized / White_Blood_Cell cell (side seed_sides, at most
max_seeded_per_image per image) plus up to bg_windows_per_image unseeded crops (side bg_sides) holding 1..10
Uninfected cells. Records carry boxes (clipped polygon extents) of the rare classes, plus the Uninfected boxes when
there are at most max_per_class of them (otherwise Uninfected is not a box class for that crop), a label map
(1 Uninfected, 2 Parasitized, 3 White_Blood_Cell; rare cells drawn last) of the counted cells, count = number of
Parasitized cells (count_label) and counts per class. Point Set crops (counting only; no boxes, no mask) are seeded
on Parasitized points, at most max_point_windows_per_image per image. Crops within an image overlap by IoU <=
max_overlap_iou. All choices are deterministic per image (seeded by entry id + image path).
Optional args for quick runs: sets (subset of SETS) and debug_stats (adds reject:<reason> window counts to stats).
"""
from __future__ import annotations

import math
import random
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import ConvexHull

from data_engine.adapters.core import AdapterError, Context

SETS = ("Polygon Set", "Point Set")
LABELS = ("Uninfected", "Parasitized", "White_Blood_Cell")
RARE = ("Parasitized", "White_Blood_Cell")
VALUE = {"Uninfected": 1, "Parasitized": 2, "White_Blood_Cell": 3}
SCALE = 4                                            # blob detection runs on a 1/4-scale JPEG draft


def _parse(path: Path) -> tuple[tuple[int, int, int], list[tuple[str, np.ndarray]]]:
    lines = [l for l in path.read_text().splitlines() if l.strip()]
    n, w, h = (int(float(v)) for v in lines[0].split(","))
    cells = []
    for line in lines[1:]:
        f = line.split(",")
        k = int(f[4])
        xy = np.array([float(v) for v in f[5:5 + 2 * k]], dtype=np.float64).reshape(-1, 2)
        if f[1] not in LABELS:
            raise AdapterError(f"{path}: cell type {f[1]!r} is not a registry label")
        if len(xy) != k or k < 1:
            raise AdapterError(f"{path}: malformed line {line[:60]!r}")
        cells.append((f[1], xy))
    if n != len(cells):
        raise AdapterError(f"{path}: header says {n} entries, found {len(cells)}")
    return (n, w, h), cells


def _boxes(cells, point_box: dict) -> np.ndarray:
    """[x0, y0, x1, y1] per cell: polygon extent, or a point_box-sized square around a point."""
    out = np.zeros((len(cells), 4))
    for i, (lab, xy) in enumerate(cells):
        if len(xy) == 1:
            r = float(point_box[lab]) / 2
            out[i] = [xy[0, 0] - r, xy[0, 1] - r, xy[0, 0] + r, xy[0, 1] + r]
        else:
            out[i] = [xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max()]
    return out


def _hull_mask(eq: np.ndarray, hh: int, ww: int, sx: float, sy: float) -> np.ndarray:
    """Pixels of an hh x ww grid (pixel centres scaled by sx, sy) inside a convex hull given as facet equations.
    Per row the hull is an x-interval, so no per-pixel matrix product (which spawns BLAS threads) is needed."""
    ys = (np.arange(hh) + 0.5) * sy
    xs = (np.arange(ww) + 0.5) * sx
    nx, ny, off = eq[:, 0], eq[:, 1], eq[:, 2]
    rhs = -off[None, :] - ny[None, :] * ys[:, None]                         # facet j: nx_j * x <= rhs[row, j]
    lo, hi, ok = np.full(hh, -np.inf), np.full(hh, np.inf), np.ones(hh, dtype=bool)
    pos, neg = nx > 1e-12, nx < -1e-12
    flat = ~(pos | neg)
    if pos.any():
        hi = np.min(rhs[:, pos] / nx[pos], axis=1)
    if neg.any():
        lo = np.max(rhs[:, neg] / nx[neg], axis=1)
    if flat.any():
        ok = np.all(rhs[:, flat] >= 0, axis=1)
    return (xs[None, :] >= lo[:, None]) & (xs[None, :] <= hi[:, None]) & ok[:, None]


def _uncovered_blobs(img_path: Path, cells, eq: np.ndarray, polygons: bool, a: dict) -> list[tuple[float, float, float, float]]:
    """Native-pixel boxes of cell-like blobs inside the annotated hull that no annotation covers."""
    with Image.open(img_path) as im:
        native_w, native_h = im.size                                           # draft() changes im.size
        im.draft("RGB", (native_w // SCALE, native_h // SCALE))
        g = np.asarray(im.convert("L")).astype(np.float32)
    sx, sy = native_w / g.shape[1], native_h / g.shape[0]                      # native px per small px
    hh, ww = g.shape
    inside = _hull_mask(eq, hh, ww, sx, sy)
    if inside.sum() < 100:
        return []
    bg = float(np.percentile(g[inside], 92))
    cell = ndimage.binary_opening((g < bg - float(a.get("blob_delta", 22))) & inside, iterations=2)
    cell = ndimage.binary_fill_holes(cell) & inside                            # RBC central pallor -> ring
    if polygons:
        cov = Image.new("L", (ww, hh), 0)
        d = ImageDraw.Draw(cov)
        for _, xy in cells:
            if len(xy) >= 3:
                d.polygon([(x / sx, y / sy) for x, y in xy], fill=1)
        covered = ndimage.binary_dilation(np.asarray(cov).astype(bool), iterations=3)
        lab, _ = ndimage.label(cell & ~covered)
    else:
        lab, _ = ndimage.label(cell)
        hit = set()
        r = max(1, round(float(a.get("point_hit_radius", 32)) / sx))         # a point marks the blob it lies near
        for _, xy in cells:
            cx, cy = int(xy[0, 0] / sx), int(xy[0, 1] / sy)
            win = lab[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1]
            hit.update(int(v) for v in np.unique(win) if v)
        if hit:
            lab = np.where(np.isin(lab, list(hit)), 0, lab)
    min_small = float(a.get("blob_min_area", 3600)) / (sx * sy)
    sizes = np.bincount(lab.ravel())
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None or sizes[i] < min_small:
            continue
        ys, xs = sl
        out.append((xs.start * sx, ys.start * sy, xs.stop * sx, ys.stop * sy))
    return out


def _visible(boxes: np.ndarray, win: tuple[float, float, float, float]) -> np.ndarray:
    x0, y0, x1, y1 = win
    iw = np.clip(np.minimum(boxes[:, 2], x1) - np.maximum(boxes[:, 0], x0), 0, None)
    ih = np.clip(np.minimum(boxes[:, 3], y1) - np.maximum(boxes[:, 1], y0), 0, None)
    area = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1e-6)
    return iw * ih / area


def _iou(p, q) -> float:
    iw = max(0.0, min(p[2], q[2]) - max(p[0], q[0]))
    ih = max(0.0, min(p[3], q[3]) - max(p[1], q[1]))
    inter = iw * ih
    return inter / ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - inter)


class Field:
    """One annotated field image and the rules a crop of it must satisfy."""

    def __init__(self, ctx: Context, img_path: Path, size: tuple[int, int], cells, polygons: bool):
        a = ctx.args
        self.a, self.size, self.cells, self.polygons = a, size, cells, polygons
        self.labels = np.array([lab for lab, _ in cells])
        self.boxes = _boxes(cells, a["point_box"])
        centres = np.array([xy.mean(axis=0) for _, xy in cells])
        self.eq = ConvexHull(centres).equations                              # n.x + o <= 0 inside, |n| = 1
        self.margin = float(a.get("hull_margin", 96))
        self.blobs = _uncovered_blobs(img_path, cells, self.eq, polygons, a)
        self.rare = np.isin(self.labels, RARE)
        self.rejects: Counter = Counter()

    def check(self, win) -> dict | None:
        """Visible-fraction bookkeeping for a valid crop window, or None when the window breaks a rule."""
        a = self.a
        x0, y0, x1, y1 = win
        if x0 < 0 or y0 < 0 or x1 > self.size[0] or y1 > self.size[1]:
            self.rejects["outside_image"] += 1
            return None
        cx, cy = np.array([x0, x1, x0, x1], dtype=float), np.array([y0, y0, y1, y1], dtype=float)
        if (np.outer(cx, self.eq[:, 0]) + np.outer(cy, self.eq[:, 1]) + self.eq[:, 2]).max() > -self.margin:
            self.rejects["outside_annotated_hull"] += 1
            return None
        for b in self.blobs:                                                   # unannotated cell-like blob
            iw = min(b[2], x1) - max(b[0], x0)
            ih = min(b[3], y1) - max(b[1], y0)
            if iw > 0 and ih > 0 and iw * ih >= 0.25 * (b[2] - b[0]) * (b[3] - b[1]):
                self.rejects["unannotated_blob"] += 1
                return None
        f = _visible(self.boxes, win)
        rin, rout = float(a.get("rare_in", 0.95)), float(a.get("rare_out", 0.05))
        if np.any(self.rare & (f > rout) & (f < rin)):
            self.rejects["cuts_rare_cell"] += 1
            return None
        inside = np.where(self.rare, f >= rin, f >= float(a.get("uninfected_in", 0.5)))
        counts = {lab: int(np.sum(inside & (self.labels == lab))) for lab in LABELS}
        k = int(a.get("max_per_class", 10))
        if any(counts[lab] > k for lab in RARE):
            self.rejects["too_many_rare"] += 1
            return None
        return {"f": f, "inside": inside, "counts": counts}


def _window(rng: random.Random, sides, seed_box=None, size=None) -> tuple[float, float, float, float]:
    side = rng.uniform(*sides)
    ar = math.exp(rng.uniform(math.log(0.75), math.log(1.333)))
    w, h = round(side * math.sqrt(ar)), round(side / math.sqrt(ar))
    if seed_box is not None:
        bx0, by0, bx1, by1 = seed_box
        w, h = max(w, math.ceil(bx1 - bx0) + 2), max(h, math.ceil(by1 - by0) + 2)
        x0 = rng.uniform(bx1 - w, bx0)
        y0 = rng.uniform(by1 - h, by0)
    else:
        x0, y0 = rng.uniform(0, size[0] - w), rng.uniform(0, size[1] - h)
    x0, y0 = round(x0), round(y0)
    return (x0, y0, x0 + w, y0 + h)


def _choose(field: Field, rng: random.Random, polygons: bool) -> list[tuple[tuple, dict]]:
    a = field.a
    tries = int(a.get("tries_per_seed", 40))
    max_iou = float(a.get("max_overlap_iou", 0.25))
    chosen: list[tuple[tuple, dict]] = []

    def free(win):
        return all(_iou(win, w) <= max_iou for w, _ in chosen)

    seeds = [i for i in range(len(field.cells)) if field.labels[i] in (RARE if polygons else ("Parasitized",))]
    rng.shuffle(seeds)
    cap = int(a.get("max_seeded_per_image", 8) if polygons else a.get("max_point_windows_per_image", 3))
    covered: set[int] = set()
    for i in seeds:
        if len(chosen) >= cap:
            break
        if i in covered:
            continue
        for _ in range(tries):
            win = _window(rng, a["seed_sides"], seed_box=field.boxes[i])
            info = field.check(win)
            if info is None or not info["inside"][i] or not free(win):
                continue
            chosen.append((win, info))
            covered.update(int(j) for j in np.nonzero(info["inside"] & field.rare)[0])
            break
    if polygons:
        k = int(a.get("max_per_class", 10))
        want = int(a.get("bg_windows_per_image", 3))
        got = 0
        for _ in range(tries * want):
            if got >= want:
                break
            win = _window(rng, a["bg_sides"], size=field.size)
            info = field.check(win)
            if info is None or not (1 <= info["counts"]["Uninfected"] <= k) or not free(win):
                continue
            chosen.append((win, info))
            got += 1
    return chosen


def _paths(out: Path, stem: str, win) -> tuple[Path, Path]:
    x0, y0, x1, y1 = win
    tag = f"{stem}_{x0}_{y0}_{x1 - x0}_{y1 - y0}"
    return out / f"{tag}.jpg", out / f"{tag}_mask.png"


def _crop_record(ctx: Context, field: Field, img, rel_img: str, out: Path, stem: str, win, info, split):
    a = field.a
    x0, y0, x1, y1 = win
    w, h = x1 - x0, y1 - y0
    ipath, mpath = _paths(out, stem, win)
    if not ipath.exists():
        img().crop(win).save(ipath, quality=int(a.get("jpeg_quality", 95)), subsampling=0)
    inside, counts = info["inside"], info["counts"]
    k = int(a.get("max_per_class", 10))
    labels = sorted(lab for lab in LABELS if counts[lab] > 0)
    fields = {"labels": labels, "count": counts["Parasitized"], "count_label": "Parasitized", "counts": counts,
              "size": [w, h]}
    if field.polygons:
        box_classes = [lab for lab in LABELS if 0 < counts[lab] and (lab in RARE or counts[lab] <= k)]
        boxes, box_labels = [], []
        for j in np.nonzero(inside)[0]:
            lab = field.labels[j]
            if lab not in box_classes:
                continue
            bx0, by0, bx1, by1 = field.boxes[j]
            cx0, cy0 = max(bx0, x0) - x0, max(by0, y0) - y0
            cx1, cy1 = min(bx1, x1) - x0, min(by1, y1) - y0
            boxes.append([float(cx0), float(cy0), float(cx1 - cx0), float(cy1 - cy0)])
            box_labels.append(str(lab))
        lm = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(lm)
        for lab in LABELS:                                                     # rare classes drawn last
            for j in np.nonzero(inside & (field.labels == lab))[0]:
                xy = field.cells[j][1]
                d.polygon([(x - x0, y - y0) for x, y in xy], fill=VALUE[lab])
        if not mpath.exists():
            lm.save(mpath)
        px = np.bincount(np.asarray(lm).ravel(), minlength=4)
        present = sorted(lab for lab in LABELS if px[VALUE[lab]] >= int(a.get("mask_min_px", 50)))
        fields.update(boxes=boxes, box_labels=box_labels, mask=str(mpath), mask_labels=present,
                      mask_values={str(VALUE[lab]): lab for lab in present})
    rel = f"{rel_img}#{x0},{y0},{w},{h}"
    return ctx.record(ipath, rel, split, **fields)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    out_root = ctx.raw / "_derived"
    for set_name in SETS:
        if set_name not in (a.get("sets") or SETS):
            continue
        polygons = set_name == "Polygon Set"
        set_dir = ctx.raw / set_name
        if not set_dir.is_dir():
            raise AdapterError(f"missing {set_dir}")
        for patient in sorted(p for p in set_dir.iterdir() if p.is_dir()):
            for gt in sorted((patient / "GT").glob("*.txt")):
                img_path = patient / "Img" / f"{gt.stem}.jpg"
                rel_img = img_path.relative_to(ctx.raw).as_posix()
                split = ctx.official_split(rel_img)
                if not ctx.usable(split):
                    continue
                if not img_path.exists():
                    ctx.stats["skip:no_image"] += 1
                    continue
                (_, hw, hh), cells = _parse(gt)
                with Image.open(img_path) as im:
                    size = im.size
                if (hw, hh) != size:
                    xy = np.concatenate([c[1] for c in cells])
                    if hw == size[0] and xy[:, 0].max() <= size[0] and xy[:, 1].max() <= size[1] and xy.min() >= 0:
                        ctx.stats["header_size_typo"] += 1
                    else:
                        ctx.stats["skip:header_size_mismatch"] += 1
                        continue
                if len(cells) < 3:
                    ctx.stats["skip:too_few_cells"] += 1
                    continue
                kinds = {len(xy) == 1 for _, xy in cells}
                if kinds != {not polygons}:
                    raise AdapterError(f"{gt}: expected {'polygons' if polygons else 'points'} only")
                field = Field(ctx, img_path, size, cells, polygons)
                ctx.stats["uncovered_blobs"] += len(field.blobs)
                rng = random.Random(f"{ctx.entry['id']}::{rel_img}")
                chosen = _choose(field, rng, polygons)
                if a.get("debug_stats"):
                    ctx.stats.update({f"reject:{k}": v for k, v in field.rejects.items()})
                if not chosen:
                    ctx.stats["fields_without_crop"] += 1
                    continue
                out = out_root / ("polygon" if polygons else "point") / patient.name
                out.mkdir(parents=True, exist_ok=True)
                cache: list[Image.Image] = []

                def img(path=img_path, cache=cache) -> Image.Image:          # full decode only when a crop is new
                    if not cache:
                        with Image.open(path) as im:
                            cache.append(im.convert("RGB"))
                    return cache[0]

                for win, info in chosen:
                    ctx.stats[f"crops:{'polygon' if polygons else 'point'}"] += 1
                    yield _crop_record(ctx, field, img, rel_img, out, gt.stem, win, info, split)
