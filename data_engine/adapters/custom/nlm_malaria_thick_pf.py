"""NLM thick blood smear adapter, shared by three registry entries, each its own download group:
nlm_malaria_thick_pf (this module), nlm_malaria_thick_pv and nlm_malaria_thick_uninfected (those two modules
re-export iter_records from here). adapter_args select the layout and the records.

Layouts (verified 2026-10-04). None of the three sets has an official split, so every item is train (split_default)
and the MSV holdout is the group-hash slice:
  pf  '<folder>/<stem>.jpg' (150 folders 'TF<k>[N][_]<token>', 1,883 JPG) + 'GT_updated/<folder>/<stem>.txt' (1,830).
      The 53 images without a GT file come after annotation stopped (~200 WBCs per patient); they are skipped and never
      used as negatives (stat skip:no_annotation_file). Parasite = Circle (84,509), White_Blood_Cell = Point (35,449).
      20 headers count more entries than their file holds (18 by one, one by two, one by three; entry ids have gaps in
      700+ consistent files too), so the files are kept (stat header_count_mismatch).
  pv  'NIH-NLM-ThickBloodSmearsPV/All_PvTk/PvTk<k>/<stem>.jpg' (3,014) + 'All_annotations/PvTk<k>/<stem>.txt' (3,014).
      The GT names of PvTk21-80 drop the underscore (20190502_110341.jpg -> 20190502110341.txt), so image and GT names
      are matched on their alphanumerics. Parasitized = Circle (43,042) or Polygon (59). WBCs are visible but are not
      annotated (not a class of this entry).
  u   'NIH-NLM-ThickBloodSmearsU/Uninfected Patients/<folder>/tiled/<stem>.tiff' (1,141) + 'Annotations/<folder>/
      <stem>.txt' (1,241: 100 header-only files have no image, stat annotation_without_image; the per-folder results.zip
      holds older copies of the txt files and is ignored). White_Blood_Cell = Point (27,340). Seven paired files have
      a '0' header although their field shows ~20 WBCs: they are unannotated and skipped (stat skip:empty_annotation).
All fields decode to 4032 x 3024 WITHOUT applying the EXIF orientation flag (pf 6, pv 8, u 1). The GT coordinates live
in that frame (ReadMe; overlays confirm it). Every header reads '<n>,4032,3024', i.e. (width, height) of that frame,
although the ReadMe calls the two numbers (height, width). The adapter accepts either order and checks every
coordinate against the decoded frame. Crops are written without EXIF.

Records are CROPS: a field holds a circular field of view (radius ~1300-1400 px), ~45 P. falciparum or ~14 P. vivax
parasites (circle radius median 21 / 40 px) and ~20 WBCs, while stored images are <= 512 px. Each crop is written
once to <raw>/_derived/crops/<folder>/ as JPEG q95 4:4:4. Crops are chosen so that every answer is complete and
unambiguous:
  * the crop lies inside the field-of-view disc shrunk by disc_margin px. The disc is found at 1/4 scale as the
    largest bright component; the vignetted rim, where WBCs cut by the field edge carry no point, stays outside;
  * no annotated object of a strict class is cut. Its extent's visible fraction must be >= in_frac (inside) or
    <= out_frac (outside). Extents are: circle = centre +/- radius; polygon = vertex extent; point = a point_box
    square around the point, grown to the dark blob(s) the point marks (see below);
  * blob_label (pf/u: White_Blood_Cell) is the point-annotated class that has dark nuclei. Pixels darker than
    blob_frac x the median field brightness (1/4 scale, opened) form blobs. A blob of >= blob_min_area native px that
    no point marks (within point_hit_radius px) and that no parasite box mostly covers is an unannotated WBC. It
    blocks every crop it overlaps (rule calibrated on the zero-header uninfected field, where it flags all ~20 WBCs);
  * circles with radius < min_radius px (pf 12, pv 0 of all circles) are treated as suspect and block every crop
    that contains them;
  * each crop holds 1..max_per_class objects of its counted class. Box records never hold a point-annotated object
    of their class.
Crop kinds (adapter_args crops: [{count_label, boxes, sides, max_per_image}]) are seeded on not-yet-covered objects of
the counted class, with side drawn from `sides` and aspect ratio 0.75-1.33. Crops of one field overlap by IoU <=
max_overlap_iou. Every record carries count = the number of counted-class objects, count_label, counts (per class),
crop [x, y, w, h], source_image (the full field: a crop-level hash cannot match a whole-field benchmark copy) and
labels = [count_label] + the other annotated classes visible in the crop. With boxes: true the record also carries
the counted class's boxes (detection + counting). Without boxes (point classes) it is a counting record, and
labels[0] is the class that the renderer counts when a record has no boxes.
The disc and blob analysis is cached per field in <raw>/_derived/analysis/ (keyed by the GT file and analysis args).
All choices are deterministic per field (seeded by entry id + image path).
Group = the patient folder's token after the 'TF<k>[N][_]' imaging counter (group_from). With group_normalize it is
upper-cased, stripped of non-alphanumerics, of an S/Sc/Scr prefix before digits and of a trailing N/R after digits,
so repeated imagings of one patient share a group (pf: TF100_CS39 + TF66_CS39, three US14 and three CT12 folders,
TF3N_536 + TF126_S536, TF12_C67P28N + TF24_C67P28; u: TF239_15_78 + TF243_15_78R).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context

SCALE = 4                      # disc / blob analysis runs at 1/4 scale (JPEG DCT draft)
CACHE_VERSION = 1
DEFAULTS = {"disc_frac": 0.35, "disc_margin": 128, "disc_min_radius": 900, "blob_frac": 0.5, "blob_min_area": 1500,
            "blob_rim": 32, "blob_pad": 16, "point_hit_radius": 32, "point_box": 128, "min_radius": 6, "in_frac": 0.95,
            "out_frac": 0.05, "max_per_class": 10, "max_overlap_iou": 0.25, "tries_per_seed": 40, "jpeg_quality": 95}
ANALYSIS_KEYS = ("disc_frac", "blob_frac", "blob_min_area", "blob_rim", "blob_pad", "point_hit_radius")


def _arg(a: dict, key: str):
    return a.get(key, DEFAULTS[key])


def norm_name(s: str) -> str:
    """Alphanumerics only, lower case: matches '20190502_110341' with '20190502110341'."""
    return re.sub(r"[^0-9a-z]", "", s.lower())


def norm_token(t: str) -> str:
    """Patient token normalization (see module docstring): 'Sc566' -> '566', '159R' -> '159', 'C67P28N' -> 'C67P28'."""
    t = re.sub(r"[^0-9A-Z]", "", t.upper())
    t = re.sub(r"^(?:SCR|SC|S)(?=\d)", "", t)
    return re.sub(r"(?<=\d)[NR]$", "", t)


class Obj:
    __slots__ = ("label", "shape", "xy", "box", "radius")

    def __init__(self, label: str, shape: str, xy: np.ndarray):
        self.label, self.shape, self.xy = label, shape, xy
        self.radius = None
        if shape == "Circle":
            c, e = xy[0], xy[1]
            r = float(np.hypot(*(c - e)))
            self.radius = r
            self.box = (c[0] - r, c[1] - r, c[0] + r, c[1] + r)
        elif shape == "Polygon":
            self.box = (xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max())
        else:                                                    # Point: no box
            self.box = None

    @property
    def is_box(self) -> bool:
        return self.box is not None


def parse_gt(path: Path, shapes: dict) -> tuple[tuple[int, int, int], list[Obj]]:
    lines = [l for l in path.read_text().splitlines() if l.strip()]
    head = tuple(int(float(v)) for v in lines[0].split(",")[:3])
    objs = []
    for line in lines[1:]:
        f = [t.strip() for t in line.split(",")]
        lab, shape, k = f[1], f[3], int(f[4])
        if lab not in shapes or shape not in shapes[lab]:
            raise AdapterError(f"{path}: unexpected {lab!r} / {shape!r} (allowed {shapes})")
        n = {"Circle": 2, "Point": 1}.get(shape, k)
        if k != n or len(f) != 5 + 2 * n or (shape == "Polygon" and k < 3):
            raise AdapterError(f"{path}: malformed line {line[:80]!r}")
        objs.append(Obj(lab, shape, np.array([float(v) for v in f[5:5 + 2 * n]]).reshape(-1, 2)))
    return head, objs


def _small_gray(path: Path) -> tuple[np.ndarray, float, float]:
    with Image.open(path) as im:
        w, h = im.size
        if im.format == "JPEG":
            im.draft("RGB", (w // SCALE, h // SCALE))
        im = im.convert("RGB")
        if im.size != (w // SCALE, h // SCALE):
            im = im.reduce(SCALE) if im.size == (w, h) else im.resize((w // SCALE, h // SCALE), Image.BILINEAR)
        g = np.asarray(im, dtype=np.float32).mean(axis=2)
    return g, w / g.shape[1], h / g.shape[0]


def _overlap_frac(b, q) -> float:
    """Fraction of box b's area inside box q (boxes as x0, y0, x1, y1)."""
    iw = max(0.0, min(b[2], q[2]) - max(b[0], q[0]))
    ih = max(0.0, min(b[3], q[3]) - max(b[1], q[1]))
    return iw * ih / max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)


def field_analysis(img_path: Path, objs: list[Obj], a: dict, blob_label: str | None) -> dict:
    """Field-of-view disc (native px) and, for a point class with dark nuclei, uncovered blobs + per-point extents."""
    g, sx, sy = _small_gray(img_path)
    bright = g > float(_arg(a, "disc_frac")) * np.percentile(g, 90)
    lab, n = ndimage.label(bright)
    if n == 0:
        return {"disc": None, "blobs": [], "ext": {}}
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    disc = ndimage.binary_fill_holes(lab == int(sizes.argmax()))
    ys, xs = np.nonzero(disc)
    out = {"disc": [float((xs.mean() + 0.5) * sx), float((ys.mean() + 0.5) * sy),
                    float(math.sqrt(disc.sum() / math.pi) * math.sqrt(sx * sy))], "blobs": [], "ext": {}}
    if not blob_label:
        return out
    inner = ndimage.binary_erosion(disc, iterations=max(1, round(float(_arg(a, "blob_rim")) / sx)))
    dark = ndimage.binary_opening((g < float(_arg(a, "blob_frac")) * float(np.median(g[disc]))) & inner, iterations=1)
    lab, n = ndimage.label(dark)
    sizes = np.bincount(lab.ravel())
    boxes = {i: (sl[1].start * sx, sl[0].start * sy, sl[1].stop * sx, sl[0].stop * sy)
             for i, sl in enumerate(ndimage.find_objects(lab), start=1) if sl is not None}
    pad = float(_arg(a, "blob_pad"))
    rr = max(1, round(float(_arg(a, "point_hit_radius")) / sx))
    hit: set[int] = set()
    for j, o in enumerate(objs):
        if o.label != blob_label or o.is_box:
            continue
        px, py = int(o.xy[0, 0] / sx), int(o.xy[0, 1] / sy)
        ids = [int(v) for v in np.unique(lab[max(0, py - rr):py + rr + 1, max(0, px - rr):px + rr + 1]) if v]
        hit.update(ids)
        if ids:
            bx = [boxes[i] for i in ids]
            out["ext"][str(j)] = [min(b[0] for b in bx) - pad, min(b[1] for b in bx) - pad,
                                  max(b[2] for b in bx) + pad, max(b[3] for b in bx) + pad]
    min_small = float(_arg(a, "blob_min_area")) / (sx * sy)
    par = [o.box for o in objs if o.is_box]
    for i, b in boxes.items():
        if i in hit or sizes[i] < min_small:
            continue
        if any(_overlap_frac(b, q) >= 0.5 for q in par):          # dark parasite (schizont, gametocyte) under a circle
            continue
        out["blobs"].append([b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad])
    return out


def _cached_analysis(ctx: Context, img_path: Path, rel_img: str, gt: Path, objs, blob_label) -> dict:
    a = ctx.args
    params = {k: _arg(a, k) for k in ANALYSIS_KEYS}
    key = hashlib.sha1(json.dumps([CACHE_VERSION, params, blob_label, hashlib.sha1(gt.read_bytes()).hexdigest()],
                                  sort_keys=True).encode()).hexdigest()[:20]
    cpath = ctx.raw / "_derived" / "analysis" / (rel_img + ".json")
    if cpath.exists():
        try:
            d = json.loads(cpath.read_text())
            if d.get("key") == key:
                return d
        except json.JSONDecodeError:
            pass
    d = field_analysis(img_path, objs, a, blob_label)
    d["key"] = key
    cpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = cpath.with_name(f"{cpath.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(d))
    tmp.replace(cpath)
    return d


def _iou(p, q) -> float:
    iw = max(0.0, min(p[2], q[2]) - max(p[0], q[0]))
    ih = max(0.0, min(p[3], q[3]) - max(p[1], q[1]))
    inter = iw * ih
    return inter / ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - inter)


class Field:
    """One annotated field and the rules a crop of it must satisfy."""

    def __init__(self, a: dict, size: tuple[int, int], objs: list[Obj], analysis: dict, classes: list[str],
                 strict: set[str]):
        self.a, self.size, self.objs, self.classes = a, size, objs, classes
        self.disc = analysis["disc"]
        self.blobs = analysis.get("blobs") or []
        half = float(_arg(a, "point_box")) / 2
        ext = []
        for j, o in enumerate(objs):
            if o.is_box:
                ext.append(o.box)
            else:
                x, y = o.xy[0]
                e = [x - half, y - half, x + half, y + half]
                g = (analysis.get("ext") or {}).get(str(j))
                if g:
                    e = [min(e[0], g[0]), min(e[1], g[1]), max(e[2], g[2]), max(e[3], g[3])]
                ext.append(e)
        self.ext = np.array(ext, dtype=np.float64).reshape(-1, 4)
        self.labels = np.array([o.label for o in objs])
        self.is_box = np.array([o.is_box for o in objs], dtype=bool)
        self.strict = np.isin(self.labels, sorted(strict))
        mr = float(_arg(a, "min_radius"))
        self.suspect = np.array([o.radius is not None and o.radius < mr for o in objs], dtype=bool)
        self.rejects: Counter = Counter()

    def visible(self, win) -> np.ndarray:
        x0, y0, x1, y1 = win
        e = self.ext
        iw = np.clip(np.minimum(e[:, 2], x1) - np.maximum(e[:, 0], x0), 0, None)
        ih = np.clip(np.minimum(e[:, 3], y1) - np.maximum(e[:, 1], y0), 0, None)
        return iw * ih / np.maximum((e[:, 2] - e[:, 0]) * (e[:, 3] - e[:, 1]), 1e-6)

    def check(self, win, spec: dict) -> dict | None:
        a = self.a
        x0, y0, x1, y1 = win
        if x0 < 0 or y0 < 0 or x1 > self.size[0] or y1 > self.size[1]:
            self.rejects["outside_image"] += 1
            return None
        cx, cy, r = self.disc
        lim = r - float(_arg(a, "disc_margin"))
        if any((x - cx) ** 2 + (y - cy) ** 2 > lim * lim for x in (x0, x1) for y in (y0, y1)):
            self.rejects["outside_disc"] += 1
            return None
        for b in self.blobs:
            if _overlap_frac(b, win) > 0.05:
                self.rejects["unannotated_blob"] += 1
                return None
        f = self.visible(win)
        rin, rout = float(_arg(a, "in_frac")), float(_arg(a, "out_frac"))
        if np.any(self.strict & (f > rout) & (f < rin)):
            self.rejects["cuts_object"] += 1
            return None
        if np.any(self.suspect & (f > rout)):
            self.rejects["suspect_circle"] += 1
            return None
        inside = np.where(self.strict, f >= rin, f >= 0.5)
        counts = {lab: int(np.sum(inside & (self.labels == lab))) for lab in self.classes}
        cl = spec["count_label"]
        n = counts.get(cl, 0)
        if not 1 <= n <= int(_arg(a, "max_per_class")):
            self.rejects["count_out_of_range"] += 1
            return None
        if spec.get("boxes") and np.any(inside & (self.labels == cl) & ~self.is_box):
            self.rejects["point_in_box_class"] += 1
            return None
        return {"inside": inside, "counts": counts}


def _window(rng: random.Random, sides, seed_box) -> tuple[int, int, int, int]:
    side = rng.uniform(*sides)
    ar = math.exp(rng.uniform(math.log(0.75), math.log(1.333)))
    w, h = round(side * math.sqrt(ar)), round(side / math.sqrt(ar))
    bx0, by0, bx1, by1 = seed_box
    w, h = max(w, math.ceil(bx1 - bx0) + 2), max(h, math.ceil(by1 - by0) + 2)
    x0, y0 = round(rng.uniform(bx1 - w, bx0)), round(rng.uniform(by1 - h, by0))
    return (x0, y0, x0 + w, y0 + h)


def choose(field: Field, specs: list[dict], rng: random.Random) -> list[tuple[dict, tuple, dict]]:
    a = field.a
    tries = int(_arg(a, "tries_per_seed"))
    max_iou = float(_arg(a, "max_overlap_iou"))
    chosen: list[tuple[dict, tuple, dict]] = []
    for spec in specs:
        cl = spec["count_label"]
        seeds = [i for i in range(len(field.objs)) if field.labels[i] == cl and not field.suspect[i]
                 and (field.is_box[i] or not spec.get("boxes"))]
        rng.shuffle(seeds)
        covered: set[int] = set()
        got = 0
        for i in seeds:
            if got >= int(spec["max_per_image"]):
                break
            if i in covered:
                continue
            for _ in range(tries):
                win = _window(rng, spec["sides"], field.ext[i])
                info = field.check(win, spec)
                if info is None or not info["inside"][i]:
                    continue
                if any(_iou(win, w) > max_iou for _, w, _ in chosen):
                    field.rejects["overlaps_chosen"] += 1
                    continue
                chosen.append((spec, win, info))
                covered.update(int(j) for j in np.nonzero(info["inside"] & (field.labels == cl))[0])
                got += 1
                break
    return chosen


def _record(ctx: Context, field: Field, spec: dict, win, info, img, img_path: Path, rel_img: str, out_dir: Path,
            split: str, group: str) -> dict:
    a = ctx.args
    x0, y0, x1, y1 = win
    w, h = x1 - x0, y1 - y0
    ipath = out_dir / f"{img_path.stem}_{x0}_{y0}_{w}_{h}.jpg"
    if not ipath.exists():
        tmp = ipath.with_name(f"{ipath.stem}.{os.getpid()}.tmp.jpg")
        img().crop(win).save(tmp, quality=int(_arg(a, "jpeg_quality")), subsampling=0)
        tmp.replace(ipath)
    inside, counts = info["inside"], info["counts"]
    cl = spec["count_label"]
    others = sorted(lab for lab, n in counts.items() if n > 0 and lab != cl)
    fields = {"labels": [cl] + others, "count": counts[cl], "count_label": cl,
              "counts": dict(counts), "size": [w, h], "crop": [x0, y0, w, h],
              "source_image": str(img_path)}
    if spec.get("boxes"):
        boxes = []
        for j in np.nonzero(inside & (field.labels == cl))[0]:
            bx0, by0, bx1, by1 = field.objs[j].box
            cx0, cy0 = max(bx0, x0) - x0, max(by0, y0) - y0
            cx1, cy1 = min(bx1, x1) - x0, min(by1, y1) - y0
            boxes.append([float(cx0), float(cy0), float(cx1 - cx0), float(cy1 - cy0)])
        fields.update(boxes=boxes, box_labels=[cl] * len(boxes))
    rec = ctx.record(ipath, f"{rel_img}#{x0},{y0},{w},{h}", split, group_override=group, **fields)
    ns = a.get("holdout_namespace")
    if ns:          # hash the holdout under another entry's key, so patients both entries share land on the same side
        rec["split"] = Context({"id": ns}, ctx.raw, ctx.work, a).assign(group)
    return rec


def _annotation_index(ann_dir: Path) -> dict[str, Path]:
    idx: dict[str, Path] = {}
    if ann_dir.is_dir():
        for f in sorted(ann_dir.iterdir()):
            if f.suffix.lower() == ".txt":
                k = norm_name(f.stem)
                if k in idx:
                    raise AdapterError(f"two annotation files map to {k!r} in {ann_dir}")
                idx[k] = f
    return idx


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    shapes = {k: list(v) for k, v in a["shapes"].items()}
    specs = list(a["crops"])
    if not set(shapes) <= natives or any(s["count_label"] not in natives for s in specs):
        raise AdapterError(f"shapes/crops name labels outside the registry entry: {sorted(natives)}")
    strict = set(a.get("strict_classes") or shapes)
    blob_label = a.get("blob_label")
    pat_re = re.compile(a["patient_from"])
    images = ctx.glob(a["images"])
    if not images:
        raise AdapterError(f"no images match {a['images']!r} under {ctx.raw}")
    out_root = ctx.raw / "_derived" / "crops"
    indexes: dict[str, dict[str, Path]] = {}
    used: set[Path] = set()
    for img_path in images:
        rel_img = img_path.relative_to(ctx.raw).as_posix()
        split = ctx.official_split(rel_img)
        if not ctx.usable(split):
            continue
        m = pat_re.search(rel_img)
        if not m:
            raise AdapterError(f"patient_from {a['patient_from']!r} does not match {rel_img!r}")
        patient = m.group("p")
        if patient not in indexes:
            indexes[patient] = _annotation_index(ctx.raw / a["annotations"].format(patient=patient))
        gt = indexes[patient].get(norm_name(img_path.stem))
        if gt is None:
            ctx.stats["skip:no_annotation_file"] += 1
            continue
        used.add(gt)
        head, objs = parse_gt(gt, shapes)
        if not objs:
            ctx.stats["skip:empty_annotation"] += 1
            continue
        if head[0] != len(objs):
            ctx.stats["header_count_mismatch"] += 1
        with Image.open(img_path) as im:
            size = im.size
        if (head[1], head[2]) == size:
            ctx.stats["header_dims:width,height"] += 1
        elif (head[2], head[1]) == size:
            ctx.stats["header_dims:height,width"] += 1
        else:
            ctx.stats["skip:header_size_mismatch"] += 1
            continue
        xy = np.concatenate([o.xy for o in objs])
        if xy.min() < 0 or xy[:, 0].max() > size[0] or xy[:, 1].max() > size[1]:
            ctx.stats["skip:coordinates_outside_image"] += 1
            continue
        group = ctx.group(rel_img)
        if a.get("group_normalize"):
            group = norm_token(group)
        analysis = _cached_analysis(ctx, img_path, rel_img, gt, objs, blob_label)
        if not analysis["disc"] or analysis["disc"][2] < float(_arg(a, "disc_min_radius")):
            ctx.stats["skip:no_field_disc"] += 1
            continue
        field = Field(a, size, objs, analysis, sorted(shapes), strict)
        ctx.stats["unannotated_blobs"] += len(field.blobs)
        ctx.stats["suspect_circles"] += int(field.suspect.sum())
        rng = random.Random(f"{ctx.entry['id']}::{rel_img}")
        chosen = choose(field, specs, rng)
        if a.get("debug_stats"):
            ctx.stats.update({f"reject:{k}": v for k, v in field.rejects.items()})
        if not chosen:
            ctx.stats["fields_without_crop"] += 1
            continue
        ctx.stats["fields_with_crop"] += 1
        out_dir = out_root / patient
        out_dir.mkdir(parents=True, exist_ok=True)
        cache: list[Image.Image] = []

        def img(path=img_path, cache=cache) -> Image.Image:           # full decode only when a crop is new
            if not cache:
                with Image.open(path) as im:
                    cache.append(im.convert("RGB"))
            return cache[0]

        for spec, win, info in chosen:
            ctx.stats[f"crops:{spec['count_label']}"] += 1
            yield _record(ctx, field, spec, win, info, img, img_path, rel_img, out_dir, split, group)
    ctx.stats["annotation_without_image"] += sum(1 for idx in indexes.values() for p in idx.values() if p not in used)
