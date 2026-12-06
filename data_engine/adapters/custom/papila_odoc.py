"""PAPILA optic disc / optic cup adapter (figshare 14798004 v2, GPL 3.0+): registry entries papila_optic_disc and
papila_optic_cup (download_group papila, adapter_args.module data_engine.adapters.custom.papila_odoc), the same release
as papila_diagnosis (data_engine/adapters/custom/papila.py, whose photograph pattern, split guard and identical-file
grouping this module reuses; that module and its entry are unchanged).

User ruling R15 (2026-12-03; registration approved with decision D4 of 2026-12-04): the optic disc and the optic cup
are separate targets, one entry each, because the cup lies inside the disc and one label map cannot hold both whole.

Layout (central directory of PAPILA.zip, read 2026-12-02; the contours were first extracted by the papila_diagnosis
build of 2026-12-03 but never opened), below adapter_args.root:
  FundusImages/RET<nnn><OD|OS>.jpg                                488 photographs, both eyes of 244 patients
  ExpertsSegmentations/Contours/RET<nnn><OD|OS>_<disc|cup>_exp<1|2>.txt
                                                                  1,952 contours: 'X and Y coordinates, in plain text, of
                                                                  the nodes of each contour' by two ophthalmologists
                                                                  (descriptor, Data Records); the authors' HelpCode/utils.py
                                                                  reads one with numpy.loadtxt and fills the polygon
                                                                  (rows = column 1, columns = column 0)
  ExpertsSegmentations/Contours/RET<...>_<cup>_exp<k> 2.txt       11 macOS copies outside the descriptor's nomenclature,
                                                                  6-12 bytes shorter than their namesakes
                                                                  (adapter_args.alternate_contours)
The contours are first opened at the member review after the stamp; until then the adapter is checked on synthetic
contours only.

Target mask (adapter_args.fusion): the release has two experts and no fused outline. 'intersection' (registered): the
pixels inside both experts' polygons, the region both ophthalmologists include; 'union', 'exp1' and 'exp2' are the
alternatives (the user's choice at the stamp). The canonical contour files are used; adapter_args.use_alternate lists
canonical names whose ' 2.txt' copy the member review chose instead (default none).

Checks: the photographs as papila.scan's folder checks (RET<nnn><OD|OS>.jpg only, both eyes for every patient,
expected_patients; no split-named folder below <raw>); Contours/ holds exactly the nomenclature's files for every
photograph plus the listed alternates (anything else raises); a contour needs at least 3 points of two numbers each, all
within CONTOUR_TOLERANCE px of the photograph.

Records: one per photograph whose fused structure covers at least min_mask_area_frac x (longer side)^2 pixels (smaller:
stat skip:small_mask, empty: skip:empty_mask); the mask is a 0 / 1 label map written to
<raw>/_derived/odoc_<structure>_<settings hash>/<stem>.png; boxes as chaksu_odoc (8-connected components, box_min_area,
min_box_side_frac). Group: the patient ('papila_patient_<nnn>', papila.keep_distinct), with papila_diagnosis's
holdout_frac in the same download group, so the same patients are held out of all three entries.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.papila import IMAGE, _guard_no_split_dirs, keep_distinct
from data_engine.adapters.masks import components, polygons_to_mask
from data_engine.guard import assert_not_quarantined

STRUCTURES = ("disc", "cup")
FUSIONS = ("intersection", "union", "exp1", "exp2")
CONTOUR = re.compile(r"^RET(?P<n>\d{3})(?P<eye>OD|OS)_(?P<s>disc|cup)_exp(?P<k>[12])\.txt$")
CONTOUR_TOLERANCE = 2.0          # px a node may lie outside the photograph (beyond it raises)
VERSION = 1


def scan_photos(ctx: Context) -> list[tuple[str, int, str]]:
    """[(relpath, patient, eye)] of the 488 photographs (no workbook is read)."""
    a = ctx.args
    top = a.get("root", ".")
    images = ctx.raw / top / "FundusImages"
    if not images.is_dir():
        raise AdapterError(f"papila_odoc: {images} is missing (extract PAPILA.zip first)")
    _guard_no_split_dirs(ctx.raw)
    files = {}
    for p in sorted(images.iterdir()):
        if p.name in (".DS_Store", "Thumbs.db") or p.name.startswith("._"):
            continue
        m = IMAGE.match(p.name)
        if not p.is_file() or not m:
            raise AdapterError(f"papila_odoc: unexpected member FundusImages/{p.name}")
        files[(int(m["n"]), m["eye"])] = p.name
    patients = {n for n, _ in files}
    if {(n, e) for n in patients for e in ("OD", "OS")} != set(files):
        raise AdapterError("papila_odoc: a patient lacks one eye's photograph")
    if a.get("expected_patients") is not None and len(patients) != int(a["expected_patients"]):
        raise AdapterError(f"papila_odoc: {len(patients)} patients, expected {a['expected_patients']}")
    return [((Path(top) / "FundusImages" / name).as_posix(), n, eye) for (n, eye), name in sorted(files.items())]


def contour_files(ctx: Context, photos: list[tuple[str, int, str]]) -> dict[str, Path]:
    """{contour file name: path} of Contours/ after the layout check (module docstring)."""
    a = ctx.args
    d = ctx.raw / a.get("root", ".") / "ExpertsSegmentations" / "Contours"
    if not d.is_dir():
        raise AdapterError(f"papila_odoc: {d} is missing")
    alternates = {str(k): str(v) for k, v in (a.get("alternate_contours") or {}).items()}
    want = {f"RET{n:03d}{eye}_{s}_exp{k}.txt" for _, n, eye in photos for s in STRUCTURES for k in (1, 2)}
    found = {}
    for p in sorted(d.iterdir()):
        if p.name in (".DS_Store", "Thumbs.db") or p.name.startswith("._"):
            continue
        if not p.is_file() or (p.name not in want and p.name not in alternates.values()):
            raise AdapterError(f"papila_odoc: unexpected file Contours/{p.name}")
        found[p.name] = p
    missing = sorted(want - set(found))
    if missing:
        raise AdapterError(f"papila_odoc: {len(missing)} contours missing, e.g. {missing[:3]}")
    stray = sorted(set(alternates) - want)
    if stray:
        raise AdapterError(f"papila_odoc: alternate_contours names unknown contours {stray[:3]}")
    return found


def read_contour(path: Path, size: tuple[int, int]) -> list[float]:
    """Flat [x0, y0, x1, y1, ...] of one contour file (two numbers per line: x, then y)."""
    pts = []
    for i, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        try:
            x, y = (float(v) for v in parts)
        except ValueError:
            raise AdapterError(f"papila_odoc: {path.name} line {i}: expected two numbers, got {line[:40]!r}") from None
        if not (-CONTOUR_TOLERANCE <= x <= size[0] + CONTOUR_TOLERANCE and
                -CONTOUR_TOLERANCE <= y <= size[1] + CONTOUR_TOLERANCE):
            raise AdapterError(f"papila_odoc: {path.name} line {i}: node ({x}, {y}) outside the {size} photograph")
        pts += [x, y]
    if len(pts) < 6:
        raise AdapterError(f"papila_odoc: {path.name}: fewer than 3 nodes")
    return pts


def fused_mask(paths: dict[int, Path], size: tuple[int, int], fusion: str) -> np.ndarray:
    m = {k: polygons_to_mask([read_contour(p, size)], size[0], size[1]) for k, p in paths.items()}
    if fusion == "intersection":
        return m[1] & m[2]
    if fusion == "union":
        return m[1] | m[2]
    return m[int(fusion[-1])]


def settings_tag(a: dict) -> str:
    payload = {"v": VERSION, "structure": a.get("structure"), "fusion": a.get("fusion"),
               "use_alternate": sorted(a.get("use_alternate") or []), "min": a.get("min_mask_area_frac", 0.0)}
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]


def write_label_map(dst: Path, m: np.ndarray) -> None:
    lm = m.astype(np.uint8)
    if dst.exists():
        with Image.open(dst) as old:
            if np.array_equal(np.asarray(old), lm):
                return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(lm).save(tmp, format="PNG")
    tmp.replace(dst)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    split = "train"                                       # cross-validation folds only, all trained on (registry split)
    if not ctx.usable(split):                             # before anything is listed, hashed or opened
        return
    structure, fusion = a.get("structure"), a.get("fusion")
    if structure not in STRUCTURES or fusion not in FUSIONS:
        raise AdapterError(f"papila_odoc: adapter_args.structure must be one of {STRUCTURES} and fusion one of "
                           f"{FUSIONS}, not {structure!r} / {fusion!r}")
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    if natives != [structure]:
        raise AdapterError(f"papila_odoc: the entry's one native must be {structure!r}, not {natives}")
    alternates = {str(k): str(v) for k, v in (a.get("alternate_contours") or {}).items()}
    use_alt = set(a.get("use_alternate") or [])
    if use_alt - set(alternates):
        raise AdapterError(f"papila_odoc: use_alternate names contours without an alternate: {sorted(use_alt - set(alternates))}")
    photos = scan_photos(ctx)
    contours = contour_files(ctx, photos)
    native = structure
    kept = keep_distinct(ctx, [(rel, n, eye, native) for rel, n, eye in photos])
    min_frac = float(a.get("min_mask_area_frac", 0.0))
    side_frac = float(a.get("min_box_side_frac", 0.0))
    box_min_area = int(a.get("box_min_area", 1))
    derived = ctx.raw / "_derived" / f"odoc_{structure}_{settings_tag(a)}"
    for rel, eye, _, group in kept:
        path = ctx.raw / rel
        stem = Path(rel).stem
        with Image.open(path) as im:                      # header only
            w, h = im.size
        names = {k: f"{stem}_{structure}_exp{k}.txt" for k in (1, 2)}
        paths = {k: contours[alternates[nm] if nm in use_alt else nm] for k, nm in names.items()}
        m = fused_mask(paths, (w, h), fusion)
        area = int(np.count_nonzero(m))
        if area == 0:
            ctx.stats["skip:empty_mask"] += 1
            continue
        if area < min_frac * max(w, h) ** 2:
            ctx.stats["skip:small_mask"] += 1
            continue
        boxes = []
        for b in components(m.view(np.uint8), 1, box_min_area):
            if min(b[2], b[3]) < side_frac * max(w, h):
                ctx.stats["small_box"] += 1
                continue
            boxes.append([float(t) for t in b])
        dst = derived / f"{stem}.png"
        write_label_map(dst, m)
        ctx.stats[f"class:{native}"] += 1
        ctx.stats[f"eye:{eye}"] += 1
        ctx.stats["boxes"] += len(boxes)
        yield ctx.record(path, rel, split, labels=[native], mask=str(dst), mask_values={"1": native},
                         mask_labels=[native], boxes=boxes, box_labels=[native] * len(boxes), count=len(boxes),
                         size=[w, h], group_override=group)
