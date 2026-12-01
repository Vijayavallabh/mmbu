"""HuBMAP + HPA 'Hacking the Human Body' adapter (registry entries hthb_lung_alveolus, hthb_prostate_acinus and
hthb_spleen_white_pulp; download_group hthb; CC BY 4.0). One entry per organ, one label each (the organ's functional tissue
unit, paper Fig. 2).

Layout (data.zip of Zenodo record 7545745; only the fetch_config hthb include_from members are ever written, i.e. the list
data_engine/fetch_lists/hthb_members.json that fetch_lists/hthb_members.py builds after the ledger stamp from the archive's
minimal_metadata.csv, data_type 'public'):
  <raw>/data/images/<organ>/<filename>.tif        one Human Protein Atlas tissue microarray core (1 mm, 4 um section,
                                                  immunohistochemistry with DAB and hematoxylin): an uncompressed 8-bit RGB
                                                  TIFF of about 3000 x 3000 px at about 0.4 um/px
  <raw>/data/annotations/<organ>/<filename>.json  its functional tissue units: a list of features whose
                                                  geometry.coordinates is a list of rings of [x, y] pixel points (x =
                                                  column, y = row), as the organisers' notebooks read them
                                                  (github.com/cns-iu/ccf-research-kaggle-2022, Generating_masks_1.ipynb:
                                                  cv2.fillPoly of every ring; utils/Count_number_of_ftu_in_mask.ipynb)
Guard (before any file is opened): every file below <raw>, outside _downloads/ and _derived/, must be a member of the list,
so an image of the hidden test sets, a kidney or large-intestine training image or a metadata CSV on disk raises; the list
must name exactly adapter_args.expected_images images of the entry's organ, and each must be on disk with its annotation.
All of them are official TRAINING images (the competition's public training set).

Instances: every ring of every feature whose area, computed on the integer-truncated points, is at least
adapter_args.min_area px (10: the organisers' rule for their masks and their FTU counts, cv2.contourArea(ring.astype(int))
>= 10), so the instance count per organ equals the paper's FTU count (Table 1: lung 188, prostate 1,097, spleen 167;
adapter_args.expected_instances, checked; the real files give exactly these: lung 192 rings of which 4 are below 10 px).
A ring with fewer than 3 points, a geometry other than a Polygon, non-numeric points or a ring reaching more than
adapter_args.bound_tol px outside the image raises (the real rings reach at most 10 px beyond their image; the part
outside is clipped). Overlapping rings stay separate instances (the paper: the JSON 'might have segmentation overlaps').
A listed image without any instance raises: such an image belongs in fetch_lists/hthb_members.py PUBLIC_WITHOUT_OUTLINE.
Records (one per image, the whole core): segments (one polygon per instance, label = adapter_args.label) for grounded_mask,
boxes (each ring's integer extent, clipped to the image) with box_labels for grounded_box and detection; detection_ok =
adapter_args.detection, except for the cores named in adapter_args.detection_exclude (decided on the tier-A contact sheets
of 2026-12-01: off for lung and prostate, whose outlines visibly leave units out; on for spleen except six cores with an
unoutlined candidate area); labels [] and count None (partial units at the core edge were accepted, so a count is
ill-defined). size = the TIFF header's width and height (no pixel is decoded here; compact decodes and resizes).
Group = the HPA patient (patient_id of the metadata, 'hpa_patient_<id>'), else the image; with holdout_frac 0 (small set:
194 images of 24 distinct donors, 8 per organ) every record trains.
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

ORGANS = ("lung", "prostate", "spleen")
MEMBER = re.compile(r"^data/(?P<kind>images|annotations)/(?P<organ>[a-z]+)/(?P<stem>[^/]+)\.(?P<ext>tif|json)$")
SKIP_TOP = {"_downloads", "_derived"}                     # the drop folder and adapter outputs
SKIP_FILES = {"download_log.jsonl", "RAW_RELEASED"}
DATA_ENGINE = Path(__file__).resolve().parents[2]


def load_list(rel: str) -> dict:
    path = Path(rel) if Path(rel).is_absolute() else DATA_ENGINE / rel      # absolute: tests
    if not path.is_file():
        raise AdapterError(f"hthb: member list {rel} not built yet: run `uv run python -m data_engine.fetch_lists."
                           "hthb_members` after the ledger stamp")
    data = json.loads(path.read_text())
    if not isinstance(data.get("members"), list) or not isinstance(data.get("images"), dict):
        raise AdapterError(f"hthb: {rel} lacks 'members' / 'images'")
    return data


def files_on_disk(raw: Path) -> list[str]:
    """Relative paths of every file below raw, outside the drop folder and adapter outputs (names only)."""
    out = []
    for dirpath, dirnames, filenames in os.walk(raw):
        if Path(dirpath) == raw:
            dirnames[:] = [d for d in dirnames if d not in SKIP_TOP]
            filenames = [f for f in filenames if f not in SKIP_FILES]
        dirnames.sort()
        out += [Path(dirpath, f).relative_to(raw).as_posix() for f in sorted(filenames)]
    return out


def ring_points(ring, where: str) -> list[tuple[float, float]]:
    if not isinstance(ring, list) or len(ring) < 3:
        raise AdapterError(f"hthb: {where}: a ring needs at least 3 points")
    pts = []
    for p in ring:
        if not (isinstance(p, (list, tuple)) and len(p) >= 2 and all(isinstance(v, (int, float)) for v in p[:2])
                and all(math.isfinite(v) for v in p[:2])):
            raise AdapterError(f"hthb: {where}: point {p!r} is not [x, y]")
        pts.append((float(p[0]), float(p[1])))
    return pts


def truncated_area(pts: list[tuple[float, float]]) -> float:
    """|shoelace area| of the points cast to int (truncation toward zero), as cv2.contourArea(ring.astype(int))."""
    q = [(int(x), int(y)) for x, y in pts]
    s = sum(q[i][0] * q[(i + 1) % len(q)][1] - q[(i + 1) % len(q)][0] * q[i][1] for i in range(len(q)))
    return abs(s) / 2.0


def parse_rings(data, where: str) -> list[list[tuple[float, float]]]:
    """Every ring of every feature (geometry.coordinates = [ring, ...]); a FeatureCollection is unwrapped."""
    if isinstance(data, dict) and data.get("type") == "FeatureCollection":
        data = data.get("features")
    if not isinstance(data, list):
        raise AdapterError(f"hthb: {where}: expected a list of features")
    rings = []
    for k, feat in enumerate(data):
        geom = feat.get("geometry") if isinstance(feat, dict) else None
        if not isinstance(geom, dict) or not isinstance(geom.get("coordinates"), list):
            raise AdapterError(f"hthb: {where}: feature {k} has no geometry.coordinates")
        if geom.get("type", "Polygon") != "Polygon":
            raise AdapterError(f"hthb: {where}: feature {k} geometry {geom.get('type')!r} (only Polygon is read)")
        rings += [ring_points(r, f"{where} feature {k}") for r in geom["coordinates"]]
    return rings


def feature_classes(data) -> list[str]:
    """Class names the features carry, if any (properties.classification.name or properties.name), for the stats."""
    feats = data.get("features") if isinstance(data, dict) else data
    out = []
    for feat in feats or []:
        props = feat.get("properties") if isinstance(feat, dict) else None
        if isinstance(props, dict):
            cls = props.get("classification")
            name = cls.get("name") if isinstance(cls, dict) else props.get("name")
            if name:
                out.append(str(name))
    return out


def instances(rings, w: int, h: int, min_area: float, tol: float, where: str):
    """[(flat polygon, [x, y, bw, bh])] of the rings of at least min_area; raises on a ring outside the image."""
    out = []
    for pts in rings:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        if min(xs) < -tol or min(ys) < -tol or max(xs) > w - 1 + tol or max(ys) > h - 1 + tol:
            raise AdapterError(f"hthb: {where}: a ring spans x {min(xs):.0f}..{max(xs):.0f}, y {min(ys):.0f}..{max(ys):.0f} "
                               f"outside the {w} x {h} image (scale or orientation error?)")
        if truncated_area(pts) < min_area:
            continue
        x0, y0 = max(0, round(min(xs))), max(0, round(min(ys)))
        x1, y1 = min(w - 1, round(max(xs))), min(h - 1, round(max(ys)))
        flat = [v for x, y in pts for v in (min(max(x, 0.0), w - 1.0), min(max(y, 0.0), h - 1.0))]
        out.append((flat, [x0, y0, x1 - x0 + 1, y1 - y0 + 1]))
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    organ, label = a["organ"], a["label"]
    if organ not in ORGANS:
        raise AdapterError(f"hthb: organ {organ!r} is not one of the kept organs {ORGANS}")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if natives != {label}:
        raise AdapterError(f"hthb: adapter_args.label {label!r} != registry natives {sorted(natives)}")
    if not ctx.usable("train"):                    # every image is official training material
        return
    lst = load_list(a["members_list"])
    members = set(lst["members"])
    for n in members:
        m = MEMBER.match(n)
        if not m or m["organ"] not in ORGANS:
            raise AdapterError(f"hthb: the member list names {n!r} (only images / annotations of {ORGANS})")
    mine = sorted(k for k, v in lst["images"].items() if v.get("organ") == organ)
    if len(mine) != int(a["expected_images"]):
        raise AdapterError(f"hthb: the member list has {len(mine)} {organ} images, expected {a['expected_images']}")
    raw = ctx.raw
    assert_not_quarantined(raw)
    stray = [f for f in files_on_disk(raw) if f not in members]
    if stray:
        raise AdapterError(f"hthb: {len(stray)} file(s) below {raw} are not training members of the list (test or "
                           f"excluded material?), e.g. {stray[:3]}; nothing was read")
    min_area, tol = float(a.get("min_area", 10)), float(a.get("bound_tol", 2))
    detection = bool(a.get("detection", False))
    det_exclude = set(a.get("detection_exclude") or ())
    if det_exclude and not detection:
        raise AdapterError("hthb: detection_exclude needs detection: true (it turns detection off for single cores)")
    unknown = det_exclude - {k.split("/", 1)[1] for k in mine}
    if unknown:
        raise AdapterError(f"hthb: detection_exclude names {sorted(unknown)[:3]}, not {organ} images of the member list")
    total = 0
    for key in mine:
        stem = key.split("/", 1)[1]
        rel_img, rel_ann = f"data/images/{organ}/{stem}.tif", f"data/annotations/{organ}/{stem}.json"
        img, ann = raw / rel_img, raw / rel_ann
        if not img.is_file() or not ann.is_file():
            raise AdapterError(f"hthb: {rel_img} or its annotation is missing below {raw} (extract with "
                               "data_engine.download --local after the ledger stamp)")
        with Image.open(img) as im:                 # header only
            w, h = im.size
            ctx.stats[f"image_mode:{im.mode}"] += 1
        data = json.loads(ann.read_bytes().decode("utf-8-sig"))
        for name in feature_classes(data):
            ctx.stats[f"feature_class:{name}"] += 1
        rings = parse_rings(data, rel_ann)
        inst = instances(rings, w, h, min_area, tol, rel_ann)
        ctx.stats["rings"] += len(rings)
        ctx.stats["rings_below_min_area"] += len(rings) - len(inst)
        if not inst:                                # every listed image must yield its record
            raise AdapterError(f"hthb: {rel_ann} holds no outline of at least {min_area:g} px; an image without one "
                               "belongs in fetch_lists/hthb_members.py PUBLIC_WITHOUT_OUTLINE, not in the member list")
        total += len(inst)
        pid = lst["images"][key].get("patient_id")
        det_ok = detection and stem not in det_exclude
        if detection and not det_ok:
            ctx.stats["detection_excluded"] += 1
        yield ctx.record(img, rel_img, "train", group_override=f"hpa_patient_{pid}" if pid else rel_img,
                         labels=[], boxes=[b for _, b in inst], box_labels=[label] * len(inst),
                         segments=[{"label": label, "segmentation": [flat]} for flat, _ in inst],
                         mask_labels=[label], size=[w, h], count=None, detection_ok=det_ok,
                         organ=organ, antibody_id=lst["images"][key].get("antibody_id"))
    exp = a.get("expected_instances")
    if exp is not None and total != int(exp):
        raise AdapterError(f"hthb: {total} {organ} instances, expected {exp} (paper Table 1 FTU count)")
