"""Open Kidney Ultrasound adapter (registry open_kidney_us_anatomy, open_kidney_us_view, open_kidney_us_kidney_type;
download_group open_kidney_us; adapter_args.mode anatomy | view | kidney_type).

Layout (verified 2026-11-28):
  <raw>/kidneyUS_images_14_june_2022/<n>_IM-<series>-<instance>[-<k>]_anon.png   534 B-mode PNGs (L or RGB; 640 x 480 to
      1920 x 1080), extracted by data_engine.download --local from the registration release kidneyUS_images_14_june_2022.zip
      (registry ref with bytes and sha256 since the route change of 2026-11-28; fetch_config open_kidney_us.extract: the zip
      holds the 534 PNGs and 535 macOS resource forks, no split list, test folder or label spreadsheet).
  <raw>/_downloads/reviewed_labels_{1,2}.csv   the two sonographers' VGG Image Annotator exports (GitHub rsingla92/kidneyUS
      @ 73d671ee, pinned by sha256: adapter_args.label_csv_sha256): columns filename, file_size, file_attributes (JSON
      {Quality, View, Comments}), region_count, region_id, region_shape_attributes (JSON polygon all_points_x / all_points_y,
      once a 'rect'), region_attributes (JSON {Anatomy}); one row per region, one row with region_count 0 for an image without
      traces. Every PNG has rows in both files and every row names a PNG (raises otherwise).
No official split (registry split.official none): every image is training material.

Repeats: the 20 intra-rater copies (paper section 3.3: 10 images repeated three times) keep their original's IM stem under
another leading number (verified: 10 stems under 3 numbers each, pixel-identical: long-hash distance 0, thumbnail MAD 0).
The copies (every file whose stem also occurs under a lower number; repeats()) are dropped first (skip:intra_rater_repeat),
so 514 images remain.
Groups (split.group_key study_id): 'study<n>', the leading number of the file name after the copies are dropped (13 numbers
hold two frames of one series, e.g. the right and left kidney of one visit), joined over near-duplicate links of the 514
originals (adapter_args.near_dup_tiers, near_dup_tiers.tiered_pairs, cached in <raw>/_derived/near_dup_pairs.json; tier
0.10 calibrated on the 534 PNGs: the copies' pairs lie at 0, every other pair at 0.21 or more, so no original links);
core's group-hash holdout is keyed by the download group, so the entries hold out the same images.
Near-duplicate clusters: an original with its copies and any near-duplicate originals. A cluster whose files carry more
than one value of the entry's label (View, over every row of every file in both CSVs) is dropped whole and counted
(conflicting_label_clusters, skip:conflicting_label_cluster): in the release two repeated images were given another view
on a blinded repeat (121 / 404 / 422: Longitudinal, Transverse and Other; 132 / 405 / 500: Other and Transverse).

Modes:
  view         file_attributes 'View' (verbatim Transverse / Longitudinal / Other; label_values, any other value raises).
               The sonographers labelled views individually, so an image is a record only when each file gives it the
               same view on all its rows (some VIA rows repeat the attributes with another value: skip:view_inconsistent)
               and both files give it one view (skip:view_disagreement), and its cluster carries one view (above). Images
               whose Quality reads a skip_quality value (Unsatisfactory: no kidney in view) give no record (skip:quality).
  anatomy      region_attributes 'Anatomy' polygons of ONE sonographer (adapter_args.annotator), rasterised per class as the
               authors' create_masks.py does (filled polygons); components under min_area px are dropped. The capsule trace
               encloses the other three classes (create_masks.py writes it to its own mask), which one label map cannot
               hold, so an image gives two records: '<relpath>#capsule' (mask value 1 = Capsule, the whole traced kidney;
               boxes = its components; detection_ok only for one component: one kidney per image) and '<relpath>' (value
               1 = Central Echo Complex, 2 = Medulla, 3 = Cortex, painted largest first so nested traces stay visible;
               boxes per component; detection_ok false, cortex and medulla are traced in partial portions). Both share the
               image and its group. Shapes other than polygons (one 'rect' in file 1: a 517 x 11 px strip along the top edge
               of the Poor image 169_IM-0885-0035, not a kidney) are skipped (shape:rect); images without a polygon give no
               record (skip:no_traces: Poor images carry none, and file 1 leaves the Fair image 331_IM-0053-0007
               untraced). Traces of the copies are not read (a missing cortex or medulla trace is no label conflict: both
               are traced in partial portions by design). Masks are written to <raw>/_derived/masks/.
  kidney_type  no field of the release carries the kidney type (file_attributes hold Quality, View and Comments only; the
               free-text comments mention a transplant on about 160 of the 386 transplanted frames), so the mode raises:
               the entry has no records until the release's label spreadsheet with the kidney type is on disk.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.near_dup_tiers import tiered_pairs, union_groups
from data_engine.adapters.masks import components, polygons_to_mask
from data_engine.guard import assert_not_quarantined

IMAGE_DIR = "kidneyUS_images_14_june_2022"
NAME = re.compile(r"^(?P<n>\d+)_(?P<stem>IM-\d{4}-\d{4,5}(?:-\d{4})?)_anon\.png$")
COLUMNS = ["filename", "file_size", "file_attributes", "region_count", "region_id", "region_shape_attributes",
           "region_attributes"]
REGION_VALUES = {"Central Echo Complex": 1, "Medulla": 2, "Cortex": 3}     # the authors' regions mask order
MODES = ("anatomy", "view", "kidney_type")


def read_via(data: bytes) -> dict[str, list[dict]]:
    """{filename: [{fa, shape, region}]} from one VIA CSV export (JSON columns parsed); raises on another header."""
    rows = list(csv.reader(io.StringIO(data.decode("utf-8"))))
    if not rows or rows[0] != COLUMNS:
        raise AdapterError(f"open_kidney_us: VIA CSV header {rows[0] if rows else None} != {COLUMNS}")
    out = defaultdict(list)
    for i, r in enumerate(rows[1:], start=2):
        if len(r) != len(COLUMNS):
            raise AdapterError(f"open_kidney_us: VIA CSV line {i} has {len(r)} fields")
        row = dict(zip(COLUMNS, r))
        try:
            parsed = {k: json.loads(row[c] or "{}") for k, c in (("fa", "file_attributes"), ("shape", "region_shape_attributes"),
                                                                  ("region", "region_attributes"))}
        except json.JSONDecodeError as e:
            raise AdapterError(f"open_kidney_us: VIA CSV line {i}: bad JSON ({e})") from e
        out[row["filename"]].append(parsed)
    return dict(out)


def repeats(names) -> dict[str, str]:
    """{copy file name: original file name}: a file whose IM stem also occurs under a lower leading number."""
    by_stem = defaultdict(list)
    for n in names:
        m = NAME.match(n)
        if not m:
            raise AdapterError(f"open_kidney_us: image name outside the release pattern: {n!r}")
        by_stem[m["stem"]].append((int(m["n"]), n))
    out = {}
    for files in by_stem.values():
        files.sort()
        out.update({n: files[0][1] for _, n in files[1:]})
    return out


def values(rows: list[dict], key: str) -> set[str]:
    """Every value of file_attributes[key] over an image's rows."""
    return {str(r["fa"].get(key, "")) for r in rows}


def single_value(rows: list[dict], key: str) -> str | None:
    """The one value of file_attributes[key] over an image's rows, or None when the rows disagree."""
    vals = values(rows, key)
    return vals.pop() if len(vals) == 1 else None


def view_of(views: dict[str, str | None]) -> tuple[str | None, str | None]:
    """(view, None) or (None, skip reason) from {CSV key: the image's view in that file, None if its rows disagree}."""
    if None in views.values():
        return None, "view_inconsistent"
    if len(set(views.values())) != 1:
        return None, "view_disagreement"
    return views[sorted(views)[0]], None


def conflicting_clusters(members: dict[str, list[str]], via: dict[str, dict], key: str) -> set[str]:
    """Roots of the clusters with more than one file whose files carry more than one value of file_attributes[key] over
    every row of every file in every CSV."""
    return {c for c, files in members.items()
            if len(files) > 1 and len({v for rows in via.values() for f in files for v in values(rows[f], key)}) > 1}


def polygons(rows: list[dict], stats: Counter) -> dict[str, list[list[float]]]:
    """{Anatomy class: [flat polygon]} of one image's rows (polygons only; other shapes are counted and skipped)."""
    out = defaultdict(list)
    for r in rows:
        shape, lab = r["shape"], r["region"].get("Anatomy")
        if not shape:
            continue
        if shape.get("name") != "polygon":
            stats[f"shape:{shape.get('name')}"] += 1
            continue
        xs, ys = shape.get("all_points_x") or [], shape.get("all_points_y") or []
        if not lab or len(xs) != len(ys) or len(xs) < 3:
            raise AdapterError(f"open_kidney_us: bad polygon or missing Anatomy: {lab!r}, {len(xs)} / {len(ys)} points")
        out[lab].append([float(v) for xy in zip(xs, ys) for v in xy])
    return dict(out)


def _save_atomic(arr: np.ndarray, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr.astype(np.uint8)).save(tmp)
    tmp.replace(dst)


def _clean(mask: np.ndarray, min_area: int) -> np.ndarray:
    """The mask without 8-connected components under min_area px."""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), bool))
    if n == 0:
        return mask.astype(bool)
    keep = np.bincount(lab.ravel()) >= min_area
    keep[0] = False
    return keep[lab]


def _load_release(ctx: Context) -> tuple[Path, list[str], dict[str, dict]]:
    """(image dir, sorted file names, {CSV key: read_via}) after the layout checks."""
    a = ctx.args
    img_dir = ctx.raw / a.get("image_dir", IMAGE_DIR)
    files = sorted(p.name for p in img_dir.iterdir())
    bad = [n for n in files if not NAME.match(n)]
    if bad:
        raise AdapterError(f"open_kidney_us: unexpected entries in {img_dir.name}/: {bad[:3]}")
    if a.get("expected_images") is not None and len(files) != int(a["expected_images"]):
        raise AdapterError(f"open_kidney_us: {len(files)} images, adapter_args.expected_images says {a['expected_images']}")
    via = {}
    for k, name in sorted((a.get("label_csv") or {}).items()):
        data = (ctx.raw / "_downloads" / name).read_bytes()
        want = (a.get("label_csv_sha256") or {}).get(str(k))
        if want and hashlib.sha256(data).hexdigest() != want:
            raise AdapterError(f"open_kidney_us: {name} sha256 differs from adapter_args.label_csv_sha256")
        via[str(k)] = read_via(data)
    if not via:
        raise AdapterError("open_kidney_us: adapter_args.label_csv names no VIA CSV")
    for k, rows in via.items():
        if set(rows) != set(files):
            raise AdapterError(f"open_kidney_us: CSV {k} names {len(set(rows) - set(files))} files not on disk and misses "
                               f"{len(set(files) - set(rows))} images")
    return img_dir, files, via


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):                  # no official split: every image is training material
        return
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"open_kidney_us: unknown adapter_args.mode {mode!r}")
    if mode == "kidney_type":
        raise AdapterError("open_kidney_us: no kidney-type field in the release on disk (VIA file_attributes hold Quality, "
                           "View and Comments only; no label spreadsheet in the drop): open_kidney_us_kidney_type has no "
                           "records until the release's spreadsheet with the kidney type is placed")
    if mode == "anatomy" and a.get("mask_values") is not None and a["mask_values"] != {
            "capsule": {"1": "Capsule"}, "regions": {str(v): k for k, v in REGION_VALUES.items()}}:
        raise AdapterError(f"open_kidney_us: adapter_args.mask_values {a['mask_values']} differ from the adapter's values")
    img_dir, files, via = _load_release(ctx)
    copies = repeats(files)
    ctx.stats["skip:intra_rater_repeat"] += len(copies)
    images = [n for n in files if n not in copies]
    copies_of = defaultdict(list)
    for c, o in sorted(copies.items()):
        copies_of[o].append(c)
    path_of = {n: img_dir / n for n in images}
    rel_of = {n: p.relative_to(ctx.raw).as_posix() for n, p in path_of.items()}
    name_of = {v: k for k, v in rel_of.items()}
    pairs = tiered_pairs({rel_of[n]: p for n, p in path_of.items()}, a["near_dup_tiers"], int(a.get("near_dup_thumb", 64)),
                         ctx.raw / "_derived" / "near_dup_pairs.json")
    dup_links = [(name_of[x], name_of[y]) for x, y, _, _ in pairs]
    cluster = union_groups(images, dup_links)                       # near-duplicate clusters of the originals
    members = defaultdict(list)                                     # cluster -> its originals and their copies
    for n in images:
        members[cluster[n]] += [n, *copies_of.get(n, [])]
    by_study = defaultdict(list)
    for n in images:
        by_study[NAME.match(n)["n"]].append(n)
    study_links = [(v[0], x) for v in by_study.values() for x in v[1:]]
    root_of = union_groups(images, study_links + dup_links)         # studies joined by near-duplicate links
    studies = defaultdict(set)
    for n, g in root_of.items():
        studies[g].add(int(NAME.match(n)["n"]))
    group_name = {g: "+".join(f"study{s}" for s in sorted(ss)) for g, ss in studies.items()}
    ctx.stats["near_dup_pairs"] += len(pairs)
    ctx.stats["near_dup_cross_study_pairs"] += sum(NAME.match(x)["n"] != NAME.match(y)["n"] for x, y in dup_links)

    # ---- decide every image from the CSVs (no image opened) ---------------------------------------------------------------
    conflicted = conflicting_clusters(members, via, "View") if mode == "view" else set()
    ctx.stats["conflicting_label_clusters"] += len(conflicted)
    skip_quality = set(a.get("skip_quality") or [])
    label_values = {str(k): v for k, v in a["label_values"].items()}
    plan = []
    for n in images:
        quality = {k: single_value(via[k][n], "Quality") for k in via}
        if skip_quality & set(quality.values()):
            ctx.stats["skip:quality"] += 1
            continue
        if mode == "view":
            view, why = view_of({k: single_value(via[k][n], "View") for k in via})
            if why is None and cluster[n] in conflicted:
                why = "conflicting_label_cluster"
            if why:
                ctx.stats[f"skip:{why}"] += 1
                continue
            if view not in label_values:
                raise AdapterError(f"open_kidney_us: View {view!r} of {n} is not in adapter_args.label_values")
            plan.append((n, quality, label_values[view]))
            continue
        polys = polygons(via[str(a["annotator"])][n], ctx.stats)
        unknown = set(polys) - set(label_values)
        if unknown:
            raise AdapterError(f"open_kidney_us: Anatomy {sorted(unknown)} of {n} not in adapter_args.label_values")
        if not polys:
            ctx.stats["skip:no_traces"] += 1
            continue
        plan.append((n, quality, polys))
    ctx.stats["groups"] += len({root_of[n] for n, _, _ in plan})

    # ---- records ---------------------------------------------------------------------------------------------------------
    min_area = int(a.get("min_area", 64))
    out = ctx.raw / "_derived" / "masks"
    for n, quality, payload in plan:
        g = group_name[root_of[n]]
        with Image.open(path_of[n]) as im:
            w, h = im.size
        if mode == "view":
            ctx.stats[f"label:{payload}"] += 1
            yield ctx.record(path_of[n], rel_of[n], "train", labels=[payload], size=[w, h], group_override=g,
                             quality=quality)
            continue
        masks = {lab: _clean(polygons_to_mask(p, w, h), min_area) for lab, p in payload.items()}
        masks = {lab: mk for lab, mk in masks.items() if mk.any()}
        if not masks:
            ctx.stats["skip:no_traces"] += 1
            continue
        stem = Path(n).stem
        common = {"size": [w, h], "group_override": g, "quality": quality, "annotator": str(a["annotator"])}
        if "Capsule" in masks:
            cap = label_values["Capsule"]
            boxes = [[float(t) for t in b] for b in components(masks["Capsule"].astype(np.int32), 1, min_area)]
            mpath = out / f"{stem}_capsule.png"
            _save_atomic(masks["Capsule"], mpath)
            ctx.stats["records:capsule"] += 1
            ctx.stats[f"mask:{cap}"] += 1
            yield ctx.record(path_of[n], f"{rel_of[n]}#capsule", "train", mask=str(mpath), mask_values={"1": cap},
                             mask_labels=[cap], boxes=boxes, box_labels=[cap] * len(boxes), detection_ok=len(boxes) == 1,
                             structure_set="capsule", **common)
        inner = sorted((lab for lab in masks if lab != "Capsule"), key=lambda lab: -int(masks[lab].sum()))
        if not inner:
            continue
        lm = np.zeros((h, w), np.uint8)
        for lab in inner:                                            # largest first: nested traces stay visible
            lm[masks[lab]] = REGION_VALUES[lab]
        present = [lab for lab in inner if (lm == REGION_VALUES[lab]).any()]
        boxes, box_labels = [], []
        for lab in present:
            for b in components(lm.astype(np.int32), REGION_VALUES[lab], min_area):
                boxes.append([float(t) for t in b])
                box_labels.append(label_values[lab])
        mpath = out / f"{stem}_regions.png"
        _save_atomic(lm, mpath)
        ctx.stats["records:regions"] += 1
        for lab in present:
            ctx.stats[f"mask:{label_values[lab]}"] += 1
        yield ctx.record(path_of[n], rel_of[n], "train", mask=str(mpath),
                         mask_values={str(REGION_VALUES[lab]): label_values[lab] for lab in present},
                         mask_labels=sorted(label_values[lab] for lab in present), boxes=boxes, box_labels=box_labels,
                         detection_ok=False, structure_set="regions", **common)
