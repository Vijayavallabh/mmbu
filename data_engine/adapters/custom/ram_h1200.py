"""RAM-H1200 adapter (registry entries ram_h1200_hand_bones, mode bones; ram_h1200_erosion_score, mode erosion;
ram_h1200_jsn_score, mode jsn; download_group ram_h1200).

Layout (verified 2026-11-28 on the allow-listed snapshot of Hugging Face TokyoTechMagicYang/RAM-H1200-v1 at revision
4fd528bb, fetched through fetch_config ram_h1200.hf.allow_from: training folders only), under <raw>/<adapter_args.snapshot>/:
  Segmentation/train/<id>.bmp                 793 full-hand radiographs (one hand each), 8-bit grey; 1300 x 1700 (the 297 SARC
                                              and 2 HMCRD images) or 1431 px high (the other 494). Left hands are stored mirrored
                                              (thumb on the left, side marker reversed), so masks and boxes are in mirrored pixels
  Segmentation/train/_annotations_bone_rle.coco.json   COCO, one compressed-RLE instance per structure: 29 bone categories
                                              (adapter_args.categories; Sesamoid 1-5 instances, Ulna 2 pieces in 13 images, DP1 / DP2
                                              absent in 3 / 2 images) plus SoftTissue, Ring, Metal Implant, Intravenous cannula and the
                                              Roboflow supercategory (adapter_args.skip_categories, never emitted)
  SvdH_Scoring/SvdH_<BE|JSN>_Scoring/train/<id>/<joint>.bmp   16 BE / 15 JSN joint crops per hand (8-bit grey)
  SvdH_Scoring/SvdH_<BE|JSN>_Scoring/train/_annotation_<be|jsn>_scores.json   {'<id>.bmp': {'<BE|JSN>_<joint>': score}};
                                              BE scores in {0, 1, 2, 3, 5}, JSN scores in {0, 1, 2, 3, 4}
  SvdH_Scoring/SvdH_<BE|JSN>_Scoring/train/_annotations_<be|jsn>_joint_detection.coco.json   one box per scored joint on the
                                              full-hand image, none beyond it; the categories DIP-I/M/R/S (BE) and
                                              'FullHandCarpalJSNDetection' (JSN) carry no box
  Metadata.xlsx                               sheet 'Sheet1', one row per study ('Mapped Image Stem' = <id> without the side):
                                              Center, LR, Normalized PatientID, ... for every split
<id> = JP_<centre>_P<patient>_<date>_<image>_<L|R>; the patient number counts per centre, so group = <centre>_P<patient>.

Splits: the official split is the folder. The training identifiers are the names in Segmentation/train. They must equal the
names of both scoring train folders and, when adapter_args.allow_list exists, the allow list. Validation and test folders were
never fetched and are never listed. Every table is filtered to the training identifiers before any other use: Metadata.xlsx rows
by study, score JSON keys, COCO images by file name and then annotations by image id.
Condition 'internal-site images only' (batch-5 rank 68): the image name's centre token and the Metadata.xlsx Center must be equal
and on adapter_args.internal_centres. The side must be in LR and the patient number must equal Normalized PatientID. Anything else
raises, because no third-party image may be on disk.

Mode bones: one record per image. The label map <raw>/_derived/bones/<id>.png (uint8, value = 1-based position in categories)
is painted largest structure first, so where bones overlap on the radiograph the smaller one keeps its full extent
(ram_common.paint_label_map). Boxes come from the decoded masks: one box per instance for multi_instance categories (Sesamoid);
for every other category, the box of its largest instance (the 13 two-piece ulnae keep both pieces in the mask).
Modes erosion / jsn: per hand, one crop record per joint (labels = [score]) and one whole-image record on the full-hand image
(labels = []; boxes = the joint boxes of the detection COCO clipped to the image; box_labels = their scores; box_joints = joint
names; detection_ok false). Scores outside adapter_args.score_values raise.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, clip_box
from data_engine.adapters.custom.ram_common import paint_label_map, read_xlsx, table_by
from data_engine.adapters.masks import rle_to_mask
from data_engine.guard import assert_not_quarantined

ID_RE = re.compile(r"JP_(?P<centre>[A-Z0-9]+)_P(?P<patient>\d{4})_(?P<date>\d{8})_(?P<image>\d{4})_(?P<side>[LR])")
META_COLUMNS = ("Mapped Image Stem", "Center", "LR", "Normalized PatientID")
SCORE_FOLDERS = {"erosion": "SvdH_Scoring/SvdH_BE_Scoring/train", "jsn": "SvdH_Scoring/SvdH_JSN_Scoring/train"}


def snapshot(ctx: Context) -> Path:
    snap = ctx.raw / ctx.args.get("snapshot", "_hf/TokyoTechMagicYang__RAM-H1200-v1")
    assert_not_quarantined(snap)
    if not snap.is_dir():
        raise AdapterError(f"ram_h1200: snapshot folder missing: {snap}")
    return snap


def group_of(ident: str) -> str:
    m = ID_RE.fullmatch(ident)
    return f"{m['centre']}_P{m['patient']}"


def training_ids(ctx: Context, snap: Path) -> list[str]:
    """Names in Segmentation/train; they must equal both scoring train folders and the allow list (when present)."""
    names = sorted(p.stem for p in (snap / "Segmentation/train").glob("*.bmp"))
    if not names:
        raise AdapterError(f"ram_h1200: no training images under {snap}/Segmentation/train")
    bad = [n for n in names if not ID_RE.fullmatch(n)]
    if bad:
        raise AdapterError(f"ram_h1200: malformed training image names: {bad[:5]}")
    for folder in SCORE_FOLDERS.values():
        d = snap / folder
        crops = sorted(p.name for p in d.iterdir() if p.is_dir()) if d.is_dir() else []
        if crops != names:
            raise AdapterError(f"ram_h1200: {folder} holds other identifiers than Segmentation/train "
                               f"({len(crops)} vs {len(names)})")
    if ctx.args.get("allow_list"):
        path = ctx.raw / ctx.args["allow_list"]
        if path.exists():
            if sorted(json.loads(path.read_text())["ids"]) != names:
                raise AdapterError("ram_h1200: Segmentation/train differs from the allow list")
            ctx.stats["allow_list_checked"] += 1
    return names


def metadata(ctx: Context, snap: Path, ids: list[str]) -> dict[str, dict]:
    """Metadata.xlsx rows of the training studies only ({stem: row}); filtered before any other use."""
    a = ctx.args
    path = snap / a.get("metadata", "Metadata.xlsx")
    stems = {i[:-2] for i in ids}
    rows = [r for r in read_xlsx(path, a.get("metadata_sheet", "Sheet1")) if r.get("Mapped Image Stem") in stems]
    if rows and any(c not in rows[0] for c in META_COLUMNS):
        raise AdapterError(f"ram_h1200: Metadata.xlsx lacks the columns {META_COLUMNS}")
    out = table_by(rows, "Mapped Image Stem", path)
    missing = sorted(stems - set(out))
    if missing:
        raise AdapterError(f"ram_h1200: {len(missing)} training studies have no Metadata.xlsx row, e.g. {missing[:3]}")
    return out


def check_site(ctx: Context, ident: str, row: dict) -> None:
    """Condition 'internal-site images only'; raises on any disagreement (no third-party image may be on disk)."""
    m = ID_RE.fullmatch(ident)
    internal = set(ctx.args["internal_centres"])
    if m["centre"] not in internal or row["Center"] != m["centre"]:
        raise AdapterError(f"ram_h1200: {ident}: centre token {m['centre']!r} / Metadata.xlsx Center {row['Center']!r} is not "
                           f"one internal centre of {sorted(internal)}")
    if m["side"] not in row["LR"] or row["Normalized PatientID"] != str(int(m["patient"])):
        raise AdapterError(f"ram_h1200: {ident}: side or patient differs from Metadata.xlsx (LR {row['LR']!r}, "
                           f"Normalized PatientID {row['Normalized PatientID']!r})")


def coco_for(path: Path, train: set[str]) -> tuple[dict[str, dict], dict[str, list[dict]], dict[int, str]]:
    """({id: image entry}, {id: annotations}, {category id: name}) of the training identifiers only (filtered first)."""
    d = json.loads(path.read_text())
    images = {Path(im["file_name"]).stem: im for im in d["images"] if Path(im["file_name"]).stem in train}
    image_of = {im["id"]: stem for stem, im in images.items()}
    anns: dict[str, list[dict]] = {}
    for an in d["annotations"]:
        if an["image_id"] in image_of:
            anns.setdefault(image_of[an["image_id"]], []).append(an)
    return images, anns, {c["id"]: c["name"] for c in d["categories"]}


def _image_size(path: Path, im_entry: dict | None, ident: str) -> tuple[int, int]:
    if im_entry is None or not path.exists():
        raise AdapterError(f"ram_h1200: {ident}: image or its COCO entry is missing")
    with Image.open(path) as im:
        w, h = im.size
    if (im_entry.get("width"), im_entry.get("height")) != (w, h):
        raise AdapterError(f"ram_h1200: {ident}: COCO size {im_entry.get('width')}x{im_entry.get('height')} differs from {w}x{h}")
    return w, h


def _mask_box(m: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]


# ---- mode bones -----------------------------------------------------------------------------------------------------------
def _bones(ctx: Context, snap: Path) -> Iterator[dict]:
    a = ctx.args
    cats = list(a["categories"])
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if len(set(cats)) != len(cats) or set(cats) != natives:
        raise AdapterError(f"ram_h1200 bones: adapter_args.categories must list each registry native once, got {cats}")
    skip, multi = set(a.get("skip_categories") or []), set(a.get("multi_instance") or [])
    value = {c: k + 1 for k, c in enumerate(cats)}
    ids = training_ids(ctx, snap)
    train = set(ids)
    meta = metadata(ctx, snap, ids)
    images, anns, catname = coco_for(snap / a["annotations"], train)
    out_dir = ctx.raw / "_derived" / "bones"
    out_dir.mkdir(parents=True, exist_ok=True)
    for ident in ids:
        check_site(ctx, ident, meta[ident[:-2]])
        img = snap / "Segmentation/train" / f"{ident}.bmp"
        w, h = _image_size(img, images.get(ident), ident)
        inst: dict[str, list[np.ndarray]] = {}
        for an in anns.get(ident, []):
            name = catname.get(an["category_id"])
            if name in skip:
                ctx.stats[f"skipped_category:{name}"] += 1
                continue
            if name not in value:
                raise AdapterError(f"ram_h1200 bones: {ident}: COCO category {name!r} is neither a registry native nor skipped")
            seg = dict(an["segmentation"])
            if list(seg.get("size") or []) != [h, w]:
                raise AdapterError(f"ram_h1200 bones: {ident}: RLE size {seg.get('size')} differs from the image ({h}, {w})")
            m = rle_to_mask(seg)
            if m.any():
                inst.setdefault(name, []).append(m)
            else:
                ctx.stats["empty_instance"] += 1
        if not inst:
            ctx.stats["skip:no_bone"] += 1
            continue
        union = {n: np.logical_or.reduce(ms) for n, ms in inst.items()}
        lab = paint_label_map([(value[n], m) for n, m in union.items()], (h, w))
        ctx.stats["overlap_pixels"] += int((np.sum(list(union.values()), axis=0) > 1).sum())
        ctx.stats["labelled_pixels"] += int(np.logical_or.reduce(list(union.values())).sum())
        boxes, box_labels = [], []
        for n in cats:
            if n not in inst:
                ctx.stats[f"absent:{n}"] += 1
                continue
            if n in multi:
                for m in inst[n]:
                    boxes.append(_mask_box(m))
                    box_labels.append(n)
            else:
                if len(inst[n]) > 1:
                    ctx.stats[f"pieces_merged:{n}"] += 1
                boxes.append(_mask_box(max(inst[n], key=lambda m: int(m.sum()))))
                box_labels.append(n)
        present = sorted(n for n in union if (lab == value[n]).any())
        mpath = out_dir / f"{ident}.png"
        Image.fromarray(lab).save(mpath)
        yield ctx.record(img, f"Segmentation/train/{ident}.bmp", "train", group_override=group_of(ident), labels=present,
                         boxes=boxes, box_labels=box_labels, mask=str(mpath), mask_values={str(value[n]): n for n in present},
                         mask_labels=present, size=[w, h], detection_ok=True)


# ---- modes erosion / jsn --------------------------------------------------------------------------------------------------
def _scores(ctx: Context, snap: Path, mode: str) -> Iterator[dict]:
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    values = {str(k): str(v) for k, v in a["score_values"].items()}           # JSON score -> registry native
    if not set(values.values()) <= natives:
        raise AdapterError(f"ram_h1200 {mode}: score_values map to non-registry natives")
    joints, prefix = list(a["joints"]), a["score_prefix"]
    folder = snap / SCORE_FOLDERS[mode]
    ids = training_ids(ctx, snap)
    train = set(ids)
    meta = metadata(ctx, snap, ids)
    raw_scores = json.loads((snap / a["score_file"]).read_text())
    scores = {Path(k).stem: v for k, v in raw_scores.items() if Path(k).stem in train}     # filtered before any other use
    images, anns, catname = coco_for(snap / a["boxes_file"], train)
    want = sorted(f"{j}.bmp" for j in joints)
    for ident in ids:
        check_site(ctx, ident, meta[ident[:-2]])
        s = scores.get(ident)
        if s is None or sorted(s) != sorted(prefix + j for j in joints):
            raise AdapterError(f"ram_h1200 {mode}: {ident}: score keys {sorted(s or {})} differ from the joints")
        bad = {k: v for k, v in s.items() if str(v) not in values}
        if bad:
            raise AdapterError(f"ram_h1200 {mode}: {ident}: scores outside score_values {bad}")
        native = {j: values[str(s[prefix + j])] for j in joints}
        crop_dir = folder / ident
        if sorted(p.name for p in crop_dir.iterdir()) != want:
            raise AdapterError(f"ram_h1200 {mode}: {ident}: crop files differ from {want}")
        for j in joints:
            p = crop_dir / f"{j}.bmp"
            with Image.open(p) as im:
                size = list(im.size)
            yield ctx.record(p, f"{SCORE_FOLDERS[mode]}/{ident}/{j}.bmp", "train", group_override=group_of(ident),
                             labels=[native[j]], size=size, joint=j)
        img = snap / "Segmentation/train" / f"{ident}.bmp"
        w, h = _image_size(img, images.get(ident), ident)
        by_joint: dict[str, list] = {}
        for an in anns.get(ident, []):
            name = catname.get(an["category_id"])
            if name not in native or name in by_joint:
                raise AdapterError(f"ram_h1200 {mode}: {ident}: unexpected or repeated joint box category {name!r}")
            by_joint[name] = an["bbox"]
        if set(by_joint) != set(joints):
            raise AdapterError(f"ram_h1200 {mode}: {ident}: joint boxes {sorted(by_joint)} differ from {sorted(joints)}")
        boxes, box_labels, box_joints = [], [], []
        for j in joints:
            bx = clip_box(by_joint[j], w, h)
            if bx[2] < 1 or bx[3] < 1:
                ctx.stats["box_skipped:outside_image"] += 1
                continue
            if max(abs(u - float(v)) for u, v in zip(bx, by_joint[j])) > 1e-6:
                ctx.stats["box_clipped"] += 1
            boxes.append(bx)
            box_labels.append(native[j])
            box_joints.append(j)
        yield ctx.record(img, f"Segmentation/train/{ident}.bmp", "train", group_override=group_of(ident), labels=[],
                         boxes=boxes, box_labels=box_labels, box_joints=box_joints, size=[w, h], detection_ok=False)


def iter_records(ctx: Context) -> Iterator[dict]:
    assert_not_quarantined(ctx.raw)
    snap = snapshot(ctx)
    mode = ctx.args.get("mode")
    if mode == "bones":
        yield from _bones(ctx, snap)
    elif mode in SCORE_FOLDERS:
        yield from _scores(ctx, snap, mode)
    else:
        raise AdapterError(f"ram_h1200: unknown mode {mode!r} (bones | erosion | jsn)")
