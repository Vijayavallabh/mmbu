"""RAM-W600 adapter (registry entries ram_w600_wrist_bones, mode bones, and ram_w600_erosion_score, mode erosion;
download_group ram_w600).

Layout (verified 2026-11-28 on the allow-listed snapshot of Hugging Face TokyoTechMagicYang/RAM-W600 at revision
98af1c15, 3,751 files fetched through fetch_config ram_w600.hf.allow_from), under <raw>/<adapter_args.snapshot>/:
  BoneSegmentation/images/<id>.bmp            wrist crops, 8-bit grey, 600 x 600 (one 720 x 720). The release keeps every
                                              split in this folder, so only training identifiers were fetched
  BoneSegmentation/masks/train/<id>.npy       int8 (14, H, W), values 0/1, aligned with the image; channel k is README
                                              channel k (adapter_args.channels, Capitate ... Metacarpal5th). Channels
                                              overlap where bones overlap on the radiograph (8.7% of the labelled area on
                                              average, at most 14%, measured on 60 training masks)
  SvdHBEScoreClassification/train/<id>/<joint>.bmp   six joint-surface crops per hand (DistalRadius, DistalUlna, Lunate,
                                              Metacarpal1st, Scaphoid, Trapzium), grey RGB, about 100-120 px square
  SvdHBEScoreClassification/JointBE_SvdH_GT.json     [{identifier, patient_id, study_id, hand, joints{6}}] for all 800
                                              scored hands of EVERY split
  JointLocationDetection/images/<id>.bmp      the whole wrist crop of each scored hand, 600 x 600 (grey L or RGB)
  JointLocationDetection/Joints.coco.json     800 images x 6 joint boxes (categories DistalRadius ... Trapzium) of EVERY split
  Metadata.xlsx                               sheet 'Filtered', one row per study ('Mapped Image Stem' = <pppp>_<ssss>) with
                                              PatientID, InstitutionName and per hand the six joint scores ('1st MC_L' ...
                                              'DU_R'); every split and the external-centre images
<id> = <PatientID>_<StudyID>_<L|R> (4 + 4 digits). External-centre images are named EXT_<nnnn>_<nnnn>_<L|R>.

Splits: the training identifiers of a task are the names in its official train folder (BoneSegmentation/masks/train or
SvdHBEScoreClassification/train) minus adapter_args.cross_task_drop (training images of one task that are validation or
test images of the other). When adapter_args.allow_list exists, they must equal its per-task list. No other identifier is
looked up. Each label table is filtered to the training identifiers before any other use: Metadata.xlsx rows by study,
JointBE_SvdH_GT.json rows by identifier, Joints.coco.json images by file name and then annotations by image id.
Validation and test folders are never listed. Any of these on disk raises: an identifier on a drop list, an EXT_*
identifier, or an image of an external institution (adapter_args.external_institutions).
Condition 'internal-site images only' (registry batch 5): an identifier whose Metadata.xlsx InstitutionName is not in
adapter_args.internal_institutions is skipped (stat skip:institution:<name>). TUOMC (12 erosion and 2 segmentation training
hands of patients 0172 and 0175) is not named by the paper, but the RAM verifier showed it is RAM-H1200's internal centre HU2
(the paper's Table 8b counts it under HU), so internal_institutions lists it (coordinator decision 2026-11-28, reversing the
earlier skip).

Mode bones: one record per image. The label map <raw>/_derived/bones/<id>.png (uint8, value = channel + 1) is painted in
decreasing order of channel area, so a pixel of two bones goes to the smaller one: the larger bone loses the overlapping
sliver, and boxes are not affected. Each bone gets one box, the extent of the largest 8-connected component of its full
channel (5 training channels hold a second component of 22-167 px). labels = mask_labels = the bones present.
Mode erosion: per hand, six crop records (labels = [score of that joint]) and one whole-image record (labels = []; boxes =
the six COCO joint boxes clipped to the image; box_labels = their scores; detection_ok false). Scores come from Metadata.xlsx
(adapter_args.label_columns + '_' + side). On training hands, JointBE_SvdH_GT.json agrees with Metadata.xlsx for every
HMCRD, SCGH and TUOMC hand. For every HU hand it holds 0 for all six joints, although 331 of the 1,002 HU training joint
scores in Metadata.xlsx are non-zero, and the Metadata.xlsx HU distribution matches paper Table 8b. The JSON is therefore
only a cross-check: a disagreement other than 'JSON 0, Metadata.xlsx non-zero' at an institution of
adapter_args.json_zeroed_institutions raises.
Group = PatientID (the 4-digit prefix, equal to Metadata.xlsx PatientID). The holdout uses the download group key, so both
entries hold out the same patients.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, clip_box
from data_engine.adapters.custom.ram_common import largest_component_box, paint_label_map, read_xlsx, table_by
from data_engine.guard import assert_not_quarantined

ID_RE = re.compile(r"(?P<patient>\d{4})_(?P<study>\d{4})_(?P<side>[LR])")
META_COLUMNS = ("Mapped Image Stem", "PatientID", "InstitutionName")


# ---- training identifiers, metadata and the site condition ---------------------------------------------------------------
def snapshot(ctx: Context) -> Path:
    snap = ctx.raw / ctx.args.get("snapshot", "_hf/TokyoTechMagicYang__RAM-W600")
    assert_not_quarantined(snap)
    if not snap.is_dir():
        raise AdapterError(f"ram_w600: snapshot folder missing: {snap}")
    return snap


def training_ids(ctx: Context, snap: Path, mode: str) -> list[str]:
    """The task's training identifiers: names in its official train folder minus cross_task_drop (checked against the
    allow list when present). Raises on an external-centre or malformed name and on a dropped identifier on disk."""
    a = ctx.args
    if mode == "bones":
        names = sorted(p.stem for p in (snap / "BoneSegmentation/masks/train").glob("*.npy"))
        key = "segmentation_ids"
    else:
        folder = snap / "SvdHBEScoreClassification/train"
        names = sorted(p.name for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []
        key = "erosion_ids"
    if not names:
        raise AdapterError(f"ram_w600 {mode}: no training identifiers on disk under {snap}")
    bad = [n for n in names if not ID_RE.fullmatch(n)]
    if bad:
        raise AdapterError(f"ram_w600 {mode}: external-centre or malformed identifiers in the training folder: {bad[:5]}")
    dropped = sorted(set(a.get("cross_task_drop") or []) & set(names))
    if dropped:
        raise AdapterError(f"ram_w600 {mode}: {len(dropped)} identifiers of cross_task_drop (validation or test images of "
                           f"the other task) are on disk, e.g. {dropped[:3]}; they must never be fetched")
    if a.get("allow_list"):
        path = ctx.raw / a["allow_list"]
        if path.exists():
            listed = sorted(json.loads(path.read_text())[key])
            if listed != names:
                extra, missing = sorted(set(names) - set(listed)), sorted(set(listed) - set(names))
                raise AdapterError(f"ram_w600 {mode}: training folder differs from the allow list {key} "
                                   f"(not listed {extra[:3]}, missing {missing[:3]})")
            ctx.stats["allow_list_checked"] += 1
    return names


def metadata(ctx: Context, snap: Path, ids: list[str]) -> dict[str, dict]:
    """Metadata.xlsx rows of the training studies only ({study stem: row}); the table is filtered before any other use."""
    a = ctx.args
    path = snap / a.get("metadata", "Metadata.xlsx")
    stems = {i[:9] for i in ids}
    rows = [r for r in read_xlsx(path, a.get("metadata_sheet", "Filtered")) if r.get("Mapped Image Stem") in stems]
    if rows and any(c not in rows[0] for c in META_COLUMNS):
        raise AdapterError(f"ram_w600: Metadata.xlsx lacks the columns {META_COLUMNS}")
    out = table_by(rows, "Mapped Image Stem", path)
    missing = sorted(stems - set(out))
    if missing:
        raise AdapterError(f"ram_w600: {len(missing)} training studies have no Metadata.xlsx row, e.g. {missing[:3]}")
    return out


def internal(ctx: Context, ident: str, row: dict) -> bool:
    """Condition 'internal-site images only'. External institutions raise (their images are never fetched); any other
    institution not on internal_institutions is skipped and counted."""
    a = ctx.args
    inst = row["InstitutionName"]
    if inst in set(a.get("external_institutions") or []):
        raise AdapterError(f"ram_w600: {ident} is an image of the external source {inst}; it must never be on disk")
    if inst not in set(a["internal_institutions"]):
        ctx.stats[f"skip:institution:{inst}"] += 1
        return False
    try:
        same = int(float(row["PatientID"])) == int(ident[:4])
    except ValueError:
        same = False
    if not same:
        raise AdapterError(f"ram_w600: {ident}: Metadata.xlsx PatientID {row['PatientID']!r} differs from the identifier")
    return True


# ---- mode bones -----------------------------------------------------------------------------------------------------------
def _bones(ctx: Context, snap: Path) -> Iterator[dict]:
    a = ctx.args
    channels = list(a["channels"])
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if len(set(channels)) != len(channels) or set(channels) != natives:
        raise AdapterError(f"ram_w600 bones: adapter_args.channels must list each registry native once, got {channels}")
    ids = training_ids(ctx, snap, "bones")
    meta = metadata(ctx, snap, ids)
    out_dir = ctx.raw / "_derived" / "bones"
    out_dir.mkdir(parents=True, exist_ok=True)
    for ident in ids:
        if not internal(ctx, ident, meta[ident[:9]]):
            continue
        img = snap / "BoneSegmentation/images" / f"{ident}.bmp"
        if not img.exists():
            raise AdapterError(f"ram_w600 bones: image missing for training identifier {ident}")
        with Image.open(img) as im:
            w, h = im.size
        m = np.load(snap / "BoneSegmentation/masks/train" / f"{ident}.npy", allow_pickle=False)
        if m.shape != (len(channels), h, w):
            raise AdapterError(f"ram_w600 bones: {ident}: mask shape {m.shape} does not match ({len(channels)}, {h}, {w})")
        if not set(np.unique(m).tolist()) <= {0, 1}:
            raise AdapterError(f"ram_w600 bones: {ident}: mask values outside 0/1")
        b = m.astype(bool)
        area = b.reshape(len(channels), -1).sum(axis=1)
        lab = paint_label_map([(c + 1, b[c]) for c in range(len(channels)) if area[c]], (h, w))   # smaller bones win
        ctx.stats["overlap_pixels"] += int((b.sum(axis=0) > 1).sum())
        ctx.stats["labelled_pixels"] += int(b.any(axis=0).sum())
        boxes, box_labels = [], []
        for c, nat in enumerate(channels):
            if not area[c]:
                ctx.stats[f"channel_empty:{nat}"] += 1
                continue
            box, _, n = largest_component_box(b[c])
            if n > 1:
                ctx.stats["channels_with_extra_components"] += 1
            boxes.append(box)
            box_labels.append(nat)
        present = sorted(nat for c, nat in enumerate(channels) if (lab == c + 1).any())
        mpath = out_dir / f"{ident}.png"
        Image.fromarray(lab).save(mpath)
        yield ctx.record(img, f"BoneSegmentation/images/{ident}.bmp", "train", group_override=ident[:4],
                         labels=present, boxes=boxes, box_labels=box_labels, mask=str(mpath),
                         mask_values={str(channels.index(n) + 1): n for n in present}, mask_labels=present,
                         size=[w, h], detection_ok=True)


# ---- mode erosion ---------------------------------------------------------------------------------------------------------
def _erosion(ctx: Context, snap: Path) -> Iterator[dict]:
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    columns = dict(a["label_columns"])                      # joint (crop stem, JSON key, COCO category) -> column prefix
    values = {str(k): str(v) for k, v in a["score_values"].items()}          # Metadata.xlsx cell -> registry native
    if not set(values.values()) <= natives:
        raise AdapterError(f"ram_w600 erosion: score_values map to non-registry natives {sorted(set(values.values()) - natives)}")
    zeroed = set(a.get("json_zeroed_institutions") or [])
    ids = training_ids(ctx, snap, "erosion")
    train = set(ids)
    meta = metadata(ctx, snap, ids)
    # every JSON table is filtered to the training identifiers before any other use
    gt: dict[str, dict] = {}
    for e in [e for e in json.loads((snap / a["json_check"]).read_text()) if e.get("identifier") in train]:
        if e["identifier"] in gt:
            raise AdapterError(f"ram_w600 erosion: {a['json_check']} lists {e['identifier']} twice")
        gt[e["identifier"]] = e
    coco = json.loads((snap / a["boxes_file"]).read_text())
    images = {Path(im["file_name"]).stem: im for im in coco["images"] if Path(im["file_name"]).stem in train}
    image_of = {im["id"]: stem for stem, im in images.items()}
    anns: dict[str, list[dict]] = {}
    for an in coco["annotations"]:
        if an["image_id"] in image_of:
            anns.setdefault(image_of[an["image_id"]], []).append(an)
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    want = sorted(f"{j}.bmp" for j in columns)
    for ident in ids:
        row = meta[ident[:9]]
        if not internal(ctx, ident, row):
            continue
        side, inst = ident[-1], row["InstitutionName"]
        cells = {j: row.get(f"{p}_{side}", "") for j, p in columns.items()}
        bad = {j: v for j, v in cells.items() if v not in values}
        if bad:
            raise AdapterError(f"ram_w600 erosion: {ident}: scores outside score_values {bad}")
        e = gt.get(ident)
        if e is None or e.get("hand") != side or e.get("patient_id") != ident[:4] or e.get("study_id") != ident[5:9]:
            raise AdapterError(f"ram_w600 erosion: {ident}: no matching row in {a['json_check']}")
        for j, v in cells.items():
            jv = str(e["joints"][j])
            if jv == v:
                ctx.stats["json_agrees"] += 1
            elif inst in zeroed and jv == "0":
                ctx.stats[f"json_zero_metadata_nonzero:{inst}"] += 1
            else:
                raise AdapterError(f"ram_w600 erosion: {ident} {j}: Metadata.xlsx {v!r} vs {a['json_check']} {jv!r} ({inst})")
        crop_dir = snap / "SvdHBEScoreClassification/train" / ident
        if sorted(p.name for p in crop_dir.iterdir()) != want:
            raise AdapterError(f"ram_w600 erosion: {ident}: crop files differ from {want}")
        for j in sorted(columns):
            p = crop_dir / f"{j}.bmp"
            with Image.open(p) as im:
                size = list(im.size)
            yield ctx.record(p, f"SvdHBEScoreClassification/train/{ident}/{j}.bmp", "train", group_override=ident[:4],
                             labels=[values[cells[j]]], size=size, joint=j)
        im_entry = images.get(ident)
        p = snap / "JointLocationDetection/images" / f"{ident}.bmp"
        if im_entry is None or not p.exists():
            raise AdapterError(f"ram_w600 erosion: {ident}: whole image or its {a['boxes_file']} entry is missing")
        with Image.open(p) as im:
            w, h = im.size
        if (im_entry.get("width"), im_entry.get("height")) != (w, h):
            raise AdapterError(f"ram_w600 erosion: {ident}: {a['boxes_file']} size differs from the image {w}x{h}")
        by_joint: dict[str, list] = {}
        for an in anns.get(ident, []):
            name = cats.get(an["category_id"])
            if name not in columns or name in by_joint:
                raise AdapterError(f"ram_w600 erosion: {ident}: unexpected or repeated box category {name!r}")
            by_joint[name] = an["bbox"]
        if set(by_joint) != set(columns):
            raise AdapterError(f"ram_w600 erosion: {ident}: boxes for {sorted(by_joint)}, expected {sorted(columns)}")
        boxes, box_labels, box_joints = [], [], []
        for j in sorted(columns):
            bx = clip_box(by_joint[j], w, h)
            if bx[2] < 1 or bx[3] < 1:
                ctx.stats["box_skipped:outside_image"] += 1
                continue
            if max(abs(u - float(v)) for u, v in zip(bx, by_joint[j])) > 1e-6:
                ctx.stats["box_clipped"] += 1
            boxes.append(bx)
            box_labels.append(values[cells[j]])
            box_joints.append(j)
        yield ctx.record(p, f"JointLocationDetection/images/{ident}.bmp", "train", group_override=ident[:4],
                         labels=[], boxes=boxes, box_labels=box_labels, box_joints=box_joints, size=[w, h],
                         detection_ok=False)


def iter_records(ctx: Context) -> Iterator[dict]:
    assert_not_quarantined(ctx.raw)
    snap = snapshot(ctx)
    mode = ctx.args.get("mode")
    if mode == "bones":
        yield from _bones(ctx, snap)
    elif mode == "erosion":
        yield from _erosion(ctx, snap)
    else:
        raise AdapterError(f"ram_w600: unknown mode {mode!r} (bones | erosion)")
