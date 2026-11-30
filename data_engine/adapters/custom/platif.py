"""PlaTiF adapter (registry platif_schatzker and platif_tibia; download_group platif; adapter_args.mode schatzker | tibia).

Layout (verified 2026-11-30 on the extracted release; member review in fetch_config platif.extract) under <raw>/:
'Patient Data_Part <i>/Patient_ID_<NNN>.mat' for i = 1-5, 186 files with distinct ids in 1-291 (MATLAB 5.0 MAT-files). Each
holds one struct named like the file, with fields im0, im1, ... (one per radiograph; 1-8 per patient, 421 in all) and, in
150 files, Coronal_CT (one coronal CT section, float 0-1, about 512 px wide; not used). Each imX has OriginalImage (2-D
float64 in [0, 1], 920-4,892 px per side), BW (uint8 {0, 1}, the tibia mask), maskedImage and label (a string '1'-'7':
Schatzker types I-VI and 7 = no tibial plateau fracture). Image-level labels: 7 144, 6 81, 2 69, 1 63, 3 26, 5 21, 4 17.
Findings (2026-11-30): (1) BW has another shape than its image in 2 radiographs (Patient_ID_047 im1, Patient_ID_081 im1:
the mask of im0 was stored again); both are skipped (skip:mask_shape) in both modes, since the crop needs the mask. (2)
Bilateral radiographs (both knees on one film) are stored once per knee, each copy with the mask of one tibia and that
knee's label (e.g. Patient_ID_092 im0 type I and im2 'no tibial plateau fracture'; descriptor: 'the left and right legs
may exhibit different fracture patterns and thus be assigned distinct Schatzker classification labels'). A whole film
would therefore carry two answers, so every record is a crop around the labelled knee (knee_crop, from the bounding box of
its tibia mask): the plateau, the femoral condyles above it and the proximal tibia and fibula below, about one plateau
width of margin. (3) Masks hold 1-6 pieces; the largest is >= 99.2% of each mask, so only the largest piece is the tibia
(smaller pieces are specks; stats speck_px). (4) maskedImage differs from OriginalImage x BW in some radiographs (an export
from another processing step); it is never read.
Splits: none (the record and the descriptor define no split): every radiograph is official train. Group = patient id
(Patient_ID_<NNN>; all radiographs of a patient, both knees, stay together; core's group hash under download_group platif
holds out the same patients in both entries).
Records: mode schatzker -> labels [label] (ungrounded classification); mode tibia -> the crop of the largest mask piece as a
label map {1: tibia}, its box (the tibia in the crop; grounded_mask and grounded_box). The crop PNG (8-bit grey, the
float image x 255) is written by atomic rename to <raw>/_derived/crops/<id>_<imX>.png, the same file for both modes, and
the mask to <raw>/_derived/masks/<id>_<imX>.png (mode tibia). Patients run in a process pool (adapter_args.workers, at most
8) and are yielded in id order.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.organ_slices import _write_png, run_jobs
from data_engine.guard import assert_not_quarantined

PART = re.compile(r"^Patient Data_Part [1-5]$")
MAT = re.compile(r"^Patient_ID_(\d{3})\.mat$")
IM = re.compile(r"^im(\d+)$")


def read_patient(path: Path) -> list[tuple[str, np.ndarray, np.ndarray, str]]:
    """[(imX, OriginalImage float, BW uint8, label str)] of one patient file, in imX order; anything unexpected raises."""
    from scipy.io import loadmat
    m = loadmat(path, squeeze_me=True, struct_as_record=False)
    keys = [k for k in m if not k.startswith("__")]
    if keys != [path.stem]:
        raise AdapterError(f"platif: {path.name} holds variables {keys}, expected [{path.stem!r}]")
    s = m[path.stem]
    fields = list(getattr(s, "_fieldnames", []))
    ims = sorted((f for f in fields if IM.match(f)), key=lambda f: int(IM.match(f).group(1)))
    if set(fields) - set(ims) - {"Coronal_CT"} or not ims:
        raise AdapterError(f"platif: {path.name} fields {fields}")
    out = []
    for f in ims:
        v = getattr(s, f)
        img, bw, label = np.asarray(v.OriginalImage), np.asarray(v.BW), str(v.label).strip()
        if img.ndim != 2 or img.dtype.kind != "f" or float(img.min()) < -1e-6 or float(img.max()) > 1 + 1e-6:
            raise AdapterError(f"platif: {path.name} {f} OriginalImage is not a 2-D image in [0, 1]")
        if not set(np.unique(bw).tolist()) <= {0, 1}:
            raise AdapterError(f"platif: {path.name} {f} BW is not binary")
        out.append((f, img, bw, label))
    return out


def largest_piece(bw: np.ndarray) -> tuple[np.ndarray, int]:
    """(mask of the largest 8-connected piece, pixels in the other pieces)."""
    from scipy import ndimage
    cc, n = ndimage.label(bw > 0, structure=np.ones((3, 3), bool))
    if n == 0:
        return bw > 0, 0
    sizes = np.bincount(cc.ravel())[1:]
    k = int(np.argmax(sizes)) + 1
    return cc == k, int(sizes.sum() - sizes[k - 1])


def knee_crop(mask: np.ndarray, side: float, above: float, below: float) -> list[int]:
    """[x0, y0, w, h] around the knee of a tibia mask: the mask's columns widened by `side` x its width on each side, from
    `above` x its width over its top row (the femoral condyles) down to `below` x its width under it (or the mask's last
    row, whichever comes first), kept inside the image."""
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    mx0, mx1, my0, my1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    mw = mx1 - mx0
    x0, x1 = max(0, int(round(mx0 - side * mw))), min(w, int(round(mx1 + side * mw)))
    y0 = max(0, int(round(my0 - above * mw)))
    y1 = min(h, my1, int(round(my0 + below * mw)))
    return [x0, y0, x1 - x0, y1 - y0]


def process(job: dict) -> tuple[list[dict], dict]:
    """Worker: one patient file -> ([record fields], stats)."""
    p = job["params"]
    stats: Counter = Counter()
    out = []
    pid = job["pid"]
    for im, img, bw, label in read_patient(Path(job["path"])):
        stats["radiographs"] += 1
        if label not in p["labels"]:
            raise AdapterError(f"platif: Patient_ID_{pid} {im} label {label!r} is not a registry native")
        if bw.shape != img.shape:
            stats["skip:mask_shape"] += 1
            continue
        tibia, speck = largest_piece(bw)
        if not tibia.any():
            stats["skip:empty_mask"] += 1
            continue
        stats["speck_px"] += speck
        x0, y0, cw, ch = knee_crop(tibia, p["side"], p["above"], p["below"])
        if min(cw, ch) < p["min_crop_px"]:
            stats["skip:small_crop"] += 1
            continue
        crop = np.ascontiguousarray((np.clip(img[y0:y0 + ch, x0:x0 + cw], 0, 1) * 255).round().astype(np.uint8))
        stem = f"{pid}_{im}"
        ipath = Path(job["out_dir"]) / "crops" / f"{stem}.png"
        _write_png(crop, ipath)
        rec = {"image": str(ipath), "im": im, "crop": [x0, y0, cw, ch], "size": [cw, ch], "source_size": [img.shape[1], img.shape[0]]}
        if p["mode"] == "schatzker":
            rec["labels"] = [label]
        else:
            m = np.ascontiguousarray(tibia[y0:y0 + ch, x0:x0 + cw]).astype(np.uint8)
            mpath = Path(job["out_dir"]) / "masks" / f"{stem}.png"
            _write_png(m, mpath)
            ys, xs = np.nonzero(m)
            box = [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]
            rec.update(mask=str(mpath), mask_values={"1": "tibia"}, mask_labels=["tibia"], labels=["tibia"],
                       boxes=[box], box_labels=["tibia"], detection_ok=False, schatzker=label)
        out.append(rec)
        stats[f"label:{label}"] += 1
    return out, dict(stats)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    mode = a.get("mode")
    if mode not in ("schatzker", "tibia"):
        raise AdapterError(f"platif: adapter_args.mode must be schatzker or tibia, not {mode!r}")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    labels = {str(k) for k in (a.get("schatzker_values") or [])}
    if mode == "schatzker" and labels != natives:
        raise AdapterError("platif: adapter_args.schatzker_values must equal the registry natives")
    if mode == "tibia" and natives != {"tibia"}:
        raise AdapterError("platif: the tibia mode needs the single native 'tibia'")
    params = {"mode": mode, "labels": labels or {str(v) for v in range(1, 8)},
              "side": float(a.get("crop_side", 0.3)), "above": float(a.get("crop_above", 0.7)),
              "below": float(a.get("crop_below", 1.5)), "min_crop_px": int(a.get("min_crop_px", 256))}
    jobs, seen = [], set()
    for part in sorted(d for d in ctx.raw.iterdir() if d.is_dir() and not d.name.startswith(("_", "."))):
        if not PART.match(part.name):
            raise AdapterError(f"platif: unexpected folder {part.name}")
        for f in sorted(part.iterdir()):
            m = MAT.match(f.name)
            if not m:
                raise AdapterError(f"platif: unexpected file {part.name}/{f.name}")
            if m.group(1) in seen:
                raise AdapterError(f"platif: Patient_ID_{m.group(1)} in two parts")
            seen.add(m.group(1))
            rel = f"{part.name}/{f.name}"
            split = ctx.official_split(rel)                   # no official split: split_default train
            if not ctx.usable(split):
                continue
            jobs.append({"path": str(f), "pid": m.group(1), "rel": rel, "split": split, "params": params,
                         "out_dir": str(ctx.raw / "_derived")})
    for job, (recs, stats) in run_jobs(jobs, int(a.get("workers", 8)), fn=process):
        ctx.stats.update(stats)
        ctx.stats[f"patients:{job['split']}"] += 1
        for r in recs:
            r = dict(r)
            image = Path(r.pop("image"))
            yield ctx.record(image, f"{job['rel']}#{r['im']}", job["split"], group_override=job["pid"], **r)
