"""PlaTiF adapter (registry platif_schatzker and platif_tibia; download_group platif; adapter_args.mode schatzker | tibia).

Layout (verified 2026-11-30 on the extracted release; member review in fetch_config platif.extract) under <raw>/:
'Patient Data_Part <i>/Patient_ID_<NNN>.mat' for i = 1-5, 186 files with distinct ids in 1-291 (MATLAB 5.0 MAT-files). Each
holds one struct named like the file, with fields im0, im1, ... (one per radiograph; 1-8 per patient, 421 in all) and, in
150 files, Coronal_CT (one coronal CT section, float 0-1, about 512 px wide; not used). Each imX has OriginalImage (2-D
float64 in [0, 1], 920-4,892 px per side), BW (uint8 {0, 1}, the tibia mask), maskedImage and label (a string '1'-'7':
Schatzker types I-VI and 7 = no tibial plateau fracture). Image-level labels: 7 144, 6 81, 2 69, 1 63, 3 26, 5 21, 4 17.
The release also holds the patient table '_downloads/Tibial Plateau Fracture Metadata.xlsx' (one row per patient: B patient
ID, I 'Fracture Type of Schatzker Classification' = 'Type 1'-'Type 6' or 'Normal', J 'Fracture of the Right (R) or Left (L)
Tibia' = R, L or 'R and L'); its type counts are the data descriptor's Table 1.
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
Findings (2026-12-01, mode schatzker): the .mat labels disagree with the spreadsheet for 4 patients (230, 235, 238, 246:
another Schatzker type on every radiograph), and 16 radiographs of patients whose fracture is on one side show the other
knee (the R / L marker on the film, or the copy of a bilateral film that masks the other knee) while carrying the
fracture type. The spreadsheet is the label source where they disagree: adapter_args.sheet_relabel maps those radiographs
from their .mat label to the spreadsheet's type, and adapter_args.other_knee lists the radiographs of the other knee,
which platif_schatzker drops (platif_tibia keeps them: their tibia masks are right). Every radiograph's (relabelled) label
must then be the spreadsheet's type or 7, a fracture patient must keep one radiograph of that type, and copies of one film
(same shape, NCC >= 0.99 at 1/8 scale) may carry the same fracture type only when the spreadsheet says 'R and L'; any
other disagreement, or a listed radiograph that is missing or has another .mat label, raises.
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
import xml.etree.ElementTree as ET
import zipfile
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
KEY = re.compile(r"^(\d{3})/(im\d+)$")
XNS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
SHEET_TYPES = {**{f"Type {i}": str(i) for i in range(1, 7)}, "Normal": "7"}
SHEET_SIDES = ("R", "L", "R and L")
COPY_NCC = 0.99                                           # same-film copies: 0.999+; distinct films of one shape: <= 0.86


def read_xlsx_rows(path: Path) -> list[dict[str, str]]:
    """Rows of the first worksheet as {column letter: text} (stdlib only: shared strings, inline strings, numbers)."""
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        shared = []
        if "xl/sharedStrings.xml" in names:
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(f"{XNS}si"):
                shared.append("".join(t.text or "" for t in si.iter(f"{XNS}t")))
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows = []
    for r in sheet.iter(f"{XNS}row"):
        row = {}
        for c in r.iter(f"{XNS}c"):
            col = re.match(r"[A-Z]+", c.get("r", ""))
            if not col:
                raise AdapterError(f"platif: {path.name}: a cell without a reference")
            kind, v = c.get("t"), c.find(f"{XNS}v")
            if kind == "s":
                val = shared[int(v.text)]
            elif kind == "inlineStr":
                val = "".join(t.text or "" for t in c.iter(f"{XNS}t"))
            else:
                val = v.text if v is not None else None
            if val is not None and str(val).strip():
                row[col.group(0)] = str(val)
        rows.append(row)
    return rows


def read_sheet(path: Path) -> dict[str, tuple[str, str]]:
    """{patient id 'NNN': (label '1'-'7', side 'R' | 'L' | 'R and L')} from the release's patient table (header row: B
    'Patient ID', I '... Schatzker Classification', J '... Right (R) or Left (L) Tibia'); anything unexpected raises."""
    rows = read_xlsx_rows(path)
    head = rows[0] if rows else {}
    if (head.get("B", "").strip() != "Patient ID" or "Schatzker" not in head.get("I", "")
            or "Right (R) or Left (L)" not in head.get("J", "")):
        raise AdapterError(f"platif: {path.name}: unexpected header {head}")
    out = {}
    for row in rows[1:]:
        if not row:
            continue                                      # formatted but empty rows at the end
        try:
            pid = "%03d" % int(float(row["B"]))
            typ, side = SHEET_TYPES[row["I"].strip()], row["J"].strip()
        except (KeyError, ValueError) as e:
            raise AdapterError(f"platif: {path.name}: unreadable row {row}") from e
        if side not in SHEET_SIDES or pid in out:
            raise AdapterError(f"platif: {path.name}: patient {pid} side {side!r} (or listed twice)")
        out[pid] = (typ, side)
    return out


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


def film_copies(rads: list[tuple[str, np.ndarray, np.ndarray, str]]) -> list[tuple[str, str]]:
    """Pairs (imA, imB) of radiographs that are copies of one film: same shape and NCC >= COPY_NCC at 1/8 scale."""
    small = [(im, img[::8, ::8].astype(np.float64)) for im, img, _, _ in rads]
    pairs = []
    for i in range(len(small)):
        for j in range(i + 1, len(small)):
            (a, x), (b, y) = small[i], small[j]
            if x.shape != y.shape:
                continue
            x, y = x.ravel() - x.mean(), y.ravel() - y.mean()
            den = float(np.sqrt((x * x).sum() * (y * y).sum()))
            if den > 0 and float((x * y).sum()) / den >= COPY_NCC:
                pairs.append((a, b))
    return pairs


def sheet_labels(pid: str, rads: list, job: dict, stats: Counter) -> dict[str, str | None]:
    """Mode schatzker: {imX: the label to use, or None for a radiograph of the other knee}, after the spreadsheet rules
    (module docstring); any disagreement the registry does not list raises."""
    typ, side = job["sheet"]
    relabel, other = job["relabel"], set(job["other_knee"])
    eff: dict[str, str | None] = {}
    for im, _, _, label in rads:
        if im in relabel:
            mat, new = relabel[im]
            if label != mat or new != typ:
                raise AdapterError(f"platif: Patient_ID_{pid} {im} has .mat label {label!r} (listed {mat!r} -> {new!r}); "
                                   f"the spreadsheet says {typ!r} {side!r}")
            stats[f"sheet_relabel:{mat}->{new}"] += 1
            label = new
        if im in other:
            if typ == "7" or side not in ("R", "L") or label != typ:
                raise AdapterError(f"platif: Patient_ID_{pid} {im} is listed as the other knee, but its label is {label!r} "
                                   f"and the spreadsheet says {typ!r} {side!r}")
            eff[im] = None
            continue
        if label not in ({"7"} if typ == "7" else {typ, "7"}):
            raise AdapterError(f"platif: Patient_ID_{pid} {im} label {label!r} disagrees with the spreadsheet ({typ!r} "
                               f"{side!r}); list it in adapter_args.sheet_relabel or other_knee")
        eff[im] = label
    if typ != "7" and typ not in eff.values():
        raise AdapterError(f"platif: Patient_ID_{pid} keeps no radiograph of the spreadsheet's type {typ!r}")
    for a, b in film_copies(rads):
        stats["film_copy_pairs"] += 1
        if eff[a] is not None and eff[a] == eff[b] != "7" and side != "R and L":
            raise AdapterError(f"platif: Patient_ID_{pid} {a} and {b} are copies of one film and both carry type "
                               f"{eff[a]!r}, but the spreadsheet names one side ({side!r}): list the other knee's copy "
                               f"in adapter_args.other_knee")
    return eff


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
    """Worker: one patient file -> ([record fields], stats). stats['ims'] lists the patient's radiographs (popped by the
    caller, which checks that every listed radiograph exists)."""
    p = job["params"]
    stats: Counter = Counter()
    out = []
    pid = job["pid"]
    rads = read_patient(Path(job["path"]))
    for im, _, _, label in rads:
        if label not in p["labels"]:
            raise AdapterError(f"platif: Patient_ID_{pid} {im} label {label!r} is not a registry native")
    eff = sheet_labels(pid, rads, job, stats) if p["mode"] == "schatzker" else {im: lab for im, _, _, lab in rads}
    for im, img, bw, _ in rads:
        stats["radiographs"] += 1
        label = eff[im]
        if label is None:
            stats["skip:other_knee"] += 1
            continue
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
                       boxes=[box], box_labels=["tibia"], detection_ok=False)
        out.append(rec)
        stats[f"label:{label if p['mode'] == 'schatzker' else 'tibia'}"] += 1
    stats = dict(stats)
    stats["ims"] = [im for im, _, _, _ in rads]
    return out, stats


def _listed(a: dict, name: str, value_ok) -> dict[str, dict]:
    """adapter_args.<name> {'NNN/imX': value} -> {pid: {imX: value}}; malformed keys or values raise."""
    out: dict[str, dict] = {}
    for k, v in (a.get(name) or {}).items():
        m = KEY.match(str(k))
        if not m or not value_ok(v):
            raise AdapterError(f"platif: adapter_args.{name} entry {k!r}: {v!r}")
        out.setdefault(m.group(1), {})[m.group(2)] = v
    return out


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
    sheet, relabel, other = {}, {}, {}
    if mode == "schatzker":
        if not a.get("label_sheet"):
            raise AdapterError("platif: the schatzker mode needs adapter_args.label_sheet (the release's patient table)")
        sheet = read_sheet(ctx.raw / a["label_sheet"])
        relabel = _listed(a, "sheet_relabel",
                          lambda v: isinstance(v, list) and len(v) == 2 and all(str(x) in labels for x in v))
        relabel = {pid: {im: [str(x) for x in v] for im, v in d.items()} for pid, d in relabel.items()}
        other = _listed(a, "other_knee", lambda v: isinstance(v, str) and v.strip() != "")
        both = sorted(f"{pid}/{im}" for pid in relabel for im in relabel[pid] if im in other.get(pid, {}))
        if both:
            raise AdapterError(f"platif: listed both in sheet_relabel and in other_knee: {both}")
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
            pid = m.group(1)
            if pid in seen:
                raise AdapterError(f"platif: Patient_ID_{pid} in two parts")
            seen.add(pid)
            if mode == "schatzker" and pid not in sheet:
                raise AdapterError(f"platif: Patient_ID_{pid} has no row in {a['label_sheet']}")
            rel = f"{part.name}/{f.name}"
            split = ctx.official_split(rel)                   # no official split: split_default train
            if not ctx.usable(split):
                continue
            jobs.append({"path": str(f), "pid": pid, "rel": rel, "split": split, "params": params,
                         "out_dir": str(ctx.raw / "_derived"), "sheet": sheet.get(pid),
                         "relabel": relabel.get(pid, {}), "other_knee": sorted(other.get(pid, {}))})
    listed = {f"{pid}/{im}" for d in (relabel, other) for pid in d for im in d[pid]}
    found: set[str] = set()
    for job, (recs, stats) in run_jobs(jobs, int(a.get("workers", 8)), fn=process):
        stats = dict(stats)
        found |= {f"{job['pid']}/{im}" for im in stats.pop("ims")} & listed
        ctx.stats.update(stats)
        ctx.stats[f"patients:{job['split']}"] += 1
        for r in recs:
            r = dict(r)
            image = Path(r.pop("image"))
            yield ctx.record(image, f"{job['rel']}#{r['im']}", job["split"], group_override=job["pid"], **r)
    if listed - found:
        raise AdapterError(f"platif: listed radiographs not in the release: {sorted(listed - found)}")
