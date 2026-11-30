"""HaN-Seg adapter (registry entry hanseg_ct; download_group hanseg).

Layout (verified 2026-11-29 on the extracted release; member review in fetch_config hanseg.extract) under
<raw>/HaN-Seg/ (adapter_args.root): README.md, LICENSE.txt and set_1/ = OAR_data.csv (per-case OAR availability 1, 0.5 or
0; ';'-separated, first column the case), patient_data.csv and the folders case_01 ... case_42, each holding
case_NN_IMG_CT.nrrd, case_NN_IMG_MR_T1.nrrd and one case_NN_OAR_<native>.seg.nrrd per available organ-at-risk (30; 29 in
case_19, which has no OpticChiasm: OAR_data.csv 0). NRRD: attached gzip data, 3-D, left-posterior-superior space with
axis-aligned positive spacings. CT 'short' (31 cases) or 'int' (11) holding HU (minimum -1000 in every case, maximum
2,810-3,000); 512 x 512 (7 cases) or 1024 x 1024 (35) pixels of 0.52-1.56 mm, 116-323 slices of 2 or 3 mm. Every OAR mask
is 'unsigned char' with values {0, 1} on exactly the CT grid (sizes, directions, origin), and no two masks of a case share
a voxel, so the label map that merges them (adapter_args.mask_values, the challenge LABEL_dict values) is lossless.
case_19's scan ends at mid-orbit level, and twelve of its masks reach its last slice: the four OAR_data.csv marks 0.5
(Brainstem, OpticNrv_L, OpticNrv_R, Pituitary; stats partial_oar:<native>) and eight it marks 1 (A_Carotid_L/R,
Eye_AL/AR, Eye_PL/PR, Glnd_Lacrimal_L/R). On every slice inside the scan they are delineated, so all are used as is; in
the other 41 cases no mask touches the first or last slice. The MR volumes have no masks and are not registered to CT;
they are never opened.
Splits: set folders map through adapter_args.sets (set_1 = Set 1, the challenge's public training cases); Set 2 (the 14
hidden test cases) is not in the release, and any other folder is 'unknown' and never opened. The split is decided from
the set folder before any file in it is read. Group = case (one CT per patient), so core's group hash under
download_group hanseg holds out whole patients.
Guards (AdapterError): a case folder holding anything but its CT, its MR and OAR masks of registry natives; an OAR file
present where OAR_data.csv says 0 or missing where it says 1 / 0.5 (oar_table_columns maps the table's eye columns to the
mask natives); a mask that is not binary, not on the CT grid or empty; two masks sharing a voxel (a new release with
overlaps needs a decision first); CT values outside int16; a case folder missing from the table or a table case without a
folder. A CT without air (no voxel below -500 HU) is skipped (skip:no_air_not_hu).
Volumes are reoriented to RAS (nibabel's closest canonical orientation: axis 0 grows toward the patient's right) and axial
slices are shown in radiological convention (generic._display: anterior up, patient right on the viewer's left).
Laterality: in each lateral_pairs [right, left] present in a case, the right structure's mean RAS x index must exceed the
left's (organ_slices.lateral_failures); a case that fails any pair is skipped whole (skip:laterality).
Slices (organ_slices.per_class_picks): a class counts on a slice with >= min_mm2[class] mm2 (default min_mm2_default); per
class present in the case, its largest axial cross-section plus up to per_class_slices more, evenly spaced over its
slices; the union is capped at max_slices with every class's largest section first and the rarest classes first, so the
small organs (cochleae, pituitary, optic chiasm, lacrimal glands) keep their sections. msv_ok = the slice is some class's
largest section.
Rendering of a chosen slice: a window drawn by a generator seeded by (download group, case, slice): window_rules in
order (a rule applies when one of its classes counts on the slice and a draw < its prob: bone windows for the cochleae,
brain windows for the intracranial and optic structures), else one of ct_windows (soft tissue). With probability
body_crop_prob (a second generator) the slice is cropped to the patient (body_box: the 8-connected pieces of the
> body_crop_hu region that hold labelled pixels, the labelled pixels, plus body_crop_margin_mm on every side, widened to a
square and kept inside the slice); the record's crop field is [x0, y0, w, h] in the full slice, null when uncropped. The
fields of view span 500-800 mm, so a head fills about a quarter of the slice width, and the cropped half keeps the small
organs readable at the 512-pixel storage size. Then pieces of a class under its min_mm2 are erased (stats erased_px /
erased_class). Boxes (registry tasks: one per 8-connected piece; organ_slices.class_boxes 'components'): a class is boxed
on a slice only when every one of its pieces keeps a shorter side of >= box_min_side_px at the renderer's storage size
(longest side box_storage_side = harness_view.ViewConfig.max_side); otherwise it stays mask-grounded there (stats
unboxed_small:<native>). So a boxed class's boxes are always complete, and detection_ok is false only where a boxed class
has more than max_boxes pieces. labels[0] is the largest class on the slice; body_part is the entry's body_part.
Slice PNGs are written by atomic rename to <raw>/_derived/slices/<case>/. Cases run in a process pool (adapter_args.workers,
at most organ_slices.MAX_WORKERS) and are yielded in case order.
"""
from __future__ import annotations

import csv
import gzip
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.organ_slices import (_write_png, class_boxes, erase_small, lateral_failures,
                                                      per_class_picks, run_jobs, slice_counts)
from data_engine.adapters.generic import _display, _square_pixels
from data_engine.adapters.masks import EIGHT
from data_engine.guard import assert_not_quarantined

CASE_DIR = re.compile(r"^case_\d{2}$")
NRRD_TYPES = {
    "signed char": "i1", "int8": "i1", "int8_t": "i1",
    "uchar": "u1", "unsigned char": "u1", "uint8": "u1", "uint8_t": "u1",
    "short": "i2", "short int": "i2", "signed short": "i2", "signed short int": "i2", "int16": "i2", "int16_t": "i2",
    "ushort": "u2", "unsigned short": "u2", "unsigned short int": "u2", "uint16": "u2", "uint16_t": "u2",
    "int": "i4", "signed int": "i4", "int32": "i4", "int32_t": "i4",
    "uint": "u4", "unsigned int": "u4", "uint32": "u4", "uint32_t": "u4",
    "float": "f4", "double": "f8",
}
SPACES = {"left-posterior-superior": "LPS", "lps": "LPS", "right-anterior-superior": "RAS", "ras": "RAS"}
_VEC = re.compile(r"\(([^()]*)\)")


# ---- NRRD ------------------------------------------------------------------------------------------------------------
def read_nrrd(path: Path, header_only: bool = False) -> tuple[np.ndarray | None, dict]:
    """Attached-data NRRD (raw or gzip encoding, 3 dimensions, space directions and origin) -> (array indexed [i, j, k]
    in file axis order, header {type, sizes, space, directions (3x3, column a = world vector of voxel axis a, in the
    file's space), origin, fields}). Detached data, line/byte skips and other encodings are refused."""
    with open(path, "rb") as f:
        magic = f.readline()
        if not re.fullmatch(rb"NRRD000[1-5]\r?\n", magic):
            raise AdapterError(f"{path}: not an NRRD file")
        fields: dict[str, str] = {}
        while True:
            line = f.readline()
            if not line:
                raise AdapterError(f"{path}: header without the blank line that ends it")
            text = line.decode("latin-1").rstrip("\r\n")
            if text == "":
                break
            if text.startswith("#") or ":=" in text:          # comments and key/value pairs carry no geometry
                continue
            key, sep, value = text.partition(": ")
            if not sep:
                raise AdapterError(f"{path}: malformed header line {text[:60]!r}")
            fields[key.strip().lower()] = value.strip()
        offset = f.tell()
    for key in ("data file", "datafile"):
        if key in fields:
            raise AdapterError(f"{path}: detached data ({key}) is not supported")
    for key in ("line skip", "lineskip", "byte skip", "byteskip"):
        if fields.get(key, "0") != "0":
            raise AdapterError(f"{path}: {key} is not supported")
    if fields.get("dimension") != "3":
        raise AdapterError(f"{path}: dimension {fields.get('dimension')!r}, expected 3")
    kind = NRRD_TYPES.get(fields.get("type", "").lower())
    if kind is None:
        raise AdapterError(f"{path}: unsupported type {fields.get('type')!r}")
    space = SPACES.get(fields.get("space", "").lower())
    if space is None:
        raise AdapterError(f"{path}: unsupported space {fields.get('space')!r}")
    sizes = [int(v) for v in fields.get("sizes", "").split()]
    dirs = [[float(x) for x in v.split(",")] for v in _VEC.findall(fields.get("space directions", ""))]
    origin = [[float(x) for x in v.split(",")] for v in _VEC.findall(fields.get("space origin", ""))]
    if len(sizes) != 3 or len(dirs) != 3 or any(len(d) != 3 for d in dirs) or len(origin) != 1 or len(origin[0]) != 3:
        raise AdapterError(f"{path}: sizes / space directions / space origin are not 3D")
    dt = np.dtype(kind)
    if dt.itemsize > 1:
        endian = fields.get("endian")
        if endian not in ("little", "big"):
            raise AdapterError(f"{path}: multi-byte type without endian")
        dt = dt.newbyteorder("<" if endian == "little" else ">")
    head = {"type": fields["type"], "sizes": sizes, "space": space, "directions": np.array(dirs, dtype=np.float64).T,
            "origin": np.array(origin[0], dtype=np.float64), "fields": fields}
    if header_only:
        return None, head
    encoding = fields.get("encoding", "").lower()
    with open(path, "rb") as f:
        f.seek(offset)
        payload = f.read()
    if encoding in ("gzip", "gz"):
        payload = gzip.decompress(payload)
    elif encoding != "raw":
        raise AdapterError(f"{path}: unsupported encoding {encoding!r}")
    n = math.prod(sizes)
    if len(payload) != n * dt.itemsize:
        raise AdapterError(f"{path}: {len(payload)} data bytes, expected {n * dt.itemsize}")
    arr = np.frombuffer(payload, dtype=dt, count=n).reshape(sizes[::-1]).transpose(2, 1, 0)   # first axis fastest
    return arr, head


def ras_affine(head: dict) -> np.ndarray:
    """4x4 voxel -> RAS mm affine of an NRRD header."""
    aff = np.eye(4)
    aff[:3, :3] = head["directions"]
    aff[:3, 3] = head["origin"]
    if head["space"] == "LPS":
        aff = np.diag([-1.0, -1.0, 1.0, 1.0]) @ aff
    return aff


def same_grid(a: dict, b: dict) -> bool:
    return a["sizes"] == b["sizes"] and a["space"] == b["space"] and \
        np.allclose(a["directions"], b["directions"], atol=1e-4) and np.allclose(a["origin"], b["origin"], atol=1e-3)


def to_canonical(arrays: list[np.ndarray], affine: np.ndarray) -> tuple[list[np.ndarray], np.ndarray, list[float]]:
    """Reorder / flip the voxel axes of arrays on one grid so that axis 0 grows toward the patient's right, 1 anterior,
    2 superior (nibabel's closest canonical orientation) -> (arrays, new affine, voxel sizes in mm)."""
    import nibabel.orientations as no
    ornt = no.io_orientation(affine)
    out = [no.apply_orientation(a, ornt) for a in arrays]
    aff = affine @ no.inv_ornt_aff(ornt, arrays[0].shape)
    return out, aff, [float(np.linalg.norm(aff[:3, a])) for a in range(3)]


# ---- release layout ----------------------------------------------------------------------------------------------------
def read_oar_table(path: Path, natives: list[str], columns: dict[str, str]) -> dict[str, dict[str, float]]:
    """OAR_data.csv -> {case: {native: availability 1 | 0.5 | 0}}; `columns` renames table columns to natives."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f, delimiter=";") if r and any(c.strip() for c in r)]
    names = [columns.get(h.strip(), h.strip()) for h in rows[0][1:]]
    if sorted(names) != sorted(natives):
        raise AdapterError(f"hanseg: {path.name} columns {sorted(names)} (after oar_table_columns) differ from the natives")
    table = {}
    for r in rows[1:]:
        vals = [float(x) for x in r[1:]]
        if len(vals) != len(names) or any(v not in (0.0, 0.5, 1.0) for v in vals):
            raise AdapterError(f"hanseg: {path.name} row {r[0]!r} is not one of 1 / 0.5 / 0 per OAR")
        table[r[0].strip()] = dict(zip(names, vals))
    return table


def case_files(case_dir: Path, natives: set[str]) -> dict[str, Path]:
    """{'CT': path, 'MR': path, <native>: path} of one case folder (names only, nothing is read); anything else raises."""
    case = case_dir.name
    out: dict[str, Path] = {}
    for p in sorted(case_dir.iterdir()):
        n = p.name
        if n == f"{case}_IMG_CT.nrrd":
            out["CT"] = p
        elif n == f"{case}_IMG_MR_T1.nrrd":
            out["MR"] = p
        elif n.startswith(f"{case}_OAR_") and n.endswith(".seg.nrrd") and n[len(case) + 5:-9] in natives:
            out[n[len(case) + 5:-9]] = p
        else:
            raise AdapterError(f"hanseg: unexpected file {case}/{n}")
    if "CT" not in out:
        raise AdapterError(f"hanseg: {case} has no CT volume")
    return out


# ---- one case (worker) -------------------------------------------------------------------------------------------------
def load_case(job: dict) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """(CT int16, label map uint8, voxel sizes) of one case on the RAS canonical grid. The label map is built in the
    file's voxel order from each mask's nonzero voxels (masks are never held as 3-D arrays)."""
    p = job["params"]
    ct, head = read_nrrd(Path(job["ct"]))
    lo, hi = int(ct.min()), int(ct.max())
    if lo < -32768 or hi > 32767:
        raise AdapterError(f"hanseg: {job['case']} CT values {lo}..{hi} do not fit int16")
    lab = np.zeros(math.prod(head["sizes"]), np.uint8)
    for native, path in job["masks"]:
        m, mh = read_nrrd(Path(path))
        if not same_grid(mh, head):
            raise AdapterError(f"hanseg: {Path(path).name} is not on the CT grid")
        flat = m.transpose(2, 1, 0).reshape(-1)                  # the decoded buffer, file order (first axis fastest)
        if int(flat.max()) > 1:
            raise AdapterError(f"hanseg: {Path(path).name} is not a binary mask (max {int(flat.max())})")
        idx = np.flatnonzero(flat)
        if not len(idx):
            raise AdapterError(f"hanseg: {Path(path).name} is empty")
        clash = lab[idx]
        if clash.any():
            other = sorted({p["values"][str(int(v))] for v in np.unique(clash[clash > 0])})
            raise AdapterError(f"hanseg: {job['case']} {native} shares {int((clash > 0).sum())} voxels with {other}")
        lab[idx] = p["value_of"][native]
    lab3 = lab.reshape(head["sizes"][::-1]).transpose(2, 1, 0)
    (ct16, lab3), _, zooms = to_canonical([ct.astype(np.int16), lab3], ras_affine(head))
    return ct16, lab3, zooms


def body_box(body: np.ndarray, labelled: np.ndarray, margin: int) -> list[int]:
    """[x0, y0, w, h] of a crop around the patient: the 8-connected pieces of `body` that hold labelled pixels, plus the
    labelled pixels, plus `margin` px on every side, widened to a square as far as the slice allows and kept inside it."""
    from scipy import ndimage
    cc, _ = ndimage.label(body, structure=EIGHT)
    ids = np.unique(cc[labelled & (cc > 0)])
    keep = labelled | np.isin(cc, ids)
    h, w = body.shape
    if not keep.any():                                   # nothing to frame: the whole slice
        return [0, 0, w, h]
    ys, xs = np.nonzero(keep)
    x0, x1 = int(xs.min()) - margin, int(xs.max()) + 1 + margin
    y0, y1 = int(ys.min()) - margin, int(ys.max()) + 1 + margin
    side = max(x1 - x0, y1 - y0)

    def fit(a0: int, a1: int, n: int) -> tuple[int, int]:
        a0 -= (side - (a1 - a0)) // 2
        a1 = a0 + side
        if a0 < 0:
            a0, a1 = 0, a1 - a0
        if a1 > n:
            a0, a1 = a0 - (a1 - n), n
        return max(0, a0), min(n, a1)
    x0, x1 = fit(x0, x1, w)
    y0, y1 = fit(y0, y1, h)
    return [x0, y0, x1 - x0, y1 - y0]


def pick_window(present: set[str], p: dict, rng: random.Random) -> list[float]:
    """[center, width]: the first window rule with a class present on the slice whose draw passes, else ct_windows."""
    for rule in p["window_rules"]:
        if present & set(rule["classes"]) and rng.random() < float(rule["prob"]):
            return [float(v) for v in rng.choice(rule["windows"])]
    return [float(v) for v in rng.choice(p["ct_windows"])]


def slice_case(job: dict) -> tuple[list[dict], dict]:
    """Worker: one case -> [record fields with image / mask paths], stats."""
    p = job["params"]
    stats: Counter = Counter()
    ct, lab, zooms = load_case(job)
    values = {int(k): v for k, v in p["values"].items()}
    if int(ct.min()) > -500:
        stats["skip:no_air_not_hu"] += 1
        return [], dict(stats)
    fails = lateral_failures(lab, [(int(r), int(l)) for r, l in p["lateral_pairs"]])
    if fails:
        stats["skip:laterality"] += 1
        stats.update(f"lateral_fail:{f}" for f in fails)
        return [], dict(stats)
    mm2 = {v: float(p["min_mm2"].get(n, p["min_mm2_default"])) for v, n in values.items()}
    vox_px = {v: max(1, math.ceil(a / (zooms[0] * zooms[1]))) for v, a in mm2.items()}
    counts = slice_counts(lab)                                      # [z, value] voxels per axial slice
    area = {v: np.where(counts[:, v] >= vox_px[v], counts[:, v], 0) for v in values if v < counts.shape[1]}
    area = {v: a for v, a in area.items() if a.any()}
    picks, firsts = per_class_picks(area, set(range(lab.shape[2])), int(p["per_class_slices"]), int(p["max_slices"]))
    disp_mm = min(zooms[0], zooms[1])
    min_px = {v: max(1, math.ceil(a / disp_mm ** 2)) for v, a in mm2.items()}
    margin = int(round(float(p["body_crop_margin_mm"]) / disp_mm))
    out_dir = Path(job["out_dir"]) / job["case"]
    out = []
    for z in picks:
        hu = _display(np.asarray(ct[:, :, z], dtype=np.float32))
        lab0 = np.ascontiguousarray(_display(np.asarray(lab[:, :, z], dtype=np.int32)))
        window = pick_window({values[v] for v in area if area[v][z]}, p, random.Random(f"{job['seed']}::{z}"))
        c, w = window
        img0 = np.ascontiguousarray((np.clip((hu - (c - w / 2.0)) / w, 0, 1) * 255).round().astype(np.uint8))
        img8, lab2d = _square_pixels(img0, lab0, row_sp=zooms[1], col_sp=zooms[0])
        crop = None
        if random.Random(f"{job['seed']}::crop::{z}").random() < float(p["body_crop_prob"]):
            _, body = _square_pixels(img0, np.ascontiguousarray(hu > float(p["body_crop_hu"])).astype(np.int32),
                                     row_sp=zooms[1], col_sp=zooms[0])
            box = body_box(body > 0, lab2d > 0, margin)
            if box != [0, 0, int(lab2d.shape[1]), int(lab2d.shape[0])]:
                crop = box
                x0, y0, cw, ch = box
                img8, lab2d = img8[y0:y0 + ch, x0:x0 + cw], lab2d[y0:y0 + ch, x0:x0 + cw]
                stats["slices_cropped"] += 1
            else:
                stats["crop_is_full_slice"] += 1
        lab2d = np.ascontiguousarray(lab2d)
        before = {int(v): int(n) for v, n in zip(*np.unique(lab2d[lab2d > 0], return_counts=True))}
        lab2d = erase_small(lab2d, min_px, 1)
        present = [int(v) for v in np.unique(lab2d) if v]
        px = {values[v]: int((lab2d == v).sum()) for v in present}
        for v, n in before.items():
            gone = n - px.get(values[v], 0)
            if gone:
                stats[f"erased_px:{values[v]}"] += gone
                if values[v] not in px:
                    stats[f"erased_class:{values[v]}"] += 1
        if not present:
            stats["skip:empty_slice"] += 1
            continue
        boxes, box_labels, too_many = [], [], False
        scale = min(1.0, float(p["box_storage_side"]) / max(lab2d.shape))    # the renderer's storage downscale
        for v in present:
            bs, _ = class_boxes(lab2d == v, "components", 1)
            if any(min(b[2], b[3]) * scale < float(p["box_min_side_px"]) for b in bs):
                stats[f"unboxed_small:{values[v]}"] += 1              # stays mask-grounded on this slice
                continue
            if len(bs) > int(p["max_boxes"]):
                too_many = True
                stats[f"pieces_above_max_boxes:{values[v]}"] += 1
            boxes += bs
            box_labels += [values[v]] * len(bs)
        lead = max(px, key=lambda n: (px[n], n))
        stem = f"{job['case']}_axi{z:04d}"
        ipath, mpath = out_dir / f"{stem}.png", out_dir / f"{stem}_mask.png"
        _write_png(np.ascontiguousarray(img8), ipath)
        _write_png(lab2d.astype(np.uint8), mpath)
        out.append({"image": str(ipath), "mask": str(mpath), "z": int(z),
                    "mask_values": {str(v): values[v] for v in present}, "mask_labels": sorted(px),
                    "labels": [lead] + sorted(n for n in px if n != lead), "boxes": boxes, "box_labels": box_labels,
                    "count": None, "size": [int(lab2d.shape[1]), int(lab2d.shape[0])],
                    "detection_ok": bool(boxes) and not too_many, "msv_ok": z in firsts, "body_part": p["body_part"],
                    "ct_window": window, "crop": crop, "pixel_mm": round(disp_mm, 4), "slice_mm": round(zooms[2], 4)})
    stats["cases_sliced"] += 1
    return out, dict(stats)


# ---- adapter -----------------------------------------------------------------------------------------------------------
def params(ctx: Context) -> dict:
    a = ctx.args
    values = ctx.mask_value_map()
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if set(values.values()) != natives or len(values) != len(natives) or min(values) < 1 or max(values) > 255:
        raise AdapterError("hanseg: adapter_args.mask_values must map distinct values 1..255 to every registry native")
    inv = {n: v for v, n in values.items()}
    named = [n for r in a.get("window_rules") or [] for n in r["classes"]] + list(a.get("min_mm2") or {}) + \
        [n for pair in a.get("lateral_pairs") or [] for n in pair]
    unknown = sorted(set(named) - natives)
    if unknown:
        raise AdapterError(f"hanseg: adapter_args name unknown classes {unknown}")
    return {"values": {str(v): n for v, n in values.items()}, "value_of": inv,
            "ct_windows": [list(w) for w in a["ct_windows"]],
            "window_rules": [{"classes": list(r["classes"]), "windows": [list(w) for w in r["windows"]],
                              "prob": float(r["prob"])} for r in a.get("window_rules") or []],
            "max_slices": int(a.get("max_slices", 30)), "per_class_slices": int(a.get("per_class_slices", 2)),
            "min_mm2_default": float(a.get("min_mm2_default", 10)), "min_mm2": dict(a.get("min_mm2") or {}),
            "body_crop_prob": float(a.get("body_crop_prob", 0.0)), "body_crop_hu": float(a.get("body_crop_hu", -300)),
            "body_crop_margin_mm": float(a.get("body_crop_margin_mm", 10)), "max_boxes": int(a.get("max_boxes", 10)),
            "box_min_side_px": float(a.get("box_min_side_px", 4)), "box_storage_side": int(a.get("box_storage_side", 512)),
            "lateral_pairs": [[inv[r], inv[l]] for r, l in a.get("lateral_pairs") or []],
            "body_part": ctx.entry["metadata"].get("body_part")}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    root = ctx.raw / a.get("root", "HaN-Seg")
    if not root.is_dir():
        raise AdapterError(f"hanseg: {root} not found")
    p = params(ctx)
    natives = sorted(p["value_of"])
    sets = a.get("sets") or {"set_1": "train"}
    cases = []
    for sdir in sorted(d for d in root.iterdir() if d.is_dir()):
        split = sets.get(sdir.name, "unknown")
        if not ctx.usable(split):                       # decided from the set folder, before any file in it is read
            continue
        table = read_oar_table(sdir / a.get("oar_table", "OAR_data.csv"), natives, a.get("oar_table_columns") or {})
        folders = sorted(d for d in sdir.iterdir() if d.is_dir())
        if [d.name for d in folders] != sorted(table) or not all(CASE_DIR.match(d.name) for d in folders):
            raise AdapterError(f"hanseg: {sdir.name} case folders differ from the cases of its OAR table")
        for cdir in folders:
            files = case_files(cdir, set(natives))
            for n in natives:
                avail = table[cdir.name][n]
                if (n in files) != (avail > 0):
                    raise AdapterError(f"hanseg: {cdir.name} {n}: mask file {'present' if n in files else 'missing'} "
                                       f"but OAR table availability {avail}")
                if avail == 0.5:
                    ctx.stats[f"partial_oar:{n}"] += 1
                elif avail == 0:
                    ctx.stats[f"absent_oar:{n}"] += 1
            masks = [(n, str(files[n])) for n in sorted(p["value_of"], key=p["value_of"].get) if n in files]
            cases.append((cdir.name, str(files["CT"]), masks, split))
    out_dir = ctx.raw / "_derived" / "slices"
    group_key = (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]
    jobs = [{"ct": ct, "masks": masks, "case": case, "out_dir": str(out_dir), "params": p,
             "seed": f"{group_key}::{case}", "meta": split} for case, ct, masks, split in cases]
    for job, (slices, stats) in run_jobs(jobs, int(a.get("workers", 8)), fn=slice_case):
        ctx.stats.update(stats)
        ctx.stats[f"cases:{job['meta']}"] += 1
        if not slices:
            ctx.stats["cases_without_slices"] += 1
        rel_case = Path(job["ct"]).relative_to(ctx.raw).as_posix()
        for f in slices:
            f = dict(f)
            image = Path(f.pop("image"))
            yield ctx.record(image, f"{rel_case}#axial{f['z']}", job["meta"], group_override=job["case"], **f)
