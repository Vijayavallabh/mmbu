"""PCST adapter (registry pcst_eccentricity, pcst_contour_randomness, pcst_texture_scale, pcst_cell_nucleus;
download_group pcst).

Release: Zenodo record 7388245 (Burgess, Nirschl, Zanellati, Cohen, Yeung; the data of 'Orientation-invariant autoencoders
learn robust representations for shape profiling of cells and organelles', Nat Commun 15:1022, 2024), file
PCST_subsets_processed.tar.gz: the Profiling Cell Shape and Texture (PCST) benchmark, synthetic fluorescence images of single
cells generated with SimuCell under 27 conditions, cell eccentricity (0.05, 0.6, 0.8) x cell randomness (0.1, 0.2, 0.4) x
Perlin texture length scale (2, 4, 6) (paper, Methods; README_PCST.md prose says randomness 0.3 where its file tree and the
paper say 0.4: the adapter reads the values from the file names). 15,000 cells per condition; one random seed per cell number,
so a cell number has the same shape across the 3 texture conditions of a shape and the same texture across conditions with
one Perlin value (README).

Layout after the stamp (data_engine.download --local, fetch_config pcst; only the archive's first two headers were read before
the stamp, 2026-12-03): <raw>/pcst_subsets_processed/<condition>.sav for the 27 conditions
'<NNN>_ecc-<a>-<b>_rand-<c>-<d>_perlin-<p>' (e.g. 001_ecc-0-05_rand-0-10_perlin-2). Each .sav is a torch.save file, i.e. a
zip archive of stored entries whose first entry <condition>/data.pkl is the pickle index and whose data/<key> entries hold the
raw tensor storages. Index of the first file (its opcodes walked 2026-12-03 without unpickling): a list
[images uint8 (15000, 3, 128, 128), mask uint8 (15000, 1, 128, 128), mask uint8 (15000, 1, 128, 128),
numpy '<U37' (15000,) cell identifiers '<condition>_<NNNNN>'] on storages '0', '1' and '2' (torch ByteStorage), 1,231,021,659
bytes per file. The index does not say which mask is the cell and which the nucleus; adapter_args.mask_order names them and
the adapter checks it on every selected cell (the nucleus lies inside the cell).

Reading: the index is read by a restricted unpickler (_IndexUnpickler): only the globals such an index names are resolved,
each to an inert stand-in (tensor and storage descriptors, a numpy dtype and array record, OrderedDict, codecs.encode); any
other global stops the run. No torch import and no pickled code runs. Tensor bytes are read from the .sav by file offset
(stored zip entries only), cell by cell: only the selected cells are read.

Gate: adapter_args.data_license (registry license.needs_human). README_PCST.md lists a DATA_LICENSE file ('License for
synthetic data'); it could not be read before the stamp. The adapter refuses to run until the intake records what it found
after placement: 'read' (present, states the licence registered or the record's CC BY 4.0), 'absent' (the subset archive
holds none; the README's own CC BY-SA 4.0 statement stands) or 'differs' (anything else: needs the user's decision).

Selection: adapter_args.cells_per_condition cell numbers, the same in every condition (the numbers present in all 27
conditions with the smallest sha1('pcst::<number>')), so each selected cell appears once per condition and its 27 images
share one group 'cell<NNNNN>'; the side is core's group hash keyed by the download group, so all four entries hold out the
same cells. Images are written once to <raw>/_derived/png/<condition>/<cell id>.png (RGB, the tensor's channel order).

Masks: binary (0 / 1 or 0 / 255), or soft with the levels a 4x bilinear resize gives a 0 / 255 mask (0, 64, 128, 191, 255;
thresholded at half coverage, >= 128); any other value stops the run. The README calls the cell mask 'Cytoplasm mask', so
it may cover the whole cell or only the cytoplasm around the nucleus; in 'masks' mode the cell is taken as the cell mask with
its holes filled, and the nucleus must lie inside it (>= 98% of its pixels) and be smaller on >= min_nested_frac of the
selected images (stats cell_mask_covers_nucleus / cell_mask_excludes_nucleus say which encoding the release uses).
Build of 2026-12-03 (registry adapter_args.status): the released subset is soft and holds the whole-cell mask in BOTH mask
tensors (identical on every selected image; stats masks_identical, masks_soft), i.e. no nucleus mask. 'parameter' entries
only check the masks (values, non-empty) and do not use them; 'masks' mode stops when the two tensors are identical on
every selected image (pcst_cell_nucleus is held in the registry).

Modes (adapter_args.mode): 'parameter' (adapter_args.parameter eccentricity | randomness | perlin; label = label_values of
the condition's value, formatted with '%g') or 'masks' (label map 1 cytoplasm = filled cell minus nucleus, 2 nucleus,
written to <raw>/_derived/masks/<cell id>.png; boxes = the 8-connected components of each value, detection_ok when every
component is boxed).
"""
from __future__ import annotations

import codecs
import hashlib
import io
import os
import pickle
import re
import struct
import zipfile
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import components
from data_engine.guard import assert_not_quarantined

CONDITION = re.compile(r"^(\d{3})_ecc-(\d+)-(\d+)_rand-(\d+)-(\d+)_perlin-(\d+)$")
PARAMETERS = ("eccentricity", "randomness", "perlin")
MODES = ("parameter", "masks")
LICENSE_STATES = ("pending", "read", "absent", "differs")
ALLOWED_TOP_LEVEL = {"_downloads", "_derived", "download_log.jsonl"}
STORAGE_DTYPES = {"ByteStorage": "uint8", "CharStorage": "int8", "ShortStorage": "int16", "IntStorage": "int32",
                  "LongStorage": "int64", "HalfStorage": "float16", "FloatStorage": "float32",
                  "DoubleStorage": "float64", "BoolStorage": "bool"}
MASK_VALUES = {1: "cytoplasm", 2: "nucleus"}
SOFT_LEVELS = {0, 64, 128, 191, 255}            # 0, 1/4, 1/2, 3/4, 1 of 255: a binary mask after a 4x bilinear resize


# ---- the torch.save index, read without torch ----------------------------------------------------------------------
@dataclass(frozen=True)
class StorageRef:
    key: str
    dtype: str
    numel: int


@dataclass(frozen=True)
class TensorRef:
    storage: StorageRef
    offset: int
    shape: tuple
    stride: tuple


class _StorageType:
    def __init__(self, name: str):
        self.dtype = STORAGE_DTYPES[name]


def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad=False, backward_hooks=None, metadata=None):
    if not isinstance(storage, StorageRef):
        raise AdapterError(f"pcst: tensor without a storage reference ({type(storage).__name__})")
    return TensorRef(storage, int(storage_offset), tuple(int(s) for s in size), tuple(int(s) for s in stride))


class _Dtype:
    """numpy.dtype(spec, align, copy) stand-in; its BUILD state (3, byteorder, ...) gives the byte order."""

    def __init__(self, spec, align=False, copy=False):
        self.spec, self.order = str(spec), "|"

    def __setstate__(self, state):
        self.order = str(state[1])

    def numpy(self) -> np.dtype:
        if not re.fullmatch(r"[US]\d+", self.spec):
            raise AdapterError(f"pcst: index array dtype {self.spec!r}; only text arrays (U<n> / S<n>) are read")
        return np.dtype(("<" if self.order == "|" else self.order) + self.spec)


class _NdarrayType:
    pass


class _Array:
    """numpy.core.multiarray._reconstruct(ndarray, (0,), b'b') stand-in; BUILD gives (version, shape, dtype, fortran, raw)."""

    def __init__(self):
        self.state = None

    def __setstate__(self, state):
        self.state = state

    def numpy(self) -> np.ndarray:
        if not (isinstance(self.state, tuple) and len(self.state) == 5 and isinstance(self.state[2], _Dtype)):
            raise AdapterError("pcst: index array without a readable state")
        _, shape, dtype, fortran, raw = self.state
        if fortran or not isinstance(raw, (bytes, bytearray)):
            raise AdapterError("pcst: index array is Fortran-ordered or holds no raw buffer")
        return np.frombuffer(bytes(raw), dtype=dtype.numpy()).reshape(tuple(int(s) for s in shape))


def _reconstruct(cls, shape, dtype):
    if cls is not _NdarrayType:
        raise AdapterError("pcst: _reconstruct of a type other than numpy.ndarray")
    return _Array()


class _IndexUnpickler(pickle.Unpickler):
    GLOBALS = {("torch._utils", "_rebuild_tensor_v2"): _rebuild_tensor_v2, ("collections", "OrderedDict"): OrderedDict,
               ("numpy.core.multiarray", "_reconstruct"): _reconstruct,
               ("numpy._core.multiarray", "_reconstruct"): _reconstruct, ("numpy", "ndarray"): _NdarrayType,
               ("numpy", "dtype"): _Dtype, ("_codecs", "encode"): codecs.encode}

    def find_class(self, module, name):
        if module == "torch" and name in STORAGE_DTYPES:
            return _StorageType(name)
        fn = self.GLOBALS.get((module, name))
        if fn is None:
            raise AdapterError(f"pcst: the index names {module}.{name}, which this reader does not resolve")
        return fn

    def persistent_load(self, pid):
        if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "storage" and isinstance(pid[1], _StorageType)):
            raise AdapterError(f"pcst: unexpected persistent id {pid!r:.80}")
        return StorageRef(str(pid[2]), pid[1].dtype, int(pid[4]))


def read_index(data: bytes) -> list:
    """The list a PCST .sav holds, with TensorRef for tensors and numpy arrays for the identifier array."""
    obj = _IndexUnpickler(io.BytesIO(data)).load()
    if not isinstance(obj, (list, tuple)):
        raise AdapterError(f"pcst: the index holds a {type(obj).__name__}, expected a list")
    return [o.numpy() if isinstance(o, _Array) else o for o in obj]


@dataclass
class SavFile:
    path: Path
    condition: str
    images: TensorRef
    masks: tuple
    names: np.ndarray
    offsets: dict


def entry_data_offset(f, info: zipfile.ZipInfo) -> int:
    """File offset of a stored zip entry's data (its local header's own name and extra lengths)."""
    f.seek(info.header_offset)
    head = f.read(30)
    if head[:4] != b"PK\x03\x04":
        raise AdapterError(f"pcst: no local header for {info.filename}")
    nlen, xlen = struct.unpack("<HH", head[26:30])
    return info.header_offset + 30 + nlen + xlen


def open_sav(path: Path, condition: str, expected_cells: int, size: int) -> SavFile:
    """Index and storage offsets of one .sav, checked against the layout the registration read."""
    with zipfile.ZipFile(path) as z:
        infos = {i.filename: i for i in z.infolist()}
        pkl = [n for n in infos if n.endswith("/data.pkl")]
        if len(pkl) != 1:
            raise AdapterError(f"pcst: {path.name} holds {len(pkl)} data.pkl entries (not a torch.save file?)")
        prefix = pkl[0][:-len("/data.pkl")]
        order = infos.get(f"{prefix}/byteorder")
        if order is not None and z.read(order).strip() not in (b"little",):
            raise AdapterError(f"pcst: {path.name} byteorder {z.read(order)!r}")
        index = read_index(z.read(pkl[0]))
    if len(index) != 4 or not all(isinstance(t, TensorRef) for t in index[:3]) or not isinstance(index[3], np.ndarray):
        raise AdapterError(f"pcst: {path.name} index is {[type(t).__name__ for t in index]}; expected three tensors and "
                           "an identifier array")
    images, m1, m2, names = index
    n = expected_cells
    want = {"images": (images, (n, 3, size, size)), "mask_1": (m1, (n, 1, size, size)), "mask_2": (m2, (n, 1, size, size))}
    offsets = {}
    with open(path, "rb") as f:
        for what, (t, shape) in want.items():
            contig = tuple(int(np.prod(shape[i + 1:])) for i in range(len(shape)))
            if t.shape != shape or t.stride != contig or t.storage.dtype != "uint8" or t.offset != 0 or \
                    t.storage.numel != int(np.prod(shape)):
                raise AdapterError(f"pcst: {path.name} {what}: shape {t.shape} stride {t.stride} dtype {t.storage.dtype} "
                                   f"offset {t.offset} numel {t.storage.numel}; expected {shape}, contiguous uint8")
            info = infos.get(f"{prefix}/data/{t.storage.key}")
            if info is None or info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 1 or \
                    info.file_size != t.storage.numel:
                raise AdapterError(f"pcst: {path.name} storage {t.storage.key!r} missing, compressed, encrypted or of "
                                   "another size")
            offsets[what] = entry_data_offset(f, info)
    if names.shape != (n,) or names.dtype.kind != "U":
        raise AdapterError(f"pcst: {path.name} identifiers {names.dtype} {names.shape}; expected ({n},) text")
    return SavFile(path, condition, images, (m1, m2), names, offsets)


def read_cell(f, sav: SavFile, i: int, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(image HxWx3, mask_1 HxW, mask_2 HxW) of cell row i, read by offset from the open .sav file f."""
    px = size * size
    f.seek(sav.offsets["images"] + i * 3 * px)
    img = np.frombuffer(f.read(3 * px), np.uint8).reshape(3, size, size).transpose(1, 2, 0)
    out = [img]
    for what in ("mask_1", "mask_2"):
        f.seek(sav.offsets[what] + i * px)
        out.append(np.frombuffer(f.read(px), np.uint8).reshape(size, size))
    return out[0], out[1], out[2]


# ---- layout ---------------------------------------------------------------------------------------------------------
def parse_condition(stem: str) -> tuple[int, dict]:
    m = CONDITION.match(stem)
    if not m:
        raise AdapterError(f"pcst: {stem!r} is not a condition name '<NNN>_ecc-<a>-<b>_rand-<c>-<d>_perlin-<p>'")
    num, ea, eb, ra, rb, p = m.groups()
    return int(num), {"eccentricity": float(f"{ea}.{eb}"), "randomness": float(f"{ra}.{rb}"), "perlin": float(p)}


def fmt(v: float) -> str:
    return f"{v:g}"


def check_layout(raw: Path, root: str, levels: dict, extra_ok=()) -> dict[str, tuple[Path, dict]]:
    """<raw>/<root>/<condition>.sav for exactly the 27 level combinations; beside them only the files named in extra_ok
    (the data licence file, if the archive holds one)."""
    top = {p.name for p in raw.iterdir()}
    if root not in top or top - ALLOWED_TOP_LEVEL - {root}:
        raise AdapterError(f"pcst: {raw} holds {sorted(top)}; expected {root!r} (and _downloads)")
    base = raw / root
    files = sorted(p for p in base.iterdir() if not (p.name in extra_ok and p.is_file()))
    bad = [p.name for p in files if p.suffix != ".sav" or not p.is_file()]
    if bad:
        raise AdapterError(f"pcst: {base} holds other files than <condition>.sav: {bad[:5]}")
    out, seen_num, seen_val = {}, set(), set()
    for p in files:
        num, vals = parse_condition(p.stem)
        key = tuple(fmt(vals[k]) for k in PARAMETERS)
        for k in PARAMETERS:
            if fmt(vals[k]) not in {fmt(float(v)) for v in levels[k]}:
                raise AdapterError(f"pcst: {p.name}: {k} {fmt(vals[k])} is not one of {levels[k]}")
        if num in seen_num or key in seen_val:
            raise AdapterError(f"pcst: {p.name} repeats a condition number or a level combination")
        seen_num.add(num)
        seen_val.add(key)
        out[p.stem] = (p, vals)
    want = int(np.prod([len(levels[k]) for k in PARAMETERS]))
    if len(out) != want or seen_num != set(range(1, want + 1)):
        raise AdapterError(f"pcst: {len(out)} conditions numbered {sorted(seen_num)[:3]}..; expected {want} numbered 1..{want}")
    return out


def license_gate(a: dict) -> dict:
    chk = a.get("data_license") or {}
    status = chk.get("status")
    if status not in LICENSE_STATES:
        raise AdapterError(f"pcst: data_license.status must be one of {LICENSE_STATES}, not {status!r}")
    if status == "pending":
        raise AdapterError("pcst: DATA_LICENSE is not read yet (adapter_args.data_license.status pending): the intake reads "
                           "it after placement and before any build (registry license.needs_human)")
    if not chk.get("result"):
        raise AdapterError(f"pcst: data_license.status {status} needs its result")
    if status == "differs" and not chk.get("user_decision"):
        raise AdapterError("pcst: DATA_LICENSE differs from the registered licence; the build waits for the user's decision")
    return chk


def select_numbers(common: set[int], k: int) -> list[int]:
    return sorted(sorted(common, key=lambda n: hashlib.sha1(f"pcst::{n}".encode()).hexdigest())[:k])


def binary(mask: np.ndarray, what: str) -> np.ndarray:
    """A binary mask (0/1 or 0/255) as is; a soft one (values within SOFT_LEVELS: a 0/255 mask resized 4x by bilinear
    interpolation, the release's encoding) thresholded at half coverage (>= 128). Any other value set stops the run."""
    vals = set(np.unique(mask).tolist())
    if vals <= {0, 1} or vals <= {0, 255}:
        return mask > 0
    if vals <= SOFT_LEVELS:
        return mask >= 128
    raise AdapterError(f"pcst: {what} holds values {sorted(vals)[:6]}; expected a binary mask (0/1 or 0/255) or the "
                       f"bilinear levels {sorted(SOFT_LEVELS)}")


def _write_png(arr: np.ndarray, path: Path, overwrite: bool = False) -> None:
    """Write arr as a PNG via a temporary file; an existing image (a pure function of the stored tensor) is kept unless
    overwrite, which label maps always use (they depend on mask_order and the encoding rule)."""
    if path.exists() and not overwrite:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


# ---- entry point ----------------------------------------------------------------------------------------------------
def params_for(ctx: Context) -> dict:
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"pcst: adapter_args.mode must be one of {MODES}, got {mode!r}")
    levels = a.get("levels") or {}
    if set(levels) != set(PARAMETERS) or any(len(levels[k]) != 3 for k in PARAMETERS):
        raise AdapterError(f"pcst: levels must give 3 values for each of {PARAMETERS}")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    p = {"mode": mode, "levels": levels, "root": a.get("root", "pcst_subsets_processed"),
         "expected_cells": int(a["expected_cells"]), "size": int(a["image_size"]), "k": int(a["cells_per_condition"]),
         "box_min_area": int(a.get("box_min_area", 4)), "mask_order": list(a.get("mask_order") or []),
         "min_nested_frac": float(a.get("min_nested_frac", 0.99))}
    if sorted(p["mask_order"]) != ["cell", "nucleus"]:
        raise AdapterError(f"pcst: mask_order must name the two mask tensors ['cell', 'nucleus'] in index order, got "
                           f"{p['mask_order']}")
    if mode == "parameter":
        par = a.get("parameter")
        if par not in PARAMETERS:
            raise AdapterError(f"pcst: parameter must be one of {PARAMETERS}, got {par!r}")
        lv = {str(k): v for k, v in (a.get("label_values") or {}).items()}
        if set(lv) != {fmt(float(v)) for v in levels[par]} or set(lv.values()) != natives:
            raise AdapterError(f"pcst: label_values must map each {par} level {levels[par]} to one native {sorted(natives)}")
        p.update(parameter=par, label_values=lv)
    else:
        names = ctx.mask_value_map()
        if names != MASK_VALUES or set(names.values()) != natives:
            raise AdapterError(f"pcst: mask_values must be {MASK_VALUES} (the written label maps), got {names}")
    return p


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    p = params_for(ctx)
    if not ctx.usable("train"):              # no official split: every image is data without one
        return
    gate = license_gate(a)
    conds = check_layout(ctx.raw, p["root"], p["levels"], extra_ok={gate.get("file") or "DATA_LICENSE"})
    savs, numbers = {}, {}
    for cond, (path, vals) in sorted(conds.items()):
        assert_not_quarantined(path)
        sav = open_sav(path, cond, p["expected_cells"], p["size"])
        nums = {}
        for row, ident in enumerate(sav.names.tolist()):
            m = re.fullmatch(re.escape(cond) + r"_(\d{5})", ident)
            if not m:
                raise AdapterError(f"pcst: {path.name} row {row} identifier {ident!r} does not name a cell of {cond}")
            nums[int(m.group(1))] = row
        if len(nums) != p["expected_cells"]:
            raise AdapterError(f"pcst: {path.name} identifiers repeat a cell number ({len(nums)} distinct)")
        savs[cond], numbers[cond] = (sav, vals), nums
    common = set.intersection(*(set(v) for v in numbers.values()))
    ctx.stats["cells_in_every_condition"] = len(common)
    chosen = select_numbers(common, p["k"])
    if len(chosen) < p["k"]:
        raise AdapterError(f"pcst: only {len(chosen)} cell numbers are in every condition; cells_per_condition {p['k']}")
    order = p["mask_order"]
    png_dir, mask_dir = ctx.raw / "_derived" / "png", ctx.raw / "_derived" / "masks"
    nested = reversed_nested = identical = soft = 0
    rows = []
    for cond, (sav, vals) in sorted(savs.items()):
        with open(sav.path, "rb") as f:
            for n in chosen:
                img, ma, mb = read_cell(f, sav, numbers[cond][n], p["size"])
                b1, b2 = binary(ma, f"{cond} cell {n} mask 1"), binary(mb, f"{cond} cell {n} mask 2")
                identical += int(np.array_equal(ma, mb))
                soft += int(any(not (set(np.unique(x).tolist()) <= {0, 1} or set(np.unique(x).tolist()) <= {0, 255})
                                for x in (ma, mb)))
                if not b1.any() or not b2.any():
                    raise AdapterError(f"pcst: {cond} cell {n}: an empty mask ({'1' if not b1.any() else '2'})")
                ident = f"{cond}_{n:05d}"
                ipath = png_dir / cond / f"{ident}.png"
                _write_png(np.ascontiguousarray(img), ipath)
                if p["mode"] == "parameter":     # the label is the condition's level: the masks are only checked above
                    rows.append((cond, vals, n, ident, ipath, None, None))
                    continue
                masks = {order[0]: b1, order[1]: b2}
                raw_cell, nuc = masks["cell"], masks["nucleus"]
                cell = ndimage.binary_fill_holes(raw_cell)
                nested += int((nuc & cell).sum() >= 0.98 * nuc.sum() and nuc.sum() < cell.sum())
                nuc_f = ndimage.binary_fill_holes(nuc)
                reversed_nested += int((raw_cell & nuc_f).sum() >= 0.98 * raw_cell.sum() and raw_cell.sum() < nuc_f.sum())
                overlap = (nuc & raw_cell).sum() / nuc.sum()
                ctx.stats["cell_mask_covers_nucleus" if overlap >= 0.98 else
                          "cell_mask_excludes_nucleus" if overlap <= 0.02 else "cell_mask_partly_covers_nucleus"] += 1
                rows.append((cond, vals, n, ident, ipath, cell, nuc))
    total = len(rows)
    ctx.stats["masks_identical"] += identical
    ctx.stats["masks_soft"] += soft
    if p["mode"] == "masks":
        if identical == total:
            raise AdapterError(f"pcst: the two mask tensors are identical on all {total} selected images (the cell mask "
                               "twice): the release holds no nucleus mask, so no cytoplasm / nucleus map can be built")
        ctx.stats["cells_nested_as_ordered"] += nested
        if nested < p["min_nested_frac"] * total:
            why = "the masks are in the other order (mask_order reversed)" if reversed_nested >= p["min_nested_frac"] * \
                total else "the masks are not nested"
            raise AdapterError(f"pcst: nucleus inside cell for {nested} of {total} selected images: {why}")
    for cond, vals, n, ident, ipath, cell, nuc in rows:
        group = f"cell{n:05d}"
        rel = f"{p['root']}/{cond}.sav#{ident}"
        common_fields = {"group_override": group, "size": [p["size"], p["size"]], "condition": cond, "cell_number": n}
        if p["mode"] == "parameter":
            native = p["label_values"][fmt(vals[p["parameter"]])]
            ctx.stats[f"class:{native}"] += 1
            yield ctx.record(ipath, rel, "train", labels=[native], **common_fields)
            continue
        lm = np.zeros(cell.shape, np.uint8)
        lm[cell & ~nuc] = 1
        lm[nuc] = 2
        boxes, box_labels, complete = [], [], True
        for v, name in MASK_VALUES.items():
            got = components(lm, v, p["box_min_area"])
            complete = complete and len(got) == len(components(lm, v, 1))
            boxes += [[float(t) for t in b] for b in got]
            box_labels += [name] * len(got)
        present = sorted(MASK_VALUES[v] for v in MASK_VALUES if (lm == v).any())
        if not complete:
            ctx.stats["images_with_unboxed_component"] += 1
        mpath = mask_dir / f"{ident}.png"
        _write_png(lm, mpath, overwrite=True)
        ctx.stats["boxes"] += len(boxes)
        yield ctx.record(ipath, rel, "train", mask=str(mpath),
                         mask_values={str(v): MASK_VALUES[v] for v in MASK_VALUES if (lm == v).any()},
                         mask_labels=present, labels=present, boxes=boxes, box_labels=box_labels, detection_ok=complete,
                         count=None, **common_fields)
    ctx.stats["conditions"] += len(savs)
    ctx.stats["cells_selected"] += len(chosen)
