"""CVC-ClinicDB adapter (registry entry cvc_clinicdb, download_group cvc_clinicdb).

Layout (verified 2026-10-11): the download is one RAR4 archive, <raw>/_downloads/CVC-ClinicDB.rar (49,061,080 B), which
download.py does not unpack (zip/tar only). Its 1,228 members are CVC-ClinicDB/Original/<n>.tif and
CVC-ClinicDB/Ground Truth/<n>.tif for n = 1..612, CVC-ClinicDB/README.txt and the three directory entries.

Extraction: no unrar/7z binary is installed, so the archive is read through the system libarchive (libarchive.so.13,
RAR4 reader) via ctypes. Regular members under `archive_prefix` are written byte-for-byte to <raw>/_derived/extracted/
(raw_fingerprint ignores _derived/, so unpacking never changes the download's fingerprint). A marker file records the
archive size and member count; extraction reruns only when it is missing or stale.

Images: every Original/<n>.tif is a 384x288 uncompressed, chunky, 3 x 8-bit TIFF tagged PhotometricInterpretation 1
(BlackIsZero) with 3 samples per pixel, which PIL rejects. read_tiff_rgb decodes that baseline layout directly (and
refuses any other), and the RGB frame is written once to <raw>/_derived/images/<n>.png.

Masks: Ground Truth/<n>.tif is an 8-bit grey 384x288 mask. Most are {0, 255}, but some of the early frames carry
anti-aliased edges (values 1-254). The mask is thresholded at `binarize` (128). 8-connected components under
`min_area` px are erased, and the 0/1 map is written to <raw>/_derived/masks/<n>.png with mask_values {1: polyp}
(rewritten whenever binarize/min_area change: the parameters are part of the file name).

Boxes: registry tasks ask for one box per polyp, with fragments of one polyp merged before counting. Components are
therefore grouped by `merge_px`: every component is dilated by merge_px pixels (8-connectivity), and components whose
dilations touch, i.e. whose gap is at most 2 x merge_px pixels, form one instance. The box is the extent of the instance's
mask pixels, and count is the number of instances. Measured 2026-10-11: 30 frames (sequences 4 and 27) hold 2-3 distinct
polyps; the closest pair is 21 px apart (frames 72-75) and would first merge at merge_px 7.

Groups: the README table maps frame numbers to 29 sequences (= adapter_args.sequence_ranges). The group is the sequence,
or the study cluster from `study_groups` when sequences are known to come from one video study (README: 25 studies, 29
sequences). There is no official test split: every frame is official 'train' (split_from omitted).
"""
from __future__ import annotations

import ctypes
import json
import os
import struct
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import EIGHT

ARCHIVE_EOF, ARCHIVE_OK, ARCHIVE_WARN = 1, 0, -20
AE_IFREG = 0o100000


def _atomic_write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(dst)


def _atomic_save(dst: Path, im: Image.Image) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp{dst.suffix}")
    im.save(tmp, format="PNG")
    tmp.replace(dst)


def _libarchive():
    try:
        lib = ctypes.CDLL("libarchive.so.13")
    except OSError as e:
        raise AdapterError(f"cvc_clinicdb: libarchive.so.13 is needed to read the RAR archive ({e})") from e
    v = ctypes.c_void_p
    lib.archive_read_new.restype = v
    for name in ("archive_read_support_format_all", "archive_read_support_filter_all", "archive_read_free",
                 "archive_read_data_skip"):
        getattr(lib, name).argtypes = [v]
    lib.archive_read_open_filename.argtypes = [v, ctypes.c_char_p, ctypes.c_size_t]
    lib.archive_read_next_header.argtypes = [v, ctypes.POINTER(v)]
    lib.archive_entry_pathname.argtypes = [v]
    lib.archive_entry_pathname.restype = ctypes.c_char_p
    lib.archive_entry_size.argtypes = [v]
    lib.archive_entry_size.restype = ctypes.c_int64
    lib.archive_entry_filetype.argtypes = [v]
    lib.archive_entry_filetype.restype = ctypes.c_uint
    lib.archive_read_data.argtypes = [v, ctypes.c_void_p, ctypes.c_size_t]
    lib.archive_read_data.restype = ctypes.c_ssize_t
    lib.archive_error_string.argtypes = [v]
    lib.archive_error_string.restype = ctypes.c_char_p
    return lib


def extract_archive(archive: Path, dest: Path, prefix: str) -> int:
    """Write every regular member whose path starts with `prefix` under `dest` (paths validated: relative, no '..').
    Returns the number of files written."""
    lib = _libarchive()
    a = lib.archive_read_new()
    lib.archive_read_support_format_all(a)
    lib.archive_read_support_filter_all(a)
    try:
        if lib.archive_read_open_filename(a, str(archive).encode(), 1 << 16) != ARCHIVE_OK:
            raise AdapterError(f"cvc_clinicdb: cannot open {archive}: {lib.archive_error_string(a)}")
        entry, buf, n = ctypes.c_void_p(), ctypes.create_string_buffer(1 << 20), 0
        while True:
            r = lib.archive_read_next_header(a, ctypes.byref(entry))
            if r == ARCHIVE_EOF:
                break
            if r < ARCHIVE_WARN:
                raise AdapterError(f"cvc_clinicdb: archive header error {r}: {lib.archive_error_string(a)}")
            name = lib.archive_entry_pathname(entry).decode("utf-8")
            parts = Path(name).parts
            if lib.archive_entry_filetype(entry) != AE_IFREG or not name.startswith(prefix) \
                    or Path(name).is_absolute() or ".." in parts:
                lib.archive_read_data_skip(a)
                continue
            chunks = []
            while True:
                k = lib.archive_read_data(a, buf, len(buf))
                if k < 0:
                    raise AdapterError(f"cvc_clinicdb: cannot read {name}: {lib.archive_error_string(a)}")
                if k == 0:
                    break
                chunks.append(buf.raw[:k])
            data = b"".join(chunks)
            if len(data) != lib.archive_entry_size(entry):
                raise AdapterError(f"cvc_clinicdb: short read for {name}")
            _atomic_write_bytes(dest.joinpath(*parts), data)
            n += 1
        return n
    finally:
        lib.archive_read_free(a)


def ensure_extracted(ctx: Context) -> Path:
    a = ctx.args
    archive = ctx.raw / a.get("archive", "_downloads/CVC-ClinicDB.rar")
    dest = ctx.raw / "_derived" / "extracted"
    marker = dest / ".extracted.json"
    if not archive.exists():
        raise AdapterError(f"cvc_clinicdb: archive {archive} is missing")
    want = {"archive": archive.name, "bytes": archive.stat().st_size, "prefix": a.get("archive_prefix", "CVC-ClinicDB/")}
    if marker.exists():
        have = json.loads(marker.read_text())
        if {k: have.get(k) for k in want} == want and have.get("files", 0) > 0:
            return dest
    n = extract_archive(archive, dest, want["prefix"])
    _atomic_write_bytes(marker, json.dumps({**want, "files": n}).encode())
    ctx.stats["extracted_files"] += n
    return dest


def read_tiff_rgb(path: Path) -> np.ndarray:
    """HxWx3 uint8 from a baseline TIFF: uncompressed, chunky (PlanarConfiguration 1), 3 samples of 8 bits, strips."""
    data = path.read_bytes()
    bo = {b"II": "<", b"MM": ">"}.get(data[:2])
    if bo is None or struct.unpack(bo + "H", data[2:4])[0] != 42:
        raise AdapterError(f"{path}: not a classic TIFF")
    off = struct.unpack(bo + "I", data[4:8])[0]
    sizes = {1: 1, 2: 1, 3: 2, 4: 4}
    tags = {}
    for k in range(struct.unpack(bo + "H", data[off:off + 2])[0]):
        tag, typ, cnt = struct.unpack(bo + "HHI", data[off + 2 + 12 * k: off + 10 + 12 * k])
        if typ not in (3, 4):
            continue
        size = sizes[typ] * cnt
        pos = off + 10 + 12 * k if size <= 4 else struct.unpack(bo + "I", data[off + 10 + 12 * k: off + 14 + 12 * k])[0]
        fmt = bo + ("H" if typ == 3 else "I") * cnt
        tags[tag] = list(struct.unpack(fmt, data[pos:pos + size]))
    w, h = tags[256][0], tags[257][0]
    spp = tags.get(277, [1])[0]
    if tags.get(259, [1])[0] != 1 or tags.get(284, [1])[0] != 1 or spp != 3 or set(tags.get(258, [8])) != {8}:
        raise AdapterError(f"{path}: unsupported TIFF layout (compression {tags.get(259)}, planar {tags.get(284)}, "
                           f"samples {spp}, bits {tags.get(258)})")
    raw = b"".join(data[o:o + c] for o, c in zip(tags[273], tags[279]))
    if len(raw) < w * h * 3:
        raise AdapterError(f"{path}: truncated strips")
    return np.frombuffer(raw[:w * h * 3], dtype=np.uint8).reshape(h, w, 3)


def clean_mask(path: Path, threshold: int, min_area: int) -> np.ndarray:
    with Image.open(path) as m:
        fg = np.asarray(m.convert("L")) >= threshold
    lab, n = ndimage.label(fg, structure=EIGHT)
    if n:
        fg &= np.bincount(lab.ravel())[lab] >= min_area
    return fg.astype(np.uint8)


def instance_boxes(lm: np.ndarray, merge_px: int) -> list[list[float]]:
    """One (x, y, w, h) per polyp instance: mask components within merge_px of each other form one instance."""
    fg = lm > 0
    grown = ndimage.binary_dilation(fg, structure=EIGHT, iterations=merge_px) if merge_px > 0 else fg
    lab, _ = ndimage.label(grown, structure=EIGHT)
    lab = np.where(fg, lab, 0)
    found = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        ys, xs = np.nonzero(lab[sl] == i)
        if len(xs) == 0:
            continue
        y0, x0 = sl[0].start + ys.min(), sl[1].start + xs.min()
        found.append((len(xs), [float(x0), float(y0), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]))
    found.sort(key=lambda t: (-t[0], t[1][1], t[1][0]))
    return [b for _, b in found]


def _sequence_lookup(ranges: dict) -> dict[int, int]:
    out: dict[int, int] = {}
    for seq, span in ranges.items():
        lo, hi = (int(v) for v in str(span).split("-"))
        for n in range(lo, hi + 1):
            if n in out:
                raise AdapterError(f"cvc_clinicdb: frame {n} is in two sequence ranges")
            out[n] = int(seq)
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    label = ctx.map_value(a.get("label", "polyp"))
    seq_of = _sequence_lookup(a["sequence_ranges"])
    study_of = {}
    for name, seqs in (a.get("study_groups") or {}).items():
        for s in seqs:
            study_of[int(s)] = str(name)
    threshold = int(a.get("binarize", 128))
    min_area = int(a.get("min_area", 30))
    merge_px = int(a.get("merge_px", 0))
    root = ensure_extracted(ctx)
    prefix = a.get("archive_prefix", "CVC-ClinicDB/")
    images_root = root / prefix / a.get("images_root", "Original")
    masks_root = root / prefix / a.get("masks_root", "Ground Truth")
    out_img = ctx.raw / "_derived" / "images"
    out_mask = ctx.raw / "_derived" / f"masks_t{threshold}_a{min_area}"
    frames = sorted((p for p in images_root.glob("*.tif") if p.stem.isdigit()), key=lambda p: int(p.stem))
    if not frames:
        raise AdapterError(f"cvc_clinicdb: no frames under {images_root}")
    for img in frames:
        n = int(img.stem)
        rel = f"{prefix}{a.get('images_root', 'Original')}/{img.name}"
        split = ctx.official_split(rel)
        if not ctx.usable(split):                    # decided before any file of the item is opened
            continue
        if n not in seq_of:
            ctx.stats["skip:frame_without_sequence"] += 1
            continue
        mpath = masks_root / img.name
        if not mpath.exists():
            ctx.stats["skip:no_mask"] += 1
            continue
        ipng = out_img / f"{n}.png"
        if not ipng.exists():
            _atomic_save(ipng, Image.fromarray(read_tiff_rgb(img), "RGB"))
        with Image.open(ipng) as im:
            w, h = im.size
        mpng = out_mask / f"{n}.png"
        if mpng.exists():
            with Image.open(mpng) as m:
                lm = np.asarray(m)
        else:
            lm = clean_mask(mpath, threshold, min_area)
            _atomic_save(mpng, Image.fromarray(lm))
        if lm.shape != (h, w):
            ctx.stats["skip:mask_size_mismatch"] += 1
            continue
        boxes = instance_boxes(lm, merge_px)
        if not boxes:
            ctx.stats["skip:empty_mask"] += 1
            continue
        seq = seq_of[n]
        group = study_of.get(seq) or f"seq{seq:02d}"
        yield ctx.record(ipng, rel, split, labels=[label], mask=str(mpng), mask_values={"1": label},
                         mask_labels=[label], boxes=boxes, box_labels=[label] * len(boxes), count=len(boxes),
                         size=[w, h], group_override=group)
