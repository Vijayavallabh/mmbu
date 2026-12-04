"""MiniVess adapter (Poon et al., 'A dataset of rodent cerebrovasculature from in vivo multiphoton fluorescence microscopy
imaging', Sci Data 10, 141 (2023); EBRAINS doi:10.25493/HPBE-YHK, registered under CC BY-NC-SA 4.0); registry entries
minivess_vessels_mouse and minivess_vessels_rat, download_group minivess.

Layout: the EBRAINS bucket d-bf268b89-1420-476b-b428-b85a913eb523 (listing of 2026-12-03: 211 objects) holds
raw/mvNN.nii.gz (70 two-photon volumes, uint16), seg/mvNN_y.nii.gz (70 vessel masks, uint8), json/mvNN.json (70
metadata sidecars) and the licence PDF. Only the recordings that the dataset's EBRAINS Knowledge Graph subject metadata
marks 'used as training data for the related machine learning model' are registry refs (55 of 70), so
`data_engine.download` writes only these, unchanged, into <raw>/minivess/_downloads/ (mvNN.nii.gz, mvNN_y.nii.gz,
mvNN.json). The 7 recordings marked validation data, the 7 marked test data and mv10 (named by no subject) are never
fetched; adapter_args.excluded_volumes lists them and any of their files below <raw> stops the adapter (guard_tree: any
depth and any naming that carries the recording id, e.g. the bucket's nested layout raw/mv04.nii.gz, seg/mv04_y.nii.gz,
json/mv04.json, a URL-quoted key raw%2Fmv04.nii.gz or a partial download mv04.nii.gz.part), before any file is read.

Each entry lists its own training volumes in adapter_args.volumes {mvNN: {subject, slices, pixdim_um}}: the KG subject
(the holdout group, so every recording of one animal sits on the same side) and the slice count and voxel size of the
NIfTI header (range reads of the training files' headers, 2026-12-03). Files of the other entry's volumes are skipped.

Records (one per selected optical section): for each volume, both NIfTI files are loaded (nibabel), their shapes must be
512 x 512 x slices and equal, and the mask may hold only 0 and one foreground value. A section qualifies when its mask has
at least adapter_args.min_vessel_px vessel pixels; up to adapter_args.max_slices qualifying sections are taken, evenly
spaced in depth. The section (array[:, :, z].T: rows = y, columns = x, no reorientation: microscopy has no patient frame)
is windowed to 8 bits between the volume's adapter_args.window_percentiles and written as a grey PNG to
<work>/sections/; its mask is written as a 0/1 PNG next to it (mask_values {1: 'blood vessel'}). The vessel network is
one structure per section, so no box task is registered.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context

VOL = re.compile(r"^(?P<v>mv\d\d)(?P<kind>\.nii\.gz|_y\.nii\.gz|\.json)$")
RECORDING_ID = re.compile(r"(?<!\d)(mv\d\d)(?=[._/]|$)")       # a recording id inside a relative path (guard_tree)
IGNORED = {"Thumbs.db", "download_log.jsonl"}
BOOKKEEPING = (".done", ".part", ".members.txt", ".members.json", ".lock", ".metadata", ".crdownload")   # the downloaders' own files (data_engine.download.BOOKKEEPING_SUFFIXES)
LICENCE = "Licence_CCBY-NC-SA.pdf"
NATIVE = "blood vessel"


def downloads(ctx: Context) -> Path:
    return ctx.raw / "_downloads"


def guard_tree(raw: Path, excluded: set[str]) -> None:
    """Stop when a file whose relative path (URL-unquoted) names a recording that is never fetched lies anywhere below
    <raw>: the flat names of the http refs, the bucket's nested layout, a copy of the bucket under its own folder, a
    URL-quoted object key or a downloader's partial file. Only names are read."""
    from urllib.parse import unquote
    for dirpath, dirnames, filenames in os.walk(raw):
        dirnames.sort()
        for fn in sorted(filenames):
            rel = Path(dirpath, fn).relative_to(raw).as_posix()
            hit = sorted({v for v in RECORDING_ID.findall(unquote(rel)) if v in excluded})
            if hit:
                raise AdapterError(f"minivess: {rel} belongs to recording(s) {hit}, which are never fetched (validation, "
                                   "test or unassigned in the KG metadata); remove it")


def scan(ctx: Context) -> list[str]:
    """This entry's volume ids, in order, after the checks: every registered volume has its image and mask, no file of
    an excluded (validation / test / unassigned) recording is on disk, and no other kind of file is present."""
    a = ctx.args
    volumes = a.get("volumes") or {}
    if not volumes:
        raise AdapterError("minivess: adapter_args.volumes is required")
    excluded = {v for vs in (a.get("excluded_volumes") or {}).values() for v in vs}
    if not excluded:
        raise AdapterError("minivess: adapter_args.excluded_volumes (the recordings never fetched) is required")
    clash = sorted(set(volumes) & excluded)
    if clash:
        raise AdapterError(f"minivess: volumes {clash} are both registered and excluded")
    d = downloads(ctx)
    if not d.is_dir():
        raise AdapterError(f"minivess: {d} is missing (download the entry first)")
    guard_tree(ctx.raw, excluded)        # any depth, before anything below <raw> is opened
    present: dict[str, set[str]] = {}
    for p in sorted(d.iterdir()):
        if p.name in IGNORED or p.name == LICENCE or p.name.startswith(".") or p.name.endswith(BOOKKEEPING):
            continue                     # hidden files (OS metadata, the drop's hash index) and download bookkeeping
        m = VOL.match(p.name)
        if not m or not p.is_file():     # a nested layout (raw/, seg/, json/) is not the registered one
            raise AdapterError(f"minivess: unexpected file {p.name!r} in {d}")
        present.setdefault(m["v"], set()).add(m["kind"])
    missing = sorted(v for v in volumes if not {".nii.gz", "_y.nii.gz"} <= present.get(v, set()))
    if missing:
        raise AdapterError(f"minivess: image or mask missing for {missing[:10]}")
    ctx.stats["other_entry_volumes"] += len(set(present) - set(volumes))
    return sorted(volumes)


def pick_sections(vessel_px: np.ndarray, min_px: int, k: int) -> list[int]:
    """Up to k section indices with >= min_px vessel pixels, evenly spaced among the qualifying ones."""
    idx = [int(i) for i in np.flatnonzero(vessel_px >= min_px)]
    if len(idx) <= k:
        return idx
    if k <= 1:
        return [idx[len(idx) // 2]]
    return sorted({idx[round(j * (len(idx) - 1) / (k - 1))] for j in range(k)})


def window(vol: np.ndarray, lo_pct: float, hi_pct: float) -> tuple[float, float]:
    lo, hi = (float(x) for x in np.percentile(vol, [lo_pct, hi_pct]))
    return lo, (hi if hi > lo else lo + 1.0)


def to_uint8(section: np.ndarray, lo: float, hi: float) -> np.ndarray:
    x = (section.astype(np.float32) - lo) / (hi - lo)
    return (np.clip(x, 0, 1) * 255).round().astype(np.uint8)


def _atomic_save(arr: np.ndarray, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp, format="PNG")
    os.replace(tmp, dst)


def load_pair(ctx: Context, vid: str) -> tuple[np.ndarray, np.ndarray]:
    import nibabel as nib
    d = downloads(ctx)
    spec = ctx.args["volumes"][vid]
    xy = tuple(ctx.args.get("expected_xy") or (512, 512))
    want = (*xy, int(spec["slices"]))
    img = np.asanyarray(nib.load(str(d / f"{vid}.nii.gz")).dataobj)
    seg = np.asanyarray(nib.load(str(d / f"{vid}_y.nii.gz")).dataobj)
    if img.shape != want or seg.shape != want:
        raise AdapterError(f"minivess: {vid}: shapes {img.shape} / {seg.shape}, expected {want} (registered header)")
    values = np.unique(seg)
    if len(values) > 2 or values.min() != 0:
        raise AdapterError(f"minivess: {vid}_y: mask values {values[:10].tolist()} (expected 0 and one foreground value)")
    return img, seg > 0


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if natives != {NATIVE}:
        raise AdapterError(f"minivess: the entry's natives must be [{NATIVE!r}], not {sorted(natives)}")
    vids = scan(ctx)
    split = "train"                     # every fetched recording is KG 'training data' (registry split.official)
    if not ctx.usable(split):           # before any volume is read
        return
    min_px, k = int(a.get("min_vessel_px", 500)), int(a.get("max_slices", 12))
    lo_pct, hi_pct = (float(x) for x in (a.get("window_percentiles") or (0.5, 99.5)))
    out = ctx.work / "sections"
    for vid in vids:
        img, fg = load_pair(ctx, vid)
        lo, hi = window(img, lo_pct, hi_pct)
        picked = pick_sections(fg.sum(axis=(0, 1)), min_px, k)
        ctx.stats["volumes"] += 1
        ctx.stats["sections_in_volumes"] += int(img.shape[2])
        if not picked:
            ctx.stats["skip:volume_without_vessel_sections"] += 1
            continue
        subject = str(a["volumes"][vid]["subject"])
        for z in picked:
            stem = f"{vid}_z{z:03d}"
            ipath, mpath = out / f"{stem}.png", out / f"{stem}_mask.png"
            _atomic_save(to_uint8(img[:, :, z].T, lo, hi), ipath)
            _atomic_save(fg[:, :, z].T.astype(np.uint8), mpath)
            ctx.stats["sections"] += 1
            yield ctx.record(ipath, f"{vid}.nii.gz#z{z}", split, group_override=subject, mask=str(mpath),
                             mask_values={"1": NATIVE}, mask_labels=[NATIVE], labels=[NATIVE],
                             size=[int(img.shape[0]), int(img.shape[1])])
