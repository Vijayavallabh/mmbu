"""Mouse-embryo high-frequency ultrasound adapter (Qiu et al., 'Deep Mouse', ISBI 2020; BioImage Archive S-BIAD686, original
submission BioStudies S-BSST401); registry entry mouse_embryo_hfu_seg, download_group mouse_embryo_hfu.

Sources (round-5 ruling R4, default: the S-BSST401 zip if its files map one to one onto the S-BIAD686 split, else the
S-BIAD686 training files; one copy only):
  adapter_args.source 's_bsst401_zip' (registered ref): <raw>/<inner_zip>, the nested archive Segmentation_dataset/
      nii_train.zip, which the downloader streams out of mouse_embryo_dataset.zip by HTTP range requests (fetch_config
      mouse_embryo_hfu.extract.range_members); nii_test.zip is never requested. Volumes are read member by member from it.
  adapter_args.source 's_biad686_files' (fallback, a registry change and a new stamp): the S-BIAD686 nii_train/ folder
      on disk under <raw>/<files_root>/.
Member review (before any volume is read; every run): the training files of the curated S-BIAD686 split
(fetch_lists/mouse_embryo_hfu_biad686.json: 192 volumes, 185 BODY and 178 BV masks) must map one to one onto the source's
files, compared on the path from 'nii_train/' on (a '.gz' suffix ignored); a source member outside that list (other than
folders and macOS / Windows metadata), a missing file, a test-split name or, for an uncompressed member, a size other than
the S-BIAD686 size stops the build ('member review failed': the R4 fallback applies).

Volumes used: every training volume with a BODY mask, except
  test_overlap_exclude   training volumes whose acquisition date and embryo number also occur among the official test
                         volumes (possibly the same embryo on both sides of the official split; never trained);
  same_name_copies       a volume filed under two stage folders with one name (the same voxel grid, stored as uint8 in
                         one folder and float64 in the other): the listed copy is dropped, its twin is used.
The 7 training volumes without masks ('_prebv' companions of the BODY-only volumes) are skipped (stat skip:no_mask).
Masks: the BODY and BV (brain ventricle) label volumes, any dtype, binarized at > 0.5, on the image's voxel grid
(a shape mismatch skips the volume). Per slice the label map is 1 = body, 2 = brain ventricle painted over the body (the
ventricles lie inside the head); pieces smaller than min_px are erased. One box per slice: the extent of the body mask
(ventricles are never boxed: several separate cavities).
Slices: for each axis of adapter_args.axes, up to slices_per_axis slices of the run of slices whose body area is >= min_area
px, by adapter_args.slice_rule ('centres', the member review's choice: the centre of each of slices_per_axis equal parts
of the run, never the embryo's thin edge sections; 'ends': evenly spaced, first and last kept; pick_slices), plus the
slice with the largest ventricle area; images are windowed per volume (percentiles
window_percentiles of all voxels) to uint8, shown with the first remaining voxel axis horizontal, and resampled to square
pixels from the header's voxel sizes. PNGs go to <raw>/_derived/slices/.
Group: the acquisition date (the imaging session of one pregnant mouse; the litter), so all volumes of a litter and both
copies of a scan sit on one side of the holdout.
"""
from __future__ import annotations

import gzip
import json
import re
import zipfile
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.organ_slices import erase_small
from data_engine.adapters.generic import _square_pixels

FETCH_LISTS = Path(__file__).resolve().parents[2] / "fetch_lists"
META = re.compile(r"(^|/)(__MACOSX(/|$)|\.DS_Store$|Thumbs\.db$|\._[^/]*$)")
VALUES = {1: "BODY", 2: "BV"}               # label-map value -> registry native (the S-BIAD686 label types)


def load_split(ctx: Context) -> dict:
    name = ctx.args.get("split_list")
    if not name:
        raise AdapterError("mouse_embryo_hfu: adapter_args.split_list is required (the S-BIAD686 training list)")
    path = FETCH_LISTS / name
    if not path.exists():
        raise AdapterError(f"mouse_embryo_hfu: split list {path} is missing")
    return json.loads(path.read_text())


def _key(name: str) -> str | None:
    """'.../nii_train/E10/x.nii(.gz)' -> 'nii_train/E10/x.nii'; None when the path has no nii_train/ or nii_test/ part."""
    m = re.search(r"(?:^|/)(nii_(?:train|test)/.+?)(?:\.gz)?$", name)
    return m.group(1) if m else None


class Source:
    """The training files of one source, keyed like the S-BIAD686 paths ('nii_train/<stage>/<name>.nii')."""

    def __init__(self, ctx: Context):
        a = ctx.args
        self.kind = a.get("source", "s_bsst401_zip")
        self.members: dict[str, tuple[str, int | None]] = {}       # key -> (member name or path, size or None)
        if self.kind == "s_bsst401_zip":
            path = ctx.raw / a["inner_zip"]
            if not path.exists():
                raise AdapterError(f"mouse_embryo_hfu: {path} is missing (download first)")
            self.zip = zipfile.ZipFile(path)
            for info in self.zip.infolist():
                if info.is_dir() or META.search(info.filename):
                    continue
                k = _key(info.filename)
                self.members.setdefault(k or f"?{info.filename}", (info.filename,
                                                                  info.file_size if not info.filename.endswith(".gz")
                                                                  else None))
        elif self.kind == "s_biad686_files":
            root = ctx.raw / a.get("files_root", "S-BIAD686")
            if not (root / "nii_train").is_dir():
                raise AdapterError(f"mouse_embryo_hfu: {root / 'nii_train'} is missing (download first)")
            for p in sorted(root.rglob("*")):
                rel = p.relative_to(root).as_posix()
                if p.is_dir() or META.search(rel):
                    continue
                k = _key(rel)
                self.members.setdefault(k or f"?{rel}", (str(p), p.stat().st_size if not rel.endswith(".gz") else None))
        else:
            raise AdapterError(f"mouse_embryo_hfu: unknown source {self.kind!r}")

    def review(self, split: dict) -> None:
        """The member review of the module docstring; raises AdapterError('member review failed ...')."""
        want = {**split["train_volumes"], **split["train_masks"]}
        test = set(split["test_files"])
        problems = []
        extra = sorted(k for k in self.members if k not in want)
        if any(k in test or k.startswith("nii_test/") for k in extra):
            problems.append(f"test-split files: {[k for k in extra if k in test or k.startswith('nii_test/')][:3]}")
        if extra:
            problems.append(f"{len(extra)} files outside the S-BIAD686 training list, e.g. {extra[:3]}")
        missing = sorted(set(want) - set(self.members))
        if missing:
            problems.append(f"{len(missing)} S-BIAD686 training files missing, e.g. {missing[:3]}")
        sized = [k for k, (_, n) in self.members.items() if k in want and n is not None and n != int(want[k]["bytes"])]
        if sized:
            problems.append(f"{len(sized)} files differ in size from S-BIAD686, e.g. {sized[:3]}")
        if problems:
            raise AdapterError("mouse_embryo_hfu: member review failed (round-5 ruling R4: the source does not map one to "
                               "one onto the S-BIAD686 training split; the fallback is the S-BIAD686 training files, a "
                               "registry change and a new stamp): " + "; ".join(problems))

    def load(self, key: str):
        import nibabel as nib
        name, _ = self.members[key]
        data = self.zip.read(name) if self.kind == "s_bsst401_zip" else Path(name).read_bytes()
        if name.endswith(".gz"):
            data = gzip.decompress(data)
        img = nib.Nifti1Image.from_bytes(data)
        zooms = [float(z) for z in img.header.get_zooms()[:3]]
        return np.asanyarray(img.dataobj), [z if z > 0 else 1.0 for z in zooms]     # a zero voxel size reads as 1


def plan(ctx: Context, split: dict) -> list[tuple[str, str, str | None]]:
    """[(volume key, BODY mask key, BV mask key or None)] of the volumes used (module docstring), with the checks of the
    exclusion lists against the split list."""
    a = ctx.args
    vols, masks = split["train_volumes"], split["train_masks"]
    excl = set(a.get("test_overlap_exclude") or [])
    if excl != set(split["test_overlap_exclude"]):
        raise AdapterError("mouse_embryo_hfu: adapter_args.test_overlap_exclude differs from the split list's")
    copies = {str(k): str(v) for k, v in (a.get("same_name_copies") or {}).items()}
    for drop, keep in copies.items():
        if drop not in vols or keep not in vols or drop.rsplit("/", 1)[1] != keep.rsplit("/", 1)[1] or drop == keep:
            raise AdapterError(f"mouse_embryo_hfu: same_name_copies {drop!r} -> {keep!r} is not a same-name pair")
    by_src: dict[str, dict[str, str]] = {}
    for k, mm in masks.items():
        by_src.setdefault(mm["source_image"], {})[mm["label_type"]] = k
    out = []
    for v in sorted(vols):
        if v in excl:
            ctx.stats["drop:test_overlap"] += 1
            continue
        if v in copies:
            ctx.stats["drop:same_name_copy"] += 1
            continue
        mm = by_src.get(v, {})
        if "BODY" not in mm:
            ctx.stats["skip:no_mask"] += 1
            continue
        out.append((v, mm["BODY"], mm.get("BV")))
    n = a.get("expected_volumes")
    if n is not None and len(out) != int(n):
        raise AdapterError(f"mouse_embryo_hfu: {len(out)} volumes to use, expected_volumes {n}")
    return out


def to_uint8(vol: np.ndarray, lo_p: float, hi_p: float) -> np.ndarray:
    x = np.nan_to_num(np.asarray(vol, dtype=np.float32))
    lo, hi = np.percentile(x, [lo_p, hi_p])
    hi = hi if hi > lo else lo + 1.0
    return (np.clip((x - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)


def pick_slices(body_area: np.ndarray, bv_area: np.ndarray | None, k: int, min_area: int, rule: str = "centres") -> list[int]:
    """The slices of one axis: k of the run of slices whose body area is >= min_area (all of it when it is that short),
    by rule 'centres' (the centre of each of k equal parts of the run, as brats2021's 'centres') or 'ends' (evenly
    spaced, first and last kept), plus the slice with the largest ventricle area. The member review (2026-12-04) chose
    'centres': with k = 2, 'ends' takes the first and last slices of the run, the embryo's thin edge sections (median 3.7 %
    of the axis' largest body section, 97.8 % of the picks under 25 %), while the centres give median 74 % and none
    under 25 %."""
    idx = [i for i in range(len(body_area)) if body_area[i] >= min_area]
    if not idx:
        return []
    if rule not in ("centres", "ends"):
        raise AdapterError(f"mouse_embryo_hfu: unknown slice_rule {rule!r} (centres or ends)")
    if len(idx) <= k:
        picks = list(idx)
    elif rule == "centres":
        picks = [idx[int((j + 0.5) * len(idx) / k)] for j in range(k)]
    else:
        picks = [idx[round(j * (len(idx) - 1) / (k - 1))] for j in range(k)] if k > 1 else [idx[len(idx) // 2]]
    if bv_area is not None and bv_area.max() > 0:
        picks.append(int(np.argmax(bv_area)))
    return sorted(set(picks))


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    if not ctx.usable("train"):                           # only official training files are ever present
        return
    split = load_split(ctx)
    use = plan(ctx, split)
    src = Source(ctx)
    src.review(split)
    copies = {str(k): str(v) for k, v in (a.get("same_name_copies") or {}).items()}
    out_dir = ctx.raw / "_derived" / "slices"
    out_dir.mkdir(parents=True, exist_ok=True)
    axes = [int(x) for x in a.get("axes", [0, 1, 2])]
    k, min_area = int(a.get("slices_per_axis", 2)), int(a.get("min_area", 200))
    rule = str(a.get("slice_rule", "centres"))
    lo_p, hi_p = (float(x) for x in a.get("window_percentiles", [0.5, 99.5]))
    min_px = {int(c): int(v) for c, v in (a.get("min_px") or {1: 50, 2: 10}).items()}
    for drop, keep in copies.items():                     # a dropped copy must share its twin's voxel grid
        if src.load(drop)[0].shape != src.load(keep)[0].shape:
            raise AdapterError(f"mouse_embryo_hfu: {drop} and {keep} differ in shape: not copies of one scan")
    for vkey, bkey, vvkey in use:
        vol, zooms = src.load(vkey)
        body = np.asarray(src.load(bkey)[0]) > 0.5
        bv = np.asarray(src.load(vvkey)[0]) > 0.5 if vvkey else None
        if vol.ndim != 3 or body.shape != vol.shape or (bv is not None and bv.shape != vol.shape):
            ctx.stats["skip:shape_mismatch"] += 1
            continue
        img8 = to_uint8(vol, lo_p, hi_p)
        date = Path(vkey).name[:8]
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", vkey.removeprefix("nii_train/").removesuffix(".nii"))
        ctx.stats["volumes"] += 1
        ctx.stats["volumes_with_ventricles"] += int(bv is not None and bool(bv.any()))
        ctx.stats[f"image_dtype:{vol.dtype}"] += 1           # member review: the stored image dtypes (uint8 or float64)
        if bv is not None:                                    # member review: ventricle voxels outside the body mask
            ctx.stats["bv_voxels"] += int(bv.sum())
            ctx.stats["bv_voxels_outside_body"] += int((bv & ~body).sum())
        for ax in axes:
            other = tuple(d for d in range(3) if d != ax)
            barea = body.sum(axis=other)
            varea = bv.sum(axis=other) if bv is not None else None
            rem = [d for d in range(3) if d != ax]
            for i in pick_slices(barea, varea, k, min_area, rule):
                im = np.take(img8, i, axis=ax).T
                lab = np.where(np.take(body, i, axis=ax).T, 1, 0).astype(np.int32)
                if bv is not None:
                    lab[np.take(bv, i, axis=ax).T] = 2
                im, lab = _square_pixels(np.ascontiguousarray(im), lab, row_sp=zooms[rem[1]], col_sp=zooms[rem[0]])
                # small pieces are erased per layer: the body layer includes the ventricles (they lie inside it), so an
                # erased ventricle speck stays body
                body_l = erase_small((lab > 0).astype(np.int32), {1: min_px.get(1, 1)}, 1) > 0
                bv_l = erase_small(np.where(lab == 2, 2, 0).astype(np.int32), {2: min_px.get(2, 1)}, 1) == 2
                lab = np.where(body_l, 1, 0).astype(np.int32)
                lab[bv_l] = 2
                present = sorted(v for v in VALUES if (lab == v).any())
                if 1 not in present and 2 not in present:
                    ctx.stats["skip:empty_slice"] += 1
                    continue
                fg = lab > 0
                ys, xs = np.nonzero(fg)
                boxes = [[float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]]
                stem = f"{safe}_ax{ax}_{i:04d}"
                ipath, mpath = out_dir / f"{stem}.png", out_dir / f"{stem}_mask.png"
                Image.fromarray(im).save(ipath)
                Image.fromarray(lab.astype(np.uint8)).save(mpath)
                natives = [VALUES[v] for v in present]
                ctx.stats["slices"] += 1
                yield ctx.record(ipath, f"{vkey}#ax{ax}_{i}", "train", group_override=date, labels=natives,
                                 mask=str(mpath), mask_values={str(v): VALUES[v] for v in present}, mask_labels=natives,
                                 boxes=boxes if 1 in present else [], box_labels=[VALUES[1]] if 1 in present else [],
                                 count=None, size=[int(im.shape[1]), int(im.shape[0])])
