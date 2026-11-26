"""Volumes whose NIfTI headers carry an identity affine (no orientation, 1 mm voxels) although the arrays have a known
storage orientation and known voxel sizes (custom adapters imagetbad and imagechd: the arrays are stored as DICOM LPS
pixel data, i -> patient left, j -> posterior, and the spacing is in the releases' xlsx tables).

stored_affine(axes, xy, dz) is the RAS+ affine of such arrays. write_pair() writes an image and its label map once,
uncompressed and with that affine, into a temporary directory (RAM-backed: tmp_root()), so that organ_slices.slice_case,
which reads paths, reorients them like any correctly labelled volume (patient right on the viewer's left, anterior up)
and reports the true pixel and slice size. Label values listed as ignored become background while the copy is written.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

SIGN = {"R": 1.0, "L": -1.0, "A": 1.0, "P": -1.0, "S": 1.0, "I": -1.0}


def stored_affine(axes: str, xy: float, dz: float) -> np.ndarray:
    """RAS+ affine of arrays whose axes i, j, k point to axes[0] (L/R), axes[1] (A/P), axes[2] (S/I), with in-plane
    voxel size xy and slice spacing dz (mm)."""
    if len(axes) != 3 or axes[0] not in "LR" or axes[1] not in "AP" or axes[2] not in "SI":
        raise ValueError(f"stored axes must read like 'LPS' (i: L|R, j: A|P, k: S|I), got {axes!r}")
    if not (xy > 0 and dz > 0):
        raise ValueError(f"voxel sizes must be positive, got {xy}, {dz}")
    return np.diag([SIGN[axes[0]] * xy, SIGN[axes[1]] * xy, SIGN[axes[2]] * dz, 1.0])


def tmp_root() -> str | None:
    """RAM-backed scratch for the rewritten pair (MMBU_RAM_TMP, default /dev/shm); None = the system default."""
    d = os.environ.get("MMBU_RAM_TMP", "/dev/shm")
    return d if os.path.isdir(d) and os.access(d, os.W_OK) else None


def write_pair(image: str, label: str, affine: np.ndarray, out_dir: Path, ignore=(), keep=None):
    """(image path, label path, stored image array (float32), {ignored value: voxels}). The image is written as float32
    (the releases store integral values, exact in float32) and the label map as uint8 (int16 above 255), both with
    `affine`; label values in `ignore` become 0; with `keep`, a value outside keep, ignore and 0 raises ValueError. A
    non-integral label map, or shapes that differ, raise ValueError too."""
    import nibabel as nib
    im, lb = nib.load(image), nib.load(label)
    if im.shape != lb.shape or len(im.shape) != 3:
        raise ValueError(f"{Path(image).name}: image {im.shape} and label {lb.shape} differ or are not 3D")
    lab = np.asanyarray(lb.dataobj)
    if lab.dtype.kind == "f":
        if not np.array_equal(lab, np.round(lab)):
            raise ValueError(f"{Path(label).name}: non-integral label values")
        lab = lab.astype(np.int32)
    vals, cnts = np.unique(lab, return_counts=True)
    present = {int(v): int(c) for v, c in zip(vals, cnts) if v != 0}
    ignore = {int(v) for v in ignore}
    if keep is not None and set(present) - set(keep) - ignore:
        raise ValueError(f"{Path(label).name}: label values {sorted(set(present) - set(keep) - ignore)} outside "
                         f"mask_values and ignore_values")
    dropped = {v: c for v, c in present.items() if v in ignore}
    if dropped:
        lab = np.where(np.isin(lab, sorted(dropped)), 0, lab)
    if int(lab.min(initial=0)) < 0:
        raise ValueError(f"{Path(label).name}: negative label values")
    lab = lab.astype(np.uint8 if int(lab.max(initial=0)) <= 255 else np.int16)
    out_dir = Path(out_dir)
    img_p, lab_p = out_dir / "image.nii", out_dir / "label.nii"
    nib.save(nib.Nifti1Image(lab, affine), str(lab_p))
    del lab
    data = np.asarray(im.dataobj, dtype=np.float32)
    nib.save(nib.Nifti1Image(data, affine), str(img_p))
    return img_p, lab_p, data, dropped
