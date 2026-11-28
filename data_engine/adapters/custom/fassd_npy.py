"""FASSD annotation converter: the release's pickled .npy dictionaries -> plain .npz masks (registry fassd_fetal_abdomen
adapter_args.annotation_safety).

Each ARRAY_FORMAT/<stem>.npy is a NumPy file whose array is a 0-d object array holding a Python dict, so its payload is a
pickle; numpy.load(allow_pickle=True) would run pickle on downloaded bytes. This module never does that. It reads the
.npy header with numpy.lib.format (the dtype must be object and the shape ()), then unpickles the payload with
RestrictedUnpickler, whose find_class returns only numpy's array-reconstruction globals (ALLOWED_GLOBALS) and raises on
any other global (persistent ids are refused too), so a crafted file cannot reach os, builtins or any other callable.
The result must be {'image': uint8 HxW or HxWx3, 'structures': {name: HxW 0/1 array}}; the embedded image must equal
IMAGES/<stem>.png pixel for pixel (grey, or the PNG's RGB in reversed channel order, as OpenCV stores it), which proves
the masks belong to the PNG. Each structure is written as a uint8 0/1 array to <out>/<stem>.npz (np.savez_compressed: no
object arrays, so the adapter reads it with numpy.load(allow_pickle=False)); <out>/manifest.json records, per stem, the
source size, mtime and sha256, the structure names, the shape and the channel order.

The fassd adapter runs this file only as a separate, isolated process:
    <python> -I data_engine/adapters/custom/fassd_npy.py <ARRAY_FORMAT dir> <IMAGES dir> <out dir> <stem> [<stem> ...]
python -I ignores PYTHON* variables and the user site and puts neither this file's folder nor the working directory on
sys.path, so the process imports only the standard library, numpy and Pillow (nothing from the downloaded folders or
the repository). Exit status 0 means every stem was converted; otherwise nothing of the failing stem is written and the
error is printed.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import numpy.lib.format as npy_format

CONVERTER_VERSION = 1
ALLOWED_GLOBALS = frozenset({("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
                             ("numpy", "ndarray"), ("numpy", "dtype")})
MAX_NPY_BYTES = 64 << 20                 # 5.5 MB measured; anything far larger is refused before it is read


class RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that resolves only ALLOWED_GLOBALS (numpy array reconstruction) and refuses everything else."""

    def find_class(self, module: str, name: str):
        if (module, name) not in ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"global {module}.{name} is not allowed")
        if name == "_reconstruct":
            from numpy._core.multiarray import _reconstruct     # numpy >= 2; 'numpy.core' pickles map here as well
            return _reconstruct
        return np.ndarray if name == "ndarray" else np.dtype

    def persistent_load(self, pid):
        raise pickle.UnpicklingError("persistent ids are not allowed")


def read_object_npy(path: Path):
    """The object stored in a .npy whose array is a 0-d object array, unpickled with RestrictedUnpickler."""
    size = path.stat().st_size
    if size > MAX_NPY_BYTES:
        raise ValueError(f"{path.name}: {size} bytes, more than {MAX_NPY_BYTES}")
    with open(path, "rb") as f:
        version = npy_format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = npy_format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, fortran, dtype = npy_format.read_array_header_2_0(f)
        else:                                    # all 1,588 release files are v1.0
            raise ValueError(f"{path.name}: unsupported .npy version {version}")
        if dtype != np.dtype(object) or shape != ():
            raise ValueError(f"{path.name}: expected a 0-d object array, found dtype {dtype} shape {shape}")
        obj = RestrictedUnpickler(io.BytesIO(f.read())).load()
    if not isinstance(obj, np.ndarray) or obj.dtype != np.dtype(object) or obj.shape != ():
        raise ValueError(f"{path.name}: the payload is not a 0-d object array ({type(obj).__name__})")
    return obj.item()


def check_annotation(d, png: np.ndarray, name: str) -> tuple[dict[str, np.ndarray], str]:
    """({structure: uint8 0/1 HxW}, channel order 'gray' | 'bgr' | 'rgb') of one validated dictionary."""
    if not isinstance(d, dict) or set(d) != {"image", "structures"}:
        raise ValueError(f"{name}: expected a dict with keys 'image' and 'structures', found {type(d).__name__} "
                         f"{sorted(map(str, d)) if isinstance(d, dict) else ''}")
    img, st = d["image"], d["structures"]
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8 or img.ndim not in (2, 3) or \
            (img.ndim == 3 and img.shape[2] != 3):
        raise ValueError(f"{name}: 'image' is not a uint8 HxW or HxWx3 array")
    if png.shape != img.shape:
        raise ValueError(f"{name}: embedded image {img.shape} vs PNG {png.shape}")
    if img.ndim == 2:
        order = "gray" if np.array_equal(img, png) else None
    else:
        order = "bgr" if np.array_equal(img[..., ::-1], png) else ("rgb" if np.array_equal(img, png) else None)
    if order is None:
        raise ValueError(f"{name}: the embedded image differs from the PNG")
    if not isinstance(st, dict) or not st or not all(isinstance(k, str) for k in st):
        raise ValueError(f"{name}: 'structures' is not a dict of named masks")
    out = {}
    for k, v in st.items():
        if not isinstance(v, np.ndarray) or v.dtype.kind not in "biu" or v.shape != img.shape[:2]:
            raise ValueError(f"{name}: structure {k!r} is not an integer HxW mask of the image's size")
        vals = np.unique(v)
        if not set(vals.tolist()) <= {0, 1}:
            raise ValueError(f"{name}: structure {k!r} holds values {vals[:6].tolist()} (expected 0/1)")
        out[k] = v.astype(np.uint8)
    return out, order


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert(arrays: Path, images: Path, out: Path, stems: list[str]) -> dict:
    from PIL import Image
    out.mkdir(parents=True, exist_ok=True)
    mf = out / "manifest.json"
    manifest = json.loads(mf.read_text()) if mf.exists() else {"converter_version": CONVERTER_VERSION, "stems": {}}
    if manifest.get("converter_version") != CONVERTER_VERSION:
        manifest = {"converter_version": CONVERTER_VERSION, "stems": {}}
    for stem in stems:
        npy, png_path = arrays / f"{stem}.npy", images / f"{stem}.png"
        with Image.open(png_path) as im:
            png = np.asarray(im)
        masks, order = check_annotation(read_object_npy(npy), png, stem)
        tmp = out / f".{stem}.{os.getpid()}.npz"
        np.savez_compressed(tmp, **masks)
        tmp.replace(out / f"{stem}.npz")
        st = npy.stat()
        manifest["stems"][stem] = {"npy_bytes": st.st_size, "npy_mtime_ns": st.st_mtime_ns, "npy_sha256": _sha256(npy),
                                   "structures": sorted(masks), "shape": list(png.shape[:2]), "image_order": order}
    tmp = out / f".manifest.{os.getpid()}.json"
    tmp.write_text(json.dumps(manifest, indent=0, sort_keys=True))
    tmp.replace(mf)
    return manifest


def main(argv: list[str]) -> int:
    if len(argv) < 4:
        print("usage: fassd_npy.py <ARRAY_FORMAT dir> <IMAGES dir> <out dir> <stem> ...", file=sys.stderr)
        return 2
    try:
        convert(Path(argv[0]), Path(argv[1]), Path(argv[2]), argv[3:])
    except Exception as e:                   # reported to the adapter, which raises
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
