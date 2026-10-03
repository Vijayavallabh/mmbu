"""Build perceptual-hash references for decontamination (feat-012). QUARANTINE-ALLOWED MODULE.

This is the only module allowed to fetch benchmark images (docs/compliance.md sections 1-2). It downloads a
reference set into a scratch directory, hashes every image (all reference variants), writes
/home/prachh/work/mmbu/reference_hashes/<set>.npz with opaque ids and hashes only, and deletes the raw
files (scratch dir incl. its HF cache). It never extracts questions, options, labels or metadata.

  uv run python -m data_engine.decontam.build_reference_hashes --set gmai_test
  uv run python -m data_engine.decontam.build_reference_hashes --set mmbu_dev     # after feat-011 (dev access)

Gated sets need the gate accepted on the Hub first (a human action; GMAI-MMBench is authorized in WS0 for
dedup hashes only).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.decontam.hashing import hash_image
from data_engine.decontam.index import RefIndex
from data_engine.guard import assert_allowed_hf_repo, assert_not_quarantined

OUT_DIR = Path("/home/prachh/work/mmbu/reference_hashes")
SCRATCH = Path("/home/prachh/work/mmbu/scratch")
DEV_DIR = Path("/home/prachh/work/mmbu/dev_quarantine")
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
DATA_EXT = {".tsv", ".parquet", ".zip", ".arrow"} | IMG_EXT

# set name -> (HF repo, allow_patterns). Splits are taken whole: every image in a reference set is hashed.
REFERENCE_SETS = {
    "gmai_val": ("OpenGVLab/GMAI-MMBench", ["*VAL*", "*val*"]),
    "gmai_test": ("OpenGVLab/GMAI-MMBench", ["*TEST*", "*test*"]),
    "ubench": ("jnirschl/uBench", ["*"]),
    "microvqa": ("jmhb/microvqa", ["*"]),
    "biomedica_eval": ("BIOMEDICA/Biomedica2025EvalSet", ["*"]),
}


def _opaque(set_name: str, key: str) -> str:
    return hashlib.sha1(f"{set_name}::{key}".encode()).hexdigest()[:16]


def _open(data: bytes) -> Image.Image | None:
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
        return im
    except Exception:            # non-image payloads are skipped (counted by the caller)
        return None


def iter_images(path: Path) -> Iterator[tuple[str, Image.Image | None]]:
    """(key, image) for every image inside one downloaded file."""
    suf = path.suffix.lower()
    if suf in IMG_EXT:
        yield path.name, _open(path.read_bytes())
    elif suf == ".tsv":                                  # VLMEval format: base64 'image' column
        import csv
        csv.field_size_limit(sys.maxsize)
        with open(path, newline="") as f:
            for i, row in enumerate(csv.DictReader(f, delimiter="\t")):
                val = row.get("image") or ""
                if not val or len(val) < 64:             # references to other rows' images carry no pixels
                    continue
                payloads = [val]
                if val.startswith("["):
                    import ast
                    payloads = ast.literal_eval(val)
                for j, b64 in enumerate(payloads):
                    yield f"{path.name}:{row.get('index', i)}:{j}", _open(base64.b64decode(b64))
    elif suf == ".parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        offset = 0
        for batch in pf.iter_batches(batch_size=256):
            for col, values in batch.to_pydict().items():
                for i, v in enumerate(values):
                    data = v.get("bytes") if isinstance(v, dict) else (v if isinstance(v, (bytes, bytearray)) else None)
                    if data:
                        yield f"{path.name}:{col}:{offset + i}", _open(bytes(data))
            offset += batch.num_rows
    elif suf == ".zip":
        with zipfile.ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if Path(name).suffix.lower() in IMG_EXT:
                    yield f"{path.name}:{name}", _open(z.read(name))


def hash_files(set_name: str, files: list[Path]) -> tuple[list[tuple], dict]:
    rows, stats = [], {"files": len(files), "images": 0, "unreadable": 0}
    seen = set()
    for f in sorted(files):
        for key, im in iter_images(f):
            if im is None:
                stats["unreadable"] += 1
                continue
            rid = _opaque(set_name, key)
            if rid in seen:
                continue
            seen.add(rid)
            stats["images"] += 1
            for variant, ph, dh, lh in hash_image(im, reference=True):
                rows.append((set_name, rid, variant, ph, dh, lh))
    return rows, stats


def build_hf(set_name: str, scratch_root: Path = SCRATCH, out_dir: Path = OUT_DIR) -> dict:
    from huggingface_hub import snapshot_download
    repo, patterns = REFERENCE_SETS[set_name]
    assert_allowed_hf_repo(repo, purpose="reference")
    scratch = scratch_root / f"refhash_{set_name}"
    try:
        local = Path(snapshot_download(repo, repo_type="dataset", allow_patterns=patterns, local_dir=scratch / "data",
                                       cache_dir=scratch / "cache"))
        files = [p for p in local.rglob("*") if p.is_file() and p.suffix.lower() in DATA_EXT]
        rows, stats = hash_files(set_name, files)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)       # raw benchmark files never persist
    RefIndex.from_rows(rows).save(out_dir / f"{set_name}.npz")
    return {"set": set_name, "repo": repo, "rows": len(rows), **stats}


def build_dev(out_dir: Path = OUT_DIR, dev_dir: Path = DEV_DIR) -> dict:
    assert_not_quarantined(dev_dir)                      # allowed for this module; logged to dev_access.log
    files = [p for p in dev_dir.rglob("*") if p.is_file() and p.suffix.lower() in DATA_EXT]
    rows, stats = hash_files("mmbu_dev", files)
    RefIndex.from_rows(rows).save(out_dir / "mmbu_dev.npz")
    return {"set": "mmbu_dev", "rows": len(rows), **stats}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=sorted(REFERENCE_SETS) + ["mmbu_dev"])
    a = ap.parse_args(argv)
    res = build_dev() if a.set == "mmbu_dev" else build_hf(a.set)
    print(res)
    if res["images"] == 0:
        print("warning: no images hashed - check the repo layout / allow_patterns")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
