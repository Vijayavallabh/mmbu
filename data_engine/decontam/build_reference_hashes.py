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
DEV_SET = "mmbu_dev"
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
DATA_EXT = {".tsv", ".parquet", ".zip", ".arrow", ".tar", ".tgz", ".gz"} | IMG_EXT
MAGIC = (b"\x89PNG", b"\xff\xd8\xff", b"GIF8", b"BM", b"II*\x00", b"MM\x00*", b"RIFF")

# set name -> (HF repo, allow_patterns). Splits are taken whole: every image in a reference set is hashed.
REFERENCE_SETS = {
    "gmai_val": ("OpenGVLab/GMAI-MMBench", ["*VAL*", "*val*"]),
    "gmai_test": ("OpenGVLab/GMAI-MMBench", ["*TEST*", "*test*"]),
    "ubench": ("jnirschl/uBench", ["*"]),
    "microvqa": ("jmhb/microvqa", ["*"]),
    "biomedica_eval": ("BIOMEDICA/Biomedica2025EvalSet", ["*"]),
}


# Official TEST splits of training datasets whose images also appear in other training datasets (user decision
# 2026-10-18): ChestX-Det images are renamed NIH ChestX-ray14 images, so NIH / CheXmask training must not contain
# ChestX-Det test images and ChestX-Det training must not contain NIH official test images. Hashed here (hash only,
# never trained on); the http set is fetched through the ledger download gate of its own registry entry.
#   set name -> ("http", registry id, url) | ("local", raw dir, image subdir, list file of the test image names)
TEST_SPLIT_SETS = {
    "chestx_det_test": ("http", "chestx_det", "http://resource.deepwise.com/ChestX-Det/test_data.zip"),
    # NIH test = every 'Image Index' of Data_Entry not in train_val_list.txt (README: 112,120 = 86,524 + 25,596)
    "nih_cxr14_test": ("local", "/home/prachh/work/mmbu/raw/nih_chestxray14", "images", "_downloads/train_val_list.txt",
                       "_downloads/Data_Entry_2017_v2020.csv"),
}


def build_test_split(set_name: str, scratch_root: Path = SCRATCH, out_dir: Path = OUT_DIR) -> dict:
    kind, *spec = TEST_SPLIT_SETS[set_name]
    if kind == "http":
        import urllib.request
        from data_engine.registry.ledger import assert_download_allowed
        ds_id, url = spec
        assert_download_allowed(ds_id, url)
        scratch = scratch_root / f"refhash_{set_name}"
        try:
            scratch.mkdir(parents=True, exist_ok=True)
            archive = scratch / "data.zip"
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "mmbu-refhash"}), timeout=600) as r, \
                    open(archive, "wb") as f:
                shutil.copyfileobj(r, f)
            rows, stats = hash_files(set_name, [archive])
        finally:
            shutil.rmtree(scratch, ignore_errors=True)   # test images never persist
        src = url
    else:
        import csv
        raw, sub, trainval, table = (Path(spec[0]), spec[1], spec[2], spec[3])
        keep = {ln.strip() for ln in (raw / trainval).read_text().splitlines() if ln.strip()}
        with open(raw / table, newline="") as f:
            names = sorted(r["Image Index"] for r in csv.DictReader(f) if r["Image Index"] not in keep)
        listfile = f"{table} minus {trainval}"
        files = [raw / sub / n for n in names if (raw / sub / n).is_file()]
        rows, stats = hash_files(set_name, files)
        stats["listed"] = len(names)
        src = f"{raw}: {listfile}"
    RefIndex.from_rows(rows).save(out_dir / f"{set_name}.npz")
    return {"set": set_name, "source": src, "rows": len(rows), **stats}


def _opaque(set_name: str, key: str) -> str:
    return hashlib.sha1(f"{set_name}::{key}".encode()).hexdigest()[:16]


def _open(data: bytes) -> Image.Image | None:
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
        return im
    except Exception:            # non-image payloads are skipped (counted by the caller)
        return None


def _image_payloads(v, depth: int = 0):
    """Image bytes nested anywhere in a cell: {"bytes": ...} structs, raw bytes, or lists of either."""
    if depth > 4 or v is None:
        return
    if isinstance(v, (bytes, bytearray)):
        if bytes(v[:4]).startswith(MAGIC) or bytes(v[:3]) == b"\xff\xd8\xff":
            yield bytes(v)
    elif isinstance(v, dict):
        if isinstance(v.get("bytes"), (bytes, bytearray)):
            yield bytes(v["bytes"])
        else:
            for x in v.values():
                yield from _image_payloads(x, depth + 1)
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from _image_payloads(x, depth + 1)


def _table_batches(path: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    if path.suffix.lower() == ".parquet":
        yield from pq.ParquetFile(path).iter_batches(batch_size=128)
        return
    with open(path, "rb") as f:
        try:
            reader = pa.ipc.open_stream(f)
        except pa.ArrowInvalid:
            f.seek(0)
            reader = pa.ipc.open_file(f)
            for i in range(reader.num_record_batches):
                yield reader.get_batch(i)
            return
        yield from reader


def _table_image_bytes(path: Path):
    offset = 0
    for batch in _table_batches(path):
        for col, values in batch.to_pydict().items():
            for i, v in enumerate(values):
                for j, data in enumerate(_image_payloads(v)):
                    yield col, offset + i, j, data
        offset += batch.num_rows


def table_schema(path: Path) -> list[str]:
    """Column names and Arrow types only (never cell contents), to locate image columns."""
    batch = next(iter(_table_batches(path)), None)
    return [] if batch is None else [f"{f.name}: {f.type}" for f in batch.schema]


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
    elif suf in (".parquet", ".arrow"):
        for col, row_i, j, data in _table_image_bytes(path):
            yield f"{path.name}:{col}:{row_i}:{j}", _open(data)
    elif suf in (".tar",) or path.name.endswith((".tar.gz", ".tgz")):
        import tarfile
        with tarfile.open(path) as t:
            for m in t.getmembers():
                if m.isfile() and Path(m.name).suffix.lower() in IMG_EXT:
                    yield f"{path.name}:{m.name}", _open(t.extractfile(m).read())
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
        if stats["images"] == 0:                     # diagnostics: file types and column schemas only, no content
            stats["file_types"] = sorted({p.suffix.lower() or p.name for p in local.rglob("*") if p.is_file()})
            stats["schemas"] = {p.name: table_schema(p) for p in files if p.suffix.lower() in (".parquet", ".arrow")}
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
    ap.add_argument("--set", required=True, choices=sorted(REFERENCE_SETS) + sorted(TEST_SPLIT_SETS) + ["mmbu_dev"])
    a = ap.parse_args(argv)
    if a.set == "mmbu_dev":
        res = build_dev()
    elif a.set in TEST_SPLIT_SETS:
        res = build_test_split(a.set)
    else:
        res = build_hf(a.set)
    print(res)
    if res["images"] == 0:
        print("warning: no images hashed - check the repo layout / allow_patterns")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
