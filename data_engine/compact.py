"""Compact record cache (feat-014): adapter output stored small enough that raw downloads can be released.

  uv run python -m data_engine.compact <entry_id> [...] [--max-side 1280] [--workers 8] [--force]
  uv run python -m data_engine.compact --all-approved          # every approved entry whose raw files are on disk
  uv run python -m data_engine.compact --report                # per download group: cache coverage vs raw size

For one registry entry, every record its adapter yields (usable splits only: official TEST items are never read) is
stored under /home/prachh/work/mmbu/compact/<entry_id>/ (MMBU_COMPACT_ROOT overrides):
  images/<key>.png|.jpg  the image as every consumer sees it (render.load_image: 8-bit, 16-bit windowed, RGBA
                         flattened), longest side <= max_side (harness_view native_max_side, so no view the pipeline
                         can produce loses resolution). Exact source bytes when the source is an 8-bit L/RGB JPEG or PNG
                         that needs no resize; JPEG q95 4:4:4 when a JPEG source is resized; PNG otherwise (L if grey).
  masks/<key>.png        label map at the stored size (NEAREST). Polygon/RLE segments become an instance map whose
                         mask_values map instance ids to labels (8-bit, or 16-bit above 255 instances).
  records.jsonl          the canonical records with image/mask paths relative to the cache (boxes and size in the
                         stored frame; image_source keeps the original path)
  manifest.json          config hash, code hash, counts per split, adapter stats, errors, bytes
The cache is built in <entry_id>.building/ and renamed into place when complete, so a manifest means a whole cache.
data_engine.adapters.core.iter_dataset reads it instead of running the adapter (see its docstring for staleness rules).
Deleting raw files is a separate, human-approved step: --report lists the download groups whose entries are all cached.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from data_engine.adapters.core import (COMPACT_VERSION, compact_code_hash, compact_config_hash, compact_root,
                                       iter_dataset, raw_available, raw_fingerprint)
from data_engine.adapters.masks import segmentation_to_mask
from data_engine.render import load_image

MAX_SIDE = 1280          # data_engine.harness_view.ViewConfig.native_max_side


def _is_gray(img: Image.Image) -> bool:
    a = np.asarray(img)
    return a.ndim == 2 or (np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 1], a[..., 2]))


def _save_mask(lm: np.ndarray, path: Path) -> None:
    if lm.min(initial=0) < 0 or lm.max(initial=0) > 65535:
        raise ValueError(f"label map values outside 0..65535: {path.name}")
    Image.fromarray(lm.astype(np.uint8 if lm.max(initial=0) <= 255 else np.uint16)).save(path)


def compact_record(rec: dict, cache: Path, max_side: int = MAX_SIDE) -> dict:
    """Store one record's image (and mask) under `cache`; return the record with cache-relative paths."""
    key = hashlib.sha1(rec["relpath"].encode()).hexdigest()[:20]
    src = Path(rec["image"])
    with Image.open(src) as probe:
        fmt, mode = probe.format, probe.mode
    img = load_image(src)                          # also proves the file decodes completely
    w0, h0 = img.size
    s = min(1.0, max_side / max(w0, h0))
    nw, nh = (max(1, round(w0 * s)), max(1, round(h0 * s))) if s < 1.0 else (w0, h0)
    if s == 1.0 and fmt in ("JPEG", "PNG") and mode in ("L", "RGB"):
        rel = f"images/{key}{'.jpg' if fmt == 'JPEG' else '.png'}"
        shutil.copyfile(src, cache / rel)
    else:
        if s < 1.0:
            img = img.resize((nw, nh), Image.LANCZOS)
        if _is_gray(img):
            img = img.convert("L")
        if fmt == "JPEG":
            rel = f"images/{key}.jpg"
            img.save(cache / rel, format="JPEG", quality=95, subsampling=0)
        else:
            rel = f"images/{key}.png"
            img.save(cache / rel, format="PNG")
    out = dict(rec)
    out.update(image=rel, image_source=str(src), size=[nw, nh])
    sx, sy = nw / w0, nh / h0
    out["boxes"] = [[x * sx, y * sy, bw * sx, bh * sy] for x, y, bw, bh in rec.get("boxes") or []]
    lm, values = None, rec.get("mask_values")
    if rec.get("mask"):
        lm = np.asarray(Image.open(rec["mask"]))
    elif rec.get("segments"):
        lm = np.zeros((h0, w0), np.int32)
        values = {}
        for i, seg in enumerate(rec["segments"], 1):
            m = segmentation_to_mask(seg["segmentation"], w0, h0)
            if m.shape != lm.shape:
                m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((w0, h0), Image.NEAREST)) > 127
            lm[m] = i
            values[str(i)] = seg["label"]
        out["mask_labels"] = rec.get("mask_labels") or sorted({sg["label"] for sg in rec["segments"]})
    if lm is not None:
        if lm.ndim != 2:
            raise ValueError(f"mask is not a 2-D label map: {rec.get('mask')}")
        if (lm.shape[1], lm.shape[0]) != (nw, nh):
            lm = np.asarray(Image.fromarray(lm.astype(np.int32)).resize((nw, nh), Image.NEAREST))
        mrel = f"masks/{key}.png"
        _save_mask(lm, cache / mrel)
        out.update(mask=mrel, mask_values=values, segments=None)
    return out


def _job(args) -> tuple[dict | None, str | None]:
    rec, cache, max_side = args
    try:
        return compact_record(rec, Path(cache), max_side), None
    except Exception as e:                         # one unreadable file must not kill a dataset; it is counted
        return None, f"{type(e).__name__}: {str(e)[:160]} [{rec.get('relpath')}]"


def _du(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def build(entry: dict, raw_dir: Path, max_side: int = MAX_SIDE, workers: int = 8, force: bool = False) -> dict:
    root = compact_root()
    final, tmp = root / entry["id"], root / f"{entry['id']}.building"
    mf = final / "manifest.json"
    config_hash, code_hash = compact_config_hash(entry), compact_code_hash(entry)
    if not raw_available(Path(raw_dir)):
        raise SystemExit(f"{entry['id']}: raw files not available in {raw_dir}; cannot (re)build its compact cache")
    fingerprint = raw_fingerprint(Path(raw_dir))
    if mf.exists() and not force:
        old = json.loads(mf.read_text())
        if (old.get("config_hash"), old.get("code_hash"), old.get("raw_fingerprint")) == (config_hash, code_hash, fingerprint):
            return {"dataset_id": entry["id"], "status": "up to date", "records": old.get("records")}
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        return _build(entry, Path(raw_dir), max_side, workers, final, tmp, config_hash, code_hash, fingerprint)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _build(entry, raw_dir, max_side, workers, final, tmp, config_hash, code_hash, fingerprint) -> dict:
    (tmp / "images").mkdir(parents=True)
    (tmp / "masks").mkdir()
    stats, errors, splits = Counter(), [], Counter()
    t0 = time.time()
    recs = iter_dataset(entry, raw_dir, tmp / "work", stats, source="raw")
    jobs = ((r, str(tmp), max_side) for r in recs)
    n = 0
    with open(tmp / "records.jsonl", "w") as f:
        if workers > 1:
            ex = ProcessPoolExecutor(workers)
            results = ex.map(_job, jobs, chunksize=16)
        else:
            ex, results = None, map(_job, jobs)
        try:
            for out, err in results:
                if err:
                    errors.append(err)
                    continue
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
                splits[out["split"]] += 1
                n += 1
        finally:
            if ex is not None:
                ex.shutdown()
    shutil.rmtree(tmp / "work", ignore_errors=True)        # derived slices/masks now live in the cache
    if n == 0:                                             # an empty cache would shadow data downloaded later
        raise RuntimeError(f"adapter yielded no records (stats {dict(stats)}); nothing cached")
    manifest = {"dataset_id": entry["id"], "version": COMPACT_VERSION, "config_hash": config_hash,
                "code_hash": code_hash, "raw_fingerprint": fingerprint, "max_side": max_side, "records": n,
                "splits": dict(splits),
                "n_errors": len(errors), "errors": errors[:50], "adapter_stats": dict(stats),
                "bytes": _du(tmp), "raw_dir": str(raw_dir), "seconds": round(time.time() - t0, 1),
                "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1))
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    return {k: manifest[k] for k in ("dataset_id", "records", "splits", "n_errors", "bytes", "seconds")}


def report(entries: dict, raw_root: Path) -> list[dict]:
    """Per download group with raw files on disk: are all its entries cached with current hashes?"""
    from data_engine.download import raw_dir
    groups: dict[str, list[str]] = {}
    for eid, e in entries.items():
        groups.setdefault(raw_dir(e, raw_root).name, []).append(eid)
    rows = []
    for g, ids in sorted(groups.items()):
        rd = raw_root / g
        if not raw_available(rd):
            continue
        state = {}
        for eid in sorted(ids):
            mf = compact_root() / eid / "manifest.json"
            m = json.loads(mf.read_text()) if mf.exists() else None
            if m is None:
                state[eid] = "missing"
            elif m.get("config_hash") != compact_config_hash(entries[eid]):
                state[eid] = "stale-config"
            elif m.get("code_hash") != compact_code_hash(entries[eid]):
                state[eid] = "stale-code"
            elif m.get("raw_fingerprint") != raw_fingerprint(rd):
                state[eid] = "stale-raw"
            else:
                state[eid] = f"ok ({m['records']} records, {m['n_errors']} errors, {m['bytes'] / 1e9:.2f} GB)"
        rows.append({"group": g, "raw_gb": round(_du(rd) / 1e9, 2), "entries": state,
                     "all_cached": all(v.startswith("ok") for v in state.values())})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--all-approved", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--raw-root", default="/home/prachh/work/mmbu/raw")
    ap.add_argument("--max-side", type=int, default=MAX_SIDE)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    from data_engine.download import raw_dir
    from data_engine.registry.ledger import load_entries, load_ledger
    entries, ledger = load_entries(), load_ledger()
    raw_root = Path(a.raw_root)
    if a.report:
        for row in report(entries, raw_root):
            print(json.dumps(row))
        return 0
    ids = list(a.ids)
    if a.all_approved:
        ids += [eid for eid in sorted(entries) if (ledger.get(eid) or {}).get("status") == "approved"
                and raw_available(raw_dir(entries[eid], raw_root)) and eid not in ids]
    for eid in ids:
        if (ledger.get(eid) or {}).get("status") != "approved":
            raise SystemExit(f"{eid}: ledger row not approved")
        try:
            print(json.dumps(build(entries[eid], raw_dir(entries[eid], raw_root), a.max_side, a.workers, a.force)),
                  flush=True)
        except Exception as e:                     # keep going with the other entries; the failure is reported
            print(json.dumps({"dataset_id": eid, "error": f"{type(e).__name__}: {str(e)[:300]}"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
