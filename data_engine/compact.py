"""Compact record cache (feat-014): adapter output stored small enough that raw downloads can be released.

  uv run python -m data_engine.compact <entry_id> [...] [--max-side 1280] [--workers 8] [--force]
  uv run python -m data_engine.compact --all-approved          # every approved entry whose raw files are on disk
  uv run python -m data_engine.compact --report                # per download group: cache coverage vs raw size
  uv run python -m data_engine.compact --verify [<entry_id> ...] # check caches against a fresh adapter run on raw
  uv run python -m data_engine.compact --release-raw [<group> ...] [--dry-run]   # delete raw of verified groups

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
Raw release (standing user OK, 2026-10-11): a group's raw files are deleted only when every approved entry of the group
has a current cache that passed --verify, no entry is pending approval or has a training_hold (a pending check may still
read the raw folder) and the last download deferred nothing.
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


def scale_boxes(boxes, sx: float, sy: float, width: int, height: int) -> list[list[float]]:
    """Boxes in the stored frame. A box that shrinks below 1 px (a 1-px object in a downscaled slice) is kept at 1 x 1 px
    inside the image, so the record stays valid for check_record."""
    out = []
    for x, y, bw, bh in boxes or []:
        w, h = max(1.0, bw * sx), max(1.0, bh * sy)
        out.append([min(x * sx, width - w), min(y * sy, height - h), w, h])
    return out


def compact_record(rec: dict, cache: Path, max_side: int = MAX_SIDE, key: str | None = None) -> dict:
    """Store one record's image (and mask) under `cache`; return the record with cache-relative paths."""
    key = key or hashlib.sha1(rec["relpath"].encode()).hexdigest()[:20]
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
    out["boxes"] = scale_boxes(rec.get("boxes"), sx, sy, nw, nh)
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
    rec, cache, max_side, key = args
    try:
        return compact_record(rec, Path(cache), max_side, key), None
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
    seen = Counter()

    def keyed(rs):                                 # a relpath repeated (e.g. by adapter parts) gets its own files
        for r in rs:
            seen[r["relpath"]] += 1
            n = seen[r["relpath"]] - 1
            yield r, hashlib.sha1((r["relpath"] + (f"#{n}" if n else "")).encode()).hexdigest()[:20]
    jobs = ((r, str(tmp), max_side, k) for r, k in keyed(recs))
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


def _mask_labels(rec: dict) -> list[str]:
    return sorted(set(rec.get("mask_labels") or [sg["label"] for sg in rec.get("segments") or []]))


def _write_manifest(cache: Path, manifest: dict) -> None:
    tmp = cache / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=1))
    tmp.rename(cache / "manifest.json")


def verify(entry: dict, raw_dir: Path, sample: int = 64, seed: int = 0) -> dict:
    """Re-run the adapter on the raw files and check the cache against it: same records (minus the counted unreadable
    files), same split/group/labels, sizes and boxes in the expected scale, and on a sample the pixels (mean abs
    difference) and the mask regions (IoU). The result is stored in the manifest; raw release requires ok == True."""
    import random
    import tempfile
    from data_engine.render import _region_mask, _resize_mask
    cache = compact_root() / entry["id"]
    manifest = json.loads((cache / "manifest.json").read_text())
    problems, examples = Counter(), []
    max_side = manifest.get("max_side", MAX_SIDE)

    def bad(kind: str, rel: str) -> None:
        problems[kind] += 1
        if len(examples) < 10:
            examples.append(f"{kind}: {rel}")
    with tempfile.TemporaryDirectory(dir=compact_root(), prefix=f".verify_{entry['id']}_") as work:
        raw = {r["relpath"]: r for r in iter_dataset(entry, raw_dir, Path(work), Counter(), source="raw")}
        got = {r["relpath"]: r for r in iter_dataset(entry, raw_dir, None, Counter(), source="compact")}
        common = sorted(set(raw) & set(got))
        for rel in common:
            r, c = raw[rel], got[rel]
            for k in ("dataset_id", "split", "group", "official_split", "labels", "box_labels", "count"):
                if r.get(k) != c.get(k):
                    bad(f"field:{k}", rel)
            if _mask_labels(r) != (c.get("mask_labels") or []) and (r.get("mask") or r.get("segments")):
                bad("field:mask_labels", rel)
            with Image.open(r["image"]) as im:
                w0, h0 = im.size
            sc = min(1.0, max_side / max(w0, h0))
            expect = [max(1, round(w0 * sc)), max(1, round(h0 * sc))] if sc < 1.0 else [w0, h0]
            if c["size"] != expect:
                bad("size", rel)
                continue
            sx, sy = expect[0] / w0, expect[1] / h0
            rb = np.array(scale_boxes(r.get("boxes"), sx, sy, expect[0], expect[1]), float).reshape(-1, 4)
            if rb.shape != np.array(c.get("boxes") or [], float).reshape(-1, 4).shape or \
                    not np.allclose(rb, np.array(c.get("boxes") or [], float).reshape(-1, 4), atol=1e-3):
                bad("boxes", rel)
        for rel in random.Random(seed).sample(common, min(sample, len(common))):
            r, c = raw[rel], got[rel]
            a = load_image(c["image"])
            b = load_image(r["image"])
            if b.size != a.size:
                b = b.resize(a.size, Image.LANCZOS)
            if float(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32)).mean()) > 3.0:
                bad("pixels", rel)
            labels = set(_mask_labels(r))
            if labels and (r.get("mask") or r.get("segments")):
                with Image.open(r["image"]) as im:
                    raw_size = im.size
                r0 = _resize_mask(_region_mask(r, labels, raw_size), a.size)
                r1 = _region_mask(c, labels, a.size)
                union = (r0 | r1).sum()
                if union and (r0 & r1).sum() / union < 0.98:
                    bad("mask_iou", rel)
    missing, extra = len(set(raw) - set(got)), len(set(got) - set(raw))
    result = {"ok": not problems and extra == 0 and missing == manifest.get("n_errors", 0),
              "raw_records": len(raw), "cache_records": len(got), "missing_in_cache": missing, "extra_in_cache": extra,
              "n_errors": manifest.get("n_errors", 0), "problems": dict(problems), "examples": examples,
              "sampled": min(sample, len(common)), "raw_fingerprint": raw_fingerprint(Path(raw_dir)),
              "code_hash": compact_code_hash(entry), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    manifest["verified"] = result
    _write_manifest(cache, manifest)
    return result


def _group_entries(entries: dict, raw_root: Path) -> dict[str, list[str]]:
    from data_engine.download import raw_dir
    groups: dict[str, list[str]] = {}
    for eid, e in entries.items():
        groups.setdefault(raw_dir(e, raw_root).name, []).append(eid)
    return groups


def cache_state(entry: dict, raw: Path) -> str:
    mf = compact_root() / entry["id"] / "manifest.json"
    m = json.loads(mf.read_text()) if mf.exists() else None
    if m is None:
        return "missing"
    if m.get("config_hash") != compact_config_hash(entry):
        return "stale-config"
    if m.get("code_hash") != compact_code_hash(entry):
        return "stale-code"
    fp = raw_fingerprint(raw) if raw_available(raw) else None
    if fp is not None and m.get("raw_fingerprint") != fp:
        return "stale-raw"
    v = m.get("verified") or {}
    verified = v.get("ok") and v.get("code_hash") == m.get("code_hash") and (fp is None or v.get("raw_fingerprint") == fp)
    return f"{'verified' if verified else 'ok'} ({m['records']} records, {m['n_errors']} errors, {m['bytes'] / 1e9:.2f} GB)"


def out_of_scope(entry: dict) -> bool:
    """An entry whose split.use is empty yields no records (e.g. labels only in an official val split, out of scope since
    the 2026-10-19 training-splits rule): it has no cache and does not hold back its group's raw release."""
    split = entry.get("split") or {}
    return "use" in split and not split["use"]


def usable_cache(entry: dict, raw: Path) -> bool:
    """Does iter_dataset (source "auto") serve this entry from its compact cache? Same rule: the config hash must match,
    and the cache is used when code and raw are unchanged or when the raw files are gone (a stale-code cache of a
    released group is still what every shard build reads). Shard rounds select entries with this, not 'verified'."""
    mf = compact_root() / entry["id"] / "manifest.json"
    if not mf.exists():
        return False
    m = json.loads(mf.read_text())
    if m.get("config_hash") != compact_config_hash(entry):
        return False
    if not raw_available(raw):
        return True
    return m.get("code_hash") == compact_code_hash(entry) and m.get("raw_fingerprint") == raw_fingerprint(raw)


def report(entries: dict, raw_root: Path, ledger: dict | None = None) -> list[dict]:
    """Per download group with raw files on disk: are all its approved entries cached (and verified)?"""
    rows = []
    for g, ids in sorted(_group_entries(entries, raw_root).items()):
        rd = raw_root / g
        if not raw_available(rd):
            continue
        use = [eid for eid in sorted(ids) if (ledger is None or (ledger.get(eid) or {}).get("status") == "approved")
               and not out_of_scope(entries[eid])]
        state = {eid: cache_state(entries[eid], rd) for eid in use}
        rows.append({"group": g, "raw_gb": round(_du(rd) / 1e9, 2), "entries": state,
                     "all_cached": bool(state) and all(v.startswith(("ok", "verified")) for v in state.values()),
                     "all_verified": bool(state) and all(v.startswith("verified") for v in state.values())})
    return rows


def release_raw(group: str, entries: dict, ledger: dict, raw_root: Path, dry_run: bool = False) -> dict:
    """Delete a download group's raw files (standing user OK, 2026-10-11) when every approved entry of the group has a
    current, verified cache, no entry is pending approval or has a training_hold, and the last download left nothing
    deferred or human-only. download_log.jsonl stays; a RAW_RELEASED marker records what was released.
    A training_hold (any entry of the group, whatever its ledger status or scope) means a check is still pending, and its
    inputs can live in the raw folder (e.g. raw/lizard/_derived/crop_check/query_features.npz, rebuilt from the release),
    so the group's raw files stay until every hold is lifted."""
    from data_engine.adapters.core import RAW_RELEASED
    ids = _group_entries(entries, raw_root).get(group, [])
    status = {eid: (ledger.get(eid) or {}).get("status") for eid in ids}
    rd = raw_root / group
    refuse = []
    if not raw_available(rd):
        refuse.append("raw not available (already released or empty)")
    if any(v == "pending" for v in status.values()):
        refuse.append("an entry of the group is pending approval")
    held = sorted(eid for eid in ids if entries[eid].get("training_hold"))
    if held:
        refuse.append(f"training_hold on {', '.join(held)}: a pending check may still need the raw files")
    skipped = sorted(eid for eid, v in status.items() if v == "approved" and out_of_scope(entries[eid]))
    approved = sorted(eid for eid, v in status.items() if v == "approved" and eid not in skipped)
    if not approved:
        refuse.append("no approved entry")
    log = rd / "download_log.jsonl"
    last = json.loads(log.read_text().strip().splitlines()[-1]) if log.exists() and log.read_text().strip() else {}
    if last.get("deferred") or last.get("human_actions") or last.get("error"):
        refuse.append("last download has deferred refs, human actions or an error")
    if last.get("event") == "start":            # data_engine.download: a run still going, or one that was killed
        refuse.append("last download run has no end line (still running, or killed)")
    if not refuse:
        for eid in approved:
            state = cache_state(entries[eid], rd)
            if not state.startswith("verified"):
                refuse.append(f"{eid}: {state}")
    info = {"group": group, "entries": approved, "out_of_scope": skipped, "refused": refuse}
    if refuse:
        return info
    freed = _du(rd)
    info.update(freed_gb=round(freed / 1e9, 2), dry_run=dry_run)
    if dry_run:
        return info
    for p in sorted(rd.iterdir()):
        if p.name == "download_log.jsonl":
            continue
        shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()
    (rd / RAW_RELEASED).write_text(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "entries": approved,
                                               "out_of_scope": skipped,
                                               "freed_bytes": freed, "authorization": "user standing OK 2026-10-11"}))
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--all-approved", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--verify", action="store_true", help="verify the given (or all current) caches against raw")
    ap.add_argument("--release-raw", nargs="*", metavar="GROUP", help="release raw of these groups (none: all verified)")
    ap.add_argument("--dry-run", action="store_true")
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
        for row in report(entries, raw_root, ledger):
            print(json.dumps(row))
        return 0
    if a.verify:
        ids = a.ids or [eid for eid in sorted(entries) if (compact_root() / eid / "manifest.json").exists()
                        and raw_available(raw_dir(entries[eid], raw_root))
                        and cache_state(entries[eid], raw_dir(entries[eid], raw_root)).startswith("ok")]
        for eid in ids:
            try:
                res = verify(entries[eid], raw_dir(entries[eid], raw_root))
                print(json.dumps({"dataset_id": eid, **{k: res[k] for k in ("ok", "raw_records", "cache_records",
                                  "missing_in_cache", "n_errors", "problems", "examples")}}), flush=True)
            except Exception as e:
                print(json.dumps({"dataset_id": eid, "error": f"{type(e).__name__}: {str(e)[:300]}"}), flush=True)
        return 0
    if a.release_raw is not None:
        groups = a.release_raw or [row["group"] for row in report(entries, raw_root, ledger) if row["all_verified"]]
        for g in groups:
            print(json.dumps(release_raw(g, entries, ledger, raw_root, a.dry_run)), flush=True)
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
