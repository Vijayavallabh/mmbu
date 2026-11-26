"""Colocalization Benchmark Source (CBS) adapter (registry cbs_colocalization, CC BY-NC-SA, approved 2026-10-31).

Layout (downloaded 2026-11-26 by data_engine.download; fetch_config cbs_colocalization.extract.exclude keeps the macOS
.DS_Store / __MACOSX members off disk):
  /home/prachh/work/mmbu/raw/cbs_colocalization/CBS001<P>M-CBS010<P>M/CBS<NNN><P>M.tiff   P in RG | RB | GB
  30 files, each 1024 x 1024 uncompressed 8-bit RGB (one IFD); the plane outside the colour pair is all zero.
Checked on the download (registry adapter_args.checks): (a) ten members per set, 001-010; (b) the three colour versions
of one simulation share their single-channel planes exactly (red of RGM == red of RBM, green of RGM == green of GBM,
blue of RBM == blue of GBM, pixel-identical for all ten levels), so group = the simulation number CBS<NNN>
(group_from) and holdout_frac 0: each degree of colocalization has exactly one simulation (no MSV-ID items).

Records: one per TIFF, decided from the path alone (file_regex), label = label_values[NNN] (the degree of
colocalization of the Downloads page tables), the whole merged image (no tiles: a crop's local colocalization deviates
from the simulation's pre-defined value). There is no official split: every record is official 'train'.
adapter_args.exclude_cases (simulation numbers) are skipped before any file is opened; they come from the hash sweep.

Hash sweep (registry adapter_args.decontam; prostate_aec's sweep is the model):
  uv run python -m data_engine.adapters.custom.cbs_colocalization --hash-sweep
hashes, on the candidate side of data_engine.decontam (hash_image(..., reference=False)[0], as the Deduper does), every
image whole, its 2 x 2 and 4 x 4 grid tiles (both in all eight orientations), and dense square crops of 128, 192, 256,
384, 512 and 768 px at a stride of 1/8 of the crop (displayed orientation), and matches them with RefIndex.match (the
Deduper's rule) against ALL reference sets (refused when one that build_shards requires is missing). Only counts are
written, to /home/prachh/work/mmbu/logs/hash_sweep/cbs_colocalization_<time>.json. Every simulation number with any hit
is then listed by hand in adapter_args.exclude_cases (all three colour versions of that simulation are dropped).
"""
from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

REF_DIR = Path("/home/prachh/work/mmbu/reference_hashes")
LOG_DIR = Path("/home/prachh/work/mmbu/logs/hash_sweep")
CROP_SIZES = (128, 192, 256, 384, 512, 768)
ORIENTATIONS = ("displayed", "rot90", "rot180", "rot270", "flip_lr", "flip_ud", "transpose", "transverse")
MAX_WORKERS = 6


def _members(ctx: Context) -> list[tuple[Path, str, str, str]]:
    """(path, relpath, simulation number NNN, colour pair) of every file matching file_regex, path order."""
    rx = re.compile(ctx.args["file_regex"])
    out = []
    for path in sorted(ctx.raw.glob("CBS*/*.tiff")):
        rel = path.relative_to(ctx.raw).as_posix()
        m = rx.match(rel)
        if not m:
            ctx.stats["skip:unmatched_name"] += 1
            continue
        out.append((path, rel, m["n"], m["pair"]))
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    assert_not_quarantined(ctx.raw)
    a = ctx.args
    values = {str(k).zfill(3): v for k, v in (a.get("label_values") or {}).items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if set(values.values()) != natives:
        raise AdapterError(f"label_values {sorted(values.values())} must be exactly the registry natives")
    exclude = {str(c).zfill(3) for c in a.get("exclude_cases") or []}
    members = _members(ctx)
    per_pair = Counter(p for _, _, _, p in members)
    if a.get("expected_files") is not None and len(members) != int(a["expected_files"]):
        raise AdapterError(f"{len(members)} CBS files on disk, adapter_args.expected_files is {a['expected_files']}")
    for path, rel, n, pair in members:
        if n not in values:
            raise AdapterError(f"{rel}: simulation number {n} has no label_values entry")
        split = ctx.official_split(rel)
        if not ctx.usable(split):
            continue
        if n in exclude:
            ctx.stats["skip:excluded_case_hash_sweep"] += 1
            continue
        g = ctx.group(rel)
        if g != n:
            raise AdapterError(f"group_from gave {g!r} for {rel}, expected the simulation number {n}")
        with Image.open(path) as im:
            size, mode = im.size, im.mode
        if mode != "RGB":
            raise AdapterError(f"{rel}: mode {mode}, expected 8-bit RGB")
        ctx.stats[f"records:{pair}"] += 1
        rec = ctx.record(path, rel, split, labels=[values[n]], size=list(size))
        rec.update(colour_pair=pair, simulation=f"CBS{n}")
        yield rec
    ctx.stats["files_per_pair"] = len(per_pair)


# ---- hash sweep ---------------------------------------------------------------------------------------------------------
def orient(a: np.ndarray, name: str) -> np.ndarray:
    return {"displayed": lambda x: x, "rot90": lambda x: np.rot90(x, 1), "rot180": lambda x: np.rot90(x, 2),
            "rot270": lambda x: np.rot90(x, 3), "flip_lr": np.fliplr, "flip_ud": np.flipud,
            "transpose": lambda x: np.swapaxes(x, 0, 1), "transverse": lambda x: np.rot90(np.swapaxes(x, 0, 1), 2)}[name](a)


def crop_boxes(width: int, height: int) -> list[tuple[str, int, int, int]]:
    """(kind, x, y, size): the whole image, 2 x 2 and 4 x 4 grid tiles, and dense crops (stride = size // 8)."""
    out = [("whole", 0, 0, min(width, height))]
    for k in (2, 4):
        s = min(width, height) // k
        out += [(f"grid{k}", i * s, j * s, s) for j in range(k) for i in range(k)]
    for s in CROP_SIZES:
        if s > min(width, height):
            continue
        st = max(1, s // 8)
        xs = sorted(set(list(range(0, width - s + 1, st)) + [width - s]))
        ys = sorted(set(list(range(0, height - s + 1, st)) + [height - s]))
        out += [(f"crop{s}", x, y, s) for y in ys for x in xs]
    return out


def sweep_file(path: str) -> dict:
    from data_engine.decontam.hashing import hash_image
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"))
    h, w = a.shape[:2]
    kinds, ph, dh, lh = [], [], [], []
    for kind, x, y, s in crop_boxes(w, h):
        sub = a[y:y + s, x:x + s] if kind != "whole" else a
        for o in (ORIENTATIONS if kind in ("whole", "grid2", "grid4") else ("displayed",)):
            _, p_, d_, l_ = hash_image(Image.fromarray(np.ascontiguousarray(orient(sub, o))), reference=False)[0]
            kinds.append(f"{kind}:{o}")
            ph.append(p_)
            dh.append(d_)
            lh.append(l_)
    return {"path": path, "kinds": kinds, "ph": np.array(ph, np.uint64), "dh": np.array(dh, np.uint64), "lh": np.stack(lh)}


def hash_sweep(entry: dict, raw: Path, ref_dir: Path = REF_DIR, workers: int = MAX_WORKERS) -> dict:
    from data_engine.build_shards import required_reference_sets
    from data_engine.decontam import index as dedup
    refs = sorted(Path(ref_dir).glob("*.npz"))
    missing = sorted(required_reference_sets() - {p.stem for p in refs})
    if missing:
        raise AdapterError(f"cbs hash sweep: reference hashes missing for {missing}; a partial sweep is refused")
    index = dedup.RefIndex.load(refs)
    ctx = Context(entry, Path(raw), Path(raw), entry.get("adapter_args") or {})
    assert_not_quarantined(ctx.raw)
    members = _members(ctx)
    per_case: dict[str, dict] = {}
    with ProcessPoolExecutor(max(1, min(MAX_WORKERS, workers))) as ex:
        for (path, rel, n, pair), res in zip(members, ex.map(sweep_file, [str(m[0]) for m in members])):
            hit_kinds: Counter = Counter()
            sets: Counter = Counter()
            for s in range(0, len(res["kinds"]), 1024):
                e = s + 1024
                for i, m in enumerate(index.match(res["ph"][s:e], res["dh"][s:e], res["lh"][s:e]), start=s):
                    if m:
                        hit_kinds[res["kinds"][i].split(":")[0]] += 1
                        sets.update(sorted(set(index.ref_set[m].tolist())))
            d = index.long_distances(res["lh"][:1])                 # the whole image, displayed orientation only
            mind = float(np.minimum(d, 1.0 - d).min())
            c = per_case.setdefault(f"CBS{n}", {"images": 0, "hashes": 0, "hit_hashes": 0, "hit_kinds": Counter(),
                                                "hit_by_reference_set": Counter(), "min_distance_whole": 1.0})
            c["images"] += 1
            c["hashes"] += len(res["kinds"])
            c["hit_hashes"] += sum(hit_kinds.values())
            c["hit_kinds"].update(hit_kinds)
            c["hit_by_reference_set"].update(sets)
            c["min_distance_whole"] = round(min(c["min_distance_whole"], mind), 4)
    for c in per_case.values():
        c["hit_kinds"], c["hit_by_reference_set"] = dict(c["hit_kinds"]), dict(c["hit_by_reference_set"])
    names, counts = np.unique(index.ref_set, return_counts=True)
    return {"entry": entry["id"], "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "match_rule": {"long_t": dedup.LONG_T, "p_exact": dedup.P_EXACT, "d_exact": dedup.D_EXACT},
            "reference_sets": {str(k): int(v) for k, v in zip(names, counts)},
            "crops": {"sizes": list(CROP_SIZES), "stride": "size // 8", "grid": [2, 4],
                      "orientations_whole_and_grid": list(ORIENTATIONS)},
            "files": len(members), "hashes": sum(c["hashes"] for c in per_case.values()),
            "hit_cases": sorted(k for k, c in per_case.items() if c["hit_hashes"]),
            "excluded_in_registry": sorted(f"CBS{str(c).zfill(3)}" for c in (entry.get("adapter_args") or {}).get("exclude_cases") or []),
            "per_case": per_case}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m data_engine.adapters.custom.cbs_colocalization")
    ap.add_argument("--hash-sweep", action="store_true", help="run the sweep (the only action)")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if not a.hash_sweep:
        ap.error("nothing to do: pass --hash-sweep")
    from data_engine.download import raw_dir
    from data_engine.registry.ledger import load_entries
    entry = load_entries()["cbs_colocalization"]
    rep = hash_sweep(entry, raw_dir(entry), workers=a.workers)
    out = Path(a.out) if a.out else LOG_DIR / f"cbs_colocalization_{time.strftime('%Y%m%dT%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=int))
    print(json.dumps({k: rep[k] for k in ("files", "hashes", "hit_cases", "excluded_in_registry")}))
    print(out)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    raise SystemExit(main())
