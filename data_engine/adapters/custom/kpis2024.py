"""KPIs 2024 adapter (registry entries kpis2024_glomeruli and kpis2024_mouse_model, download_group kpis2024; CC BY-NC-SA).

Layout (verified 2026-11-28 on the extracted Training_Data_Task1_patch_level.zip, 10,662 members, fetch_config kpis2024):
  <raw>/train/<group>/<case>/img/<prefix>_<index>_<x>_<y>_img.jpg     2048 x 2048 RGB JPEG patches (5,331)
  <raw>/train/<group>/<case>/mask/<prefix>_<index>_<x>_<y>_mask.jpg   2048 x 2048 grey JPEG glomerulus masks (0 / 255
                                                                     with JPEG noise; foreground >= mask_threshold)
  group = 56Nx | DN | NEP25 | normal; case = the 30 training WSIs of the Synapse listing (adapter_args.train_cases: 5 per
  group, NEP25 5 mice x sections _01-_03). The prefix is the case id in one of the release's spellings ('56Nx_12_171',
  'DN_11_370', '11-358', '08_471_02', 'normal_F2'); <x>, <y> are the patch's top-left in its slide, on a 1024 px grid.
Everything under train/ is official TRAINING data (the archive holds nothing else); the guard refuses, before any image is
read, a path naming a validation or testing case (adapter_args.held_out_cases, either spelling, digit-anchored), a
never_open name (validation / testing folders or archives, Task2_WSI_level), an unknown group or case folder, a patch name
that does not parse, a patch without its mask, or a patch count other than expected_patches.

Cells. Patches of one slide overlap by half on the 1024 px grid, and the overlapping parts are the same pixels (checked
2026-11-28 at 1/8 scale: every overlapping pair of 29 cases agrees exactly). A record is therefore one 1024 x 1024 cell of
that grid, reduced 2x by a box filter to 512 x 512 px (tiling.cell / tiling.reduce): each part of a slide is used once,
glomeruli span about 110-170 px (median profile diameters at full resolution: normal 226, NEP25 231, DN 313, 56Nx 337
px), and the 512 px record is what the 512 px training render shows, without a further resize. The files carry no pixel
size; normal and NEP25 glomeruli have the same size in pixels, so all groups share one scale and no per-group resampling
is applied (the larger 56Nx and DN glomeruli are the hypertrophy of those models). Case 08_368_02 mixes patches of three
coordinate frames (its overlaps disagree): a cell position whose candidate views disagree (mean absolute grey difference
above tiling.agree_mad at 1/8 scale) yields one cell per agreeing cluster ('version'), so no tissue is merged with other
tissue. Each cell is cut from the smallest-named patch of its cluster. Cells with black padding (pixels whose channels
are all below 12, from unscanned slide areas) above tiling.pad_max_frac are dropped.

Masks: the cell's mask (>= mask_threshold) is reduced 2x (2 x 2 mean >= 0.5); 8-connected components of at least
tiling.min_area px are glomeruli, smaller specks are removed. Records (mode glomeruli): cells with >= 1 glomerulus; label
map 0 / 1 (mask_values {'1': 'glomerulus'}), one box per component, count = number of components when none touches the
border (else None: counting is then not asked), detection_ok when there are at most max_detection_boxes. Records (mode
mouse_model): cells with tissue (saturation > 24 or grey < 170, not black) >= tiling.tissue_min_frac; per mouse at most
max_per_mouse, cells with a whole glomerulus first, then by a hash of the cell key; label = the group folder through
label_values (an unlisted folder stops the adapter). A cell without a glomerulus and below tissue_min_frac is not written.

Groups and holdout: group = the mouse, i.e. the case id in the Synapse spelling with the NEP25 section suffix removed
(08_368_02 -> 08-368; 12_116 -> 12-116; normal_F1), so the three sections of one kidney stay together (20 groups). Cells
of different mice that look alike (32 px grey thumbnails of cells with tissue >= near_dup.min_tissue, root mean square
difference <= near_dup.max_rms) join their mice into one group (union-find); a linked cluster whose cells come from
different group folders is a conflicting-label cluster: its cells are dropped from both entries and counted. The train /
holdout side is core's group hash keyed by the download group, so both entries hold out the same mice.

Derived files (written once, reused while this module's source, the tiling parameters and the patch files are unchanged):
  <raw>/_derived/kpis2024/<tiling hash>/cells/<case>/<case>__x<X>_y<Y>_v<k>.jpg   (JPEG q95 4:4:4) and .png label maps
  <raw>/_derived/kpis2024/<tiling hash>/cases/<case>.json                          (cell fields, thumbnails, stats)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.tcga_common import atomic_save, atomic_write_text, run_pool, workers_arg
from data_engine.guard import assert_not_quarantined

PATCH = re.compile(r"^(?P<prefix>.+?)_(?P<idx>\d+)_(?P<x>\d+)_(?P<y>\d+)_img\.jpg$")
EIGHT = np.ones((3, 3), dtype=bool)
CACHE_VERSION = 1
CODE_DIGEST = hashlib.sha1(Path(__file__).read_bytes()).hexdigest()   # any edit of this module invalidates the caches
DRAFT = 8                                                               # 1/8-scale JPEG draft decode for cell agreement
PATCH_PX = 2048
TILING_DEFAULTS = {"cell": 1024, "reduce": 2, "mask_threshold": 128, "min_area": 400, "agree_mad": 1.0,
                   "pad_max_frac": 0.005, "tissue_min_frac": 0.6, "jpeg_quality": 95}
NEAR_DUP_DEFAULTS = {"thumb": 32, "max_rms": 6.0, "min_tissue": 0.25}


# ---- names, guards, groups -------------------------------------------------------------------------------------------
def held_out_pattern(cases) -> re.Pattern:
    """A path component naming a validation / testing case, in either spelling (12-173 or 12_173), not inside a longer
    number (the coordinates '_13312_17408_' do not name case 12-174), plus the normal_M* mice."""
    alts = []
    for c in cases:
        if re.fullmatch(r"\d{2}[-_]\d{3}", c):
            a, b = c[:2], c[3:]
            alts.append(rf"(?<!\d){a}[-_]{b}(?!\d)")
        else:
            alts.append(rf"(?<![A-Za-z0-9]){re.escape(c)}(?![A-Za-z0-9])")
    return re.compile("|".join(alts)) if alts else re.compile(r"(?!x)x")


def mouse_of(case: str) -> str:
    """Mouse id (Synapse spelling) of a case folder: '08_368_02' -> '08-368', '12_116' -> '12-116', 'normal_F1' as is."""
    m = re.fullmatch(r"(\d{2})[-_](\d{3})(?:_(\d{2}))?", case)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    if re.fullmatch(r"normal_F\d+", case):
        return case
    raise AdapterError(f"case folder {case!r} has no known mouse-id form")


def _tiling(a: dict) -> dict:
    t = {**TILING_DEFAULTS, **(a.get("tiling") or {})}
    if PATCH_PX % int(t["cell"]) or int(t["cell"]) % int(t["reduce"]):
        raise AdapterError(f"tiling.cell must divide {PATCH_PX} and be divisible by tiling.reduce: {t}")
    return {k: (int(v) if k in ("cell", "reduce", "mask_threshold", "min_area", "jpeg_quality") else float(v))
            for k, v in t.items()}


def guard_tree(raw: Path, a: dict) -> None:
    """Refuse the raw tree (names only, nothing opened) when it holds validation / testing / WSI-level material."""
    held = held_out_pattern(a.get("held_out_cases") or [])
    never = [s for s in a.get("never_open") or [] if s]
    for dirpath, dirnames, filenames in os.walk(raw):
        rel_dir = Path(dirpath).relative_to(raw)
        if rel_dir.parts[:1] == ("_derived",):
            dirnames[:] = []
            continue
        for name in list(dirnames) + filenames:
            rel = (rel_dir / name).as_posix()
            if any(s in rel for s in never):
                raise AdapterError(f"never_open material on disk: {rel!r} (validation, testing or WSI-level data)")
            if held.search(name):
                raise AdapterError(f"a validation / testing case is on disk: {rel!r}")


def list_patches(raw: Path, a: dict, stats: Counter) -> dict[tuple[str, str], list[tuple[str, int, int]]]:
    """{(group, case): [(patch file name, x, y), ...]} after the layout checks; nothing is decoded."""
    train = raw / "train"
    if not train.is_dir():
        raise AdapterError(f"{train} missing: extract the training archive first (data_engine.download --local)")
    allowed = {g: set(cs) for g, cs in (a.get("train_cases") or {}).items()}
    if not allowed:
        raise AdapterError("adapter_args.train_cases is required (group -> training case folders)")
    top = sorted(p.name for p in raw.iterdir() if p.name not in ("_downloads", "_derived", "download_log.jsonl"))
    if top != ["train"]:
        raise AdapterError(f"unexpected top-level entries in {raw}: {top}")
    found: dict[tuple[str, str], list] = {}
    for gdir in sorted(train.iterdir()):
        if not gdir.is_dir() or gdir.name not in allowed:
            raise AdapterError(f"unknown group folder {gdir.relative_to(raw)}")
        for cdir in sorted(gdir.iterdir()):
            if not cdir.is_dir() or cdir.name not in allowed[gdir.name]:
                raise AdapterError(f"unknown case folder {cdir.relative_to(raw)} (not in train_cases[{gdir.name!r}])")
            if sorted(p.name for p in cdir.iterdir()) != ["img", "mask"]:
                raise AdapterError(f"{cdir.relative_to(raw)}: expected exactly img/ and mask/")
            masks = {p.name for p in (cdir / "mask").iterdir()}
            items, seen = [], set()
            for p in sorted((cdir / "img").iterdir()):
                m = PATCH.match(p.name)
                if not m or not p.is_file():
                    raise AdapterError(f"unparsed patch name {p.relative_to(raw)}")
                mname = p.name[: -len("_img.jpg")] + "_mask.jpg"
                if mname not in masks:
                    raise AdapterError(f"{p.relative_to(raw)} has no mask {mname}")
                seen.add(mname)
                items.append((p.name, int(m["x"]), int(m["y"])))
            if masks - seen:
                raise AdapterError(f"{cdir.relative_to(raw)}: masks without a patch: {sorted(masks - seen)[:3]}")
            found[(gdir.name, cdir.name)] = items
    missing = sorted(f"{g}/{c}" for g, cs in allowed.items() for c in cs if (g, c) not in found)
    if missing:
        raise AdapterError(f"training case folders missing: {missing}")
    n = sum(len(v) for v in found.values())
    if a.get("expected_patches") is not None and n != int(a["expected_patches"]):
        raise AdapterError(f"{n} training patches on disk, expected {a['expected_patches']}")
    stats["patches"] = n
    stats["cases"] = len(found)
    return found


# ---- per-case cell extraction (worker processes) -----------------------------------------------------------------------
def _cache_key(job: dict) -> str:
    case_dir = Path(job["case_dir"])
    src = [(n, os.stat(case_dir / "img" / n).st_size, os.stat(case_dir / "mask" / (n[:-8] + "_mask.jpg")).st_size)
           for n, _, _ in job["patches"]]
    payload = {"v": CACHE_VERSION, "code": CODE_DIGEST, "tiling": job["tiling"], "thumb": job["thumb"], "src": src}
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _small(path: Path) -> np.ndarray:
    """Grey 1/8-scale view of a 2048 px patch (JPEG draft decode), int16."""
    with Image.open(path) as im:
        if im.size != (PATCH_PX, PATCH_PX) or im.mode != "RGB":
            raise AdapterError(f"{path.name}: {im.size} {im.mode}, expected {PATCH_PX} x {PATCH_PX} RGB")
        im.draft("RGB", (PATCH_PX // DRAFT, PATCH_PX // DRAFT))
        g = np.asarray(im.convert("L"), dtype=np.int16)
    if g.shape != (PATCH_PX // DRAFT, PATCH_PX // DRAFT):
        raise AdapterError(f"{path.name}: draft decode gave {g.shape}")
    return g


def cell_versions(patches, smalls: dict, cell: int, agree_mad: float) -> list[dict]:
    """Cells of one case: [{'cx', 'cy', 'v', 'src', 'ox', 'oy', 'n_views', 'conflict'}] in (cy, cx, v) order. Candidate
    views of a cell position (the 1-4 patches covering it) are clustered greedily in patch-name order: a view joins the
    first cluster whose first view it matches (mean absolute grey difference <= agree_mad at 1/8 scale)."""
    c8 = cell // DRAFT
    per = PATCH_PX // cell
    cands = defaultdict(list)
    for name, x, y in sorted(patches):
        for j in range(per):
            for i in range(per):
                cands[(x + i * cell, y + j * cell)].append((name, i * cell, j * cell))
    out = []
    for (cx, cy) in sorted(cands, key=lambda k: (k[1], k[0])):
        clusters: list[list] = []
        for name, ox, oy in cands[(cx, cy)]:
            view = smalls[name][oy // DRAFT: oy // DRAFT + c8, ox // DRAFT: ox // DRAFT + c8]
            for cl in clusters:
                if float(np.abs(cl[0][3] - view).mean()) <= agree_mad:
                    cl.append((name, ox, oy, view))
                    break
            else:
                clusters.append([(name, ox, oy, view)])
        for v, cl in enumerate(clusters):
            name, ox, oy, _ = cl[0]
            out.append({"cx": cx, "cy": cy, "v": v, "src": name, "ox": ox, "oy": oy, "n_views": len(cl),
                        "conflict": len(clusters) > 1})
    return out


def tissue_fractions(a: np.ndarray) -> tuple[float, float]:
    """(tissue, black padding) fractions of an RGB uint8 array: tissue = saturation > 24 or grey < 170, not black;
    black = every channel below 12 (unscanned slide area)."""
    a = a.astype(np.int32)
    mx, mn = a.max(-1), a.min(-1)
    grey = (a[..., 0] * 299 + a[..., 1] * 587 + a[..., 2] * 114) // 1000
    black = mx < 12
    tissue = ((mx - mn > 24) | (grey < 170)) & ~black
    return float(tissue.mean()), float(black.mean())


def mask_fields(m: np.ndarray, reduce: int, min_area: int) -> tuple[np.ndarray, list[list[float]], int, bool, int]:
    """(clean 0/1 label map at the record scale, boxes, glomeruli, any touching the border, specks removed) of a
    full-resolution boolean cell mask."""
    h, w = m.shape
    small = m.reshape(h // reduce, reduce, w // reduce, reduce).mean(axis=(1, 3)) >= 0.5
    lab, n = ndimage.label(small, structure=EIGHT)
    if n == 0:
        return np.zeros(small.shape, np.uint8), [], 0, False, 0
    areas = np.bincount(lab.ravel())
    areas[0] = 0
    keep = [i for i in range(1, n + 1) if areas[i] >= min_area]
    clean = np.isin(lab, keep).astype(np.uint8)
    boxes, touching = [], False
    hs, ws = small.shape
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if i not in keep or sl is None:
            continue
        ys, xs = sl
        boxes.append([float(xs.start), float(ys.start), float(xs.stop - xs.start), float(ys.stop - ys.start)])
        touching = touching or ys.start == 0 or xs.start == 0 or ys.stop == hs or xs.stop == ws
    return clean, boxes, len(keep), touching, n - len(keep)


def process_case(job: dict) -> tuple[list[dict], dict]:
    """One case -> ([cell dict], stats). Pure function of the job (runs in a worker process)."""
    stats: Counter = Counter()
    key = _cache_key(job)
    cache = Path(job["cache"])
    if cache.exists():
        got = json.loads(cache.read_text())
        if got.get("key") == key and all(Path(c["image"]).exists() and (c["mask"] is None or Path(c["mask"]).exists())
                                         for c in got["cells"]):
            stats["case_cache_hits"] += 1
            stats.update(got.get("stats") or {})
            return got["cells"], dict(stats)
    p, case_dir = job["tiling"], Path(job["case_dir"])
    cell, red, thumb = p["cell"], p["reduce"], int(job["thumb"])
    smalls = {name: _small(case_dir / "img" / name) for name, _, _ in job["patches"]}
    cells = cell_versions(job["patches"], smalls, cell, p["agree_mad"])
    tstats: Counter = Counter()
    tstats["cell_positions"] = len({(c["cx"], c["cy"]) for c in cells})
    tstats["cell_versions"] = len(cells)
    tstats["cell_positions_with_conflicting_views"] = len({(c["cx"], c["cy"]) for c in cells if c["conflict"]})
    by_src = defaultdict(list)
    for c in cells:
        by_src[c["src"]].append(c)
    out_dir = Path(job["cells_dir"])
    kept = []
    for name in sorted(by_src):
        with Image.open(case_dir / "img" / name) as im:
            rgb = im.convert("RGB")
        with Image.open(case_dir / "mask" / (name[:-8] + "_mask.jpg")) as mm:
            if mm.size != (PATCH_PX, PATCH_PX):
                raise AdapterError(f"{name}: mask size {mm.size}")
            full = np.asarray(mm.convert("L")) >= p["mask_threshold"]
        for c in by_src[name]:
            ox, oy = c["ox"], c["oy"]
            small = rgb.crop((ox, oy, ox + cell, oy + cell)).reduce(red)
            arr = np.asarray(small)
            tissue, black = tissue_fractions(arr)
            if black > p["pad_max_frac"]:
                tstats["skip:cell_black_padding"] += 1
                continue
            clean, boxes, n, touching, specks = mask_fields(full[oy:oy + cell, ox:ox + cell], red, p["min_area"])
            tstats["mask_specks_removed"] += specks
            if not n and tissue < p["tissue_min_frac"]:
                tstats["skip:cell_without_glomerulus_or_tissue"] += 1
                continue
            stem = f"{job['case']}__x{c['cx']}_y{c['cy']}_v{c['v']}"
            ipath = out_dir / f"{stem}.jpg"
            atomic_save(small, ipath, format="JPEG", quality=p["jpeg_quality"], subsampling=0)
            mpath = None
            if n:
                mpath = out_dir / f"{stem}.png"
                atomic_save(Image.fromarray(clean), mpath, format="PNG")
                tstats["cells_with_glomeruli"] += 1
                tstats["glomeruli"] += n
            th = np.asarray(small.convert("L").resize((thumb, thumb), Image.BILINEAR), dtype=np.uint8)
            kept.append({**c, "image": str(ipath), "mask": mpath and str(mpath), "boxes": boxes, "n": n,
                         "touching": touching, "tissue": round(tissue, 4), "size": [cell // red, cell // red],
                         "thumb": th.tobytes().hex()})
    tstats["cells_written"] = len(kept)
    atomic_write_text(json.dumps({"key": key, "cells": kept, "stats": dict(tstats)}), cache)
    stats.update(tstats)
    return kept, dict(stats)


# ---- cross-mouse near-duplicates -----------------------------------------------------------------------------------------
def thumb_array(cell: dict) -> np.ndarray:
    return np.frombuffer(bytes.fromhex(cell["thumb"]), dtype=np.uint8).astype(np.float32)


def near_dup_links(cells: list[dict], max_rms: float, min_tissue: float) -> tuple[list[tuple[int, int, float]], float]:
    """([(i, j, rms)] for cells of different mice whose grey thumbnails differ by at most max_rms (root mean square
    grey difference), among cells with tissue >= min_tissue (blank glass would match everywhere); the smallest
    cross-mouse distance seen). Exact distances in blocks of rows (|a|^2 + |b|^2 - 2ab), memory bounded."""
    idx = [i for i, c in enumerate(cells) if c["tissue"] >= min_tissue]
    if len(idx) < 2:
        return [], float("inf")
    T = np.stack([thumb_array(cells[i]) for i in idx])
    sq = (T * T).sum(1)
    mice = np.asarray([cells[i]["mouse"] for i in idx])
    links, best = [], float("inf")
    for s in range(0, len(idx), 1024):
        d2 = sq[s:s + 1024, None] + sq[None, :] - 2.0 * (T[s:s + 1024] @ T.T)
        rms = np.sqrt(np.maximum(d2, 0.0) / T.shape[1])
        rms[mice[s:s + 1024, None] == mice[None, :]] = np.inf          # same mouse: not a link
        if np.isfinite(rms).any():
            best = min(best, float(rms.min()))
        for a, b in zip(*np.nonzero(rms <= max_rms)):
            ia, ib = s + int(a), int(b)
            if ib > ia:
                links.append((idx[ia], idx[ib], round(float(rms[a, b]), 3)))
    return links, best


def union_find(items, links) -> dict:
    parent = {x: x for x in items}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in links:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {x: find(x) for x in parent}


# ---- records ---------------------------------------------------------------------------------------------------------
def _hash_rank(key: str) -> str:
    return hashlib.sha1(key.encode()).hexdigest()


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in ("glomeruli", "mouse_model"):
        raise AdapterError(f"adapter_args.mode must be glomeruli or mouse_model, not {mode!r}")
    if not ctx.usable("train"):                     # the archive is official training data only; nothing else to read
        return
    assert_not_quarantined(ctx.raw)
    guard_tree(ctx.raw, a)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    label_values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    if mode == "mouse_model" and not set(label_values.values()) <= natives:
        raise AdapterError(f"label_values map to unknown natives: {sorted(set(label_values.values()) - natives)}")
    patches = list_patches(ctx.raw, a, ctx.stats)
    if mode == "mouse_model":
        unknown = sorted({g for g, _ in patches} - set(label_values))
        if unknown:
            raise AdapterError(f"group folders without a label_values entry: {unknown}")
    tiling = _tiling(a)
    nd = {**NEAR_DUP_DEFAULTS, **(a.get("near_dup") or {})}
    thash = hashlib.sha1(json.dumps({"tiling": tiling, "thumb": int(nd["thumb"])}, sort_keys=True).encode()).hexdigest()[:10]
    derived = ctx.raw / "_derived" / "kpis2024" / thash
    jobs = [{"group": g, "case": c, "case_dir": str(ctx.raw / "train" / g / c), "patches": items, "tiling": tiling,
             "thumb": int(nd["thumb"]), "cells_dir": str(derived / "cells" / c), "cache": str(derived / "cases" / f"{c}.json")}
            for (g, c), items in sorted(patches.items())]
    cells = []
    for job, (got, st) in run_pool(process_case, jobs, workers_arg(a)):
        ctx.stats.update(st)
        for c in got:
            cells.append({**c, "group_folder": job["group"], "case": job["case"], "mouse": mouse_of(job["case"])})
    # near-duplicate cells of different mice: join their mice; conflicting mouse-model labels drop the cluster
    links, best = near_dup_links(cells, float(nd["max_rms"]), float(nd["min_tissue"]))
    ctx.stats["near_dup_cross_mouse_links"] = len(links)
    ctx.stats["near_dup_min_cross_mouse_rms_x100"] = int(round(best * 100)) if np.isfinite(best) else -1
    mouse_root = union_find(sorted({c["mouse"] for c in cells}), [(cells[i]["mouse"], cells[j]["mouse"]) for i, j, _ in links])
    cell_root = union_find(range(len(cells)), [(i, j) for i, j, _ in links])
    members = defaultdict(set)
    for i, r in cell_root.items():
        members[r].add(i)
    drop = set()                                    # same decision in both modes: clusters spanning group folders
    for r, ids in members.items():
        if len(ids) > 1 and len({cells[i]["group_folder"] for i in ids}) > 1:
            ctx.stats["conflicting_label_clusters"] += 1
            drop |= ids
    ctx.stats["conflicting_label_clusters"] += 0
    ctx.stats["skip:conflicting_label_cluster"] += len(drop)
    ctx.stats["groups"] = len(set(mouse_root.values()))
    selected = range(len(cells))
    if mode == "mouse_model":
        cap = int(a.get("max_per_mouse", 60))
        by_mouse = defaultdict(list)
        for i, c in enumerate(cells):
            if i in drop or c["tissue"] < tiling["tissue_min_frac"]:
                continue
            whole = c["n"] > 0 and not c["touching"]
            by_mouse[c["mouse"]].append((0 if whole else 1, _hash_rank(f"{c['case']}|{c['cx']}|{c['cy']}|{c['v']}"), i))
        selected = sorted(i for m in by_mouse.values() for _, _, i in sorted(m)[:cap])
        ctx.stats["mouse_model_cells_capped"] = sum(max(0, len(m) - cap) for m in by_mouse.values())
    for i in selected:
        c = cells[i]
        if i in drop:
            continue
        rel = f"train/{c['group_folder']}/{c['case']}/img/{c['src']}#x{c['ox']}_y{c['oy']}"
        extra = {"case": c["case"], "mouse": c["mouse"], "cell_xy": [c["cx"], c["cy"]], "version": c["v"],
                 "frame_conflict": c["conflict"], "source_patch": c["src"], "tissue": c["tissue"],
                 "group_folder": c["group_folder"]}
        group = mouse_root[c["mouse"]]
        if mode == "glomeruli":
            if not c["n"]:
                continue
            fields = {"mask": c["mask"], "mask_values": {"1": "glomerulus"}, "mask_labels": ["glomerulus"],
                      "boxes": c["boxes"], "box_labels": ["glomerulus"] * len(c["boxes"]),
                      "count": None if c["touching"] else c["n"], "size": c["size"],
                      "detection_ok": c["n"] <= int(a.get("max_detection_boxes", 10))}
            ctx.stats["glomeruli_records_with_count"] += 0 if c["touching"] else 1
        else:
            fields = {"labels": [label_values[c["group_folder"]]], "size": c["size"]}
        rec = ctx.record(Path(c["image"]), rel, "train", group_override=group, **fields)
        rec.update(extra)
        yield rec
