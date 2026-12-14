"""SPIDER (HistAI; Nechaev, Pchelnikov, Ivanova, arXiv 2503.02876): pathologist-verified 224 x 224 px patches at 20x from
H&E whole slide images, one class per central patch, with the 24 context patches of its 5 x 5 neighbourhood. One registry
entry per organ (spider_histai_skin / _colorectal / _thorax / _breast; adapter_args.module names this module, the download
group is the organ's).

Input (after the user's stamp): raw/<group>/<adapter_args.keep_from>, the keep list written by
data_engine/fetch_lists/spider_histai_lists.py (official TRAIN samples only, per-class cap, each with its class, slide,
central patch and 3 x 3 neighbourhood), and the members download._hf_tar_stream wrote for exactly that list (its done
marker carries the list's names_sha256; a list that differs stops the adapter). The list must also record the slide_rule
the entry names now (adapter_args.slide_rule, absent = 'refuse'; the user's ruling of 2026-12-14 04:37 CET set
'train_only_slides' for the four organs): a list built under another rule, or one that records none, stops the adapter.

Records per kept sample, both in the sample's slide group (holdout by slide, adapter_args.holdout_frac default):
- `central`: the 224 x 224 central patch as released, ungrounded classification (the only image the label covers whole);
- `context3_box`: the 3 x 3 neighbourhood stitched to 672 x 672 px (raw/<group>/_derived/ctx3/, JPEG 4:4:4 at
  adapter_args.jpeg_quality), with the central patch as the box: box-grounded classification. A neighbour the release
  does not have (background left out at tiling) is filled white and counted.
Checks: every record image has the expected size; the keep list holds train samples of registered classes only; and the
grid order is tested on the pixels before anything is yielded (seam_check_n samples with full neighbourhoods): the seams
of the declared arrangement must be clearly smoother than those of the 7 other arrangements of the same tiles
(transposed, mirrored, rotated), or the adapter stops. Numbers only: tier B images are never viewed.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context

VIEWS = ("central", "context3_box")
# the 8 arrangements of a 3 x 3 grid of tiles (position (r, c) shows tile f(r, c)); index 0 is the declared order
ARRANGEMENTS = (lambda r, c: (r, c), lambda r, c: (c, r), lambda r, c: (2 - r, c), lambda r, c: (r, 2 - c),
                lambda r, c: (2 - r, 2 - c), lambda r, c: (2 - c, r), lambda r, c: (c, 2 - r), lambda r, c: (2 - c, 2 - r))


def _load(path: Path, px: int) -> np.ndarray:
    with Image.open(path) as im:
        if im.size != (px, px):
            raise AdapterError(f"{path.name}: {im.size[0]} x {im.size[1]} px, expected {px} x {px}")
        return np.asarray(im.convert("RGB"))


def seam_costs(tiles: list[list[np.ndarray]]) -> list[float]:
    """Mean absolute grey difference across the 12 inner seams of a 3 x 3 tile grid, for each of the 8 ARRANGEMENTS."""
    g = [[t.astype(np.float32).mean(axis=2) for t in row] for row in tiles]
    out = []
    for f in ARRANGEMENTS:
        at = [[g[f(r, c)[0]][f(r, c)[1]] for c in range(3)] for r in range(3)]
        d = [np.abs(at[r][c][:, -1] - at[r][c + 1][:, 0]).mean() for r in range(3) for c in range(2)]
        d += [np.abs(at[r][c][-1, :] - at[r + 1][c][0, :]).mean() for r in range(2) for c in range(3)]
        out.append(float(np.mean(d)))
    return out


def seam_verdict(costs: list[list[float]], max_ratio: float) -> dict:
    """Median seam cost of the declared arrangement against the best other one over the checked samples."""
    med = np.median(np.asarray(costs, dtype=np.float64), axis=0)
    best_other = float(med[1:].min())
    ratio = float(med[0] / best_other) if best_other > 0 else float("inf")
    return {"samples": len(costs), "declared": float(med[0]), "best_other": best_other, "ratio": ratio,
            "ok": bool(ratio <= max_ratio)}


def stitch(raw: Path, grid: list[list[str | None]], px: int) -> tuple[np.ndarray, int]:
    """The 3 x 3 composite (white where the release has no patch) and the number of missing neighbours."""
    canvas = np.full((3 * px, 3 * px, 3), 255, np.uint8)
    missing = 0
    for r in range(3):
        for c in range(3):
            name = grid[r][c]
            if not name:
                if (r, c) == (1, 1):
                    raise AdapterError("a sample without its central patch")
                missing += 1
                continue
            p = raw / name
            if not p.exists():
                raise AdapterError(f"{name}: listed but not on disk (rerun the download)")
            canvas[r * px:(r + 1) * px, c * px:(c + 1) * px] = _load(p, px)
    return canvas, missing


def _save_jpeg(arr: np.ndarray, out: Path, quality: int) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    Image.fromarray(arr).save(tmp, format="JPEG", quality=int(quality), subsampling=0)
    os.replace(tmp, out)


def keep_list(ctx: Context) -> dict:
    """The keep list, checked against the download's done marker (the members on disk belong to exactly this list) and
    against the entry's slide_rule (the list was built under the rule the entry names now)."""
    from data_engine.download import group_file, load_keep_list
    from data_engine.fetch_lists.spider_histai_lists import slide_rule_of
    path = group_file(ctx.raw, ctx.args.get("keep_from"))
    if path is None or not path.exists():
        raise AdapterError(f"{ctx.entry['id']}: keep list {ctx.args.get('keep_from')} missing (built after the stamp by "
                           "data_engine.fetch_lists.spider_histai_lists)")
    _, digest = load_keep_list(path)
    done = ctx.raw / "_downloads" / "tar_stream.done"
    if not done.exists() or json.loads(done.read_text()).get("names_sha256") != digest:
        raise AdapterError(f"{ctx.entry['id']}: the streamed members were not written for this keep list "
                           "(rerun data_engine.download)")
    doc = json.loads(path.read_text())
    if doc.get("entry") != ctx.entry["id"]:
        raise AdapterError(f"keep list of {doc.get('entry')!r} found for {ctx.entry['id']!r}")
    try:
        rule = slide_rule_of(ctx.args)
    except ValueError as e:
        raise AdapterError(f"{ctx.entry['id']}: {e}") from None
    if doc.get("slide_rule") != rule:
        raise AdapterError(f"{ctx.entry['id']}: the keep list was built under slide_rule {doc.get('slide_rule')!r}, but "
                           f"adapter_args.slide_rule is {rule!r} (rebuild it with spider_histai_lists keep, then rerun "
                           "data_engine.download)")
    return doc


def iter_records(ctx: Context):
    args, raw = ctx.args, ctx.raw
    px = int(args.get("patch_px") or 224)
    views = list(args.get("views") or VIEWS)
    if set(views) - set(VIEWS):
        raise AdapterError(f"unknown views {sorted(set(views) - set(VIEWS))}")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    doc = keep_list(ctx)
    samples = doc["samples"]
    for s in samples:
        if s.get("split") != "train":
            raise AdapterError(f"keep list holds a {s.get('split')!r} sample ({s.get('id')}): train samples only")
        if s.get("native") not in natives:
            raise AdapterError(f"keep list class {s.get('native')!r} is not registered")
        if [len(row) for row in s["grid3"]] != [3, 3, 3] or s["grid3"][1][1] != s["central"]:
            raise AdapterError(f"sample {s['id']}: malformed 3 x 3 grid")
    n_check = int(args.get("seam_check_n") or 0)
    if "context3_box" in views and n_check:
        full = [s for s in samples if all(n for row in s["grid3"] for n in row)][:n_check]
        costs = [seam_costs([[_load(raw / n, px) for n in row] for row in s["grid3"]]) for s in full]
        if costs:
            v = seam_verdict(costs, float(args.get("seam_max_ratio") or 0.85))
            ctx.stats["seam_check_samples"] = v["samples"]
            ctx.stats["seam_check_ratio_x1000"] = int(round(1000 * v["ratio"]))
            if not v["ok"]:
                raise AdapterError(f"grid order not supported by the pixels: declared seams {v['declared']:.2f} vs "
                                   f"best other arrangement {v['best_other']:.2f} (ratio {v['ratio']:.2f} > "
                                   f"{args.get('seam_max_ratio') or 0.85}); review the schema's context_layout")
    q = int(args.get("jpeg_quality") or 95)
    for s in samples:
        if not ctx.usable("train"):
            continue
        group = f"slide:{s['slide']}"
        central = raw / s["central"]
        if not central.exists():
            raise AdapterError(f"{s['central']}: listed but not on disk (rerun the download)")
        if "central" in views:
            _load(central, px)
            yield ctx.record(central, s["central"], "train", group_override=group, labels=[s["native"]], size=[px, px])
        if "context3_box" in views:
            key = hashlib.sha1(s["id"].encode()).hexdigest()[:20]
            rel = f"_derived/ctx3/{key}.jpg"
            out = raw / rel
            ctx.stats["ctx3_missing_neighbours"] += sum(not n for row in s["grid3"] for n in row)
            if not out.exists():                         # stitched once; a rerun reuses it (sizes checked then)
                _save_jpeg(stitch(raw, s["grid3"], px)[0], out, q)
            yield ctx.record(out, rel, "train", group_override=group, boxes=[[px, px, px, px]],
                             box_labels=[s["native"]], size=[3 * px, 3 * px])
