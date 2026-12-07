"""Arm A1 (overlay-robust grounded training): re-render K grounded rows of the frozen v9.2 SFT data in A1 styles.

Spec: docs/strategy_update_2026-12-04.md, bullet 'A1 spec (fixed 2026-12-07 12:00, before any A1 data, training or
result)', commit 6912e40. sft/a1_v92 = sft/v92/full.jsonl (849,656 rows, line order kept) with K = 20,000 grounded rows
(grounded_box / grounded_mask) re-rendered by replaying data_engine.render with the row's own seed and a style sampler
that consumes exactly the generator draws of data_engine.overlay.sample_box_style / sample_mask_style (it calls them and
discards their result) but returns a style drawn from the A1 distribution with its own generator
random.Random("a1-style|" + sample_id). The box choice, transforms, JPEG / pad / resize draws, image key and question
therefore stay the same, and only the overlay changes. A row is replaced only if the unchanged replay reproduces its
v9.2 image byte for byte (identity control); failures are replaced by further seeded draws from the same dataset and
reported. In half of the K rows (random.Random("a1-prompt|" + sample_id).random() < 0.5) the question's region phrase
(data_engine.tasks.templates.REGION_PHRASES_BOX / _MASK) is replaced by a phrase naming the drawn marking; answers are
unchanged; a row whose question holds no known region phrase keeps its text and is counted.

A1 styles (never an element of the S7 holdout: no white, cyan or yellow; no dashed or dotted line; no corner bracket;
no mark outside the region). Colours red (255,0,0), green (0,255,0), blue (0,0,255), magenta (255,0,255), orange
(255,128,0), black (0,0,0), purple (128,0,255), uniform.
  boxes: outline 0.4 / translucent rectangle fill 0.3 / outline + fill 0.3; thickness {1,2,3,4,6,8} uniform; alpha
         U(0.2, 0.5).
  masks: contour inside the mask (data_engine.overlay._contour) 0.35 / fill 0.35 / contour + fill 0.3; thickness
         {1,2,3,4,6} uniform; alpha U(0.2, 0.6).

Choices where the spec leaves room (fixed before any A1 data existed; no model result was looked at):
  1. Sample. Dataset quotas: largest-remainder apportionment of K over the datasets in proportion to their grounded
     rows in sft/v92 (remainder ties by dataset id). Within a dataset its grounded rows (in line order) are shuffled by
     random.Random("a1-sample|" + dataset_id); candidates are taken in that order until the quota is filled, so each
     failure is replaced by the next candidate of the same dataset (a dataset that runs out is reported as a shortfall).
     Kinds are not stratified separately: within a dataset the sample is simple random.
  2. Replay inputs, each checked against the v9 shard manifest's build_inputs digests (build_v9.py key v2): the
     registry entry whose digest equals the shard's (the current file, else the file at the v9.2 code commit bdd78db),
     the compact cache (iter_dataset source="compact"), the drop entry of v9/drops_v9x.json and the mixture
     v9/mixture_v9.yaml. Records, official-split filter, apply_exclusions, the drop entry's dedup semantics
     (build_v9.PrecomputedDeduper), plan_dataset and one 48-bit seed per job are made exactly as
     data_engine.build_shards.build_dataset makes them; jobs are aligned with the dataset's v9 shard rows in order (as
     build_v9.regen_dataset does; jobs without a row must match the manifest's render_errors).
  3. The identity control is stricter than the image: the v9.2 line must equal its shard row's messages with the
     rewritten image path, and the unchanged replay must reproduce the image bytes, the image file name and every other
     field of the shard row (messages, sample_id, view_steps, stored_size, ...). The A1 replay must give the same
     sample_id, fields and file name. The render code is the current data_engine.render; it differs from the v9.2 build
     code (RENDER_CODE 2333058) only in mentions_laterality's documentation keys (*_note, *_provenance), which changes
     no grounded entry of v9.2, and any row it did change would fail the identity control.
  4. A1 style generator draw order: colour, mode, thickness, alpha (all four drawn for every row, used or not).
  5. Drawing. The box region is every pixel PIL's filled rectangle [x, y, x + w - 1, y + h - 1] covers (the
     coordinates overlay.draw_boxes outlines). Box outline: PIL's rectangle outline of the given width, as
     overlay.draw_boxes draws it, clipped to the box region: PIL draws the outline of a box narrower than twice the
     width partly outside the box, so A1 keeps only the pixels inside it (the band of pixels within `thickness` of the
     border; identical to draw_boxes for every box at least twice as wide and high as the width). Box fill: the whole
     region blended (1 - alpha) * pixel + alpha * colour with overlay.draw_mask's arithmetic; outline + fill draws the
     fill, then the opaque outline. Masks: overlay.draw_mask (fill, then the contour inside the mask). Every draw is
     checked at run time: no pixel outside the box region / the mask changes (A1DrawError otherwise).
  6. Described phrase: '<outlined | shaded | outlined and shaded> in <colour>' (outline / contour -> outlined, fill ->
     shaded, both -> outlined and shaded), replacing the last known region phrase of the question part of the user
     turn (the text before its first blank line, which precedes the answer-format suffix); the stem's own words stay
     ('the region outlined in blue', 'the area shaded in orange').
  7. Output. Unchanged rows keep their bytes, so their images stay the v9.2 copies (absolute paths into
     sft/v92/images; nothing copied). A1 images: <out>/images/<dataset_id>/<sample_id>.<ext> (same name as the v9.2
     image). full.meta.jsonl stays line-aligned: an A1 row's meta line gains the key "a1" (style, described, phrases,
     v9.2 image, image sha256); every other meta line is byte-identical.

  # CPU only; from the repository checkout (umask 077):
  CUDA_VISIBLE_DEVICES= uv run python -m data_engine.a1_overlay build [--k 20000] [--workers 16] [--force]
  uv run python -m data_engine.a1_overlay verify [--out /home/prachh/work/mmbu/sft/a1_v92]
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from data_engine import overlay as O
from data_engine.tasks import templates as T

W = Path("/home/prachh/work/mmbu")
V92 = W / "sft" / "v92"
OUT = W / "sft" / "a1_v92"
SCRATCH = W / "scratch" / "a1"
SHARDS = W / "v9" / "shards"
MIXTURE = W / "v9" / "mixture_v9.yaml"
DROPS = W / "v9" / "drops_v9x.json"
REPO = Path(__file__).resolve().parents[1]
SPEC = {"doc": "docs/strategy_update_2026-12-04.md",
        "bullet": "A1 spec (fixed 2026-12-07 12:00, before any A1 data, training or result)",
        "commit": "6912e40581298a837b829ae79b879de725fb63a4", "branch": "notes-1207d"}
K_DEFAULT = 20000
GROUNDED = ("grounded_box", "grounded_mask")
MIN_FREE_GB = 320

# ------------------------------------------------------------------------------------------------------ A1 styles
A1_COLORS = {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255), "magenta": (255, 0, 255),
             "orange": (255, 128, 0), "black": (0, 0, 0), "purple": (128, 0, 255)}
A1_COLOR_ORDER = ("red", "green", "blue", "magenta", "orange", "black", "purple")     # draw order (uniform)
BOX_MODES = {"outline": 0.4, "fill": 0.3, "outline+fill": 0.3}
MASK_MODES = {"contour": 0.35, "fill": 0.35, "contour+fill": 0.3}
BOX_THICKNESS = (1, 2, 3, 4, 6, 8)
MASK_THICKNESS = (1, 2, 3, 4, 6)
BOX_ALPHA = (0.2, 0.5)
MASK_ALPHA = (0.2, 0.6)
# The S7 holdout (eval.overlay_stress): never an A1 element.
FORBIDDEN_COLORS = {"white": (255, 255, 255), "cyan": (0, 255, 255), "yellow": (255, 255, 0)}
FORBIDDEN_MODE_WORDS = ("dash", "dot", "bracket", "corner", "outer", "outside", "band")
MODE_WORDS = {"outline": "outlined", "contour": "outlined", "fill": "shaded", "outline+fill": "outlined and shaded",
              "contour+fill": "outlined and shaded"}
REGION_PHRASES = {"grounded_box": tuple(T.REGION_PHRASES_BOX), "grounded_mask": tuple(T.REGION_PHRASES_MASK)}


class A1DrawError(RuntimeError):
    pass


@dataclass(frozen=True)
class A1Style:
    """Duck-types data_engine.overlay.OverlayStyle (color, thickness, mode, alpha), plus the kind and colour name."""
    kind: str            # "box" | "mask"
    color_name: str
    color: tuple
    mode: str            # box: outline | fill | outline+fill; mask: contour | fill | contour+fill
    thickness: int
    alpha: float

    def as_meta(self) -> dict:
        return {"kind": self.kind, "color": self.color_name, "rgb": list(self.color), "mode": self.mode,
                "thickness": self.thickness, "alpha": self.alpha}


def _a1_style(kind: str, g: random.Random) -> A1Style:
    modes, thick, (lo, hi) = (BOX_MODES, BOX_THICKNESS, BOX_ALPHA) if kind == "box" else \
        (MASK_MODES, MASK_THICKNESS, MASK_ALPHA)
    name = g.choice(A1_COLOR_ORDER)
    mode = g.choices(list(modes), weights=list(modes.values()))[0]
    t = g.choice(thick)
    alpha = g.uniform(lo, hi)
    return A1Style(kind, name, A1_COLORS[name], mode, t, alpha)


def a1_style(kind: str, sample_id: str) -> A1Style:
    """The A1 style of a row: kind 'box' | 'mask' (or grounded_box | grounded_mask), its own generator."""
    kind = {"grounded_box": "box", "grounded_mask": "mask"}.get(kind, kind)
    if kind not in ("box", "mask"):
        raise ValueError(f"unknown overlay kind {kind!r}")
    return _a1_style(kind, random.Random("a1-style|" + sample_id))


def described(sample_id: str) -> bool:
    """Is this row's question rewritten to name its marking (half of the rows)?"""
    return random.Random("a1-prompt|" + sample_id).random() < 0.5


def described_phrase(style: A1Style) -> str:
    return f"{MODE_WORDS[style.mode]} in {style.color_name}"


def check_style(style: A1Style) -> None:
    """Raise A1DrawError for anything outside the A1 distribution (an S7 holdout element above all)."""
    ok_modes, ok_t, (lo, hi) = (BOX_MODES, BOX_THICKNESS, BOX_ALPHA) if style.kind == "box" else \
        (MASK_MODES, MASK_THICKNESS, MASK_ALPHA)
    bad = []
    if style.color_name not in A1_COLORS or tuple(style.color) != A1_COLORS[style.color_name]:
        bad.append("colour")
    if tuple(style.color) in FORBIDDEN_COLORS.values():
        bad.append("forbidden colour")
    if style.mode not in ok_modes or any(w in style.mode for w in FORBIDDEN_MODE_WORDS):
        bad.append("mode")
    if style.thickness not in ok_t or not lo <= style.alpha <= hi:
        bad.append("thickness/alpha")
    if bad:
        raise A1DrawError(f"style outside A1: {bad}: {style}")


def a1_samplers(sample_id: str, box_sampler=None, mask_sampler=None, record: list | None = None):
    """(box sampler, mask sampler) for render: each calls the original sampler on the render generator (exactly its
    draws; the result is discarded) and returns the row's A1 style. Styles returned are appended to `record`."""
    box_sampler = box_sampler or O.sample_box_style
    mask_sampler = mask_sampler or O.sample_mask_style

    def box(rng):
        box_sampler(rng)
        s = a1_style("box", sample_id)
        if record is not None:
            record.append(s)
        return s

    def mask(rng):
        mask_sampler(rng)
        s = a1_style("mask", sample_id)
        if record is not None:
            record.append(s)
        return s
    return box, mask


# --------------------------------------------------------------------------------------------------------- drawing
def box_region(size: tuple[int, int], boxes) -> np.ndarray:
    """Pixels of PIL's filled rectangle(s) at the coordinates overlay.draw_boxes outlines, [x, y, x + w - 1, y + h - 1].
    PIL's outline of width t lies inside it only when the rectangle is at least 2t px wide and high; A1 clips to it."""
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    for x, y, w, h in boxes:
        d.rectangle([x, y, x + w - 1, y + h - 1], fill=255)
    return np.asarray(m) > 0


def _blend(arr: np.ndarray, region: np.ndarray, color, alpha: float) -> None:
    """overlay.draw_mask's fill arithmetic, in place on a float32 array."""
    arr[region] = (1 - alpha) * arr[region] + alpha * np.array(color, dtype=np.float32)


def _confined(before: Image.Image, after: Image.Image, region: np.ndarray) -> None:
    a, b = np.asarray(before.convert("RGB")), np.asarray(after.convert("RGB"))
    if a.shape != b.shape or (a[~region] != b[~region]).any():
        raise A1DrawError("A1 overlay changed pixels outside the region")


def draw_a1_boxes(img: Image.Image, boxes, style: A1Style) -> Image.Image:
    """Box overlay in an A1 style: outline (overlay.draw_boxes' outline, clipped to the box), translucent rectangle
    fill, or fill then outline."""
    check_style(style)
    if style.kind != "box":
        raise A1DrawError(f"box drawn with a {style.kind} style")
    src = img.convert("RGB")
    out = src.copy()
    region = box_region(out.size, boxes)
    if "fill" in style.mode:
        arr = np.asarray(out).astype(np.float32)
        _blend(arr, region, style.color, style.alpha)
        out = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    if "outline" in style.mode:
        drawn = out.copy()
        d = ImageDraw.Draw(drawn)
        for x, y, w, h in boxes:
            d.rectangle([x, y, x + w - 1, y + h - 1], outline=style.color, width=style.thickness)
        arr = np.asarray(out).copy()
        arr[region] = np.asarray(drawn)[region]                 # no mark outside the box (small boxes, thick lines)
        out = Image.fromarray(arr)
    _confined(src, out, region)
    return out


def draw_a1_mask(img: Image.Image, mask: np.ndarray, style: A1Style) -> Image.Image:
    """Mask overlay in an A1 style: overlay.draw_mask (fill, then the contour inside the mask)."""
    check_style(style)
    if style.kind != "mask":
        raise A1DrawError(f"mask drawn with a {style.kind} style")
    out = O.draw_mask(img, mask, style)
    _confined(img, out, np.asarray(mask).astype(bool))
    return out


@contextlib.contextmanager
def a1_overlay(sample_id: str):
    """Within the block, data_engine.render draws the row's A1 style instead of the training style (generator draws
    unchanged). Yields the list of styles the render asked for. Restores render's functions on exit."""
    import data_engine.render as R
    saved = (R.sample_box_style, R.sample_mask_style, R.draw_boxes, R.draw_mask)
    record: list[A1Style] = []
    box, mask = a1_samplers(sample_id, saved[0], saved[1], record)
    R.sample_box_style, R.sample_mask_style, R.draw_boxes, R.draw_mask = box, mask, draw_a1_boxes, draw_a1_mask
    try:
        yield record
    finally:
        R.sample_box_style, R.sample_mask_style, R.draw_boxes, R.draw_mask = saved


def render_is_original() -> bool:
    import data_engine.render as R
    return (R.sample_box_style is O.sample_box_style and R.sample_mask_style is O.sample_mask_style
            and R.draw_boxes is O.draw_boxes and R.draw_mask is O.draw_mask)


# ------------------------------------------------------------------------------------------------- region phrases
def replace_region_phrase(content: str, kind: str, new: str) -> tuple[str, str | None, int]:
    """(content with the question's region phrase replaced by `new`, the phrase replaced or None, the number of known
    region phrases found). The question part is the text before the first blank line (the answer-format suffix
    follows it); the last phrase there is replaced (the stem follows the context)."""
    cut = content.find("\n\n")
    head, tail = (content[:cut], content[cut:]) if cut >= 0 else (content, "")
    hits = []
    for p in REGION_PHRASES[kind]:
        start = 0
        while (i := head.find(p, start)) >= 0:
            hits.append((i, p))
            start = i + 1
    if not hits:
        return content, None, 0
    i, p = max(hits)
    return head[:i] + new + head[i + len(p):] + tail, p, len(hits)


def describe_messages(messages: list[dict], kind: str, style: A1Style) -> tuple[list[dict], str | None, int]:
    """A copy of the messages whose user turn names the marking; (messages, phrase replaced or None, phrases found)."""
    out = copy.deepcopy(messages)
    users = [m for m in out if m.get("role") == "user"]
    if len(users) != 1:
        return out, None, 0
    new, old, n = replace_region_phrase(users[0]["content"], kind, described_phrase(style))
    users[0]["content"] = new
    return out, old, n


# ---------------------------------------------------------------------------------------------------- sampling
def apportion(sizes: dict[str, int], k: int) -> dict[str, int]:
    """Largest-remainder quotas proportional to sizes (sum k; remainder ties by key)."""
    total = sum(sizes.values())
    if total <= 0 or k <= 0:
        return {d: 0 for d in sizes}
    if k > total:
        raise ValueError(f"K {k} > {total} rows")
    exact = {d: k * n / total for d, n in sizes.items()}
    q = {d: int(v) for d, v in exact.items()}
    left = k - sum(q.values())
    for d in sorted(sizes, key=lambda d: (-(exact[d] - q[d]), d))[:left]:
        q[d] += 1
    return q


def candidate_order(dataset_id: str, line_indices) -> list[int]:
    """A dataset's grounded rows in its seeded sampling order."""
    order = sorted(line_indices)
    random.Random("a1-sample|" + dataset_id).shuffle(order)
    return order


# ------------------------------------------------------------------------------------------------------- replay
def _digest(x) -> str:
    """build_v9.py's digest (build_inputs)."""
    return hashlib.sha1(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()


def _variant_spec_dict(spec) -> dict | None:
    if spec is None:
        return None
    import dataclasses
    return {k: list(v) if isinstance(v, tuple) else v for k, v in sorted(dataclasses.asdict(spec).items())}


def precomputed_filter(records: list[dict], drop: dict, candidate_variants=None) -> list[dict]:
    """build_v9.PrecomputedDeduper.filter: the whole group of any reference hit and unreadable images dropped, from the
    dataset's drop entry; the record count must equal the dedup pass's."""
    if not records:
        return records
    ds = records[0]["dataset_id"]
    if drop.get("candidate_variants") != _variant_spec_dict(candidate_variants):
        raise ValueError(f"{ds}: drop entry candidate_variants differ from the entry's")
    if len(records) != drop["records"]:
        raise ValueError(f"{ds}: {len(records)} records, the dedup pass saw {drop['records']}")
    bad, unread = set(drop["bad_groups"]), set(drop["unreadable_relpaths"])
    return [r for r in records if r["group"] not in bad and r["relpath"] not in unread]


@dataclass
class Job:
    record: dict
    kind: str
    spec: dict
    seed: int


def dataset_jobs(entry: dict, drop: dict, mix: dict, no_raw: Path) -> list[Job]:
    """Every job of a dataset with its seed, exactly as build_shards.build_dataset plans it."""
    from data_engine.adapters.core import iter_dataset
    from data_engine.build_shards import MixConfig, apply_exclusions, plan_dataset
    from data_engine.decontam.index import candidate_variants
    cfg = MixConfig(**mix)
    stats = Counter()
    # source="compact": every v9 grounded shard was built from its compact cache (adapter_stats.compact_cache); a raw
    # dir that does not exist keeps iter_dataset from fingerprinting raw files it would not read.
    records = [r for r in iter_dataset(entry, no_raw, no_raw, stats, source="compact") if r["split"] == "train"]
    allowed = set(cfg.train_official_splits)
    records = [r for r in records if r.get("official_split", "train") in allowed]
    records = apply_exclusions(entry, records, stats)
    records = precomputed_filter(records, drop, candidate_variants(entry))
    rng = random.Random(f"{cfg.seed}:{entry['id']}")
    plan = plan_dataset(entry, records, cfg, rng)
    return [Job(records[i], kind, spec, rng.getrandbits(48)) for i, kind, spec in plan]


def align_jobs(jobs: list[Job], rows: list[dict], render_errors: dict | None) -> tuple[dict[str, int], dict]:
    """{shard row sample_id: job index}, walking jobs and shard rows together (a job without a matching row failed to
    render); info['ok'] iff every row is matched and the unmatched jobs per kind equal the manifest's render_errors."""
    out, failed, ptr = {}, Counter(), 0
    for j, job in enumerate(jobs):
        row = rows[ptr] if ptr < len(rows) else None
        if row is not None and row["task"] == job.kind and row["source"]["relpath"] == job.record["relpath"] \
                and row["source"]["group"] == job.record["group"]:
            out[row["sample_id"]] = j
            ptr += 1
        else:
            failed[job.kind] += 1
    want = Counter()
    for k, v in (render_errors or {}).items():
        want[k.split(":")[0]] += v
    info = {"jobs": len(jobs), "rows": len(rows), "matched": ptr, "unmatched_jobs": dict(failed),
            "render_errors": dict(want), "ok": ptr == len(rows) and failed == want}
    return out, info


def replay(entry: dict, job: Job, out_dir, view_dict: dict, a1_sample_id: str | None = None):
    """data_engine.render.render for one job from its own seed; with a1_sample_id, in the row's A1 style.
    Returns (sample, A1 styles the render asked for)."""
    import data_engine.render as R
    from data_engine.harness_view import ViewConfig
    args = (entry, copy.deepcopy(job.record), job.kind, random.Random(job.seed), out_dir, ViewConfig(**view_dict),
            copy.deepcopy(job.spec))
    if a1_sample_id is None:
        if not render_is_original():
            raise RuntimeError("data_engine.render is patched outside an A1 replay")
        return R.render(*args), []
    with a1_overlay(a1_sample_id) as styles:
        sample = R.render(*args)
    return sample, list(styles)


def _norm(sample: dict) -> dict:
    """A sample's fields as its shard row stores them (JSON), without the image path."""
    return json.loads(json.dumps({k: v for k, v in sample.items() if k != "images"}, ensure_ascii=False))


def _sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rewrite_path(p: str, rewrite: dict) -> str:
    a, b = rewrite["from_prefix"], rewrite["to_prefix"]
    if not p.startswith(a):
        raise ValueError(f"image path {p} outside {a}")
    return b + p[len(a):]


def _process_candidate(entry, ds, cand, row, jobs, sid2job, view_dict, rewrite, ident_dir, img_dir) -> dict:
    """Identity control, then the A1 replay, for one v9.2 row. {'ok': True, ...row data} or {'ok': False, 'reason'}."""
    line_idx, sid, kind, v92_line, v92_meta = cand
    fail = lambda r: {"ok": False, "line": line_idx, "sample_id": sid, "kind": kind, "reason": r}   # noqa: E731
    if row is None:
        return fail("identity:no_shard_row")
    if sid not in sid2job:
        return fail("identity:not_aligned")
    job = jobs[sid2job[sid]]
    if job.kind != kind or row["task"] != kind:
        return fail("identity:kind_mismatch")
    v92_img = rewrite_path(row["images"][0], rewrite)
    expect = json.dumps({"messages": row["messages"], "images": [rewrite_path(p, rewrite) for p in row["images"]]},
                        ensure_ascii=False) + "\n"
    if expect != v92_line:
        return fail("identity:v92_line_differs_from_shard_row")
    # 1. unchanged replay (identity control)
    try:
        s0, _ = replay(entry, job, ident_dir, view_dict)
    except Exception as e:                                      # noqa: BLE001 - counted
        return fail(f"identity:replay_error:{type(e).__name__}")
    p0 = Path(s0["images"][0])
    try:
        if s0.get("sample_id") != sid:
            return fail("identity:sample_id")
        if p0.name != Path(v92_img).name:
            return fail("identity:image_name")
        if p0.read_bytes() != Path(v92_img).read_bytes():
            return fail("identity:image_bytes")
        if _norm(s0) != {k: v for k, v in row.items() if k != "images"}:
            return fail("identity:sample_fields")
    finally:
        p0.unlink(missing_ok=True)
    # 2. A1 replay
    try:
        s1, styles = replay(entry, job, img_dir, view_dict, a1_sample_id=sid)
    except Exception as e:                                      # noqa: BLE001 - counted
        (Path(img_dir) / p0.name).unlink(missing_ok=True)       # an image written before the error, if any
        return fail(f"a1:replay_error:{type(e).__name__}")
    p1 = Path(s1["images"][0])
    want = a1_style(kind, sid)
    problem = None
    if s1.get("sample_id") != sid or p1.name != p0.name:
        problem = "a1:key"
    elif _norm(s1) != _norm(s0):
        problem = "a1:sample_fields"
    elif not styles or any(s != want for s in styles):
        problem = "a1:style"
    if problem:
        p1.unlink(missing_ok=True)
        return fail(problem)
    # 3. the A1 row: the v9.2 messages (region phrase named in half of the rows), the A1 image
    msgs = json.loads(v92_line)["messages"]
    desc = described(sid)
    old, n_found = None, 0
    if desc:
        msgs, old, n_found = describe_messages(msgs, kind, want)
    new_line = json.dumps({"messages": msgs, "images": [str(p1)]}, ensure_ascii=False) + "\n"
    sha = _sha256_file(p1)
    meta = json.loads(v92_meta)
    meta["a1"] = {"style": want.as_meta(), "described": desc, "phrase_replaced": old is not None,
                  "region_phrase": old, "phrase": described_phrase(want) if old is not None else None,
                  "v92_image": v92_img, "image_sha256": sha}
    same = sha == _sha256_file(v92_img)
    return {"ok": True, "line": line_idx, "sample_id": sid, "kind": kind, "new_line": new_line,
            "new_meta": json.dumps(meta) + "\n", "image": str(p1), "image_sha256": sha,
            "image_bytes": p1.stat().st_size, "style": want.as_meta(), "described": desc,
            "phrase_replaced": old is not None, "phrases_found": n_found, "identical_to_v92": same}


def dataset_worker(task: dict) -> dict:
    """One dataset: plan replay, shard alignment, then candidates in order until the quota is filled."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.umask(0o077)
    t0 = time.time()
    ds, quota, cands = task["dataset_id"], task["quota"], task["candidates"]
    res = {"dataset_id": ds, "quota": quota, "accepted": [], "failures": [], "align": None, "error": None}
    ident_dir = Path(task["scratch"]) / "identity" / ds
    try:
        jobs = dataset_jobs(task["entry"], task["drop"], task["mix"], Path(task["scratch"]) / "no_raw")
        rows = []
        for p in sorted(Path(task["shard_dir"]).glob("part-*.jsonl")):
            with open(p, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    rows.append(r if r["task"] in GROUNDED else
                                {"task": r["task"], "source": r["source"], "sample_id": r["sample_id"]})
        sid2job, info = align_jobs(jobs, rows, task["render_errors"])
        res["align"] = info
        if not info["ok"]:
            raise RuntimeError(f"jobs do not align with the shard rows: {info}")
        by_sid = {r["sample_id"]: r for r in rows if r["task"] in GROUNDED}
        t1 = time.time()
        res["seconds_plan"] = round(t1 - t0, 1)
        for cand in cands:
            if len(res["accepted"]) >= quota:
                break
            r = _process_candidate(task["entry"], ds, cand, by_sid.get(cand[1]), jobs, sid2job, task["view"],
                                   task["rewrite"], ident_dir, Path(task["img_dir"]) / ds)
            (res["accepted"] if r["ok"] else res["failures"]).append(r)
        res["seconds_render"] = round(time.time() - t1, 1)
    except Exception as e:                                      # noqa: BLE001 - reported per dataset
        res["error"] = f"{type(e).__name__}: {str(e)[:400]}"
    finally:
        shutil.rmtree(ident_dir, ignore_errors=True)
    res["candidates_tried"] = len(res["accepted"]) + len(res["failures"])
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ------------------------------------------------------------------------------------------------------ assembly
def assemble(src_jsonl: Path, src_meta: Path, dst_jsonl: Path, dst_meta: Path, replace: dict[int, tuple[str, str]]):
    """Copy the v9.2 files line by line, writing replace[i] = (line, meta line) at line i: every other line keeps its
    exact bytes. Returns {rows, replaced, sha256 of both outputs}."""
    hj, hm, n, done = hashlib.sha256(), hashlib.sha256(), 0, 0
    with open(src_jsonl, "rb") as fj, open(src_meta, "rb") as fm, \
            open(dst_jsonl, "wb") as oj, open(dst_meta, "wb") as om:
        for i, (lj, lm) in enumerate(zip_longest(fj, fm)):
            if lj is None or lm is None:
                raise ValueError("full.jsonl and full.meta.jsonl differ in length")
            if i in replace:
                lj, lm = (x.encode("utf-8") for x in replace[i])
                done += 1
            oj.write(lj)
            om.write(lm)
            hj.update(lj)
            hm.update(lm)
            n += 1
    if done != len(replace):
        raise ValueError(f"{len(replace) - done} replacement lines beyond the end of the file")
    return {"rows": n, "replaced": done, "full.jsonl_sha256": hj.hexdigest(), "full.meta.jsonl_sha256": hm.hexdigest()}


def verify_dir(out: Path, v92: Path = V92) -> dict:
    """Re-read an A1 directory against v9.2: line counts; every non-A1 line byte-identical (data and meta); every A1 row
    = the v9.2 row with the A1 image and (described rows) the region phrase replaced, everything else equal; style and
    flags recomputed from the sample_id; images present with the recorded sha256 and nothing else under images/."""
    problems, n, k = Counter(), 0, Counter()
    seen_imgs = set()
    sums = {}
    if (out / "images.sha256").exists():
        for line in (out / "images.sha256").read_text().splitlines():
            h, p = line.split("  ", 1)
            sums[p] = h
    with open(v92 / "full.jsonl", "rb") as a, open(v92 / "full.meta.jsonl", "rb") as am, \
            open(out / "full.jsonl", "rb") as b, open(out / "full.meta.jsonl", "rb") as bm:
        for la, lam, lb, lbm in zip_longest(a, am, b, bm):
            if None in (la, lam, lb, lbm):
                problems["line_count"] += 1
                break
            n += 1
            meta = json.loads(lbm)
            if "a1" not in meta:
                if la != lb:
                    problems["unchanged_row_differs"] += 1
                if lam != lbm:
                    problems["unchanged_meta_differs"] += 1
                continue
            ra, rb, ma = json.loads(la), json.loads(lb), json.loads(lam)
            info, kind, sid = meta["a1"], ma["task"], ma["sample_id"]
            k[kind] += 1
            if {x: y for x, y in meta.items() if x != "a1"} != ma or kind not in GROUNDED:
                problems["a1_meta_fields"] += 1
            want = a1_style(kind, sid)
            if info["style"] != want.as_meta() or info["described"] != described(sid):
                problems["a1_style_or_flag"] += 1
            exp = ra["messages"]
            if info["described"]:
                exp, old, _ = describe_messages(exp, kind, want)
                if old != info["region_phrase"] or (old is not None) != info["phrase_replaced"]:
                    problems["a1_phrase"] += 1
            elif info["phrase_replaced"]:
                problems["a1_phrase"] += 1
            if rb["messages"] != exp:
                problems["a1_messages"] += 1
            if set(rb) != {"messages", "images"} or len(rb["images"]) != 1 or info["v92_image"] != ra["images"][0]:
                problems["a1_row_keys_or_images"] += 1
                continue
            img = Path(rb["images"][0])
            seen_imgs.add(str(img))
            if not img.is_file() or img.parent.parent != out / "images" or img.name != Path(ra["images"][0]).name:
                problems["a1_image_path"] += 1
                continue
            h = _sha256_file(img)
            if h != info["image_sha256"] or (sums and sums.get(str(img)) != h):
                problems["a1_image_sha256"] += 1
    on_disk = {str(p) for p in (out / "images").rglob("*") if p.is_file()} if (out / "images").exists() else set()
    if on_disk != seen_imgs:
        problems["images_dir_differs_from_rows"] += 1
    if sums and set(sums) != seen_imgs:
        problems["images_sha256_list_differs"] += 1
    return {"rows": n, "a1_rows": sum(k.values()), "a1_by_kind": dict(k), "images": len(on_disk),
            "problems": dict(problems)}


# --------------------------------------------------------------------------------------------------------- build
def _git(*args) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout


def replay_entry(ds: str, want_digest: str, current: dict | None, commit: str) -> tuple[dict, str]:
    """The registry entry the v9 shard was built with: the current file if its digest matches, else the file at the
    v9.2 code commit."""
    import yaml
    if current is not None and _digest(current) == want_digest:
        return current, "current"
    old = yaml.safe_load(_git("show", f"{commit}:data_engine/registry/datasets/{ds}.yaml"))
    if _digest(old) == want_digest:
        return old, f"git:{commit}"
    raise ValueError(f"{ds}: no registry entry matches the shard's build_inputs entry digest")


def _free_gb() -> float:
    return shutil.disk_usage("/home").free / 1e9


# build_v9.py's RENDER_CODE (the files a v9 shard's render depends on) and its digest, for the manifest's code audit
RENDER_CODE = ["data_engine/build_shards.py", "data_engine/render.py", "data_engine/harness_view.py",
               "data_engine/overlay.py", "data_engine/tasks/build.py", "data_engine/tasks/templates.py",
               "data_engine/tasks/stems_paraphrased.json", "eval/harness_replica/prompts.py",
               "eval/harness_replica/images.py", "data_engine/adapters/masks.py"]


def render_code_digest(repo: Path = REPO) -> str:
    h = hashlib.sha1()
    for p in RENDER_CODE:
        h.update(p.encode() + b"\0" + (repo / p).read_bytes() + b"\0")
    return h.hexdigest()


def choices_text() -> str:
    """The module docstring's 'Choices where the spec leaves room' section (written into the build report)."""
    return __doc__.split("Choices where the spec leaves room", 1)[1].split("\n\n  #", 1)[0].strip()


def _log(fh, msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    print(line, flush=True)
    if fh:
        fh.write(line + "\n")
        fh.flush()


def build(a) -> int:
    from data_engine.build_shards import MixConfig
    from data_engine.guard import assert_dataset_not_excluded, assert_not_quarantined
    from data_engine.registry.ledger import load_entries, load_ledger
    os.umask(0o077)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    t_start = time.time()
    timing = {}
    out, v92, scratch = Path(a.out).resolve(), Path(a.v92).resolve(), Path(a.scratch).resolve()
    for p in (v92, Path(a.shards), Path(a.mixture), Path(a.drops), scratch, out):
        assert_not_quarantined(p)
    if out == v92 or v92 in out.parents or out in v92.parents or (W / "msv") in out.parents or out == W / "msv":
        raise SystemExit(f"refusing to write into {out}")
    if _free_gb() < MIN_FREE_GB + 5:
        raise SystemExit(f"/home has {_free_gb():.0f} GB free; need >= {MIN_FREE_GB + 5}")
    status = _git("status", "--porcelain", "--", "data_engine", "eval", "tests").strip()
    commit = _git("rev-parse", "HEAD").strip()
    if status and not a.allow_dirty:
        raise SystemExit(f"uncommitted changes in the checkout ({commit}); commit first (or --allow-dirty for tests)")
    if out.exists() and any(out.iterdir()):
        if not a.force:
            raise SystemExit(f"{out} exists and is not empty (--force rebuilds it)")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    logf = open(scratch / f"build_{out.name}.log", "a")
    _log(logf, f"A1 build start: out {out}, K {a.k}, workers {a.workers}, code {commit}{' (dirty)' if status else ''}")

    # v9.2 inputs, as frozen
    man92 = json.loads((v92 / "FREEZE_MANIFEST.json").read_text())
    rows92 = int(man92["rows"])
    go92 = (v92 / "V92_TRAIN_GO").read_text().strip()
    sha_j, sha_m = _sha256_file(v92 / "full.jsonl"), _sha256_file(v92 / "full.meta.jsonl")
    frozen = man92["verify"]
    if (sha_j, sha_m) != (frozen["frozen_full.jsonl_sha256"], frozen["frozen_full.meta.jsonl_sha256"]) \
            or go92 != str(rows92):
        raise SystemExit("sft/v92 differs from its FREEZE_MANIFEST (sha256 or V92_TRAIN_GO)")
    rewrite = man92["path_rewrite"]
    v92_commit = man92["data"]["code_commit"]
    timing["v92_check"] = round(time.time() - t_start, 1)

    # grounded rows of v9.2 by dataset
    t = time.time()
    by_ds: dict[str, list[int]] = defaultdict(list)
    meta_rows: dict[int, tuple[str, str, str]] = {}
    n = 0
    with open(v92 / "full.meta.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            n += 1
            m = json.loads(line)
            if m["task"] in GROUNDED:
                by_ds[m["dataset_id"]].append(i)
                meta_rows[i] = (m["sample_id"], m["task"], line)
    if n != rows92:
        raise SystemExit(f"full.meta.jsonl has {n} rows, the manifest says {rows92}")
    if a.datasets:
        by_ds = {d: v for d, v in by_ds.items() if d in set(a.datasets)}
    sizes = {d: len(v) for d, v in by_ds.items()}
    quota = apportion(sizes, a.k)
    order = {d: candidate_order(d, v) for d, v in by_ds.items() if quota[d] > 0}
    want_lines = {i for d in order for i in order[d]}
    lines92: dict[int, str] = {}
    with open(v92 / "full.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in want_lines:
                lines92[i] = line
    timing["read_v92"] = round(time.time() - t, 1)
    _log(logf, f"v9.2: {n} rows, {sum(sizes.values())} grounded in {len(sizes)} datasets; {len(order)} datasets with "
               f"a quota (K {a.k})")

    # replay inputs per dataset, checked against the shard manifests
    t = time.time()
    entries, ledger = load_entries(), load_ledger()
    mixd = dict(MixConfig.load(Path(a.mixture)).__dict__)
    drops = json.loads(Path(a.drops).read_text())
    view = MixConfig(**mixd).view_config().__dict__
    tasks, inputs_report = [], {}
    for d in sorted(order, key=lambda d: (-quota[d], d)):
        cur = entries.get(d)
        row = ledger.get(d) or {}
        if cur is None or cur.get("role", "train") != "train" or cur.get("training_hold") \
                or row.get("status") != "approved":
            raise SystemExit(f"{d}: not trainable now (registry role / training_hold / ledger status)")
        assert_dataset_not_excluded(cur["name"])
        sd = Path(a.shards) / d
        assert_not_quarantined(sd)
        man = json.loads((sd / "manifest.json").read_text())
        bi = man["build_inputs"]
        mix = {k: v for k, v in mixd.items() if k not in ("dataset_scale", "workers")}
        mix["dataset_scale"] = float((mixd.get("dataset_scale") or {}).get(d, 1.0))
        drop = drops[d]
        got = {"drop": _digest({k: drop[k] for k in ("records", "bad_groups", "unreadable_relpaths")}),
               "mix": _digest(mix)}
        bad = [k for k in got if got[k] != bi.get(k)]
        if bad:
            raise SystemExit(f"{d}: replay inputs differ from the shard's build_inputs: {bad}")
        entry, src = replay_entry(d, bi["entry"], cur, v92_commit)
        from data_engine.adapters.core import compact_root
        assert_not_quarantined(compact_root() / d)
        cm = json.loads((compact_root() / d / "manifest.json").read_text())
        if _digest({k: cm.get(k) for k in ("config_hash", "code_hash", "records", "created")}) != bi["compact"]:
            raise SystemExit(f"{d}: compact cache differs from the shard's build_inputs")
        inputs_report[d] = {"entry": src, "render_code_of_shard": bi.get("code")}
        cands = [(i, meta_rows[i][0], meta_rows[i][1], lines92[i], meta_rows[i][2]) for i in order[d]]
        tasks.append({"dataset_id": d, "quota": quota[d], "candidates": cands, "entry": entry, "drop": drop,
                      "mix": mixd, "view": view, "shard_dir": str(sd), "render_errors": man.get("render_errors"),
                      "rewrite": rewrite, "scratch": str(scratch), "img_dir": str(out / "images")})
    timing["inputs"] = round(time.time() - t, 1)
    n_git = sum(1 for v in inputs_report.values() if v["entry"] != "current")
    _log(logf, f"replay inputs checked for {len(tasks)} datasets ({n_git} entries from git {v92_commit[:7]})")

    # render
    t = time.time()
    results = {}
    import multiprocessing as mp
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("forkserver")) as ex:
        futs = {ex.submit(dataset_worker, tk): tk["dataset_id"] for tk in tasks}
        for fut in as_completed(futs):
            r = fut.result()
            results[r["dataset_id"]] = r
            err = f" ERROR {r['error']}" if r["error"] else ""
            _log(logf, f"{len(results)}/{len(tasks)} {r['dataset_id']}: {len(r['accepted'])}/{r['quota']} accepted, "
                       f"{len(r['failures'])} failed, {r['seconds']} s{err}")
    timing["render"] = round(time.time() - t, 1)

    # assemble
    t = time.time()
    replace = {}
    for r in results.values():
        for x in r["accepted"]:
            replace[x["line"]] = (x["new_line"], x["new_meta"])
    tmp_j, tmp_m = out / "full.jsonl.part", out / "full.meta.jsonl.part"
    asm = assemble(v92 / "full.jsonl", v92 / "full.meta.jsonl", tmp_j, tmp_m, replace)
    tmp_j.replace(out / "full.jsonl")
    tmp_m.replace(out / "full.meta.jsonl")
    acc = sorted((x for r in results.values() for x in r["accepted"]), key=lambda x: x["line"])
    (out / "images.sha256").write_text("".join(f"{x['image_sha256']}  {x['image']}\n" for x in acc))
    timing["assemble"] = round(time.time() - t, 1)

    # verify
    t = time.time()
    ver = verify_dir(out, v92)
    timing["verify"] = round(time.time() - t, 1)
    ok = (ver["rows"] == rows92 and not ver["problems"] and asm["rows"] == rows92
          and ver["a1_rows"] == len(replace) and not any(r["error"] for r in results.values()))
    report = build_report(a, results, quota, sizes, inputs_report, asm, ver, timing, t_start)
    (out / "a1_build_report.json").write_text(json.dumps(report, indent=1))
    manifest = {
        "made_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "spec": SPEC,
        "code": {"commit": commit, "repo": str(REPO), "branch": _git("rev-parse", "--abbrev-ref", "HEAD").strip(),
                 "module": "data_engine/a1_overlay.py", "dirty": bool(status)},
        "derives_from": {
            "dir": str(v92), "freeze_manifest": str(v92 / "FREEZE_MANIFEST.json"),
            "freeze_manifest_sha256": _sha256_file(v92 / "FREEZE_MANIFEST.json"),
            "full.jsonl_sha256": sha_j, "full.meta.jsonl_sha256": sha_m, "rows": rows92, "V92_TRAIN_GO": go92,
            "v92_code_commit": v92_commit, "v92_render_code": man92["data"].get("render_code"),
            "render_code_now": render_code_digest(),
            "render_code_diff": "data_engine/render.py mentions_laterality: documentation keys (*_note, *_provenance) "
                                "are no metadata values (no grounded v9.2 entry has such a key mentioning laterality)",
            "shards": str(Path(a.shards)), "mixture": {"path": str(a.mixture), "sha256": _sha256_file(a.mixture)},
            "drops": {"path": str(a.drops), "sha256": _sha256_file(a.drops)}},
        "rows": asm["rows"], "k_target": a.k, "a1_rows": len(replace),
        "a1_rows_by_kind": dict(Counter(x["kind"] for x in acc)),
        "described_rows": sum(x["phrase_replaced"] for x in acc),
        "files": {"full.jsonl": {"sha256": asm["full.jsonl_sha256"], "bytes": (out / "full.jsonl").stat().st_size,
                                 "rows": asm["rows"]},
                  "full.meta.jsonl": {"sha256": asm["full.meta.jsonl_sha256"],
                                      "bytes": (out / "full.meta.jsonl").stat().st_size, "rows": asm["rows"]},
                  "images.sha256": {"sha256": _sha256_file(out / "images.sha256"), "images": len(acc)},
                  "a1_build_report.json": {"sha256": _sha256_file(out / "a1_build_report.json")}},
        "images": {"dir": str(out / "images"), "count": len(acc), "bytes": sum(x["image_bytes"] for x in acc),
                   "layout": "images/<dataset_id>/<sample_id>.<ext>; every other row keeps its sft/v92/images path"},
        "verify": {**ver, "ok": ok},
        "train": {"data": str(out / "full.jsonl"), "rows": asm["rows"], "sha256": asm["full.jsonl_sha256"],
                  "go_file": str(out / "A1_TRAIN_GO")},
    }
    (out / "FREEZE_MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    if ok and len(replace) == a.k:
        (out / "A1_TRAIN_GO").write_text(f"{asm['rows']}\n")
        _log(logf, f"A1 build done: {asm['rows']} rows, {len(replace)} A1 rows, sha256 {asm['full.jsonl_sha256']}; "
                   f"A1_TRAIN_GO written")
    else:
        _log(logf, f"A1 build NOT complete (verify {ver['problems']}, A1 rows {len(replace)} of {a.k}); no GO file")
    logf.close()
    return 0 if ok else 1


def build_report(a, results, quota, sizes, inputs_report, asm, ver, timing, t_start) -> dict:
    per, tot_fail, styles = {}, Counter(), defaultdict(Counter)
    for d in sorted(results):
        r = results[d]
        kinds = {}
        for kd in GROUNDED:
            acc = [x for x in r["accepted"] if x["kind"] == kd]
            fl = [x for x in r["failures"] if x["kind"] == kd]
            if not acc and not fl:
                continue
            kinds[kd] = {"k": len(acc), "identity_failures": dict(Counter(x["reason"] for x in fl
                                                                           if x["reason"].startswith("identity:"))),
                         "a1_failures": dict(Counter(x["reason"] for x in fl if x["reason"].startswith("a1:"))),
                         "described": sum(x["phrase_replaced"] for x in acc),
                         "phrase_not_found": sum(1 for x in acc if x["described"] and not x["phrase_replaced"])}
        tot_fail.update(x["reason"] for x in r["failures"])
        per[d] = {"grounded_rows": sizes[d], "quota": quota[d], "k": len(r["accepted"]),
                  "candidates_tried": r["candidates_tried"], "replacements": max(0, r["candidates_tried"] - quota[d]),
                  "shortfall": quota[d] - len(r["accepted"]), "by_kind": kinds, "error": r["error"],
                  "align": r["align"], "replay_entry": inputs_report[d]["entry"], "seconds": r["seconds"]}
        for x in r["accepted"]:
            s = x["style"]
            styles[f"{s['kind']}:color"][s["color"]] += 1
            styles[f"{s['kind']}:mode"][s["mode"]] += 1
            if s["mode"] != "fill":
                styles[f"{s['kind']}:thickness (outline / contour drawn)"][str(s["thickness"])] += 1
            if "fill" in s["mode"]:
                lo = int(s["alpha"] * 10) / 10
                styles[f"{s['kind']}:alpha (fill drawn)"][f"{lo:.1f}-{lo + 0.1:.1f}"] += 1
    acc = [x for r in results.values() for x in r["accepted"]]
    return {
        "spec": SPEC, "choices": choices_text(),
        "k_target": a.k, "k": len(acc), "by_kind": dict(Counter(x["kind"] for x in acc)),
        "datasets_with_quota": len(results), "grounded_rows_v92": sum(sizes.values()),
        "identity_failures": {k: v for k, v in sorted(tot_fail.items()) if k.startswith("identity:")},
        "a1_failures": {k: v for k, v in sorted(tot_fail.items()) if k.startswith("a1:")},
        "replacements": sum(p["replacements"] for p in per.values()),
        "shortfall": sum(max(0, p["shortfall"]) for p in per.values()),
        "described_draw": sum(x["described"] for x in acc),
        "described_prompts": sum(x["phrase_replaced"] for x in acc),
        "phrases_not_found": sum(1 for x in acc if x["described"] and not x["phrase_replaced"]),
        "described_with_several_phrases": sum(1 for x in acc if x["phrases_found"] > 1),
        "described_by_kind": dict(Counter(x["kind"] for x in acc if x["phrase_replaced"])),
        "a1_image_identical_to_v92": sum(x["identical_to_v92"] for x in acc),
        "style_histogram": {k: dict(sorted(v.items())) for k, v in sorted(styles.items())},
        "assemble": asm, "verify": ver, "timing_seconds": {**timing, "total": round(time.time() - t_start, 1)},
        "workers": a.workers, "per_dataset": per,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--k", type=int, default=K_DEFAULT)
    b.add_argument("--v92", default=str(V92))
    b.add_argument("--shards", default=str(SHARDS))
    b.add_argument("--mixture", default=str(MIXTURE))
    b.add_argument("--drops", default=str(DROPS))
    b.add_argument("--out", default=str(OUT))
    b.add_argument("--scratch", default=str(SCRATCH))
    b.add_argument("--workers", type=int, default=16)
    b.add_argument("--datasets", nargs="*", help="smoke runs only: restrict the sample to these datasets")
    b.add_argument("--force", action="store_true", help="remove a non-empty --out first")
    b.add_argument("--allow-dirty", action="store_true", help="smoke runs only: build from uncommitted code")
    v = sub.add_parser("verify")
    v.add_argument("--out", default=str(OUT))
    v.add_argument("--v92", default=str(V92))
    a = ap.parse_args(argv)
    if a.cmd == "build":
        return build(a)
    r = verify_dir(Path(a.out), Path(a.v92))
    print(json.dumps(r, indent=1))
    return 0 if not r["problems"] else 1


if __name__ == "__main__":
    sys.exit(main())
