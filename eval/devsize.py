"""Dev-size MSV gate: our MSV items at the public-dev 25th-percentile image size (299 px) and below (224 px).

Why: the public-dev aggregate image-size design statistic (docs/compliance.md section 2 (a); feature_list.json feat-011,
the same basis as data_engine.harness_view's 512 px cap and JPEG quality 75) has a longest-side median of 512 px and a
25th percentile of 299 px. Our training renders and MSV items are capped at 512 px without upscaling, and the MSV items
mostly sit at the cap (v1cu items_f: 65% exactly 512 px, 25th percentile 384 px); a chest probe (2026-11-27) found that
every checkpoint loses 9-13 points at 299 px and 13-18 at 224 px. This module puts that regime into the regular
evaluation. It reads OUR MSV items only, never the public dev set, and uses the aggregate statistic only to pick the
default sizes.

Build (CPU; deterministic: the same inputs and Pillow/libjpeg build give byte-identical outputs). For every item of an
MSV item file, <root>/<set>_<px>/ gets:
  - the image with its longest side capped at <px>: a larger image is downscaled (bicubic, aspect kept, longest side
    exactly <px>) and stored as JPEG quality 75 (the dev statistic; Pillow's default 4:2:0 subsampling, as harness_view
    stores); an image already at or below <px> is copied byte for byte. Cap semantics keep the set complete, so its
    accuracy is comparable with the original-size score, and the unchanged items measure run-to-run noise;
  - gt_boxes ([x, y, width, height] in stored-image pixels) mapped exactly into the new frame with the per-axis factors
    new_w / w and new_h / h (Pillow maps the full source extent onto the full target extent), kept as floats;
  - the id '<id>@px<px>' (the base id is also item['devsize']['base_id']); question, options, answer, synonyms and task
    are unchanged, so judge prompts, and hence cached verdicts, are shared with the original-size runs;
  - item['devsize']: px, base_id, orig_image, orig_size, size, resized, scale, jpeg_quality, modality (registry card),
    text_states_size, sha256 of the stored file.
<set>_<px>/manifest.json records the counts, the source file's hash and the library versions.

Filtered items only (docs/compliance.md section 1; eval.msv): a set is built only from a FILTERED MSV file (an item
file given by its raw name is read as its <stem>_f2.jsonl copy; a file without one is refused), and
<set>_<px>/msv_source.json records that source and its sha256 (eval.msv.write_provenance). verify, plan and score refuse
a set without that record or whose source changed since (e.g. the sets built from v1cu items_f before 2026-12-03); the
runner (eval.harness_replica.run_official) checks the same record. The v1cu set is v1cu_f2 (v1cu items_f_f2).

Caveats:
  - Overlays (box outlines, mask fills and contours of the grounded items) stay as rendered at the original size and are
    downscaled with the image, so strokes thin. A 512 px original's 1-4 px box stroke (data_engine.overlay) becomes 0.58
    times as wide at 299 px and 0.44 times at 224 px, and a 1 px stroke blends into its neighbours at reduced contrast.
    An image stored small by its source carries an overlay drawn at its own resolution, so grounded-item losses here
    overstate the overlay-visibility part.
  - A resized image is a second JPEG generation (MSV images are JPEG quality 70-95); dev images are presumably
    compressed once.
  - Question texts that state a pixel size (PanNuke 'A 256 x 256 pixel patch', figshare_brain_tumor_cheng '512 x 512
    pixels') are kept verbatim, so they no longer match a resized image (item['devsize']['text_states_size']).
  - Each set is one stress point (every image at most <px>), not a dev-matched mixture of sizes.

Score (CPU): strict official parsing of Pass-1 predictions (eval.rotation_probe.score_rows: official_parse +
official_score) with judge verdicts cached by prompt (eval.rotation_probe.build_cache, plus every run's
<eval>/<run>/devsize/judge/ pairs and the rotation probes' judge pairs; the scored runs' own pairs are read last, so
their original-size accuracy reproduces eval_official.sh's strict report). Prompts without a verdict go to
<eval>/<run>/devsize/pending.jsonl for eval.judge.run_local_judge and count as wrong until judged. Reported per set and
size: accuracy overall, per modality (registry card), per task (and per dataset, without intervals); paired against the
same run at the original size (all items, and resized items only); with --vs, against another run at every size, plus
the interaction (size effect of --run minus that of --vs). The original-size predictions are eval/eval_official.sh's
official_v1cu_f for v1cu_f2, else <eval>/<run>/devsize/<set>_orig/; original-size predictions may also hold items that
the filtered source dropped (eval_official.sh runs before 2026-12-03 read v1cu items_f): those are not scored. 95%
intervals: cluster bootstrap over dataset/group (whole patients or cases resampled).

  uv run python -m eval.devsize build [--sets v1cu_f2 new_v8 ...] [--px 299 224]    # or --items <file> --name <set>
  uv run python -m eval.devsize verify [--sets v1cu_f2] [--px 299 224]
  eval/eval_devsize.sh <run> <gpu> [gpu_mem]                                        # predictions, judge, report
  uv run python -m eval.devsize score --run <run> [--vs <run>] [--sets v1cu_f2] [--px 299 224]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import shutil
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from data_engine.guard import assert_not_quarantined
from eval.msv import UnfilteredMSVError, is_filtered, require_derived, resolve, write_provenance

REPO_ROOT = Path(__file__).resolve().parents[1]
MSV = Path("/home/prachh/work/mmbu/msv")
ROOT = MSV / "devsize"
EVAL = Path("/home/prachh/work/mmbu/eval")
DEFAULT_PX = (299, 224)
JPEG_QUALITY = 75
SUFFIX = "@px"
SETS = {"v1cu_f2": MSV / "v1cu" / "items_f_f2.jsonl",
        "new_v8": MSV / "new_v8" / "items_f2.jsonl",
        "new_v8_ext1": MSV / "new_v8_ext1" / "items_f2.jsonl",
        "new_v8_ext2": MSV / "new_v8_ext2" / "items_f2.jsonl"}
DEFAULT_SET = "v1cu_f2"
# Original-size Pass-1 predictions that eval/eval_official.sh already writes per run (same runner, the filtered items
# file since 2026-12-03; a superset of it before).
OFFICIAL_ORIG = {"v1cu_f2": "official_v1cu_f"}
SIZE_BASIS = ("public-dev aggregate image-size design statistic (docs/compliance.md section 2 (a); feature_list.json "
              "feat-011): longest side median 512 px, 25th percentile 299 px")
STATED_SIZE = re.compile(r"\b(\d{2,4})\s*(?:x|×|by)\s*(\d{2,4})\s*-?\s*(?:pixels?|px)\b", re.IGNORECASE)
TEXT_FIELDS = ("dataset_id", "group", "msv_split", "task", "answer", "synonyms", "options", "question")


# --- ids, geometry ----------------------------------------------------------------------------------------------------
def devsize_id(base: str, px: int) -> str:
    return f"{base}{SUFFIX}{px}"


def base_of(item_id: str) -> str:
    """'<id>@px<px>' -> '<id>'; an id without the suffix is returned unchanged."""
    stem, sep, tail = item_id.rpartition(SUFFIX)
    return stem if sep and tail.isdigit() else item_id


def capped_size(w: int, h: int, px: int) -> tuple[int, int] | None:
    """(new_w, new_h) with the longest side exactly px and the aspect kept, or None when max(w, h) <= px (kept)."""
    if max(w, h) <= px:
        return None
    if w >= h:
        return px, max(1, round(h * px / w))
    return max(1, round(w * px / h)), px


def scale_box(box, sx: float, sy: float) -> list[float]:
    """[x, y, width, height] in the source frame -> the same region in a frame resized by (sx, sy)."""
    x, y, bw, bh = box
    return [x * sx, y * sy, bw * sx, bh * sy]


def states_other_size(text: str, size: tuple[int, int]) -> bool:
    """Does the text state a 'W x H pixel(s)' size that differs from `size`?"""
    sizes = {tuple(size), tuple(size)[::-1]}
    return any((int(a), int(b)) not in sizes for a, b in STATED_SIZE.findall(text or ""))


# --- small helpers ----------------------------------------------------------------------------------------------------
def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", s)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _task(item: dict) -> str:
    return item["task"].split("|")[0].strip()


def _quantiles(xs: list[int]) -> dict:
    xs = sorted(xs)
    if not xs:
        return {}
    q = lambda p: xs[int(p * (len(xs) - 1))]  # noqa: E731
    return {"min": xs[0], "p25": q(0.25), "median": q(0.5), "p75": q(0.75), "max": xs[-1]}


@lru_cache(maxsize=1)
def dataset_modalities() -> dict[str, str]:
    """dataset id -> the registry card's modality (per-class overrides change body_part only, never the modality)."""
    from data_engine.registry.ledger import load_entries
    return {d: str((e.get("metadata") or {}).get("modality") or "unknown") for d, e in load_entries().items()}


@lru_cache(maxsize=4)
def _quant_tables(quality: int) -> dict:
    """Quantization tables Pillow writes for an RGB JPEG at `quality` (the reference for the quality check)."""
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buf, format="JPEG", quality=quality)
    with Image.open(io.BytesIO(buf.getvalue())) as im:
        return dict(im.quantization)


def _refuse_repo_path(p: Path) -> None:
    rp = p.resolve()
    if rp == REPO_ROOT or REPO_ROOT in rp.parents:
        raise ValueError(f"{p}: dev-size items and images never go into the repository (CLAUDE.md storage rules)")


def set_dir(root: Path, name: str, px: int) -> Path:
    return Path(root) / f"{name}_{px}"


# --- build ------------------------------------------------------------------------------------------------------------
def build_set(items_path: Path, name: str, px: int, root: Path = ROOT, quality: int = JPEG_QUALITY,
              force: bool = False) -> dict:
    """Write <root>/<name>_<px>/{items.jsonl, manifest.json, msv_source.json, images/} (module docstring) from the
    filtered file of `items_path`; returns the manifest."""
    import PIL
    from PIL import Image, features

    from eval.harness_replica.images import to_rgb_like_qwen_vl_utils
    assert_not_quarantined(Path(items_path))
    items_path = resolve(Path(items_path))            # a raw MSV file -> its filtered copy; refused without one
    assert_not_quarantined(items_path)
    if not is_filtered(items_path):
        raise UnfilteredMSVError(f"{items_path}: dev-size sets are built only from a filtered MSV file "
                                 "(<stem>_f2.jsonl; docs/compliance.md section 1)")
    if px < 16:
        raise ValueError(f"px={px}: too small")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", name):
        raise ValueError(f"set name {name!r}: use letters, digits, '.', '_' or '-'")
    out = set_dir(Path(root).absolute(), name, px)
    _refuse_repo_path(out)
    if out.exists() and not force:
        raise FileExistsError(f"{out} exists; pass --force to rebuild (unchanged inputs rebuild byte-identically)")
    rows = _read_jsonl(items_path)
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{items_path}: duplicate item ids")
    if any(base_of(i) != i for i in ids):
        raise ValueError(f"{items_path}: ids already carry a dev-size suffix ({SUFFIX}<px>)")
    mods = dataset_modalities()
    tmp = out.with_name(f".{out.name}.tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    seen: set[Path] = set()
    out_rows = []
    for r in rows:
        src = Path(r["image"])
        assert_not_quarantined(src)
        with Image.open(src) as im:
            w, h = im.size
            new = capped_size(w, h, px)
            rel = Path("images") / _safe(r["dataset_id"]) / (_safe(r["id"]) + (".jpg" if new else src.suffix.lower()))
            if rel in seen:
                raise ValueError(f"two items map to {rel}")
            seen.add(rel)
            dst = tmp / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if new:
                small = to_rgb_like_qwen_vl_utils(im).resize(new, Image.Resampling.BICUBIC)
                small.save(dst, format="JPEG", quality=quality)
            else:
                shutil.copyfile(src, dst)
        size = new or (w, h)
        sx, sy = size[0] / w, size[1] / h
        row = {**r, "id": devsize_id(r["id"], px), "image": str(out / rel)}
        if new and r.get("gt_boxes"):
            row["gt_boxes"] = [scale_box(b, sx, sy) for b in r["gt_boxes"]]
        row["devsize"] = {"px": px, "base_id": r["id"], "orig_image": str(src), "orig_size": [w, h],
                          "size": list(size), "resized": new is not None, "scale": [sx, sy],
                          "jpeg_quality": quality if new else None, "modality": mods.get(r["dataset_id"], "unknown"),
                          "text_states_size": new is not None and states_other_size(r.get("question", ""), size),
                          "sha256": _sha256(dst)}
        out_rows.append(row)
    with open(tmp / "items.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in out_rows)
    by_task: dict = defaultdict(Counter)
    by_mod: dict = defaultdict(Counter)
    for r in out_rows:
        d = r["devsize"]
        for tab, key in ((by_task, _task(r)), (by_mod, d["modality"])):
            tab[key]["n"] += 1
            tab[key]["resized"] += d["resized"]
    manifest = {
        "name": name, "px": px, "items": "items.jsonl", "items_sha256": _sha256(tmp / "items.jsonl"),
        "source_items": str(items_path), "source_sha256": _sha256(items_path), "n_items": len(out_rows),
        "n_resized": sum(r["devsize"]["resized"] for r in out_rows),
        "n_kept": sum(not r["devsize"]["resized"] for r in out_rows),
        "n_boxes_scaled": sum(len(r.get("gt_boxes") or []) for r in out_rows if r["devsize"]["resized"]),
        "n_text_states_size": sum(r["devsize"]["text_states_size"] for r in out_rows),
        "jpeg_quality": quality, "resample": "bicubic (Pillow)", "jpeg_subsampling": "Pillow default (4:2:0)",
        "size_basis": SIZE_BASIS,
        "orig_longest_side": _quantiles([max(r["devsize"]["orig_size"]) for r in out_rows]),
        "longest_side": _quantiles([max(r["devsize"]["size"]) for r in out_rows]),
        "by_task": {k: dict(v) for k, v in sorted(by_task.items())},
        "by_modality": {k: dict(v) for k, v in sorted(by_mod.items())},
        "pillow": PIL.__version__, "libjpeg_turbo": features.version("libjpeg_turbo"),
        "builder": "eval.devsize.build_set",
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    write_provenance(tmp, {"items.jsonl": items_path}, "eval.devsize.build_set")      # eval.msv: the filtered source
    if out.exists():                                   # --force: swap in the new build, then drop the old one
        old = out.with_name(f".{out.name}.old")
        if old.exists():
            shutil.rmtree(old)
        out.rename(old)
        tmp.rename(out)
        shutil.rmtree(old)
    else:
        tmp.rename(out)
    return manifest


def load_manifest(root: Path, name: str, px: int) -> dict:
    p = set_dir(root, name, px) / "manifest.json"
    if not p.is_file():
        raise SystemExit(f"{p.parent} is not built: uv run python -m eval.devsize build --sets {name} --px {px}")
    return json.loads(p.read_text())


def filtered_source(out: Path) -> Path:
    """The filtered MSV file a built set comes from: its msv_source.json record must hold (eval.msv.require_derived:
    a filtered source with the recorded sha256) and name the manifest's source_items; UnfilteredMSVError otherwise."""
    out = Path(out)
    src = require_derived(out / "items.jsonl")
    man = json.loads((out / "manifest.json").read_text())
    if Path(man["source_items"]) != src:
        raise UnfilteredMSVError(f"{out}: msv_source.json names {src}, the manifest {man['source_items']}")
    return src


def verify_set(out: Path) -> dict:
    """Re-check a built set against its manifest and source items: built from a filtered MSV file that is unchanged
    (filtered_source; refused otherwise); image present with the recorded hash and size; nothing above px; a resized
    image is a JPEG at the recorded quality with its longest side exactly px; an image larger than px is never left
    unchanged; a kept image is byte-identical to its source; text fields unchanged; boxes equal the exact scaling of
    the source boxes."""
    from PIL import Image
    out = Path(out).absolute()
    filtered_source(out)
    man = json.loads((out / "manifest.json").read_text())
    px = man["px"]
    rows = _read_jsonl(out / "items.jsonl")
    source = Path(man["source_items"])
    assert_not_quarantined(source)
    src = {r["id"]: r for r in _read_jsonl(source)}
    problems = []
    if _sha256(source) != man["source_sha256"]:
        problems.append(f"{source} changed since the build (source_sha256); rebuild with --force")
    if _sha256(out / "items.jsonl") != man["items_sha256"]:
        problems.append("items.jsonl differs from the manifest's items_sha256")
    if len(rows) != len(src) or {r["devsize"]["base_id"] for r in rows} != set(src):
        problems.append("item ids differ from the source items")
    tables = _quant_tables(man["jpeg_quality"])
    for r in rows:
        d, p = r["devsize"], Path(r["image"])
        s = src.get(d["base_id"])
        if s is None or r["id"] != devsize_id(d["base_id"], px):
            problems.append(f"{r['id']}: id does not map to a source item")
            continue
        if any(r.get(k) != s.get(k) for k in TEXT_FIELDS):
            problems.append(f"{r['id']}: text fields differ from the source")
        if out not in p.parents:
            problems.append(f"{r['id']}: image {p} lies outside the set directory")
            continue
        if not p.is_file() or _sha256(p) != d["sha256"]:
            problems.append(f"{r['id']}: image missing or changed since the build")
            continue
        with Image.open(p) as im:
            size, fmt, q = list(im.size), im.format, getattr(im, "quantization", None)
        if size != d["size"] or max(size) > px:
            problems.append(f"{r['id']}: stored size {size} (recorded {d['size']}, cap {px})")
        if max(d["orig_size"]) > px and (not d["resized"] or max(size) != px):
            problems.append(f"{r['id']}: {d['orig_size']} image left unchanged although larger than {px} px")
        if d["resized"]:
            if fmt != "JPEG" or q != tables:
                problems.append(f"{r['id']}: not a quality-{man['jpeg_quality']} JPEG")
            sx, sy = size[0] / d["orig_size"][0], size[1] / d["orig_size"][1]
            if s.get("gt_boxes") and r.get("gt_boxes") != [scale_box(b, sx, sy) for b in s["gt_boxes"]]:
                problems.append(f"{r['id']}: boxes are not the exact scaling of the source boxes")
        else:
            assert_not_quarantined(s["image"])
            if d["sha256"] != _sha256(Path(s["image"])) or r.get("gt_boxes") != s.get("gt_boxes"):
                problems.append(f"{r['id']}: kept item differs from its source")
    return {"set": out.name, "px": px, "n_items": len(rows), "n_resized": sum(r["devsize"]["resized"] for r in rows),
            "n_problems": len(problems), "problems": problems[:50]}


# --- predictions: where they live, which are missing ------------------------------------------------------------------
def orig_preds(run: str, name: str, eval_root: Path = EVAL) -> Path | None:
    """Original-size predictions of `run` on the set's source items, or None."""
    cands = [eval_root / run / OFFICIAL_ORIG[name] / "preds.jsonl"] if name in OFFICIAL_ORIG else []
    cands.append(eval_root / run / "devsize" / f"{name}_orig" / "preds.jsonl")
    return next((p for p in cands if p.is_file() and p.stat().st_size > 0), None)


def px_preds(run: str, name: str, px: int, eval_root: Path = EVAL) -> Path:
    return eval_root / run / "devsize" / f"{name}_{px}" / "preds.jsonl"


def plan(run: str, sets, pxs, root: Path = ROOT, eval_root: Path = EVAL) -> list[tuple[str, str]]:
    """(items file, predictions file) of every Pass-1 job `run` still needs; the GPU script runs them in order. Every
    set must come from an unchanged filtered MSV file (filtered_source; refused otherwise)."""
    jobs = []
    for name in sets:
        for px in pxs:
            load_manifest(root, name, px)                  # 'not built' before the filter check
        sources = {str(filtered_source(set_dir(root, name, px))) for px in pxs}
        if len(sources) != 1:
            raise SystemExit(f"{name}: the {list(pxs)} px sets come from different source files {sorted(sources)}")
        if orig_preds(run, name, eval_root) is None:
            jobs.append((sources.pop(), str(eval_root / run / "devsize" / f"{name}_orig" / "preds.jsonl")))
        for px in pxs:
            p = px_preds(run, name, px, eval_root)
            if not (p.is_file() and p.stat().st_size > 0):
                jobs.append((str(set_dir(root, name, px) / "items.jsonl"), str(p)))
    return jobs


# --- scoring ----------------------------------------------------------------------------------------------------------
def build_cache(extra, out: Path, eval_root: Path = EVAL, runs=()):
    """eval.rotation_probe.build_cache (every stored judge pair of the eval tree, eval_official.sh's strict pairs and
    <out>/judge/ pairs), plus the dev-size judge pairs of every run and the rotation probes' judge pairs. A pair read
    later wins on the rare prompt that two judge batches judged differently (vLLM greedy decoding is not
    batch-invariant; 8 of 7,468 sft_t3_08b_v7 v1cu_f prompts): the scored runs' own judge pairs and eval_official.sh
    strict pair come last, as eval.strict_rescore reads them, so original-size accuracy reproduces their strict
    report."""
    from eval.rotation_probe import build_cache as probe_cache
    cache = probe_cache(list(extra), out)
    for req in sorted(eval_root.glob("*/devsize/judge/*_requests.jsonl")) + \
            sorted(eval_root.glob("c0_rotation*/judge/*_requests.jsonl")):
        cache.add_files(req, req.with_name(req.name.replace("_requests.jsonl", "_verdicts.jsonl")))
    for r in reversed(list(runs)):                     # the first run (--run) is read last
        for d in sorted((eval_root / r).glob("*")):
            cache.add_files(d / "judge_requests.jsonl", d / "verdicts.jsonl")
        cache.add_files(eval_root / r / "strict" / "pending.jsonl", eval_root / r / "strict" / "verdicts.jsonl")
        for req in sorted((eval_root / r / "devsize" / "judge").glob("*_requests.jsonl")):
            cache.add_files(req, req.with_name(req.name.replace("_requests.jsonl", "_verdicts.jsonl")))
    return cache


def score_preds(items: dict, items_path: Path, preds_path: Path, cache, pending: dict,
                extra_ok: bool = False) -> tuple[dict, dict]:
    """({base id: 0 / 1 / None (verdict pending)}, info) for one predictions file. Refuses predictions whose ids differ
    from the items or whose items.sha256 (written by eval/eval_devsize.sh) names another version of the items file.
    extra_ok (original-size predictions): predictions of items that the filtered source dropped are left out first
    (eval_official.sh runs before 2026-12-03 predicted v1cu items_f, a superset of items_f_f2)."""
    from eval.harness_replica.official_parse import parse_pass1
    from eval.harness_replica.prompts import PASS1_ANSWER_KEY
    from eval.rotation_probe import score_rows
    assert_not_quarantined(preds_path)
    preds = _read_jsonl(preds_path)
    n_read = len(preds)
    if extra_ok:
        preds = [p for p in preds if p["id"] in items]
    got = [p["id"] for p in preds]
    if len(set(got)) != len(got) or set(got) != set(items):
        raise SystemExit(f"{preds_path}: predictions do not match {items_path} ({len(set(got) - set(items))} unknown "
                         f"ids, {len(set(items) - set(got))} items without a prediction, {len(got) - len(set(got))} "
                         "duplicates); delete the stale predictions and re-run eval/eval_devsize.sh")
    check = "unverified"
    side = preds_path.parent / "items.sha256"
    if side.is_file():
        if side.read_text().split()[0] != _sha256(items_path):
            raise SystemExit(f"{preds_path}: made from another version of {items_path} (items.sha256 differs); "
                             "delete the stale predictions and re-run eval/eval_devsize.sh")
        check = "verified"
    corr = score_rows(items, preds, cache, pending)
    info = {"preds": str(preds_path), "items_check": check, "n": len(preds), "not_in_items": n_read - len(preds),
            "pending": sum(v is None for v in corr.values()),
            "parse_fail": sum(not parse_pass1(p["raw"], PASS1_ANSWER_KEY, bool(p.get("opened_think"))).ok
                              for p in preds),
            "truncated": sum(bool(p.get("truncated")) for p in preds)}
    return {base_of(i): v for i, v in corr.items()}, info


def cluster_ci(x, y, groups, n_boot: int = 2000, seed: int = 0, chunk: int = 250) -> tuple[float, float]:
    """95% percentile interval of mean(y) - mean(x) over paired items, resampling whole groups with replacement: the
    estimator and percentile indices of eval.rotation_probe.paired_bootstrap, vectorized with numpy."""
    import numpy as np
    keys = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    gi = np.fromiter((keys[g] for g in groups), dtype=np.int64, count=len(groups))
    diff = np.bincount(gi, weights=np.asarray(y, dtype=float) - np.asarray(x, dtype=float), minlength=len(keys))
    cnt = np.bincount(gi, minlength=len(keys)).astype(float)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot)
    for s in range(0, n_boot, chunk):
        draw = rng.integers(0, len(keys), size=(min(chunk, n_boot - s), len(keys)))
        deltas[s:s + len(draw)] = diff[draw].sum(axis=1) / cnt[draw].sum(axis=1)
    deltas.sort()
    return round(float(deltas[int(0.025 * n_boot)]), 4), round(float(deltas[int(0.975 * n_boot) - 1]), 4)


def paired_cell(x, y, groups, n_boot: int, labels: tuple[str, str], seed: int = 0) -> dict:
    n = len(x)
    if not n:
        return {"n": 0}
    lo, hi = cluster_ci(x, y, groups, n_boot, seed)
    return {"n": n, labels[0]: round(sum(x) / n, 4), labels[1]: round(sum(y) / n, 4),
            "delta": round((sum(y) - sum(x)) / n, 4), "ci95": [lo, hi]}


def _acc(vals: list[int]) -> float | None:
    return round(sum(vals) / len(vals), 4) if vals else None


def set_report(run: str, vs: str | None, pxs, meta: dict, corr: dict, info: dict, n_boot: int) -> dict:
    """Tables for one set. meta: base id -> {dataset, group, task, modality, resized: {px: bool}}; corr: (run, size) ->
    {base id: 0 / 1 / None}, size 'orig' or a px; info: (run, size) -> score_preds info. Pending counts as wrong."""
    ids = sorted(meta)
    grp = {b: meta[b]["group"] for b in ids}

    def val(r, size, b):
        return corr[(r, size)].get(b) or 0

    def paired(a, b, sel, labels):
        return paired_cell([val(*a, i) for i in sel], [val(*b, i) for i in sel], [grp[i] for i in sel], n_boot, labels)

    def breakdown(field, fn):
        return {k: fn([i for i in ids if meta[i][field] == k]) for k in sorted({meta[i][field] for i in ids})}

    rep: dict = {"n_items": len(ids), "runs": {}}
    for r in [run] + ([vs] if vs else []):
        rr = rep["runs"][r] = {}
        has_orig = (r, "orig") in corr
        if has_orig:
            plain = lambda sel, r=r: {"n": len(sel), "acc": _acc([val(r, "orig", i) for i in sel])}  # noqa: E731
            rr["orig"] = {**info[(r, "orig")], "acc": _acc([val(r, "orig", i) for i in ids]),
                          "by_modality": breakdown("modality", plain), "by_task": breakdown("task", plain)}
        for px in pxs:
            if (r, px) not in corr:
                continue
            resized = [i for i in ids if meta[i]["resized"][px]]
            kept = [i for i in ids if not meta[i]["resized"][px]]
            cell = {**info[(r, px)], "acc": _acc([val(r, px, i) for i in ids]), "n_resized": len(resized),
                    "n_kept": len(kept), "acc_resized": _acc([val(r, px, i) for i in resized])}
            if has_orig:
                lab = ("acc_orig", "acc_px")
                both = [i for i in kept if corr[(r, "orig")].get(i) is not None and corr[(r, px)].get(i) is not None]

                def cmp(sel, r=r, px=px):
                    return {**paired((r, "orig"), (r, px), sel, lab),
                            "n_resized": sum(meta[i]["resized"][px] for i in sel)}
                cell["vs_orig"] = {"all": paired((r, "orig"), (r, px), ids, lab),
                                   "resized": paired((r, "orig"), (r, px), resized, lab),
                                   "kept_flips": sum(corr[(r, "orig")][i] != corr[(r, px)][i] for i in both)}
                cell["by_modality"] = breakdown("modality", cmp)
                cell["by_task"] = breakdown("task", cmp)
                cell["by_dataset"] = breakdown("dataset", lambda sel, r=r, px=px: {
                    "n": len(sel), "n_resized": sum(meta[i]["resized"][px] for i in sel),
                    "acc_orig": _acc([val(r, "orig", i) for i in sel]), "acc_px": _acc([val(r, px, i) for i in sel])})
            else:
                def plain_px(sel, r=r, px=px):
                    return {"n": len(sel), "acc_px": _acc([val(r, px, i) for i in sel])}
                for field in ("modality", "task", "dataset"):
                    cell[f"by_{field}"] = breakdown(field, plain_px)
            rr[str(px)] = cell
    if vs:
        cmp_rep = rep["vs"] = {}
        lab = ("acc_vs", "acc_run")
        for size in ["orig", *pxs]:
            if (run, size) in corr and (vs, size) in corr:
                runs_cmp = lambda sel, size=size: paired((vs, size), (run, size), sel, lab)  # noqa: E731
                cmp_rep[str(size)] = {"all": runs_cmp(ids), "by_modality": breakdown("modality", runs_cmp),
                                      "by_task": breakdown("task", runs_cmp)}
        for px in pxs:
            if not all(k in corr for k in ((run, "orig"), (run, px), (vs, "orig"), (vs, px))):
                continue

            def inter(sel, px=px):
                x = [val(vs, px, i) - val(vs, "orig", i) for i in sel]
                y = [val(run, px, i) - val(run, "orig", i) for i in sel]
                return paired_cell(x, y, [grp[i] for i in sel], n_boot, ("effect_vs", "effect_run"))
            resized = [i for i in ids if meta[i]["resized"][px]]
            cmp_rep[f"interaction_{px}"] = {"all": inter(ids), "resized": inter(resized),
                                            "by_modality": breakdown("modality", inter),
                                            "by_task": breakdown("task", inter)}
    return rep


def score(run: str, sets=(DEFAULT_SET,), pxs=DEFAULT_PX, vs: str | None = None, extra=(), n_boot: int = 2000,
          root: Path = ROOT, eval_root: Path = EVAL) -> dict:
    """Strict scores of `run` (and `vs`) on the dev-size sets; writes <eval>/<run>/devsize/pending.jsonl and
    report[_vs_<vs>].{json,txt}; returns the report. Every set must come from an unchanged filtered MSV file
    (filtered_source; refused otherwise)."""
    pxs = [int(p) for p in pxs]
    for name in sets:                                   # refuse before anything is written
        for px in pxs:
            load_manifest(root, name, px)
            filtered_source(set_dir(root, name, px))
    out = eval_root / run / "devsize"
    out.mkdir(parents=True, exist_ok=True)
    runs = [run] + ([vs] if vs else [])
    cache = build_cache(extra, out, eval_root, runs)
    pending: dict[str, str] = {}
    rep = {"run": run, "vs": vs, "px": pxs, "n_boot": n_boot, "pending_judge_prompts": 0,
           "cached_verdicts": len(cache.by_prompt), "size_basis": SIZE_BASIS, "sets": {}}
    for name in sets:
        mans = {px: load_manifest(root, name, px) for px in pxs}
        sources = {m["source_items"] for m in mans.values()}
        if len(sources) != 1:
            raise SystemExit(f"{name}: the {pxs} px sets come from different source files {sorted(sources)}")
        source = Path(sources.pop())
        assert_not_quarantined(source)
        orig_items = {r["id"]: r for r in _read_jsonl(source)}
        items_px, meta = {}, {}
        for px in pxs:
            path = set_dir(root, name, px) / "items.jsonl"
            items_px[px] = (path, {r["id"]: r for r in _read_jsonl(path)})
            for it in items_px[px][1].values():
                d = it["devsize"]
                m = meta.setdefault(d["base_id"], {"dataset": it["dataset_id"], "task": _task(it),
                                                   "group": f"{it['dataset_id']}/{it['group']}",
                                                   "modality": d["modality"], "resized": {}})
                m["resized"][px] = d["resized"]
        if set(meta) != set(orig_items) or any(len(m["resized"]) != len(pxs) for m in meta.values()):
            raise SystemExit(f"{name}: the dev-size sets do not cover the same items as {source}; rebuild them")
        corr, info, missing = {}, {}, []
        for r in runs:
            p = orig_preds(r, name, eval_root)
            if p is None:
                missing.append(f"{r} original size")
            else:
                corr[(r, "orig")], info[(r, "orig")] = score_preds(orig_items, source, p, cache, pending,
                                                                   extra_ok=True)
            for px in pxs:
                p = px_preds(r, name, px, eval_root)
                if p.is_file() and p.stat().st_size > 0:
                    corr[(r, px)], info[(r, px)] = score_preds(items_px[px][1], items_px[px][0], p, cache, pending)
                else:
                    missing.append(f"{r} {px} px")
        rep["sets"][name] = {"source_items": str(source), "missing_predictions": missing,
                             **set_report(run, vs, pxs, meta, corr, info, n_boot)}
    rep["pending_judge_prompts"] = len(pending)
    with open(out / "pending.jsonl", "w") as f:
        for i, (prompt, item_id) in enumerate(pending.items()):
            f.write(json.dumps({"id": f"{item_id}#{i}", "prompt": prompt}) + "\n")
    stem = f"report_vs_{_safe(vs)}" if vs else "report"
    (out / f"{stem}.json").write_text(json.dumps(rep, indent=1) + "\n")
    (out / f"{stem}.txt").write_text(format_report(rep) + "\n")
    return rep


# --- text report ------------------------------------------------------------------------------------------------------
def _pct(x) -> str:
    return "   - " if x is None else f"{100 * x:5.1f}"


def _delta(c: dict | None) -> str:
    if not c or not c.get("n"):
        return f"{'n/a':>22}"
    return f"{100 * c['delta']:+5.1f} [{100 * c['ci95'][0]:+5.1f},{100 * c['ci95'][1]:+5.1f}]".rjust(22)


def format_report(rep: dict) -> str:
    L = [f"Dev-size MSV gate (eval.devsize): run {rep['run']}" + (f" vs {rep['vs']}" if rep["vs"] else "") +
         f"; strict official parsing; pending judge prompts {rep['pending_judge_prompts']} (counted wrong until "
         f"judged); 95% CI = cluster bootstrap over dataset/group ({rep['n_boot']} resamples); deltas in points.",
         f"Size basis: {rep['size_basis']}."]
    for name, s in rep["sets"].items():
        L.append(f"\n== {name}: {s['n_items']} items ({s['source_items']})")
        if s["missing_predictions"]:
            L.append(f"   missing predictions: {', '.join(s['missing_predictions'])}")
        for r, rr in s["runs"].items():
            o = rr.get("orig")
            head = (f"original size {_pct(o['acc']).strip()} (pending {o['pending']}, parse failures "
                    f"{o['parse_fail']}, truncated {o['truncated']})") if o else "no original-size predictions"
            L.append(f"-- {r}: {head}")
            L.append(f"   {'px':>4} {'acc':>5} {'resized':>7}  {'delta vs orig, all':>22}  "
                     f"{'delta, resized only':>22}  {'kept flips':>10} {'pending':>7} {'parse-fail':>10}")
            for px in rep["px"]:
                c = rr.get(str(px))
                if not c:
                    L.append(f"   {px:>4} no predictions")
                    continue
                vo = c.get("vs_orig") or {}
                flips = f"{vo['kept_flips']}/{c['n_kept']}" if vo else f"-/{c['n_kept']}"
                L.append(f"   {px:>4} {_pct(c['acc'])} {c['n_resized']:>7}  {_delta(vo.get('all'))}  "
                         f"{_delta(vo.get('resized'))}  {flips:>10} {c['pending']:>7} {c['parse_fail']:>10}")
            for field in ("modality", "task"):
                cats = sorted({k for px in rep["px"] for k in (rr.get(str(px)) or {}).get(f"by_{field}", {})})
                if not cats:
                    continue
                L.append(f"   by {field}: n, original-size acc, then per px: acc and delta vs orig [95% CI] (resized)")
                for k in cats:
                    cells = [(rr.get(str(px)) or {}).get(f"by_{field}", {}).get(k) for px in rep["px"]]
                    first = next(c for c in cells if c)
                    parts = [f"{k[:48]:<48} n={first['n']:>5} orig {_pct(first.get('acc_orig'))}"]
                    for px, c in zip(rep["px"], cells):
                        if not c:
                            parts.append(f"| {px}: n/a")
                        elif "delta" in c:
                            parts.append(f"| {px}: {_pct(c['acc_px'])} {_delta(c)} ({c['n_resized']})")
                        else:
                            parts.append(f"| {px}: {_pct(c['acc_px'])}")
                    L.append("     " + " ".join(parts))
        v = s.get("vs")
        if v:
            L.append(f"-- {rep['run']} minus {rep['vs']} (paired, same items)")
            for size in ["orig", *rep["px"]]:
                c = v.get(str(size))
                if c:
                    a = c["all"]
                    L.append(f"   {str(size):>4}: {rep['vs']} {_pct(a['acc_vs'])}, {rep['run']} {_pct(a['acc_run'])}, "
                             f"delta {_delta(a).strip()}")
                    for field in ("modality", "task"):
                        L.append(f"         by {field}: " + "; ".join(
                            f"{k} {_delta(x).strip()}" for k, x in c[f"by_{field}"].items() if x.get("n")))
            for px in rep["px"]:
                c = v.get(f"interaction_{px}")
                if c:
                    a, rz = c["all"], c["resized"]
                    L.append(f"   interaction {px} px (size effect of {rep['run']} minus that of {rep['vs']}): all "
                             f"{_delta(a).strip()} (effects {100 * a['effect_run']:+.1f} vs "
                             f"{100 * a['effect_vs']:+.1f}); resized only {_delta(rz).strip()}")
                    L.append("         by modality: " + "; ".join(
                        f"{k} {_delta(x).strip()}" for k, x in c["by_modality"].items() if x.get("n")))
    return "\n".join(L)


# --- CLI --------------------------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Dev-size MSV gate (see the module docstring).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the low-resolution item sets (CPU)")
    b.add_argument("--sets", nargs="+", choices=sorted(SETS), default=None,
                   help=f"known filtered MSV item files (default {DEFAULT_SET})")
    b.add_argument("--items", type=Path, default=None,
                   help="any other MSV Pass-1 item file, read as its filtered file (needs --name)")
    b.add_argument("--name", default=None)
    b.add_argument("--px", nargs="+", type=int, default=list(DEFAULT_PX))
    b.add_argument("--quality", type=int, default=JPEG_QUALITY)
    b.add_argument("--root", type=Path, default=ROOT)
    b.add_argument("--force", action="store_true", help="rebuild existing sets")
    v = sub.add_parser("verify", help="re-check built sets")
    v.add_argument("--sets", nargs="+", default=[DEFAULT_SET])
    v.add_argument("--px", nargs="+", type=int, default=list(DEFAULT_PX))
    v.add_argument("--root", type=Path, default=ROOT)
    for cmd, hlp in (("plan", "list the Pass-1 jobs a run still needs (TSV: items, predictions)"),
                     ("score", "strict scores and paired comparisons of a run")):
        p = sub.add_parser(cmd, help=hlp)
        p.add_argument("--run", required=True)
        p.add_argument("--sets", nargs="+", default=[DEFAULT_SET])
        p.add_argument("--px", nargs="+", type=int, default=list(DEFAULT_PX))
        p.add_argument("--root", type=Path, default=ROOT)
        p.add_argument("--eval-root", type=Path, default=EVAL)
        if cmd == "score":
            p.add_argument("--vs", default=None, help="another run for paired comparisons")
            p.add_argument("--extra-verdicts", nargs="*", default=[], help="more req.jsonl,verdicts.jsonl pairs")
            p.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        if a.items is not None:
            if not a.name or a.sets:
                ap.error("--items needs --name and excludes --sets")
            todo = [(a.name, a.items)]
        else:
            todo = [(s, SETS[s]) for s in (a.sets or [DEFAULT_SET])]
        for name, items in todo:
            for px in a.px:
                m = build_set(items, name, px, a.root, a.quality, a.force)
                print(json.dumps({k: m[k] for k in ("name", "px", "n_items", "n_resized", "n_kept", "n_boxes_scaled",
                                                    "n_text_states_size", "longest_side")}
                                 | {"dir": str(set_dir(a.root, name, px))}))
        return 0
    if a.cmd == "verify":
        bad = 0
        for name in a.sets:
            for px in a.px:
                res = verify_set(set_dir(a.root, name, px))
                bad += res["n_problems"]
                print(json.dumps(res))
        return 1 if bad else 0
    if a.cmd == "plan":
        for items, out in plan(a.run, a.sets, a.px, a.root, a.eval_root):
            print(f"{items}\t{out}")
        return 0
    rep = score(a.run, a.sets, a.px, a.vs, a.extra_verdicts, a.n_boot, a.root, a.eval_root)
    print(format_report(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
