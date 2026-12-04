"""C0 rotation/flip sensitivity probe (docs/research/volumetric_slicing_2026-11-26.md, proposal C0).

Our own held-out MSV items only (never dev items). Selects the CT and MRI items of the MSV item file (modality from
the dataset's MSV metadata card), drops every item whose question, answer, options or synonyms mention laterality,
and writes one transformed copy of each image with a deterministic per-item choice among the 7 non-identity dihedral
transforms (sha256 of the item id). Ground-truth boxes ([x, y, width, height] in image pixels, continuous
coordinates with the box covering [x, x+w) x [y, y+h)) are mapped into the new frame. Transformed images are written
losslessly (PNG of the decoded pixels), so the only change is the pixel arrangement.

  # 1. items (CPU): <out>/items_orig.jsonl, <out>/items_rot.jsonl (+ images/)
  uv run python -m eval.rotation_probe prepare
  # 2. official protocol, Pass 1 (GPU): one run over both files
  source envs/train/env.sh && CUDA_VISIBLE_DEVICES=<gpu> uv run --project envs/train --no-sync \
      python -m eval.harness_replica.run_official --model <export> --items <out>/items_both.jsonl --out <out>/preds.jsonl
  # 3. strict scoring; prompts not judged before go to <out>/pending.jsonl. Judge them with eval.judge.run_local_judge
  #    into a NEW pair <out>/judge/<name>_requests.jsonl + <name>_verdicts.jsonl (copy pending.jsonl first: every
  #    score call rewrites pending.jsonl); all such pairs are read back as cached verdicts on the next score call.
  uv run python -m eval.rotation_probe score

Filtered items only (docs/compliance.md section 1; eval.msv): prepare reads the FILTERED file of the item set (a raw
name maps to its <stem>_f2.jsonl copy; a set without one is refused), reads the metadata cards from the filtered
metadata file, and records the source in <out>/msv_source.json; score refuses an output directory without that record
or whose source changed since (probes prepared before 2026-12-03 need a new prepare), and leaves out predictions of
items that the prepared files do not hold.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from data_engine.guard import assert_not_quarantined
from eval.msv import UnfilteredMSVError, is_filtered, require_derived, resolve, write_provenance

MSV = Path("/home/prachh/work/mmbu/msv/v1cu")
EVAL = Path("/home/prachh/work/mmbu/eval")
OUT = EVAL / "c0_rotation"
MODALITIES = ("ct", "mri")
LATERALITY = re.compile(r"\b(left|right|lateral|laterality|bilateral|unilateral|contralateral|ipsilateral|lv|rv)\b",
                        re.IGNORECASE)
# PIL Image.Transpose names; order fixed so the per-item choice is reproducible
TRANSFORMS = ("rot90", "rot180", "rot270", "flip_lr", "flip_tb", "transpose", "transverse")
FAMILY = {"rot90": "rot90/270", "rot270": "rot90/270", "rot180": "rot180", "flip_lr": "flip", "flip_tb": "flip",
          "transpose": "transpose", "transverse": "transpose"}


def default_items() -> Path:
    """v1cu items_f2 (filtered); no unfiltered fallback (eval.msv refuses a set without its filtered file)."""
    return resolve(MSV / "items_f2.jsonl")


def choose_transform(item_id: str) -> str:
    return TRANSFORMS[int(hashlib.sha256(item_id.encode()).hexdigest(), 16) % len(TRANSFORMS)]


def transform_box(box, t: str, w: int, h: int) -> list[float]:
    """[x, y, bw, bh] in an image of size (w, h) -> the same region after transform t (PIL semantics:
    ROTATE_90/270 counter-clockwise, TRANSPOSE (x, y) -> (y, x), TRANSVERSE (x, y) -> (h - y, w - x))."""
    x, y, bw, bh = box
    return {"rot90": [y, w - x - bw, bh, bw],
            "rot180": [w - x - bw, h - y - bh, bw, bh],
            "rot270": [h - y - bh, x, bh, bw],
            "flip_lr": [w - x - bw, y, bw, bh],
            "flip_tb": [x, h - y - bh, bw, bh],
            "transpose": [y, x, bh, bw],
            "transverse": [h - y - bh, w - x - bw, bh, bw]}[t]


def transform_image(img, t: str):
    from PIL import Image
    op = {"rot90": Image.Transpose.ROTATE_90, "rot180": Image.Transpose.ROTATE_180,
          "rot270": Image.Transpose.ROTATE_270, "flip_lr": Image.Transpose.FLIP_LEFT_RIGHT,
          "flip_tb": Image.Transpose.FLIP_TOP_BOTTOM, "transpose": Image.Transpose.TRANSPOSE,
          "transverse": Image.Transpose.TRANSVERSE}[t]
    return img.transpose(op)


def mentions_laterality(item: dict) -> bool:
    texts = [item.get("question", ""), str(item.get("answer", "")), *item.get("options", []),
             *item.get("synonyms", [])]
    return any(LATERALITY.search(s) for s in texts)


def dataset_modality() -> dict[str, str]:
    """dataset id -> the most common modality of its metadata items (the filtered metadata file)."""
    mods: dict[str, Counter] = defaultdict(Counter)
    with open(resolve(MSV / "metadata_items.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            mods[r["dataset_id"]][r["metadata_gt"].get("modality", "")] += 1
    return {d: c.most_common(1)[0][0] for d, c in mods.items()}


def task_type(task: str) -> str:
    return task.split("|")[0].strip()


PREPARED = ("items_orig.jsonl", "items_rot.jsonl", "items_both.jsonl")


def prepare(items_path: Path, out: Path) -> dict:
    from PIL import Image
    assert_not_quarantined(str(items_path))
    items_path = resolve(Path(items_path))           # a raw MSV file -> its filtered copy; refused without one
    assert_not_quarantined(str(items_path))
    if not is_filtered(items_path):
        raise UnfilteredMSVError(f"{items_path}: the probe is prepared only from a filtered MSV file (<stem>_f2.jsonl)")
    mod = dataset_modality()
    rows = [json.loads(line) for line in open(items_path)]
    sel = [r for r in rows if mod.get(r["dataset_id"]) in MODALITIES]
    kept = [r for r in sel if not mentions_laterality(r)]
    (out / "images").mkdir(parents=True, exist_ok=True)
    orig, rot = [], []
    for r in kept:
        t = choose_transform(r["id"])
        assert_not_quarantined(r["image"])
        with Image.open(r["image"]) as im:
            im.load()
            w, h = im.size
            timg = transform_image(im, t)
        dst = out / "images" / f"{r['id']}__{t}.png"
        timg.save(dst)
        meta = {"modality": mod[r["dataset_id"]], "transform": t, "family": FAMILY[t], "orig_size": [w, h]}
        orig.append({**r, "id": f"{r['id']}@orig", "probe": {**meta, "transform": "identity"}})
        tr = {**r, "id": f"{r['id']}@{t}", "image": str(dst), "probe": meta}
        if "gt_boxes" in r:
            tr["gt_boxes"] = [transform_box(b, t, w, h) for b in r["gt_boxes"]]
        rot.append(tr)
    for name, data in zip(PREPARED, (orig, rot, orig + rot)):
        with open(out / name, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in data)
    write_provenance(out, {name: items_path for name in PREPARED}, "eval.rotation_probe.prepare")
    summary = {"items_file": str(items_path), "ct_mri_items": len(sel), "laterality_dropped": len(sel) - len(kept),
               "kept": len(kept), "by_transform": dict(Counter(r["probe"]["transform"] for r in rot)),
               "by_modality": dict(Counter(r["probe"]["modality"] for r in rot)),
               "by_task": dict(Counter(task_type(r["task"]) for r in rot))}
    (out / "prepare_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


# --- scoring --------------------------------------------------------------------------------------------------------
def build_cache(extra: list[str], out: Path = OUT):
    """Every stored (judge_requests, verdicts) pair under the eval tree, as eval.strict_rescore does, this probe's own
    <out>/judge/<name>_requests.jsonl + <name>_verdicts.jsonl pairs, plus extras."""
    from eval.harness_replica.official_score import VerdictCache
    cache = VerdictCache()
    for req in sorted(EVAL.glob("*/*/judge_requests.jsonl")):
        cache.add_files(req, req.with_name("verdicts.jsonl"))
    for req, ver in [(EVAL / "strict_rescore" / f"{n}_requests.jsonl", EVAL / "strict_rescore" / f"{n}_verdicts.jsonl")
                     for n in ("rejudge", "rejudge2")]:
        cache.add_files(req, ver)
    for d in sorted(EVAL.glob("*/strict")):
        cache.add_files(d / "pending.jsonl", d / "verdicts.jsonl")
    for req in sorted((out / "judge").glob("*_requests.jsonl")):
        cache.add_files(req, req.with_name(req.name.replace("_requests.jsonl", "_verdicts.jsonl")))
    for pair in extra:
        req, ver = pair.split(",")
        cache.add_files(Path(req), Path(ver))
    return cache


def score_rows(items: dict, preds: list[dict], cache, pending: dict) -> dict[str, int | None]:
    """item id -> strict correctness (0/1), or None while a judge verdict is still missing."""
    from eval.harness_replica.official_parse import parse_pass1
    from eval.harness_replica.official_score import judge_prompt, needs_judge, pass1_correct
    from eval.harness_replica.prompts import PASS1_ANSWER_KEY
    out = {}
    for p in preds:
        it = items[p["id"]]
        p1 = parse_pass1(p["raw"], PASS1_ANSWER_KEY, bool(p.get("opened_think")))
        v = None
        if needs_judge(it, p1):
            pr = judge_prompt(it, p1)
            v = cache.get(pr)
            if v is None:
                pending[pr] = p["id"]
                out[p["id"]] = None
                continue
        out[p["id"]] = int(pass1_correct(it, p1, v))
    return out


def paired_bootstrap(a: list[int], b: list[int], groups: list[str] | None = None, n: int = 10000,
                     seed: int = 0) -> tuple[float, float]:
    """95% percentile CI of mean(b) - mean(a); resampling items, or whole groups (cluster bootstrap) if given."""
    rng = random.Random(seed)
    if groups is None:
        groups = [str(i) for i in range(len(a))]
    by_g: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        by_g[g].append(i)
    keys = list(by_g)
    deltas = []
    for _ in range(n):
        da = db = cnt = 0
        for _ in keys:
            for i in by_g[keys[rng.randrange(len(keys))]]:
                da += a[i]
                db += b[i]
                cnt += 1
        deltas.append((db - da) / cnt)
    deltas.sort()
    return round(deltas[int(0.025 * n)], 4), round(deltas[int(0.975 * n) - 1], 4)


def summarize(pairs: list[dict], n_boot: int) -> dict:
    a = [p["orig"] for p in pairs]
    b = [p["rot"] for p in pairs]
    n = len(pairs)
    if not n:
        return {"n": 0}
    lo, hi = paired_bootstrap(a, b, None, n_boot)
    res = {"n": n, "orig_acc": round(sum(a) / n, 4), "rot_acc": round(sum(b) / n, 4),
           "delta": round((sum(b) - sum(a)) / n, 4), "ci95_item": [lo, hi],
           "lost": sum(x and not y for x, y in zip(a, b)), "gained": sum(y and not x for x, y in zip(a, b))}
    if len({p["group"] for p in pairs}) > 1:
        res["ci95_group"] = list(paired_bootstrap(a, b, [p["group"] for p in pairs], n_boot, seed=1))
    return res


def score(out: Path, extra: list[str], n_boot: int, reference: Path | None) -> dict:
    source = require_derived(out / "items_both.jsonl")  # prepared from an unchanged filtered file; refused otherwise
    items = {r["id"]: r for r in map(json.loads, open(out / "items_both.jsonl"))}
    preds = [p for p in map(json.loads, open(out / "preds.jsonl")) if p["id"] in items]
    cache = build_cache(extra, out)
    pending: dict[str, str] = {}
    correct = score_rows(items, preds, cache, pending)
    with open(out / "pending.jsonl", "w") as f:
        for i, (pr, item_id) in enumerate(pending.items()):
            f.write(json.dumps({"id": f"{item_id}#{i}", "prompt": pr}) + "\n")
    base = defaultdict(dict)
    for pid, c in correct.items():
        stem, tag = pid.rsplit("@", 1)
        base[stem]["orig" if tag == "orig" else "rot"] = c
    pairs = []
    for stem, d in base.items():
        if d.get("orig") is None or d.get("rot") is None:
            continue
        it = items[next(k for k in items if k.startswith(stem + "@") and not k.endswith("@orig"))]
        pairs.append({"id": stem, "orig": d["orig"], "rot": d["rot"], "group": f"{it['dataset_id']}/{it['group']}",
                      "dataset": it["dataset_id"], "modality": it["probe"]["modality"], "task": task_type(it["task"]),
                      "transform": it["probe"]["transform"], "family": it["probe"]["family"]})
    rep = {"items_source": str(source), "n_preds": len(preds), "pending_judge_prompts": len(pending),
           "cached_verdicts": len(cache.by_prompt),
           "n_pairs": len(pairs), "overall": summarize(pairs, n_boot)}
    for key in ("modality", "task", "family", "transform", "dataset"):
        rep[f"by_{key}"] = {v: summarize([p for p in pairs if p[key] == v], n_boot // 5)
                            for v in sorted({p[key] for p in pairs})}
    for mod in sorted({p["modality"] for p in pairs}):
        rep[f"by_task_{mod}"] = {v: summarize([p for p in pairs if p["modality"] == mod and p["task"] == v],
                                              n_boot // 5) for v in sorted({p["task"] for p in pairs})}
    if reference and reference.exists():     # run-to-run noise: same model + harness, earlier run on the originals
        ref = {r["id"]: r for r in map(json.loads, open(reference))}
        same = diff = 0
        for p in preds:
            stem, tag = p["id"].rsplit("@", 1)
            if tag == "orig" and stem in ref:
                same += ref[stem]["raw"] == p["raw"]
                diff += ref[stem]["raw"] != p["raw"]
        ref_items = {stem: {**items[stem + "@orig"], "id": stem} for stem in base if stem in ref}
        ref_correct = score_rows(ref_items, [ref[s] for s in ref_items], cache, {})
        flips = sum(1 for s, c in ref_correct.items() if c is not None and base[s].get("orig") is not None
                    and c != base[s]["orig"])
        rep["reference_run"] = {"path": str(reference), "identical_raw": same, "different_raw": diff,
                                "correctness_flips_vs_reference": flips,
                                "reference_acc": round(sum(c for c in ref_correct.values() if c is not None)
                                                       / max(1, sum(c is not None for c in ref_correct.values())), 4)}
    with open(out / "pairs.jsonl", "w") as f:
        f.writelines(json.dumps(p) + "\n" for p in pairs)
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--items", type=Path, default=None)
    p.add_argument("--out", type=Path, default=OUT)
    s = sub.add_parser("score")
    s.add_argument("--out", type=Path, default=OUT)
    s.add_argument("--extra-verdicts", nargs="*", default=[])
    s.add_argument("--n-boot", type=int, default=10000)
    s.add_argument("--reference", type=Path, default=EVAL / "kd96_t3_08b_v6" / "official_v1cu_f" / "preds.jsonl")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        print(json.dumps(prepare(a.items or default_items(), a.out), indent=1))
    else:
        rep = score(a.out, a.extra_verdicts, a.n_boot, a.reference)
        print(json.dumps({k: rep[k] for k in ("n_preds", "pending_judge_prompts", "n_pairs", "overall")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
