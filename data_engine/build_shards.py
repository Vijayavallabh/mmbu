"""Shard builder (feat-014): registry entry + raw data -> deduplicated, class-balanced training shards.

  uv run python -m data_engine.build_shards --datasets pbc_acevedo2020 isic2019 ... [--config configs/mixture.yaml]

Per dataset:
  1. adapters.iter_dataset -> canonical records; only split == "train" is used (holdout is reserved for MSV-ID)
  2. Deduper.filter -> whole-group drop on any reference hit (counts only)
  3. per task in the registry entry: eligible records -> class-uniform plan (per-class quota, repeat cap)
  4. render (overlay at storage resolution, harness view, sample) in a process pool
  5. JSONL shards + manifest (counts per task/class, dedup stats, mmbu_source_risk)
Every sample carries mmbu_source_risk, so a clean mixture is a filter, not a rebuild (docs/compliance.md §4).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from data_engine.adapters.core import iter_dataset
from data_engine.decontam.index import candidate_variants
from data_engine.guard import assert_dataset_not_excluded, assert_not_quarantined
from data_engine.harness_view import ViewConfig
from data_engine.tasks.build import OFFICIAL_META_WEIGHTS, check_meta_style_weights

ROOT = Path("/home/prachh/work/mmbu")


def required_reference_sets() -> set[str]:
    """docs/compliance.md section 4: every training image is deduplicated against ALL reference sets before first use.
    The set names live in the quarantine-allowed builder module, the only code allowed to name the benchmarks. The dev
    set counts once per revision we hold (DEV_SET and DEV_REVISION_SETS, 2026-12-05)."""
    from data_engine.decontam.build_reference_hashes import DEV_REVISION_SETS, DEV_SET, REFERENCE_SETS, TEST_SPLIT_SETS
    return set(REFERENCE_SETS) | set(TEST_SPLIT_SETS) | {DEV_SET} | set(DEV_REVISION_SETS)
REGISTRY = Path(__file__).resolve().parent / "registry" / "datasets"
FETCH_LISTS = Path(__file__).resolve().parent / "fetch_lists"
# Official-test TCGA patients of training datasets that are not on the adapter-pinned tcga_test_patients.json (OCELOT
# test, 2026-11-26): every entry drops their record groups at shard build (apply_exclusions).
TCGA_EXTRA_TEST = FETCH_LISTS / "tcga_test_patients_extra.json"
TCGA_BARCODE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}")


def _ids_in(rec: dict, pattern: re.Pattern) -> set[str]:
    return set(pattern.findall(" ".join(str(rec.get(k) or "") for k in ("group", "relpath", "image_source"))))


def apply_exclusions(entry: dict, records: list[dict], stats: Counter | None = None) -> list[dict]:
    """Shard-build exclusions that leave the compact caches valid (their raw files may be released): drop every record
    GROUP (patient / lesion / case) that holds
      - a TCGA participant barcode of TCGA_EXTRA_TEST (all entries), or
      - an id of the entry's registry `training_exclude` ({ids_file: <file in data_engine/fetch_lists/ with an 'ids'
        list>, pattern: <regex finding ids in group / relpath / image_source>, since, reason}).
    Counts go to stats (training_exclude:*)."""
    stats = Counter() if stats is None else stats
    rules = []
    if TCGA_EXTRA_TEST.exists():
        rules.append(("tcga_extra_test", TCGA_BARCODE, set(json.loads(TCGA_EXTRA_TEST.read_text())["patients"])))
    te = entry.get("training_exclude")
    if te:
        name = Path(te["ids_file"]).name
        if name != te["ids_file"] or not (FETCH_LISTS / name).is_file():
            raise SystemExit(f"{entry['id']}: training_exclude.ids_file must name a file in {FETCH_LISTS}")
        rules.append((name, re.compile(te["pattern"]), set(json.loads((FETCH_LISTS / name).read_text())["ids"])))
    if not rules or not records:
        return records
    bad = set()
    for name, pat, ids in rules:
        hit = {r["group"] for r in records if _ids_in(r, pat) & ids}
        stats[f"training_exclude:{name}:groups"] += len(hit)
        bad |= hit
    kept = [r for r in records if r["group"] not in bad]
    stats["training_exclude:records"] += len(records) - len(kept)
    return kept


@dataclass
class MixConfig:
    per_class: dict = field(default_factory=lambda: {"ungrounded_classification": 300, "grounded_box": 200, "grounded_mask": 200,
                                                     "detection": 200, "counting": 50})
    max_repeats: int = 3                 # times one record may be used for the same task
    metadata_frac: float = 0.15          # Pass-2 samples relative to the dataset's perception samples
    counting_max_frac: float = 0.02      # counting is folded into ungrounded and capped (MMBU_PLAN.md WS3)
    shard_size: int = 5000
    workers: int = 16
    seed: int = 0
    dataset_scale: dict = field(default_factory=dict)   # registry id -> multiplier on per-class quotas (low-weight sets)
    # Organizer clarification 2026-10-19: train on the official TRAINING split of source datasets only; records whose
    # official split is 'val' stay out of training (evaluation only). Test records never reach the planner at all.
    train_official_splits: list = field(default_factory=lambda: ["train"])
    size_line_prob: float = 0.0          # see harness_view.ViewConfig.size_line_prob
    dihedral_prob: float = 0.0           # see harness_view.ViewConfig.dihedral_prob (CT / MRI / PET samples; 2026-11-26)
    # harness emulation (harness_view.ViewConfig): right/bottom pad_to_512 and the qwen-vl-utils factor-28 pre-resize of
    # the old organizer HF adapter. Defaults = the ViewConfig defaults, so older configs reproduce; the final Submission
    # Guide passes the original image to our processor (no harness padding or pre-resize), so v7 keeps a small share.
    pad_prob: float = 0.7
    pre_resize_prob: float = 0.5
    multiscale_prob: float = 0.0       # see harness_view.ViewConfig.multiscale_prob (X-ray / CT / MRI; 2026-11-27)
    # Pass-2 (metadata) prompt-style weights in tasks.build.META_STYLES order (official, rationale_json, fields_json,
    # tags); the default is tasks.build.OFFICIAL_META_WEIGHTS (v7). v8 trains the official format only: [1, 0, 0, 0].
    meta_style_weights: list = field(default_factory=lambda: list(OFFICIAL_META_WEIGHTS))

    def __post_init__(self):
        self.meta_style_weights = check_meta_style_weights(self.meta_style_weights)

    def view_config(self) -> ViewConfig:
        """The render settings this mixture asks for (every other ViewConfig field keeps its default)."""
        return ViewConfig(size_line_prob=self.size_line_prob, dihedral_prob=self.dihedral_prob, pad_prob=self.pad_prob,
                          pre_resize_prob=self.pre_resize_prob, multiscale_prob=self.multiscale_prob)

    @classmethod
    def load(cls, path: Path | None) -> "MixConfig":
        return cls(**(yaml.safe_load(path.read_text()) or {})) if path else cls()


def eligible(rec: dict, kind: str) -> bool:
    if kind == "ungrounded_classification":
        return len(rec.get("labels") or []) == 1
    if kind == "grounded_box":
        return bool(rec.get("boxes"))
    if kind == "detection":                 # a record whose box set is incomplete (e.g. only one of several lesions
        return bool(rec.get("boxes")) and rec.get("detection_ok", True)    # annotated) stays box-grounded only
    if kind == "grounded_mask":
        return bool(rec.get("mask_labels")) or bool(rec.get("segments"))
    if kind == "counting":
        return rec.get("count") is not None and rec["count"] > 0
    return kind == "metadata"


def task_labels(rec: dict, kind: str) -> set[str]:
    if kind in ("grounded_box", "detection"):
        return set(rec.get("box_labels") or [])
    if kind == "grounded_mask":
        return set(rec.get("mask_labels") or [s["label"] for s in rec.get("segments") or []])
    return set()


def class_key(rec: dict, kind: str, freq: Counter | None = None) -> str:
    """The class a (record, task) pair is balanced on. A record with several box/mask labels is balanced on its RAREST
    label in the dataset (`freq`: records per label), so a dataset's quota scales with its number of classes rather than
    with the number of label combinations (multi-organ CT/MRI slices have hundreds)."""
    if kind == "ungrounded_classification":
        return rec["labels"][0]
    if kind in ("grounded_box", "detection", "grounded_mask"):
        labs = task_labels(rec, kind)
        if len(labs) == 1:
            return next(iter(labs))
        if freq is not None:
            return min(labs, key=lambda l: (freq[l], l))
        return "|".join(sorted(labs))
    if kind == "counting":
        return str(min(int(rec["count"]), 10))
    return "all"


def plan_dataset(entry: dict, records: list[dict], cfg: MixConfig, rng: random.Random) -> list[tuple[int, str, dict]]:
    """[(record index, task kind, task spec)] with per-class quotas and repeat caps."""
    plan: list[tuple[int, str, dict]] = []
    task_types = [t["type"] for t in entry["tasks"]]
    meta_spec = {"meta_style_weights": list(cfg.meta_style_weights)}     # read by render -> tasks.build.metadata
    for task in entry["tasks"]:
        kind = task["type"]
        idx = [i for i, r in enumerate(records) if eligible(r, kind)]
        freq = Counter(l for i in idx for l in task_labels(records[i], kind))
        by_class = defaultdict(list)
        for i in idx:
            by_class[class_key(records[i], kind, freq)].append(i)
        quota = int(round(cfg.per_class.get(kind, 0) * float(cfg.dataset_scale.get(entry["id"], 1.0))))
        spec = {k: task[k] for k in ("objects", "singular", "target") if k in task}
        if kind == "metadata":
            spec = {**spec, **meta_spec}
        for cls in sorted(by_class):
            pool = by_class[cls]
            n = min(quota, len(pool) * cfg.max_repeats)
            order = []
            while len(order) < n:                  # without replacement first, then repeat up to the cap
                chunk = pool[:]
                rng.shuffle(chunk)
                order += chunk
            # the record is rendered for the class it was sampled for (its box / mask / detection target)
            cls_spec = {**spec, "target": cls} if kind in ("grounded_box", "detection", "grounded_mask") and "target" not in spec else spec
            plan += [(i, kind, cls_spec) for i in order[:n]]
    perception = len(plan)
    counting = [p for p in plan if p[1] == "counting"]
    cap = int(cfg.counting_max_frac * perception)
    if len(counting) > cap:
        keep = set(map(id, rng.sample(counting, cap)))
        plan = [p for p in plan if p[1] != "counting" or id(p) in keep]
    if "metadata" not in task_types and records:
        n_meta = int(round(cfg.metadata_frac * len(plan)))
        plan += [(rng.randrange(len(records)), "metadata", meta_spec) for _ in range(n_meta)]
    rng.shuffle(plan)
    return plan


def _render_one(args):
    from data_engine.render import render
    entry, rec, kind, spec, seed, out_dir, cfg_dict = args
    try:
        return render(entry, rec, kind, random.Random(seed), out_dir, ViewConfig(**cfg_dict), spec), None
    except Exception as e:                       # one bad file must not kill a dataset; it is counted
        return None, f"{kind}:{type(e).__name__}:{str(e)[:120]}"


def build_dataset(entry: dict, raw_dir: Path, out_root: Path, cfg: MixConfig, deduper=None,
                  view: ViewConfig | None = None, reference_sets: list[str] | None = None) -> dict:
    if entry.get("role", "train") != "train":
        raise SystemExit(f"{entry['id']}: role {entry.get('role')!r} is evaluation-only and never enters training shards")
    if entry.get("training_hold"):          # registry decision (e.g. a cross-dataset test overlap that cannot be removed)
        raise SystemExit(f"{entry['id']}: training_hold since {entry['training_hold'].get('since')}: "
                         f"{str(entry['training_hold'].get('reason', ''))[:200]}")
    assert_dataset_not_excluded(entry["name"])
    assert_not_quarantined(raw_dir)
    stats = Counter()
    records = [r for r in iter_dataset(entry, raw_dir, out_root / "work" / entry["id"], stats) if r["split"] == "train"]
    allowed = set(cfg.train_official_splits)
    stats["official_split_excluded"] = sum(1 for r in records if r.get("official_split", "train") not in allowed)
    records = [r for r in records if r.get("official_split", "train") in allowed]
    records = apply_exclusions(entry, records, stats)
    n_adapted = len(records)
    dedup_before = Counter(deduper.stats) if deduper is not None else None
    variants = candidate_variants(entry)     # registry dedup.candidate_variants (opt-in, e.g. mhsma_*); None: standard
    if deduper is not None:
        records = deduper.filter(records) if variants is None else deduper.filter(records, candidate_variants=variants)
    rng = random.Random(f"{cfg.seed}:{entry['id']}")
    plan = plan_dataset(entry, records, cfg, rng)
    img_dir = out_root / "processed" / entry["id"]
    view_dict = (view or ViewConfig()).__dict__
    jobs = [(entry, records[i], kind, spec, rng.getrandbits(48), img_dir, view_dict) for i, kind, spec in plan]
    samples, errors = [], Counter()
    if cfg.workers > 1 and len(jobs) > 64:
        with ProcessPoolExecutor(cfg.workers) as ex:
            results = list(ex.map(_render_one, jobs, chunksize=32))
    else:
        results = [_render_one(j) for j in jobs]
    for s, err in results:
        if err:
            errors[err.split(":")[0] + ":" + err.split(":")[1]] += 1
        else:
            samples.append(s)
    shard_dir = out_root / "shards" / entry["id"]
    shard_dir.mkdir(parents=True, exist_ok=True)
    for k in range(0, len(samples), cfg.shard_size):
        with open(shard_dir / f"part-{k // cfg.shard_size:05d}.jsonl", "w") as f:
            for s in samples[k:k + cfg.shard_size]:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
    manifest = {
        "dataset_id": entry["id"], "mmbu_source_risk": entry["mmbu_source_risk"], "license_tier": entry["license"]["tier"],
        "records_adapted_train": n_adapted, "records_after_dedup": len(records),
        "dedup": dict(deduper.stats - dedup_before) if deduper is not None else None,     # this dataset only
        "reference_sets": sorted(reference_sets or []),     # train.prepare_data refuses shards missing any required set
        "adapter_stats": dict(stats), "samples": len(samples), "render_errors": dict(errors),
        "by_task": dict(Counter(s["task"] for s in samples)),
        "by_task_class": {f"{k}|{c}": n for (k, c), n in Counter(
            (kind, class_key(records[i], kind)) for i, kind, _ in plan).items()},
        "containers": dict(Counter(s["container"] for s in samples)),
        "thinking_branch": sum(s["thinking_branch"] for s in samples),
    }
    if variants is not None:                 # only entries that opt in carry the key (other manifests are unchanged)
        manifest["dedup_candidate_variants"] = {**dataclasses.asdict(variants), "shifts_px": list(variants.shifts_px)}
    (shard_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--raw-root", default=str(ROOT / "raw"))
    ap.add_argument("--out-root", default=str(ROOT))
    ap.add_argument("--config")
    ap.add_argument("--ref-hashes", nargs="*", default=None, help="reference .npz files (default: all in reference_hashes/)")
    ap.add_argument("--allow-partial-refs", action="store_true", help="tests only: never for shards used in training")
    a = ap.parse_args(argv)
    from data_engine.decontam.index import Deduper, RefIndex
    from data_engine.registry.ledger import load_entries, load_ledger
    cfg = MixConfig.load(Path(a.config) if a.config else None)
    refs = [Path(p) for p in a.ref_hashes] if a.ref_hashes is not None else sorted((ROOT / "reference_hashes").glob("*.npz"))
    missing = sorted(required_reference_sets() - {p.stem for p in refs})
    if missing and not a.allow_partial_refs:
        raise SystemExit(f"reference hashes missing for {missing}: refusing to build training shards before full "
                         "decontamination (docs/compliance.md section 4)")
    deduper = Deduper(RefIndex.load(refs), workers=cfg.workers)
    entries, ledger = load_entries(), load_ledger()
    for ds in a.datasets:
        row = ledger.get(ds)
        if not row or row.get("status") != "approved":
            raise SystemExit(f"{ds}: ledger row not approved")
        from data_engine.download import raw_dir
        m = build_dataset(entries[ds], raw_dir(entries[ds], Path(a.raw_root)), Path(a.out_root), cfg, deduper,
                          view=cfg.view_config(), reference_sets=[p.stem for p in refs])
        print(json.dumps({k: m[k] for k in ("dataset_id", "records_adapted_train", "records_after_dedup", "samples", "by_task")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
