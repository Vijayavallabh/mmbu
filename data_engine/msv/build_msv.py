"""MSV v0 builder (feat-016): held-out, class-balanced, full-context validation items in the harness format.

  uv run python -m data_engine.msv.build_msv --datasets <id> [...] --out /home/prachh/work/mmbu/msv/v0

Per dataset (registry entry with an approved ledger row):
  - records of the adapter's group-hash `holdout` slice only (never trained on: build_shards uses split == train)
  - dropped if they hash-match a reference set (benchmarks / dev) or a TRAINING image of the same dataset
  - per task: class-balanced, at most `per_class` items per class and `max_items` per task; a multi-label record is
    balanced on its rarest label and the item asks about that class (its box, its mask, its detection target), so
    answers are class-uniform like the hidden set (about 30 cases per answer) and like the training shards; a mask item
    outlines that one class and its answer is its one label (organizer reply 2026-12-04: a mask-grounded item is judged
    as a single label; sets built before then hold label-set mask items, which the MSV gate eval/msv takes out of selection)
  - stored image as MMBU stores it: storage resize -> overlay (grounded tasks) -> JPEG at storage geometry; padding and
    pre-resize are left to the harness, as for the hidden set
  - question: a held-out bank skeleton at 100% full context; answer = registry target (native rendering), with the
    other renderings/synonyms; label set = answer + k same-dataset distractors + "None of the above"
Items: <out>/items.jsonl (Pass 1, harness format) and <out>/metadata_items.jsonl (Pass 2, image only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

from data_engine.adapters.core import iter_dataset
from data_engine.build_shards import class_key, eligible, task_labels
from data_engine.decontam.hashing import hash_image
from data_engine.decontam.index import Deduper, RefIndex, candidate_variants
from data_engine.harness_view import ViewConfig, storage_resize
from data_engine.overlay import draw_boxes, draw_mask, sample_box_style, sample_mask_style
from data_engine.render import _region_mask, _resize_mask, load_image

BANK = Path(__file__).resolve().parent / "question_bank.yaml"
TASK_STRINGS = {"ungrounded_classification": "classification", "grounded_box": "fine-grained classification (from detection)",
                "grounded_mask": "fine-grained classification (from segmentation)", "detection": "object detection"}
META_FIELDS = ["body_part", "medical_domain", "modality", "specimen", "stain", "submodality"]
# Aggregate dev option-count histogram (options per non-detection item incl. 'None of the above'; 2026-10-04,
# docs/compliance.md section 2 use (a)). MSV label sets sample their size from it, capped by the dataset's classes.
OPTION_COUNT_HIST = {2: 10, 3: 359, 4: 207, 5: 1026, 6: 814, 7: 58, 9: 28, 12: 57, 13: 170, 14: 181}


def label_variants(entry: dict, target: str) -> tuple[str, list[str]]:
    for lab in entry["labels"]:
        if target in (lab["target"], lab["native"]):
            syn = sorted({lab["native"], *(lab.get("renderings") or []), *(lab.get("synonyms") or [])} - {lab["target"]})
            return lab["target"], syn
    return target, []


def label_set(entry: dict, answers: list[str], rng: random.Random, k: int | None = None) -> list[str]:
    """Answer(s) + k same-dataset distractors + 'None of the above'; k from OPTION_COUNT_HIST when not given."""
    pool = sorted({lab["target"] for lab in entry["labels"]} - set(answers))
    if k is None:
        n_opts = rng.choices(list(OPTION_COUNT_HIST), weights=list(OPTION_COUNT_HIST.values()))[0]
        k = max(1, n_opts - len(answers) - 1)
    opts = answers + rng.sample(pool, min(k, len(pool)))
    rng.shuffle(opts)
    return [f"{chr(65 + i)}) {o}" for i, o in enumerate(opts + ["None of the above"])]


def train_index(entry: dict, raw_dir: Path, work_dir: Path, workers: int = 1) -> RefIndex:
    """Hashes of the dataset's TRAINING images, to drop near-duplicates that crossed the group split."""
    from concurrent.futures import ProcessPoolExecutor
    from data_engine.decontam.index import _hash_one
    recs = [r for r in iter_dataset(entry, raw_dir, work_dir) if r["split"] == "train"]
    jobs = [(load_image, r["image"]) for r in recs]
    if workers > 1 and len(jobs) > 256:
        with ProcessPoolExecutor(workers) as ex:
            hashes = list(ex.map(_hash_one, jobs, chunksize=64))
    else:
        hashes = [_hash_one(j) for j in jobs]
    return RefIndex.from_rows([("train", r["relpath"], "raw", h[1], h[2], h[3]) for r, h in zip(recs, hashes) if h])


def _store(img, out_dir: Path, key: str, rng: random.Random) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{key}.jpg"
    img.convert("RGB").save(path, format="JPEG", quality=rng.randint(70, 95))
    return str(path)


def build_dataset_items(entry: dict, raw_dir: Path, out_dir: Path, bank: dict, rng: random.Random, per_class: int = 10,
                        max_items: int = 100, k_distractors: int | None = None, ref_dedup: Deduper | None = None,
                        train_idx: RefIndex | None = None, work_dir: Path | None = None,
                        max_per_group: int | None = None) -> tuple[list, list, Counter]:
    stats = Counter()
    ood = entry.get("role") == "msv_ood"               # never trained on (MSV-OOD): every usable record is a candidate
    recs = [r for r in iter_dataset(entry, raw_dir, work_dir or out_dir / "work" / entry["id"], stats)
            if ood or r["split"] == "holdout"]
    stats["holdout_records"] = len(recs)
    ok = [r for r in recs if r.get("msv_ok", True)]    # adapters can mark records unfit to be asked about (e.g. RibFrac:
    stats["msv_ok_excluded"] = len(recs) - len(ok)     # not the largest cross-section, or a class one slice cannot show)
    recs = ok
    if ref_dedup is not None:                          # the entry's opt-in candidate variants, as in build_shards
        variants = candidate_variants(entry)
        recs = ref_dedup.filter(recs) if variants is None else ref_dedup.filter(recs, candidate_variants=variants)
    if train_idx is not None and len(train_idx):
        recs = Deduper(train_idx).filter(recs)
    stats["after_dedup"] = len(recs)
    cfg = ViewConfig(native_prob=0.0)
    ctx = entry["question"]["context"].rstrip(". ") + "."
    items, meta_items = [], []
    for task in entry["tasks"]:
        kind = task["type"]
        if kind not in TASK_STRINGS:
            continue
        by_class = defaultdict(list)
        elig = [r for r in recs if eligible(r, kind)]
        freq = Counter(l for r in elig for l in task_labels(r, kind))
        for r in elig:
            by_class[class_key(r, kind, freq)].append(r)
        chosen, used = [], Counter()                   # (record, class it was balanced on); items per group
        for c in sorted(by_class):
            pool = by_class[c][:]
            rng.shuffle(pool)
            if not max_per_group:
                chosen += [(r, c) for r in pool[:per_class]]
                continue
            n = 0
            for r in pool:                             # many images of one patient: at most max_per_group per task
                if n >= per_class:
                    break
                if used[r["group"]] >= max_per_group:
                    continue
                chosen.append((r, c))
                used[r["group"]] += 1
                n += 1
        rng.shuffle(chosen)
        for r, cls in chosen[:max_items]:
            img = load_image(r["image"])
            raw_size = img.size
            img, sboxes = storage_resize(img, [tuple(b) for b in r.get("boxes") or []], cfg, rng)
            key = hashlib.sha1(f"{entry['id']}|{r['relpath']}|{kind}".encode()).hexdigest()[:16]
            item = {"id": f"{entry['id']}-{key}", "dataset_id": entry["id"], "group": r["group"], "msv_split": "ood" if ood else "id",
                    "task": f"{TASK_STRINGS[kind]} | {entry['id']}"}
            if kind == "detection":
                target = cls if cls in r["box_labels"] else sorted(set(r["box_labels"]))[0]   # class-uniform targets
                item["gt_boxes"] = [[int(round(v)) for v in b] for b, l in zip(sboxes, r["box_labels"]) if l == target]
                q = rng.choice(bank["detection"]).format(context=ctx, target=label_variants(entry, target)[0])
                item.update(answer="", options=[])
            else:
                if kind == "ungrounded_classification":
                    answers = [label_variants(entry, r["labels"][0])[0]]
                    q = rng.choice(bank["classification"]).format(context=ctx, opt=entry["question"]["options_name"])
                elif kind == "grounded_box":
                    want = [j for j, lab in enumerate(r["box_labels"]) if lab == cls]          # the balanced class's box
                    i = rng.choice(want) if want else rng.randrange(len(sboxes))
                    img = draw_boxes(img, [sboxes[i]], sample_box_style(rng))
                    answers = [label_variants(entry, r["box_labels"][i])[0]]
                    q = rng.choice(bank["grounded"]).format(context=ctx, opt=entry["question"]["options_name"],
                                                           region=rng.choice(bank["region_phrases_box"]))
                else:                                  # one concept, one label (data_engine.render, 2026-12-04)
                    present = sorted(set(r.get("mask_labels") or [s["label"] for s in r.get("segments") or []]))
                    single = [cls] if cls in present else [rng.choice(present)]       # the balanced class (as in training)
                    if len(present) > 1:
                        rng.random()                   # the former all-classes draw: later draws stay unchanged
                    mask = _resize_mask(_region_mask(r, set(single), raw_size), img.size)
                    if not mask.any():
                        stats["skip:empty_mask"] += 1
                        continue
                    img = draw_mask(img, mask, sample_mask_style(rng))
                    answers = [label_variants(entry, single[0])[0]]
                    q = rng.choice(bank["grounded"]).format(context=ctx, opt=entry["question"]["options_name"],
                                                           region=rng.choice(bank["region_phrases_mask"]))
                synonyms = sorted({s for a in answers for s in label_variants(entry, a)[1]})
                item.update(answer=", ".join(answers), synonyms=synonyms, options=label_set(entry, answers, rng, k_distractors))
            item.update(question=q, image=_store(img, out_dir / "images" / entry["id"], key, rng))
            items.append(item)
            stats[f"items:{kind}"] += 1
    meta = dict(entry["metadata"])
    for r in rng.sample(recs, min(len(recs), max(10, max_items // 4))):
        m = dict(meta)
        m.update((meta.get("per_class_overrides") or {}).get((r.get("labels") or [None])[0], {}))
        gt = {f: (", ".join(m[f]) if isinstance(m.get(f), list) else m.get(f)) for f in META_FIELDS if m.get(f)}
        if not gt:
            continue
        key = hashlib.sha1(f"{entry['id']}|{r['relpath']}|meta".encode()).hexdigest()[:16]
        img, _ = storage_resize(load_image(r["image"]), [], cfg, rng)
        meta_items.append({"id": f"{entry['id']}-{key}-meta", "dataset_id": entry["id"], "group": r["group"],
                           "image": _store(img, out_dir / "images" / entry["id"], key + "_m", rng),
                           "question": rng.choice(bank["metadata"]).format(fields=", ".join(sorted(gt))), "metadata_gt": gt})
    return items, meta_items, stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--out", default="/home/prachh/work/mmbu/msv/v0")
    ap.add_argument("--raw-root", default="/home/prachh/work/mmbu/raw")
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--max-items", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-per-group", type=int, default=None, help="cap items per group (patient) and task, e.g. 1 for MSV-OOD")
    ap.add_argument("--allow-partial-refs", action="store_true", help="tests only: never for an MSV used in decisions")
    a = ap.parse_args(argv)
    from data_engine.build_shards import required_reference_sets
    from data_engine.download import raw_dir
    from data_engine.registry.ledger import load_entries, load_ledger
    bank = yaml.safe_load(BANK.read_text())
    refs = sorted(Path("/home/prachh/work/mmbu/reference_hashes").glob("*.npz"))
    missing = sorted(required_reference_sets() - {p.stem for p in refs})
    if missing and not a.allow_partial_refs:
        raise SystemExit(f"reference hashes missing for {missing}: every MSV item must be deduplicated against all "
                         "reference sets (docs/compliance.md section 4)")
    ref_dedup = Deduper(RefIndex.load(refs), workers=a.workers) if refs else None
    entries, ledger = load_entries(), load_ledger()
    out = Path(a.out)
    all_items, all_meta, comp = [], [], Counter()
    for ds in a.datasets:
        if (ledger.get(ds) or {}).get("status") != "approved":
            raise SystemExit(f"{ds}: ledger row not approved")
        rd = raw_dir(entries[ds], Path(a.raw_root))
        rng = random.Random(f"msv-v0:{ds}")
        items, meta, stats = build_dataset_items(entries[ds], rd, out, bank, rng, a.per_class, a.max_items,
                                                 ref_dedup=ref_dedup,
                                                 train_idx=None if entries[ds].get("role") == "msv_ood" else
                                                 train_index(entries[ds], rd, out / "work" / ds, a.workers),
                                                 max_per_group=a.max_per_group)
        all_items += items
        all_meta += meta
        comp.update({f"{ds}|{k}": v for k, v in stats.items()})
    out.mkdir(parents=True, exist_ok=True)
    (out / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in all_items))
    (out / "metadata_items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in all_meta))
    (out / "manifest.json").write_text(json.dumps({"bank_status": bank.get("status"), "composition": dict(comp),
                                                   "reference_sets": sorted(p.stem for p in refs),
                                                   "n_items": len(all_items), "n_metadata_items": len(all_meta)}, indent=1))
    print(f"MSV v0: {len(all_items)} items, {len(all_meta)} metadata items -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
