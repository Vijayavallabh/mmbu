"""Training-data disclosure inventory (organizer clarification 2026-10-19: source datasets allowed with disclosure).

  uv run python tools/training_inventory.py --shards /home/prachh/work/mmbu/v4/shards [--out docs/training_data_inventory]

Writes <out>.csv (one row per dataset in the shard set) and <out>.md (method, deduplication procedure and its limitations,
and the table). Every value comes from the registry YAML (name, version, source, licence, splits), the licence ledger
(approval) and the shard manifest (records, deduplication counts, samples per task, reference sets). Nothing is
hand-edited: regenerate after every shard build that feeds a submitted checkpoint.

The split column (split_used_for_training, and 'split used' in the table) is the model card's split phrase
(package.model_card.split_phrase: the registry's split.official and split.disclosure, the holdout and the
training_exclude list), so the inventory and the card say the same. It describes the shard build: a training_exclude
list that the build did not apply (its manifest counts no 'training_exclude:<ids_file>:groups') is stated as added
after the build (NOT_APPLIED), not as applied.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

COLUMNS = ["dataset_id", "name", "version", "source_url", "paper", "licence", "licence_tier", "approved_by", "approved_date",
           "mmbu_source_risk", "official_splits", "split_used_for_training", "official_val_records_excluded",
           "group_key", "tasks_used", "records_train_split", "records_after_dedup", "dedup_image_hits",
           "dedup_groups_dropped", "dedup_records_dropped", "reference_sets", "samples", "attribution"]


def _official(entry: dict) -> str:
    off = (entry.get("split") or {}).get("official")
    if not off or off == "none":
        return "none"
    if isinstance(off, dict):
        return "; ".join(f"{k}: {str(v)[:160]}" for k, v in off.items())
    return str(off)[:400]


NOT_APPLIED = "evaluation-overlap exclusion list added after this shard build (not applied to its samples)"


def _split_used(entry: dict, manifest: dict) -> str:
    """The model card's split phrase of the entry, for this shard build (see the module docstring)."""
    from package.model_card import split_phrase
    te = entry.get("training_exclude")
    if te and f"training_exclude:{Path(te['ids_file']).name}:groups" not in (manifest.get("adapter_stats") or {}):
        return split_phrase({k: v for k, v in entry.items() if k != "training_exclude"}) + f"; {NOT_APPLIED}"
    return split_phrase(entry)


def build(shards: Path, train_official: list[str]) -> list[dict]:
    from data_engine.registry.ledger import load_entries, load_ledger
    if list(train_official) != ["train"]:
        raise SystemExit(f"--train-official {train_official}: the split phrase states training on official training "
                         "splits only (build_shards' default); extend package.model_card.split_phrase first")
    entries, ledger = load_entries(), load_ledger()
    rows = []
    for d in sorted(p for p in shards.iterdir() if (p / "manifest.json").exists()):
        m = json.loads((d / "manifest.json").read_text())
        if not m.get("samples"):
            continue
        e = entries.get(m["dataset_id"])
        if e is None:
            raise SystemExit(f"{d}: dataset {m['dataset_id']!r} has shards but no registry entry")
        lic = e.get("license") or {}
        led = ledger.get(m["dataset_id"], {})
        dd = m.get("dedup") or {}
        rows.append({
            "dataset_id": m["dataset_id"], "name": e.get("name", ""), "version": str(e.get("version", ""))[:300],
            "source_url": (e.get("source") or {}).get("url", ""), "paper": (e.get("source") or {}).get("paper", ""),
            "licence": str(lic.get("terms", ""))[:300], "licence_tier": lic.get("tier", ""),
            "approved_by": led.get("approved_by", ""), "approved_date": led.get("approved_date", ""),
            "mmbu_source_risk": m.get("mmbu_source_risk", e.get("mmbu_source_risk", "")),
            "official_splits": _official(e), "split_used_for_training": _split_used(e, m),
            "official_val_records_excluded": (m.get("adapter_stats") or {}).get("official_split_excluded", ""),
            "group_key": (e.get("split") or {}).get("group_key", ""),
            "tasks_used": "; ".join(f"{k} {v}" for k, v in sorted((m.get("by_task") or {}).items())),
            "records_train_split": m.get("records_adapted_train", ""), "records_after_dedup": m.get("records_after_dedup", ""),
            "dedup_image_hits": dd.get("image_hits", 0), "dedup_groups_dropped": dd.get("groups_dropped", 0),
            "dedup_records_dropped": dd.get("records_dropped", 0),
            "reference_sets": ", ".join(m.get("reference_sets") or []), "samples": m.get("samples", 0),
            "attribution": str(lic.get("attribution", ""))[:400],
        })
    return rows


METHOD = """# Training-data inventory (disclosure)

Generated by `tools/training_inventory.py` from the registry, the licence ledger and the shard manifests of `{shards}`.
Do not edit by hand.

## Basis
- **Organizer clarification (2026-10-19, Track 3, relayed via Discord).** Training on the official training splits of
  MMBU source datasets is acceptable with disclosure. The participant who asked also proposed deduplicating against
  the public MMBU dev set. This inventory is that disclosure. The organizer did not specify a format.
- **Scope we keep.**
  - Where a source defines an official training split, we train on it. Official validation splits serve evaluation
    only, and official test splits are never used: adapters skip them before reading any file, and they are not
    downloaded where the source distributes them separately. Some sources ship unlabelled test images inside the same
    archive as the training data (the Medical Segmentation Decathlon tasks, AMOS22, FLARE22); those archives were
    downloaded and extracted whole, and their test images were never opened.
  - MMBU benchmark examples are never trained on.
  - Datasets without an official split contribute their released labelled data minus our group-hash holdout.
  - Rulings of 2026-12-01, stated per dataset in the split column: labelled images that a source's published split
    does not list are trained on as data without an official split, with their count ('+ <n> <unit> in no official
    split'); where a source's only official partition is a set of cross-validation folds, every fold is trained on;
    evaluation material that a release includes without marking it is named in parentheses; a paper's unpublished
    split is stated as unpublished.
  - Official validation or test cases of one dataset that another training dataset also holds are excluded from it by
    case id ('evaluation-overlap exclusion list applied'; a list added after a shard build is stated as not applied to
    that build's samples).

## Deduplication (our control; method and limitations)
- **Reference sets** (images are hashed; no labels or questions are kept): {refs}.
  - `mmbu_dev` is the public MMBU dev set, read only by the quarantined builder.
  - The test-split sets guard against test overlap across training datasets: ChestX-Det test, NIH ChestX-ray14
    official test, Medical Segmentation Decathlon Task01 BrainTumour test, the ARCADE official test frames of both
    objectives, syntax and stenosis (the two objectives re-export shared frames), the IDRiD official testing images
    of the segmentation and disease-grading parts (the two parts share photographs under different numbering), the
    Chile ear imagery database's official testing images (an audit found near-duplicate copies of them among its
    training images), the official validation and test images of both RAM releases, RAM-W600 and RAM-H1200 (the
    releases share radiographs with independently drawn splits), and the FETAL_PLANES_DB official test images (other
    fetal ultrasound sets re-annotate FETAL_PLANES_DB images of both partitions under new file names).
- **Hashes:** perceptual hashing with a 1023-bit long DCT hash plus near-exact pHash/dHash. The reference images also get
  de-padded and overlay-suppressed variants, and each of them in all 8 rotation/flip (dihedral) variants. Every training
  image is matched as stored and, when it has a padded border, also through its de-padded crop.
- **Matching rule:** every training image is checked before first use. On any hit the whole group is dropped
  (patient, case, slide or video), not just the image. MSV validation items and RL prompts go through the same check.
  {cutoffs}
- **What this cannot catch:**
  - heavy crops, rescales or re-renders beyond hash tolerance (for example tiles cut from a benchmark whole-slide image);
  - other images of the same patient where the dataset exposes no patient key;
  - any example of the organizers' hidden test set, which we cannot see. Source overlap is permitted. Example-level
    overlap is removed only where it is detectable against the public reference sets.
- **Cross-dataset patient exclusion.** Every dataset that exposes TCGA patient barcodes (BCSS, NuCLS, TCGA-UT, MoNuSAC,
  OCELOT, MoNuSeg) excludes, at the patient level, every patient that is in an official test split of any of them
  (OCELOT's and MoNuSeg's test patients were added on 2026-11-26). TIGER is used without its TCGA-BRCA slides. PanNuke
  exposes no patient identifiers, so this exclusion cannot reach it.

## Summary
{summary}

## Datasets
| dataset | version | licence (tier) | MMBU source risk | split used | samples | train records (after dedup) | dedup groups dropped |
|---|---|---|---|---|---|---|---|
"""


def _cutoffs() -> str:
    """The long-hash cutoffs in force (data_engine.decontam.build_reference_hashes), as one disclosure sentence."""
    from data_engine.decontam.build_reference_hashes import CANDIDATE_DEPAD_RULE, SET_MATCH_RULES
    from data_engine.decontam.index import LONG_T

    def rule(r: dict) -> str:
        return f"{r['long_t']}" + ("" if r.get("near_exact", True) else " without the near-exact rule")
    std = SET_MATCH_RULES.get("*") or {"long_t": LONG_T}
    per = "; ".join(f"`{k}` {rule(v)}" for k, v in sorted(SET_MATCH_RULES.items()) if k != "*")
    return (f"Long-hash cutoffs (normalized Hamming distance; calibrated on training images only): {rule(std)} for the "
            f"reference sets{', except ' + per if per else ''}; the de-padded crops of training images "
            f"{rule(CANDIDATE_DEPAD_RULE)}.{_candidate_variant_cutoffs(rule)}")


def _candidate_variant_cutoffs(rule) -> str:
    """One sentence per distinct registry `dedup.candidate_variants` setting (entries that opt in), or ''."""
    from data_engine.decontam.index import candidate_variants
    from data_engine.registry.ledger import load_entries
    groups: dict = {}
    for eid, e in sorted(load_entries().items()):
        v = candidate_variants(e)
        if v is not None:
            groups.setdefault(v, []).append(eid)
    return "".join(
        f" For {', '.join(f'`{i}`' for i in ids)}, each training image is also matched through its re-crops 1-"
        f"{max(v.shifts_px)} px away" + (f", its centre {v.centre_crop_px} px crop and that crop re-cut the same way"
                                         if v.centre_crop_px else "")
        + f" (registry `dedup.candidate_variants`) at {rule({'long_t': v.long_t, 'near_exact': v.near_exact})}."
        for v, ids in groups.items())


def write(rows: list[dict], out: Path, shards: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    refs = sorted({r for row in rows for r in row["reference_sets"].split(", ") if r})
    n = len(rows)
    summary = (f"{n} datasets, {sum(int(r['samples'] or 0) for r in rows):,} training samples; "
               f"{sum(r['mmbu_source_risk'] in ('confirmed_source', 'nc_hidden_only', 'possible_source') for r in rows)} "
               "datasets are known or possible MMBU sources; "
               f"{sum(int(r['dedup_groups_dropped'] or 0) for r in rows):,} groups dropped by deduplication; "
               f"{sum(int(r['official_val_records_excluded'] or 0) for r in rows if str(r['official_val_records_excluded']).isdigit()):,} "
               "official-validation records excluded from training.")
    lines = [METHOD.format(shards=shards, refs=", ".join(refs), summary=summary, cutoffs=_cutoffs())]
    for r in rows:
        split = r["split_used_for_training"].replace("|", "\\|")
        lines.append(f"| {r['dataset_id']} | {r['version'][:60]} | {r['licence'][:40]} ({r['licence_tier']}) | "
                     f"{r['mmbu_source_risk']} | {split} | {r['samples']} | {r['records_train_split']} "
                     f"({r['records_after_dedup']}) | {r['dedup_groups_dropped']} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True, type=Path)
    ap.add_argument("--out", default=str(REPO / "docs" / "training_data_inventory"), type=Path)
    ap.add_argument("--train-official", nargs="+", default=["train"])
    a = ap.parse_args(argv)
    rows = build(a.shards, a.train_official)
    write(rows, Path(a.out), a.shards)
    print(f"{len(rows)} datasets -> {a.out}.csv / .md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
