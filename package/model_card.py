"""Model card (README.md), dataset list (TRAINING_DATA.md) and licence files of a submission folder.

Licence (MMBU_PLAN.md 12.4b item 8; docs/compliance.md section 5): the released models are licensed CC BY-NC-SA 4.0.
The folder ships the CC BY-NC-SA 4.0 legal code as LICENSE (package/licenses/CC-BY-NC-SA-4.0.txt: the plain-text legal
code published at https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.txt, sha256 pinned in LEGAL_CODE_SHA256)
and keeps the base model's Apache-2.0 licence text, byte for byte, as LICENSE.base-model (Apache-2.0 section 4: a copy
of the licence goes with every redistribution of a derivative work).

The model card holds only the base model, the parameter counts, the licence and the data disclosure (compliance
section 10, until results are released): no scores, no dev-set information, no private links. The data disclosure lists
the datasets that are actually in the training data (the `dataset_id` of every row of the training JSONL's
.meta.jsonl), with names, licences, licence tiers, sources and attribution from docs/training_data_inventory.csv and
the licence ledger docs/license_ledger.csv: the licence named by its ledger URL (family and link, not our free-text
notes on the terms) and the ledger's full attribution text. The full list goes to TRAINING_DATA.md in the same folder,
which README.md links relatively, so the public repo needs no link to anything private.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEGAL_CODE = Path(__file__).resolve().parent / "licenses" / "CC-BY-NC-SA-4.0.txt"
LEGAL_CODE_SHA256 = "e66c269d4819aaab34b49ef5220c4ddab6756f21bb5180761a4eb8561f2b7bbd"
LICENSE_ID = "cc-by-nc-sa-4.0"            # Hugging Face licence identifier
LICENSE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
BASE_LICENSE_NAME = "LICENSE.base-model"
CARD_NAME = "README.md"
DATA_LIST_NAME = "TRAINING_DATA.md"
DEFAULT_INVENTORY = REPO / "docs" / "training_data_inventory.csv"
DEFAULT_LEDGER = REPO / "docs" / "license_ledger.csv"
TIERS = {"A": "CC0, CC BY, MIT, Apache or similar permissive terms",
         "B": "CC BY-NC, CC BY-NC-SA, or research terms that permit model training"}
# Anything that points into our own machines or accounts must never reach the public card.
PRIVATE = re.compile(r"(/home/|/mnt/|/tmp/|file://|~/|\bhf_[A-Za-z0-9]{20,})")


def legal_code() -> bytes:
    """The CC BY-NC-SA 4.0 legal code, verified against the pinned sha256."""
    data = LEGAL_CODE.read_bytes()
    if hashlib.sha256(data).hexdigest() != LEGAL_CODE_SHA256:
        raise SystemExit(f"{LEGAL_CODE} does not match the pinned CC BY-NC-SA 4.0 legal code (sha256)")
    return data


def assert_public(text: str, what: str) -> None:
    m = PRIVATE.search(text)
    if m:
        raise ValueError(f"{what}: private reference {m.group(0)!r} must not be published")


# ------------------------------------------------------------------------------------------------- data disclosure
def dataset_rows(meta_paths: list[Path]) -> Counter:
    """dataset_id -> number of training rows, from the training JSONL's .meta.jsonl file(s)."""
    out: Counter = Counter()
    for p in meta_paths:
        with open(p) as f:
            for line in f:
                if line.strip():
                    out[json.loads(line)["dataset_id"]] += 1
    return out


def licence_family(url: str, terms: str = "") -> str:
    """A short licence name from the ledger's licence URL (CC BY 4.0, CC0 1.0, ...); dataset-specific terms otherwise."""
    u = (url or "").lower()
    m = re.search(r"creativecommons\.org/(?:licenses|publicdomain)/([a-z-]+)/(\d\.\d)", u)
    if m:
        kind, ver = m.groups()
        return f"CC0 {ver}" if kind == "zero" else f"CC {kind.upper()} {ver}"
    if "apache.org/licenses/license-2.0" in u or re.fullmatch(r"\s*apache(-| license )2\.0\s*", terms or "", re.I):
        return "Apache-2.0"
    if "opensource.org/licenses/mit" in u or re.fullmatch(r"\s*mit( license)?\s*", terms or "", re.I):
        return "MIT"
    return "dataset-specific terms"


def _split_used(text: str) -> str:
    t = (text or "").lower()
    if t.startswith("official"):
        return "official training split"
    if t.startswith("no official split"):
        return "no official split (a held-out group split excluded)"
    return text or "?"


def disclosure(rows_per_dataset: Counter, inventory: Path = DEFAULT_INVENTORY, ledger: Path = DEFAULT_LEDGER) -> dict:
    """The data disclosure of one model: per dataset its name, licence, tier, source, split and attribution, and the
    summaries by tier and by licence. Every dataset must be in the inventory and the ledger, approved, tier A or B."""
    inv = {r["dataset_id"]: r for r in csv.DictReader(open(inventory, newline=""))}
    led = {r["dataset_id"]: r for r in csv.DictReader(open(ledger, newline=""))}
    missing = sorted(d for d in rows_per_dataset if d not in inv or d not in led)
    if missing:
        raise SystemExit(f"datasets missing from the inventory or the ledger: {missing}")
    bad = sorted(d for d in rows_per_dataset if led[d].get("status") != "approved" or led[d].get("tier") not in TIERS)
    if bad:
        raise SystemExit(f"datasets without an approved tier A/B ledger row: {bad}")
    datasets = []
    for d in sorted(rows_per_dataset):
        i, l = inv[d], led[d]
        row = {"dataset_id": d, "name": i.get("name") or l.get("name") or d, "licence_url": l.get("license_url", ""),
               "family": licence_family(l.get("license_url", ""), l.get("license_terms", "")),
               "tier": l["tier"], "source": i.get("source_url") or l.get("source_url", ""),
               "split": _split_used(i.get("split_used_for_training", "")),
               "attribution": l.get("attribution_text") or i.get("attribution", ""), "rows": rows_per_dataset[d]}
        for k in ("name", "licence_url", "source", "attribution"):
            assert_public(row[k], f"{d} {k}")
        datasets.append(row)
    return {"datasets": datasets, "n_datasets": len(datasets), "n_rows": sum(rows_per_dataset.values()),
            "by_tier": dict(sorted(Counter(r["tier"] for r in datasets).items())),
            "by_family": dict(Counter(r["family"] for r in datasets).most_common()),
            "sharealike_only": [r["dataset_id"] for r in datasets if r["family"].startswith("CC BY-SA")]}


def _cell(s: str) -> str:
    return " ".join(str(s).split()).replace("|", "\\|")


def render_dataset_list(disc: dict, title: str) -> str:
    lines = [f"# Training data of {title}", "",
             f"{disc['n_datasets']} datasets, {disc['n_rows']:,} training examples. Official training splits only; "
             "official validation and test splits were never trained on. Licence tiers: "
             + "; ".join(f"{t} = {TIERS[t]}" for t in TIERS) + ".", "",
             "| Dataset | Licence | Tier | Split used | Source |", "|---|---|---|---|---|"]
    for r in disc["datasets"]:
        licence = f"[{r['family']}]({r['licence_url']})" if r["licence_url"] else r["family"]
        lines.append(f"| {_cell(r['name'])} (`{r['dataset_id']}`) | {_cell(licence)} | {r['tier']} | "
                     f"{_cell(r['split'])} | {_cell(r['source'])} |")
    attributed = [r for r in disc["datasets"] if r["attribution"].strip()]
    if attributed:
        lines += ["", "## Attribution", ""]
        lines += [f"- `{r['dataset_id']}`: {_cell(r['attribution'])}" for r in attributed]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------------ model card
def base_copyright(base_license: str) -> str | None:
    """'Copyright 2026 Alibaba Cloud' from the appendix of the base model's Apache-2.0 licence text, if present."""
    hits = re.findall(r"^\s*(Copyright (?:\(c\) )?\d{4}(?:-\d{4})? [^\n\[\]]+?)\s*$", base_license, re.MULTILINE)
    return hits[-1] if hits else None


def render_card(*, base: str, track: int, team_name: str, params: dict, tied: bool, trim: dict | None,
                disc: dict | None, teacher: str | None, generators: list[str], base_license: str) -> str:
    comp = params["by_component"]
    total = params["total"]
    parts = [f"language {comp.get('language', 0):,}", f"embedding {comp.get('embedding', 0):,}"]
    if comp.get("lm_head"):
        parts.append(f"output projection (`lm_head`) {comp['lm_head']:,}")
    parts.append(f"vision {comp.get('vision', 0):,}")
    if comp.get("mtp"):
        parts.append(f"MTP {comp['mtp']:,}")
    counted = "tied embedding counted once" if tied else "untied: input embedding and output projection each counted"
    changes = ["the weights were fine-tuned (supervised fine-tuning" +
               (", then knowledge distillation; see Training data)" if teacher else ")")]
    if not comp.get("mtp"):
        changes.append("the multi-token-prediction head of the base checkpoint is not included")
    if trim:
        changes.append(f"the vocabulary was reduced from {trim['source_rows']:,} to {trim['kept']:,} tokens (embedding "
                       "rows the model does not use were removed and the tokenizer was rebuilt)")
    copyright_line = base_copyright(base_license)
    front = ["---", f"license: {LICENSE_ID}", "base_model:", f"- {base}", "base_model_relation: finetune",
             "pipeline_tag: image-text-to-text", "library_name: transformers", "language:", "- en", "---", ""]
    lines = front + [
        f"# MMBU Challenge Track {track} model (team {team_name})", "",
        f"A vision-language model for biomedical image understanding, fine-tuned from [{base}]"
        f"(https://huggingface.co/{base}) for the MMBU Challenge, Track {track}.", "",
        "## Base model", "",
        f"- Base: `{base}` (Apache-2.0), same architecture.",
        "- Changes: " + "; ".join(changes) + ".", "",
        "## Parameters", "",
        f"- {total:,} total, {total:,} active (dense; {counted}): {', '.join(parts)}.", "",
        "## Licence", "",
        "- This model is licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International "
        f"licence (CC BY-NC-SA 4.0; legal code in [`LICENSE`](LICENSE), {LICENSE_URL}). **Non-commercial use only.** "
        "Give appropriate credit, and license adapted versions that you share under CC BY-NC-SA 4.0 as well.",
        f"- The base model `{base}`" + (f" is {copyright_line} and is" if copyright_line else " is") +
        " licensed under the Apache License, Version 2.0; its licence text is kept in "
        f"[`{BASE_LICENSE_NAME}`]({BASE_LICENSE_NAME}). This model is a modified version of it (see Base model above)."]
    if disc is None:
        lines += ["", "## Training data", "", "- TODO: training data disclosure (package.submission --training-meta)."]
        return "\n".join(lines) + "\n"
    tiers = "; ".join(f"tier {t} ({TIERS[t]}): {n} datasets" for t, n in disc["by_tier"].items())
    fams = ", ".join(f"{f} {n}" for f, n in disc["by_family"].items())
    if disc["by_tier"].get("B"):
        lines.append("- Why non-commercial: part of the training data is licensed for non-commercial use only (tier B "
                     "below), so the model is too.")
    if disc["sharealike_only"]:
        lines.append("- ShareAlike: datasets licensed CC BY-SA (" + ", ".join(f"`{d}`" for d in disc["sharealike_only"])
                     + ") were used for training. If model weights were considered adapted material of those "
                     "datasets, their ShareAlike terms would call for a CC BY-SA licence, which the non-commercial "
                     "terms of other training datasets do not permit.")
    lines += ["", "## Training data", "",
              f"- Fine-tuned on {disc['n_rows']:,} examples rendered from the labels of {disc['n_datasets']} public "
              "biomedical image datasets: official training splits only (official validation and test splits were "
              "never trained on); datasets without an official split contribute their labelled data minus a "
              "held-out group split.",
              f"- Licence summary by tier: {tiers}. By licence: {fams}.",
              f"- Every dataset with its licence, tier, source and attribution: [`{DATA_LIST_NAME}`]({DATA_LIST_NAME})."]
    if teacher:
        lines.append(f"- Distillation teacher: {teacher}.")
    for g in generators:
        lines.append(f"- Synthetic text: {g}.")
    text = "\n".join(lines) + "\n"
    assert_public(text, CARD_NAME)
    return text
