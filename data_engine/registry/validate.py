"""Validate dataset registry YAMLs (data_engine/registry/datasets/*.yaml) against the schema rules.

  uv run python -m data_engine.registry.validate [paths...]

Rules (docs/compliance.md):
- required fields present; license tier in {A,B,C}; tier C needs `permission` (usable) or `needs_human` (blocked)
- every label has native + target + provenance; every metadata value has provenance
- metadata modality/submodality/domain come from taxonomy.yaml (paper vocabulary)
- dataset not excluded (guard); download refs not on the denylist
- splits never use official test data for training
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

from data_engine.guard import ComplianceError, assert_dataset_not_excluded

REG = Path(__file__).resolve().parent
TAXONOMY = yaml.safe_load((REG / "taxonomy.yaml").read_text())
TASK_TYPES = {"ungrounded_classification", "grounded_mask", "grounded_box", "detection", "counting"}
REQUIRED = ["id", "name", "source", "license", "split", "tasks", "labels", "question", "metadata", "adapter", "mmbu_source_risk"]
RISKS = {"none", "possible_source", "confirmed_source", "nc_hidden_only"}
ROLES = {"train", "msv_ood"}      # msv_ood: first released after MMBU curation; MSV-OOD only, build_shards refuses it


def _taxonomy_sets():
    mods = set(TAXONOMY["modalities"])
    subs = set(TAXONOMY["submodalities"])
    doms = set(TAXONOMY["domains"])
    return mods, subs, doms


def validate_entry(d: dict, path: str = "<entry>") -> list[str]:
    errs = [f"{path}: missing field '{k}'" for k in REQUIRED if k not in d]
    if errs:
        return errs
    try:
        assert_dataset_not_excluded(d["name"])
        assert_dataset_not_excluded(d["id"])
    except ComplianceError as e:
        errs.append(f"{path}: {e}")
    lic = d["license"]
    for k in ("terms", "url", "tier"):
        if not lic.get(k):
            errs.append(f"{path}: license.{k} missing")
    if lic.get("tier") not in {"A", "B", "C"}:
        errs.append(f"{path}: license.tier must be A/B/C")
    if lic.get("tier") == "C" and not (lic.get("permission") or lic.get("needs_human")):
        # tier C entries may be registered (documented, blocked); the ledger download gate refuses them
        errs.append(f"{path}: tier C needs license.permission evidence or a needs_human note explaining the block")
    if d["mmbu_source_risk"] not in RISKS:
        errs.append(f"{path}: mmbu_source_risk must be one of {sorted(RISKS)}")
    if d.get("role", "train") not in ROLES:
        errs.append(f"{path}: role must be one of {sorted(ROLES)} (msv_ood = evaluation only, never trained)")
    for ref in d["source"].get("download", []):
        repo = _hf_repo_of(ref)
        if repo:
            try:
                _check_hf(repo)
            except ComplianceError as e:
                errs.append(f"{path}: {e}")
    use = set(d["split"].get("use", []))
    if "test" in use:
        errs.append(f"{path}: split.use must never include 'test'")
    if not d["split"].get("group_key"):
        errs.append(f"{path}: split.group_key missing (patient/video/slide/case/image)")
    for t in d["tasks"]:
        if t.get("type") not in TASK_TYPES:
            errs.append(f"{path}: unknown task type {t.get('type')}")
    if not d["labels"]:
        errs.append(f"{path}: no labels")
    for lab in d["labels"]:
        for k in ("native", "target", "provenance"):
            if not lab.get(k):
                errs.append(f"{path}: label {lab.get('native')!r} missing {k}")
    q = d["question"]
    if not q.get("options_name") or not q.get("context"):
        errs.append(f"{path}: question.options_name and question.context required")
    mods, subs, doms = _taxonomy_sets()
    m = d["metadata"]
    if not m.get("provenance"):
        errs.append(f"{path}: metadata.provenance missing")
    if m.get("modality") not in mods:
        errs.append(f"{path}: metadata.modality {m.get('modality')!r} not in paper taxonomy")
    if m.get("submodality") is None and m.get("submodality_note"):
        pass                                   # taxonomy gap (e.g. plain radiography): no supervision > wrong supervision
    elif m.get("submodality") not in subs:
        errs.append(f"{path}: metadata.submodality {m.get('submodality')!r} not in paper taxonomy "
                    "(use null + submodality_note for a documented taxonomy gap)")
    elif TAXONOMY["submodalities"][m["submodality"]]["modality"] != m.get("modality"):
        errs.append(f"{path}: submodality {m['submodality']!r} does not belong to modality {m.get('modality')!r}")
    domain = m.get("medical_domain")
    for dom in ([domain] if isinstance(domain, str) else (domain or [])):
        if dom not in doms:
            errs.append(f"{path}: metadata.medical_domain {dom!r} not in paper taxonomy")
    if "dedup" in d:                           # opt-in candidate-side dedup variants (data_engine.decontam.index)
        from data_engine.decontam.index import candidate_variants
        try:
            candidate_variants(d)
        except ValueError as e:
            errs.append(f"{path}: {e}")
    return errs


def _hf_repo_of(ref: dict) -> str | None:
    """HF repo id of a download ref, whether given as method hf or as a huggingface.co URL."""
    if ref.get("method") == "hf":
        return str(ref.get("ref", "")).removeprefix("datasets/")
    url = str(ref.get("ref", ""))
    m = re.match(r"https?://(?:www\.)?(?:huggingface\.co|hf\.co)/(?:datasets/|spaces/)?([^/]+/[^/?#]+)", url)
    return m.group(1) if m else None


def _check_hf(repo: str) -> None:
    # validation must not log downloads; just evaluate the denylist patterns
    import fnmatch
    from data_engine.guard import rules
    r = rules()
    if any(fnmatch.fnmatch(repo, p) for p in r["forbidden_mirrors"] + r["forbidden_hf_repos"]):
        raise ComplianceError(f"download ref {repo} is denylisted")


def main(argv: list[str]) -> int:
    paths = [Path(p) for p in argv] or sorted((REG / "datasets").glob("*.yaml"))
    all_errs = []
    for p in paths:
        d = yaml.safe_load(p.read_text())
        all_errs += validate_entry(d, str(p))
    for e in all_errs:
        print(e)
    print(f"registry: {len(paths)} file(s), {len(all_errs)} error(s)")
    return 1 if all_errs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
