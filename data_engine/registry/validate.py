"""Validate dataset registry YAMLs (data_engine/registry/datasets/*.yaml) against the schema rules.

  uv run python -m data_engine.registry.validate [paths...]

Rules (docs/compliance.md):
- required fields present; license tier in {A,B,C}; tier C needs `permission` (usable) or `needs_human` (blocked)
- every label has native + target + provenance; every metadata value has provenance
- metadata modality/submodality/domain come from taxonomy.yaml (paper vocabulary)
- dataset not excluded (guard: name and id, an excluded_dataset_exceptions record only as an exact id + name pair);
  download refs not on the denylist (repository ids compared case-insensitively; Hugging Face URLs parsed by
  guard.parse_hf_url: any case, port, hf.co alias, api and datasets-server forms, no '.', '..' or empty segments); a
  repository that an excluded_dataset_exceptions record binds only for that record's entry, through an hf ref whose
  only_files (exact names at a pinned revision) are among the record's files at its revision, or a resolve URL of one
  of them
- a license.permission that is a placeholder (ledger.permission_on_file: PENDING anywhere, <...>, TBD, N/A, empty, a
  byte-order mark or quote at the start) is refused until the permission is recorded
- splits never use official test data for training
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

from data_engine.guard import (ComplianceError, assert_entry_not_excluded, assert_hf_files_allowed, assert_hf_url_allowed,
                               check_hf_repo, parse_hf_url)
from data_engine.registry.ledger import permission_on_file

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
        assert_entry_not_excluded(d)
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
    if lic.get("permission") not in (None, "") and not permission_on_file(lic):
        errs.append(f"{path}: license.permission is a placeholder (PENDING, a <...> token, TBD, N/A, empty, or a "
                    "byte-order mark or quote at the start: ledger.permission_on_file); record the permission (date, "
                    "grantor, scope) before this entry can validate or be stamped")
    if d["mmbu_source_risk"] not in RISKS:
        errs.append(f"{path}: mmbu_source_risk must be one of {sorted(RISKS)}")
    if d.get("role", "train") not in ROLES:
        errs.append(f"{path}: role must be one of {sorted(ROLES)} (msv_ood = evaluation only, never trained)")
    for ref in d["source"].get("download", []):
        names, problems = only_files_of(ref)
        errs += [f"{path}: {p}" for p in problems]
        try:
            if ref.get("method") == "hf":
                repo = _hf_repo_of(ref)
                _check_hf(repo, d)
                assert_hf_files_allowed(repo, names, ref.get("revision"), d)
            else:
                url = str(ref.get("ref", ""))
                try:
                    assert_hf_url_allowed(url, entry=d)
                except ComplianceError as e:
                    raise ComplianceError(f"download ref {url}: {e}") from None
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


ONLY_FILE_FIELDS = {"filename", "bytes", "git_oid"}


def only_files_of(ref: dict) -> tuple[list[str] | None, list[str]]:
    """(file names, problems) of a download ref's `only_files`: the exact repository files an hf ref may ever fetch, at
    its pinned 40-hex revision, each {filename, bytes, git_oid} (git_oid = the git blob id of the file's LFS pointer, as
    the Hugging Face tree API lists it; fetchers.lfs_blob_oid). None when the ref declares no only_files. data_engine.
    download fetches such a ref only through fetch_config hf.allow_from and only if the allow patterns equal these
    names."""
    if "only_files" not in ref:
        return None, []
    files, probs = ref.get("only_files"), []
    if ref.get("method") != "hf":
        probs.append(f"only_files is for hf refs (got method {ref.get('method')!r})")
    if not re.fullmatch(r"[0-9a-f]{40}", str(ref.get("revision") or "")):
        probs.append(f"an hf ref with only_files needs a 40-hex revision (got {ref.get('revision')!r})")
    if not isinstance(files, list) or not files:
        return None, probs + ["only_files must be a non-empty list of {filename, bytes, git_oid}"]
    names = []
    for f in files:
        if not isinstance(f, dict) or set(f) != ONLY_FILE_FIELDS:
            probs.append(f"only_files item {f!r} must hold exactly {sorted(ONLY_FILE_FIELDS)}")
            continue
        n = f["filename"]
        if not isinstance(n, str) or not n or n.startswith("/") or ".." in n.split("/") or any(c in n for c in "*?[]{}"):
            probs.append(f"only_files filename {n!r} must be an exact relative path (no glob characters)")
        if not isinstance(f["bytes"], int) or isinstance(f["bytes"], bool) or f["bytes"] <= 0:
            probs.append(f"only_files {n!r}: bytes must be a positive integer")
        if not re.fullmatch(r"[0-9a-f]{40}", str(f["git_oid"])):
            probs.append(f"only_files {n!r}: git_oid must be a 40-hex git blob id")
        names.append(n)
    if len(set(names)) != len(names):
        probs.append("only_files names must be unique")
    return names, probs


def _hf_repo_of(ref: dict) -> str | None:
    """HF repo id of a download ref, whether given as method hf or as a Hugging Face URL (guard.parse_hf_url: any case,
    any port, the hf.co alias, the api, resolve-cache and datasets-server forms)."""
    if ref.get("method") == "hf":
        return str(ref.get("ref", "")).strip().removeprefix("datasets/")
    u = parse_hf_url(str(ref.get("ref", "")))
    if u is None:
        return None
    return u["repo"] or (u["candidates"][0] if u["candidates"] else None)


def _check_hf(repo: str, entry: dict | None = None) -> None:
    """The guard's repository rules for a registry hf ref, without the download log (guard.check_hf_repo; repository ids
    compared case-insensitively; a repository bound by an excluded_dataset_exceptions record only for its own entry)."""
    try:
        check_hf_repo(repo, purpose="train", entry=entry, caller="data_engine/registry/validate.py")
    except ComplianceError as e:
        raise ComplianceError(f"download ref {repo} is denylisted ({e})") from None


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
