"""Compliance guards. Every downloader, adapter, shard builder and MSV builder must call these.

Rules live in configs/denylist.yaml and docs/compliance.md. A ComplianceError must never be
caught and ignored.
"""
from __future__ import annotations

import datetime as _dt
import fnmatch
import inspect
import os
import re
from functools import lru_cache
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DENYLIST_PATH = REPO_ROOT / "configs" / "denylist.yaml"


class ComplianceError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def rules() -> dict:
    with open(DENYLIST_PATH) as f:
        return yaml.safe_load(f)


def _log_dir() -> Path:
    return Path(os.environ.get("MMBU_LOG_DIR", "/home/prachh/work/mmbu/logs"))


def _caller_module() -> str:
    """Repo-relative path of the first caller outside this file."""
    here = Path(__file__).resolve()
    for frame in inspect.stack()[1:]:
        p = Path(frame.filename).resolve()
        if p == here:
            continue
        try:
            return p.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            return p.as_posix()
    return "<unknown>"


def _matches(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in patterns)


def _log(kind: str, msg: str, caller: str) -> None:
    log_dir = _log_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = _dt.datetime.now().isoformat(timespec="seconds")
    with open(log_dir / f"{kind}.log", "a") as f:
        f.write(f"{ts}\t{caller}\t{msg}\n")


def _quarantine_allowed(caller: str) -> bool:
    return any(caller.startswith(prefix) for prefix in rules()["quarantine_allowed_modules"])


def assert_allowed_hf_repo(repo_id: str, purpose: str = "train") -> None:
    """Call before any Hugging Face download. purpose: 'train' | 'eval' | 'reference'."""
    r = rules()
    caller = _caller_module()
    if _matches(repo_id, r["forbidden_mirrors"]):
        raise ComplianceError(f"{repo_id} is a denylisted mirror (caller={caller})")
    if _matches(repo_id, r["forbidden_hf_repos"]):
        if purpose == "reference" and _matches(repo_id, r["reference_only"]) and _quarantine_allowed(caller):
            _log("reference_access", f"{repo_id}\tpurpose={purpose}", caller)
            return
        raise ComplianceError(f"{repo_id} is forbidden for purpose={purpose} (caller={caller})")
    _log("hub_downloads", f"{repo_id}\tpurpose={purpose}", caller)


def assert_not_quarantined(path: str | os.PathLike) -> None:
    """Call on every input path read by data, MSV or training code."""
    p = Path(path).resolve().as_posix()
    caller = _caller_module()
    for q in rules()["quarantined_paths"]:
        q = q.rstrip("/")
        if p == q or p.startswith(q + "/"):
            if _quarantine_allowed(caller):
                _log("dev_access", p, caller)
                return
            raise ComplianceError(f"{p} is quarantined; caller {caller} may not read it")


def _name_key(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def _tokens(s: str) -> set[str]:
    out, cur = set(), []
    for ch in s.lower():
        if ch.isalnum():
            cur.append(ch)
        elif cur:
            out.add("".join(cur))
            cur = []
    if cur:
        out.add("".join(cur))
    return out


def _matching_exclusions(dataset_name: str) -> list[str]:
    """The excluded_datasets entries that match a name or id (normalized, as assert_dataset_not_excluded describes)."""
    key, toks = _name_key(dataset_name), _tokens(dataset_name)
    hits = []
    for ex in rules()["excluded_datasets"]:
        ek = _name_key(ex)
        if key == ek or (len(ek) >= 6 and ek in key) or (len(ek) < 6 and ek in toks):
            hits.append(ex)
    return hits


EXCEPTION_FIELDS = ("excluded", "id", "name", "approved")
_REGISTRY_ID = re.compile(r"[a-z0-9][a-z0-9_]*")


def excluded_dataset_exceptions() -> list[dict]:
    """configs/denylist.yaml `excluded_dataset_exceptions`: registry entries that an excluded_datasets name would refuse
    but that the user approved by their exact registry id AND name (docs/compliance.md section 5), one record each:
    {excluded: <the excluded_datasets entry it lifts>, id: <registry id>, name: <registry name>, approved: <basis>}.
    Absent or empty (the state until the user approves one): no exception, and every excluded name and id stays refused.
    Read strictly and fail closed: a malformed record raises in every check that reaches it, and so does a record whose
    id or name the named exclusion would not refuse, or ids and names that repeat."""
    r = rules()
    recs = r.get("excluded_dataset_exceptions")
    if not recs:
        return []
    where = "configs/denylist.yaml excluded_dataset_exceptions"
    if not isinstance(recs, list):
        raise ComplianceError(f"{where} must be a list of records {EXCEPTION_FIELDS}")
    out = []
    for i, rec in enumerate(recs):
        if not isinstance(rec, dict) or set(rec) != set(EXCEPTION_FIELDS) or \
                not all(isinstance(rec[k], str) and rec[k] and rec[k] == rec[k].strip() for k in EXCEPTION_FIELDS):
            raise ComplianceError(f"{where}[{i}] must hold exactly {EXCEPTION_FIELDS}, each a non-empty string")
        if rec["excluded"] not in (r.get("excluded_datasets") or []):
            raise ComplianceError(f"{where}[{i}]: {rec['excluded']!r} is not an excluded_datasets entry")
        if not _REGISTRY_ID.fullmatch(rec["id"]):
            raise ComplianceError(f"{where}[{i}]: id {rec['id']!r} is not a registry id ([a-z0-9_])")
        for s in (rec["id"], rec["name"]):
            if rec["excluded"] not in _matching_exclusions(s):
                raise ComplianceError(f"{where}[{i}]: {s!r} is not refused by {rec['excluded']!r}, so it needs no exception")
        out.append(dict(rec))
    strings = [x["id"] for x in out] + [x["name"] for x in out]
    if len(set(strings)) != len(strings):
        raise ComplianceError(f"{where}: every id and name must appear once")
    return out


def assert_dataset_not_excluded(dataset_name: str) -> None:
    """Normalized matching so spelling variants ('Fitzpatrick 17k', 'RadImageNet (MSK)') are caught.
    Long excluded names (>= 6 alnum chars) match as substrings; short ones (e.g. 'PH2', 'HRF') only as a
    whole name or a whole token, to avoid false positives.
    An excluded_dataset_exceptions record lifts only the exclusion it names, and only for a string EQUAL to its registry
    id or name (no normalization, no prefix or substring match): any other spelling, copy or split of the same source
    stays refused."""
    hits = _matching_exclusions(dataset_name)
    if not hits:
        return
    lifted = {rec["excluded"] for rec in excluded_dataset_exceptions() if dataset_name in (rec["id"], rec["name"])}
    for ex in hits:
        if ex not in lifted:
            raise ComplianceError(f"dataset {dataset_name!r} is excluded ({ex}; license/contamination); see docs/compliance.md")


def assert_entry_not_excluded(entry: dict) -> None:
    """A registry entry: its name and its id each pass assert_dataset_not_excluded, and an entry that uses an
    excluded_dataset_exceptions record uses it whole, its id AND its name equal to the record's (no other entry can
    borrow the approved name under another id, or the approved id under another name)."""
    eid, name = str(entry.get("id") or ""), str(entry.get("name") or "")
    assert_dataset_not_excluded(name)
    assert_dataset_not_excluded(eid)
    for rec in excluded_dataset_exceptions():
        if {eid, name} & {rec["id"], rec["name"]} and (eid, name) != (rec["id"], rec["name"]):
            raise ComplianceError(f"entry {eid!r} ({name!r}) uses part of the exception for {rec['id']!r} "
                                  f"({rec['name']!r}); an exception covers its exact id and name together only")


def forbidden_hf_file_globs(repo_id: str) -> list[str]:
    """configs/denylist.yaml `forbidden_hf_files`: '<owner>/<name>/<path glob>' entries for files of a Hugging Face
    dataset repository that are never fetched, e.g. the benchmark and validation files of a repository whose training
    files are approved (absent: no rule). Returns the path globs that apply to repo_id."""
    entries = rules().get("forbidden_hf_files")
    if not entries:
        return []
    if not isinstance(entries, list) or not all(isinstance(x, str) and x.count("/") >= 2 and x.split("/", 2)[2]
                                                for x in entries):
        raise ComplianceError("configs/denylist.yaml forbidden_hf_files must be a list of '<owner>/<name>/<path glob>'")
    return [x.split("/", 2)[2] for x in entries if "/".join(x.split("/", 2)[:2]) == repo_id]


_HF_URL = re.compile(r"https?://(?:www\.)?(?:huggingface\.co|hf\.co)/datasets/([^/?#]+/[^/?#]+)"
                     r"(?:/(?:resolve|blob|raw)/[^/?#]+/([^?#]+))?")


def assert_hf_url_allowed(url: str) -> None:
    """An http ref into a Hugging Face dataset repository is held to the same forbidden_hf_files rules as an hf ref: a
    resolve/blob/raw URL names one exact file, and any other URL into a repository with rules is refused."""
    m = _HF_URL.match(str(url))
    if m:
        from urllib.parse import unquote
        assert_hf_files_allowed(m.group(1), [unquote(m.group(2))] if m.group(2) else None)


def assert_hf_files_allowed(repo_id: str, paths: list[str] | None) -> None:
    """Before an hf snapshot (paths = its allow patterns; None = the whole repository) and for a registry ref's declared
    files: a repository with forbidden_hf_files rules is fetched only by exact file names (no glob characters, never a
    whole snapshot), and no name may match a rule (compared case-insensitively)."""
    globs = forbidden_hf_file_globs(repo_id)
    if not globs:
        return
    if paths is None:
        raise ComplianceError(f"{repo_id} has forbidden_hf_files rules: it is fetched only by exact file names "
                              "(fetch_config hf.allow_from), never as a whole snapshot")
    for p in paths:
        if not isinstance(p, str) or not p or p.endswith("/") or any(c in p for c in "*?[]"):
            raise ComplianceError(f"{repo_id}: {p!r} is not an exact file name (the repository has forbidden_hf_files "
                                  "rules)")
        hit = [g for g in globs if fnmatch.fnmatchcase(p.lower(), g.lower())]
        if hit:
            raise ComplianceError(f"{repo_id}/{p} matches forbidden_hf_files {hit[0]!r}; it is never fetched")


GRADER_DIRECTED = ("[result]", "true answer:", "model answer:", "label set", "valid labels are")


def has_grader_directed_text(text: str) -> bool:
    """True if a model output addresses the grader. RL reward -> 0; release gate -> fail."""
    low = text.lower()
    if any(s in low for s in GRADER_DIRECTED):
        return True
    return any(line.strip().lower().startswith("rationale:") for line in text.splitlines()) and "[result" in low
