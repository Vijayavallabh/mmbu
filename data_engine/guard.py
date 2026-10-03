"""Compliance guards. Every downloader, adapter, shard builder and MSV builder must call these.

Rules live in configs/denylist.yaml and docs/compliance.md. A ComplianceError must never be
caught and ignored.
"""
from __future__ import annotations

import datetime as _dt
import fnmatch
import inspect
import os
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


def assert_dataset_not_excluded(dataset_name: str) -> None:
    """Normalized matching so spelling variants ('Fitzpatrick 17k', 'RadImageNet (MSK)') are caught.
    Long excluded names (>= 6 alnum chars) match as substrings; short ones (e.g. 'PH2', 'HRF') only as a
    whole name or a whole token, to avoid false positives."""
    key, toks = _name_key(dataset_name), _tokens(dataset_name)
    for ex in rules()["excluded_datasets"]:
        ek = _name_key(ex)
        if key == ek or (len(ek) >= 6 and ek in key) or (len(ek) < 6 and ek in toks):
            raise ComplianceError(f"dataset {dataset_name!r} is excluded ({ex}; license/contamination); see docs/compliance.md")


GRADER_DIRECTED = ("[result]", "true answer:", "model answer:", "label set", "valid labels are")


def has_grader_directed_text(text: str) -> bool:
    """True if a model output addresses the grader. RL reward -> 0; release gate -> fail."""
    low = text.lower()
    if any(s in low for s in GRADER_DIRECTED):
        return True
    return any(line.strip().lower().startswith("rationale:") for line in text.splitlines()) and "[result" in low
