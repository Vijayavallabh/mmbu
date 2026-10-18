"""Compliance and secret scan over tracked source files. Exit 1 on any finding.

- Forbidden strings from configs/denylist.yaml (`forbidden_code_strings`) may appear only in
  docs/, configs/, the allowed quarantine modules, this scanner, tests, and harness/plan docs.
- Registry YAMLs (data_engine/registry/datasets/) are scanned on their machine-actionable fields only
  (source, download refs, adapter, adapter_args, split); free-text notes may name benchmarks, e.g. to
  record that a dataset is a benchmark source and must be decontaminated.
- Secrets (HF/OpenAI/Anthropic/AWS/GitHub/Kaggle tokens) may appear nowhere.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SCANNED_SUFFIXES = {".py", ".sh", ".yaml", ".yml", ".json", ".toml", ".md", ".txt", ".cfg", ".ini", ".jinja"}
STRING_EXEMPT_PREFIXES = (
    "docs/",
    "configs/",
    "tests/",
    "tools/check_forbidden.py",
    "eval/harness_replica/sanity/",
    "data_engine/decontam/build_reference_hashes.py",
    "data_engine/guard.py",
)
STRING_EXEMPT_FILES = {"MMBU_PLAN.md", "CLAUDE.md", "progress.md", "session-handoff.md", "feature_list.json"}
REGISTRY_PREFIX = "data_engine/registry/datasets/"
REGISTRY_ACTIONABLE = ("source", "adapter", "adapter_args", "split")
SKIP_DIRS = {".git", ".venv", "claude-me", "__pycache__", "node_modules", ".pytest_cache"}

SECRET_PATTERNS = [
    re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"\bsk-[A-Za-z0-9]{32,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bKGAT_[A-Za-z0-9]{24,}\b"),              # Kaggle API token
]


def candidate_files() -> list[Path]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=REPO, capture_output=True, text=True, check=True,
        ).stdout.splitlines()
        files = [REPO / f for f in out]
    except (subprocess.CalledProcessError, FileNotFoundError):
        files = [p for p in REPO.rglob("*") if p.is_file()]
    keep = []
    for p in files:
        rel = p.relative_to(REPO)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if p.suffix in SCANNED_SUFFIXES or p.name == "init.sh":
            keep.append(p)
    return keep


def scan(files: list[Path], forbidden: list[str]) -> list[str]:
    findings = []
    for p in files:
        rel = p.relative_to(REPO).as_posix()
        try:
            text = p.read_text(errors="ignore")
        except OSError:
            continue
        for pat in SECRET_PATTERNS:
            for m in pat.finditer(text):
                findings.append(f"SECRET {rel}: matches {pat.pattern} ({m.group(0)[:8]}...)")
        if rel.startswith(STRING_EXEMPT_PREFIXES) or rel in STRING_EXEMPT_FILES:
            continue
        if rel.startswith(REGISTRY_PREFIX) and p.suffix in (".yaml", ".yml"):
            try:
                d = yaml.safe_load(text) or {}
                text = json.dumps({k: d.get(k) for k in REGISTRY_ACTIONABLE}, default=str)
            except yaml.YAMLError:
                findings.append(f"FORBIDDEN {rel}: unparsable registry YAML")
                continue
        low = text.lower()
        for s in forbidden:
            if s.lower() in low:
                findings.append(f"FORBIDDEN {rel}: contains {s!r} (see docs/compliance.md)")
    return findings


def main() -> int:
    forbidden = yaml.safe_load((REPO / "configs" / "denylist.yaml").read_text())["forbidden_code_strings"]
    files = candidate_files()
    findings = scan(files, forbidden)
    for f in findings:
        print(f)
    print(f"check_forbidden: scanned {len(files)} files, {len(findings)} finding(s)")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
