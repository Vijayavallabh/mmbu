"""Ledger-gated downloader (feat-014).

  uv run python -m data_engine.download <dataset_id> [...]   # approved ledger rows only

- Every URL passes registry.ledger.assert_download_allowed (approved row, unchanged terms, host on the dataset's
  own allowlist); HF refs pass guard.assert_allowed_hf_repo(purpose="train").
- Disk budget: raw staging <= RAW_BUDGET_GB in total and >= MIN_FREE_GB free on /home before each file.
- Files land in /home/prachh/work/mmbu/raw/<id>/_downloads/, are sha256-logged (download_log.jsonl), and
  zip/tar archives are extracted into raw/<id>/. Checksums declared in the registry (md5/sha256) are verified.
- Refs needing a login / form / gate (method kaggle, synapse, grand-challenge, form, manual) are reported as
  human actions and never attempted.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

from data_engine.guard import ComplianceError, assert_allowed_hf_repo, assert_dataset_not_excluded
from data_engine.registry.ledger import assert_download_allowed, load_entries, load_ledger

RAW = Path("/home/prachh/work/mmbu/raw")
RAW_BUDGET_GB = 400
MIN_FREE_GB = 300
HUMAN_METHODS = {"kaggle", "synapse", "grand-challenge", "form", "manual", "email", "registration"}


class BudgetError(RuntimeError):
    pass


def raw_dir(entry: dict, raw_root: Path = RAW) -> Path:
    return raw_root / (entry["source"].get("download_group") or entry["id"])


def _du_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    out = subprocess.run(["du", "-sb", str(path)], capture_output=True, text=True, check=True).stdout.split()[0]
    return int(out) / 1e9


def check_budget(expected_gb: float, raw_root: Path = RAW, home: Path = Path("/home")) -> None:
    free = shutil.disk_usage(home).free / 1e9
    if free - expected_gb < MIN_FREE_GB:
        raise BudgetError(f"/home would drop below {MIN_FREE_GB} GB free ({free:.0f} GB free, need {expected_gb:.1f} GB)")
    used = _du_gb(raw_root)
    if used + expected_gb > RAW_BUDGET_GB:
        raise BudgetError(f"raw staging budget {RAW_BUDGET_GB} GB exceeded ({used:.0f} GB used + {expected_gb:.1f} GB)")


def _hash(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def extract(archive: Path, dest: Path) -> None:
    name = archive.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for m in z.infolist():                       # refuse path traversal
                if Path(m.filename).is_absolute() or ".." in Path(m.filename).parts:
                    raise ComplianceError(f"unsafe path in {archive.name}: {m.filename}")
            z.extractall(dest)
    elif name.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")):
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data")


def fetch_http(url: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    subprocess.run(["curl", "-fSL", "--retry", "5", "--retry-delay", "10", "-C", "-", "-o", str(tmp), url], check=True)
    tmp.rename(out)


def download_dataset(ds_id: str, raw_root: Path = RAW, ledger=None, entries=None, dry_run: bool = False) -> dict:
    ledger = load_ledger() if ledger is None else ledger
    entries = load_entries() if entries is None else entries
    entry = entries[ds_id]
    assert_dataset_not_excluded(entry["name"])
    dest = raw_dir(entry, raw_root)                      # split entries share one download (source.download_group)
    log = {"dataset_id": ds_id, "files": [], "human_actions": [], "skipped": []}
    for ref in entry["source"].get("download", []):
        method, target = str(ref.get("method", "http")).lower(), str(ref.get("ref", ""))
        if method in HUMAN_METHODS or ref.get("needs_human"):
            log["human_actions"].append(f"{method}: {target} ({ref.get('needs_human') or entry['license'].get('needs_human') or 'login/gate'})")
            continue
        if method == "hf":
            assert_allowed_hf_repo(target, purpose="train")
            assert_download_allowed(ds_id, f"https://huggingface.co/datasets/{target}", ledger, entries)
            if dry_run:
                log["files"].append({"ref": target, "dry_run": True})
                continue
            from huggingface_hub import snapshot_download
            check_budget(float(ref.get("size_gb") or 1.0), raw_root)
            path = snapshot_download(target, repo_type="dataset", local_dir=dest / "_hf" / target.replace("/", "__"),
                                     revision=ref.get("revision"))
            log["files"].append({"ref": target, "path": str(path), "method": "hf"})
            continue
        if method not in ("http", "https", "wget", "curl"):
            log["skipped"].append(f"unsupported method {method}: {target}")
            continue
        assert_download_allowed(ds_id, target, ledger, entries)
        if dry_run:
            log["files"].append({"ref": target, "dry_run": True})
            continue
        check_budget(float(ref.get("size_gb") or 1.0), raw_root)
        out = dest / "_downloads" / (ref.get("filename") or target.rstrip("/").split("/")[-1].split("?")[0])
        if not out.exists():
            fetch_http(target, out)
        rec = {"ref": target, "path": str(out), "bytes": out.stat().st_size, "sha256": _hash(out, "sha256"),
               "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        for algo in ("md5", "sha256"):
            if ref.get(algo) and _hash(out, algo) != ref[algo]:
                raise ComplianceError(f"{ds_id}: {algo} mismatch for {out.name}")
        extract(out, dest)
        log["files"].append(rec)
    if not dry_run:
        dest.mkdir(parents=True, exist_ok=True)
        with open(dest / "download_log.jsonl", "a") as f:
            f.write(json.dumps(log) + "\n")
    return log


def main(argv: list[str]) -> int:
    dry = "--dry-run" in argv
    for ds in [a for a in argv if not a.startswith("--")]:
        print(json.dumps(download_dataset(ds, dry_run=dry), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
