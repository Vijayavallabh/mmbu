"""Ledger-gated downloader (feat-014).

  uv run python -m data_engine.download <dataset_id> [...] [--dry-run]
  uv run python -m data_engine.download --all-approved [--workers 4] [--max-gb 300] [--dry-run]

- Every URL passes registry.ledger.assert_download_allowed (approved row, unchanged terms, host on the dataset's
  own allowlist); HF refs pass guard.assert_allowed_hf_repo(purpose="train").
- Entries sharing `source.download_group` share one raw directory and are downloaded once.
- Disk budget: raw staging <= RAW_BUDGET_GB in total and >= MIN_FREE_GB free on /home before each file.
- Files land in raw/<group>/_downloads/; zip/tar archives (recognised by content, not name) are extracted into
  raw/<group>/ and then deleted (sha256 and size are logged first). Declared md5/sha256 are verified; a mismatch
  is retried once and then flagged without aborting the dataset.
- Never attempted: refs needing a login / form / gate (reported as human actions), refs marked optional or as an
  alternative to another ref (e.g. a second copy of the same slides), and tool-based methods not supported here
  (aspera, tcia, gdrive, baidu, osf, s3), which are listed for their own fetchers. A response that turns out to
  be an HTML page (login wall) is discarded and reported.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

from data_engine.guard import ComplianceError, assert_allowed_hf_repo, assert_dataset_not_excluded
from data_engine.registry.ledger import assert_dataset_approved, assert_download_allowed, load_entries, load_ledger

RAW = Path("/home/prachh/work/mmbu/raw")
RAW_BUDGET_GB = 400
MIN_FREE_GB = 300
HUMAN_METHODS = {"kaggle", "synapse", "grand-challenge", "form", "manual", "email", "registration"}
TOOL_METHODS = {"aspera", "tcia", "tcia_manifest", "gdrive", "baidu", "osf", "s3"}
FETCHER_METHODS = {"osf", "s3", "gdrive", "tcia", "tcia_manifest"}          # data_engine/fetchers.py
GENERIC_NAMES = {"content", "file_downloaded", "download", "index.php"}
OPTIONAL_NOTE = re.compile(r"\b(optional alternative|alternative named|alternative copy)\b", re.I)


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


def looks_like_html(path: Path) -> bool:
    """A login wall or error page saved in place of a data file."""
    with open(path, "rb") as f:
        head = f.read(1024).lstrip().lower()
    return head.startswith((b"<!doctype html", b"<html")) or (head.startswith(b"<?xml") and b"<html" in head)


def extract(archive: Path, dest: Path) -> bool:
    """Extract a zip/tar (detected by content). Returns False if the file is not an archive."""
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for m in z.infolist():                       # refuse traversal; '/'-rooted names are relativized by extractall
                rel = Path(m.filename.lstrip("/"))
                if ".." in rel.parts:
                    raise ComplianceError(f"unsafe path in {archive.name}: {m.filename}")
            z.extractall(dest)
        return True
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data")
        return True
    return False


CA_DIR = Path("/home/prachh/work/mmbu/cache/ca")
SYSTEM_CA = Path("/etc/ssl/certs/ca-certificates.crt")


def aia_bundle(host: str) -> Path:
    """System CAs + the intermediate named in the leaf's AIA field, for servers that omit their intermediate
    (TLS stays fully verified)."""
    bundle = CA_DIR / f"{host}.pem"
    if bundle.exists():
        return bundle
    CA_DIR.mkdir(parents=True, exist_ok=True)
    leaf = subprocess.run(f"echo | openssl s_client -connect {host}:443 -servername {host} 2>/dev/null | openssl x509",
                          shell=True, capture_output=True, text=True, check=True).stdout
    text = subprocess.run(["openssl", "x509", "-noout", "-text"], input=leaf, capture_output=True, text=True, check=True).stdout
    m = re.search(r"CA Issuers - URI:(\S+)", text)
    if not m:
        raise RuntimeError(f"{host}: no AIA issuer URL in the leaf certificate")
    der = subprocess.run(["curl", "-fsSL", m.group(1)], capture_output=True, check=True).stdout
    pem = subprocess.run(["openssl", "x509", "-inform", "DER"], input=der, capture_output=True, check=True).stdout.decode()
    bundle.write_text(SYSTEM_CA.read_text() + pem)
    return bundle


def fetch_http(url: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    cmd = ["curl", "-fSL", "--retry", "5", "--retry-delay", "10", "-C", "-", "-s", "-o", str(tmp), url]
    r = subprocess.run(cmd)
    if r.returncode == 60:                               # incomplete certificate chain on the server
        r = subprocess.run(cmd[:1] + ["--cacert", str(aia_bundle(urlparse(url).hostname))] + cmd[1:])
    if r.returncode != 0:
        raise subprocess.CalledProcessError(r.returncode, cmd)
    tmp.rename(out)


def is_index_page(path: Path) -> bool:
    head = path.read_bytes()[:4096].lower()
    return b"index of" in head and b"<a href" in head


def crawl_index(url: str, dest: Path, max_bytes: float, fetch=None) -> list[Path]:
    """Download every file below a web directory listing ('Index of ...'), staying inside the listed path."""
    import html as _html
    import urllib.request
    fetch = fetch or (lambda u: urllib.request.urlopen(u, timeout=60).read().decode("utf-8", "replace"))
    base = url if url.endswith("/") else url + "/"
    got, total, stack = [], 0, [base]
    while stack:
        cur = stack.pop()
        for href in re.findall(r'<a href="([^"?#]+)"', fetch(cur), re.I):
            href = _html.unescape(href)
            if href.startswith(("/", "http", "../")) or href in ("./",):
                continue
            nxt = cur + href
            if not nxt.startswith(base):
                continue
            if href.endswith("/"):
                stack.append(nxt)
                continue
            out = dest / nxt[len(base):]
            if not out.exists():
                fetch_http(nxt, out)
            total += out.stat().st_size
            got.append(out)
            if total > max_bytes:
                raise BudgetError(f"directory {url} exceeds its declared size ({total / 1e9:.1f} GB)")
    return got


def _filename(ref: dict) -> str:
    name = ref.get("filename") or ref.get("file")
    if name and "..." not in name:
        return Path(name).name
    base = Path(urlparse(str(ref.get("ref", ""))).path).name or "download"
    if base in GENERIC_NAMES or base.isdigit():
        base = hashlib.sha1(str(ref.get("ref")).encode()).hexdigest()[:10] + "_" + base
    return base


def _skip_reason(ref: dict) -> str | None:
    note = f"{ref.get('note', '')} {ref.get('notes', '')}"
    if ref.get("optional") or ref.get("alternative") or OPTIONAL_NOTE.search(note):
        return "optional/alternative ref"
    return None


def download_dataset(ds_id: str, raw_root: Path = RAW, ledger=None, entries=None, dry_run: bool = False,
                     keep_archives: bool = False) -> dict:
    ledger = load_ledger() if ledger is None else ledger
    entries = load_entries() if entries is None else entries
    entry = entries[ds_id]
    assert_dataset_not_excluded(entry["name"])
    dest = raw_dir(entry, raw_root)
    log = {"dataset_id": ds_id, "group": dest.name, "files": [], "human_actions": [], "skipped": [], "flags": []}
    for ref in entry["source"].get("download", []):
        method, target = str(ref.get("method", "http")).lower(), str(ref.get("ref", ""))
        if method in HUMAN_METHODS or ref.get("needs_human"):
            log["human_actions"].append(f"{method}: {target} ({ref.get('needs_human') or entry['license'].get('needs_human') or 'login/gate'})")
            continue
        reason = _skip_reason(ref)
        if reason:
            log["skipped"].append(f"{reason}: {target}")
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
        if method in FETCHER_METHODS:
            assert_dataset_approved(ds_id, ledger, entries)
            if dry_run:
                log["files"].append({"ref": target, "method": method, "dry_run": True})
                continue
            from data_engine.fetchers import run_fetcher
            size_gb = float(ref.get("size_gb") or entry.get("size_gb") or 1.0)
            check_budget(size_gb, raw_root)
            log["files"].append(run_fetcher(method, target, dest.name, dest / "_fetch" / method, size_gb))
            continue
        if method in TOOL_METHODS:
            log["skipped"].append(f"needs {method} client (not automated): {target}")
            continue
        if method not in ("http", "https", "wget", "curl"):
            log["skipped"].append(f"unsupported method {method}: {target}")
            continue
        assert_download_allowed(ds_id, target, ledger, entries)
        out = dest / "_downloads" / _filename(ref)
        if dry_run:
            log["files"].append({"ref": target, "out": str(out), "dry_run": True})
            continue
        done_marker = out.with_name(out.name + ".done")
        if done_marker.exists():
            log["files"].append(json.loads(done_marker.read_text()))
            continue
        size_gb = float(ref.get("size_gb") or (ref.get("bytes") or 0) / 1e9 or 1.0)
        dir_cap = max(5.0, float(entry.get("size_gb") or size_gb) * 2.0) * 1e9
        if out.is_dir():                                 # a web directory crawled earlier: resume it
            files = crawl_index(target, out, max_bytes=dir_cap)
            log["files"].append({"ref": target, "directory_files": len(files), "bytes": sum(f.stat().st_size for f in files)})
            continue
        check_budget(size_gb, raw_root)
        for attempt in (1, 2):
            if not out.exists():
                fetch_http(target, out)
            if looks_like_html(out):
                index = is_index_page(out)
                out.unlink()
                if index:
                    files = crawl_index(target, dest / "_downloads" / _filename(ref), max_bytes=dir_cap)
                    log["files"].append({"ref": target, "directory_files": len(files),
                                         "bytes": sum(f.stat().st_size for f in files)})
                else:
                    log["human_actions"].append(f"login wall or HTML page returned: {target}")
                break
            bad = [algo for algo in ("md5", "sha256") if ref.get(algo) and _hash(out, algo) != ref[algo]]
            if bad and attempt == 1:
                out.unlink()
                continue
            if bad:
                log["flags"].append(f"{', '.join(bad)} mismatch after retry for {out.name} (kept; review)")
            break
        if not out.exists():
            continue
        rec = {"ref": target, "file": out.name, "bytes": out.stat().st_size, "sha256": _hash(out, "sha256"),
               "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if extract(out, dest):
            rec["extracted"] = True
            if not keep_archives:
                out.unlink()
                rec["archive_deleted"] = True
        done_marker.parent.mkdir(parents=True, exist_ok=True)
        done_marker.write_text(json.dumps(rec))
        log["files"].append(rec)
    if not dry_run:
        dest.mkdir(parents=True, exist_ok=True)
        with open(dest / "download_log.jsonl", "a") as f:
            f.write(json.dumps(log) + "\n")
    return log


def approved_groups(ledger=None, entries=None) -> list[str]:
    """One representative approved dataset id per download group, smallest first."""
    ledger = load_ledger() if ledger is None else ledger
    entries = load_entries() if entries is None else entries
    reps = {}
    for ds, row in sorted(ledger.items()):
        if row.get("status") != "approved" or ds not in entries:
            continue
        g = entries[ds]["source"].get("download_group") or ds
        reps.setdefault(g, ds)
    return sorted(reps.values(), key=lambda d: float(entries[d].get("size_gb") or 0))


def main(argv: list[str]) -> int:
    dry = "--dry-run" in argv
    workers = int(argv[argv.index("--workers") + 1]) if "--workers" in argv else 1
    max_gb = float(argv[argv.index("--max-gb") + 1]) if "--max-gb" in argv else None
    flag_values = {argv[i + 1] for i, a in enumerate(argv) if a in ("--workers", "--max-gb") and i + 1 < len(argv)}
    ids = [a for a in argv if not a.startswith("--") and a not in flag_values]
    if "--all-approved" in argv:
        entries = load_entries()
        ids, total = [], 0.0
        for ds in approved_groups(entries=entries):
            size = float(entries[ds].get("size_gb") or 0)
            if max_gb is not None and total + size > max_gb:
                continue
            ids.append(ds)
            total += size

    def run(ds):
        try:
            return download_dataset(ds, dry_run=dry)
        except Exception as e:                       # one dataset's failure must not stop the others
            return {"dataset_id": ds, "error": f"{type(e).__name__}: {e}"}

    with ThreadPoolExecutor(max(1, workers)) as ex:
        for log in ex.map(run, ids):
            print(json.dumps({k: log.get(k) for k in ("dataset_id", "error", "human_actions", "skipped", "flags")}
                             | {"files": len(log.get("files", []))}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
