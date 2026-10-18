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

import fnmatch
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
HUMAN_METHODS = {"synapse", "grand-challenge", "form", "manual", "email", "registration"}
TOOL_METHODS = {"aspera", "tcia", "tcia_manifest", "gdrive", "baidu", "osf", "s3"}
FETCHER_METHODS = {"osf", "s3", "gdrive", "tcia", "tcia_manifest", "kaggle"}          # data_engine/fetchers.py
GENERIC_NAMES = {"content", "file_downloaded", "download", "index.php"}
OPTIONAL_NOTE = re.compile(r"\b(optional alternative|alternative named|alternative copy|alternative to)\b", re.I)


class BudgetError(RuntimeError):
    pass


def raw_dir(entry: dict, raw_root: Path = RAW) -> Path:
    return raw_root / (entry["source"].get("download_group") or entry["id"])


def _du_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    # du exits 1 when files vanish mid-scan (other jobs writing); its total is still usable
    r = subprocess.run(["du", "-sb", str(path)], capture_output=True, text=True)
    fields = r.stdout.split()
    if not fields:
        raise RuntimeError(f"du failed for {path}: {r.stderr.strip()[:200]}")
    return int(fields[0]) / 1e9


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


def _excluded(name: str, exclude) -> bool:
    name = name.lstrip("/")
    return any(fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(name, pat.rstrip("/") + "/*") for pat in exclude)


def extract(archive: Path, dest: Path, exclude=()) -> bool:
    """Extract a zip/tar (detected by content). Returns False if the file is not an archive.
    `exclude`: fnmatch globs (a pattern also covers everything below it) for members never written to disk, e.g. an
    official test folder packed into the same archive as the training images (fetch_config.yaml: <group>.extract.exclude)."""
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            members = []
            for m in z.infolist():                       # refuse traversal; '/'-rooted names are relativized by extractall
                rel = Path(m.filename.lstrip("/"))
                if ".." in rel.parts:
                    raise ComplianceError(f"unsafe path in {archive.name}: {m.filename}")
                if not _excluded(m.filename, exclude):
                    members.append(m)
            z.extractall(dest, members=members)
        return True
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            t.extractall(dest, members=[m for m in t.getmembers() if not _excluded(m.name, exclude)], filter="data")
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


def crawl_index(url: str, dest: Path, max_bytes: float, fetch=None, exclude=()) -> list[Path]:
    """Download every file below a web directory listing ('Index of ...'), staying inside the listed path.

    `exclude`: fnmatch globs matched against the path relative to `url` and against the file name."""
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
            rel = nxt[len(base):]
            if any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(Path(rel).name, pat) for pat in exclude):
                continue
            out = dest / rel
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
                     keep_archives: bool = False, force_released: bool = False) -> dict:
    from data_engine.adapters.core import RAW_RELEASED
    ledger = load_ledger() if ledger is None else ledger
    entries = load_entries() if entries is None else entries
    entry = entries[ds_id]
    assert_dataset_not_excluded(entry["name"])
    dest = raw_dir(entry, raw_root)
    log = {"dataset_id": ds_id, "group": dest.name, "files": [], "human_actions": [], "skipped": [], "flags": [], "deferred": []}
    if (dest / RAW_RELEASED).exists() and not force_released:     # compacted, verified and released: never refetch
        log["skipped"].append("raw released after compaction (data_engine/compact.py); use --force-released to refetch")
        return log
    refs = sorted(entry["source"].get("download", []), key=lambda r: float(r.get("size_gb") or 0))   # metadata first
    for ref in refs:
        try:
            _download_ref(ds_id, entry, ref, dest, raw_root, ledger, entries, dry_run, keep_archives, log)
        except BudgetError as e:                         # does not fit now: keep going with the other refs
            log["deferred"].append(f"{ref.get('ref')}: {e}")
    if not dry_run:
        dest.mkdir(parents=True, exist_ok=True)
        with open(dest / "download_log.jsonl", "a") as f:
            f.write(json.dumps(log) + "\n")
    return log


def _download_ref(ds_id, entry, ref, dest, raw_root, ledger, entries, dry_run, keep_archives, log) -> None:
    if True:
        method, target = str(ref.get("method", "http")).lower(), str(ref.get("ref", ""))
        if method in HUMAN_METHODS or ref.get("needs_human"):
            log["human_actions"].append(f"{method}: {target} ({ref.get('needs_human') or entry['license'].get('needs_human') or 'login/gate'})")
            return
        reason = _skip_reason(ref)
        if reason:
            log["skipped"].append(f"{reason}: {target}")
            return
        if method == "hf":
            assert_allowed_hf_repo(target, purpose="train")
            assert_download_allowed(ds_id, f"https://huggingface.co/datasets/{target}", ledger, entries)
            if dry_run:
                log["files"].append({"ref": target, "dry_run": True})
                return
            from huggingface_hub import snapshot_download
            check_budget(float(ref.get("size_gb") or 1.0), raw_root)
            path = snapshot_download(target, repo_type="dataset", local_dir=dest / "_hf" / target.replace("/", "__"),
                                     revision=ref.get("revision"))
            log["files"].append({"ref": target, "path": str(path), "method": "hf"})
            return
        if method == "kaggle":                         # needs the team's API token; competitions need rules acceptance
            from data_engine.fetchers import kaggle_token
            if target.startswith("competitions/") or not kaggle_token():
                log["human_actions"].append(f"kaggle: {target} (competition rules or API token needed)")
                return
            assert_download_allowed(ds_id, f"https://www.kaggle.com/datasets/{target}", ledger, entries)
        if method in FETCHER_METHODS:
            assert_dataset_approved(ds_id, ledger, entries)
            if dry_run:
                log["files"].append({"ref": target, "method": method, "dry_run": True})
                return
            from data_engine.fetchers import run_fetcher
            size_gb = float(ref.get("size_gb") or entry.get("size_gb") or 1.0)
            budget = lambda gb: check_budget(gb, raw_root)                       # noqa: E731
            if method not in ("tcia", "tcia_manifest"):  # TCIA checks the bytes still missing, so resumes fit
                budget(size_gb)
            log["files"].append(run_fetcher(method, target, dest.name, dest / "_fetch" / method, size_gb, budget))
            return
        if method in TOOL_METHODS:
            log["skipped"].append(f"needs {method} client (not automated): {target}")
            return
        if method not in ("http", "https", "wget", "curl"):
            log["skipped"].append(f"unsupported method {method}: {target}")
            return
        assert_download_allowed(ds_id, target, ledger, entries)
        out = dest / "_downloads" / _filename(ref)
        if dry_run:
            log["files"].append({"ref": target, "out": str(out), "dry_run": True})
            return
        done_marker = out.with_name(out.name + ".done")
        if done_marker.exists():
            log["files"].append(json.loads(done_marker.read_text()))
            return
        size_gb = float(ref.get("size_gb") or (ref.get("bytes") or 0) / 1e9 or 1.0)
        dir_cap = max(5.0, float(entry.get("size_gb") or size_gb) * 2.0) * 1e9
        crawl_dir = dest / "_downloads" / re.sub(r"[^A-Za-z0-9_.-]+", "_", urlparse(target).path.strip("/"))
        from data_engine.fetchers import load_config
        exclude = ((load_config().get(dest.name) or {}).get("crawl") or {}).get("exclude") or ()
        if out.is_dir() and not crawl_dir.is_dir():      # crawled earlier under the old basename naming
            crawl_dir = out
        if crawl_dir.is_dir():                           # a web directory crawled earlier: resume it
            files = crawl_index(target, crawl_dir, max_bytes=dir_cap, exclude=exclude)
            log["files"].append({"ref": target, "directory_files": len(files), "bytes": sum(f.stat().st_size for f in files)})
            return
        check_budget(size_gb, raw_root)
        for attempt in (1, 2):
            if not out.exists():
                fetch_http(target, out)
            if looks_like_html(out):
                index = is_index_page(out)
                out.unlink()
                if index:
                    files = crawl_index(target, crawl_dir, max_bytes=dir_cap, exclude=exclude)   # unique per URL path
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
            return
        rec = {"ref": target, "file": out.name, "bytes": out.stat().st_size, "sha256": _hash(out, "sha256"),
               "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        from data_engine.fetchers import load_config as _cfg
        if extract(out, dest, ((_cfg().get(dest.name) or {}).get("extract") or {}).get("exclude") or ()):
            rec["extracted"] = True
            if not keep_archives:
                out.unlink()
                rec["archive_deleted"] = True
        done_marker.parent.mkdir(parents=True, exist_ok=True)
        done_marker.write_text(json.dumps(rec))
        log["files"].append(rec)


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

    force = "--force-released" in argv

    def run(ds):
        try:
            return download_dataset(ds, dry_run=dry, force_released=force)
        except Exception as e:                       # one dataset's failure must not stop the others
            return {"dataset_id": ds, "error": f"{type(e).__name__}: {e}"}

    with ThreadPoolExecutor(max(1, workers)) as ex:
        for log in ex.map(run, ids):
            print(json.dumps({k: log.get(k) for k in ("dataset_id", "error", "human_actions", "skipped", "flags", "deferred")}
                             | {"files": len(log.get("files", []))}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
