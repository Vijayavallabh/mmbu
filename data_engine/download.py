"""Ledger-gated downloader (feat-014).

  uv run python -m data_engine.download <dataset_id> [...] [--dry-run]
  uv run python -m data_engine.download --all-approved [--workers 4] [--max-gb 300] [--dry-run]
  uv run python -m data_engine.download --local <dataset_id> [...]      # files a person placed in _downloads/

- Every URL passes registry.ledger.assert_download_allowed (approved row, unchanged terms, host on the dataset's
  own allowlist, and guard.assert_hf_url_allowed for Hugging Face URLs, crawled links included); HF refs pass
  guard.assert_allowed_hf_repo(purpose="train", entry=<the entry>). A repository that an excluded_dataset_exceptions
  record binds (configs/denylist.yaml) is fetched only by that record's entry, only as an hf snapshot of exact file
  names (fetch_config allow_from equal to the ref's only_files) at the record's revision
  (guard.assert_hf_files_allowed), never through tar_stream, range_members or parts.
- fetch_config.yaml <group>.hf.allow_from: an hf ref fetches only the repo paths built from that id list (e.g. the
  patients of the official training and validation lists; hf_allow_patterns); until the list exists the ref is deferred.
- --local (ingest_local): refs behind a login, form or browser check are downloaded by a person into
  raw/<group>/_downloads/ (docs/manual_downloads_2026-11-26.md). Needs an approved ledger row; each file is hashed
  (sha256, size) and checked against the bytes/md5/sha256 its ref declares; archives are listed into
  <archive>.members.txt and extracted with the group's extract rules only after the coordinator has reviewed that list
  and set fetch_config <group>.extract.manual_reviewed: true. Manual archives are never deleted. In such a group the
  http route never fetches or extracts (it points to --local). With <group>.extract.truncated_zip: true, a drop that is
  a streamed zip cut short (no central directory, e.g. OSF's on-the-fly project zip whose download stopped early) is
  walked by its local headers (zipstream_walk): the complete members are CRC-checked, listed and extracted under the
  same rules, and the member that the end of the file cuts is never written. With <group>.extract.split_zip, the
  byte-split volumes of one zip (e.g. 7-Zip's name.zip.001, .002, ...) are checked against their declared bytes and
  md5 / sha256 and read in order as one archive (SplitReader; no joined copy is written), then listed and extracted
  under the same rules.
- Entries sharing `source.download_group` share one raw directory and are downloaded once.
- Disk budget: raw staging <= RAW_BUDGET_GB in total and >= MIN_FREE_GB free on /home before each file.
- Files land in raw/<group>/_downloads/; zip/tar/rar archives (recognised by content, not name) are extracted into
  raw/<group>/ and then deleted (sha256 and size are logged first). Declared md5/sha256 are verified; a mismatch
  is retried once and then flagged without aborting the dataset.
- fetch_config.yaml <group>.extract.include_from names a JSON list of exact archive member names: only those members
  are written (for archives whose wanted members are too scattered for exclude globs). Until that list is built, refs
  with an archive file name are deferred; an archive that matches none of its names is kept and stops the dataset.
- fetch_config.yaml <group>.extract.tiff_levels: http refs of tiled pyramid TIFFs are fetched as their coarse levels
  only, by HTTP range requests (_fetch_tiff_levels -> fetchers.tiff_levels_fetch), never as whole files.
- Never attempted: refs needing a login / form / gate (reported as human actions), refs marked optional or as an
  alternative to another ref (e.g. a second copy of the same slides), and tool-based methods not supported here
  (aspera, tcia, gdrive, baidu, osf, s3), which are listed for their own fetchers. A response that turns out to
  be an HTML page (login wall) is discarded and reported.
"""
from __future__ import annotations

import bisect
import fnmatch
import hashlib
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote, urlparse

from data_engine.guard import (ComplianceError, assert_allowed_hf_repo, assert_dataset_not_excluded,  # noqa: F401
                               assert_entry_not_excluded, assert_hf_files_allowed, assert_hf_url_allowed,
                               assert_not_quarantined, hf_exception_for)
from data_engine.registry.ledger import assert_dataset_approved, assert_download_allowed, load_entries, load_ledger

RAW = Path("/home/prachh/work/mmbu/raw")
RAW_BUDGET_GB = 400
MIN_FREE_GB = 300
HUMAN_METHODS = {"synapse", "grand-challenge", "form", "manual", "email", "registration"}
TOOL_METHODS = {"aspera", "tcia", "tcia_manifest", "gdrive", "baidu", "osf", "s3"}
FETCHER_METHODS = {"osf", "s3", "gdrive", "tcia", "tcia_manifest", "kaggle", "aspera", "idc"}   # data_engine/fetchers.py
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


# Zip-based DATA formats: zip containers that must stay whole (spreadsheets, documents, numpy archives, ...).
ZIP_DATA_SUFFIXES = {".xlsx", ".xlsm", ".docx", ".pptx", ".odt", ".ods", ".npz", ".jar", ".apk", ".whl", ".epub"}
RAR_SIGNATURES = (b"Rar!\x1a\x07\x00", b"Rar!\x1a\x07\x01\x00")      # RAR 1.5-4.x and RAR 5.0 marker blocks


def is_rar(path: Path) -> bool:
    with open(path, "rb") as f:
        return f.read(8).startswith(RAR_SIGNATURES)


def extract_rar(archive: Path, dest: Path, exclude=(), include=None, counts: dict | None = None) -> None:
    """RAR 4/5 through libarchive (libarchive-c on the system libarchive.so; no unrar binary needed). As for zip/tar,
    excluded members are never written and '/'-rooted names are relativized. A first pass over the headers (non-solid
    member data is skipped, not decompressed) refuses the whole archive before anything is written if a member path
    contains '..' or a member is a link or device."""
    import libarchive

    def safe(name: str) -> Path:
        rel = Path(name.lstrip("/"))
        if ".." in rel.parts or not rel.parts:
            raise ComplianceError(f"unsafe path in {archive.name}: {name!r}")
        return rel
    with libarchive.file_reader(str(archive)) as arc:
        for e in arc:
            safe(e.pathname)
            if e.islnk or not (e.isdir or e.isreg):
                raise ComplianceError(f"unsupported member in {archive.name}: {e.pathname!r} (link or device)")
    listed = written = 0
    with libarchive.file_reader(str(archive)) as arc:
        for e in arc:
            listed += 0 if e.isdir else 1
            if not _wanted(e.pathname, e.isdir, exclude, include):
                continue
            written += 0 if e.isdir else 1
            out = dest / safe(e.pathname)
            if e.isdir:
                out.mkdir(parents=True, exist_ok=True)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "wb") as f:
                for block in e.get_blocks():
                    f.write(block)
    _count(counts, listed, written)


def _wanted(name: str, is_dir: bool, exclude, include) -> bool:
    """A member is written unless an exclude glob covers it; with an include set, only its listed FILE members are
    written (directory entries are skipped; the files' parent folders are created as they are extracted)."""
    if _excluded(name, exclude):
        return False
    return include is None or (not is_dir and name.lstrip("/") in include)


def _count(counts: dict | None, listed: int, written: int) -> None:
    if counts is not None:
        counts.update(members=listed, written=written)


def extract_zipfile(z: zipfile.ZipFile, label: str, dest: Path, exclude=(), include=None,
                    counts: dict | None = None) -> None:
    """The zip part of extract() on an open ZipFile (a file on disk, or a SplitReader over the parts of a split zip)."""
    members = []
    for m in z.infolist():                               # refuse traversal; '/'-rooted names are relativized by extractall
        rel = Path(m.filename.lstrip("/"))
        if ".." in rel.parts:
            raise ComplianceError(f"unsafe path in {label}: {m.filename}")
        if _wanted(m.filename, m.is_dir(), exclude, include):
            members.append(m)
    z.extractall(dest, members=members)
    _count(counts, sum(not m.is_dir() for m in z.infolist()), sum(not m.is_dir() for m in members))


def extract(archive: Path, dest: Path, exclude=(), include=None, counts: dict | None = None) -> bool:
    """Extract a zip/tar/rar (detected by content). Returns False if the file is not an archive, including zip-based
    data files (Office documents, .npz, ...), which are kept whole.
    `exclude`: fnmatch globs (a pattern also covers everything below it) for members never written to disk, e.g. an
    official test folder packed into the same archive as the training images (fetch_config.yaml: <group>.extract.exclude).
    `include`: a set of exact member names (a leading '/' is ignored); when given, ONLY these file members are written
    (fetch_config.yaml: <group>.extract.include_from), e.g. the key slices of training patients in zips that mix the
    folders of all splits. `counts` (a dict) receives the archive's file members and how many were written."""
    if archive.suffix.lower() in ZIP_DATA_SUFFIXES:
        return False
    if is_rar(archive):
        extract_rar(archive, dest, exclude, include, counts)
        return True
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            if "[Content_Types].xml" in z.namelist():         # an Office Open XML document, whatever its name
                return False
            extract_zipfile(z, archive.name, dest, exclude, include, counts)
        return True
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            listed = t.getmembers()
            keep = [m for m in listed if _wanted(m.name, m.isdir(), exclude, include)]
            t.extractall(dest, members=keep, filter="data")
            _count(counts, sum(not m.isdir() for m in listed), sum(not m.isdir() for m in keep))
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
    # --retry-connrefused: a refused connection is retried like the other transient errors (ftp.ebi.ac.uk refused about
    # one connection in three on 2026-12-07, so a crawl of 1,144 files stopped at its first refusal)
    cmd = ["curl", "-fSL", "--retry", "5", "--retry-delay", "10", "--retry-connrefused", "-C", "-", "-s", "-o", str(tmp),
           url]
    r = subprocess.run(cmd)
    if r.returncode == 60:                               # incomplete certificate chain on the server
        r = subprocess.run(cmd[:1] + ["--cacert", str(aia_bundle(urlparse(url).hostname))] + cmd[1:])
    # No user-agent retry: zenodo.org has answered this server with 403 'unusual traffic from your network' since
    # 2026-11-26, and switching the user agent to get past that block was removed on 2026-11-27 (coordinator). A
    # blocked host is fetched by a person from another network and ingested with --local.
    if r.returncode != 0:
        raise subprocess.CalledProcessError(r.returncode, cmd)
    tmp.rename(out)


def is_index_page(path: Path) -> bool:
    head = path.read_bytes()[:4096].lower()
    return b"index of" in head and b"<a href" in head


def crawl_index(url: str, dest: Path, max_bytes: float, fetch=None, exclude=()) -> list[Path]:
    """Download every file below a web directory listing ('Index of ...'), staying inside the listed path.

    `exclude`: fnmatch globs matched against the path relative to `url` and against the file name. A listing request is
    retried on network errors and 5xx answers (fetchers.retry_call; 6 tries, 5 s doubling to at most 60 s)."""
    import html as _html
    import urllib.request
    if fetch is None:
        from data_engine.fetchers import backoff_wait, retry_call
        wait = backoff_wait(base=5.0, cap=60.0)
        fetch = lambda u: retry_call(lambda: urllib.request.urlopen(u, timeout=60).read(), 6, wait).decode(  # noqa: E731
            "utf-8", "replace")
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
            assert_hf_url_allowed(nxt)                   # a link into a denylisted HF repository, or with '..' segments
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


def _append_log_line(dest: Path, line: dict) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with open(dest / "download_log.jsonl", "a") as f:
        f.write(json.dumps(line) + "\n")


def download_dataset(ds_id: str, raw_root: Path = RAW, ledger=None, entries=None, dry_run: bool = False,
                     keep_archives: bool = False, force_released: bool = False) -> dict:
    """Fetch every download ref of an entry into raw/<group>/ and log the run in raw/<group>/download_log.jsonl. For an
    approved entry a 'start' line (time, pid, refs) is appended before the first ref is fetched and an 'end' line (the
    returned log, with 'error' when an exception ends the run) when the run ends, so a run that fails or is killed is
    logged too: a killed run leaves its start line as the last line (compact.release_raw refuses after it). A refused
    run of an entry that is not approved writes nothing (no raw folder is created)."""
    from data_engine.adapters.core import RAW_RELEASED
    ledger = load_ledger() if ledger is None else ledger
    entries = load_entries() if entries is None else entries
    entry = entries[ds_id]
    assert_entry_not_excluded(entry)
    dest = raw_dir(entry, raw_root)
    log = {"dataset_id": ds_id, "group": dest.name, "files": [], "human_actions": [], "skipped": [], "flags": [], "deferred": []}
    if (dest / RAW_RELEASED).exists() and not force_released:     # compacted, verified and released: never refetch
        log["skipped"].append("raw released after compaction (data_engine/compact.py); use --force-released to refetch")
        return log
    refs = sorted(entry["source"].get("download", []), key=lambda r: float(r.get("size_gb") or 0))   # metadata first
    started = False
    if not dry_run:
        try:
            assert_dataset_approved(ds_id, ledger, entries)
        except ComplianceError:
            pass                                         # every fetching ref refuses below; nothing is logged up front
        else:
            _append_log_line(dest, {"dataset_id": ds_id, "group": dest.name, "event": "start",
                                    "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "pid": os.getpid(),
                                    "refs": [f"{r.get('method')}:{r.get('ref')}" for r in refs]})
            started = True
    try:
        for i, ref in enumerate(refs):
            try:
                _download_ref(ds_id, entry, ref, dest, raw_root, ledger, entries, dry_run, keep_archives, log)
            except BudgetError as e:                     # does not fit now: keep going with the other refs
                log["deferred"].append(f"{ref.get('ref')}: {e}")
            except ExtractStop as e:                     # a member list that matches nothing: stop, keep the archive
                log["deferred"] += [f"{r.get('ref')}: not attempted ({e})" for r in refs[i + 1:]]
                break
    except BaseException as e:                           # FetchError, ComplianceError, KeyboardInterrupt, ...
        log["error"] = f"{type(e).__name__}: {str(e)[:1000]}"
        raise
    finally:
        if not dry_run and (started or "error" not in log):
            _append_log_line(dest, {**log, "event": "end", "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    return log


def _extract_cfg(group: str) -> dict:
    from data_engine.fetchers import load_config
    return (load_config().get(group) or {}).get("extract") or {}


ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz", ".rar")


class ExtractStop(RuntimeError):
    """An archive none of whose members is on the group's include list (wrong member naming?): the archive is kept for
    review and the dataset's remaining refs are deferred, so a naming mismatch cannot pile up unextracted archives."""


def include_path(cfg: dict) -> Path | None:
    """The JSON member list of fetch_config <group>.extract.include_from (relative to data_engine/), or None."""
    rel = cfg.get("include_from")
    return Path(__file__).resolve().parent / rel if rel else None


def include_names(cfg: dict) -> frozenset[str] | None:
    """Exact member names to extract (a JSON list, or an object whose 'members' is that list), or None when the group
    extracts every member not excluded. A configured list that does not exist raises: never fall back to everything."""
    path = include_path(cfg)
    if path is None:
        return None
    data = json.loads(path.read_text())
    names = data["members"] if isinstance(data, dict) else data
    if not isinstance(names, list) or not all(isinstance(n, str) and n.strip("/") for n in names):
        raise ValueError(f"{path}: include list must be a list of member names")
    return frozenset(n.lstrip("/") for n in names)


def needs_human_resolved(note: str | None, cfg: dict) -> bool:
    """A download ref's needs_human note that fetch_config <group>.extract.resolves handles in code (e.g. archives
    without a top-level folder, extracted per archive with into_stem); login walls and forms are never resolvable."""
    return bool(note) and any(s and s in note for s in cfg.get("resolves") or ())


def extract_dest(dest: Path, archive_name: str, cfg: dict) -> Path:
    """Where an archive is extracted: the group dir, or <group>/<archive stem>/ with into_stem (per-video zips whose
    members all sit at the archive root would otherwise overwrite each other), or <group>/<into>/ with into (a fixed
    relative folder, e.g. a reference-only folder that no adapter path covers)."""
    if cfg.get("into"):
        rel = Path(str(cfg["into"]))
        if rel.is_absolute() or ".." in rel.parts or not rel.parts or cfg.get("into_stem"):
            raise ComplianceError(f"extract.into must be a relative folder below the group dir (not with into_stem): "
                                  f"{cfg['into']!r}")
        return dest / rel
    if not cfg.get("into_stem"):
        return dest
    stem = archive_name
    for suf in (".tar.gz", ".tgz", ".tar", ".zip", ".rar"):
        if stem.lower().endswith(suf):
            stem = stem[: -len(suf)]
            break
    return dest / stem


def _fetch_tiff_levels(target: str, ref: dict, out: Path, done_marker: Path, cfg: dict, raw_root: Path, log: dict,
                       head=None, levels=None) -> None:
    """fetch_config <group>.extract.tiff_levels {min_downsample, max_fraction, keep_description, workers}: an http ref
    of a tiled pyramid TIFF (e.g. a whole slide image) is read by HTTP range requests (fetchers.tiff_levels_fetch): its
    header, IFDs and the tiles of the pyramid levels downsampled at least min_downsample, written as <stem>.levels.tif +
    <stem>.levels.json next to where the whole file would have gone; the object is never downloaded whole. A partial
    read cannot be checked against the ref's md5, so the object's size (HEAD) must equal the ref's 'bytes' and an S3
    single-part ETag (no '-') must equal its md5; otherwise nothing is fetched and the ref is flagged for review."""
    from data_engine import fetchers
    h = (head or fetchers.http_head)(target)
    etag = h.get("etag") or ""
    md5_check = None if not (ref.get("md5") and etag and "-" not in etag) else etag.lower() == str(ref["md5"]).lower()
    bad = [f"object size {h['bytes']} != registered bytes {ref['bytes']}"] if ref.get("bytes") and \
        h["bytes"] != int(ref["bytes"]) else []
    bad += ["single-part ETag differs from the registered md5"] if md5_check is False else []
    if bad:
        log["flags"].append(f"{out.name}: {'; '.join(bad)} (levels not fetched; review)")
        return
    frac = float(cfg.get("max_fraction", 0.2))
    check_budget(frac * h["bytes"] / 1e9, raw_root)                       # upper bound: tiff_levels_fetch refuses more
    lv = out.with_name(f"{out.stem}.levels.tif")
    (levels or fetchers.tiff_levels_fetch)(target, h["bytes"], lv, float(cfg["min_downsample"]), etag=h.get("etag"),
                                           max_fraction=frac, keep_description=bool(cfg.get("keep_description")),
                                           workers=int(cfg.get("workers") or 1))
    meta = json.loads(lv.with_name(f"{out.stem}.levels.json").read_text())
    rec = {"ref": target, "method": "tiff_levels", "file": lv.name, "bytes": lv.stat().st_size, "object_bytes": h["bytes"],
           "etag": h.get("etag"), "etag_equals_md5": md5_check, "fetched_bytes": meta.get("fetched_bytes"),
           "levels_downsample": [lv_["downsample"][0] for lv_ in meta.get("levels", [])],
           "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    done_marker.parent.mkdir(parents=True, exist_ok=True)
    done_marker.write_text(json.dumps(rec))
    log["files"].append(rec)


def _fetch_file_list(ds_id, ref, target, dest, raw_root, ledger, entries, dry_run, log, fetch=None, workers=4) -> None:
    """A record without an archive (e.g. Mendeley Data): fetches exactly the files of data_engine/fetch_lists/<file_list>,
    the list written from the public record before the stamp: {"files": [{"path", "bytes", "sha256", "url"}, ...]}.
    Every URL must lie below the stamped ref and passes the ledger gate itself; a path must be a plain relative path that
    no fetch_config extract.exclude pattern matches; bytes and sha256 must match (one retry, then flagged and removed).
    Files already there with the right size and sum are kept, so a second run goes on where the first one stopped."""
    name = str(ref["file_list"])
    if Path(name).name != name or not target.startswith("https://") or not target.endswith("/"):
        raise ComplianceError(f"{target}: file_list needs a plain file name and an https ref that ends with '/'")
    text = (Path(__file__).resolve().parent / "fetch_lists" / name).read_text()
    files, exclude = json.loads(text)["files"], _extract_cfg(dest.name).get("exclude") or ()
    seen = set()
    for f in files:                                      # the whole list is checked before the first request
        rel, parts = str(f["path"]), Path(str(f["path"])).parts
        if not rel or Path(rel).is_absolute() or ".." in parts or "\\" in rel or rel in seen or parts[0] == "_downloads":
            raise ComplianceError(f"{target}: file_list {name}: unsafe or repeated path {rel!r}")
        if not str(f["url"]).startswith(target) or ".." in str(f["url"]):
            raise ComplianceError(f"{target}: file_list {name}: {f['url']} is not below the approved ref")
        if _excluded(rel, exclude):
            raise ComplianceError(f"{target}: file_list {name}: {rel} matches extract.exclude")
        assert_download_allowed(ds_id, f["url"], ledger, entries)
        seen.add(rel)
    total = sum(int(f["bytes"]) for f in files)
    if dry_run:
        log["files"].append({"ref": target, "file_list": name, "files": len(files), "bytes": total, "dry_run": True})
        return
    check_budget(total / 1e9, raw_root)
    fetch = fetch or fetch_http

    def one(f) -> str | None:
        out = dest / f["path"]
        for _ in range(2):
            if out.exists() and out.stat().st_size == int(f["bytes"]) and _hash(out, "sha256") == f["sha256"]:
                return None
            out.unlink(missing_ok=True)
            try:
                fetch(f["url"], out)
            except subprocess.CalledProcessError as e:
                err = f"curl exit {e.returncode}"
                continue
            err = "bytes or sha256 differ from the list"
        if out.exists() and out.stat().st_size == int(f["bytes"]) and _hash(out, "sha256") == f["sha256"]:
            return None
        out.unlink(missing_ok=True)
        return f"{f['path']}: {err}"

    with ThreadPoolExecutor(workers) as ex:
        bad = [m for m in ex.map(one, files) if m]
    log["files"].append({"ref": target, "file_list": name, "list_sha256": hashlib.sha256(text.encode()).hexdigest(),
                         "files": len(files) - len(bad), "bytes": total, "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    if bad:
        log["flags"].append(f"{target}: {len(bad)} of {len(files)} listed files failed, e.g. {bad[:3]}")


def _download_ref(ds_id, entry, ref, dest, raw_root, ledger, entries, dry_run, keep_archives, log) -> None:
    if True:
        method, target = str(ref.get("method", "http")).lower(), str(ref.get("ref", ""))
        if method == "tcia" and urlparse(target).netloc.lower() == "faspex.cancerimagingarchive.net":
            method = "aspera"                          # early entries label TCIA's Faspex public links 'tcia' (approved as
            #                                            "public IBM Aspera faspex package, needs the Aspera client")
        resolved = method not in HUMAN_METHODS and needs_human_resolved(ref.get("needs_human"), _extract_cfg(dest.name))
        if method in HUMAN_METHODS or (ref.get("needs_human") and not resolved):
            log["human_actions"].append(f"{method}: {target} ({ref.get('needs_human') or entry['license'].get('needs_human') or 'login/gate'})")
            return
        reason = _skip_reason(ref)
        if reason:
            log["skipped"].append(f"{reason}: {target}")
            return
        if method == "hf":
            assert_allowed_hf_repo(target, purpose="train", entry=entry)
            assert_download_allowed(ds_id, f"https://huggingface.co/datasets/{target}", ledger, entries, repo_page=True)
            from data_engine.fetchers import load_config
            hcfg = (load_config().get(dest.name) or {}).get("hf") or {}
            if hf_exception_for(target) is not None and (hcfg.get("tar_stream") or hcfg.get("range_members")
                                                         or ref.get("parts")):
                raise ComplianceError(f"{target} is bound by an excluded_dataset_exceptions record: it is fetched only as "
                                      "the record's exact files (hf snapshot through fetch_config allow_from), never "
                                      "through tar_stream, range_members or parts")
            if hcfg.get("tar_stream"):                   # a split tar read through once; listed members only
                _hf_tar_stream(target, ref, dest, raw_root, hcfg["tar_stream"], dry_run, log)
                return
            if ref.get("parts"):
                raise ComplianceError(f"{target}: an hf ref with parts is read only through fetch_config "
                                      f"{dest.name}.hf.tar_stream (never as a snapshot)")
            if hcfg.get("range_members"):                # one zip of the repo, read member by member (never whole)
                _hf_range_members(target, ref, dest, raw_root, hcfg, dry_run, log)
                return
            from data_engine.registry.validate import only_files_of
            only, problems = only_files_of(ref)          # the exact files this ref may ever fetch (registry only_files)
            if problems:
                raise ComplianceError(f"{target}: only_files: {problems[0]}")
            if only is not None and not hcfg.get("allow_from"):
                raise ComplianceError(f"{target}: an hf ref with only_files is fetched only through fetch_config "
                                      f"{dest.name}.hf.allow_from (never as a whole snapshot)")
            allow = None
            if hcfg.get("allow_from"):                   # only the listed repo paths are ever requested
                allow = hf_allow_patterns(dest, hcfg)
                if allow is None:
                    log["deferred"].append(f"{target}: hf.allow_from {hcfg['allow_from']} is not built yet (this repo "
                                           "is fetched only through that list)")
                    return
            if only is not None and sorted(allow) != sorted(only):
                raise ComplianceError(f"{target}: the allow patterns of fetch_config {dest.name}.hf ({len(allow)}) are "
                                      f"not exactly the ref's only_files ({len(only)}); nothing is requested")
            # an exception-bound repository: only its record's entry, its exact files, its pinned revision (no-op else)
            assert_hf_files_allowed(target, allow, ref.get("revision"), entry)
            if dry_run:
                log["files"].append({"ref": target, "dry_run": True, **({"allow_patterns": len(allow)} if allow else {})})
                return
            from huggingface_hub import snapshot_download
            check_budget(float(ref.get("size_gb") or 1.0), raw_root)
            kw = {} if allow is None else {"allow_patterns": allow, "max_workers": int(hcfg.get("workers") or 4)}
            path = snapshot_download(target, repo_type="dataset", local_dir=dest / "_hf" / target.replace("/", "__"),
                                     revision=ref.get("revision"), **kw)
            rec = {"ref": target, "path": str(path), "method": "hf"}
            if allow is not None:
                got = [p for p in Path(path).rglob("*") if p.is_file() and ".cache" not in p.relative_to(path).parts]
                rec.update(revision=ref.get("revision"), allow_from=hcfg["allow_from"], allow_patterns=len(allow),
                           files_on_disk=len(got), bytes_on_disk=sum(p.stat().st_size for p in got),
                           time=time.strftime("%Y-%m-%dT%H:%M:%S"))
                if only is not None:
                    on_disk = sorted(p.relative_to(path).as_posix() for p in got)
                    rec["only_files_match"] = on_disk == sorted(only)
                    if not rec["only_files_match"]:
                        log["flags"].append(f"{target}: the files on disk are not exactly the ref's only_files "
                                            f"({len(on_disk)} vs {len(only)}); review before any read")
            log["files"].append(rec)
            return
        if method == "kaggle":                         # needs the team's API token; competitions need rules acceptance
            from data_engine.fetchers import kaggle_token, load_config
            competition = target.startswith("competitions/")
            kcfg = (load_config().get(dest.name) or {}).get("kaggle") or {}
            # a competition is fetched only file by file through fetch_config <group>.kaggle.competition_files, after a
            # human accepted its rules with the team account (fetchers.kaggle_competition_fetch); never as one archive
            if not kaggle_token() or (competition and not kcfg.get("competition_files")):
                log["human_actions"].append(f"kaggle: {target} (competition rules or API token needed)")
                return
            page = (f"https://www.kaggle.com/competitions/{target.split('/', 1)[1]}" if competition
                    else f"https://www.kaggle.com/datasets/{target}")
            assert_download_allowed(ds_id, page, ledger, entries)
        if method == "aspera":                         # only TCIA's Faspex public links, and only with aspera-cli installed
            from data_engine.fetchers import ASCLI, SERVICE_HOSTS
            if urlparse(target).netloc.lower() not in SERVICE_HOSTS["aspera"] or not Path(ASCLI).exists():
                log["skipped"].append(f"needs aspera client (not automated for this host): {target}")
                return
        if method in FETCHER_METHODS:
            assert_dataset_approved(ds_id, ledger, entries)
            if dry_run:
                log["files"].append({"ref": target, "method": method, "dry_run": True})
                return
            from data_engine.fetchers import run_fetcher
            size_gb = float(ref.get("size_gb") or entry.get("size_gb") or 1.0)
            budget = lambda gb: check_budget(gb, raw_root)                       # noqa: E731
            # TCIA and Kaggle competition files check only the bytes still missing (after listing), so resumes fit
            if method not in ("tcia", "tcia_manifest") and not (method == "kaggle" and target.startswith("competitions/")):
                budget(size_gb)
            log["files"].append(run_fetcher(method, target, dest.name, dest / "_fetch" / method, size_gb, budget))
            return
        if method in TOOL_METHODS:
            log["skipped"].append(f"needs {method} client (not automated): {target}")
            return
        if method not in ("http", "https", "wget", "curl"):
            log["skipped"].append(f"unsupported method {method}: {target}")
            return
        if "manual_reviewed" in _extract_cfg(dest.name):
            # a manual-drop group: a person places its files in _downloads/; only --local may list and extract them
            # (after review), so a dropped archive is never extracted unreviewed or deleted here
            log["human_actions"].append(f"{method}: {target} (manual-drop group: download it by hand into "
                                        f"{dest / '_downloads'} and run `data_engine.download --local {ds_id}`)")
            return
        assert_download_allowed(ds_id, target, ledger, entries)   # includes guard.assert_hf_url_allowed (this entry)
        if ref.get("file_list"):                         # a record of single files: exactly the list of the stamped entry
            _fetch_file_list(ds_id, ref, target, dest, raw_root, ledger, entries, dry_run, log)
            return
        out = dest / "_downloads" / _filename(ref)
        if dry_run:
            log["files"].append({"ref": target, "out": str(out), "dry_run": True})
            return
        done_marker = out.with_name(out.name + ".done")
        if done_marker.exists():
            log["files"].append(json.loads(done_marker.read_text()))
            return
        xcfg = _extract_cfg(dest.name)
        if xcfg.get("tiff_levels") and out.name.lower().endswith((".tif", ".tiff")):
            _fetch_tiff_levels(target, ref, out, done_marker, xcfg["tiff_levels"], raw_root, log)
            return
        inc = include_path(xcfg)
        if inc is not None and not inc.exists() and out.name.lower().endswith(ARCHIVE_SUFFIXES):
            log["deferred"].append(f"{target}: extract.include_from {xcfg['include_from']} is not built yet "
                                   "(this group's archives are extracted only by that member list)")
            return
        if out.name in ((xcfg.get("spanned") or {}).get("parts") or []):
            _spanned_members(ds_id, entry, dest, raw_root, ledger, entries, xcfg, log, target)
            return
        if inc is not None and xcfg.get("range_members") and out.name.lower().endswith(".zip"):
            # <group>.extract.range_members: only this zip's include_from members are requested, by HTTP range requests
            # (fetchers.remote_zip_members); the archive and its other members (e.g. official test videos) are never
            # downloaded. extract.max_gb_per_run bounds one run's new bytes; the remaining members are deferred.
            # extract.zip_password: members with traditional PKWARE encryption (ZipCrypto) are decrypted while they
            # stream (fetchers.zipcrypto_opener), with a password the dataset's publisher prints on its record page.
            # extract.range_attempts (with range_backoff_max): for a host that refuses connections for minutes at a time
            # (ftp.ebi.ac.uk, 2026-12-03), every range request and the size request are tried that many times, waiting
            # 15 s, 30 s, 60 s, ... (at most range_backoff_max s) between tries (fetchers.backoff_wait).
            from data_engine.fetchers import (_http_size, _pinned_range, _throttled_budget, backoff_wait,
                                              remote_zip_members, retry_call, zipcrypto_opener)
            left = float(xcfg.get("max_gb_per_run") or 1e6) * 1e9 - log.setdefault("range_bytes", 0)
            retry = {}
            if xcfg.get("range_attempts"):
                n, wait = int(xcfg["range_attempts"]), backoff_wait(cap=float(xcfg.get("range_backoff_max") or 300))
                retry = {"fetch": _pinned_range(target, attempts=n, wait=wait),
                         "size": retry_call(lambda: _http_size(target), n, wait)}
            rec = remote_zip_members(target, include_names(xcfg), extract_dest(dest, out.name, xcfg),
                                     out.with_name(out.name + ".members.json"),
                                     _throttled_budget(lambda gb: check_budget(gb, raw_root)),
                                     max_bytes=left, workers=int(xcfg.get("range_workers") or 2), **retry,
                                     **({"prime_bytes": int(xcfg["range_prime_bytes"])}
                                        if xcfg.get("range_prime_bytes") else {}),
                                     **({"opener": zipcrypto_opener(str(xcfg["zip_password"]))}
                                        if xcfg.get("zip_password") else {}))
            log["range_bytes"] += rec["bytes"]
            if not rec["selected"]:
                log["flags"].append(f"{out.name}: none of its members is on {xcfg['include_from']}")
                raise ExtractStop(f"{out.name} matched no listed member")
            log["files"].append(rec)
            if rec["deferred"]:
                raise BudgetError(f"{rec['deferred']} listed member(s) left for the next run (extract.max_gb_per_run)")
            done_marker.parent.mkdir(parents=True, exist_ok=True)
            done_marker.write_text(json.dumps(rec))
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
        # list not built yet (a file whose name did not look like an archive): an archive found by content extracts nothing
        include, counts = (None if inc is None else include_names(xcfg) if inc.exists() else frozenset()), {}
        if extract(out, extract_dest(dest, out.name, xcfg), xcfg.get("exclude") or (), include, counts):
            rec["extracted"] = True
            if include is not None:
                rec.update(include_from=xcfg["include_from"], members=counts.get("members"), written=counts.get("written"))
                if counts.get("members") and not counts.get("written"):
                    log["flags"].append(f"{out.name}: none of its {counts['members']} members is on "
                                        f"{xcfg['include_from']}; archive kept for review")
                    raise ExtractStop(f"{out.name} matched no listed member")
            if not keep_archives:
                out.unlink()
                rec["archive_deleted"] = True
        done_marker.parent.mkdir(parents=True, exist_ok=True)
        done_marker.write_text(json.dumps(rec))
        log["files"].append(rec)


def names_sha256(names) -> str:
    """sha256 of the sorted member names joined by newlines: the 'sha256_of_names' a fetch_lists builder records."""
    return hashlib.sha256("\n".join(sorted(str(n).lstrip("/") for n in names)).encode()).hexdigest()


def _hf_range_members(target, ref, dest, raw_root, hcfg, dry_run, log) -> None:
    """fetch_config <group>.hf {range_members: true, range_file, include_from}: only the include_from members of the
    repository file range_file (a zip; the hf ref's own filename) are requested, by HTTP range requests on Hugging Face's
    storage (fetchers.hf_file_source -> fetchers.remote_zip_members); the zip itself and its other members (e.g. official
    validation videos) are never downloaded. Nothing is fetched unless the file's size and LFS sha256 from the resolve
    answer equal the ref's bytes and sha256, and no listed member matches the group's extract.exclude.
    The <range_file>.done marker is keyed to the member list (names_sha256, equal to the list's own sha256_of_names, which
    must match its members): it ends a run only for the list it was written for. When the list changed since (or a
    marker without the key does not match the members fetched under it, <range_file>.members.json), the run is flagged
    and fetches the listed members not fetched yet; members no longer listed stay on disk and are counted in the flag."""
    from data_engine.fetchers import _throttled_budget, hf_file_source, remote_zip_members
    name = str(hcfg.get("range_file") or "")
    if not name or name != ref.get("filename") or not ref.get("revision"):
        raise ComplianceError(f"{target}: hf.range_file {name!r} must be the ref's filename at a pinned revision")
    inc = include_path(hcfg)
    if inc is None or not inc.exists():
        log["deferred"].append(f"{target}: hf.include_from {hcfg.get('include_from')} is not built yet (this repo's "
                               f"{name} is read only through that member list)")
        return
    want = include_names(hcfg)
    names_sha = names_sha256(want)
    data = json.loads(inc.read_text())
    declared = data.get("sha256_of_names") if isinstance(data, dict) else None
    if declared and declared != names_sha:
        raise ValueError(f"{inc.name}: sha256_of_names {declared} does not match its members ({names_sha}); rebuild the "
                         "list with its fetch_lists builder")
    exclude = _extract_cfg(dest.name).get("exclude") or ()      # read once: fetch_config.yaml is parsed on every call
    hit = sorted(n for n in want if _excluded(n, exclude))
    if hit:
        raise ComplianceError(f"{inc.name}: {len(hit)} listed members match {dest.name}.extract.exclude, e.g. {hit[:3]}")
    out = dest / "_downloads" / name
    if dry_run:
        log["files"].append({"ref": target, "range_file": name, "members_listed": len(want), "names_sha256": names_sha,
                             "dry_run": True})
        return
    done_marker = out.with_name(out.name + ".done")
    state = out.with_name(out.name + ".members.json")
    if done_marker.exists():
        prev = json.loads(done_marker.read_text())
        fetched = json.loads(state.read_text()) if state.exists() else {}
        seen = prev.get("names_sha256")
        if seen is None and fetched:                     # a marker written before the key existed (2026-11-28): the
            seen = names_sha256(fetched)                 # members fetched under it stand in for its list
        if seen == names_sha:
            log["files"].append(prev)
            return
        gone = len({n.lstrip("/") for n in fetched} - want)
        log["flags"].append(f"{name}: member list {hcfg['include_from']} changed since {done_marker.name} was written "
                            f"(sha256 of names {seen or 'unknown'} -> {names_sha}); fetching the listed members not "
                            f"fetched yet; {gone} member(s) fetched earlier are no longer listed and stay on disk (review)")
    fetch, size, meta = hf_file_source(target, name, str(ref["revision"]))
    bad = [f"size {size} != registered bytes {ref['bytes']}"] if ref.get("bytes") and size != int(ref["bytes"]) else []
    bad += [f"sha256 {meta.get('sha256')} != registered"] if ref.get("sha256") and meta.get("sha256") != ref["sha256"] else []
    if bad:
        log["flags"].append(f"{target}/{name}: {'; '.join(bad)} (nothing fetched; review)")
        return
    left = float(hcfg.get("max_gb_per_run") or 1e6) * 1e9 - log.setdefault("range_bytes", 0)
    rec = remote_zip_members(meta["url"], want, dest, state,
                             _throttled_budget(lambda gb: check_budget(gb, raw_root)), max_bytes=left,
                             fetch=fetch, size=size, workers=int(hcfg.get("range_workers") or 2))
    log["range_bytes"] += rec["bytes"]
    rec.update(method="hf_range_members", revision=ref["revision"], sha256=meta.get("sha256"), archive_bytes=size,
               include_from=hcfg["include_from"], names_sha256=names_sha, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    if not rec["selected"]:
        log["flags"].append(f"{name}: none of its members is on {hcfg['include_from']}")
        raise ExtractStop(f"{name} matched no listed member")
    log["files"].append(rec)
    if rec["deferred"]:
        raise BudgetError(f"{rec['deferred']} listed member(s) left for the next run (hf.max_gb_per_run)")
    done_marker.parent.mkdir(parents=True, exist_ok=True)
    done_marker.write_text(json.dumps(rec))


def group_file(dest: Path, rel: str | None) -> Path | None:
    """A file named relative to the group dir (raw/<group>/) by fetch_config, e.g. a list kept outside git."""
    if not rel:
        return None
    p = Path(str(rel))
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise ComplianceError(f"fetch_config path must be a file below the group dir: {rel!r}")
    return dest / p


def load_keep_list(path: Path) -> tuple[frozenset[str], str]:
    """(member names, names_sha256) of a keep list {"members": [...], "sha256_of_names": ...}; the declared digest must
    match the members (a list edited by hand without its builder is refused)."""
    data = json.loads(path.read_text())
    names = data.get("members") if isinstance(data, dict) else None
    if not isinstance(names, list) or not names or not all(isinstance(n, str) and n.strip("/") for n in names):
        raise ValueError(f"{path}: a keep list needs a non-empty 'members' list of names")
    digest = names_sha256(names)
    if data.get("sha256_of_names") != digest:
        raise ValueError(f"{path}: sha256_of_names {data.get('sha256_of_names')} does not match its members ({digest}); "
                         "rebuild it with the group's fetch_lists builder")
    return frozenset(n.lstrip("/") for n in names), digest


def _hf_tar_stream(target, ref, dest, raw_root, scfg, dry_run, log) -> None:
    """fetch_config <group>.hf.tar_stream: the hf ref's `parts` (filename, bytes, git_oid, in order) are the pieces of ONE
    plain tar ('cat <name>.tar.* | tar -x'), e.g. a gated repository whose archive mixes the official training and test
    items. Nothing is downloaded whole and no snapshot is taken:
    1. each part's resolve answer (fetchers.hf_file_source with HF_TOKEN, which goes to huggingface.co only) must give
       the registered size, and its LFS sha256 the registered git blob id (fetchers.lfs_blob_oid), before any byte;
    2. index_member (e.g. metadata.json) is read by range requests (fetchers.tar_locate_member: the first member with
       data, past leading zero-size entries such as './', or the archive's last index_tail_mb) into <group>/_index/,
       where it stays until the raw release; the run then stops until keep_from exists: a person reviews
       the index and the group's fetch_lists builder writes the list;
    3. keep_from (JSON {"members": [...], "sha256_of_names": ...} below the group dir, kept outside git): the archive is
       read through once (fetchers.tar_stream_members) and only the listed members are written; every part's streamed
       bytes must give its git blob id again, or the members written from it are deleted and the run fails. A listed
       member that matches extract.exclude, or one never met in the archive, stops the run. The done marker
       (_downloads/tar_stream.done) is keyed to the list (names_sha256)."""
    from data_engine.fetchers import (FetchError, concat_fetch, hf_file_source, hf_token, lfs_blob_oid,
                                      tar_locate_member, tar_stream_members)
    parts, rev = list(ref.get("parts") or []), str(ref.get("revision") or "")
    oid_ok = re.compile(r"[0-9a-f]{40}")
    if not parts or not oid_ok.fullmatch(rev) or any(
            not p.get("filename") or not int(p.get("bytes") or 0) or not oid_ok.fullmatch(str(p.get("git_oid") or ""))
            for p in parts):
        raise ComplianceError(f"{target}: hf.tar_stream needs the ref's parts (filename, bytes, git_oid) at a 40-hex "
                              "revision")
    index_name = str(scfg.get("index_member") or "")
    index_out = dest / "_index" / index_name if index_name else None
    keep_path = group_file(dest, scfg.get("keep_from"))
    if keep_path is None:
        raise ComplianceError(f"{dest.name}.hf.tar_stream needs keep_from (the archive is never extracted whole)")
    keep = names_sha = None
    if keep_path.exists():
        keep, names_sha = load_keep_list(keep_path)
        exclude = _extract_cfg(dest.name).get("exclude") or ()  # read once, not per member (2026-12-14: 113,386
        hit = sorted(n for n in keep if _excluded(n, exclude))  # names x 0.18 s per parse would take about 5.7 hours)
        if hit:
            raise ComplianceError(f"{keep_path.name}: {len(hit)} listed members match {dest.name}.extract.exclude, "
                                  f"e.g. {hit[:3]}")
    done = dest / "_downloads" / "tar_stream.done"
    if dry_run:
        log["files"].append({"ref": target, "tar_stream_parts": len(parts), "archive_bytes": sum(int(p["bytes"])
                             for p in parts), "index_on_disk": bool(index_out and index_out.exists()),
                             "members_listed": len(keep) if keep is not None else None, "dry_run": True})
        return
    if keep is not None and done.exists() and json.loads(done.read_text()).get("names_sha256") == names_sha:
        log["files"].append(json.loads(done.read_text()))
        return
    token = hf_token()
    if not token:
        log["human_actions"].append(f"{target}: HF_TOKEN is not set (gated repository: its gate is accepted on the team "
                                    "account by the user, and the token is set explicitly)")
        return
    sources = []
    for p in parts:
        fetch, size, meta = hf_file_source(target, str(p["filename"]), rev, token=token)
        bad = [f"size {size} != {p['bytes']}"] if size != int(p["bytes"]) else []
        if meta.get("sha256") and lfs_blob_oid(meta["sha256"], size) != p["git_oid"]:
            bad.append(f"LFS sha256 {meta['sha256']} does not give git blob {p['git_oid']}")
        if bad:
            log["flags"].append(f"{target}/{p['filename']}: {'; '.join(bad)} (nothing read; review)")
            return
        sources.append((fetch, size))
    if index_out is not None and not index_out.exists():
        fetch, total = concat_fetch(sources)
        found = tar_locate_member(fetch, total, index_name,
                                  tail_bytes=int(float(scfg.get("index_tail_mb") or 2048) * (1 << 20)))
        if found is None:
            log["flags"].append(f"{target}: {index_name} is neither the archive's first member with data (past zero-size "
                                f"entries) nor within its last {scfg.get('index_tail_mb') or 2048} MB (review: an "
                                "index-only streaming pass is needed)")
            raise ExtractStop(f"{index_name} not found by range requests")
        off, size = found
        data = fetch(off, off + size - 1) if size else b""
        index_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = index_out.with_name(f".{index_out.name}.part")
        tmp.write_bytes(data)
        os.replace(tmp, index_out)
        log["files"].append({"ref": target, "revision": rev, "index_member": index_name, "offset": off, "bytes": size,
                             "sha256": hashlib.sha256(data).hexdigest(), "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    if keep is None:
        log["deferred"].append(f"{target}: hf.tar_stream.keep_from {scfg.get('keep_from')} is not built yet (a person "
                               f"reviews {index_name or 'the index'}, then the group's fetch_lists builder writes it)")
        return
    check_budget(len(keep) * float(scfg.get("est_kb_per_member") or 100) / 1e6, raw_root)

    def on_part(i: int, sha: str) -> None:
        if lfs_blob_oid(sha, int(parts[i]["bytes"])) != parts[i]["git_oid"]:
            raise FetchError(f"{parts[i]['filename']}: streamed sha256 {sha} does not give git blob {parts[i]['git_oid']}")
    rec = tar_stream_members(sources, keep, dest, block=int(float(scfg.get("block_mb") or 32) * (1 << 20)),
                             ahead=int(scfg.get("ahead") or 2), on_part=on_part)
    rec.update(method="hf_tar_stream", ref=target, revision=rev, keep_from=str(scfg.get("keep_from")),
               names_sha256=names_sha, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    if rec["missing"]:
        log["flags"].append(f"{target}: {rec['missing']} listed members never met in the archive, e.g. "
                            f"{rec['missing_examples'][:3]} (no done marker; review)")
        raise ExtractStop("listed members missing from the archive")
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(rec))
    log["files"].append(rec)


def _spanned_members(ds_id, entry, dest, raw_root, ledger, entries, xcfg, log, target) -> None:
    """fetch_config <group>.extract.spanned {parts: [part file names in disk order]} with an include_from list
    {"inner": {stored inner zip: [members]}}: the parts form one spanned/split zip whose inner zips are STORED, and only
    the listed members are requested, by HTTP range requests across the parts (fetchers.spanned_inner_members). No part
    is downloaded whole. The first part ref of a run does the work; the others are logged as covered by it."""
    marker = dest / "_downloads" / "spanned.done"
    if marker.exists():
        log["files"].append({"ref": target, "spanned_part": True, "covered_by": str(marker.name)})
        return
    by_name = {_filename(r): r for r in entry["source"].get("download", [])}
    urls = [str(by_name[n]["ref"]) for n in xcfg["spanned"]["parts"]]
    for u in urls:                                       # every part of the archive passes the ledger gate
        assert_download_allowed(ds_id, u, ledger, entries)
    from data_engine.fetchers import spanned_inner_members
    inner = json.loads(include_path(xcfg).read_text())["inner"]
    rec = spanned_inner_members(urls, inner, dest, dest / "_downloads", lambda gb: check_budget(gb, raw_root),
                                workers=int(xcfg.get("range_workers") or 2),
                                min_interval=float(xcfg.get("min_request_interval") or 0),
                                readahead=int(float(xcfg.get("readahead_mb") or 0.0625) * (1 << 20)))
    rec["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(rec))
    log["files"].append(rec)


HF_ID_FORBIDDEN = re.compile(r"[*?\[\]{}/\\\s]")


def hf_allow_patterns(dest: Path, cfg: dict) -> list[str] | None:
    """fetch_config <group>.hf {allow_from, allow_templates, allow_patterns}: the repo paths an hf snapshot may fetch.
    allow_from is a JSON file relative to the group's raw dir (raw/<group>/), {"ids": [...]} or a plain list, e.g. the
    patients of the official training and validation lists written by the group's adapter module; every id is put into
    every allow_templates pattern ('{id}'), and allow_patterns are added as given. Returns None while the list does not
    exist (the ref is then deferred and nothing is fetched). A list without ids, an id with glob, path or space
    characters, or a template without '{id}' raises: a snapshot never falls back to the whole repository."""
    rel = Path(str(cfg["allow_from"]))
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise ComplianceError(f"hf.allow_from must be a file below the group dir: {cfg['allow_from']!r}")
    path = dest / rel
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    ids = data.get("ids") if isinstance(data, dict) else data
    templates = list(cfg.get("allow_templates") or [])
    if not isinstance(ids, list) or not ids or not templates or any("{id}" not in t for t in templates):
        raise ValueError(f"{path}: hf.allow_from needs a non-empty 'ids' list and allow_templates containing '{{id}}'")
    bad = [i for i in ids if not isinstance(i, str) or not i or HF_ID_FORBIDDEN.search(i)]
    if bad:
        raise ValueError(f"{path}: ids with glob, path or space characters: {bad[:5]}")
    return sorted(set(cfg.get("allow_patterns") or []) | {t.replace("{id}", i) for i in ids for t in templates})


# ---- manual drops: --local ---------------------------------------------------------------------------------------------
MANUAL_GUIDE = "docs/manual_downloads_2026-11-26.md"
BOOKKEEPING_SUFFIXES = (".done", ".part", ".members.txt", ".members.json", ".lock", ".metadata",
                        ".crdownload")          # the downloaders' own files and a browser download still in progress
MANUAL_INDEX = ".manual_index.json"      # sha256 per file (keyed by size + mtime), so a rerun does not hash big drops again
UNSUPPORTED_ARCHIVES = (".7z", ".zipx", ".001", ".z01")


def manual_files(drop: Path) -> list[str]:
    """Relative posix paths of the files below raw/<group>/_downloads/ (recursive, sorted), without the downloaders' own
    bookkeeping: *.done markers, *.part, *.members.txt/json, and hidden files and folders (.cache/, the hash index)."""
    out = []
    if not drop.is_dir():
        return out
    for dirpath, dirnames, filenames in os.walk(drop):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        out += [Path(dirpath, fn).relative_to(drop).as_posix() for fn in sorted(filenames)
                if not fn.startswith(".") and not fn.endswith(BOOKKEEPING_SUFFIXES)]
    return out


def archive_kind(path: Path, stream_ok: bool = False) -> str | None:
    """'zip' | 'tar' | 'rar' for an archive that extract() unpacks (detected by content), else None. Zip-based data files
    (Office documents, .npz, ...) are not archives. With stream_ok (fetch_config <group>.extract.truncated_zip), a file
    that starts with a zip local header but has no central directory is 'zipstream' (zipstream_walk)."""
    if path.suffix.lower() in ZIP_DATA_SUFFIXES:
        return None
    if is_rar(path):
        return "rar"
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            return None if "[Content_Types].xml" in z.namelist() else "zip"
    if tarfile.is_tarfile(path):
        return "tar"
    return "zipstream" if stream_ok and is_zip_stream(path) else None


# ---- truncated streamed zips (fetch_config <group>.extract.truncated_zip) ----------------------------------------------
ZIP_LOCAL_HEADER, ZIP_CENTRAL_HEADER, ZIP_DATA_DESCRIPTOR = b"PK\x03\x04", b"PK\x01\x02", b"PK\x07\x08"


def is_zip_stream(path: Path) -> bool:
    """A file that starts with a zip local file header but has no central directory, so zipfile cannot open it: a
    streamed zip (e.g. OSF's on-the-fly 'Download as zip', which writes data descriptors) whose download stopped early."""
    with open(path, "rb") as f:
        head = f.read(4)
    return head == ZIP_LOCAL_HEADER and not zipfile.is_zipfile(path)


def zipstream_walk(path: Path, dest: Path | None = None, wanted=None, chunk: int = 1 << 20) -> dict:
    """Walk a zip by its local file headers in archive order (no central directory needed). Every member is read through
    (stored, or deflated: the deflate stream marks its own end) and its CRC-32 and sizes are checked against its local
    header or data descriptor. A member that the end of the file cuts ends the walk; it is reported and never written.
    Returns {"members": [(name, bytes, is_dir), ...] of the complete members, "cut": {"name", "offset"} | None, "end":
    "central directory" | "end of file" | "cut"}. Raises ComplianceError on a '..' or empty member path, an encrypted or
    unsupported member (method other than stored / deflate, or a stored member with a data descriptor), bytes that are
    neither a local header nor the central directory where a member should start, or a CRC / size mismatch.
    With dest and wanted(name, is_dir) -> bool, the wanted complete members are written below dest: each file is written
    to a temporary '<dest>/.zipstream.<pid>.part' and moved into place only after its CRC-32 and sizes check out (a cut
    or failing member leaves nothing behind, not even its folder). Callers run a listing walk first (no dest), so a
    corrupt archive is refused before anything is written."""
    members, cut, end = [], None, None
    with open(path, "rb") as f:
        pos = 0
        while True:
            f.seek(pos)
            sig = f.read(4)
            if sig != ZIP_LOCAL_HEADER:
                if sig == ZIP_CENTRAL_HEADER or not sig:
                    end = "central directory" if sig else "end of file"
                    break
                if len(sig) < 4:
                    cut, end = {"name": None, "offset": pos}, "cut"
                    break
                raise ComplianceError(f"{path.name}: no zip local header at offset {pos} ({sig!r})")
            hdr = f.read(26)
            if len(hdr) < 26:
                cut, end = {"name": None, "offset": pos}, "cut"
                break
            _, flag, method, _, _, crc, csize, usize, nlen, xlen = struct.unpack("<HHHHHIIIHH", hdr)
            raw_name, extra = f.read(nlen), f.read(xlen)
            if len(raw_name) < nlen or len(extra) < xlen:
                cut, end = {"name": None, "offset": pos}, "cut"
                break
            name = raw_name.decode("utf-8" if flag & 0x800 else "cp437")
            rel = Path(name.lstrip("/"))
            if ".." in rel.parts or not rel.parts:
                raise ComplianceError(f"unsafe path in {path.name}: {name!r}")
            if flag & 0x1:
                raise ComplianceError(f"{path.name}: encrypted member {name!r}")
            is_dir = name.endswith("/")
            if method not in (0, 8) or (method == 0 and flag & 0x08 and not is_dir):
                # a stored FILE with a data descriptor has no end marker; a stored folder entry has no data at all
                raise ComplianceError(f"{path.name}: unsupported member {name!r} (method {method}, flags {flag:#x})")
            if method == 0 and flag & 0x08:
                csize = 0
            write = dest is not None and wanted is not None and wanted(name, is_dir)
            target = dest / rel if write else None
            if write and is_dir:
                target.mkdir(parents=True, exist_ok=True)
            part = dest / f".zipstream.{os.getpid()}.part" if write and not is_dir else None   # moved into place when verified
            if part is not None:
                dest.mkdir(parents=True, exist_ok=True)
            out = open(part, "wb") if part is not None else None
            data_start = pos + 30 + nlen + xlen
            crc_calc = n_out = comp = 0
            complete = True
            try:
                f.seek(data_start)
                if method == 8:
                    d = zlib.decompressobj(-15)
                    while not d.eof:
                        block = f.read(chunk)
                        if not block:
                            complete = False
                            break
                        try:
                            data = d.decompress(block)
                        except zlib.error as e:
                            raise ComplianceError(f"{path.name}: member {name!r} holds corrupt deflate data ({e})") from e
                        crc_calc, n_out = zlib.crc32(data, crc_calc), n_out + len(data)
                        if out is not None:
                            out.write(data)
                        comp += len(block) - len(d.unused_data) if d.eof else len(block)
                else:
                    left = csize
                    while left:
                        block = f.read(min(chunk, left))
                        if not block:
                            complete = False
                            break
                        crc_calc, n_out, comp, left = zlib.crc32(block, crc_calc), n_out + len(block), comp + len(block), \
                            left - len(block)
                        if out is not None:
                            out.write(block)
                nxt = data_start + comp
                if complete and flag & 0x08:
                    f.seek(nxt)
                    dd = f.read(24)
                    off = 4 if dd[:4] == ZIP_DATA_DESCRIPTOR else 0
                    if len(dd) < off + 12:
                        complete = False
                    else:
                        crc, csize, usize = struct.unpack("<III", dd[off:off + 12])
                        dlen = off + 12
                        if (csize, usize) != (comp & 0xFFFFFFFF, n_out & 0xFFFFFFFF) and len(dd) >= off + 20:
                            crc, csize, usize = struct.unpack("<IQQ", dd[off:off + 20])     # ZIP64 descriptor
                            dlen = off + 20
                        nxt += dlen
            except BaseException:
                if out is not None:
                    out.close()
                    out = None
                if part is not None:
                    part.unlink(missing_ok=True)
                raise
            finally:
                if out is not None:
                    out.close()
            if not complete:
                if part is not None:
                    part.unlink(missing_ok=True)
                cut, end = {"name": name, "offset": pos}, "cut"
                break
            if (crc, csize, usize) != (crc_calc, comp, n_out):
                if part is not None:
                    part.unlink(missing_ok=True)
                raise ComplianceError(f"{path.name}: member {name!r} fails its CRC-32 / size check")
            if part is not None:
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(part, target)
            members.append((name, n_out, is_dir))
            pos = nxt
    return {"members": members, "cut": cut, "end": end}


def extract_zipstream(archive: Path, dest: Path, exclude=(), include=None, counts: dict | None = None) -> bool:
    """extract() for a truncated streamed zip (zipstream_walk): the complete members that the rules keep are written
    (CRC-checked); a member cut by the end of the file is never written."""
    walk = zipstream_walk(archive, dest, lambda name, is_dir: _wanted(name, is_dir, exclude, include))
    files = [n for n, _, d in walk["members"] if not d]
    _count(counts, len(files), sum(_wanted(n, False, exclude, include) for n in files))
    return True


def list_members(path: Path, kind: str) -> list[tuple[str, int, bool]]:
    """(name, bytes, is_dir) of every member in archive order, read from the archive's index or headers only (no member
    data is written). Refuses '..' paths, and links or devices in tar and rar archives, as extract() does."""
    def safe(name: str) -> str:
        if ".." in Path(name.lstrip("/")).parts:
            raise ComplianceError(f"unsafe path in {path.name}: {name!r}")
        return name
    if kind == "zip":
        with zipfile.ZipFile(path) as z:
            return [(safe(m.filename), m.file_size, m.is_dir()) for m in z.infolist()]
    out = []
    if kind == "tar":
        with tarfile.open(path) as t:
            for m in t.getmembers():
                if not (m.isfile() or m.isdir()):
                    raise ComplianceError(f"unsupported member in {path.name}: {m.name!r} (link or device)")
                out.append((safe(m.name), m.size, m.isdir()))
        return out
    import libarchive
    with libarchive.file_reader(str(path)) as arc:
        for e in arc:
            if e.islnk or not (e.isdir or e.isreg):
                raise ComplianceError(f"unsupported member in {path.name}: {e.pathname!r} (link or device)")
            out.append((safe(e.pathname), int(e.size or 0), bool(e.isdir)))
    return out


def write_members_txt(archive: Path, members, exclude, include, header: str) -> dict:
    """<archive>.members.txt next to the archive: a header, then one line per FILE member in archive order,
    'keep' or 'skip' (would it be written under the group's extract rules), its bytes and its name, tab-separated."""
    files = [(n, s) for n, s, d in members if not d]
    keep = [(n, s) for n, s in files if _wanted(n, False, exclude, include)]
    kept = {n for n, _ in keep}
    out = archive.with_name(archive.name + ".members.txt")
    lines = [f"# {archive.name}: {len(files)} file members, {sum(s for _, s in files)} bytes; {len(keep)} members "
             f"({sum(s for _, s in keep)} bytes) pass the extract rules. {header}",
             "# columns: keep|skip, bytes, member name (tab-separated, archive order)"]
    lines += [f"{'keep' if n in kept else 'skip'}\t{s}\t{n}" for n, s in files]
    tmp = out.with_name(out.name + ".part")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.rename(out)
    return {"members": len(files), "keep": len(keep), "keep_bytes": sum(s for _, s in keep), "list": out}


def declared_name(ref: dict) -> str | None:
    """The file name a ref declares (filename / file), or None."""
    name = ref.get("filename") or ref.get("file")
    return Path(str(name)).name if name and "..." not in str(name) else None


def name_matches(declared: str | None, name: str) -> bool:
    """A dropped file answers a ref's declared name: equal (also after URL-unquoting), or, for a declared name without
    any dot ('Videos'), the dropped name up to its first dot ('Videos.zip')."""
    if not declared:
        return False
    names = {name, unquote(name)}
    return declared in names or ("." not in declared and any(n.split(".", 1)[0] == declared for n in names))


def _approved_entry(eid: str, ledger: dict, entries: dict) -> bool:
    try:
        assert_dataset_approved(eid, ledger, entries)
        return True
    except ComplianceError:
        return False


def _append_log(dest: Path, log: dict) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with open(dest / "download_log.jsonl", "a") as f:
        f.write(json.dumps(log) + "\n")


# ---- split zips (fetch_config <group>.extract.split_zip) ---------------------------------------------------------------
class SplitReader(io.RawIOBase):
    """A read-only, seekable view of byte-split volumes (7-Zip's <name>.001, .002, ...) as the one file they were cut
    from, so that zipfile reads a split zip without a joined copy on disk. The parts' sizes are fixed at open."""

    def __init__(self, parts):
        super().__init__()
        self.parts = [Path(p) for p in parts]
        if not self.parts:
            raise ValueError("SplitReader needs at least one part")
        self.sizes = [p.stat().st_size for p in self.parts]
        self.starts = [sum(self.sizes[:i]) for i in range(len(self.sizes))]
        self.size = sum(self.sizes)
        self.name = self.parts[0].name
        self._pos = 0
        self._files: list = [None] * len(self.parts)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self.size}[whence]
        if base + offset < 0:
            raise OSError(f"{self.name}: seek to {base + offset}")
        self._pos = base + offset
        return self._pos

    def readinto(self, b) -> int:
        view = memoryview(b).cast("B")
        done = 0
        while done < len(view) and self._pos < self.size:
            i = bisect.bisect_right(self.starts, self._pos) - 1
            off = self._pos - self.starts[i]
            if self._files[i] is None:
                self._files[i] = open(self.parts[i], "rb")
            f = self._files[i]
            f.seek(off)
            n = f.readinto(view[done:done + min(len(view) - done, self.sizes[i] - off)])
            if not n:
                raise OSError(f"{self.parts[i].name}: shorter than its {self.sizes[i]} bytes at open")
            done += n
            self._pos += n
        return done

    def close(self) -> None:
        for f in self._files:
            if f is not None:
                f.close()
        self._files = [None] * len(self.parts)
        super().close()


MD5_HEX, SHA256_HEX = re.compile(r"[0-9a-f]{32}"), re.compile(r"[0-9a-f]{64}")


def split_zip_cfg(xcfg: dict) -> dict | None:
    """fetch_config <group>.extract.split_zip {archive: <name>, parts: [{name, bytes, md5 and/or sha256}, ...] in volume
    order}: one zip archive published as byte-split volumes (e.g. 7-Zip's <archive>.001, .002, ...), whose parts joined
    in order are the zip. Returns {"archive", "parts": [{name, bytes, md5, sha256}], "names": [...]} or None; raises
    ValueError on a block without plain file names, two parts, sizes or a checksum per part."""
    cfg = xcfg.get("split_zip")
    if not cfg:
        return None
    archive = str(cfg.get("archive") or "")
    parts = [p if isinstance(p, dict) else {} for p in cfg.get("parts") or []]
    names = [str(p.get("name") or "") for p in parts]
    plain = all(n and n not in (".", "..") and not n.startswith(".") and "/" not in n and "\\" not in n
                for n in [archive, *names])
    sums_ok = all(isinstance(p.get("bytes"), int) and p["bytes"] > 0 and (p.get("md5") or p.get("sha256"))
                  and (not p.get("md5") or MD5_HEX.fullmatch(str(p["md5"]).lower()))
                  and (not p.get("sha256") or SHA256_HEX.fullmatch(str(p["sha256"]).lower())) for p in parts)
    if not plain or len(parts) < 2 or len(set(names)) != len(names) or archive in names or not sums_ok:
        raise ValueError(f"extract.split_zip needs an archive name and two or more distinct parts, each a plain file name "
                         f"with bytes and an md5 or sha256: {cfg!r}")
    out = [{"name": n, "bytes": p["bytes"], "md5": str(p.get("md5") or "").lower() or None,
            "sha256": str(p.get("sha256") or "").lower() or None} for n, p in zip(names, parts)]
    return {"archive": archive, "parts": out, "names": names}


def _hash_md5_sha256(path: Path) -> tuple[str, str]:
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            md5.update(chunk)
            sha.update(chunk)
    return md5.hexdigest(), sha.hexdigest()


def _ingest_split_part(drop: Path, rel: str, split: dict, index: dict, log: dict) -> None:
    """One part of a split zip (--local step 3): hashed (md5 and sha256 in one pass; cached in the index by size and
    mtime) and checked against the bytes and checksums its split_zip block declares. A part is never opened as an
    archive on its own."""
    path = drop / rel
    if path.is_symlink():
        log["flags"].append(f"{rel}: a symbolic link; not read (place the file itself)")
        return
    assert_not_quarantined(path)
    decl = split["parts"][split["names"].index(rel)]
    st = path.stat()
    cached = index.get(rel) or {}
    if cached.get("bytes") != st.st_size or cached.get("mtime_ns") != st.st_mtime_ns or not cached.get("md5"):
        md5, sha = _hash_md5_sha256(path)
        cached = {"bytes": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha, "md5": md5}
    index[rel] = cached
    rec = {"file": rel, "bytes": st.st_size, "sha256": cached["sha256"], "md5": cached["md5"],
           "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "split_part_of": split["archive"],
           "checked": sorted(["bytes"] + [k for k in ("md5", "sha256") if decl.get(k)])}
    bad = []
    if st.st_size != decl["bytes"]:
        bad.append(f"{st.st_size} bytes, declared {decl['bytes']}")
    if decl.get("md5") and cached["md5"] != decl["md5"]:
        bad.append(f"md5 {cached['md5']}, declared {decl['md5']}")
    if decl.get("sha256") and cached["sha256"] != decl["sha256"]:
        bad.append(f"sha256 differs from the declared {decl['sha256']}")
    log["files"].append(rec)
    if bad:
        rec["mismatch"] = bad
        log["flags"].append(f"{rel}: {'; '.join(bad)}; {split['archive']} is neither listed nor extracted (replace the "
                            "part with the published file)")


def _ingest_split_zip(drop: Path, dest: Path, raw_root: Path, split: dict, xcfg: dict, reviewed: bool, exclude,
                      include, rules_hash: str, log: dict) -> None:
    """--local step 4 for a split zip: once every part is present and passed its checks, the parts are read in order as
    one archive through SplitReader (no joined copy is written), listed into <archive>.members.txt next to the parts and,
    after the member review (manual_reviewed: true), extracted under the group's rules, as a dropped zip is. The parts
    are never deleted; <archive>.done records the extraction with the parts' sha256."""
    name, group, names = split["archive"], dest.name, split["names"]
    recs = {r["file"]: r for r in log["files"] if r.get("split_part_of") == name}
    missing = [n for n in names if n not in recs]
    if missing:
        log["deferred"].append(f"{name}: {len(missing)} of its {len(names)} parts not in _downloads yet ({missing})")
        return
    if any(recs[n].get("mismatch") for n in names):
        return                                           # flagged by _ingest_split_part
    shas = [recs[n]["sha256"] for n in names]
    rec = {"file": name, "split_parts": names, "bytes": sum(recs[n]["bytes"] for n in names), "parts_sha256": shas,
           "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    log["files"].append(rec)
    with SplitReader([drop / n for n in names]) as fh:
        head = fh.read(4)
        if not zipfile.is_zipfile(fh):
            rec["archive"] = False
            log["flags"].append(f"{name}: its {len(names)} parts joined in order are not a zip archive (a spanned zip "
                                "with disk numbers is not handled); nothing listed or extracted")
            return
        with zipfile.ZipFile(fh) as z:
            infos = z.infolist()
            if head != ZIP_LOCAL_HEADER or (infos and min(m.header_offset for m in infos) != 0):
                rec["archive"] = False             # zipfile tolerates data before the first member; a split zip has none
                log["flags"].append(f"{name}: its {len(names)} parts joined in order are not a zip archive that starts "
                                    "with its first member (parts out of order?); nothing listed or extracted")
                return
            members = []
            for m in infos:
                if ".." in Path(m.filename.lstrip("/")).parts:
                    raise ComplianceError(f"unsafe path in {name}: {m.filename!r}")
                members.append((m.filename, m.file_size, m.is_dir()))
            rec["archive"] = "zip"
            plan = write_members_txt(drop / name, members, exclude, include,
                                     f"fetch_config {group}.extract: {len(exclude)} exclude globs, include_from "
                                     f"{xcfg.get('include_from') or '-'}"
                                     f"{' (list not built yet)' if include == frozenset() else ''}; split zip: "
                                     f"{len(names)} parts read in order (no joined copy written); manual_reviewed: "
                                     f"{reviewed}")
            rec.update(members=plan["members"], members_passing=plan["keep"], members_passing_bytes=plan["keep_bytes"],
                       members_list=plan["list"].relative_to(dest).as_posix())
            if not reviewed:
                log["human_actions"].append(f"{name}: member list written to {plan['list']} ({plan['keep']} of "
                                            f"{plan['members']} file members pass the {group}.extract rules); compare it "
                                            f"with the rules, then set fetch_config {group}.extract.manual_reviewed: true "
                                            "and rerun --local")
                return
            if include == frozenset():
                log["deferred"].append(f"{name}: extract.include_from {xcfg['include_from']} is not built yet")
                return
            marker = drop / f"{name}.done"
            if marker.exists():
                done = json.loads(marker.read_text())
                if done.get("parts_sha256") == shas and done.get("rules") == rules_hash:
                    rec.update(extracted=True, written=done.get("written"), extracted_at=done.get("time"))
                else:
                    log["flags"].append(f"{name}: a part was replaced, or the {group}.extract rules changed, after the "
                                        f"extraction of {done.get('time')}: not extracted again (remove {marker.name} "
                                        "and the files written then, listed as 'keep' in the members list, first)")
                return
            if plan["members"] and not plan["keep"]:
                log["flags"].append(f"{name}: none of its {plan['members']} file members passes the {group}.extract "
                                    "rules; nothing extracted (check the rules)")
                return
            check_budget(plan["keep_bytes"] / 1e9, raw_root)
            counts: dict = {}
            out_dir = extract_dest(dest, name, xcfg)
            extract_zipfile(z, name, out_dir, exclude, include, counts)
    rec.update(extracted=True, extract_dest=out_dir.relative_to(dest).as_posix() or ".", written=counts.get("written"),
               parts_kept=True)
    marker.write_text(json.dumps({**rec, "rules": rules_hash}))


def ingest_local(ds_id: str, raw_root: Path = RAW, ledger=None, entries=None, config: dict | None = None) -> dict:
    """--local: ingest the files a person placed in raw/<group>/_downloads/ for refs behind a login, form or browser
    check (MANUAL_GUIDE).
      1. The dataset needs an approved ledger row (assert_dataset_approved); a file whose name a ref of an unapproved
         entry of the group declares is not read.
      2. A file whose path matches fetch_config <group>.extract.exclude (official test or never-used material, e.g. a
         test folder copied from an FTP tree) stops the group: it is not read, hashed or extracted; delete it and rerun.
      3. Every other file is hashed (sha256; md5 when a ref declares one) and its bytes, md5 and sha256 are checked
         against the ref that declares its name. A mismatch, or an HTML page saved in place of the file, is flagged and
         the file is not extracted.
      4. An archive (zip / tar / rar, by content) is listed into <archive>.members.txt (keep/skip per member under the
         group's extract rules: exclude, include_from). It is extracted (extract_dest: into, into_stem) only when the
         group's block says extract.manual_reviewed: true, i.e. after the coordinator compared that list with the rules;
         otherwise the run stops at the list. The archive is never deleted; <archive>.done records the extraction, and
         an archive replaced or rules changed after an extraction are flagged instead of extracted again (remove the
         marker and the files written then first).
      5. A split zip (fetch_config <group>.extract.split_zip: one zip published as byte-split volumes, e.g. 7-Zip's
         <archive>.001, .002, ...): each part is checked as in step 3 against the bytes and md5 / sha256 the block
         declares and never opened on its own; once all parts are present and pass, they are read in order as one
         archive (SplitReader; no joined copy is written) and listed and extracted as in step 4, with
         <archive>.members.txt and <archive>.done next to the parts.
    Everything is appended to raw/<group>/download_log.jsonl (method 'local'; files with bytes and sha256)."""
    from data_engine.adapters.core import RAW_RELEASED
    from data_engine.fetchers import load_config
    ledger = load_ledger() if ledger is None else ledger
    entries = load_entries() if entries is None else entries
    entry = entries[ds_id]
    assert_entry_not_excluded(entry)
    assert_dataset_approved(ds_id, ledger, entries)
    dest = raw_dir(entry, raw_root)
    assert_not_quarantined(dest)
    group, drop = dest.name, dest / "_downloads"
    log = {"dataset_id": ds_id, "group": group, "method": "local", "files": [], "human_actions": [], "skipped": [],
           "flags": [], "deferred": []}
    if (dest / RAW_RELEASED).exists():
        log["skipped"].append("raw released after compaction (data_engine/compact.py): nothing to ingest")
        return log
    xcfg = ((load_config() if config is None else config).get(group) or {}).get("extract") or {}
    reviewed, exclude = xcfg.get("manual_reviewed") is True, list(xcfg.get("exclude") or ())
    rels = manual_files(drop)
    refs = [(eid, r) for eid, e in sorted(entries.items()) if (e["source"].get("download_group") or eid) == group
            for r in e["source"].get("download", [])]
    present = {Path(r).name for r in rels}
    log["deferred"] = sorted({f"{n}: not in _downloads yet ({r.get('method')} {r.get('ref')})" for _, r in refs
                              if (n := declared_name(r)) and not any(name_matches(n, p) for p in present)})
    if not rels:
        log["human_actions"].append(f"nothing in {drop}: place the manual downloads there ({MANUAL_GUIDE})")
        return log
    hidden = [r for r in rels if _excluded(r, exclude)]
    if hidden:
        log["flags"].append(f"{len(hidden)} file(s) in _downloads match fetch_config {group}.extract.exclude (official "
                            f"test or never-used material); not read: {hidden[:5]}. Delete them (literal paths), rerun")
        _append_log(dest, log)
        return log
    inc = include_path(xcfg)
    include = None if inc is None else (include_names(xcfg) if inc.exists() else frozenset())
    rules = {k: xcfg.get(k) for k in ("exclude", "include_from", "into", "into_stem")}
    rules["include_sha1"] = hashlib.sha1(inc.read_bytes()).hexdigest() if inc is not None and inc.exists() else None
    if xcfg.get("truncated_zip"):                        # only when set, so the rules hash of every other group is unchanged
        rules["truncated_zip"] = True
    split = split_zip_cfg(xcfg)
    if split:                                            # likewise only when set
        rules["split_zip"] = xcfg["split_zip"]
    rules_hash = hashlib.sha1(json.dumps(rules, sort_keys=True, default=str).encode()).hexdigest()[:12]
    idx_path = drop / MANUAL_INDEX
    index = json.loads(idx_path.read_text()) if idx_path.exists() else {}
    for rel in rels:
        try:
            if split and rel in split["names"]:          # a part of a split zip: checked here, read as one archive below
                _ingest_split_part(drop, rel, split, index, log)
                continue
            _ingest_file(drop, rel, dest, raw_root, refs, ledger, entries, index, xcfg, reviewed, exclude, include,
                         rules_hash, log)
        except BudgetError as e:                         # does not fit now: the archive stays listed, not extracted
            log["deferred"].append(f"{rel}: {e}")
        except ComplianceError as e:                     # unsafe member path or link: never extracted
            log["flags"].append(f"{rel}: refused ({e})")
    if split:
        try:
            _ingest_split_zip(drop, dest, raw_root, split, xcfg, reviewed, exclude, include, rules_hash, log)
        except BudgetError as e:
            log["deferred"].append(f"{split['archive']}: {e}")
        except ComplianceError as e:
            log["flags"].append(f"{split['archive']}: refused ({e})")
    tmp = idx_path.with_name(idx_path.name + ".part")
    tmp.write_text(json.dumps(index, indent=0, sort_keys=True))
    tmp.rename(idx_path)
    _append_log(dest, log)
    return log


def _ingest_file(drop, rel, dest, raw_root, refs, ledger, entries, index, xcfg, reviewed, exclude, include,
                 rules_hash, log) -> None:
    """One dropped file of ingest_local (steps 1, 3 and 4)."""
    path = drop / rel
    if path.is_symlink():
        log["flags"].append(f"{rel}: a symbolic link; not read (place the file itself)")
        return
    assert_not_quarantined(path)
    owners = sorted({eid for eid, r in refs if name_matches(declared_name(r), path.name)})
    if owners and not any(_approved_entry(e, ledger, entries) for e in owners):
        log["flags"].append(f"{rel}: declared by {owners}, none with an approved ledger row; not read")
        return
    st = path.stat()
    cached = index.get(rel) or {}
    if cached.get("bytes") != st.st_size or cached.get("mtime_ns") != st.st_mtime_ns:
        cached = {"bytes": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": _hash(path, "sha256")}
    rec = {"file": rel, "bytes": st.st_size, "sha256": cached["sha256"], "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    bad, checked = [], set()
    for eid, r in refs:
        if eid not in owners or not name_matches(declared_name(r), path.name):
            continue
        rec.setdefault("ref", r.get("ref"))
        if r.get("bytes") is not None:
            checked.add("bytes")
            if int(r["bytes"]) != st.st_size:
                bad.append(f"{st.st_size} bytes, declared {r['bytes']}")
        elif r.get("size_gb"):                           # rounded page sizes: recorded for review, never a check
            rec.setdefault("declared_size_gb", r["size_gb"])
        if r.get("md5"):
            checked.add("md5")
            cached["md5"] = cached.get("md5") or _hash(path, "md5")
            if cached["md5"] != str(r["md5"]).lower():
                bad.append(f"md5 {cached['md5']}, declared {r['md5']}")
        if r.get("sha256"):
            checked.add("sha256")
            if cached["sha256"] != str(r["sha256"]).lower():
                bad.append(f"sha256 differs from the declared {r['sha256']}")
    index[rel] = cached
    rec.update({"entries": owners} if owners else {}, checked=sorted(checked), **({"md5": cached["md5"]} if "md5" in cached else {}))
    log["files"].append(rec)
    if bad:
        rec["mismatch"] = sorted(set(bad))
        log["flags"].append(f"{rel}: {'; '.join(rec['mismatch'])}; not extracted (replace it with the published file)")
        return
    if looks_like_html(path):
        rec["html_page"] = True
        log["flags"].append(f"{rel}: an HTML page (login wall or error page saved in place of the file); replace it")
        return
    kind = archive_kind(path, stream_ok=bool(xcfg.get("truncated_zip")))
    rec["archive"] = kind or False
    if kind is None:
        if path.name.lower().endswith(UNSUPPORTED_ARCHIVES):
            log["flags"].append(f"{rel}: archive format not handled by data_engine.download (zip, tar and rar are)")
        return
    group = dest.name
    stream_note = ""
    if kind == "zipstream":                              # listing walk: every member's CRC is checked before any write
        walk = zipstream_walk(path)
        members = walk["members"]
        rec.update(stream_end=walk["end"], **({"cut_member": walk["cut"]} if walk["cut"] else {}))
        cut = walk["cut"]
        tail = (f"the file ends inside member {cut['name']!r} at offset {cut['offset']} (never written)" if cut
                else f"the {walk['end']}")
        stream_note = f"; streamed zip without central directory: {len(members)} complete members (CRC-checked), then {tail}"
    else:
        members = list_members(path, kind)
    plan = write_members_txt(path, members, exclude, include,
                             f"fetch_config {group}.extract: {len(exclude)} exclude globs, include_from "
                             f"{xcfg.get('include_from') or '-'}{' (list not built yet)' if include == frozenset() else ''}"
                             f"; manual_reviewed: {reviewed}{stream_note}")
    rec.update(members=plan["members"], members_passing=plan["keep"], members_passing_bytes=plan["keep_bytes"],
               members_list=plan["list"].relative_to(dest).as_posix())
    if not reviewed:
        log["human_actions"].append(f"{rel}: member list written to {plan['list']} ({plan['keep']} of {plan['members']} "
                                    f"file members pass the {group}.extract rules); compare it with the rules, then set "
                                    f"fetch_config {group}.extract.manual_reviewed: true and rerun --local")
        return
    if include == frozenset():
        log["deferred"].append(f"{rel}: extract.include_from {xcfg['include_from']} is not built yet")
        return
    marker = path.with_name(path.name + ".done")
    if marker.exists():
        done = json.loads(marker.read_text())
        if done.get("sha256") == rec["sha256"] and done.get("rules") == rules_hash:
            rec.update(extracted=True, written=done.get("written"), extracted_at=done.get("time"))
        else:
            log["flags"].append(f"{rel}: replaced, or the {group}.extract rules changed, after the extraction of "
                                f"{done.get('time')}: not extracted again (remove {marker.name} and the files written "
                                "then, listed as 'keep' in the members list, first)")
        return
    if plan["members"] and not plan["keep"]:
        log["flags"].append(f"{rel}: none of its {plan['members']} file members passes the {group}.extract rules; "
                            "nothing extracted (check the rules)")
        return
    check_budget(plan["keep_bytes"] / 1e9, raw_root)
    counts = {}
    out_dir = extract_dest(dest, path.name, xcfg)
    (extract_zipstream if kind == "zipstream" else extract)(path, out_dir, exclude, include, counts)
    rec.update(extracted=True, extract_dest=out_dir.relative_to(dest).as_posix() or ".", written=counts.get("written"),
               archive_kept=True)
    marker.write_text(json.dumps({**rec, "rules": rules_hash, "mtime_ns": st.st_mtime_ns}))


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
    if "--local" in argv:                           # manual drops, one group at a time
        entries, done, rc = load_entries(), {}, 0
        for ds in ids:
            try:
                group = raw_dir(entries[ds]).name
                if group in done:                   # same download group: ingested once, approval still checked
                    assert_dataset_approved(ds, entries=entries)
                    log = {"dataset_id": ds, "group": group, "skipped": [f"group ingested above ({done[group]})"]}
                else:
                    log = ingest_local(ds, entries=entries)
                    done[group] = ds
            except Exception as e:                  # one dataset's failure must not stop the others
                log = {"dataset_id": ds, "error": f"{type(e).__name__}: {e}"}
            print(json.dumps({k: log.get(k) for k in ("dataset_id", "group", "error", "human_actions", "skipped",
                                                      "flags", "deferred")} | {"files": len(log.get("files", []))}),
                  flush=True)
            rc = rc or int(bool(log.get("error") or log.get("flags")))
        return rc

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
