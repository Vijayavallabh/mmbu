"""Ledger-gated downloader (feat-014).

  uv run python -m data_engine.download <dataset_id> [...] [--dry-run]
  uv run python -m data_engine.download --all-approved [--workers 4] [--max-gb 300] [--dry-run]

- Every URL passes registry.ledger.assert_download_allowed (approved row, unchanged terms, host on the dataset's
  own allowlist); HF refs pass guard.assert_allowed_hf_repo(purpose="train").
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
            members = []
            for m in z.infolist():                       # refuse traversal; '/'-rooted names are relativized by extractall
                rel = Path(m.filename.lstrip("/"))
                if ".." in rel.parts:
                    raise ComplianceError(f"unsafe path in {archive.name}: {m.filename}")
                if _wanted(m.filename, m.is_dir(), exclude, include):
                    members.append(m)
            z.extractall(dest, members=members)
            _count(counts, sum(not m.is_dir() for m in z.infolist()), sum(not m.is_dir() for m in members))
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
    cmd = ["curl", "-fSL", "--retry", "5", "--retry-delay", "10", "-C", "-", "-s", "-o", str(tmp), url]
    r = subprocess.run(cmd)
    if r.returncode == 60:                               # incomplete certificate chain on the server
        r = subprocess.run(cmd[:1] + ["--cacert", str(aia_bundle(urlparse(url).hostname))] + cmd[1:])
    if r.returncode == 22 and urlparse(url).hostname == "zenodo.org":
        # zenodo.org answers 403 to curl's default user agent since 2026-11-26 ('unusual traffic from your network')
        # but 200 to the user agent the range fetchers send; retry once with it (same URL, same host)
        r = subprocess.run(cmd[:1] + ["-A", "mmbu-data-engine"] + cmd[1:])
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
    for i, ref in enumerate(refs):
        try:
            _download_ref(ds_id, entry, ref, dest, raw_root, ledger, entries, dry_run, keep_archives, log)
        except BudgetError as e:                         # does not fit now: keep going with the other refs
            log["deferred"].append(f"{ref.get('ref')}: {e}")
        except ExtractStop as e:                         # a member list that matches nothing: stop, keep the archive
            log["deferred"] += [f"{r.get('ref')}: not attempted ({e})" for r in refs[i + 1:]]
            break
    if not dry_run:
        dest.mkdir(parents=True, exist_ok=True)
        with open(dest / "download_log.jsonl", "a") as f:
            f.write(json.dumps(log) + "\n")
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
            from data_engine.fetchers import _throttled_budget, remote_zip_members
            left = float(xcfg.get("max_gb_per_run") or 1e6) * 1e9 - log.setdefault("range_bytes", 0)
            rec = remote_zip_members(target, include_names(xcfg), extract_dest(dest, out.name, xcfg),
                                     out.with_name(out.name + ".members.json"),
                                     _throttled_budget(lambda gb: check_budget(gb, raw_root)),
                                     max_bytes=left, workers=int(xcfg.get("range_workers") or 2),
                                     **({"prime_bytes": int(xcfg["range_prime_bytes"])}
                                        if xcfg.get("range_prime_bytes") else {}))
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
