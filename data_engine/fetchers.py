"""Tool-based fetchers for approved datasets that plain HTTP cannot reach (feat-014): OSF, public S3, Google
Drive, TCIA (NBIA REST), TCIA Faspex public packages (IBM aspera-cli), Kaggle datasets and the selected files of Kaggle
competitions whose rules the team account accepted (kaggle_competition_fetch). Called by data_engine.download for refs
with these methods.

What to fetch from each source (e.g. HyperKvasir's labeled/segmented images but not its videos) lives in
data_engine/fetch_config.yaml, kept apart from the registry download list so a scope change never touches the
license terms hash. Each fetcher only talks to its service's own hosts (SERVICE_HOSTS) and stays under a byte cap.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import subprocess
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parent / "fetch_config.yaml"
SERVICE_HOSTS = {"osf": {"osf.io", "api.osf.io", "files.osf.io", "files.de-1.osf.io", "files.us.osf.io"},
                 "s3": None,                                   # bucket host, checked per bucket below
                 "gdrive": {"drive.google.com", "drive.usercontent.google.com"},
                 "tcia": {"services.cancerimagingarchive.net"},
                 "kaggle": {"www.kaggle.com"},
                 "aspera": {"faspex.cancerimagingarchive.net"}}   # TCIA's own IBM Aspera Faspex 5 server
TCIA_API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
KAGGLE_API = "https://www.kaggle.com/api/v1"
# IBM aspera-cli (Apache-2.0) portable bundle v4.28.0 (GitHub release, sha256 c689bcd6...ce767, checked 2026-10-25).
ASCLI = os.environ.get("MMBU_ASCLI", "/home/prachh/work/tools/aspera-cli/"
                       "aspera-cli-4.28.0-linux-x86_64-glibc2.28-portable/ascli")
# Kaggle API token: a 0600 file in a 0700 directory outside the repo (never in argv, logs or git).
KAGGLE_TOKEN_FILE = Path(os.environ.get("MMBU_KAGGLE_TOKEN_FILE",
                                        str(Path.home() / ".config" / "mmbu" / "secrets" / "kaggle_api_token")))


class FetchError(RuntimeError):
    pass


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text()) if CONFIG.exists() else {}


def _get(url: str, timeout: int = 120) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def _curl(url: str, out: Path, attempts: int = 3) -> None:
    import time
    from data_engine.download import fetch_http
    for i in range(attempts):
        try:
            fetch_http(url, out)
            return
        except subprocess.CalledProcessError:
            if i == attempts - 1:
                raise
            time.sleep(5 * (i + 1))


def _parallel_fetch(jobs: list[tuple[str, Path]], curl, workers: int = 8) -> list[str]:
    """Download (url, out) pairs concurrently; returns the URLs that still failed (reported, not fatal)."""
    from concurrent.futures import ThreadPoolExecutor
    todo = [(u, o) for u, o in jobs if not o.exists()]

    def one(job):
        u, o = job
        try:
            curl(u, o)
            return None
        except Exception:
            return u
    with ThreadPoolExecutor(workers) as ex:
        return [u for u in ex.map(one, todo) if u]


# ---- OSF ------------------------------------------------------------------------------------------------
def osf_fetch(node: str, dest: Path, include: list[str] | None = None, max_bytes: float = 50e9, get=_get, curl=_curl) -> list[Path]:
    """Recursively download an OSF node's osfstorage files; `include` limits top-level names (files or folders)."""
    node = node.rstrip("/").split("/")[-1]
    stack, jobs, total = [(f"https://api.osf.io/v2/nodes/{node}/files/osfstorage/", "")], [], 0
    while stack:
        url, prefix = stack.pop()
        while url:
            page = json.loads(get(url))
            for item in page["data"]:
                a = item["attributes"]
                rel = f"{prefix}{a['name']}"
                top = rel.split("/")[0]
                if include and top not in include:
                    continue
                if a["kind"] == "folder":
                    stack.append((item["relationships"]["files"]["links"]["related"]["href"], rel + "/"))
                    continue
                jobs.append((item["links"]["download"], dest / rel))
                total += int(a.get("size") or 0)
                if total > max_bytes:
                    raise FetchError(f"OSF node {node} exceeds the byte cap ({total / 1e9:.1f} GB)")
            url = (page.get("links") or {}).get("next")
    failed = _parallel_fetch(jobs, curl)
    if failed:
        raise FetchError(f"OSF node {node}: {len(failed)} file(s) failed after retries, e.g. {failed[:2]} (rerun to resume)")
    return [o for _, o in jobs]


# ---- public S3 (no AWS tooling) -----------------------------------------------------------------------------
def s3_fetch(bucket: str, prefix: str, dest: Path, include: list[str] | None = None, exclude: list[str] | None = None,
             max_bytes: float = 50e9, get=_get, curl=_curl, tiff_levels: dict | None = None, levels=None,
             include_keys: list[str] | None = None, key_glob: str | None = None) -> list[Path]:
    """tiff_levels {prefix, min_downsample} (fetch_config <group>.s3): the .tif/.tiff keys under that key prefix are
    fetched as their coarse pyramid levels only (tiff_levels_fetch -> <name>.levels.tif + <name>.levels.json), never
    as whole objects; the byte cap still counts their full size, unless tiff_levels.max_fraction is set: then each such
    object counts max_fraction of its size, and max_fraction (and keep_description / workers, when set) is passed on to
    tiff_levels_fetch, which refuses an object whose kept levels hold more than that share of it.
    include / exclude: fnmatch globs on the file name. include_keys (fetch_config <group>.s3.include_keys): fnmatch globs
    on the key relative to `prefix`; when given, a key must also match one of them (e.g. one processing folder of a file
    name that repeats in sibling folders). key_glob: a glob ref's own pattern (run_fetcher), matched on the whole key."""
    base = f"https://{bucket}.s3.amazonaws.com"
    ns = "{http://s3.amazonaws.com/doc/2006-03-01/}"
    token, jobs, total, level_jobs = None, [], 0, {}
    frac = (tiff_levels or {}).get("max_fraction")
    level_kw = {k: cast(tiff_levels[k]) for k, cast in (("max_fraction", float), ("keep_description", bool),
                                                         ("workers", int)) if (tiff_levels or {}).get(k) is not None}
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if token:
            q["continuation-token"] = token
        root = ET.fromstring(get(f"{base}/?{urllib.parse.urlencode(q)}"))
        for c in root.findall(f"{ns}Contents"):
            key = c.find(f"{ns}Key").text
            name = key.rsplit("/", 1)[-1]
            if key.endswith("/") or (include and not any(fnmatch.fnmatch(name, p) for p in include)):
                continue
            if exclude and any(fnmatch.fnmatch(name, p) for p in exclude):
                continue
            if key_glob and not fnmatch.fnmatchcase(key, key_glob):
                continue
            if include_keys and not any(fnmatch.fnmatchcase(key[len(prefix):].lstrip("/"), p) for p in include_keys):
                continue
            url, out, size = f"{base}/{urllib.parse.quote(key)}", dest / key[len(prefix):].lstrip("/"), int(c.findtext(f"{ns}Size") or 0)
            if tiff_levels and key.startswith(tiff_levels["prefix"]) and name.lower().endswith((".tif", ".tiff")):
                level_jobs[url] = (out.with_name(f"{out.stem}.levels.tif"), size, (c.findtext(f"{ns}ETag") or "").strip('"'))
                total += size * float(frac) if frac else size      # at most max_fraction of it is requested
            else:
                jobs.append((url, out))
                total += size
            if total > max_bytes:
                raise FetchError(f"s3://{bucket}/{prefix} exceeds the byte cap ({total / 1e9:.1f} GB)")
        if root.findtext(f"{ns}IsTruncated") != "true":
            break
        token = root.findtext(f"{ns}NextContinuationToken")
    failed = _parallel_fetch(jobs, curl)
    errors: dict[str, str] = {}
    if level_jobs:
        def one(url: str, out: Path) -> None:
            try:
                (levels or tiff_levels_fetch)(url, level_jobs[url][1], out, float(tiff_levels["min_downsample"]),
                                              etag=level_jobs[url][2], **level_kw)
            except Exception as e:
                errors[url] = f"{type(e).__name__}: {e}"
                raise
        failed += _parallel_fetch([(u, v[0]) for u, v in level_jobs.items()], one, workers=4)
    if failed:
        first = f"; first error: {next(iter(errors.values()))}" if errors else ""
        raise FetchError(f"s3://{bucket}/{prefix}: {len(failed)} file(s) failed after retries (rerun to resume){first}")
    return [o for _, o in jobs] + [v[0] for v in level_jobs.values()]


# ---- Google Drive ----------------------------------------------------------------------------------------
def _gdrive_list(ref: str, dest: Path) -> list:
    """A Drive folder's files as gdown GoogleDriveFileToDownload (id, path inside the folder, local_path under
    dest/<Drive folder name>/), read from the folder view: names and ids only, nothing is downloaded."""
    import gdown
    return gdown.download_folder(url=ref, output=str(dest) + os.sep, quiet=True, skip_download=True)


def _gdrive_file(file_id: str, out: Path) -> None:
    import gdown
    out.parent.mkdir(parents=True, exist_ok=True)
    # gdown waits forever on a stalled connection unless given a read timeout (seconds between bytes)
    if gdown.download(id=file_id, output=str(out), quiet=True, resume=True, retries=3, timeout=(30, 120)) is None:
        raise FetchError(f"Google Drive file {file_id} not downloaded (quota or permission)")


def gdrive_excluded(path: str, exclude) -> bool:
    """True when a file's path inside the Drive folder, or its name, matches one of the fnmatch globs."""
    return any(fnmatch.fnmatch(path, p) or fnmatch.fnmatch(Path(path).name, p) for p in exclude or ())


def gdrive_file_id(ref: str) -> str:
    """The file id of a Google Drive file ref: 'https://drive.google.com/file/d/<id>' with or without a trailing
    '/view?usp=sharing' (any trailing path or query), '...?id=<id>&...', or a bare id."""
    m = re.search(r"/file/d/([A-Za-z0-9_-]+)", ref) or re.search(r"[?&]id=([A-Za-z0-9_-]+)", ref)
    return m.group(1) if m else ref.rstrip("/").split("/")[-1].split("id=")[-1]


def gdrive_fetch(ref: str, dest: Path, exclude: list[str] | None = None, lister=_gdrive_list,
                 fetch_file=_gdrive_file) -> list[Path]:
    """Download a Google Drive file or folder into dest. `exclude` (fetch_config <group>.gdrive.exclude, e.g. the
    official test files that share a folder with the training files): the folder is listed first and only the files
    matching no glob (gdrive_excluded) are requested, one by one, into dest/<Drive folder name>/ (two folders of one
    group may hold the same file names). An excluded file is never requested; one already on disk is an error."""
    import gdown
    dest.mkdir(parents=True, exist_ok=True)
    if "folders" in ref and exclude:
        root = dest.resolve()
        listing = lister(ref, dest)
        if not listing:
            raise FetchError(f"Google Drive folder {ref} lists no files")
        keep, failed = [], []
        for f in listing:
            out = Path(f.local_path)
            if not out.resolve().is_relative_to(root):
                raise FetchError(f"Google Drive file {f.path!r} resolves outside {dest}")
            if gdrive_excluded(f.path, exclude):
                if out.exists():
                    raise FetchError(f"excluded file on disk: {out} (remove it; it must never be fetched)")
                continue
            keep.append(out)
            if out.exists():                     # resume: gdown publishes a file only once it is complete
                continue
            try:
                fetch_file(f.id, out)
            except Exception as e:
                failed.append(f"{f.path}: {type(e).__name__}")
        if failed:
            raise FetchError(f"Google Drive folder {ref}: {len(failed)} file(s) failed, e.g. {failed[:2]} (rerun to resume)")
        return keep
    if "folders" in ref:
        files = gdown.download_folder(url=ref, output=str(dest), quiet=True, resume=True)
    else:
        fid = gdrive_file_id(ref)
        files = [gdown.download(id=fid, output=str(dest) + "/", quiet=True)]
    if not files or any(f is None for f in files):
        raise FetchError(f"Google Drive download incomplete for {ref} (quota or permission)")
    return [Path(f) for f in files]


# ---- TCIA NBIA REST ------------------------------------------------------------------------------------
def tcia_series(collection: str, modality: str | None = None, get=_get) -> list[dict]:
    rows = json.loads(get(f"{TCIA_API}/getSeries?Collection={urllib.parse.quote(collection)}"))
    return [r for r in rows if not modality or r.get("Modality") == modality]


def parse_tcia_manifest(text: str) -> list[str]:
    """Series UIDs listed in a .tcia manifest (after 'ListOfSeriesToDownload=')."""
    lines = [ln.strip() for ln in text.splitlines()]
    if "ListOfSeriesToDownload=" in lines:
        lines = lines[lines.index("ListOfSeriesToDownload=") + 1:]
    return [ln for ln in lines if re.fullmatch(r"\d+(\.\d+)+", ln)]


def tcia_fetch(manifest_url: str, dest: Path, collection: str | None = None, modality: str | None = None,
               max_bytes: float = 200e9, get=_get, curl=_curl, workers: int = 6, budget=None,
               allow_uids: set[str] | None = None) -> list[Path]:
    """Download exactly the series a manifest lists (so official test series are never fetched for collections whose
    registry refs point at training manifests), one zip per series, extracted to dest/<PatientID>/<UID>/.
    `allow_uids` narrows the manifest further (fetch_config <group>.tcia.series_allowlist); it never adds series."""
    from data_engine.download import extract
    man = dest / "_manifests" / Path(urllib.parse.urlparse(manifest_url).path).name
    if not man.exists():
        curl(manifest_url, man)
    uids = parse_tcia_manifest(man.read_text())
    meta = {r["SeriesInstanceUID"]: r for r in tcia_series(collection, None, get)} if collection else {}
    todo = []
    for uid in uids:
        row = meta.get(uid, {})
        if modality and row.get("Modality") != modality:
            continue
        if allow_uids is not None and uid not in allow_uids:
            continue
        todo.append((uid, row, dest / str(row.get("PatientID", "unknown")) / uid))
    declared = sum(float(r.get("FileSize") or 0) for _, r, _ in todo)
    if declared > max_bytes:
        raise FetchError(f"TCIA manifest {man.name} declares {declared / 1e9:.1f} GB, above the byte cap")
    if budget is not None:                       # resume: only series without a .done marker still need space
        budget(sum(float(r.get("FileSize") or 0) for _, r, sdir in todo if not (sdir / ".done").exists()) / 1e9)

    def one(job):
        uid, row, sdir = job
        marker = sdir / ".done"
        if marker.exists():
            return None
        try:
            z = sdir.parent / f"{sdir.name}.zip"         # not with_suffix: UIDs contain dots (series of one patient collide)
            curl(f"{TCIA_API}/getImage?SeriesInstanceUID={uid}", z)
            extract(z, sdir)
            z.unlink()
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps({k: row.get(k) for k in ("PatientID", "SeriesDescription", "Modality", "ImageCount")}))
            return None
        except Exception as e:
            return f"{uid}: {type(e).__name__}"
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers) as ex:
        failed = [x for x in ex.map(one, todo) if x]
    if failed:
        raise FetchError(f"TCIA manifest {man.name}: {len(failed)} series failed, e.g. {failed[:2]} (rerun to resume)")
    return [sdir for _, _, sdir in todo]


# ---- One member of a remote zip (HTTP range requests) ---------------------------------------------------
class _RangeFile:
    """Seekable read-only view of a remote file; `fetch(start, end)` returns bytes start..end inclusive."""

    def __init__(self, size: int, fetch):
        self.size, self.fetch, self.pos = size, fetch, 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        data = self.fetch(self.pos, self.pos + n - 1)
        self.pos += len(data)
        return data


def _http_range(url: str):
    def fetch(start: int, end: int) -> bytes:
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "mmbu-data-engine"})
        with urllib.request.urlopen(req, timeout=120) as r:
            if r.status != 206:
                raise FetchError(f"{url}: server ignored the Range header (HTTP {r.status})")
            return r.read()
    return fetch


def remote_zip_member(url: str, size: int, member: str, dest: Path, fetch=None) -> Path:
    """Read only the central directory and one member (exact name or unique '/<name>' suffix) of a remote zip,
    without downloading the archive (e.g. a split file next to the images of an older dataset version)."""
    import zipfile
    with zipfile.ZipFile(_RangeFile(size, fetch or _http_range(url))) as z:
        names = [n for n in z.namelist() if n == member or n.endswith("/" + member)]
        if len(names) != 1:
            raise FetchError(f"{url}: {len(names)} members match {member!r}")
        data = z.read(names[0])
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)
    return dest


# ---- Listed members of a remote zip, streamed (HTTP range requests) -------------------------------------
def backoff_wait(base: float = 15.0, cap: float = 300.0):
    """wait(i), the seconds to sleep before retry i + 1 (i from 0): base * 2**i, at most cap. For hosts that refuse
    connections for minutes at a time (ftp.ebi.ac.uk on 2026-12-03; fetch_config <group>.extract.range_attempts)."""
    return lambda i: min(float(cap), float(base) * 2 ** i)


def retry_call(fn, attempts: int, wait, pause=None):
    """fn() retried on network errors (a refused connection is a URLError, i.e. an OSError) and 5xx answers, sleeping
    wait(i) before retry i + 1; an HTTP error below 500 and the last failure are raised."""
    import http.client
    import time
    for i in range(attempts):
        try:
            return fn()
        except urllib.error.HTTPError as e:
            if e.code < 500 or i == attempts - 1:
                raise
        except (OSError, http.client.HTTPException):
            if i == attempts - 1:
                raise
        (pause or time.sleep)(wait(i))


def _pinned_range(url: str, attempts: int = 5, timeout: int = 300, pause=None, follow=None, wait=None):
    """fetch(start, end) for _RangeFile: a range request that must be answered 206, with exactly the requested bytes,
    by the ref's own host (a redirect to another host is refused, unless follow(url, final url) accepts it: see
    figshare_storage_ok); network errors and 5xx answers are retried, sleeping wait(i) before retry i + 1 (default
    10 * (i + 1) seconds; backoff_wait for hosts that refuse connections for minutes)."""
    import http.client
    import time
    host = urllib.parse.urlparse(url).netloc.lower()
    next_wait = wait or (lambda k: 10 * (k + 1))   # (fetch below has its own local "wait" for HTTP 429)

    def fetch(start: int, end: int) -> bytes:
        for i in range(attempts):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "mmbu-data-engine"})
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    final = r.geturl()
                    if urllib.parse.urlparse(final).netloc.lower() != host and not (follow and follow(url, final)):
                        raise FetchError(f"{url}: redirected off its host ({final[:80]!r})")
                    if r.status != 206:
                        raise FetchError(f"{url}: server ignored the Range header (HTTP {r.status})")
                    data = r.read()
                if len(data) != end - start + 1:
                    raise http.client.IncompleteRead(data, end - start + 1 - len(data))
                return data
            except urllib.error.HTTPError as e:
                if e.code == 429 and i < attempts - 1:       # rate limit (e.g. Zenodo's guest quota): wait as told
                    try:
                        wait = float(e.headers.get("Retry-After") or 0)
                    except (TypeError, ValueError):
                        wait = 0.0
                    (pause or time.sleep)(min(900.0, max(wait, 60.0 * (i + 1))))
                    continue
                if e.code < 500 or i == attempts - 1:
                    raise FetchError(f"{url}: HTTP {e.code} for bytes {start}-{end}") from e
            except (OSError, http.client.HTTPException):
                if i == attempts - 1:
                    raise
            (pause or time.sleep)(next_wait(i))
    return fetch


def _readahead(fetch, size: int, bounds: list[int], block: int = 1 << 16):
    """fetch(start, end) where a small read is served from one request of up to `block` bytes (kept for the next small
    reads): zipfile reads a member's local header in three small pieces, which would otherwise be three requests per
    member (rate limits on many-member archives). A read-ahead never crosses the next offset in `bounds` (the sorted
    local-header offsets of ALL members plus the central directory start), so it never requests a byte of another
    member. Large reads go straight through."""
    import bisect
    import threading
    local = threading.local()                            # one cached block per worker thread (each has its own zip view)

    def f(start: int, end: int) -> bytes:
        if end - start + 1 >= block:
            return fetch(start, end)
        s0, data = getattr(local, "blk", (-1, b""))
        if s0 <= start and end < s0 + len(data):
            return data[start - s0:end - s0 + 1]
        k = bisect.bisect_right(bounds, start)
        stop = min(size, start + block, bounds[k] if k < len(bounds) else size)
        if stop <= end:                                  # the read itself reaches the next boundary: as asked
            return fetch(start, end)
        data = fetch(start, stop - 1)
        local.blk = (start, data)
        return data[:end - start + 1]
    return f


def _paced(fetch, min_interval: float):
    """fetch with at least min_interval seconds between the starts of consecutive requests (all threads together), for
    hosts that restrict bursts of requests."""
    import threading
    import time
    if not min_interval:
        return fetch
    lock, last = threading.Lock(), [0.0]

    def f(start: int, end: int) -> bytes:
        with lock:
            wait = last[0] + min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            last[0] = time.monotonic()
        return fetch(start, end)
    return f


class _MemberWindow:
    """fetch(start, end) that serves reads inside one primed byte window (a zip member's local header and data,
    requested in ONE range request) from memory and anything else from the network: a small member then costs one
    request instead of three (header, name/extra, data), which matters on rate-limited hosts. The window never extends
    past the member's own bytes (plus its data descriptor), so no byte of a neighbouring member is requested."""

    def __init__(self, fetch):
        self.fetch, self.lo, self.data = fetch, 0, b""

    def prime(self, start: int, end: int) -> None:
        self.lo, self.data = start, self.fetch(start, end)

    def get(self, start: int, end: int) -> bytes:
        if self.data and self.lo <= start and end < self.lo + len(self.data):
            return self.data[start - self.lo:end - self.lo + 1]
        return self.fetch(start, end)


def member_spans(infos, cd_start: int) -> dict[str, tuple[int, int]]:
    """{member: (first, last) byte} of every zip member: from its local header up to the byte before the next member's
    local header (or before the central directory), i.e. exactly its header, data and data descriptor, whatever the
    local extra-field lengths are."""
    order = sorted(infos, key=lambda i: i.header_offset)
    ends = [i.header_offset for i in order[1:]] + [cd_start]
    return {i.filename: (i.header_offset, e - 1) for i, e in zip(order, ends)}


def _http_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "mmbu-data-engine"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if urllib.parse.urlparse(r.geturl()).netloc.lower() != urllib.parse.urlparse(url).netloc.lower():
            raise FetchError(f"{url}: redirected off its host ({r.geturl()[:80]!r})")
        size = r.headers.get("Content-Length")
    if not size:
        raise FetchError(f"{url}: no Content-Length")
    return int(size)


def http_head(url: str) -> dict:
    """{"bytes", "etag", "last_modified"} of a remote object from one HEAD request on its own host (a redirect to
    another host is refused). S3 gives the md5 of a single-part upload as its ETag (no '-')."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "mmbu-data-engine"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if urllib.parse.urlparse(r.geturl()).netloc.lower() != urllib.parse.urlparse(url).netloc.lower():
            raise FetchError(f"{url}: redirected off its host ({r.geturl()[:80]!r})")
        size, etag, modified = r.headers.get("Content-Length"), r.headers.get("ETag"), r.headers.get("Last-Modified")
    if not size:
        raise FetchError(f"{url}: no Content-Length")
    return {"bytes": int(size), "etag": (etag or "").strip('"') or None, "last_modified": modified}


# ---- figshare files: range requests through the download host's signed storage redirect ------------------------
FIGSHARE_DOWNLOAD_HOST = "ndownloader.figshare.com"
FIGSHARE_STORAGE = re.compile(r"^https://(?:[0-9a-z]+\.r2\.cloudflarestorage\.com/figshare-com-storage"
                              r"|s3-eu-west-1\.amazonaws\.com/pstorage-npg-968563215)/(?P<id>\d+)/[^/?#]+(?:\?|$)")


def figshare_storage_ok(url: str, final: str) -> bool:
    """Whether `final`, the URL a request for the figshare download URL `url` (https://ndownloader.figshare.com/files/<id>)
    ended at, is that same file in figshare's own object storage. The download host answers every request with a
    redirect to a signed URL valid for 10 s, <account>.r2.cloudflarestorage.com/figshare-com-storage/<id>/<file name>
    (seen 2026-11-26), or, for files of Springer Nature's figshare (springernature.figshare.com, the Sci Data records),
    to s3-eu-west-1.amazonaws.com/pstorage-npg-968563215/<id>/<file name> (seen 2026-11-30 for PALM.zip, file 37786152;
    the dsad registry ref names the same bucket); signed URLs serve GET and range requests but not HEAD (403)."""
    src = urllib.parse.urlparse(url)
    m = FIGSHARE_STORAGE.match(final)
    return bool(m) and src.scheme == "https" and src.netloc.lower() == FIGSHARE_DOWNLOAD_HOST and \
        src.path.rstrip("/").rsplit("/", 1)[-1] == m["id"]


def figshare_file_source(url: str, attempts: int = 5) -> tuple:
    """(fetch, size) for one figshare file by HTTP range requests (e.g. remote_zip_members on a figshare zip). Every request
    goes to the download URL and follows its redirect to the file's signed storage URL (figshare_storage_ok; no other
    redirect is followed), so a 10 s signature cannot expire mid-read. The size comes from the Content-Range of a
    one-byte range request, since signed URLs do not answer HEAD."""
    if urllib.parse.urlparse(url).netloc.lower() != FIGSHARE_DOWNLOAD_HOST:
        raise FetchError(f"not a figshare download URL: {url!r}")
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "mmbu-data-engine"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if not figshare_storage_ok(url, r.geturl()):
            raise FetchError(f"{url}: redirected outside figshare storage ({r.geturl()[:80]!r})")
        if r.status != 206:
            raise FetchError(f"{url}: server ignored the Range header (HTTP {r.status})")
        m = re.search(r"/(\d+)$", r.headers.get("Content-Range") or "")
    if not m:
        raise FetchError(f"{url}: no total size in Content-Range")
    return _pinned_range(url, attempts=attempts, follow=figshare_storage_ok), int(m.group(1))


def _file_crc(path: Path) -> int:
    import zlib
    crc = 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            crc = zlib.crc32(block, crc)
    return crc


# ---- Mendeley Data files: range requests through the public-files redirect into Mendeley's bucket ------------------
MENDELEY_DOWNLOAD_HOST = "data.mendeley.com"
_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
MENDELEY_FILE = re.compile(r"^https://data\.mendeley\.com/public-files/datasets/[0-9a-z]+/files/" + _UUID
                           + r"/file_downloaded$")
MENDELEY_STORAGE = re.compile(r"^https://prod-dcd-datasets-public-files-eu-west-1\.s3\.eu-west-1\.amazonaws\.com/"
                              + _UUID + r"(?:\?|$)")


def mendeley_storage_ok(url: str, final: str) -> bool:
    """Whether `final`, the URL a request for the Mendeley Data public file URL `url`
    (https://data.mendeley.com/public-files/datasets/<dataset>/files/<file uuid>/file_downloaded) ended at, is an object
    of Mendeley's public-files bucket. data.mendeley.com answers with a 302 to
    https://prod-dcd-datasets-public-files-eu-west-1.s3.eu-west-1.amazonaws.com/<object uuid> (unsigned; the object uuid
    is not the file uuid; seen 2026-12-04 and 2026-12-05 for the zn_tb_sputum_bacilli archives), which serves range
    requests. Nothing ties the object to the file id, so every request goes through the public-files URL again."""
    return bool(MENDELEY_FILE.match(url)) and bool(MENDELEY_STORAGE.match(final))


def mendeley_file_source(url: str, attempts: int = 5) -> tuple:
    """(fetch, size) for one Mendeley Data public file by HTTP range requests (e.g. remote_zip_members on a Mendeley
    zip). Every request goes to the public-files URL and follows its redirect into Mendeley's bucket (mendeley_storage_ok; no
    other redirect is followed). The size comes from the Content-Range of a one-byte range request (no HEAD)."""
    if not MENDELEY_FILE.match(url):
        raise FetchError(f"not a Mendeley Data public file URL: {url!r}")
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "mmbu-data-engine"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if not mendeley_storage_ok(url, r.geturl()):
            raise FetchError(f"{url}: redirected outside Mendeley's public-files bucket ({r.geturl()[:80]!r})")
        if r.status != 206:
            raise FetchError(f"{url}: server ignored the Range header (HTTP {r.status})")
        m = re.search(r"/(\d+)$", r.headers.get("Content-Range") or "")
    if not m:
        raise FetchError(f"{url}: no total size in Content-Range")
    return _pinned_range(url, attempts=attempts, follow=mendeley_storage_ok), int(m.group(1))


def remote_zip_members(url: str, names, dest: Path, state: Path, budget=None, max_bytes: float | None = None,
                       fetch=None, size: int | None = None, workers: int = 2, chunk: int = 1 << 26,
                       opener=None, readahead: int = 1 << 16, prime_bytes: int = 0) -> dict:
    """Stream the members of a remote zip whose names are in `names` (exact member names, leading '/' ignored) to
    dest/<member name> through HTTP range requests on the end records, the central directory and those members only:
    no byte of any other member is requested, so official test members packed into the same archive are never
    downloaded (fetch_config <group>.extract.range_members). A member is CRC-checked by zipfile while it streams and
    published by atomic rename of a .part file. `state` (JSON {member: {bytes, crc32}}) lists the members fetched so
    far; they are never requested again, even after their files were deleted (e.g. videos removed once their frames
    were extracted). `budget(gb)` is called before each member (with the bytes still in flight) and raises when it
    does not fit; the members fetched until then stay recorded. `max_bytes` caps this call's transfer: members that
    would exceed it are left for a later call and counted in "deferred". Members are fetched `workers` at a time, each
    worker reading through its own zip view. `opener(fileobj)` builds that view (default zipfile.ZipFile; e.g. a
    pyzipper.AESZipFile with its password set for WinZip-AES members, see aes_opener).
    prime_bytes > 0 (fetch_config extract.range_prime_bytes): listed members
    whose header + data spans are byte-adjacent in the archive (no unlisted byte between them) are requested together,
    in runs of at most prime_bytes, and a member is read from that window (_MemberWindow), so a run of small members
    costs one request instead of three per member (rate-limited hosts); best with workers=1.
    A figshare download URL is read through figshare_file_source (its signed storage redirect is followed, no other),
    and a Mendeley Data public file URL through mendeley_file_source (its redirect into Mendeley's public-files bucket,
    no other), unless `fetch` is given."""
    import shutil
    import threading
    import zipfile
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    want = {str(n).lstrip("/") for n in names}
    if fetch is None and urllib.parse.urlparse(url).netloc.lower() == FIGSHARE_DOWNLOAD_HOST:
        fetch, total = figshare_file_source(url)
        size = size or total
    elif fetch is None and urllib.parse.urlparse(url).netloc.lower() == MENDELEY_DOWNLOAD_HOST:
        fetch, total = mendeley_file_source(url)
        size = size or total
    fetch = fetch or _pinned_range(url)
    size = size or _http_size(url)
    opener = opener or zipfile.ZipFile
    with opener(_RangeFile(size, fetch)) as z:
        infos = [i for i in z.infolist() if not i.is_dir() and i.filename.lstrip("/") in want]
        bounds = sorted({i.header_offset for i in z.infolist()} | {z.start_dir})
        spans = member_spans(z.infolist(), z.start_dir)
        order = [i.filename for i in sorted(z.infolist(), key=lambda i: i.header_offset)]
    if not prime_bytes:                                  # primed windows replace the read-ahead
        fetch = _readahead(fetch, size, bounds, block=readahead)   # readahead >= a member's size: one request per member
    for i in infos:
        if ".." in Path(i.filename.lstrip("/")).parts:
            raise FetchError(f"{url}: unsafe member path {i.filename!r}")
    done = json.loads(state.read_text()) if state.exists() else {}
    lock, out = threading.Lock(), {"ref": url, "members_listed": len(want), "selected": len(infos), "fetched": 0,
                                    "already": 0, "deferred": 0, "bytes": 0}
    local = threading.local()

    def record(info) -> None:
        with lock:
            done[info.filename] = {"bytes": info.file_size, "crc32": f"{info.CRC:08x}"}
            state.parent.mkdir(parents=True, exist_ok=True)
            tmp = state.with_name(state.name + ".tmp")
            tmp.write_text(json.dumps(done, indent=0, sort_keys=True))
            os.replace(tmp, state)

    def one(info) -> None:
        target = dest / info.filename.lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        if not hasattr(local, "zip"):
            local.window = _MemberWindow(fetch)
            local.zip = opener(_RangeFile(size, local.window.get))
        lo, hi = spans[info.filename]
        w = local.window
        if not (w.data and w.lo <= lo and hi < w.lo + len(w.data)):
            w.data = b""
            if prime_bytes and hi - lo + 1 <= prime_bytes:
                w.prime(*runs.get(info.filename, (lo, hi)))
        with local.zip.open(info) as src, open(part, "wb") as dst:      # zipfile raises on a CRC mismatch at EOF
            shutil.copyfileobj(src, dst, chunk)
        if part.stat().st_size != info.file_size:
            raise FetchError(f"{info.filename}: {part.stat().st_size} bytes written, expected {info.file_size}")
        os.replace(part, target)
        record(info)
        with lock:
            out["fetched"] += 1
            out["bytes"] += info.compress_size

    todo = []
    for info in infos:
        target = dest / info.filename.lstrip("/")
        if info.filename in done:
            out["already"] += 1
        elif target.exists() and target.stat().st_size == info.file_size and _file_crc(target) == info.CRC:
            record(info)                                                  # complete from an earlier run: no refetch
            out["already"] += 1
        else:
            todo.append(info)
    todo.sort(key=lambda i: i.header_offset)
    runs: dict[str, tuple[int, int]] = {}         # member -> span of its run of adjacent listed members
    if prime_bytes:
        rank = {n: r for r, n in enumerate(order)}
        k = 0
        while k < len(todo):
            lo, hi = spans[todo[k].filename]
            j = k + 1
            while j < len(todo):                      # adjacent: no other member (listed or not) lies between them
                nlo, nhi = spans[todo[j].filename]
                if rank[todo[j].filename] != rank[todo[j - 1].filename] + 1 or nhi - lo + 1 > prime_bytes:
                    break
                hi, j = nhi, j + 1
            for i in todo[k:j]:
                runs[i.filename] = (lo, hi)
            k = j
    sent = 0
    with ThreadPoolExecutor(max(1, workers)) as ex:
        running: dict = {}
        try:
            for k, info in enumerate(todo):
                if max_bytes is not None and sent + info.compress_size > max_bytes:
                    out["deferred"] = len(todo) - k
                    break
                sent += info.compress_size
                while len(running) >= max(1, workers):
                    finished, _ = wait(running, return_when=FIRST_COMPLETED)
                    for f in finished:
                        running.pop(f)
                        f.result()
                if budget is not None:
                    budget((info.file_size + sum(i.file_size for i in running.values())) / 1e9)
                running[ex.submit(one, info)] = info
            for f in list(running):
                f.result()
        finally:
            for f in running:
                f.cancel()
    return out


# ---- Split / spanned zips and stored inner zips over remote parts (HTTP range requests) -----------------
ZIP_EOCD, ZIP_EOCD64, ZIP_LOC64, ZIP_CDH = b"PK\x05\x06", b"PK\x06\x06", b"PK\x06\x07", b"PK\x01\x02"
KAGGLE_STORAGE_HOSTS = {"storage.googleapis.com"}       # where the Kaggle API redirects a dataset file download


def concat_fetch(parts: list[tuple]) -> tuple:
    """(fetch, total size) over the concatenation of remote parts [(fetch, size), ...], e.g. the disks of a split or
    spanned zip in disk order; a range crossing a part boundary is served by one request per part."""
    starts, total = [], 0
    for _, size in parts:
        starts.append(total)
        total += int(size)

    def fetch(start: int, end: int) -> bytes:
        if start < 0 or end < start or end >= total:
            raise FetchError(f"bytes {start}-{end} outside the {total}-byte concatenation")
        out = []
        for (f, size), s0 in zip(parts, starts):
            lo, hi = max(start, s0), min(end, s0 + int(size) - 1)
            if lo <= hi:
                out.append(f(lo - s0, hi - s0))
        return b"".join(out)
    return fetch, total


def window_fetch(fetch, offset: int, size: int):
    """fetch(start, end) over bytes offset .. offset + size - 1 of another fetch (e.g. a zip STORED inside a zip)."""
    def f(start: int, end: int) -> bytes:
        if start < 0 or end < start or end >= size:
            raise FetchError(f"bytes {start}-{end} outside the {size}-byte window")
        return fetch(offset + start, offset + end)
    return f


def _zip64_fields(extra: bytes, usize: int, csize: int, offset: int, disk: int) -> tuple[int, int, int, int, bytes]:
    """Resolve 0xFFFFFFFF / 0xFFFF fields of a central directory entry from its ZIP64 extra block (tag 1); returns the
    four values and the extra field without that block."""
    import struct
    rest, z64, q = b"", b"", 0
    while q + 4 <= len(extra):
        tag, ln = struct.unpack_from("<2H", extra, q)
        if tag == 1:
            z64 = extra[q + 4:q + 4 + ln]
        else:
            rest += extra[q:q + 4 + ln]
        q += 4 + ln
    k = 0
    vals = []
    for v in (usize, csize, offset):
        if v == 0xFFFFFFFF:
            if k + 8 > len(z64):
                raise FetchError("truncated ZIP64 extra field")
            v = struct.unpack_from("<Q", z64, k)[0]
            k += 8
        vals.append(v)
    if disk == 0xFFFF:
        disk = struct.unpack_from("<L", z64, k)[0]
    return vals[0], vals[1], vals[2], disk, rest


def split_zip_view(parts: list[tuple]) -> tuple:
    """A split ('zip -s') or spanned zip whose disks are given as remote parts [(fetch, size), ...] in disk order, seen as
    one single-disk ZIP64 archive that zipfile can read: the parts' bytes followed by a rewritten central directory whose
    entries point at absolute offsets in the concatenation (disk 0, sizes and offsets in ZIP64 extra fields). Only the end
    records and the central directory are requested here. Returns (fetch, size, {member name: absolute offset})."""
    import struct
    fetch, total = concat_fetch(parts)
    starts = [0]
    for _, size in parts[:-1]:
        starts.append(starts[-1] + int(size))
    # The end record first (22 bytes, as zipfile does): a blind 64 KiB tail read would reach into the last member's data
    # when the central directory is small. Only an archive comment makes the longer read necessary.
    n_tail = min(total, 22)
    tail = fetch(total - n_tail, total - 1)
    i = 0 if tail[:4] == ZIP_EOCD else -1
    if i < 0:
        n_tail = min(total, (1 << 16) + 22)
        tail = fetch(total - n_tail, total - 1)
        i = tail.rfind(ZIP_EOCD)
    if i < 0:
        raise FetchError("no end of central directory record in the last part")
    _, disk, cd_disk, _, n_total, cd_size, cd_off, _ = struct.unpack_from("<4s4H2LH", tail, i)
    eocd = total - n_tail + i
    if 0xFFFF in (disk, cd_disk, n_total) or 0xFFFFFFFF in (cd_size, cd_off):
        sig, d64, off64, _ = struct.unpack("<4sLQL", fetch(eocd - 20, eocd - 1))
        if sig != ZIP_LOC64:
            raise FetchError("ZIP64 end record locator missing")
        rec = fetch(starts[d64] + off64, starts[d64] + off64 + 55)
        sig, _, _, _, disk, cd_disk, _, n_total, cd_size, cd_off = struct.unpack("<4sQ2H2L4Q", rec)
        if sig != ZIP_EOCD64:
            raise FetchError("ZIP64 end of central directory record missing")
    if disk + 1 != len(parts):
        raise FetchError(f"the archive has {disk + 1} disks, {len(parts)} parts given")
    cd = fetch(starts[cd_disk] + cd_off, starts[cd_disk] + cd_off + cd_size - 1)
    out, entries, p = bytearray(), {}, 0
    for _ in range(n_total):
        if cd[p:p + 4] != ZIP_CDH:
            raise FetchError(f"bad central directory entry at {p}")
        (made, need, flags, method, mtime, mdate, crc, csize, usize, nlen, xlen, clen, dstart, iattr, eattr,
         loff) = struct.unpack_from("<6H3L5H2L", cd, p + 4)
        name = cd[p + 46:p + 46 + nlen]
        extra = cd[p + 46 + nlen:p + 46 + nlen + xlen]
        comment = cd[p + 46 + nlen + xlen:p + 46 + nlen + xlen + clen]
        p += 46 + nlen + xlen + clen
        usize, csize, loff, dstart, rest = _zip64_fields(extra, usize, csize, loff, dstart)
        if dstart >= len(parts):
            raise FetchError(f"entry {name[:60]!r} starts on disk {dstart} of {len(parts)}")
        absolute = starts[dstart] + loff
        entries[name.decode("utf-8" if flags & 0x800 else "cp437")] = absolute
        x = struct.pack("<2H3Q", 1, 24, usize, csize, absolute) + rest
        out += ZIP_CDH + struct.pack("<6H3L5H2L", made, max(need, 45), flags, method, mtime, mdate, crc, 0xFFFFFFFF,
                                     0xFFFFFFFF, nlen, len(x), clen, 0, iattr, eattr, 0xFFFFFFFF) + name + x + comment
    cd_new = bytes(out)
    synth = cd_new + ZIP_EOCD64 + struct.pack("<Q2H2L4Q", 44, 45, 45, 0, 0, n_total, n_total, len(cd_new), total)
    synth += ZIP_LOC64 + struct.pack("<LQL", 0, total + len(cd_new), 1)
    synth += ZIP_EOCD + struct.pack("<4H2LH", 0, 0, 0xFFFF, 0xFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0)

    def view(start: int, end: int) -> bytes:
        got = []
        if start < total:
            got.append(fetch(start, min(end, total - 1)))
        if end >= total:
            got.append(synth[max(start, total) - total:end - total + 1])
        return b"".join(got)
    return view, total + len(synth), entries


def stored_member_view(fetch, size: int, name: str) -> tuple:
    """(fetch, size) over the data of one STORED member of a zip read through fetch, e.g. an inner zip packed without
    compression in a spanned archive (its central directory and members are then read with range requests too)."""
    import struct
    import zipfile
    with zipfile.ZipFile(_RangeFile(size, fetch)) as z:
        info = z.getinfo(name)
    if info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 1:
        raise FetchError(f"{name}: not a stored, unencrypted member")
    head = fetch(info.header_offset, info.header_offset + 29)
    if head[:4] != b"PK\x03\x04":
        raise FetchError(f"{name}: no local header at {info.header_offset}")
    nlen, xlen = struct.unpack_from("<2H", head, 26)
    return window_fetch(fetch, info.header_offset + 30 + nlen + xlen, info.compress_size), info.compress_size


def _range_total(url: str) -> int:
    """Total size from the Content-Range of a one-byte range request (signed URLs do not answer HEAD)."""
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "mmbu-data-engine"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status != 206:
            raise FetchError(f"{url[:80]}: server ignored the Range header (HTTP {r.status})")
        m = re.search(r"/(\d+)$", r.headers.get("Content-Range") or "")
        if urllib.parse.urlparse(r.geturl()).netloc.lower() != urllib.parse.urlparse(url).netloc.lower():
            raise FetchError(f"{url[:80]}: redirected off its host")
    if not m:
        raise FetchError(f"{url[:80]}: no total size in Content-Range")
    return int(m.group(1))


def kaggle_file_source(ref: str, file_name: str, token: str | None = None) -> tuple:
    """(fetch, size) for ONE file of a Kaggle dataset version ('owner/slug[/version]'), read by HTTP range requests on
    the storage URL the Kaggle API redirects that file's download to. The token goes only to www.kaggle.com, in an
    unredirected header; the signed storage URL is pinned (no further redirect) and resolved again when it expires."""
    parts = ref.strip("/").split("/")
    if ref.startswith("competitions/") or len(parts) not in (2, 3):
        raise FetchError(f"bad Kaggle dataset ref {ref!r} (expected owner/slug[/version])")
    token = token or kaggle_token()
    if not token:
        raise FetchError(f"no Kaggle API token in {KAGGLE_TOKEN_FILE}")
    api = f"{KAGGLE_API}/datasets/download/{parts[0]}/{parts[1]}/{urllib.parse.quote(file_name)}" + \
        (f"?datasetVersionNumber={parts[2]}" if len(parts) == 3 else "")

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None
    state: dict = {}

    def resolve() -> None:
        req = urllib.request.Request(api, headers={"User-Agent": "mmbu-data-engine"})
        req.add_unredirected_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.build_opener(_NoRedirect).open(req, timeout=120) as r:
                raise FetchError(f"{api}: expected a redirect to storage, got HTTP {r.status}")
        except urllib.error.HTTPError as e:
            if e.code not in (301, 302, 303, 307, 308) or not e.headers.get("Location"):
                raise FetchError(f"{api}: HTTP {e.code}") from e
            loc = e.headers["Location"]
        u = urllib.parse.urlparse(loc)
        if u.scheme != "https" or (u.hostname or "").lower() not in KAGGLE_STORAGE_HOSTS:
            raise FetchError(f"{api}: redirected to an unexpected host ({u.netloc})")
        state.update(url=loc, fetch=_pinned_range(loc))

    def fetch(start: int, end: int) -> bytes:
        if "fetch" not in state:
            resolve()
        try:
            return state["fetch"](start, end)
        except FetchError as e:
            if not isinstance(e.__cause__, urllib.error.HTTPError) or e.__cause__.code not in (400, 401, 403):
                raise
            resolve()                                    # the signed URL expired
            return state["fetch"](start, end)
    resolve()
    return fetch, _range_total(state["url"])


def gdrive_file_source(ref: str, size: int | None = None) -> tuple:
    """(fetch, size) for one public Google Drive file by HTTP range requests on drive.usercontent.google.com (the
    download host, which serves byte ranges with HTTP 206 and needs no virus-scan confirmation step)."""
    fid = gdrive_file_id(ref)
    if not re.fullmatch(r"[A-Za-z0-9_-]{10,}", fid):
        raise FetchError(f"bad Google Drive file ref {ref!r}")
    url = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
    return _pinned_range(url), int(size or _range_total(url))


HF_HOST = "huggingface.co"


def hf_storage_ok(host: str) -> bool:
    """Whether `host` is Hugging Face's own file storage, where a repository's resolve URL redirects a large (LFS / Xet)
    file: a subdomain of hf.co or huggingface.co (seen 2026-11-27: us.aws.cdn.hf.co/xet-bridge-us/...), never another
    domain."""
    host = (host or "").lower()
    return host.endswith(".hf.co") or (host.endswith(".huggingface.co") and host != HF_HOST)


def hf_file_source(repo: str, filename: str, revision: str, opener=None, token: str | None = None) -> tuple:
    """(fetch, size, meta) for ONE file of a Hugging Face DATASET repository at a pinned revision, read by HTTP range
    requests on the signed storage URL its resolve URL redirects to (hf_storage_ok; no other host is accepted, and the
    signed URL is resolved again when it expires). meta = {"url", "sha256", "commit", "size"} from the resolve answer
    (X-Linked-Etag = the LFS sha256, X-Repo-Commit, X-Linked-Size), so the caller checks the file against its registered
    sha256 and bytes before any byte is read. Without `token` only public, ungated repositories can be read. `token`
    (hf_token(): a gated repository whose gate the user accepted on the team account) goes ONLY into the resolve request
    to huggingface.co, which is never followed automatically; the signed storage URL is read without it.
    The resolve URL passes guard.assert_hf_url_allowed without an entry before any request: a denylisted repository
    (repository ids compared case-insensitively), even one that an excluded_dataset_exceptions record binds to its
    entry, is never read through this route."""
    if not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", repo) or not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        raise FetchError(f"hf_file_source needs owner/name and a 40-hex revision, got {repo!r} @ {revision!r}")
    url = f"https://{HF_HOST}/datasets/{repo}/resolve/{revision}/{urllib.parse.quote(filename)}"
    from data_engine.guard import assert_hf_url_allowed
    assert_hf_url_allowed(url)

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None
    state: dict = {}
    auth = {"Authorization": f"Bearer {token}"} if token else {}

    def resolve() -> None:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "mmbu-data-engine", **auth})
        try:
            with (opener or urllib.request.build_opener(_NoRedirect)).open(req, timeout=120) as r:
                raise FetchError(f"{url}: expected a redirect to HF storage, got HTTP {r.status}")
        except urllib.error.HTTPError as e:
            if e.code not in (301, 302, 303, 307, 308) or not e.headers.get("Location"):
                raise FetchError(f"{url}: HTTP {e.code}") from e
            headers, loc = e.headers, e.headers["Location"]
        u = urllib.parse.urlparse(loc)
        if u.scheme != "https" or not hf_storage_ok(u.hostname or ""):
            raise FetchError(f"{url}: redirected outside HF storage ({u.netloc})")
        commit = headers.get("X-Repo-Commit")
        if commit and commit != revision:
            raise FetchError(f"{url}: resolved commit {commit}, pinned {revision}")
        state.update(url=loc, fetch=_pinned_range(loc),
                     meta={"url": url, "sha256": (headers.get("X-Linked-Etag") or "").strip('"') or None,
                           "commit": commit, "size": int(headers.get("X-Linked-Size") or 0) or None})

    def fetch(start: int, end: int) -> bytes:
        try:
            return state["fetch"](start, end)
        except FetchError as e:
            if not isinstance(e.__cause__, urllib.error.HTTPError) or e.__cause__.code not in (400, 401, 403):
                raise
            resolve()                                    # the signed URL expired
            return state["fetch"](start, end)
    resolve()
    size = state["meta"]["size"] or _range_total(state["url"])
    return fetch, size, state["meta"]


# ---- Listed members of a split plain tar (e.g. on Hugging Face), read through once ------------------------------------
LFS_SPEC = "version https://git-lfs.github.com/spec/v1"


def hf_token() -> str | None:
    """The team's Hugging Face token, set explicitly in HF_TOKEN (docs/compliance.md section 9). Never logged."""
    return os.environ.get("HF_TOKEN") or None


def lfs_blob_oid(sha256: str, size: int) -> str:
    """Git blob id of the Git LFS pointer of a file with this sha256 and size: the 'oid' that the Hugging Face tree API
    lists for an LFS file, also where it masks the LFS sha256 itself (a gated repository listed without access). A
    registration can therefore pin a gated file before access: the sha256 of the bytes read, put into the pointer, must
    give the registered blob id (checked on a public repository: ylecun/mnist, 2026-12-04)."""
    import hashlib
    pointer = f"{LFS_SPEC}\noid sha256:{sha256}\nsize {int(size)}\n".encode()
    return hashlib.sha1(b"blob %d\x00" % len(pointer) + pointer).hexdigest()


def _tar_header(buf: bytes):
    """TarInfo of one 512-byte tar header block, or None (zero block, bad checksum, not a header)."""
    import tarfile
    if len(buf) != 512:
        return None
    try:
        return tarfile.TarInfo.frombuf(buf, tarfile.ENCODING, "surrogateescape")
    except tarfile.HeaderError:
        return None


def tar_member_name(name: str) -> str:
    """A tar member name without a leading './' (archives made with 'tar -cf - .' carry one)."""
    return name[2:] if name.startswith("./") else name


def tar_locate_member(fetch, total: int, name: str, tail_bytes: int = 2 << 30, chunk: int = 64 << 20,
                      head_bytes: int = 64 << 10):
    """(data offset, size) of the regular-file member `name` of a remote plain tar (fetch(start, end) over the whole
    archive, e.g. concat_fetch of its parts), found by range requests without reading the archive through: the head,
    i.e. the first header that carries data, reached by walking past leading zero-size headers (the './' directory entry
    of 'tar -cf - .', other directories, links, empty files) one 512-byte request each within the first head_bytes;
    else the last tail_bytes, scanned backwards in `chunk` pieces for a 512-aligned, checksum-valid header named `name`
    (a leading './' ignored) whose data ends inside the archive; the last such header wins. None when the member is in
    neither place (a member in the middle of the archive needs a streaming pass)."""
    o = 0
    while o + 512 <= min(int(total), int(head_bytes)):
        ti = _tar_header(fetch(o, o + 511))
        if ti is None:                                       # end-of-archive zero block or not a header
            break
        if tar_member_name(ti.name) == name and ti.isreg() and o + 512 + ti.size <= total:
            return o + 512, ti.size
        if ti.size:                                          # the first member with data is another one
            break
        o += 512
    end, floor = total - total % 512, max(0, total - int(tail_bytes))
    while end > floor:
        start = max(floor, end - int(chunk))
        start -= start % 512
        buf = fetch(start, end - 1)
        for o in range(len(buf) - 512, -1, -512):
            if buf[o + 257:o + 262] != b"ustar":             # ustar and GNU headers; any other block is skipped
                continue
            ti = _tar_header(buf[o:o + 512])
            if ti is not None and tar_member_name(ti.name) == name and ti.isreg() and start + o + 512 + ti.size <= total:
                return start + o + 512, ti.size
        end = start
    return None


class PartStream:
    """Sequential reader over remote parts [(fetch, size), ...] (the pieces of one split file), read in order by range
    requests of `block` bytes with up to `ahead` requests in flight. Each part's bytes are hashed (sha256) as they arrive,
    and on_part(i, sha256) runs when the last block of part i has arrived, before that block is handed out: a checksum
    failure stops the reader at the end of the part it concerns. `pos` counts the bytes handed out."""

    def __init__(self, parts, block: int = 32 << 20, ahead: int = 2, on_part=None):
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        self.parts = [(f, int(s)) for f, s in parts]
        self.block, self.on_part, self.ahead = int(block), on_part, max(1, int(ahead))
        self._jobs = deque((i, lo, min(lo + self.block, s) - 1) for i, (_, s) in enumerate(self.parts)
                           for lo in range(0, s, self.block))
        self._pending: deque = deque()
        self._ex = ThreadPoolExecutor(self.ahead)
        self._hash: dict = {}
        self._buf, self._off, self.pos = b"", 0, 0
        self._fill()

    def _fill(self) -> None:
        while self._jobs and len(self._pending) < self.ahead:
            i, lo, hi = self._jobs.popleft()
            self._pending.append((i, lo, hi, self._ex.submit(self.parts[i][0], lo, hi)))

    def _next_block(self) -> bool:
        import hashlib
        if not self._pending:
            return False
        i, lo, hi, fut = self._pending.popleft()
        data = fut.result()
        if len(data) != hi - lo + 1:
            raise FetchError(f"part {i}: {len(data)} bytes returned for bytes {lo}-{hi}")
        h = self._hash.setdefault(i, hashlib.sha256())
        h.update(data)
        self._fill()
        if hi == self.parts[i][1] - 1 and self.on_part:
            self.on_part(i, h.hexdigest())
        self._buf, self._off = data, 0
        return True

    def read(self, n: int = -1) -> bytes:
        want = float("inf") if n is None or n < 0 else n
        out, got = [], 0
        while got < want:
            if self._off >= len(self._buf) and not self._next_block():
                break
            k = int(min(want - got, len(self._buf) - self._off))
            out.append(self._buf[self._off:self._off + k])
            self._off += k
            got += k
        self.pos += got
        return b"".join(out)

    def close(self) -> None:
        for *_, fut in self._pending:
            fut.cancel()
        self._ex.shutdown(wait=False, cancel_futures=True)


def tar_stream_members(parts, keep, dest: Path, block: int = 32 << 20, ahead: int = 2, on_part=None,
                       bufsize: int = 1 << 20) -> dict:
    """Read the split plain tar `parts` [(fetch, size), ...] through ONCE (PartStream) and write only the members whose
    names (a leading './' dropped) are in `keep` to dest/<name>, each atomically; every other member is read past and
    never written. on_part(i, sha256) checks each part (raise to reject it); when part i is rejected, every member
    written from bytes of part i is deleted before the error propagates. A listed name that is not a regular file, has an
    absolute path or a '..' part, or occurs twice raises. The stream is read to its end, so the last part is checked too.
    Returns the counts: members seen, listed members written and their bytes, listed names never met, bytes read."""
    import tarfile
    keep = frozenset(str(k).lstrip("/") for k in keep)
    starts, total = [], 0
    for _, size in parts:
        starts.append(total)
        total += int(size)
    written: list[tuple[Path, int, int]] = []           # (file, first byte, last byte of its data in the stream)
    digests: dict[int, str] = {}

    def verify(i: int, sha: str) -> None:
        try:
            if on_part:
                on_part(i, sha)
        except Exception:
            lo, hi = starts[i], starts[i] + int(parts[i][1]) - 1
            for path, a, b in written:
                if a <= hi and b >= lo and path.exists():
                    path.unlink()
            raise
        digests[i] = sha

    stream = PartStream(parts, block, ahead, verify)
    seen: set[str] = set()
    n_seen = nbytes = 0
    try:
        with tarfile.open(fileobj=stream, mode="r|", bufsize=int(bufsize)) as tf:
            while True:
                ti = tf.next()
                if ti is None:
                    break
                tf.members.clear()                       # stream mode would keep every TarInfo (millions of patches)
                n_seen += 1
                name = tar_member_name(ti.name)
                if name not in keep:
                    continue
                rel = Path(name)
                if rel.is_absolute() or ".." in rel.parts or not ti.isreg():
                    raise FetchError(f"listed tar member {name!r} is not a plain relative file (type {ti.type!r})")
                if name in seen:
                    raise FetchError(f"listed tar member {name!r} occurs twice in the archive")
                data = tf.extractfile(ti).read()
                out = dest / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_name(f".{out.name}.part")
                tmp.write_bytes(data)
                os.replace(tmp, out)
                written.append((out, ti.offset_data, ti.offset_data + max(ti.size, 1) - 1))
                seen.add(name)
                nbytes += len(data)
        while stream.read(1 << 24):                      # the end-of-archive padding: the last part is hashed whole
            pass
    finally:
        stream.close()
    if stream.pos != total or len(digests) != len(parts):
        raise FetchError(f"tar stream ended at byte {stream.pos} of {total} ({len(digests)} of {len(parts)} parts checked)")
    missing = sorted(keep - seen)
    return {"members_seen": n_seen, "written": len(seen), "bytes_written": nbytes, "missing": len(missing),
            "missing_examples": missing[:10], "bytes_read": stream.pos,
            "parts_sha256": [digests[i] for i in range(len(parts))]}


def aes_opener(password: str):
    """Zip view factory for remote_zip_members over WinZip-AES members (pyzipper; AE-1/AE-2, any key length)."""
    import pyzipper

    def opener(fileobj):
        z = pyzipper.AESZipFile(fileobj)
        z.setpassword(password.encode())
        return z
    return opener


def zipcrypto_opener(password: str):
    """Zip view factory for remote_zip_members over members with traditional PKWARE encryption (ZipCrypto; stdlib
    zipfile): each listed member is decrypted while it streams and CRC-checked at its end (a wrong password raises
    'Bad password' on the member's first read, from the check byte of its encryption header). Unencrypted members read
    as usual; fetch_config <group>.extract.zip_password (data_engine.download, range_members)."""
    import zipfile

    def opener(fileobj):
        z = zipfile.ZipFile(fileobj)
        z.setpassword(password.encode())
        return z
    return opener


def _member_names(cfg: dict, key: str = "members"):
    from data_engine.download import include_path
    data = json.loads(include_path(cfg).read_text())
    return data[key] if isinstance(data, dict) else data


def _throttled_budget(budget, every_gb: float = 2.0):
    """A budget check that re-measures the disk only after every_gb of new requests (du over the raw tree is slow when
    called once per member of a many-member archive)."""
    if budget is None:
        return None
    pending = {"gb": every_gb}

    def check(gb: float) -> None:
        pending["gb"] += gb
        if pending["gb"] >= every_gb:
            budget(max(gb, every_gb))
            pending["gb"] = 0.0
    return check


def gdrive_zip_members(ref: str, dest: Path, cfg: dict, budget=None) -> list[Path]:
    """fetch_config <group>.gdrive.range_members: only the include_from members of a zip stored as one Drive file are
    requested (remote_zip_members over gdrive_file_source); with aes_password (published by the dataset authors) the
    WinZip-AES members are decrypted while they stream. No other member byte is transferred."""
    fetch, size = gdrive_file_source(ref, cfg.get("bytes"))
    names = _member_names(cfg)
    opener = aes_opener(cfg["aes_password"]) if cfg.get("aes_password") else None
    rec = remote_zip_members(ref, names, dest, dest / "_members.json", _throttled_budget(budget), fetch=fetch,
                             size=size, workers=int(cfg.get("range_workers") or 2), opener=opener)
    if rec["selected"] != len(set(names)):
        raise FetchError(f"{ref}: {rec['selected']} of {len(set(names))} listed members found in the archive")
    return [dest / n.lstrip("/") for n in names]


def _local_range(path: Path):
    """fetch(start, end) over a local file (inclusive byte range); opened per call, so threads can share it."""
    def fetch(start: int, end: int) -> bytes:
        with open(path, "rb") as fh:
            fh.seek(start)
            data = fh.read(end - start + 1)
        if len(data) != end - start + 1:
            raise FetchError(f"{path.name}: bytes {start}-{end} outside the file")
        return data
    return fetch


def kaggle_wrapped_source(ref: str, file_name: str, parts_dir: Path, budget=None, source=None) -> tuple:
    """(fetch, size) for ONE file of a Kaggle dataset version that Kaggle serves wrapped: its file download is a zip
    whose only member is that file, DEFLATED (seen 2026-11-26 on the split-zip parts of xiaoweixumedicalai/imagetbad and
    /imagechd; the whole-version archive deflates them too), so no byte range of the file itself can be requested. The
    size comes from the wrapper's central directory (no member data). The first read streams the wrapper member to
    parts_dir/<file> (budget(gb) first; CRC-checked by zipfile; atomic rename) and every read is then served from that
    local copy; a complete copy from an earlier run (size and CRC) is reused. Thread-safe. source: the wrapper's
    (fetch, size), for tests (default kaggle_file_source)."""
    import shutil
    import threading
    import zipfile
    f, n = source or kaggle_file_source(ref, file_name)
    with zipfile.ZipFile(_RangeFile(n, f)) as z:
        infos = z.infolist()
    if len(infos) != 1 or infos[0].filename != file_name or infos[0].flag_bits & 1:
        raise FetchError(f"{ref}/{file_name}: not a one-member wrapper of {file_name} ({[i.filename for i in infos][:3]})")
    info, out, lock, state = infos[0], parts_dir / file_name, threading.Lock(), {}

    def ensure() -> None:
        with lock:
            if "fetch" in state:
                return
            if not (out.exists() and out.stat().st_size == info.file_size and _file_crc(out) == info.CRC):
                if budget is not None:
                    budget(info.file_size / 1e9)
                out.parent.mkdir(parents=True, exist_ok=True)
                part = out.with_name(out.name + ".part")
                with zipfile.ZipFile(_RangeFile(n, f)) as z, z.open(file_name) as src, open(part, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 26)            # zipfile raises on a CRC mismatch at EOF
                if part.stat().st_size != info.file_size:
                    raise FetchError(f"{file_name}: {part.stat().st_size} bytes unwrapped, expected {info.file_size}")
                os.replace(part, out)
            state["fetch"] = _local_range(out)

    def fetch(start: int, end: int) -> bytes:
        ensure()
        return state["fetch"](start, end)
    return fetch, info.file_size


def kaggle_split_zip_members(ref: str, dest: Path, cfg: dict, budget=None) -> list[Path]:
    """fetch_config <group>.kaggle.split_zip {parts: [file names in disk order]}: the files of a Kaggle dataset version
    form one split zip; only its include_from members are requested, by range requests across the parts (split_zip_view),
    so no other member (e.g. official test volumes in the same archive) is transferred. extra_members {file: [members]}
    reads single members of other zip files of the record the same way (e.g. two source files of a code archive).
    split_zip.wrapped: Kaggle serves every part wrapped in a deflated one-member zip (kaggle_wrapped_source), so WHOLE
    parts are transferred: only for records without official test material. Each part is streamed and unwrapped into
    dest/_parts/ when the central directory (last part) or a listed member first needs it, the listed members are
    written as above, and the unwrapped parts are deleted once all of them are on disk (unless split_zip.keep_parts).
    A rerun whose listed members are all recorded in _members.json and on disk transfers nothing."""
    sz = cfg["split_zip"]
    names = _member_names(cfg)
    check = _throttled_budget(budget)
    if sz.get("wrapped"):
        done = json.loads((dest / "_members.json").read_text()) if (dest / "_members.json").exists() else {}
        got = [dest / n.lstrip("/") for n in names]
        if not cfg.get("extra_members") and all((n in done or n.lstrip("/") in done) and p.exists()
                                                for n, p in zip(names, got)):
            return got
        sources = [kaggle_wrapped_source(ref, name, dest / "_parts", check) for name in sz["parts"]]
    else:
        sources = [kaggle_file_source(ref, name) for name in sz["parts"]]
    fetch, size, _ = split_zip_view(sources)
    rec = remote_zip_members(f"kaggle:{ref}", names, dest, dest / "_members.json", check,
                             fetch=fetch, size=size, workers=int(cfg.get("range_workers") or 2))
    if rec["selected"] != len(set(names)):
        raise FetchError(f"{ref}: {rec['selected']} of {len(set(names))} listed members found in the split zip")
    got = [dest / n.lstrip("/") for n in names]
    for file_name, members in (cfg.get("extra_members") or {}).items():
        f, n = kaggle_file_source(ref, file_name)
        for member in members:
            out = dest / "_extra" / file_name / member
            if not out.exists():
                remote_zip_member(file_name, n, member, out, fetch=f)
            got.append(out)
    if sz.get("wrapped") and not sz.get("keep_parts"):     # transient unwrapped parts: every listed member is on disk
        for name in sz["parts"]:
            (dest / "_parts" / name).unlink(missing_ok=True)
    return got


def spanned_inner_members(urls: list[str], inner: dict, dest: Path, state_dir: Path, budget=None,
                          workers: int = 2, fetch_for=None, min_interval: float = 0.0,
                          readahead: int = 1 << 16) -> dict:
    """Members of zips STORED inside a spanned/split zip whose disks are the given URLs (in disk order): for each inner
    zip name -> [member names], the outer central directory (split_zip_view), the inner zip's central directory and the
    listed members are read by HTTP range requests; no part is downloaded whole and no other member byte is requested.
    Members land in dest/<inner zip folder>/<member>; per inner zip a state file in state_dir lists the fetched members.
    min_interval paces all requests (seconds between request starts); readahead >= the member size makes one request
    per member (bounded by the next member's header)."""
    fetch_for = fetch_for or (lambda u: (_paced(_pinned_range(u), min_interval), _http_size(u)))
    view, size, _ = split_zip_view([fetch_for(u) for u in urls])
    check = _throttled_budget(budget)
    out = {"refs": urls, "inner": {}}
    for name, members in inner.items():
        f, n = stored_member_view(view, size, name)
        tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        rec = remote_zip_members(name, members, dest / Path(name).parent, state_dir / f"{tag}.members.json", check,
                                 fetch=f, size=n, workers=workers, readahead=readahead)
        if rec["selected"] != len(set(members)):
            raise FetchError(f"{name}: {rec['selected']} of {len(set(members))} listed members found")
        out["inner"][name] = rec
    return out


# ---- Coarse pyramid levels of a remote tiled TIFF (HTTP range requests) ---------------------------------
TIFF_TYPE_BYTES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4, 16: 8, 17: 8, 18: 8}
TIFF_INT_FMT = {1: "B", 3: "H", 4: "I", 6: "b", 7: "B", 8: "h", 9: "i", 13: "I", 16: "Q", 17: "q", 18: "Q"}
# Tags pointing into parts of the source a level subset does not copy (strips, SubIFDs, free space, old-style JPEG,
# EXIF / GPS / interoperability IFDs); entries of the IFD-offset types 13 and 18 are dropped as well.
TIFF_DROP_TAGS = {273, 279, 288, 289, 330, 513, 514, 34665, 34853, 40965}
TIFF_EAGER_BYTES = 1 << 12           # larger out-of-line values (tile tables of the big levels) are read only when used


def _block_reader(fetch, size: int, block: int = 1 << 18):
    """fetch(start, end) served from whole aligned blocks, each requested once (IFD parsing reads many small pieces)."""
    cache: dict[int, bytes] = {}

    def get(start: int, end: int) -> bytes:
        b0, b1 = start // block, end // block
        miss = [b for b in range(b0, b1 + 1) if b not in cache]
        while miss:
            run = 1
            while run < len(miss) and miss[run] == miss[0] + run:
                run += 1
            data = fetch(miss[0] * block, min(size, (miss[0] + run) * block) - 1)
            for k in range(run):
                cache[miss[k]] = data[k * block:(k + 1) * block]
            miss = miss[run:]
        return b"".join(cache[b] for b in range(b0, b1 + 1))[start - b0 * block:end - b0 * block + 1]
    return get


def tiff_ifds(f) -> tuple[str, list[dict]]:
    """Byte order ('<' | '>') and main IFD chain of a classic or Big TIFF read through a seekable file object. An IFD is
    {tag: [type, count, value bytes | None, value offset | None]}; out-of-line values above TIFF_EAGER_BYTES stay unread
    (None) until tiff_bytes loads them."""
    import struct
    head = f.read(16)
    if head[:2] not in (b"II", b"MM"):
        raise FetchError("not a TIFF file")
    bo = "<" if head[:2] == b"II" else ">"
    version = struct.unpack(bo + "H", head[2:4])[0]
    if version not in (42, 43):
        raise FetchError(f"not a TIFF file (version {version})")
    big = version == 43
    nfmt, pfmt, esize = ("Q", "Q", 20) if big else ("H", "I", 12)
    off = struct.unpack(bo + pfmt, head[8:16] if big else head[4:8])[0]
    ifds, seen = [], set()
    while off and off not in seen and len(ifds) < 1024:
        seen.add(off)
        f.seek(off)
        n = struct.unpack(bo + nfmt, f.read(struct.calcsize(nfmt)))[0]
        block = f.read(n * esize + struct.calcsize(pfmt))
        tags = {}
        for i in range(n):
            e = block[i * esize:(i + 1) * esize]
            tag, typ = struct.unpack(bo + "HH", e[:4])
            count = struct.unpack(bo + pfmt, e[4:12] if big else e[4:8])[0]
            inline, nbytes = (e[12:20] if big else e[8:12]), TIFF_TYPE_BYTES.get(typ, 1) * count
            if nbytes <= len(inline):
                tags[tag] = [typ, count, inline[:nbytes], None]
                continue
            voff, raw = struct.unpack(bo + pfmt, inline)[0], None
            if nbytes <= TIFF_EAGER_BYTES:
                f.seek(voff)
                raw = f.read(nbytes)
            tags[tag] = [typ, count, raw, voff]
        ifds.append(tags)
        off = struct.unpack(bo + pfmt, block[n * esize:])[0]
    return bo, ifds


def tiff_bytes(f, entry: list) -> bytes:
    if entry[2] is None:
        f.seek(entry[3])
        entry[2] = f.read(TIFF_TYPE_BYTES.get(entry[0], 1) * entry[1])
    return entry[2]


def tiff_ints(f, bo: str, entry: list) -> list[int]:
    import struct
    if entry[0] not in TIFF_INT_FMT:
        raise FetchError(f"TIFF value of type {entry[0]} is not an integer")
    return list(struct.unpack(f"{bo}{entry[1]}{TIFF_INT_FMT[entry[0]]}", tiff_bytes(f, entry)))


def _fetch_spans(fetch, offsets: list[int], counts: list[int], gap: int = 1 << 16, max_span: int = 1 << 26,
                 workers: int = 1) -> list[bytes]:
    """The byte ranges (offset, count) in as few requests as possible: ranges less than `gap` apart are merged into
    one request of at most max_span bytes. Empty ranges (sparse tiles) give b''. With workers > 1 the merged requests
    run that many at a time (same requests, same result)."""
    order = sorted((o, c, i) for i, (o, c) in enumerate(zip(offsets, counts)) if c)
    out = [b""] * len(offsets)
    spans, k = [], 0
    while k < len(order):
        start, end, j = order[k][0], order[k][0] + order[k][1], k + 1
        while j < len(order) and order[j][0] - end <= gap and order[j][0] + order[j][1] - start <= max_span:
            end, j = max(end, order[j][0] + order[j][1]), j + 1
        spans.append((start, end, k, j))
        k = j

    def one(span) -> None:
        start, end, k, j = span
        data = fetch(start, end - 1)
        for o, c, i in order[k:j]:
            out[i] = data[o - start:o - start + c]
    if workers > 1 and len(spans) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, spans))
    else:
        for s in spans:
            one(s)
    return out


def tiff_subset_bytes(bo: str, levels: list[tuple[dict, list[bytes]]]) -> bytes:
    """A classic TIFF holding the given IFDs in order: each IFD's tiles, then its entries (tags copied, tile offsets and
    byte counts rewritten, BigTIFF 8-byte integers narrowed to 4 bytes, TIFF_DROP_TAGS and IFD-offset types left out)."""
    import struct
    buf, link = bytearray((b"II" if bo == "<" else b"MM") + struct.pack(bo + "HI", 42, 0)), 4
    for tags, tiles in levels:
        offsets = []
        for t in tiles:
            buf += b"\0" * (len(buf) % 2)
            offsets.append(len(buf) if t else 0)
            buf += t
        entries = {}
        for tag, (typ, count, raw, _) in tags.items():
            if tag in TIFF_DROP_TAGS or tag in (324, 325) or typ in (13, 18):
                continue
            if typ in (16, 17):
                vals = struct.unpack(f"{bo}{count}{TIFF_INT_FMT[typ]}", raw)
                lo, hi = (0, 1 << 32) if typ == 16 else (-(1 << 31), 1 << 31)
                if not all(lo <= v < hi for v in vals):
                    raise FetchError(f"TIFF tag {tag}: a value does not fit 32 bits")
                typ, raw = (4, struct.pack(f"{bo}{count}I", *vals)) if typ == 16 else (9, struct.pack(f"{bo}{count}i", *vals))
            entries[tag] = (typ, count, raw)
        entries[324] = (4, len(offsets), struct.pack(f"{bo}{len(offsets)}I", *offsets))
        entries[325] = (4, len(tiles), struct.pack(f"{bo}{len(tiles)}I", *map(len, tiles)))
        buf += b"\0" * (len(buf) % 2)
        if len(buf) >= 1 << 32:
            raise FetchError("TIFF level subset exceeds 4 GB")
        struct.pack_into(bo + "I", buf, link, len(buf))
        extra = len(buf) + 2 + 12 * len(entries) + 4
        head, body = bytearray(struct.pack(bo + "H", len(entries))), bytearray()
        for tag in sorted(entries):
            typ, count, raw = entries[tag]
            if len(raw) <= 4:
                head += struct.pack(bo + "HHI", tag, typ, count) + raw.ljust(4, b"\0")
            else:
                body += b"\0" * ((extra + len(body)) % 2)
                head += struct.pack(bo + "HHII", tag, typ, count, extra + len(body))
                body += raw
        link = len(buf) + len(head)
        buf += head + b"\0\0\0\0" + body
    return bytes(buf)


def tiff_levels_fetch(url: str, size: int, out: Path, min_downsample: float, etag: str | None = None, fetch=None,
                      max_fraction: float = 0.2, keep_description: bool = False, workers: int = 1) -> Path:
    """Only the coarse pyramid levels of a remote tiled TIFF (classic or BigTIFF, pyramid in the main IFD chain): the
    tiled IFDs with level 0's aspect ratio whose downsample (level-0 width / width) is at least min_downsample, with
    their original compressed tiles and tags (no re-encoding), written as the classic TIFF `out` (<name>.levels.tif) and
    <name>.levels.json (source object, level-0 size and resolution tags, each kept IFD's index, size and downsample).
    Requested: the header, the IFDs and the kept levels' tiles only; refused when those tiles exceed max_fraction of
    the object (a wrong level choice must not turn into a whole-slide download). keep_description also stores level
    0's ImageDescription text in the JSON as level0_description (e.g. a Philips TIFF's XML, which holds the pixel
    spacing that such files do not write into the resolution tags). workers > 1 requests the tiles in spans of at most
    8 MB, that many at a time."""
    import struct
    import time
    fetch = fetch or _pinned_range(url)
    f = _RangeFile(size, _block_reader(fetch, size))
    bo, ifds = tiff_ifds(f)
    if not ifds or 256 not in ifds[0] or 257 not in ifds[0]:
        raise FetchError(f"{url}: no image size in the first IFD")
    w0, h0 = tiff_ints(f, bo, ifds[0][256])[0], tiff_ints(f, bo, ifds[0][257])[0]
    keep = []
    for i, t in enumerate(ifds):
        if not all(k in t for k in (256, 257, 322, 323, 324, 325)):
            continue                                     # untiled IFD: thumbnail, label or macro image
        w, h = tiff_ints(f, bo, t[256])[0], tiff_ints(f, bo, t[257])[0]
        dx, dy = w0 / w, h0 / h
        if dx >= 0.98 * min_downsample and abs(dx - dy) <= 0.05 * dx:
            keep.append({"ifd": i, "size": [w, h], "downsample": [round(dx, 4), round(dy, 4)],
                         "tile": [tiff_ints(f, bo, t[322])[0], tiff_ints(f, bo, t[323])[0]]})
    if not keep:
        raise FetchError(f"{url}: no tiled pyramid level with downsample >= {min_downsample} (level 0: {w0} x {h0}, "
                         f"{len(ifds)} IFDs)")
    tables = [(tiff_ints(f, bo, ifds[k["ifd"]][324]), tiff_ints(f, bo, ifds[k["ifd"]][325])) for k in keep]
    if any(len(o) != len(c) for o, c in tables):
        raise FetchError(f"{url}: tile offset and byte count tables differ in length")
    want = sum(sum(c) for _, c in tables)
    if want > max_fraction * size:
        raise FetchError(f"{url}: the kept levels hold {want} of {size} bytes (more than {max_fraction:.0%})")
    levels = []
    for k, (offs, cnts) in zip(keep, tables):
        tags = ifds[k["ifd"]]
        for tag, e in tags.items():
            if tag not in TIFF_DROP_TAGS and e[0] not in (13, 18):
                tiff_bytes(f, e)
        levels.append((tags, _fetch_spans(fetch, offs, cnts, workers=workers,
                                          max_span=1 << 26 if workers <= 1 else 1 << 23)))
        k.update(tiles=len(offs), tile_bytes=sum(cnts))
    res = {}
    for tag, name in ((282, "x_resolution"), (283, "y_resolution"), (296, "resolution_unit")):
        e = ifds[0].get(tag)
        if e and e[0] == 5:
            num, den = struct.unpack(bo + "II", tiff_bytes(f, e)[:8])
            res[name] = num / den if den else None
        elif e and e[0] in TIFF_INT_FMT:
            res[name] = tiff_ints(f, bo, e)[0]
    meta = {"source": url, "bytes": size, "etag": etag, "level0": [w0, h0], "level0_resolution": res,
            "min_downsample": min_downsample, "levels": keep, "fetched_bytes": want,
            "fetched": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if keep_description and 270 in ifds[0]:
        meta["level0_description"] = tiff_bytes(f, ifds[0][270]).rstrip(b"\0").decode("utf-8", "replace")
    out.parent.mkdir(parents=True, exist_ok=True)
    side = out.with_name(f"{out.name.removesuffix('.tif')}.json")
    for path, data in ((side, json.dumps(meta, indent=1).encode()), (out, tiff_subset_bytes(bo, levels))):
        tmp = path.with_name(f".{path.name}.part")
        tmp.write_bytes(data)
        os.replace(tmp, path)                            # the TIFF last: an existing .levels.tif has its .json
    return out


# ---- Kaggle ---------------------------------------------------------------------------------------------
def kaggle_token() -> str | None:
    try:
        return KAGGLE_TOKEN_FILE.read_text().strip() or None
    except OSError:
        return None


def kaggle_fetch(ref: str, dest: Path, max_bytes: float = 20e9, token: str | None = None, opener=None) -> list[Path]:
    """Download a Kaggle DATASET ('owner/slug' or 'owner/slug/<version>') as one archive and extract it to dest.
    The token goes only into an unredirected Authorization header, so it is never forwarded to the storage host Kaggle
    redirects to. Competition data is refused here: it needs the rules accepted on kaggle.com (a human step) and is
    fetched file by file through kaggle_competition_fetch, never as one archive."""
    from data_engine.download import extract
    if ref.startswith("competitions/"):
        raise FetchError(f"{ref}: competition data needs rules acceptance on kaggle.com (human action)")
    parts = ref.strip("/").split("/")
    if len(parts) not in (2, 3):
        raise FetchError(f"bad Kaggle dataset ref {ref!r} (expected owner/slug[/version])")
    token = token or kaggle_token()
    if not token:
        raise FetchError(f"no Kaggle API token in {KAGGLE_TOKEN_FILE}")
    owner, slug = parts[:2]
    url = f"{KAGGLE_API}/datasets/download/{owner}/{slug}" + (f"?datasetVersionNumber={parts[2]}" if len(parts) == 3 else "")
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / f"{owner}__{slug}.done"
    out, tmp = dest / f"{owner}__{slug}.zip", dest / f"{owner}__{slug}.zip.part"
    if marker.exists():
        if out.exists():         # extracted and recorded, but a crash came before its deletion: finish that step
            out.unlink()
        return [dest]
    req = urllib.request.Request(url, headers={"User-Agent": "mmbu-data-engine"})
    req.add_unredirected_header("Authorization", f"Bearer {token}")
    import hashlib
    import time
    # The archive is hashed while it streams (sha256, as the http route logs its files; added 2026-12-01, earlier Kaggle
    # fetches deleted it unhashed). After extraction the hash, size and member count are written to the .done marker
    # (whole, through a temporary file) and only then is the archive deleted, so the marker, which run_fetcher copies
    # into download_log.jsonl (kaggle_archive_log), keeps them even when a crash falls between the two steps.
    total, digest = 0, hashlib.sha256()
    with (opener or urllib.request.urlopen)(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise FetchError(f"Kaggle dataset {ref} exceeds its byte cap ({max_bytes / 1e9:.1f} GB)")
            digest.update(chunk)
            f.write(chunk)
    tmp.rename(out)
    counts: dict = {}
    if not extract(out, dest, counts=counts):
        raise FetchError(f"Kaggle download for {ref} is not an archive")
    part = marker.with_name(marker.name + ".part")
    part.write_text(json.dumps({"ref": ref, "file": out.name, "bytes": total, "sha256": digest.hexdigest(),
                                "members": counts.get("members"), "archive_deleted": True,
                                "time": time.strftime("%Y-%m-%dT%H:%M:%S")}))
    part.replace(marker)         # the record first, then the deletion it reports
    out.unlink()
    return [dest]


# Competition files: listed by name, then requested ONE BY ONE (never the whole-competition archive, which holds the
# test files). fetch_config <group>.kaggle.competition_files says which names may be requested.
KAGGLE_SLUG = re.compile(r"[a-z0-9][a-z0-9-]{0,99}")
KAGGLE_FILE_NAME = re.compile(r"[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*")
TEST_NAME = re.compile(r"(?<![a-z])test")             # 'test.csv', 'test_images/...', 'Test'; not 'contest' or 'latest'


def _kaggle_request(url: str, token: str) -> urllib.request.Request:
    req = urllib.request.Request(url, headers={"User-Agent": "mmbu-data-engine"})
    req.add_unredirected_header("Authorization", f"Bearer {token}")    # never forwarded on a redirect
    return req


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class KagglePacer:
    """Spaces the Kaggle API requests of all worker threads at least `interval` seconds apart. The API rate-limits per
    account (HTTP 429 with Retry-After, e.g. 145 s after about 550 requests in 3 minutes, measured 2026-11-30): on a 429
    every thread waits until Retry-After has passed (capped at 900 s; 60 s when absent) and the spacing doubles (up to
    max_interval), so the request rate drops after each event. It does not keep the requests under the limit: the APTOS
    2019 run that completed its download (2026-12-01 09:45 to 2026-12-02 03:02; 1 worker, 7 s doubling to max_interval
    40 s, block_pause 900 s) still got 23 HTTP 429 responses and paused 900 s after each. The spacing doubles once per
    rate-limit EVENT: the other 429s of requests that were already in flight when the pause began (up to one per worker)
    only extend the pause, so six workers do not slow the rate 2**6-fold for one event (2026-11-30, APTOS 2019 with 6
    workers: after one event the old per-429 doubling had taken 0.6 s to the 8 s cap, 11 files in 90 s). `events`
    records each event (seconds since the pacer started, the wait, the new spacing) for the fetch record.
    `block_pause` (fetch_config competition_files.block_pause, seconds) is the least pause after a rate-limit EVENT,
    whatever Retry-After says: on 2026-12-01 the team account stayed blocked for more than 20 minutes while requests
    kept coming every Retry-After (40 s), and was released after 11 quiet minutes, so retrying at Retry-After can
    prolong a block. `max_interval` (fetch_config competition_files.max_interval) caps the doubling; it is never below
    the starting spacing, so a rate-limit event can only slow the requests down (before 2026-12-01 a min_interval above
    the fixed 8 s cap dropped to 8 s at the first event)."""

    def __init__(self, interval: float = 0.5, max_interval: float = 8.0, pause=None, clock=None,
                 block_pause: float = 0.0):
        import threading
        import time
        self.interval = float(interval)
        self.max_interval = max(float(max_interval), self.interval)
        self.block_pause = float(block_pause or 0.0)
        self.pause, self.clock = pause or time.sleep, clock or time.monotonic
        self.lock, self.next_at, self.limited, self.paused_until = threading.Lock(), 0.0, 0, None
        self.start, self.events = self.clock(), []

    def wait(self) -> None:
        with self.lock:
            now = self.clock()
            at = max(now, self.next_at)
            self.next_at = at + self.interval
        if at > now:
            self.pause(at - now)

    def rate_limited(self, retry_after: str | None) -> None:
        try:
            wait = min(900.0, max(1.0, float(retry_after)))
        except (TypeError, ValueError):
            wait = 60.0
        with self.lock:
            self.limited += 1
            now = self.clock()
            if self.paused_until is None or now >= self.paused_until:      # a new event, not an in-flight straggler
                wait = max(wait, self.block_pause)
                self.interval = min(self.max_interval, max(self.interval * 2, 0.25))
                self.events.append({"t": round(now - self.start, 1), "wait": wait, "interval": self.interval})
            self.paused_until = max(self.paused_until or now, now + wait)
            self.next_at = max(self.next_at, self.paused_until)


def _retry_after(e: BaseException) -> str | None:
    """The Retry-After of a 429 (an HTTPError or a FetchError raised from one), else None."""
    err = e if isinstance(e, urllib.error.HTTPError) else e.__cause__
    if isinstance(err, urllib.error.HTTPError) and err.code == 429:
        return err.headers.get("Retry-After") or "60"
    return None


def kaggle_competition_files(competition: str, token: str | None = None, opener=None, page_size: int = 200,
                             max_pages: int = 1000, pacer: KagglePacer | None = None,
                             max_rate_limited: int = 8) -> list[dict]:
    """[{'name', 'bytes'}] of every file on a Kaggle competition's data page, from API v1
    competitions/data/list/<slug> (names and sizes only, paged by nextPageToken; no file byte is transferred). The token
    goes only to www.kaggle.com, in an unredirected header. The token's account must have accepted the competition rules
    on kaggle.com (a human step); otherwise the API answers 403. A 429 waits as the pacer says and asks again."""
    if not KAGGLE_SLUG.fullmatch(competition):
        raise FetchError(f"bad Kaggle competition slug {competition!r}")
    token = token or kaggle_token()
    if not token:
        raise FetchError(f"no Kaggle API token in {KAGGLE_TOKEN_FILE}")
    pacer = pacer or KagglePacer(0.0)
    files, seen, page_token, limited = [], set(), None, 0
    for _ in range(max_pages):
        q = {"pageSize": page_size, **({"pageToken": page_token} if page_token else {})}
        url = f"{KAGGLE_API}/competitions/data/list/{competition}?{urllib.parse.urlencode(q)}"
        while True:
            pacer.wait()
            try:
                with (opener or urllib.request.urlopen)(_kaggle_request(url, token), timeout=120) as r:
                    body = json.loads(r.read().decode())
                break
            except urllib.error.HTTPError as e:
                if _retry_after(e) is not None and limited < max_rate_limited:
                    limited += 1
                    pacer.rate_limited(_retry_after(e))
                    continue
                hint = " (accept the competition rules on kaggle.com with the token's account)" if e.code in (401, 403) else ""
                raise FetchError(f"{competition}: file listing HTTP {e.code}{hint}") from e
        batch = body.get("files") or []
        for f in batch:
            name = f.get("name") or f.get("nameNullable") or ""
            if name in seen:
                raise FetchError(f"{competition}: file {name!r} listed twice")
            seen.add(name)
            files.append({"name": name, "bytes": int(f.get("totalBytes") or 0)})
        page_token = body.get("nextPageToken") or None
        if not page_token or not batch:
            return files
    raise FetchError(f"{competition}: more than {max_pages} listing pages")


def kaggle_competition_select(files: list[dict], cfg: dict) -> list[dict]:
    """The files that fetch_config <group>.kaggle.competition_files allows: a name must match an `include` glob and no
    `exclude` glob (fnmatchcase; '*' also matches '/'), and `expect` {glob: count} must describe the selection exactly
    (every selected name matched by one expect glob, each glob's count equal), so a changed listing stops the fetch
    before any file is requested. A selected name containing a 'test' word, an unsafe path or a zero size is refused."""
    inc, exc, expect = cfg.get("include") or [], cfg.get("exclude") or [], cfg.get("expect") or {}
    if not inc or not expect:
        raise FetchError("competition_files needs include globs and expect counts")
    sel = [f for f in files if any(fnmatch.fnmatchcase(f["name"], p) for p in inc)
           and not any(fnmatch.fnmatchcase(f["name"], p) for p in exc)]
    for f in sel:
        name = f["name"]
        if not KAGGLE_FILE_NAME.fullmatch(name) or ".." in name.split("/"):
            raise FetchError(f"unsafe Kaggle file name {name!r}")
        if any(TEST_NAME.search(part.lower()) for part in name.split("/")):
            raise FetchError(f"selection holds a test-named file {name!r}: fix competition_files.exclude")
        if f["bytes"] <= 0:
            raise FetchError(f"{name}: listed with no size")
    for f in sel:
        if sum(fnmatch.fnmatchcase(f["name"], p) for p in expect) != 1:
            raise FetchError(f"{f['name']}: selected but matched by {'no' if not any(fnmatch.fnmatchcase(f['name'], p) for p in expect) else 'several'} expect glob(s)")
    for pat, n in expect.items():
        got = sum(fnmatch.fnmatchcase(f["name"], pat) for f in sel)
        if got != int(n):
            raise FetchError(f"competition_files expects {n} file(s) matching {pat!r}, the listing selects {got}")
    return sel


def _kaggle_storage_url(competition: str, name: str, token: str, opener=None) -> str:
    """The signed storage URL the API redirects one competition file download to; the redirect is NOT followed here, so
    the token is sent to www.kaggle.com only. The file name is fully percent-encoded ('/' as %2F: the API answers 404
    to a nested name with a literal slash, measured 2026-11-30)."""
    api = f"{KAGGLE_API}/competitions/data/download/{competition}/{urllib.parse.quote(name, safe='')}"
    try:
        with (opener or urllib.request.build_opener(_NoRedirect).open)(_kaggle_request(api, token), timeout=120) as r:
            raise FetchError(f"{competition}/{name}: expected a redirect to storage, got HTTP {r.status}")
    except urllib.error.HTTPError as e:
        if e.code not in (301, 302, 303, 307, 308) or not e.headers.get("Location"):
            raise FetchError(f"{competition}/{name}: download HTTP {e.code}") from e
        loc = e.headers["Location"]
    u = urllib.parse.urlparse(loc)
    if u.scheme != "https" or (u.hostname or "").lower() not in KAGGLE_STORAGE_HOSTS:
        raise FetchError(f"{competition}/{name}: redirected to an unexpected host ({u.netloc})")
    return loc


def kaggle_competition_file(competition: str, name: str, size: int, out: Path, token: str, opener=None,
                            storage_opener=None) -> dict:
    """Download ONE competition file to out. The signed storage URL is fetched without the token and without following
    any redirect. Kaggle serves some files as is and others wrapped in a one-member zip ('<file>.zip'), and the same
    competition mixes both: of the APTOS 2019 PNGs fetched by 2026-12-01 with a record, about two thirds arrived
    wrapped and one third as is (train.csv as is), so the response decides, not the name. A zip download of a file whose
    name does not end in .zip must hold exactly one unencrypted member with the file's base name, which is unwrapped
    (CRC-checked by zipfile). The written file must have the listed size; it appears under its name only once complete
    (atomic rename). The record says whether the file came wrapped."""
    import hashlib
    import shutil
    import zipfile
    loc = _kaggle_storage_url(competition, name, token, opener)
    part, unwrap = out.with_name(out.name + ".part"), out.with_name(out.name + ".unwrap")
    req = urllib.request.Request(loc, headers={"User-Agent": "mmbu-data-engine"})
    cap, got = 2 * size + (1 << 20), 0
    with (storage_opener or urllib.request.build_opener(_NoRedirect).open)(req, timeout=300) as r, open(part, "wb") as f:
        if r.status != 200:
            raise FetchError(f"{competition}/{name}: storage answered HTTP {r.status}")
        while chunk := r.read(1 << 20):
            got += len(chunk)
            if got > cap:
                raise FetchError(f"{competition}/{name}: more than {cap} bytes for a {size}-byte file")
            f.write(chunk)
    wrapped = not name.lower().endswith(".zip") and zipfile.is_zipfile(part)
    try:
        if wrapped:
            with zipfile.ZipFile(part) as z:
                infos = [i for i in z.infolist() if not i.is_dir()]
                if len(infos) != 1 or infos[0].filename.rsplit("/", 1)[-1] != name.rsplit("/", 1)[-1] \
                        or infos[0].flag_bits & 1:
                    raise FetchError(f"{competition}/{name}: not a one-member wrapper ({[i.filename for i in infos][:3]})")
                if infos[0].file_size != size:
                    raise FetchError(f"{competition}/{name}: wrapped member has {infos[0].file_size} bytes, listed {size}")
                with z.open(infos[0]) as src, open(unwrap, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 22)                # zipfile raises on a CRC mismatch at EOF
            src_path = unwrap
        else:
            src_path = part
        if src_path.stat().st_size != size:
            raise FetchError(f"{competition}/{name}: {src_path.stat().st_size} bytes written, listed {size}")
        h = hashlib.sha256()
        with open(src_path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        os.replace(src_path, out)
    finally:
        part.unlink(missing_ok=True)
        unwrap.unlink(missing_ok=True)
    return {"bytes": size, "sha256": h.hexdigest(), "wrapped": wrapped, "transferred": got}


def kaggle_competition_fetch(competition: str, dest: Path, cfg: dict, max_bytes: float = 20e9, token: str | None = None,
                             opener=None, storage_opener=None, budget=None, attempts: int = 4, pause=None,
                             max_rate_limited: int = 40, max_failures: int = 20) -> list[Path]:
    """fetch_config <group>.kaggle.competition_files {include, exclude, expect, workers, min_interval, max_interval,
    block_pause}: list the competition's files (kaggle_competition_files), select the allowed ones
    (kaggle_competition_select; nothing is requested when the selection differs from `expect`), then download each
    selected file on its own (kaggle_competition_file) into dest/<slug>/<name>, `workers` at a time (at most 6), the API
    requests of all workers spaced by a KagglePacer (min_interval seconds, doubled per HTTP 429 event up to
    max_interval, quiet for Retry-After or block_pause). The whole-competition archive and every unselected file (e.g.
    the test images) are never requested. A file already on disk with its listed size is complete (files appear only by
    atomic rename) and is not requested again. dest/<slug>/_files.json records each file's size, sha256, wrapping and
    time; it is rewritten (atomically) after every file, so a killed run loses at most the record of a file whose
    rename had just happened, and the next run records such a file from disk (sha256 of the file, marked
    'backfilled'). After max_failures failed files the remaining ones are not attempted (rerun to resume).
    dest/<slug>/_complete.json is written once every selected file is on disk."""
    import hashlib
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor
    token = token or kaggle_token()
    if not token:
        raise FetchError(f"no Kaggle API token in {KAGGLE_TOKEN_FILE}")
    pacer = KagglePacer(float(cfg.get("min_interval", 0.5)), max_interval=float(cfg.get("max_interval") or 8.0),
                        pause=pause, block_pause=float(cfg.get("block_pause") or 0.0))
    listing = kaggle_competition_files(competition, token, opener, pacer=pacer)
    sel = kaggle_competition_select(listing, cfg)
    total = sum(f["bytes"] for f in sel)
    if total > max_bytes:
        raise FetchError(f"{competition}: the selected files hold {total / 1e9:.2f} GB, over the cap {max_bytes / 1e9:.1f} GB")
    root = (dest / competition).resolve()
    state_path = root / "_files.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    paths = {}
    for f in sel:
        p = (root / f["name"]).resolve()
        if not p.is_relative_to(root):
            raise FetchError(f"{f['name']}: resolves outside {root}")
        paths[f["name"]] = p
    todo = [f for f in sel if not (paths[f["name"]].exists() and paths[f["name"]].stat().st_size == f["bytes"])]
    pending = {f["name"] for f in todo}
    recovered = [f for f in sel if f["name"] not in pending and f["name"] not in state]
    if recovered:                                  # complete on disk, record lost by a run killed after the rename
        for f in recovered:
            h = hashlib.sha256()
            with open(paths[f["name"]], "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 22), b""):
                    h.update(chunk)
            state[f["name"]] = {"bytes": f["bytes"], "sha256": h.hexdigest(),
                                "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                "backfilled": "fetched by an earlier run that ended before writing this record; sha256 "
                                              "of the file on disk when the next run started"}
        _write_atomic(state_path, json.dumps(state, indent=0, sort_keys=True).encode())
    if budget is not None and todo:
        budget(sum(f["bytes"] for f in todo) / 1e9)
    lock, done, failed, skipped = threading.Lock(), [0], [], [0]

    def one(f: dict) -> None:
        out = paths[f["name"]]
        out.parent.mkdir(parents=True, exist_ok=True)
        tries = limited = 0
        while True:
            if len(failed) >= max_failures:
                with lock:
                    skipped[0] += 1
                return
            pacer.wait()
            try:
                rec = kaggle_competition_file(competition, f["name"], f["bytes"], out, token, opener, storage_opener)
                break
            except (urllib.error.URLError, OSError, FetchError) as e:
                retry_after = _retry_after(e)
                if retry_after is not None and limited < max_rate_limited:       # the API's rate limit: wait as told
                    limited += 1
                    pacer.rate_limited(retry_after)
                    continue
                transient = retry_after is None and (isinstance(e, (urllib.error.URLError, OSError)) or (
                    isinstance(e.__cause__, urllib.error.HTTPError) and e.__cause__.code in (500, 502, 503, 504)))
                tries += 1
                if not transient or tries >= attempts:
                    with lock:
                        failed.append(f"{f['name']}: {type(e).__name__}: {str(e)[:120]}")
                    return
                (pause or time.sleep)(15 * tries)
        with lock:                                 # every record reaches the disk with its file
            state[f["name"]] = {**rec, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
            done[0] += 1
            _write_atomic(state_path, json.dumps(state, indent=0, sort_keys=True).encode())
    workers = max(1, min(6, int(cfg.get("workers") or 4)))
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    if failed:
        raise FetchError(f"{competition}: {len(failed)} file(s) failed, e.g. {failed[:2]}; {skipped[0]} not attempted; "
                         f"{done[0]} fetched and {len(recovered)} record(s) recovered this run; {pacer.limited} "
                         f"rate-limit wait(s), events {pacer.events[:5]} (rerun to resume)")
    names = sorted(f["name"] for f in sel)
    _write_atomic(root / "_complete.json", json.dumps({
        "competition": competition, "files": len(sel), "bytes": total,
        "names_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(), "listed_files": len(listing),
        "requested_this_run": len(todo), "records_recovered_this_run": len(recovered),
        "rate_limit_waits_this_run": pacer.limited,
        "rate_limit_events_this_run": pacer.events, "min_interval": float(cfg.get("min_interval", 0.5)),
        "max_interval": pacer.max_interval, "block_pause": pacer.block_pause,
        "include": cfg.get("include"), "exclude": cfg.get("exclude"), "expect": cfg.get("expect"),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1).encode())
    return [paths[f["name"]] for f in sel]


def _ascli(args: list[str], timeout: int = 3600) -> str:
    r = subprocess.run([ASCLI, *args, "--format=json", "--progress-bar=no"], capture_output=True, text=True,
                       timeout=timeout)
    if r.returncode:
        raise FetchError(f"ascli {' '.join(args[:3])} exited {r.returncode}: {r.stderr[-400:]}")
    return r.stdout


def aspera_list(link: str, folder: str = "/", run=_ascli) -> list[dict]:
    """Every file of a Faspex 5 public package below `folder` (browse API: names and sizes only, no file bytes)."""
    out, stack = [], [folder]
    while stack:
        for it in json.loads(run(["faspex5", "packages", "browse", stack.pop(), f"--url={link}"], timeout=900) or "[]"):
            (stack.append(it["path"]) if it.get("type") == "directory" else out.append(it))
    return out


def aspera_fetch(link: str, dest: Path, include: list[str] | None = None, exclude: list[str] | None = None,
                 max_bytes: float = 50e9, roots: list[str] | None = None, receive_dirs: list[str] | None = None,
                 run=_ascli) -> list[Path]:
    """A TCIA Faspex 5 public package (the passcode is in the approved link; no account, no browser plugin) through
    IBM's aspera-cli. Two modes, both keeping the package tree under dest:
    - receive_dirs (package-folder globs, e.g. "/Pkg/data/*"): each matching folder is received whole in one call
      (one browse of its parent; nothing else is listed); exclude globs drop folders;
    - otherwise: the files below `roots` (default "/") are listed, those matching `include` and no `exclude` glob are
      kept (selections over `max_bytes`, as far as the API reports sizes, are refused) and received directory by
      directory.
    A folder or directory whose .aspera_done marker exists is not fetched again. Returns the files on disk."""
    if urllib.parse.urlparse(link).netloc.lower() not in SERVICE_HOSTS["aspera"]:
        raise FetchError(f"aspera: host not allowed in {link[:80]!r}")
    excl = exclude or []
    if receive_dirs:
        got = []
        for pattern in receive_dirs:
            parent = pattern.rsplit("/", 1)[0] or "/"
            if any(ch in parent for ch in "*?["):
                raise FetchError(f"aspera: only the last component of receive_dirs may be a glob: {pattern!r}")
            subs = [it["path"] for it in json.loads(run(["faspex5", "packages", "browse", parent, f"--url={link}"],
                                                        timeout=900) or "[]")
                    if it.get("type") == "directory" and fnmatch.fnmatch(it["path"], pattern)
                    and not any(fnmatch.fnmatch(it["path"], g) for g in excl)]
            if not subs:
                raise FetchError(f"aspera: no folder matches {pattern!r}")
            target = dest / parent.lstrip("/")
            for d in subs:
                marker = target / (d.rsplit("/", 1)[1] + ".aspera_done")
                if not marker.exists():
                    target.mkdir(parents=True, exist_ok=True)
                    run(["faspex5", "packages", "receive", d, f"--url={link}", f"--to-folder={target}"], timeout=24 * 3600)
                    marker.write_text(json.dumps({"folder": d}))
                got += [f for f in (target / d.rsplit("/", 1)[1]).rglob("*") if f.is_file()]
        if not got:
            raise FetchError("aspera: received folders are empty")
        return got
    sel = [f for root in (roots or ["/"]) for f in aspera_list(link, root, run=run)
           if (not include or any(fnmatch.fnmatch(f["path"], g) for g in include))
           and not any(fnmatch.fnmatch(f["path"], g) for g in excl)]
    if not sel:
        raise FetchError("aspera: nothing selected (check fetch_config include/exclude)")
    total = sum(f.get("size") or 0 for f in sel)          # symlinked files are listed without a size
    if total > max_bytes:
        raise FetchError(f"aspera: selection is {total / 1e9:.1f} GB, over the {max_bytes / 1e9:.1f} GB cap")
    by_dir: dict[str, list[str]] = {}
    for f in sel:
        by_dir.setdefault(f["path"].rsplit("/", 1)[0] or "/", []).append(f["path"])
    got = []
    for d in sorted(by_dir):
        target = dest / d.lstrip("/")
        marker = target / ".aspera_done"
        if not marker.exists():
            target.mkdir(parents=True, exist_ok=True)
            for i in range(0, len(by_dir[d]), 400):
                run(["faspex5", "packages", "receive", *by_dir[d][i:i + 400], f"--url={link}", f"--to-folder={target}"],
                    timeout=6 * 3600)
            marker.write_text(json.dumps({"files": len(by_dir[d])}))
        got += [target / p.rsplit("/", 1)[1] for p in by_dir[d]]
    missing = [p for p in got if not p.exists()]
    if missing:
        raise FetchError(f"aspera: {len(missing)} selected files missing after receive, e.g. {missing[0]}")
    return got


# ---- NCI Imaging Data Commons: public bucket s3://idc-open-data (anonymous HTTPS) -------------------------------
IDC_BUCKET = "idc-open-data"
IDC_BASE = f"https://{IDC_BUCKET}.s3.amazonaws.com"
SERVICE_HOSTS["idc"] = {f"{IDC_BUCKET}.s3.amazonaws.com"}
IDC_LEVEL0_TYPE = ("ORIGINAL", "PRIMARY", "VOLUME", "NONE")
IDC_FRAME_SYNTAXES = {"1.2.840.10008.1.2.4.50"}          # JPEG baseline: each frame item is a complete JPEG stream


def idc_manifest_series(text: str) -> set[str]:
    """crdc_series_uuids of an IDC s5cmd manifest (one 'cp s3://idc-open-data/<uuid>/* .' line per series)."""
    out = set()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.fullmatch(r"cp\s+s3://([^/\s]+)/([0-9a-f-]{36})/\*\s+\.", line)
        if not m or m.group(1) != IDC_BUCKET:
            raise FetchError(f"unexpected IDC manifest line {line[:100]!r}")
        out.add(m.group(2))
    return out


def idc_split_patients(group: str, entries: dict | None = None) -> dict[str, set[str]]:
    """{'train', 'val', 'test'}: adapter_args train_patients / val_patients / test_patients of the download group's
    registry entries, which must be identical in every entry of the group, non-empty and pairwise disjoint."""
    if entries is None:
        from data_engine.registry.ledger import load_entries
        entries = load_entries()
    lists = None
    for e in entries.values():
        if ((e.get("source") or {}).get("download_group") or e.get("id")) != group:
            continue
        a = e.get("adapter_args") or {}
        cur = {k: frozenset(a.get(f"{k}_patients") or ()) for k in ("train", "val", "test")}
        if lists is not None and cur != lists:
            raise FetchError(f"idc: the patient split lists differ between the entries of group {group}")
        lists = cur
    if not lists or not lists["train"]:
        raise FetchError(f"idc: no train_patients in the registry entries of group {group}")
    if lists["train"] & (lists["val"] | lists["test"]) or lists["val"] & lists["test"]:
        raise FetchError(f"idc: the patient split lists of group {group} overlap")
    return {k: set(v) for k, v in lists.items()}


def idc_select_series(rows: list[dict], collection: str, train: set[str], descriptions, manifest: set[str],
                      licenses=("CC BY 4.0",)) -> list[dict]:
    """Series rows of an idc_index table, chosen from metadata alone before anything is fetched: the collection's
    series of train patients whose SeriesDescription is listed. Each must be in the pinned manifest and carry an
    allowed license_short_name (else FetchError)."""
    want = set(descriptions)
    sel = [r for r in rows if r.get("collection_id") == collection and r.get("PatientID") in train
           and r.get("SeriesDescription") in want]
    for r in sel:
        if r["crdc_series_uuid"] not in manifest:
            raise FetchError(f"idc: series {r['crdc_series_uuid']} is not in the pinned manifest")
        if r.get("license_short_name") not in licenses:
            raise FetchError(f"idc: series {r['crdc_series_uuid']} has licence {r.get('license_short_name')!r}")
    return sorted(sel, key=lambda r: (r["PatientID"], r["SeriesDescription"], r["crdc_series_uuid"]))


def idc_list_series(series_uuid: str, get=_get) -> list[tuple[str, int]]:
    """(key, bytes) of the objects of one series prefix (anonymous ListObjectsV2; names and sizes only)."""
    ns = "{http://s3.amazonaws.com/doc/2006-03-01/}"
    root = ET.fromstring(get(f"{IDC_BASE}/?{urllib.parse.urlencode({'list-type': '2', 'prefix': series_uuid + '/'})}"))
    if root.findtext(f"{ns}IsTruncated") == "true":
        raise FetchError(f"idc: series {series_uuid} lists more than one page of objects")
    return [(c.findtext(f"{ns}Key"), int(c.findtext(f"{ns}Size") or 0)) for c in root.findall(f"{ns}Contents")]


def dicom_frame_table(f) -> dict:
    """Header and frame table of an encapsulated multi-frame DICOM read through a seekable file object (a _RangeFile:
    only the header, the Basic Offset Table item and nothing of the frames is read). Returns {"ds": the dataset without
    pixel data, "pixel_data_offset", "first_item_offset", "offsets", "lengths"}: frame k's item tag is at
    first_item_offset + offsets[k] and its data (lengths[k] bytes) follows the 8-byte item header. Uses the Extended
    Offset Table, else a non-empty Basic Offset Table (lengths None); refuses a file with neither."""
    import struct

    import numpy as np
    import pydicom
    ds = pydicom.dcmread(f, stop_before_pixels=True)
    pos = f.tell()
    f.seek(pos)
    head = f.read(20)
    group, elem = struct.unpack("<HH", head[:4])
    if (group, elem) != (0x7FE0, 0x0010) or head[4:6] not in (b"OB", b"OW") or head[8:12] != b"\xff\xff\xff\xff":
        raise FetchError(f"no encapsulated pixel data element at byte {pos}")
    if struct.unpack("<HH", head[12:16]) != (0xFFFE, 0xE000):
        raise FetchError("no Basic Offset Table item after the pixel data element")
    bot_len = struct.unpack("<I", head[16:20])[0]
    first = pos + 20 + bot_len
    if "ExtendedOffsetTable" in ds:
        offsets = np.frombuffer(ds.ExtendedOffsetTable, "<u8").astype(np.int64)
        lengths = np.frombuffer(ds.ExtendedOffsetTableLengths, "<u8").astype(np.int64)
        if len(offsets) != len(lengths):
            raise FetchError("Extended Offset Table and its lengths differ in size")
    elif bot_len:
        f.seek(pos + 20)
        offsets, lengths = np.frombuffer(f.read(bot_len), "<u4").astype(np.int64), None
    else:
        raise FetchError("neither an Extended nor a Basic Offset Table: frames cannot be located without reading them")
    if int(getattr(ds, "NumberOfFrames", 1) or 1) != len(offsets):
        raise FetchError(f"{len(offsets)} offsets for NumberOfFrames {getattr(ds, 'NumberOfFrames', None)}")
    return {"ds": ds, "pixel_data_offset": pos, "first_item_offset": first, "offsets": offsets, "lengths": lengths}


def tiled_frames(window, cols: int, rows: int, total_cols: int, total_rows: int) -> list[int]:
    """Indices of the TILED_FULL frames (row-major, one focal plane and optical path) that intersect the level-0
    window (x0, y0, x1, y1), half-open and clipped to the total pixel matrix."""
    import math
    ntx, nty = -(-total_cols // cols), -(-total_rows // rows)
    x0, y0 = max(0, int(window[0])), max(0, int(window[1]))
    x1, y1 = min(total_cols, int(math.ceil(window[2]))), min(total_rows, int(math.ceil(window[3])))
    if x1 <= x0 or y1 <= y0:
        return []
    return [ty * ntx + tx for ty in range(y0 // rows, min(nty, (y1 - 1) // rows + 1))
            for tx in range(x0 // cols, min(ntx, (x1 - 1) // cols + 1))]


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def idc_fetch_frames(url: str, out_dir: Path, patient: str, windows, budget=None, fetch=None, size: int | None = None,
                     expect: dict | None = None) -> dict:
    """The level-0 frames of one IDC slide-microscopy instance that intersect the windows, by HTTP range requests on
    the object (header, offset tables, those frames only): each frame item's JPEG stream is written to
    out_dir/frames/<k>.jpg and out_dir/instance.json records the object, the header fields the adapters need and each
    fetched frame's byte range. The header's PatientID must be `patient` (and match `expect` fields, e.g. SOP
    Instance UID); frames on disk are not requested again."""
    side = out_dir / "instance.json"
    meta = json.loads(side.read_text()) if side.exists() else {}
    if meta.get("url") == url and meta.get("PatientID") == patient and \
            all(str(meta.get(k)) == str(v) for k, v in (expect or {}).items()):    # every wanted frame on disk: no request
        want = {k for w in windows for k in tiled_frames(w, meta["Columns"], meta["Rows"], meta["TotalPixelMatrixColumns"],
                                                          meta["TotalPixelMatrixRows"])}
        if all((out_dir / "frames" / f"{k}.jpg").exists() for k in want):
            return {"frames_wanted": len(want), "frames_fetched": 0, "bytes_requested": 0}
    fetch = fetch or _pinned_range(url)
    size = size or _http_size(url)
    counted = {"requested": 0}

    def counting(start: int, end: int) -> bytes:
        counted["requested"] += end - start + 1
        return fetch(start, end)
    tab = dicom_frame_table(_RangeFile(size, _block_reader(counting, size)))
    ds = tab["ds"]
    if str(ds.get("PatientID", "")) != patient:
        raise FetchError(f"{url}: header PatientID {ds.get('PatientID')!r} is not {patient!r}")
    for k, v in (expect or {}).items():
        if str(ds.get(k, "")) != str(v):
            raise FetchError(f"{url}: header {k} {ds.get(k)!r} is not {v!r}")
    ts = str(ds.file_meta.TransferSyntaxUID)
    if ts not in IDC_FRAME_SYNTAXES:
        raise FetchError(f"{url}: transfer syntax {ts} is not a supported frame format")
    if str(ds.get("DimensionOrganizationType", "")) != "TILED_FULL":
        raise FetchError(f"{url}: DimensionOrganizationType {ds.get('DimensionOrganizationType')!r} is not TILED_FULL")
    cols, rows = int(ds.Columns), int(ds.Rows)
    tc, tr = int(ds.TotalPixelMatrixColumns), int(ds.TotalPixelMatrixRows)
    if (-(-tc // cols)) * (-(-tr // rows)) != len(tab["offsets"]):
        raise FetchError(f"{url}: {len(tab['offsets'])} frames for a {tc} x {tr} matrix of {cols} x {rows} tiles "
                         "(several focal planes or optical paths are not supported)")
    want = sorted({k for w in windows for k in tiled_frames(w, cols, rows, tc, tr)})
    frames_dir = out_dir / "frames"
    todo = [k for k in want if not (frames_dir / f"{k}.jpg").exists()]
    offs = [tab["first_item_offset"] + int(tab["offsets"][k]) for k in todo]
    if tab["lengths"] is not None:
        # The standard's lengths exclude the 8-byte item header, but some converters store them including it (IDC v25
        # bonemarrowwsi: offset differences = lengths = item length + 8): request 8 bytes more, clipped at the end of
        # the object, and accept either convention below.
        cnts = [min(8 + int(tab["lengths"][k]), size - o) for k, o in
                zip(todo, (tab["first_item_offset"] + int(tab["offsets"][k]) for k in todo))]
    else:                                                 # Basic Offset Table only: the next item bounds a frame
        nxt = list(tab["offsets"][1:]) + [None]
        cnts = []
        for k in todo:
            if nxt[k] is None:
                raise FetchError(f"{url}: the last frame's length is unknown without an Extended Offset Table")
            cnts.append(int(nxt[k]) - int(tab["offsets"][k]))
    if budget is not None and todo:
        budget(sum(cnts) / 1e9)
    got = _fetch_spans(counting, offs, cnts, gap=1 << 15, max_span=1 << 24)
    import struct
    rec = meta.get("frames") or {}
    for k, o, c, data in zip(todo, offs, cnts, got):
        tag = struct.unpack("<HH", data[:4])
        n = struct.unpack("<I", data[4:8])[0]
        if tab["lengths"] is not None:
            ok_len = n in (int(tab["lengths"][k]), int(tab["lengths"][k]) - 8)
        else:
            ok_len = n == c - 8
        if tag != (0xFFFE, 0xE000) or 8 + n > len(data) or not ok_len:
            raise FetchError(f"{url}: frame {k} at byte {o} is not an item of the expected length")
        jpeg = data[8:8 + n]
        if not jpeg.startswith(b"\xff\xd8") or b"\xff\xd9" not in jpeg[-4:]:
            raise FetchError(f"{url}: frame {k} is not a complete JPEG stream")
        _write_atomic(frames_dir / f"{k}.jpg", jpeg)
        rec[str(k)] = [o + 8, n]
    ps = None
    try:
        ps = [float(v) for v in ds.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].PixelSpacing]
    except (AttributeError, IndexError, KeyError):
        pass
    diag = ds.get("AdmittingDiagnosesDescription")
    diag = [] if diag is None else [str(diag)] if isinstance(diag, str) else [str(v) for v in diag]
    meta.update({
        "url": url, "bytes": size, "PatientID": patient, "SOPInstanceUID": str(ds.get("SOPInstanceUID", "")),
        "SeriesInstanceUID": str(ds.get("SeriesInstanceUID", "")), "ContainerIdentifier": str(ds.get("ContainerIdentifier", "")),
        "ImageType": [str(v) for v in ds.get("ImageType", [])], "TransferSyntaxUID": ts,
        "PhotometricInterpretation": str(ds.get("PhotometricInterpretation", "")),
        "AdmittingDiagnosesDescription": diag, "Rows": rows, "Columns": cols, "TotalPixelMatrixColumns": tc, "TotalPixelMatrixRows": tr,
        "NumberOfFrames": len(tab["offsets"]), "PixelSpacing_mm": ps, "pixel_data_offset": tab["pixel_data_offset"],
        "first_item_offset": tab["first_item_offset"], "offset_table": "extended" if tab["lengths"] is not None else "basic",
        "frames": dict(sorted(rec.items(), key=lambda kv: int(kv[0]))),
        "bytes_requested_total": int(meta.get("bytes_requested_total", 0)) + counted["requested"]})
    _write_atomic(side, json.dumps(meta, indent=0).encode())
    return {"frames_wanted": len(want), "frames_fetched": len(todo), "bytes_requested": counted["requested"]}


def idc_fetch(group_dir: Path, dest: Path, cfg: dict, budget=None, get=_get, curl=_curl, frames=idc_fetch_frames,
              entries: dict | None = None) -> list[Path]:
    """IDC objects of the download group (fetch_config <group>.idc), selected from the pinned metadata before any
    request to the bucket:
    1. whole_series: series of train patients (registry adapter_args.train_patients, identical across the group's
       entries) with a listed SeriesDescription, from the series index; each must be in the pinned manifest with an
       allowed licence. Their objects (small annotation instances, at most max_object_mb each) are written whole to
       dest/<PatientID>/<crdc_series_uuid>/<object>; dest/series.json lists them.
    2. frames: when the plan file (JSON {"patients": {PatientID: [[x0, y0, x1, y1], ...]}}, level-0 px, written by
       the group's adapter module) exists, the level-0 instance of each planned train patient's frames_series (the
       instance index row with ImageType IDC_LEVEL0_TYPE and the smallest PixelSpacing_0) is read by range requests
       (idc_fetch_frames) into dest/<PatientID>/level0/. Without a plan this step is skipped (state file says so).
    Nothing of a validation or test patient, and no series outside the lists, is ever requested."""
    import pyarrow.parquet as pq
    need = [group_dir / cfg[k] for k in ("series_index", "instance_index", "manifest")]
    missing = [p.name for p in need if not p.exists()]
    if missing:
        from data_engine.download import BudgetError
        raise BudgetError(f"idc: metadata refs not downloaded yet ({', '.join(missing)}); rerun after them")
    splits = idc_split_patients(group_dir.name if cfg.get("group") is None else cfg["group"], entries)
    train = splits["train"]
    manifest = idc_manifest_series(need[2].read_text())
    cols = ["collection_id", "PatientID", "Modality", "SeriesDescription", "SeriesInstanceUID", "crdc_series_uuid",
            "license_short_name", "series_size_MB", "instanceCount"]
    rows = pq.read_table(need[0], columns=cols).to_pylist()
    licenses = tuple(cfg.get("licenses") or ("CC BY 4.0",))
    whole = idc_select_series(rows, cfg["collection"], train, cfg.get("whole_series") or [], manifest, licenses)
    state_path = dest / "idc_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    listing = state.get("listing") or {}
    max_obj = float(cfg.get("max_object_mb", 1.0)) * 1e6
    got, series_out = [], []
    for r in whole:
        u = r["crdc_series_uuid"]
        if u not in listing:
            listing[u] = idc_list_series(u, get=get)
        objs = listing[u]
        if not objs or any(not k.startswith(u + "/") or not k.endswith(".dcm") or s > max_obj for k, s in objs):
            raise FetchError(f"idc: series {u} lists unexpected objects {objs[:3]}")
        for key, nbytes in objs:
            out = dest / r["PatientID"] / key
            if not (out.exists() and out.stat().st_size == nbytes):
                curl(f"{IDC_BASE}/{key}", out)
            if out.stat().st_size != nbytes:
                raise FetchError(f"idc: {key} has {out.stat().st_size} bytes, listed {nbytes}")
            got.append(out)
            series_out.append({"PatientID": r["PatientID"], "SeriesDescription": r["SeriesDescription"],
                               "SeriesInstanceUID": r["SeriesInstanceUID"], "crdc_series_uuid": u, "key": key,
                               "bytes": nbytes, "path": out.relative_to(dest).as_posix()})
    state["listing"] = listing
    _write_atomic(dest / "series.json", json.dumps({"collection": cfg["collection"], "series": series_out},
                                                    indent=0).encode())
    fcfg = cfg.get("frames") or {}
    plan_path = group_dir / fcfg["plan"] if fcfg.get("plan") else None
    if plan_path is None or not plan_path.exists():
        state["frames"] = "skipped: no plan file yet"
        _write_atomic(state_path, json.dumps(state, indent=0).encode())
        return got
    plan = json.loads(plan_path.read_text())["patients"]
    bad = sorted(set(plan) - train)
    if bad:
        raise FetchError(f"idc: the frame plan names {len(bad)} non-train patients, e.g. {bad[0]}")
    sm = {r["SeriesInstanceUID"]: r for r in idc_select_series(rows, cfg["collection"], set(plan),
                                                                 fcfg.get("series") or [], manifest, licenses)}
    inst = pq.read_table(group_dir / cfg["instance_index"],
                         columns=["SOPInstanceUID", "SeriesInstanceUID", "ImageType", "PixelSpacing_0", "instance_size",
                                  "crdc_instance_uuid"]).to_pylist()
    level0: dict[str, dict] = {}
    for i in inst:
        s = sm.get(i["SeriesInstanceUID"])
        if s is None or tuple(i.get("ImageType") or ()) != IDC_LEVEL0_TYPE:
            continue
        cur = level0.get(s["PatientID"])
        if cur is None or i["PixelSpacing_0"] < cur["PixelSpacing_0"]:
            level0[s["PatientID"]] = {**i, "crdc_series_uuid": s["crdc_series_uuid"]}
    import threading
    from concurrent.futures import ThreadPoolExecutor
    cap = float(fcfg.get("max_gb", 5.0)) * 1e9
    missing = sorted(set(plan) - set(level0))
    if missing:
        raise FetchError(f"idc: no level-0 instance of patient {missing[0]} in the instance index")
    done = state.get("frames_done") or {}
    if budget is not None and set(plan) - set(done):
        budget(cap / 1e9)                                 # one check for the whole stage (du of raw is slow)
    lock, sent = threading.Lock(), [0]

    def one(pid: str) -> None:
        i = level0[pid]
        key = f"{i['crdc_series_uuid']}/{i['crdc_instance_uuid']}.dcm"
        if sent[0] > cap:
            raise FetchError(f"idc: frame requests passed the {cap / 1e9:.1f} GB cap of fetch_config frames.max_gb")
        res = frames(f"{IDC_BASE}/{key}", dest / pid / "level0", pid, plan[pid], size=int(i["instance_size"]),
                     expect={"SOPInstanceUID": i["SOPInstanceUID"]})
        with lock:
            sent[0] += res["bytes_requested"]
            done[pid] = {"key": key, **res}
            state["frames_done"] = done
            _write_atomic(state_path, json.dumps(state, indent=0).encode())
    with ThreadPoolExecutor(max(1, int(fcfg.get("workers", 1)))) as ex:
        list(ex.map(one, sorted(plan)))
    for pid in sorted(plan):
        got += sorted((dest / pid / "level0" / "frames").glob("*.jpg"))
    state["frames"] = f"done for {len(done)} patients"
    _write_atomic(state_path, json.dumps(state, indent=0).encode())
    return got


def kaggle_archive_log(ref: str, dest: Path) -> dict:
    """What kaggle_fetch recorded about a dataset's archive (file, bytes, sha256, members, archive_deleted, time), read
    from its <owner>__<slug>.done marker for download_log.jsonl. A marker written before 2026-12-01 holds no hash:
    sha256 is then None, never guessed."""
    owner, slug = ref.strip("/").split("/")[:2]
    try:
        m = json.loads((dest / f"{owner}__{slug}.done").read_text())
    except (OSError, ValueError):
        return {}
    rec = {k: m[k] for k in ("file", "bytes", "sha256", "members", "archive_deleted", "time") if k in m}
    rec.setdefault("sha256", None)
    return rec


def run_fetcher(method: str, ref: str, group: str, dest: Path, size_gb: float, budget=None) -> dict:
    """`budget(gb)` raises when gb more would not fit; TCIA charges only the series not yet on disk."""
    cfg = (load_config().get(group) or {}).get(method) or {}
    cap = max(2.0, size_gb * 1.5) * 1e9
    extra: dict = {}
    if method == "osf":
        files = osf_fetch(ref, dest, include=cfg.get("include"), max_bytes=cap)
    elif method == "s3":
        m = re.match(r"s3://([^/]+)/(\S*)", ref)
        if not m:
            raise FetchError(f"bad s3 ref {ref!r}")
        key, glob = m.group(2), None
        if any(ch in key for ch in "*?["):           # a glob ref (s3://bucket/dir/tumor_*.xml): list its folder and keep
            cut = min(key.index(ch) for ch in "*?[" if ch in key)       # only the keys it matches; <group>.s3.prefix
            key, glob = key[:key.rfind("/", 0, cut) + 1], key            # applies to plain refs only
        files = s3_fetch(m.group(1), key if glob else cfg.get("prefix", key), dest, cfg.get("include"), cfg.get("exclude"),
                         cap, tiff_levels=cfg.get("tiff_levels"), include_keys=cfg.get("include_keys"), key_glob=glob)
    elif method == "gdrive" and cfg.get("range_members"):      # listed zip members only (no whole-file download)
        files = gdrive_zip_members(ref, dest, cfg, budget)
    elif method == "kaggle" and ref.startswith("competitions/"):   # selected competition files only, one by one
        if not cfg.get("competition_files"):
            raise FetchError(f"{ref}: competition files are fetched only through fetch_config {group}.kaggle.competition_files")
        files = kaggle_competition_fetch(ref.split("/", 1)[1], dest, cfg["competition_files"], max_bytes=cap,
                                         budget=budget)
    elif method == "kaggle" and cfg.get("split_zip"):          # listed members of a split zip only
        files = kaggle_split_zip_members(ref, dest, cfg, budget)
    elif method == "gdrive":
        files = gdrive_fetch(ref if ref.startswith("http") else f"https://drive.google.com/drive/folders/{ref}", dest,
                             exclude=cfg.get("exclude"))
    elif method == "kaggle":
        files = kaggle_fetch(ref, dest, max_bytes=cap)
        extra = kaggle_archive_log(ref, dest)            # the archive's sha256 and bytes, hashed before its deletion
    elif method == "aspera":
        files = aspera_fetch(ref, dest, cfg.get("include"), cfg.get("exclude"), max_bytes=cap, roots=cfg.get("roots"),
                             receive_dirs=cfg.get("receive_dirs"))
    elif method in ("tcia", "tcia_manifest"):
        cfg = cfg or (load_config().get(group) or {}).get("tcia") or {}
        allow = None
        if cfg.get("series_allowlist"):          # JSON {"series": [{"uid": ...}, ...]} beside fetch_config.yaml
            lst = json.loads((Path(__file__).resolve().parent / cfg["series_allowlist"]).read_text())
            allow = {s["uid"] for s in lst["series"]}
        files = tcia_fetch(ref, dest, cfg.get("collection"), cfg.get("modality"), max_bytes=cap, budget=budget,
                           allow_uids=allow, workers=int(cfg.get("workers") or 6))   # <group>.tcia.workers: series in flight
    elif method == "idc":
        if ref.rstrip("/") != f"s3://{IDC_BUCKET}" or not cfg:
            raise FetchError(f"idc: unsupported ref {ref!r} or no fetch_config {group}.idc block")
        files = idc_fetch(dest.parent.parent, dest, cfg, budget)
    else:
        raise FetchError(f"no fetcher for method {method!r}")
    return {"ref": ref, "method": method, "items": len(files), **extra}
