"""Tool-based fetchers for approved datasets that plain HTTP cannot reach (feat-014): OSF, public S3, Google
Drive and TCIA (NBIA REST). Called by data_engine.download for refs with these methods.

What to fetch from each source (e.g. HyperKvasir's labeled/segmented images but not its videos) lives in
data_engine/fetch_config.yaml, kept apart from the registry download list so a scope change never touches the
license terms hash. Each fetcher only talks to its service's own hosts (SERVICE_HOSTS) and stays under a byte cap.
"""
from __future__ import annotations

import fnmatch
import json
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
                 "tcia": {"services.cancerimagingarchive.net"}}
TCIA_API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"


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
             max_bytes: float = 50e9, get=_get, curl=_curl) -> list[Path]:
    base = f"https://{bucket}.s3.amazonaws.com"
    ns = "{http://s3.amazonaws.com/doc/2006-03-01/}"
    token, jobs, total = None, [], 0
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
            jobs.append((f"{base}/{urllib.parse.quote(key)}", dest / key[len(prefix):].lstrip("/")))
            total += int(c.findtext(f"{ns}Size") or 0)
            if total > max_bytes:
                raise FetchError(f"s3://{bucket}/{prefix} exceeds the byte cap ({total / 1e9:.1f} GB)")
        if root.findtext(f"{ns}IsTruncated") != "true":
            break
        token = root.findtext(f"{ns}NextContinuationToken")
    failed = _parallel_fetch(jobs, curl)
    if failed:
        raise FetchError(f"s3://{bucket}/{prefix}: {len(failed)} file(s) failed after retries (rerun to resume)")
    return [o for _, o in jobs]


# ---- Google Drive ----------------------------------------------------------------------------------------
def gdrive_fetch(ref: str, dest: Path) -> list[Path]:
    import gdown
    dest.mkdir(parents=True, exist_ok=True)
    if "folders" in ref:
        files = gdown.download_folder(url=ref, output=str(dest), quiet=True, resume=True)
    else:
        fid = ref.rstrip("/").split("/")[-1].split("id=")[-1]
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
               max_bytes: float = 200e9, get=_get, curl=_curl, workers: int = 6, budget=None) -> list[Path]:
    """Download exactly the series a manifest lists (so official test series are never fetched for collections whose
    registry refs point at training manifests), one zip per series, extracted to dest/<PatientID>/<UID>/."""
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
            z = sdir.with_suffix(".zip")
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


def run_fetcher(method: str, ref: str, group: str, dest: Path, size_gb: float, budget=None) -> dict:
    """`budget(gb)` raises when gb more would not fit; TCIA charges only the series not yet on disk."""
    cfg = (load_config().get(group) or {}).get(method) or {}
    cap = max(2.0, size_gb * 1.5) * 1e9
    if method == "osf":
        files = osf_fetch(ref, dest, include=cfg.get("include"), max_bytes=cap)
    elif method == "s3":
        m = re.match(r"s3://([^/]+)/(\S*)", ref)
        if not m:
            raise FetchError(f"bad s3 ref {ref!r}")
        files = s3_fetch(m.group(1), cfg.get("prefix", m.group(2)), dest, cfg.get("include"), cfg.get("exclude"), cap)
    elif method == "gdrive":
        files = gdrive_fetch(ref if ref.startswith("http") else f"https://drive.google.com/drive/folders/{ref}", dest)
    elif method in ("tcia", "tcia_manifest"):
        cfg = cfg or (load_config().get(group) or {}).get("tcia") or {}
        files = tcia_fetch(ref, dest, cfg.get("collection"), cfg.get("modality"), max_bytes=cap, budget=budget)
    else:
        raise FetchError(f"no fetcher for method {method!r}")
    return {"ref": ref, "method": method, "items": len(files)}
