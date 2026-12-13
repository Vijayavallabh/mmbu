"""PTB thin smears (registry ptb_thin_smear_parasites, download_group ptb_rtdetr): direct placement of the five parts of
Plasmodium-v1.zip from Zenodo record 8358829 into raw/ptb_rtdetr/_downloads/, AFTER the ledger stamp.

  uv run python -m data_engine.fetch_lists.ptb_rtdetr_zenodo place --dry-run   # the plan (approved row, live record)
  uv run python -m data_engine.fetch_lists.ptb_rtdetr_zenodo place             # fetch, verify and place the parts
  uv run python -m data_engine.fetch_lists.ptb_rtdetr_zenodo place-hf --revision <40-hex sha> [--prefix <dir>/]
                                                    # route 2: the user's download, mirrored to the user's HF repo

zenodo.org answered this server's standard path (curl's default user agent, as data_engine.download.fetch_http) with
HTTP 403 'unusual traffic from your network' at 13:57-14:06 on 2026-12-13, while it answered a request with another
user agent. Getting past that block by switching the user agent was ruled out on 2026-11-27 (progress.md 14:51, and
fetch_http's comment), so `place` stops at the first HTTP error (HostBlocked) and never changes the user agent; while
the block lasts, the parts come from a person on another network: scp into _downloads/ (then `download --local`
checks them against fetch_config ptb_rtdetr.extract.split_zip) or the user's HF mirror (`place-hf`).

Route (coordinator, 2026-12-13): the registry was written when zenodo.org refused this server (HTTP 403 'unusual
traffic', 2026-11-26 and 2026-12-04), so the entry's only ref is 'manual' (a person's download of RECORD_URL). The
coordinator's checks at 13:49 on 2026-12-13 (record API 200; a 1 KB range read of .005, 206, discarded) were sent with
a non-default user agent, which the policy of 2026-11-27 rules out; they are on the disclosure list (progress.md,
2026-12-13), and the standard path still answers 403. The server fetch asked for on that basis is kept as `place`,
which works only while zenodo.org answers the standard path, from the record the stamp
of 2026-12-07 approved and under the conditions of its stamp line: only the training images are extracted (validation
members excluded), never the 170-smear test set and never the model weights (models.zip is never requested), the file
names and md5 recorded at placement. The entry's download refs are NOT edited: they feed the ledger terms_hash, so an
edit there would clear the stamp. The record's file list lives here (RECORD_FILES, the record API of 2026-12-13, the
same list the user pasted), in fetch_config ptb_rtdetr.extract.split_zip and in the entry's notes.

Guards, in this order: assert_dataset_not_excluded (the entry's name); assert_dataset_approved (approved ledger row,
terms_hash unchanged); the entry's download group, DOI and manual ref must be this record's; the live record (API) must
be record 8358829, doi 10.5281/zenodo.8358829, version 1.0, licence cc-by-4.0, open access and published, with exactly
the files of RECORD_FILES (names, bytes, md5) - anything else stops the placement before any request for a file; every
URL is RECORD_URL/files/<part>?download=1 on zenodo.org for a part of PARTS (models.zip and any other name are refused);
assert_not_quarantined on the drop folder and every file; check_budget (raw staging budget and >= 300 GB free on /home)
for the bytes still to fetch. Each part is fetched with data_engine.download.fetch_http (curl, its default user agent,
-C - resume: an interrupted run continues from the .part file) into the hidden staging folder _downloads/.zenodo_staging/
(data_engine.download.manual_files never lists it); its bytes and md5 are checked against the record and its sha256
computed in the same pass, then it is moved to _downloads/<name>; a copy that fails is deleted. One download_log.jsonl
line per part and attempt (method zenodo_direct_placement: record id, url, bytes, md5, sha256).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

ENTRY = "ptb_thin_smear_parasites"
GROUP = "ptb_rtdetr"
RECORD_ID = 8358829
DOI = "10.5281/zenodo.8358829"
RECORD_URL = "https://zenodo.org/records/8358829"         # the entry's manual ref: the record the stamp approved
API_URL = "https://zenodo.org/api/records/8358829"
VERSION, LICENCE = "1.0", "cc-by-4.0"
METHOD = "zenodo_direct_placement"
# The record's files: record API https://zenodo.org/api/records/8358829 read 2026-12-13 13:52 (published 2023-09-26,
# record revision 2); the same names, bytes and md5 as the record page the user pasted. name -> (bytes, md5)
RECORD_FILES = {
    "models.zip": (411568219, "223f32ecb572016828cff3b361ee2522"),
    "Plasmodium-v1.zip.001": (10485760000, "de5ed551ac2162c2574b13c6b25d7444"),
    "Plasmodium-v1.zip.002": (10485760000, "76cbc00b44810cf3c02251636cb94331"),
    "Plasmodium-v1.zip.003": (10485760000, "8702a650475d13a2c7a301499f1184a3"),
    "Plasmodium-v1.zip.004": (10485760000, "06b97fd08051a9ce831bcf4e0860be06"),
    "Plasmodium-v1.zip.005": (2462723333, "9c7337d7e7471d5e1bd84988396cecb8"),
}
NEVER = {"models.zip": "the study's YOLOv5 / RT-DETR model weights (stamp line: never the models)"}
PARTS = {k: v for k, v in RECORD_FILES.items() if k not in NEVER}
# the smallest part first: the end of a split zip holds its central directory, so the member list can be read early
ORDER = ["Plasmodium-v1.zip.005", "Plasmodium-v1.zip.001", "Plasmodium-v1.zip.002", "Plasmodium-v1.zip.003",
         "Plasmodium-v1.zip.004"]
STAGE = ".zenodo_staging"
MAX_ATTEMPTS = 8                                          # curl runs per part (each resumes from the .part file)
# Route 2 (place_hf): the user's download from another network, mirrored to the user's HF dataset repo
HF_REPO = "jvv7/mmbu-user"
HF_METHOD = "hf_mirror_placement"
HF_STAGE = ".hf_staging"


def url_for(name: str) -> str:
    """The download URL of a part; any other name (models.zip above all) is refused."""
    from data_engine.guard import ComplianceError
    if name in NEVER:
        raise ComplianceError(f"{name}: never downloaded ({NEVER[name]})")
    if name not in PARTS:
        raise ComplianceError(f"{name}: not a part of Plasmodium-v1.zip in record {RECORD_ID}")
    return f"{RECORD_URL}/files/{name}?download=1"


def check_entry(entry: dict) -> None:
    """The entry names this record: download group, source DOI and the approved manual ref."""
    from data_engine.guard import ComplianceError
    src = entry["source"]
    refs = src.get("download", [])
    if (src.get("download_group") or entry["id"]) != GROUP:
        raise ComplianceError(f"{entry['id']}: download group {src.get('download_group')!r} is not {GROUP!r}")
    if not str(src.get("url", "")).lower().endswith(DOI):
        raise ComplianceError(f"{entry['id']}: source url {src.get('url')!r} is not doi:{DOI}")
    if not any(r.get("method") == "manual" and str(r.get("ref")).rstrip("/") == RECORD_URL for r in refs):
        raise ComplianceError(f"{entry['id']}: no approved ref names {RECORD_URL}")


def check_url(url: str) -> str:
    """The part a URL fetches; refuses any URL that is not RECORD_URL/files/<part>?download=1 over https."""
    from data_engine.guard import ComplianceError
    u = urlparse(url)
    name = u.path.rsplit("/", 1)[-1]
    if (u.scheme, u.netloc.lower(), u.path, u.query) != ("https", "zenodo.org", f"/records/{RECORD_ID}/files/{name}",
                                                          "download=1") or url != url_for(name):
        raise ComplianceError(f"{url}: not a part URL of Zenodo record {RECORD_ID}")
    return name


def check_record(rec: dict) -> list[str]:
    """Problems of the live record API answer against the registered record ([] when it matches)."""
    meta = rec.get("metadata") or {}
    out = []
    if rec.get("id") != RECORD_ID or str(rec.get("doi", "")).lower() != DOI:
        out.append(f"record {rec.get('id')} / doi {rec.get('doi')}, expected {RECORD_ID} / {DOI}")
    if str(meta.get("version")) != VERSION:
        out.append(f"version {meta.get('version')!r}, expected {VERSION!r}")
    if (meta.get("license") or {}).get("id") != LICENCE:
        out.append(f"licence {(meta.get('license') or {}).get('id')!r}, expected {LICENCE!r}")
    if meta.get("access_right") != "open" or rec.get("status") != "published":
        out.append(f"access {meta.get('access_right')!r} / status {rec.get('status')!r}, expected 'open' / 'published'")
    files = {}
    for f in rec.get("files") or []:
        algo, _, digest = str(f.get("checksum", "")).partition(":")
        files[f.get("key")] = (int(f.get("size", -1)), digest.lower() if algo == "md5" else None)
    if files != RECORD_FILES:
        diff = sorted(k for k in set(files) | set(RECORD_FILES) if files.get(k) != RECORD_FILES.get(k))
        out.append(f"the record's files differ from RECORD_FILES: {diff}")
    return out


def hash_file(path: Path, chunk: int = 1 << 24) -> tuple[str, str]:
    """(md5, sha256) of a file in one pass."""
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            md5.update(block)
            sha.update(block)
    return md5.hexdigest(), sha.hexdigest()


class HostBlocked(RuntimeError):
    """zenodo.org refuses this server (e.g. HTTP 403 'unusual traffic from your network'). Never answered by switching the
    user agent (progress.md 2026-11-27 14:51, data_engine.download.fetch_http): a person fetches the files from another
    network and they are ingested with --local."""


def _record_api() -> dict:
    """The record API answer, read with curl's default user agent (the request fetch_http makes)."""
    r = subprocess.run(["curl", "-sSL", "--retry", "3", "--retry-delay", "10", "-w", "\n%{http_code}", API_URL],
                       capture_output=True, check=True)
    body, _, status = r.stdout.rpartition(b"\n")
    if status.strip() != b"200":
        raise HostBlocked(f"{API_URL} answered HTTP {status.decode().strip()} ({len(body)} bytes"
                          f"{', unusual traffic' if b'unusual traffic' in body else ''}); nothing is fetched and no other "
                          "user agent is tried")
    return json.loads(body)


def _placed_lines(root: Path) -> dict[str, dict]:
    """The latest successful placement line per part in raw/<group>/download_log.jsonl (either route)."""
    log = root / "download_log.jsonl"
    out: dict[str, dict] = {}
    if log.is_file():
        for x in log.read_text().splitlines():
            line = json.loads(x) if x.strip() else {}
            if line.get("method") in (METHOD, HF_METHOD) and line.get("placed"):
                out[line["file"]] = line
    return out


def _in_place(final: Path, line: dict | None) -> bool:
    """A part already placed by an earlier run: same bytes and modification time as its placement line, whose md5 is the
    record's (no second hash of a 10 GB file)."""
    if line is None or not final.is_file():
        return False
    st = final.stat()
    name = final.name
    return (line.get("bytes") == st.st_size == PARTS[name][0] and line.get("mtime_ns") == st.st_mtime_ns
            and line.get("md5") == PARTS[name][1])


def place(raw_root: Path | None = None, dry_run: bool = False, workers: int = 2, ledger: dict | None = None,
          entries: dict | None = None, api=None, fetch=None, sleep=time.sleep) -> dict:
    """Place the parts (module docstring). api() -> the record API answer and fetch(url, out) -> writes out (through
    out.with_name(out.name + '.part'), resumable) default to the network; tests pass fakes."""
    from data_engine.download import RAW, check_budget, fetch_http
    from data_engine.guard import ComplianceError, assert_dataset_not_excluded, assert_not_quarantined
    from data_engine.registry.ledger import assert_dataset_approved, load_entries, load_ledger
    entries = load_entries() if entries is None else entries
    ledger = load_ledger() if ledger is None else ledger
    entry = entries[ENTRY]
    assert_dataset_not_excluded(entry["name"])
    assert_dataset_approved(ENTRY, ledger, entries)
    check_entry(entry)
    record = (api or _record_api)()
    problems = check_record(record)
    if problems:
        raise ComplianceError(f"Zenodo record {RECORD_ID} differs from the registered file list: {problems}; nothing is "
                              "fetched")
    checked = time.strftime("%Y-%m-%dT%H:%M:%S")
    root = Path(raw_root or RAW) / GROUP
    drop, stage = root / "_downloads", root / "_downloads" / STAGE
    assert_not_quarantined(drop)
    done = _placed_lines(root)
    todo = [n for n in ORDER if not _in_place(drop / n, done.get(n))]
    partial = {n: (stage / f"{n}.part").stat().st_size for n in todo if (stage / f"{n}.part").is_file()}
    summary = {"record": RECORD_ID, "record_checked": checked, "parts": len(PARTS), "to_fetch": todo,
               "bytes_to_fetch": sum(PARTS[n][0] - partial.get(n, 0) for n in todo), "resumable_bytes": partial,
               "dry_run": dry_run}
    if dry_run or not todo:
        return {**summary, "placed": [], "rejected": {}}
    check_budget(summary["bytes_to_fetch"] / 1e9, Path(raw_root or RAW))
    stage.mkdir(parents=True, exist_ok=True)
    fetch = fetch or fetch_http
    lock = threading.Lock()
    blocked: list[str] = []                                # set by the first HTTP error: no further request is made

    def one(name: str) -> tuple[str, list[str]]:
        size, md5_want = PARTS[name]
        url = url_for(name)
        check_url(url)
        out, final = stage / name, drop / name
        t0, started = time.time(), time.strftime("%Y-%m-%dT%H:%M:%S")
        line: dict = {}
        problems: list[str] = []
        try:
            assert_not_quarantined(out)
            if final.is_file():                            # a copy without a matching placement line is checked again
                os.replace(final, out)
            attempts = 0
            while not out.is_file():
                part = out.with_name(out.name + ".part")
                if part.is_file() and part.stat().st_size > size:
                    part.unlink()                          # longer than the record's file: start over
                if part.is_file() and part.stat().st_size == size:
                    part.rename(out)                       # complete before an interruption: verified below
                    break
                if blocked:
                    raise HostBlocked(f"not requested: {blocked[0]}")
                try:
                    fetch(url, out)
                except subprocess.CalledProcessError as e:
                    if e.returncode == 22:                 # an HTTP error (403 'unusual traffic', 404, ...): stop, no retry
                        blocked.append(f"{name}: HTTP error (curl exit 22); no retry and no other user agent")
                        raise HostBlocked(blocked[-1]) from e
                    attempts += 1
                    if attempts >= MAX_ATTEMPTS:
                        raise
                    sleep(min(300, 30 * attempts))         # a transient network error: resume from the .part file
                    line.setdefault("retries", []).append(f"curl exit {e.returncode}")
            got = out.stat().st_size
            md5, sha256 = hash_file(out)
            if got != size:
                problems.append(f"{got} bytes, the record lists {size}")
            if md5 != md5_want:
                problems.append(f"md5 {md5}, the record lists {md5_want}")
            line.update(bytes=got, md5=md5, sha256=sha256)
            if problems:
                out.unlink(missing_ok=True)                # a failed copy is deleted; the next run fetches it again
            else:
                os.replace(out, final)
                line["mtime_ns"] = final.stat().st_mtime_ns
        except Exception as e:                             # noqa: BLE001 - one failed part must not stop the others
            problems.append(f"{type(e).__name__}: {str(e)[:300]}")
        rec = {"dataset_id": ENTRY, "entries": [ENTRY], "group": GROUP, "method": METHOD, "record_id": RECORD_ID,
               "doi": DOI, "record_version": VERSION, "record_licence": LICENCE, "record_checked": checked,
               "url": url, "file": name, "md5_record": md5_want, "bytes_record": size, **line,
               "placed": not problems, "problems": problems, "started": started,
               "seconds": round(time.time() - t0, 1), "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "note": "a part of the split archive Plasmodium-v1.zip, fetched by the server from Zenodo record 8358829 "
                       "after the stamp of 2026-12-07 (route of 2026-12-13: zenodo.org answers this server again); "
                       "bytes and md5 checked against the record API (fetch_lists/ptb_rtdetr_zenodo.py)"}
        with lock:
            root.mkdir(parents=True, exist_ok=True)
            with open(root / "download_log.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
        return name, problems

    placed, rejected = [], {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for name, problems in ex.map(one, todo):
            if problems:
                rejected[name] = problems
            else:
                placed.append(name)
    if stage.is_dir() and not any(stage.iterdir()):
        stage.rmdir()
    return {**summary, "placed": placed, "rejected": rejected}


def _hf_meta(repo: str, revision: str, paths: list[str]) -> dict[str, dict]:
    """{repo path: {bytes, lfs_sha256}} from HfApi.get_paths_info at the revision (no file content)."""
    from huggingface_hub import HfApi
    out = {}
    for r in HfApi().get_paths_info(repo, paths, repo_type="dataset", revision=revision):
        lfs = getattr(r, "lfs", None)
        out[r.path] = {"bytes": r.size, "lfs_sha256": lfs.sha256 if lfs else None}
    return out


def _hf_visibility(repo: str, revision: str) -> str:
    from huggingface_hub import HfApi
    return "private" if HfApi().dataset_info(repo, revision=revision).private else "public"


def place_hf(revision: str, repo: str = HF_REPO, prefix: str = "", raw_root: Path | None = None, dry_run: bool = False,
             workers: int = 2, ledger: dict | None = None, entries: dict | None = None, meta=None, fetch=None,
             visibility=None) -> dict:
    """Route 2, the route the entry prescribes while zenodo.org refuses this server: the user downloads the five parts
    from another network and uploads them to the user's HF dataset repo as <prefix><part name>; they are placed only from
    a pinned revision (a full commit sha). Gates as place(), except that the live record is not asked (zenodo.org does not
    answer): the parts are checked against RECORD_FILES (the record API of 2026-12-13, the list the user pasted). Then
    guard.assert_allowed_hf_repo; each part's LFS size must be the record's before it is requested (models.zip never is);
    after hf_hub_download into the hidden staging folder _downloads/.hf_staging/ its bytes and md5 must be the record's
    and its sha256 the LFS sha256, then it is moved to _downloads/<name>. One download_log.jsonl line per part (method
    hf_mirror_placement, with repo, revision and the repo's visibility). meta(paths), fetch(path, stage) -> local file and
    visibility() default to the Hub; tests pass fakes."""
    import re
    import shutil
    from data_engine.download import RAW, check_budget
    from data_engine.guard import ComplianceError, assert_allowed_hf_repo, assert_dataset_not_excluded, assert_not_quarantined
    from data_engine.registry.ledger import assert_dataset_approved, load_entries, load_ledger
    if not re.fullmatch(r"[0-9a-f]{40}", str(revision)):
        raise ComplianceError(f"place_hf needs a pinned revision (a full 40-hex commit sha), not {revision!r}")
    if prefix and (prefix.startswith("/") or ".." in Path(prefix).parts or not prefix.endswith("/")):
        raise ComplianceError(f"prefix must be a relative folder ending in '/': {prefix!r}")
    entries = load_entries() if entries is None else entries
    ledger = load_ledger() if ledger is None else ledger
    entry = entries[ENTRY]
    assert_dataset_not_excluded(entry["name"])
    assert_dataset_approved(ENTRY, ledger, entries)
    check_entry(entry)
    assert_allowed_hf_repo(repo, purpose="train")
    paths = {name: f"{prefix}{name}" for name in ORDER}
    info = (meta or (lambda ps: _hf_meta(repo, revision, ps)))(list(paths.values()))
    bad = [f"{p}: {info.get(p)}" for n, p in paths.items()
           if (info.get(p) or {}).get("bytes") != PARTS[n][0] or not (info.get(p) or {}).get("lfs_sha256")]
    if bad:
        raise ComplianceError(f"the mirror's files at {revision[:12]} are not the record's parts (LFS size): {bad}; "
                              "nothing is fetched")
    root = Path(raw_root or RAW) / GROUP
    drop, stage = root / "_downloads", root / "_downloads" / HF_STAGE
    assert_not_quarantined(drop)
    done = _placed_lines(root)
    todo = [n for n in ORDER if not _in_place(drop / n, done.get(n))]
    summary = {"repo": repo, "revision": revision, "parts": len(PARTS), "to_fetch": todo,
               "bytes_to_fetch": sum(PARTS[n][0] for n in todo), "dry_run": dry_run}
    if dry_run or not todo:
        return {**summary, "placed": [], "rejected": {}}
    check_budget(summary["bytes_to_fetch"] / 1e9, Path(raw_root or RAW))
    vis = (visibility or (lambda: _hf_visibility(repo, revision)))()
    if fetch is None:
        def fetch(path, where):
            from huggingface_hub import hf_hub_download
            return hf_hub_download(repo, path, repo_type="dataset", revision=revision, local_dir=where)
    stage.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def one(name: str) -> tuple[str, list[str]]:
        size, md5_want = PARTS[name]
        path, final = paths[name], drop / name
        lfs = info[path]["lfs_sha256"]
        t0, started = time.time(), time.strftime("%Y-%m-%dT%H:%M:%S")
        line: dict = {}
        problems: list[str] = []
        try:
            got = Path(fetch(path, stage))
            assert_not_quarantined(got)
            n_bytes = got.stat().st_size
            md5, sha256 = hash_file(got)
            if n_bytes != size:
                problems.append(f"{n_bytes} bytes, the record lists {size}")
            if md5 != md5_want:
                problems.append(f"md5 {md5}, the record lists {md5_want}")
            if sha256 != lfs:
                problems.append(f"sha256 {sha256}, the mirror's LFS sha256 is {lfs}")
            line.update(bytes=n_bytes, md5=md5, sha256=sha256)
            if problems:
                got.unlink(missing_ok=True)
            else:
                final.unlink(missing_ok=True)
                os.replace(got, final)
                line["mtime_ns"] = final.stat().st_mtime_ns
        except Exception as e:                             # noqa: BLE001 - one failed part must not stop the others
            problems.append(f"{type(e).__name__}: {str(e)[:300]}")
        rec = {"dataset_id": ENTRY, "entries": [ENTRY], "group": GROUP, "method": HF_METHOD, "repo": repo,
               "revision": revision, "repo_visibility_at_placement": vis, "repo_path": path, "lfs_sha256": lfs,
               "record_id": RECORD_ID, "file": name, "md5_record": md5_want, "bytes_record": size, **line,
               "placed": not problems, "problems": problems, "started": started,
               "seconds": round(time.time() - t0, 1), "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "note": "a part of the split archive Plasmodium-v1.zip of Zenodo record 8358829, the user's download "
                       "mirrored to the user's HF repo, placed after the stamp of 2026-12-07 from the pinned revision; "
                       "bytes and md5 checked against the record's list, sha256 against the LFS sha256 "
                       "(fetch_lists/ptb_rtdetr_zenodo.py place-hf)"}
        with lock:
            with open(root / "download_log.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
        return name, problems

    placed, rejected = [], {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for name, problems in ex.map(one, todo):
            if problems:
                rejected[name] = problems
            else:
                placed.append(name)
    if not rejected:                                       # kept otherwise: hf_hub_download resumes its .incomplete files
        shutil.rmtree(stage, ignore_errors=True)
    return {**summary, "placed": placed, "rejected": rejected}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m data_engine.fetch_lists.ptb_rtdetr_zenodo")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("place", help="fetch, verify and place the five parts (approved ledger row only)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    h = sub.add_parser("place-hf", help="place the parts from the user's HF mirror at a pinned revision (route 2)")
    h.add_argument("--revision", required=True)
    h.add_argument("--repo", default=HF_REPO)
    h.add_argument("--prefix", default="")
    h.add_argument("--dry-run", action="store_true")
    h.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    if a.cmd == "place-hf":
        res = place_hf(a.revision, repo=a.repo, prefix=a.prefix, dry_run=a.dry_run, workers=a.workers)
        print(json.dumps(res, indent=1))
        return 1 if res["rejected"] else 0
    try:
        res = place(dry_run=a.dry_run, workers=a.workers)
    except HostBlocked as e:
        print(json.dumps({"blocked": str(e), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
        return 2
    print(json.dumps(res, indent=1))
    return 1 if res["rejected"] else 0


if __name__ == "__main__":
    sys.exit(main())
