"""Dataset for Fetus Framework (Mendeley Data n2rbrb9t4f, version 1, CC BY 4.0): the list of the files the registry
entries use (fetus_framework_files.json, next to this module) and their placement from Mendeley Data, which runs only
AFTER the ledger stamp.

  uv run python -m data_engine.fetch_lists.fetus_framework_files build            # API metadata only -> the JSON list
  uv run python -m data_engine.fetch_lists.fetus_framework_files place --dry-run  # the plan (needs an approved row)
  uv run python -m data_engine.fetch_lists.fetus_framework_files place            # places the files (approved rows only)

Why a list and not download refs: the release is 1,685 single files (Mendeley serves no folder archive, and its 'Download
All' zip, which would hold the test folders too, answered HTTP 502 on 2026-12-04), and 1,371 per-file refs in a registry
entry make its ledger row's download_refs cell larger than the csv module's field limit (131,072 characters), which every
ledger reader would then fail on. The registry entries (fetus_framework_plane, fetus_framework_structures; download_group
fetus_framework) carry one 'manual' ref that points here.

Release layout (public API https://data.mendeley.com/public-api/datasets/n2rbrb9t4f and its folders listing; build reads
them): 1,684 RGB PNG frames <n>.png with globally unique numbers in seven folders, and ObjectDetection.xlsx at the root.
  Set1-Training&Validation Sets CNN/Standard                        0 - 811
  Set2-Training&Validation Sets ANN Scoring system/Standard         812 - 1060
  Set2-Training&Validation Sets ANN Scoring system/Non-standard     1061 - 1371
  External Test Set/Standard 1372 - 1435, Non-standard 1436 - 1527  (Longhua branch; official test set)
  Internal Test Set/Standard 1528 - 1599, Non-standard 1600 - 1683  (official test set)
Listed: the 1,371 frames of the three training folders except 1290.png, which is byte-identical to the internal test
frame 1660.png (equal sha256 in the API) and is never fetched, and ObjectDetection.xlsx (fetus_framework_structures
only). Never listed or requested: any file of the two test sets. build raises when the record's version, folder names,
frame numbers, counts or the test copy differ from the registration (2026-12-04).

place: a file is placed only for an entry whose ledger row is approved (assert_download_allowed with the file's URL,
which also checks the host against the entry's allowlist), after the guards (assert_dataset_not_excluded,
assert_not_quarantined, check_budget). Each listed file is fetched from its public-files URL (a redirect to Mendeley's
public S3 bucket; no other redirect target is accepted) into a hidden staging folder; its size and sha256 are checked
against the list before it is moved to raw/fetus_framework/_downloads/<name>; a file that fails is deleted. One
download_log.jsonl line per file (method mendeley_file_placement). `data_engine.download --local <entry>` then hashes and
logs the placed files, as for the other placed groups.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATASET = "n2rbrb9t4f"
VERSION = 1
GROUP = "fetus_framework"
OUT = Path(__file__).with_name("fetus_framework_files.json")
PLANE, STRUCTURES = "fetus_framework_plane", "fetus_framework_structures"
ENTRIES = (PLANE, STRUCTURES)
API = f"https://data.mendeley.com/public-api/datasets/{DATASET}"
FILE_URL = "https://data.mendeley.com/public-files/datasets/" + DATASET + "/files/{}/file_downloaded"
STORAGE_HOST = "prod-dcd-datasets-public-files-eu-west-1.s3.eu-west-1.amazonaws.com"
ROOT = "Dataset for Fetus Framework"
WORKBOOK = "ObjectDetection.xlsx"
TRAIN = {"Set1-Training&Validation Sets CNN/Standard": (0, 811),
         "Set2-Training&Validation Sets ANN Scoring system/Standard": (812, 1060),
         "Set2-Training&Validation Sets ANN Scoring system/Non-standard": (1061, 1371)}
TEST = {"External Test Set/Standard": (1372, 1435), "External Test Set/Non-standard": (1436, 1527),
        "Internal Test Set/Standard": (1528, 1599), "Internal Test Set/Non-standard": (1600, 1683)}
TEST_COPIES = {"1290.png": "1660.png"}                  # training frame -> the test frame with the same sha256
FRAME = re.compile(r"^(?P<n>\d+)\.png$")
USER_AGENT = "mmbu-data-engine"


def _get_json(url: str, attempts: int = 5):
    """GET a JSON document; Mendeley's edge answers HTTP 502 now and then (2026-12-04), so 5xx answers are retried."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    for i in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code < 500 or i == attempts - 1:
                raise
            time.sleep(5 * (i + 1))


def entries_of(name: str) -> list[str]:
    """The registry entries that use a listed file: the workbook only the structures entry, a frame both."""
    return [STRUCTURES] if name == WORKBOOK else [PLANE, STRUCTURES]


def folder_of(name: str) -> str:
    """The release folder of a listed file ('' for the workbook at the dataset root)."""
    if name == WORKBOOK:
        return ""
    n = int(FRAME.match(name)["n"])
    return next(p for p, (lo, hi) in TRAIN.items() if lo <= n <= hi)


def folder_paths(folders: list[dict]) -> dict[str, str]:
    """{folder id: path below the dataset's root folder} from the API's folders listing."""
    by = {f["id"]: f for f in folders}
    out = {}
    for fid in by:
        parts, cur = [], fid
        while cur in by:
            parts.append(by[cur]["name"])
            cur = by[cur].get("parent_id")
        parts.reverse()
        if parts[0] != ROOT:
            raise ValueError(f"folder {parts} is not below {ROOT!r}")
        out[fid] = "/".join(parts[1:])
    return out


def select(record: dict, folders: list[dict]) -> dict:
    """The list (module docstring) from the API record and folders listing; layout drift raises ValueError."""
    if record.get("id") != DATASET or int(record.get("version", 0)) != VERSION:
        raise ValueError(f"record {record.get('id')} version {record.get('version')}, registered {DATASET} v{VERSION}")
    paths = folder_paths(folders)
    files, tests, sha_of = [], Counter(), {}
    for f in record["files"]:
        cd = f["content_details"]
        path = paths.get(f.get("folder_id"), "") if f.get("folder_id") else ""
        name = f["filename"]
        sha_of[name] = cd["sha256_hash"]
        if name == WORKBOOK and not path:
            files.append({"name": name, "file_id": f["id"], "bytes": int(f["size"]), "sha256": cd["sha256_hash"]})
            continue
        m = FRAME.match(name)
        if not m:
            raise ValueError(f"unexpected file {path}/{name}")
        n = int(m["n"])
        if path in TEST:
            lo, hi = TEST[path]
            if not lo <= n <= hi:
                raise ValueError(f"test frame {name} outside {path} {TEST[path]}")
            tests[path] += 1
            continue
        if path not in TRAIN or not TRAIN[path][0] <= n <= TRAIN[path][1]:
            raise ValueError(f"frame {name} in folder {path!r} is outside the registered training ranges")
        if name in TEST_COPIES:
            continue
        files.append({"name": name, "file_id": f["id"], "bytes": int(f["size"]), "sha256": cd["sha256_hash"]})
    for copy_name, test_name in TEST_COPIES.items():
        if sha_of.get(copy_name) is None or sha_of.get(copy_name) != sha_of.get(test_name):
            raise ValueError(f"{copy_name} is no longer a byte copy of the test frame {test_name}")
    want = {n for lo, hi in TRAIN.values() for n in range(lo, hi + 1)} - {int(k[:-4]) for k in TEST_COPIES}
    got = {int(f["name"][:-4]) for f in files if f["name"] != WORKBOOK}
    if got != want or sum(f["name"] == WORKBOOK for f in files) != 1:
        raise ValueError(f"training frames differ from the registration: {sorted(got ^ want)[:5]}")
    if dict(tests) != {p: hi - lo + 1 for p, (lo, hi) in TEST.items()}:
        raise ValueError(f"test folders changed: {dict(tests)}")
    files.sort(key=lambda r: (r["name"] != WORKBOOK, int(r["name"][:-4]) if r["name"] != WORKBOOK else -1))
    names = [f["name"] for f in files]
    return {"dataset": DATASET, "version": VERSION, "api": API, "record_modified_on": record.get("modified_on"),
            "published": record.get("publish_date"), "licence": (record.get("data_licence") or {}).get("short_name"),
            "train_folders": {p: list(r) for p, r in TRAIN.items()},
            "test_folders_never_listed": {p: list(r) for p, r in TEST.items()},
            "not_fetched": {k: f"byte-identical to the test frame {v} (equal sha256 in the API)"
                            for k, v in TEST_COPIES.items()},
            "n_files": len(files), "bytes": sum(f["bytes"] for f in files),
            "sha256_of_names": hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest(), "files": files}


def build(record: Path | None = None, folders: Path | None = None) -> dict:
    """API metadata only (no file content): the dataset record and its folders listing, fetched now or, with record /
    folders, read from saved copies of the same two API answers (the registration's of 2026-12-04, when the API answered
    HTTP 502 for a while)."""
    rec = json.loads(Path(record).read_text()) if record else _get_json(API)
    fol = json.loads(Path(folders).read_text()) if folders else _get_json(f"{API}/folders/{VERSION}")
    return select(rec, fol)


def dumps(data: dict) -> str:
    """The list as JSON with one line per file, in list order (diff-friendly, like the other fetch lists)."""
    head = [f"{json.dumps(k)}: {json.dumps(v, sort_keys=True)}," for k, v in sorted(data.items()) if k != "files"]
    files = [json.dumps(f, sort_keys=True) for f in data["files"]]
    return "\n".join(["{", *head, '"files": [', ",\n".join(files), "]", "}"]) + "\n"


def load(path: Path = OUT) -> dict:
    data = json.loads(path.read_text())
    names = [f["name"] for f in data["files"]]
    if len(names) != len(set(names)) or data["n_files"] != len(names) or \
            data["sha256_of_names"] != hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest():
        raise ValueError(f"{path.name}: the list does not match its own counts / name hash")
    return data


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path, rec: dict) -> list[str]:
    if path.stat().st_size != rec["bytes"]:
        return [f"{path.stat().st_size} bytes, listed {rec['bytes']}"]
    return [] if sha256_file(path) == rec["sha256"] else ["sha256 differs from the listed (API) sha256"]


def _mendeley_fetch(rec: dict, stage: Path) -> Path:
    """GET the public-files URL; it must redirect to Mendeley's public S3 bucket (checked on the final URL)."""
    url = FILE_URL.format(rec["file_id"])
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    out = stage / f".{rec['name']}.{os.getpid()}.part"
    with urllib.request.urlopen(req, timeout=300) as r:
        host = urllib.parse.urlparse(r.geturl()).netloc.lower()
        if host != STORAGE_HOST:
            raise RuntimeError(f"{url}: redirected to {host!r}, not Mendeley's public storage")
        with open(out, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
    return out


def _approved(eid: str, ledger: dict, entries: dict) -> bool:
    from data_engine.guard import ComplianceError
    from data_engine.registry.ledger import assert_download_allowed
    try:
        assert_download_allowed(eid, FILE_URL.format("x"), ledger, entries)
        return True
    except ComplianceError:
        return False


def place(raw_root: Path | None = None, dry_run: bool = False, workers: int = 4, listing: dict | None = None,
          ledger: dict | None = None, entries: dict | None = None, fetch=None) -> dict:
    """Place the listed files of the approved entries (module docstring). fetch(rec, stage) -> local file defaults to
    Mendeley; tests pass a fake."""
    from data_engine.download import RAW, check_budget
    from data_engine.guard import ComplianceError, assert_dataset_not_excluded, assert_not_quarantined
    from data_engine.registry.ledger import load_entries, load_ledger
    entries = load_entries() if entries is None else entries
    ledger = load_ledger() if ledger is None else ledger
    listing = load() if listing is None else listing
    for eid in ENTRIES:
        assert_dataset_not_excluded(entries[eid]["name"])
    approved = sorted(e for e in ENTRIES if _approved(e, ledger, entries))
    if not approved:
        raise ComplianceError(f"no Fetus Framework ledger row is approved ({', '.join(ENTRIES)}); nothing is placed")
    plan = [r for r in listing["files"] if set(entries_of(r["name"])) & set(approved)]
    for r in plan:
        if r["name"] in listing.get("not_fetched", {}) or not (FRAME.match(r["name"]) or r["name"] == WORKBOOK):
            raise ComplianceError(f"{r['name']} may not be placed")
        if r["name"] != WORKBOOK and any(lo <= int(r["name"][:-4]) <= hi for lo, hi in TEST.values()):
            raise ComplianceError(f"{r['name']} is an official test frame")
    root = Path(raw_root or RAW) / GROUP
    drop = root / "_downloads"
    assert_not_quarantined(drop)
    todo = [r for r in plan if not ((drop / r["name"]).exists() and not verify(drop / r["name"], r))]
    summary = {"approved_entries": approved, "planned": len(plan), "to_fetch": len(todo),
               "bytes_to_fetch": sum(r["bytes"] for r in todo), "dry_run": dry_run}
    if dry_run or not todo:
        return {**summary, "placed": 0, "rejected": {}}
    check_budget(summary["bytes_to_fetch"] / 1e9, Path(raw_root or RAW))
    fetch = fetch or _mendeley_fetch
    stage = drop / ".mendeley_staging"                    # hidden: data_engine.download.manual_files never lists it
    stage.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def one(rec):
        t0 = time.time()
        final = drop / rec["name"]
        final.unlink(missing_ok=True)                      # a copy that failed verify() above is replaced
        problems: list[str] = []
        try:
            got = Path(fetch(rec, stage))
            assert_not_quarantined(got)
            problems = verify(got, rec)
            if problems:
                got.unlink(missing_ok=True)
            else:
                os.replace(got, final)
        except Exception as e:                             # noqa: BLE001 - one failed file must not stop the others
            problems = [f"{type(e).__name__}: {str(e)[:200]}"]
        mine = sorted(set(entries_of(rec["name"])) & set(approved))
        line = {"dataset_id": mine[0], "entries": mine, "group": GROUP, "method": "mendeley_file_placement",
                "dataset": DATASET, "version": VERSION, "file": rec["name"], "file_id": rec["file_id"],
                "folder": folder_of(rec["name"]), "bytes": rec["bytes"], "sha256": rec["sha256"], "placed": not problems,
                "problems": problems, "seconds": round(time.time() - t0, 2), "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "note": "Mendeley Data public file, placed after the ledger stamp; size and sha256 verified against "
                        "data_engine/fetch_lists/fetus_framework_files.json (the API's values)"}
        with lock:
            with open(root / "download_log.jsonl", "a") as f:
                f.write(json.dumps(line) + "\n")
        return rec["name"], problems

    rejected = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for name, problems in ex.map(one, todo):
            if problems:
                rejected[name] = problems
    shutil.rmtree(stage, ignore_errors=True)
    return {**summary, "placed": len(todo) - len(rejected), "rejected": rejected}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m data_engine.fetch_lists.fetus_framework_files")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write fetus_framework_files.json from the Mendeley API (no file content)")
    b.add_argument("--record", help="a saved copy of the API's dataset record (instead of fetching it)")
    b.add_argument("--folders", help="a saved copy of the API's folders listing (instead of fetching it)")
    p = sub.add_parser("place", help="place the files of the approved entries (after the ledger stamp)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        data = build(a.record, a.folders)
        tmp = OUT.with_name(OUT.name + ".part")
        tmp.write_text(dumps(data))
        tmp.rename(OUT)
        print(json.dumps({k: v for k, v in data.items() if k != "files"}, indent=1))
        return 0
    res = place(dry_run=a.dry_run, workers=a.workers)
    print(json.dumps(res, indent=1))
    return 1 if res["rejected"] else 0


if __name__ == "__main__":
    sys.exit(main())
