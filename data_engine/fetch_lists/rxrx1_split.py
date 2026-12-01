"""Pre-download split check for RxRx1 (download group rxrx1, registry entry rxrx1_cell_type), and the training-only
re-fetch after a raw release.

  uv run python -m data_engine.fetch_lists.rxrx1_split        # check the archive against metadata.csv, print the globs
  uv run python -m data_engine.fetch_lists.rxrx1_split --fetch-train [--workers 4]   # re-fetch the training members

rxrx1-images.zip (49.04 GB, one object on storage.googleapis.com) packs the 18 official test experiments together with
the 33 training experiments, so the test members can only be kept off the disk at extraction
(fetch_config.yaml rxrx1.extract.exclude). Before that archive is downloaded, this module reads, through HTTP range
requests and only after the ledger download gate (approved row, unchanged terms, host on the entry's allowlist):
  - the member rxrx1/metadata.csv of rxrx1-metadata.zip, the table that decides the split (column dataset), written
    to <raw>/_precheck/metadata.csv;
  - the central directory of rxrx1-images.zip: member names, sizes and CRCs only, never member data.
It then checks (check_members) that every member has the documented layout
'rxrx1/images/<experiment>/Plate<plate>/<well>_s<site>_w<channel>.png' (or is a folder entry), that every experiment
folder is in metadata.csv, that the exclude globs (exclude_globs: one 'rxrx1/images/<experiment>/' prefix per
experiment whose metadata rows all have dataset == 'test') match every member of the test experiments and no member of
a training experiment, and that every training site of metadata.csv has its six channel PNGs in the archive. Once
fetch_config.yaml has the rxrx1 block, its globs must equal the computed ones. Counts only (no image member names) are
appended to the group's download_log.jsonl and printed. Nothing is extracted and no image byte is read.

--fetch-train (fetch_train): the group's raw files were released after the compact cache was verified (RAW_RELEASED,
2026-11-27); re-rendering the composites needs the channel PNGs again. Instead of the whole 49 GB archive, only the
members of the 33 training experiments are requested, by HTTP range requests on the same approved ref (no new download
route), through the same gates (assert_dataset_not_excluded, ledger assert_download_allowed for both refs):
  1. rxrx1-metadata.zip members rxrx1/metadata.csv, README.md and LICENSE (fetchers.remote_zip_members) into the group
     dir; metadata.csv must equal the registry pin (adapter_args.metadata_sha256), else nothing more is read;
  2. the central directory of rxrx1-images.zip (names, sizes, CRCs), checked by check_members against that table and
     fetch_config.yaml rxrx1.extract.exclude exactly as before the first download;
  3. per training plate (train_members: the six channel PNGs of each of its sites), remote_zip_members with
     prime_bytes: the archive stores each experiment as one byte-contiguous run of members (checked 2026-11-30: 53
     runs, one per experiment plus LICENSE and README), so one range request covers up to PRIME_BYTES of adjacent
     training members, never a byte of a test experiment, folder entry or other member; every member is CRC-checked
     while it streams and published by atomic rename. Plates run in up to MAX_WORKERS processes (the node is shared);
     per-plate states under <raw>/_fetch make a rerun resume (a file already on disk is CRC-checked, not refetched);
  4. the result must be exactly the planned files under rxrx1/images (no test folder, no stray file). Then one line
     (counts only) is appended to download_log.jsonl, and only then the RAW_RELEASED marker is removed (its content is
     kept in that line): the raw files are available again, so the adapter and data_engine.compact may use them.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ENTRY = "rxrx1_cell_type"
META_URL = "https://storage.googleapis.com/rxrx/rxrx1/rxrx1-metadata.zip"
META_SIZE = 1333687                       # registry download ref 'bytes'
IMAGES_URL = "https://storage.googleapis.com/rxrx/rxrx1/rxrx1-images.zip"
IMAGES_SIZE = 49039640485                 # registry download ref 'bytes'
META_MEMBER = "rxrx1/metadata.csv"
IMAGES_PREFIX = "rxrx1/images/"
RAW = Path("/home/prachh/work/mmbu/raw/rxrx1")
CHANNELS = (1, 2, 3, 4, 5, 6)
MEMBER = re.compile(r"^rxrx1/images/(?P<experiment>[^/]+)/Plate(?P<plate>\d+)/"
                    r"(?P<well>[A-Z]\d{2})_s(?P<site>\d+)_w(?P<channel>\d+)\.png$")
FOLDER = re.compile(r"^rxrx1/(images/([^/]+/(Plate\d+/)?)?)?$")
SPLITS = {"train", "test"}
ALLOWED_OTHER = ("rxrx1/LICENSE", "rxrx1/README.md")   # also in rxrx1-metadata.zip (same names); documentation
META_MEMBERS = (META_MEMBER, "rxrx1/README.md", "rxrx1/LICENSE")   # what the 2026-10-24 extraction wrote from it
IMAGES_ROOT = "rxrx1/images"              # registry adapter_args.images_root
FETCH_STATE = "_fetch"                    # per-zip / per-experiment member states of fetch_train (resume)
PRIME_BYTES = 1 << 26                     # one range request per run of up to 64 MB of byte-adjacent training members
MAX_WORKERS = 6                           # experiments fetched in parallel processes (the node is shared)


class SplitCheckError(RuntimeError):
    pass


def read_metadata(text: str) -> list[dict]:
    rows = list(csv.DictReader(io.StringIO(text)))
    need = {"site_id", "cell_type", "dataset", "experiment", "plate", "well", "site"}
    if not rows or need - set(rows[0]):
        raise SplitCheckError(f"metadata.csv: {'no rows' if not rows else f'missing columns {sorted(need - set(rows[0]))}'}")
    return rows


def experiment_splits(rows: list[dict]) -> dict[str, str]:
    """experiment -> 'train' | 'test' from the metadata column dataset. An experiment with rows of both values, or a
    value other than train/test, raises (the split is per experiment: paper Section 4, batch-separated)."""
    seen: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        seen[r["experiment"].strip()].add(r["dataset"].strip())
    out = {}
    for exp, vals in sorted(seen.items()):
        if len(vals) != 1 or not vals <= SPLITS:
            raise SplitCheckError(f"metadata.csv: experiment {exp!r} has dataset values {sorted(vals)}")
        out[exp] = vals.pop()
    return out


def exclude_globs(splits: dict[str, str]) -> list[str]:
    """fetch_config rxrx1.extract.exclude: one folder prefix per test experiment (download._excluded also matches
    everything below a pattern)."""
    return [f"{IMAGES_PREFIX}{exp}/" for exp in sorted(e for e, s in splits.items() if s == "test")]


def excluded(name: str, globs: list[str]) -> bool:
    """Whether data_engine.download.extract skips the member: its own rule (a pattern also covers everything below it)."""
    from data_engine.download import _excluded
    return _excluded(name, globs)


def site_key(row: dict) -> tuple[str, int, str, int]:
    return row["experiment"].strip(), int(row["plate"]), row["well"].strip(), int(row["site"])


def check_members(names: list[str], rows: list[dict], globs: list[str], allowed_other: tuple[str, ...] = ()) -> dict:
    """Check the archive's member names against metadata.csv and the exclude globs; return counts, raise on any
    violation. Image member names are only parsed, never stored in the result. Files outside the image layout must be
    inside an excluded folder or listed in allowed_other (documented non-image members that may be written)."""
    splits = experiment_splits(rows)
    files, folders, problems = Counter(), 0, Counter()
    channels: dict[tuple, set[int]] = defaultdict(set)
    other: list[str] = []
    for n in names:
        if n.endswith("/"):
            if not FOLDER.match(n):
                problems["unexpected_folder"] += 1
            folders += 1
            continue
        m = MEMBER.match(n)
        if not m:
            if excluded(n, globs):                     # inside a test experiment folder: never written, name not kept
                files[("other", "excluded")] += 1
            else:
                other.append(n)
            continue
        exp = m["experiment"]
        split = splits.get(exp)
        if split is None:
            problems["experiment_not_in_metadata"] += 1
            continue
        out = excluded(n, globs)
        if split == "test" and not out:
            problems["test_member_not_excluded"] += 1
        if split == "train" and out:
            problems["train_member_excluded"] += 1
        files[(split, "excluded" if out else "kept")] += 1
        if split == "train":
            channels[(exp, int(m["plate"]), m["well"], int(m["site"]))].add(int(m["channel"]))
    train_sites = {site_key(r) for r in rows if r["dataset"].strip() == "train"}
    complete = {k for k, ch in channels.items() if ch == set(CHANNELS)}
    missing = train_sites - complete
    extra = set(channels) - train_sites
    if missing:
        problems["train_site_without_six_channels"] += len(missing)
    if extra:
        problems["train_site_not_in_metadata"] += len(extra)
    folder_exps = {n[len(IMAGES_PREFIX):].split("/")[0] for n in names if n.startswith(IMAGES_PREFIX) and n.endswith("/")}
    folder_exps.discard("")
    excluded_folders = sum(1 for n in names if n.endswith("/") and excluded(n, globs))
    unexpected = [n for n in other if n not in allowed_other]
    if unexpected:
        problems["unexpected_member"] += len(unexpected)
    result = {"members": len(names), "folders": folders, "excluded_folders": excluded_folders,
              "test_files_excluded": files[("test", "excluded")], "train_files_kept": files[("train", "kept")],
              "other_files_excluded": files[("other", "excluded")], "other_files_kept": sorted(other),
              "unexpected_members": sorted(unexpected)[:20],
              "experiments": {"train": sorted(e for e, s in splits.items() if s == "train"),
                              "test": sorted(e for e, s in splits.items() if s == "test")},
              "train_sites": len(train_sites), "train_sites_with_six_channels": len(complete & train_sites),
              "folder_experiments_not_in_metadata": sorted(folder_exps - set(splits)),
              "problems": dict(problems)}
    if problems or result["folder_experiments_not_in_metadata"]:
        raise SplitCheckError(f"rxrx1 split check failed: {json.dumps(result)[:2000]}")
    return result


def train_members(names: list[str], rows: list[dict], globs: list[str]) -> dict[str, list[str]]:
    """{'<training experiment>/Plate<plate>': its member names} (the six channel PNGs of each site of that plate), for
    names that passed check_members: no member of a test experiment, no folder entry, no documentation member. One
    fetch job per plate: remote_zip_members rewrites its state file after every member, so a job's cost grows with the
    square of its member count (about 3,700 per plate, 14,800 per experiment)."""
    splits = experiment_splits(rows)
    out: dict[str, list[str]] = defaultdict(list)
    for n in names:
        m = MEMBER.match(n)
        if m and splits.get(m["experiment"]) == "train" and not excluded(n, globs):
            out[f"{m['experiment']}/Plate{int(m['plate'])}"].append(n)
    return {k: sorted(v) for k, v in sorted(out.items())}


def state_path(raw: Path, plate_key: str) -> Path:
    return raw / FETCH_STATE / f"rxrx1-images.{plate_key.replace('/', '.')}.members.json"


def serve_tail(fetch, start: int, tail: bytes):
    """fetch(a, b) that serves reads at or after byte `start` (the central directory and the end records, `tail`, read
    once) from memory and every other read from `fetch`: each remote_zip_members call opens the archive (twice), and
    the 92 MB central directory is then not requested again."""
    def f(a: int, b: int) -> bytes:
        return tail[a - start:b - start + 1] if a >= start else fetch(a, b)
    return f


def free_space_budget(min_free_gb: float, home: Path = Path("/home")):
    """remote_zip_members budget(gb): refuses when /home would drop below min_free_gb (statvfs only, cheap per member;
    the raw staging total is checked once, before the fetch, by data_engine.download.check_budget)."""
    import shutil
    from data_engine.download import BudgetError

    def check(gb: float) -> None:
        free = shutil.disk_usage(home).free / 1e9
        if free - gb < min_free_gb:
            raise BudgetError(f"/home would drop below {min_free_gb} GB free ({free:.0f} GB free, need {gb:.1f} GB)")
    return check


_WORKER: dict = {}


def _init_worker(start: int, tail: bytes) -> None:
    _WORKER.update(start=start, tail=tail)


def _fetch_plate(job: tuple) -> tuple[str, dict]:
    """One training plate in a worker process, over a fresh ref-pinned range reader (production path)."""
    from data_engine.download import MIN_FREE_GB
    from data_engine.fetchers import _pinned_range, remote_zip_members
    key, names, raw, prime = job
    fetch = serve_tail(_pinned_range(IMAGES_URL), _WORKER["start"], _WORKER["tail"])
    return key, remote_zip_members(IMAGES_URL, names, raw, state_path(raw, key), free_space_budget(MIN_FREE_GB),
                                   fetch=fetch, size=IMAGES_SIZE, workers=1, prime_bytes=prime)


def _files_below(root: Path, base: Path) -> set[str]:
    """Paths (relative to base, posix) of every file below root, partial files included."""
    out = set()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        out.update(Path(dirpath, n).relative_to(base).as_posix() for n in filenames)
    return out


def fetch_train(raw: Path = RAW, workers: int = 4, entries: dict | None = None, ledger: dict | None = None,
                config: dict | None = None, meta_fetch=None, images_fetch=None, meta_size: int = META_SIZE,
                images_size: int = IMAGES_SIZE, budget=None, member_budget=None, prime_bytes: int = PRIME_BYTES) -> dict:
    """Re-fetch the training members of the rxrx1 group after a raw release (module docstring, --fetch-train). Returns
    the download_log line (counts only). The injectable fetchers, sizes and budgets are for tests; with images_fetch
    given, experiments run in this process."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    from data_engine.adapters.core import RAW_RELEASED
    from data_engine.download import MIN_FREE_GB, check_budget
    from data_engine.fetchers import _pinned_range, _RangeFile, load_config, remote_zip_members
    from data_engine.guard import assert_dataset_not_excluded, assert_not_quarantined
    from data_engine.registry.ledger import assert_download_allowed, load_entries, load_ledger
    entries = load_entries() if entries is None else entries
    ledger = load_ledger() if ledger is None else ledger
    entry = entries[ENTRY]
    assert_dataset_not_excluded(entry["name"])
    for url in (META_URL, IMAGES_URL):
        assert_download_allowed(ENTRY, url, ledger, entries)
    assert_not_quarantined(raw)
    budget = budget if budget is not None else (lambda gb: check_budget(gb, raw.parent))
    member_budget = member_budget if member_budget is not None else free_space_budget(MIN_FREE_GB)
    t0 = time.time()
    # 1. the split table (and the documentation members), checked against the registry pin before anything else
    meta = remote_zip_members(META_URL, META_MEMBERS, raw, raw / FETCH_STATE / "rxrx1-metadata.members.json", None,
                              fetch=meta_fetch or _pinned_range(META_URL), size=meta_size, workers=1)
    if meta["selected"] != len(META_MEMBERS):
        raise SplitCheckError(f"rxrx1-metadata.zip: {meta['selected']} of the members {list(META_MEMBERS)} found")
    table = raw / META_MEMBER
    sha = hashlib.sha256(table.read_bytes()).hexdigest()
    pinned = (entry.get("adapter_args") or {}).get("metadata_sha256")
    if sha != pinned:
        raise SplitCheckError(f"{table}: sha256 {sha} differs from the registry pin {pinned}; nothing else is fetched")
    rows = read_metadata(table.read_text(encoding="utf-8"))
    globs = exclude_globs(experiment_splits(rows))
    configured = (((config if config is not None else load_config()).get("rxrx1") or {}).get("extract") or {}) \
        .get("exclude")
    if configured is None or list(configured) != globs:
        raise SplitCheckError(f"fetch_config.yaml rxrx1.extract.exclude differs from the test experiments of "
                              f"metadata.csv: {configured} vs {globs}")
    # 2. the image archive's central directory (names, sizes, CRCs), checked as before the first download
    base = images_fetch or _pinned_range(IMAGES_URL)
    with zipfile.ZipFile(_RangeFile(images_size, base)) as z:
        infos, start = z.infolist(), z.start_dir
    names = [i.filename for i in infos]
    check = check_members(names, rows, globs, ALLOWED_OTHER)
    plan = train_members(names, rows, globs)
    planned = sum(len(v) for v in plan.values())
    if planned != check["train_files_kept"] or planned != 6 * check["train_sites"]:
        raise SplitCheckError(f"{planned} training members planned, check_members kept {check['train_files_kept']} "
                              f"for {check['train_sites']} sites")
    size_of = {i.filename: i.file_size for i in infos}
    need = sum(size_of[n] for v in plan.values() for n in v
               if not ((raw / n).is_file() and (raw / n).stat().st_size == size_of[n]))
    budget(need / 1e9)
    # 3. the training members, one plate per job, central directory served from memory
    tail = base(start, images_size - 1)
    results: dict[str, dict] = {}
    if images_fetch is not None or workers <= 1:
        fetch = serve_tail(base, start, tail)
        for key, members in plan.items():
            results[key] = remote_zip_members(IMAGES_URL, members, raw, state_path(raw, key), member_budget,
                                              fetch=fetch, size=images_size, workers=1, prime_bytes=prime_bytes)
    else:
        jobs = [(key, members, raw, prime_bytes) for key, members in plan.items()]
        with ProcessPoolExecutor(max_workers=min(MAX_WORKERS, workers), mp_context=multiprocessing.get_context("fork"),
                                 initializer=_init_worker, initargs=(start, tail)) as ex:
            for key, rec in ex.map(_fetch_plate, jobs):
                results[key] = rec
                print(json.dumps({"plate": key, **{k: rec[k] for k in ("selected", "fetched", "already", "bytes")}}),
                      flush=True)
    # 4. exactly the planned files on disk, then the log line, then the release marker goes
    bad = sorted(k for k, r in results.items() if r["selected"] != len(plan[k]) or r["deferred"]
                 or r["fetched"] + r["already"] != len(plan[k]))
    on_disk = _files_below(raw / IMAGES_ROOT, raw) if (raw / IMAGES_ROOT).is_dir() else set()
    want = {n for v in plan.values() for n in v}
    complete = not bad and on_disk == want
    marker = raw / RAW_RELEASED
    log = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "dataset_id": ENTRY, "method": "http-range training members",
           "metadata": {"ref": META_URL, "members": list(META_MEMBERS), "fetched": meta["fetched"],
                        "already": meta["already"], "metadata_csv_sha256": sha, "matches_registry_pin": True},
           "images": {"ref": IMAGES_URL, "read": "end records, central directory and the members of the training "
                      "experiments only (no byte of a test experiment, folder entry or other member)",
                      "experiments": sorted({k.split("/")[0] for k in plan}), "plates": len(plan),
                      "members_planned": planned, "fetched": sum(r["fetched"] for r in results.values()),
                      "already": sum(r["already"] for r in results.values()),
                      "bytes": sum(r["bytes"] for r in results.values()), "plates_incomplete": bad},
           "split_check": {k: check[k] for k in ("members", "folders", "excluded_folders", "test_files_excluded",
                                                 "train_files_kept", "train_sites", "train_sites_with_six_channels",
                                                 "problems")},
           "exclude_globs_match_fetch_config": True,
           "on_disk": {"files_below_images_root": len(on_disk), "missing": len(want - on_disk),
                       "unexpected": len(on_disk - want)},
           "complete": complete, "seconds": round(time.time() - t0, 1)}
    if complete and marker.exists():
        log["raw_released_marker_removed"] = json.loads(marker.read_text())
    with open(raw / "download_log.jsonl", "a") as f:
        f.write(json.dumps(log) + "\n")
    if complete:
        marker.unlink(missing_ok=True)
    return log


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--fetch-train" in argv:
        workers = int(argv[argv.index("--workers") + 1]) if "--workers" in argv else 4
        log = fetch_train(workers=workers)
        print(json.dumps({k: v for k, v in log.items() if k != "split_check"}, indent=1))
        return 0 if log["complete"] else 1
    from data_engine.fetchers import _http_range, _RangeFile, load_config, remote_zip_member
    from data_engine.registry.ledger import assert_download_allowed
    assert_download_allowed(ENTRY, META_URL)
    assert_download_allowed(ENTRY, IMAGES_URL)
    RAW.mkdir(parents=True, exist_ok=True)
    meta = remote_zip_member(META_URL, META_SIZE, META_MEMBER, RAW / "_precheck" / "metadata.csv")
    text = meta.read_text(encoding="utf-8")
    rows = read_metadata(text)
    splits = experiment_splits(rows)
    globs = exclude_globs(splits)
    configured = ((load_config().get("rxrx1") or {}).get("extract") or {}).get("exclude")
    if configured is not None and list(configured) != globs:
        raise SplitCheckError(f"fetch_config.yaml rxrx1.extract.exclude differs from the test experiments of "
                              f"metadata.csv: {configured} vs {globs}")
    with zipfile.ZipFile(_RangeFile(IMAGES_SIZE, _http_range(IMAGES_URL))) as z:   # central directory only
        names = z.namelist()
    res = check_members(names, rows, globs, ALLOWED_OTHER)
    per_split = Counter(r["dataset"].strip() for r in rows)
    log = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "dataset_id": ENTRY, "method": "http-range precheck",
           "files": [{"ref": META_URL, "member": META_MEMBER, "file": str(meta), "bytes": meta.stat().st_size,
                      "sha256": hashlib.sha256(meta.read_bytes()).hexdigest()},
                     {"ref": IMAGES_URL, "read": "central directory (names, sizes, CRCs; no member data)"}],
           "metadata_rows": len(rows), "metadata_rows_per_dataset": dict(per_split),
           "exclude_globs": globs, "fetch_config_matches": configured is not None, **res}
    with open(RAW / "download_log.jsonl", "a") as f:
        f.write(json.dumps(log) + "\n")
    print(json.dumps({k: v for k, v in log.items() if k != "files"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
