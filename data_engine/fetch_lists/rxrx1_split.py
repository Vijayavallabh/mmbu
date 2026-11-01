"""Pre-download split check for RxRx1 (download group rxrx1, registry entry rxrx1_cell_type).

  uv run python -m data_engine.fetch_lists.rxrx1_split        # check the archive against metadata.csv, print the globs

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
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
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


def main(argv: list[str] | None = None) -> int:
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
