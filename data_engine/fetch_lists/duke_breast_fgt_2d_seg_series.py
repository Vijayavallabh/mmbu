"""Inspect-only fetch of the Duke-Breast-Cancer-MRI '2D Breast and FGT MRI Segmentations' (registry
duke_breast_mri_breast_fgt_2d; ledger approval 2026-11-26, registry batch 4 item 6g: an INSPECT-ONLY download of the 23 MB
SEG-only package, so the meaning of the 'Fatty tissue of breast' segment can be decided before any training use).

  uv run python -m data_engine.fetch_lists.duke_breast_fgt_2d_seg_series fetch    # ID lists, allowlist, SEG series

Only these approved refs of the entry are requested, each through registry.ledger.assert_download_allowed:
  - train_ids.csv and test_ids.csv (TCIA 'Train Ids' / 'Test Ids' rows, a few hundred bytes each): the official subject
    split, needed BEFORE the download so that no test subject's SEG object is fetched;
  - BreastAndFGT_MRI_SEG_only_20220609.tcia (the SEG-only manifest, 127 series) through fetchers.tcia_fetch with
    allow_uids = the SEG series of the 100 official TRAIN subjects (TCIA NBIA series metadata: PatientID per series).
Never requested: the 27 test subjects' SEG objects, the 368 GB image manifest (Duke-Breast-Cancer-MRI_v2_20220609.tcia),
the NRRD copy on Faspex (all 127 subjects; fetch_config duke_breast_cancer_mri.aspera excludes everything) and the filepath
mapping. data_engine.download is not used for this entry: it would try every ref of the entry (the Faspex package first).
The allowlist is written to duke_breast_fgt_2d_seg_series.json beside this file (also fetch_config
duke_breast_cancer_mri.tcia.series_allowlist, so any later TCIA run of the group can only fetch these series); the run is
appended to <raw>/download_log.jsonl in data_engine.download's format.
"""
from __future__ import annotations

import csv
import io
import json
import sys
import time
from pathlib import Path

ENTRY = "duke_breast_mri_breast_fgt_2d"
COLLECTION = "Duke-Breast-Cancer-MRI"
OUT = Path(__file__).with_name("duke_breast_fgt_2d_seg_series.json")
SEG_MANIFEST = "BreastAndFGT_MRI_SEG_only_20220609.tcia"


def read_ids(text: str) -> list[str]:
    """Subject ids of a TCIA id list: one per line; the first line '0' is a header artifact (registry adapter_args)."""
    rows = [r[0].strip() for r in csv.reader(io.StringIO(text)) if r and r[0].strip()]
    if rows and rows[0] == "0":
        rows = rows[1:]
    if not rows or any(not r.startswith("Breast_MRI_") for r in rows):
        raise ValueError(f"unexpected id list: {rows[:3]}")
    return rows


def select(manifest_uids: list[str], series: list[dict], train: list[str], test: list[str]) -> dict:
    """The manifest's SEG series of train subjects; raises when the id lists overlap, a manifest series has no metadata
    or is not SEG, or a train subject has no series."""
    if set(train) & set(test):
        raise ValueError(f"train and test ids overlap: {sorted(set(train) & set(test))[:3]}")
    meta = {r["SeriesInstanceUID"]: r for r in series}
    keep, test_series, other = [], 0, []
    for uid in manifest_uids:
        r = meta.get(uid)
        if r is None or r.get("Modality") != "SEG":
            raise ValueError(f"manifest series {uid} has no SEG metadata in {COLLECTION}")
        pid = r["PatientID"]
        if pid in test:
            test_series += 1
        elif pid in train:
            keep.append({"uid": uid, "patient": pid, "description": r.get("SeriesDescription"),
                         "bytes": int(float(r.get("FileSize") or 0))})
        else:
            other.append(pid)
    missing = sorted(set(train) - {k["patient"] for k in keep})
    if other or missing:
        raise ValueError(f"manifest subjects outside both id lists {other[:3]}; train subjects without a series {missing[:3]}")
    return {"collection": COLLECTION, "manifest": SEG_MANIFEST, "manifest_series": len(manifest_uids),
            "train_subjects": len(train), "test_subjects": len(test), "test_series_excluded": test_series,
            "series": sorted(keep, key=lambda k: k["patient"]), "bytes": sum(k["bytes"] for k in keep)}


def fetch() -> dict:
    from data_engine import fetchers as F
    from data_engine.download import RAW, check_budget, fetch_http, raw_dir
    from data_engine.guard import assert_dataset_not_excluded
    from data_engine.registry.ledger import assert_download_allowed, load_entries
    entry = load_entries()[ENTRY]
    assert_dataset_not_excluded(entry["name"])
    refs = {Path(str(r["ref"])).name: str(r["ref"]) for r in entry["source"]["download"]}
    dest = raw_dir(entry, RAW)
    log = {"dataset_id": ENTRY, "group": dest.name, "files": [], "human_actions": [], "skipped": [], "flags": [],
           "deferred": [], "tool": "data_engine.fetch_lists.duke_breast_fgt_2d_seg_series (inspect-only)"}
    ids = {}
    for name in ("train_ids.csv", "test_ids.csv"):
        url = refs[name]
        assert_download_allowed(ENTRY, url)
        out = dest / "_downloads" / name
        if not out.exists():
            fetch_http(url, out)
        ids[name] = read_ids(out.read_text())
        log["files"].append({"ref": url, "file": name, "bytes": out.stat().st_size, "ids": len(ids[name])})
    url = refs[SEG_MANIFEST]
    assert_download_allowed(ENTRY, url)
    tdest = dest / "_fetch" / "tcia"
    man = tdest / "_manifests" / SEG_MANIFEST
    if not man.exists():
        F._curl(url, man)
    plan = select(F.parse_tcia_manifest(man.read_text()), F.tcia_series(COLLECTION, "SEG"),
                  ids["train_ids.csv"], ids["test_ids.csv"])
    OUT.write_text(json.dumps(plan, indent=1) + "\n")
    allow = {s["uid"] for s in plan["series"]}
    got = F.tcia_fetch(url, tdest, COLLECTION, "SEG", max_bytes=0.1e9, budget=lambda gb: check_budget(gb),
                       allow_uids=allow)
    log["files"].append({"ref": url, "method": "tcia", "items": len(got), "allowlist": OUT.name,
                         "test_series_excluded": plan["test_series_excluded"], "bytes_declared": plan["bytes"],
                         "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    log["skipped"] += [f"not requested (inspect-only scope): {refs[n]}" for n in refs
                       if n not in ("train_ids.csv", "test_ids.csv", SEG_MANIFEST)]
    with open(dest / "download_log.jsonl", "a") as f:
        f.write(json.dumps(log) + "\n")
    return {k: v for k, v in plan.items() if k != "series"} | {"fetched_series": len(got)}


def main(argv: list[str]) -> int:
    if argv[:1] != ["fetch"]:
        print(__doc__)
        return 2
    print(json.dumps(fetch()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
