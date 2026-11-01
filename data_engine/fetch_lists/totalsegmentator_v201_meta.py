"""Fetch only meta.csv of TotalSegmentator v2.0.1 (Zenodo 10047292) to confirm the registry's hard exclusion.

  uv run python -m data_engine.fetch_lists.totalsegmentator_v201_meta

totalsegmentator_ct (registry split.notes): never use an image_id that is 'test' in EITHER v2.0.1 or v3.0.0; 24 ids
moved from v2.0.1 'test' to v3.0.0 'train'. This reads the v2.0.1 zip's central directory and its meta.csv member
through HTTP range requests (no image data), after the ledger download gate (approved row, unchanged terms, host on
the dataset's allowlist), writes <raw>/totalsegmentator_ct/_downloads/meta_v2.0.1.csv, appends to the group's
download_log.jsonl, and prints the v2.0.1-test ids that are 'train' in v3.0.0 next to adapter_args.v2_test_ids.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import time
from pathlib import Path

import yaml

URL = "https://zenodo.org/api/records/10047292/files/Totalsegmentator_dataset_v201.zip/content"
SIZE = 23581218285                      # Zenodo API files[].size (2026-10-18)
RAW = Path("/home/prachh/work/mmbu/raw/totalsegmentator_ct")
REG = Path(__file__).resolve().parents[1] / "registry" / "datasets" / "totalsegmentator_ct.yaml"


def splits(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8-sig")
    rows = csv.DictReader(io.StringIO(text), delimiter=";")
    return {r["image_id"]: r["split"] for r in rows}


def main() -> int:
    from data_engine.fetchers import remote_zip_member
    from data_engine.registry.ledger import assert_download_allowed
    assert_download_allowed("totalsegmentator_ct", URL)
    out = remote_zip_member(URL, SIZE, "meta.csv", RAW / "_downloads" / "meta_v2.0.1.csv")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    with open(RAW / "download_log.jsonl", "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "dataset_id": "totalsegmentator_ct",
                            "url": URL, "member": "meta.csv", "file": str(out), "sha256": digest,
                            "bytes": out.stat().st_size, "method": "http-range zip member"}) + "\n")
    v2 = splits(out)
    v3 = splits(RAW / "Totalsegmentator_dataset_v300" / "meta.csv")
    moved = sorted(i for i, s in v2.items() if s == "test" and v3.get(i) == "train")
    counts = {}
    for i, s in v2.items():
        counts[f"{s}->{v3.get(i)}"] = counts.get(f"{s}->{v3.get(i)}", 0) + 1
    registry = yaml.safe_load(REG.read_text())["adapter_args"]["v2_test_ids"]
    print(json.dumps({"v2_rows": len(v2), "transitions": counts, "v2_test_now_v3_train": moved,
                      "matches_adapter_args": moved == sorted(registry)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
