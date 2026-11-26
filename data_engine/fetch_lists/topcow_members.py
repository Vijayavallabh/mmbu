"""Build the TopCoW member list (fetch_config.yaml topcow.extract.include_from).

  uv run python -m data_engine.fetch_lists.topcow_members     # writes topcow_members.json beside it

Only the central directory of the approved Zenodo zip is read (HTTP range requests, no member data). The list holds the
members the two entries (topcow_cta_vessels, topcow_mra_vessels) use, for the official TRAINING patients only (registry
adapter_args.train_ids: pat_id 001-090 and 131-165):
  TopCoW2024_Data_Release/imagesTr/topcow_{ct|mr}_<id>_0000.nii.gz
  TopCoW2024_Data_Release/cow_seg_labelsTr/topcow_{ct|mr}_<id>.nii.gz
  TopCoW2024_Data_Release/roi_loc_labelsTr/topcow_{ct|mr}_<id>.txt       (CoW ROI box: slice range and crop)
plus README.txt and License.txt. Never requested: imagesVal/ (the 5 unlabelled official validation pairs) and
antpos_edges_labelsTr/ (variant edge lists, not a label source). The 70 internal test patients are not in the archive.
A training-folder member that matches none of the rules raises (layout drift), as does a pat_id outside the ranges in a
training folder.
"""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import yaml

OUT = Path(__file__).with_name("topcow_members.json")
URL = "https://zenodo.org/api/records/15692630/files/TopCoW2024_Data_Release.zip/content"
ROOT = "TopCoW2024_Data_Release"
RULES = {"imagesTr": re.compile(r"^topcow_(ct|mr)_(\d{3})_0000\.nii\.gz$"),
         "cow_seg_labelsTr": re.compile(r"^topcow_(ct|mr)_(\d{3})\.nii\.gz$"),
         "roi_loc_labelsTr": re.compile(r"^topcow_(ct|mr)_(\d{3})\.txt$")}
SKIP_DIRS = {"imagesVal", "antpos_edges_labelsTr"}
DOCS = {f"{ROOT}/README.txt", f"{ROOT}/License.txt"}


def train_ids(ranges) -> set[int]:
    return {i for lo, hi in ranges for i in range(int(lo), int(hi) + 1)}


def select(names: list[str], ids: set[int]) -> tuple[list[str], dict]:
    keep, counts = [], {}
    for n in names:
        if n.endswith("/"):
            continue
        if n in DOCS:
            keep.append(n)
            continue
        parts = n.split("/")
        if len(parts) != 3 or parts[0] != ROOT:
            raise ValueError(f"unexpected member {n!r}")
        folder, base = parts[1], parts[2]
        if folder in SKIP_DIRS:
            counts[f"skipped:{folder}"] = counts.get(f"skipped:{folder}", 0) + 1
            continue
        m = RULES.get(folder) and RULES[folder].match(base)
        if not m:
            raise ValueError(f"unexpected member {n!r}")
        if int(m.group(2)) not in ids:
            raise ValueError(f"training-folder member of a non-training pat_id: {n!r}")
        keep.append(n)
        counts[f"{folder}:{m.group(1)}"] = counts.get(f"{folder}:{m.group(1)}", 0) + 1
    return sorted(keep), counts


def build() -> dict:
    from data_engine.fetchers import _http_size, _pinned_range, _RangeFile
    from data_engine.registry.ledger import DATASETS
    args = yaml.safe_load((DATASETS / "topcow_cta_vessels.yaml").read_text())["adapter_args"]
    ids = train_ids(args["train_ids"])
    size = _http_size(URL)
    with zipfile.ZipFile(_RangeFile(size, _pinned_range(URL))) as z:
        names = z.namelist()
    keep, counts = select(names, ids)
    return {"group": "topcow", "source": URL, "archive_bytes": size, "archive_members": len(names),
            "rule": "imagesTr + cow_seg_labelsTr + roi_loc_labelsTr of the official training pat_ids (001-090, 131-165), "
                    "README.txt, License.txt; never imagesVal or antpos_edges_labelsTr",
            "counts": counts, "n_members": len(keep), "members": keep}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
