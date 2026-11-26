"""Build the WORD member list (fetch_config.yaml word.gdrive.include_from).

  uv run python -m data_engine.fetch_lists.word_members     # writes word_members.json beside it

Only the central directory of the approved Google Drive file WORD-V0.1.0.zip is read (HTTP range requests on
drive.usercontent.google.com; names and sizes, no member data). The list holds the official TRAINING members only:
  WORD-V0.1.0/imagesTr/word_NNNN.nii.gz and WORD-V0.1.0/labelsTr/word_NNNN.nii.gz (100 + 100 cases)
  WORD-V0.1.0/dataset.json and WORD-V0.1.0/readme.txt (label names, licence statement)
Never requested: imagesTs/ (official test images), imagesVal/ + labelsVal/ (official validation, evaluation only),
scribblesTr/, annotation_template/ and addition_validation_from_LiTS/ (data_engine.fetchers.gdrive_zip_members
transfers only the listed members, so no byte of them leaves Drive). The training ids must be disjoint from the
registry's val_ids and test_ids, and labelsTr must hold exactly the imagesTr ids; otherwise the build raises.
"""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import yaml

OUT = Path(__file__).with_name("word_members.json")
REF = "https://drive.google.com/file/d/19OWCXZGrimafREhXm8O8w2HBHZTfxEgU"
ROOT = "WORD-V0.1.0"
CASE = re.compile(r"^word_(\d{4})\.nii\.gz$")


def select(names: list[str], val_ids: set[int], test_ids: set[int]) -> tuple[list[str], dict]:
    ids: dict[str, set[int]] = {"imagesTr": set(), "labelsTr": set()}
    keep = [f"{ROOT}/dataset.json", f"{ROOT}/readme.txt"]
    missing = [n for n in keep if n not in names]
    if missing:
        raise ValueError(f"missing members {missing}")
    for n in names:
        parts = n.split("/")
        if len(parts) != 3 or parts[0] != ROOT or parts[1] not in ids or n.endswith("/"):
            continue
        m = CASE.match(parts[2])
        if not m:
            raise ValueError(f"unexpected training-folder member {n!r}")
        ids[parts[1]].add(int(m.group(1)))
        keep.append(n)
    if ids["imagesTr"] != ids["labelsTr"]:
        raise ValueError("imagesTr and labelsTr ids differ")
    clash = ids["imagesTr"] & (val_ids | test_ids)
    if clash:
        raise ValueError(f"training ids listed as val/test in the registry: {sorted(clash)}")
    return sorted(keep), {"train_cases": len(ids["imagesTr"]), "members": len(keep)}


def build() -> dict:
    from data_engine.fetchers import _RangeFile, gdrive_file_source
    from data_engine.registry.ledger import DATASETS
    args = yaml.safe_load((DATASETS / "word_organs.yaml").read_text())["adapter_args"]
    fetch, size = gdrive_file_source(REF)
    with zipfile.ZipFile(_RangeFile(size, fetch)) as z:
        names = z.namelist()
    keep, counts = select(names, set(args["val_ids"]), set(args["test_ids"]))
    return {"group": "word", "source": REF, "archive_bytes": size, "archive_members": len(names),
            "rule": "imagesTr + labelsTr (official training split) + dataset.json + readme.txt; never imagesTs, "
                    "imagesVal/labelsVal, scribblesTr, annotation_template or addition_validation_from_LiTS",
            "counts": counts, "n_members": len(keep), "members": keep}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
