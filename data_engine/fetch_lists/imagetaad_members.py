"""Build the ImageTAAD member list (fetch_config.yaml imagetaad.kaggle.include_from).

  uv run python -m data_engine.fetch_lists.imagetaad_members [--metadata-only]   # writes imagetaad_members.json

The Kaggle record's 7 files form one split zip (imageTAAD.z01-z06 + imageTAAD.change2zip = disks 0-6). Only the end
records and the central directory are read here (data_engine.fetchers.split_zip_view over HTTP range requests on the
Kaggle storage URLs; no member data). Two stages:
  --metadata-only  ImageTAAD/Task068_TAAD/dataset.json only. The first download pass then also reads the authors' two
                   SegTAAD trainer sources from SegTAAD_Code.change2zip (fetch_config extra_members), so the paper's
                   train/val split can be checked BEFORE any volume is listed (registry split.official.val).
  default          dataset.json + imagesTr/TAAD_<N>_0000.nii.gz + labelsTr/TAAD_<N>.nii.gz of every official TRAINING
                   case: N in imagesTr, not in the registry's val_ids (the paper's validation cases, if the trainers or
                   dataset.json name them) and not in test_ids. imagesTs/ and labelsTs/ (the 20 official test cases) are
                   never listed, so no byte of them is transferred. A test id found in imagesTr, an image without its
                   label (or the reverse) or an unknown id raises.
"""
from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path

import yaml

OUT = Path(__file__).with_name("imagetaad_members.json")
REF = "xiaoweixumedicalai/imagetaad/1"
PARTS = [f"imageTAAD.z0{i}" for i in range(1, 7)] + ["imageTAAD.change2zip"]
ROOT = "ImageTAAD/Task068_TAAD"
IMG = re.compile(rf"^{ROOT}/imagesTr/TAAD_(\d+)_0000\.nii\.gz$")
LAB = re.compile(rf"^{ROOT}/labelsTr/TAAD_(\d+)\.nii\.gz$")
TEST = re.compile(rf"^{ROOT}/(imagesTs|labelsTs)/TAAD_(\d+)(_0000)?\.nii\.gz$")


def select(names: list[str], val_ids: set[int], test_ids: set[int], absent: set[int], metadata_only: bool):
    meta = f"{ROOT}/dataset.json"
    if meta not in names:
        raise ValueError("dataset.json missing")
    imgs = {int(m.group(1)): n for n in names if (m := IMG.match(n))}
    labs = {int(m.group(1)): n for n in names if (m := LAB.match(n))}
    tests = {int(m.group(2)) for n in names if (m := TEST.match(n))}
    if set(imgs) != set(labs):
        raise ValueError(f"imagesTr/labelsTr ids differ: {sorted(set(imgs) ^ set(labs))}")
    if set(imgs) & (test_ids | tests):
        raise ValueError(f"official test ids in imagesTr: {sorted(set(imgs) & (test_ids | tests))}")
    if tests != test_ids:
        raise ValueError(f"imagesTs/labelsTs ids {sorted(tests)} differ from the registry test_ids")
    unknown = set(range(1, 124)) - set(imgs) - tests - absent
    if unknown or (set(imgs) | tests) & absent:
        raise ValueError(f"ids neither train, test nor absent: {sorted(unknown)}")
    train = sorted(set(imgs) - val_ids)
    keep = [meta] if metadata_only else [meta] + [imgs[i] for i in train] + [labs[i] for i in train]
    return keep, {"train_cases": 0 if metadata_only else len(train), "val_cases_skipped": len(set(imgs) & val_ids),
                  "test_cases_never_listed": len(tests)}


def build(metadata_only: bool) -> dict:
    from data_engine.fetchers import _RangeFile, kaggle_file_source, split_zip_view
    from data_engine.registry.ledger import DATASETS
    a = yaml.safe_load((DATASETS / "imagetaad.yaml").read_text())["adapter_args"]
    fetch, size, _ = split_zip_view([kaggle_file_source(REF, p) for p in PARTS])
    with zipfile.ZipFile(_RangeFile(size, fetch)) as z:
        names = z.namelist()
    keep, counts = select(names, set(a.get("val_ids") or []), set(a["test_ids"]), set(a["absent_ids"]), metadata_only)
    return {"group": "imagetaad", "source": f"kaggle:{REF}", "parts": PARTS, "archive_members": len(names),
            "stage": "metadata" if metadata_only else "training",
            "rule": "dataset.json" + ("" if metadata_only else " + imagesTr/labelsTr of the official training cases "
                                      "(minus registry val_ids); never imagesTs or labelsTs"),
            "counts": counts, "n_members": len(keep), "members": keep}


def main(argv: list[str]) -> int:
    data = build("--metadata-only" in argv)
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
