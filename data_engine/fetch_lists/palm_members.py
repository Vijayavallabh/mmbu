"""Build the PALM member list (fetch_config.yaml palm.extract.include_from) for palm_pathologic_myopia / palm_segmentation.

  uv run python -m data_engine.fetch_lists.palm_members     # writes palm_members.json beside it

Reads only the end records and central directory of the approved PALM.zip (Springer Nature figshare file 37786152), by
HTTP range requests through figshare's signed storage redirect (fetchers.figshare_file_source): member names, sizes and
CRC-32s, no member data. The zip packs the three official parts (data descriptor, Data Records: 'Data is provided already
partitioned in folders Training set, Validation set and Test set'; in the archive PALM/Training, PALM/Validation,
PALM/Testing).
Selected (official training part only):
  PALM/Training/Images/<name>.jpg                       the 400 training photographs
  PALM/Training/Disc Masks/<name>.bmp                   optic disc masks
  PALM/Training/Lesion Masks/{Atrophy,Detachment}/<name>.bmp   lesion masks
  PALM/Training/Classification Labels.xlsx              PM / non-PM label per image
  PALM/Training/Supplementary Information.xlsx          device and photo-centring codes (checked against Table 1)
Never selected: every member of PALM/Validation/ and PALM/Testing/, PALM/Training/Fovea Localization.xlsx (fovea points:
no task type takes a point), .DS_Store files, __MACOSX/ resource forks and directory entries. A member that fits none of
these rules (layout drift), a training mask without its training image, or a training image count other than 400 raises.
"""
from __future__ import annotations

import json
import re
import zipfile
from collections import Counter
from pathlib import Path

OUT = Path(__file__).with_name("palm_members.json")
GROUP = "palm"
ENTRY = "palm_pathologic_myopia"
URL = "https://ndownloader.figshare.com/files/37786152"
TRAIN = "PALM/Training/"
IMAGE = re.compile(r"^PALM/Training/Images/(?P<stem>[A-Z]\d{4})\.jpg$")
MASK = re.compile(r"^PALM/Training/(?P<kind>Disc Masks|Lesion Masks/Atrophy|Lesion Masks/Detachment)/(?P<stem>[A-Z]\d{4})\.bmp$")
WORKBOOKS = {"PALM/Training/Classification Labels.xlsx": True, "PALM/Training/Supplementary Information.xlsx": True,
             "PALM/Training/Fovea Localization.xlsx": False}
OTHER_PARTS = ("PALM/Validation/", "PALM/Testing/")
N_TRAIN_IMAGES = 400


def select(names: list[str]) -> tuple[list[str], dict]:
    keep, counts, images, masks = [], Counter(), set(), []
    for n in names:
        base = n.rsplit("/", 1)[-1]
        if n.endswith("/") or n.startswith("__MACOSX/") or base == ".DS_Store":
            counts["skipped:dir_macosx_or_ds_store"] += 1
            continue
        if n.startswith(OTHER_PARTS):
            counts[f"skipped:{n.split('/')[1].lower()}"] += 1
            continue
        if n in WORKBOOKS:
            if WORKBOOKS[n]:
                keep.append(n)
                counts["workbook"] += 1
            else:
                counts["skipped:fovea_workbook"] += 1
            continue
        m = IMAGE.match(n)
        if m:
            keep.append(n)
            images.add(m["stem"])
            counts["image"] += 1
            continue
        m = MASK.match(n)
        if m:
            keep.append(n)
            masks.append(m["stem"])
            counts[f"mask:{m['kind']}"] += 1
            continue
        raise ValueError(f"palm: unexpected member {n!r}")
    if len(images) != N_TRAIN_IMAGES:
        raise ValueError(f"palm: {len(images)} training images, expected {N_TRAIN_IMAGES}")
    orphans = sorted(set(masks) - images)
    if orphans:
        raise ValueError(f"palm: training masks without a training image: {orphans[:10]}")
    if not all(w in keep for w, wanted in WORKBOOKS.items() if wanted):
        raise ValueError("palm: a training workbook is missing")
    return sorted(keep), dict(sorted(counts.items()))


def build() -> dict:
    from data_engine.fetchers import _RangeFile, figshare_file_source
    from data_engine.registry.ledger import assert_download_allowed
    assert_download_allowed(ENTRY, URL)
    fetch, size = figshare_file_source(URL)
    with zipfile.ZipFile(_RangeFile(size, fetch)) as z:
        infos = z.infolist()
    names = [i.filename for i in infos]
    keep, counts = select(names)
    kept = set(keep)
    return {"group": GROUP, "source": URL, "archive_bytes": size, "archive_members": len(names),
            "rule": "PALM/Training/ images, Disc Masks, Lesion Masks/{Atrophy,Detachment}, Classification Labels.xlsx and "
                    "Supplementary Information.xlsx; never PALM/Validation/, PALM/Testing/, Fovea Localization.xlsx, "
                    ".DS_Store or __MACOSX/",
            "counts": counts, "n_members": len(keep),
            "bytes_uncompressed": sum(i.file_size for i in infos if i.filename in kept),
            "bytes_compressed": sum(i.compress_size for i in infos if i.filename in kept),
            "members": keep}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
