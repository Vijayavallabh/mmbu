"""Build the DRAC 2022 member list (fetch_config.yaml drac2022.extract.include_from) for the three drac2022_* entries.

  uv run python -m data_engine.fetch_lists.drac2022_members     # writes drac2022_members.json beside it

Read: only the end records and the central directories of the three approved Zenodo zips (record 10280359, the download
refs of drac2022_lesions, drac2022_image_quality and drac2022_dr_grading), by HTTP range requests: member names, sizes
and CRC-32s, no member data.
Selected (official TRAINING material only):
  <root>/1. Original Images/a. Training Set/<NNN>.png                         images of the three tasks
  A. Segmentation/2. Groundtruths/a. Training Set/<k>. <lesion>/<NNN>.png     lesion masks (task 1, three folders)
  <root>/2. Groundtruths/a. DRAC2022_ <task>_Training Labels.csv              label tables (tasks 2 and 3)
Never selected: <root>/1. Original Images/b. Testing Set/ (65 / 438 / 386 unlabelled official test images). With
fetch_config drac2022.extract.range_members, data_engine.download requests only the listed members (HTTP range
requests, fetchers.remote_zip_members), so no test byte is transferred and no archive is stored. Any member that fits
none of these rules (layout drift) raises, as does a mask without a training image.
Cross-task check: the three tasks share one image pool and one train/test division (paper, Dataset section). A training
member whose file name, or whose (CRC-32, size), equals an official TEST image of any of the three zips would be a
sibling task's test image: the build raises if there is one. Measured 2026-11-26: none; every file name shared by two
zips is byte-identical (1,341 same-name pairs), task-1 training images are a subset of task-2 training images, and
task-3 training images are a subset of task-2 training images.
"""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

OUT = Path(__file__).with_name("drac2022_members.json")
GROUP = "drac2022"
ROOTS = ("A. Segmentation", "B. Image Quality Assessment", "C. Diabetic Retinopathy Grading")
TRAIN, TEST = "a. Training Set", "b. Testing Set"
MASK_DIRS = ("1. Intraretinal Microvascular Abnormalities", "2. Nonperfusion Areas", "3. Neovascularization")
TABLES = {"B. Image Quality Assessment": "a. DRAC2022_ Image Quality Assessment_Training Labels.csv",
          "C. Diabetic Retinopathy Grading": "a. DRAC2022_ Diabetic Retinopathy Grading_Training Labels.csv"}
IMAGE = re.compile(r"^\d+\.png$")


def classify(name: str) -> tuple[str, str]:
    """(kind, file name) of one member: kind 'dir', 'image:train', 'image:test', 'mask:<k>', 'table'. Raises on any
    other member."""
    if name.endswith("/"):
        return "dir", ""
    parts = name.split("/")
    if parts[0] not in ROOTS:
        raise ValueError(f"unexpected member {name!r}")
    if len(parts) == 4 and parts[1] == "1. Original Images" and parts[2] in (TRAIN, TEST) and IMAGE.match(parts[3]):
        return ("image:train" if parts[2] == TRAIN else "image:test"), parts[3]
    if len(parts) == 5 and parts[0] == ROOTS[0] and parts[1:3] == ["2. Groundtruths", TRAIN] and parts[3] in MASK_DIRS \
            and IMAGE.match(parts[4]):
        return f"mask:{parts[3][0]}", parts[4]
    if len(parts) == 3 and parts[1] == "2. Groundtruths" and TABLES.get(parts[0]) == parts[2]:
        return "table", parts[2]
    raise ValueError(f"unexpected member {name!r}")


def select(listings: dict[str, list[tuple[str, int, int]]]) -> tuple[list[str], dict, dict]:
    """listings {root: [(member name, size, crc32)]} -> (sorted training members, counts, cross-task check)."""
    counts: Counter = Counter()
    keep, train_files, test_names, test_keys = [], [], set(), set()
    pair: dict[str, set] = {}
    for root, members in sorted(listings.items()):
        images, masks = set(), []
        for name, size, crc in members:
            kind, base = classify(name)
            if kind == "dir":
                continue
            if not name.startswith(root + "/"):
                raise ValueError(f"member {name!r} outside the zip's root folder {root!r}")
            counts[f"{root[0]}:{kind}"] += 1
            if kind == "image:test":
                test_names.add(base)
                test_keys.add((crc, size))
                continue
            keep.append(name)
            if kind == "image:train":
                images.add(base)
                train_files.append((name, base, crc, size))
                pair.setdefault(base, set()).add((crc, size))
            elif kind.startswith("mask:"):
                masks.append((name, base))
        orphans = [n for n, b in masks if b not in images]
        if orphans:
            raise ValueError(f"{len(orphans)} mask(s) without a training image, e.g. {orphans[:2]}")
        if root in TABLES and f"{root}/2. Groundtruths/{TABLES[root]}" not in keep:
            raise ValueError(f"{root}: training label table {TABLES[root]!r} not in the archive")
    by_name = [n for n, b, c, s in train_files if b in test_names]
    by_bytes = [n for n, b, c, s in train_files if (c, s) in test_keys]
    if by_name or by_bytes:
        raise ValueError(f"training members equal to official test images of a DRAC zip: by name {by_name[:3]}, "
                         f"by CRC-32 and size {by_bytes[:3]}")
    shared = Counter(b for _, b, _, _ in train_files)
    check = {"train_name_equals_test_name": 0, "train_bytes_equal_test_image": 0,
             "train_names_in_several_zips": sum(1 for v in shared.values() if v > 1),
             "train_names_with_differing_bytes": sum(1 for b, keys in pair.items() if len(keys) > 1)}
    return sorted(keep), dict(sorted(counts.items())), check


def refs() -> dict[str, str]:
    """{zip root folder: approved download URL} from the registry (one http ref per drac2022_* entry)."""
    from data_engine.registry.ledger import load_entries
    out = {}
    for e in load_entries().values():
        if (e.get("source") or {}).get("download_group") != GROUP:
            continue
        for r in e["source"].get("download", []):
            root = Path(str(r.get("filename", ""))).stem
            if root not in ROOTS or root in out:
                raise SystemExit(f"{e['id']}: unexpected or duplicate DRAC ref {r.get('filename')!r}")
            out[root] = str(r["ref"])
    if sorted(out) != sorted(ROOTS):
        raise SystemExit(f"drac2022 refs found for {sorted(out)}, expected {list(ROOTS)}")
    return out


def build() -> dict:
    from data_engine.fetchers import _http_size, _pinned_range, _RangeFile
    listings, sources = {}, []
    for root, url in sorted(refs().items()):
        size = _http_size(url)
        with zipfile.ZipFile(_RangeFile(size, _pinned_range(url))) as z:
            infos = z.infolist()
        listings[root] = [(i.filename, i.file_size, i.CRC) for i in infos]
        sources.append({"url": url, "archive_bytes": size, "archive_members": len(infos)})
    keep, counts, check = select(listings)
    return {"group": GROUP, "sources": sources,
            "rule": "per zip: '1. Original Images/a. Training Set/<NNN>.png', the three task-1 mask folders under "
                    "'2. Groundtruths/a. Training Set/', and the task-2/3 '..._Training Labels.csv'; never "
                    "'1. Original Images/b. Testing Set/'",
            "counts": counts, "cross_task_check": check, "n_members": len(keep),
            "sha256_of_names": hashlib.sha256("\n".join(keep).encode()).hexdigest(), "members": keep}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
