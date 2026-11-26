"""Build the HVSMR-2.0 member list (fetch_config.yaml hvsmr2.extract.include_from) for hvsmr2_whole_heart.

  uv run python -m data_engine.fetch_lists.hvsmr2_members     # writes hvsmr2_members.json beside it

Read first: <raw>/hvsmr2/_downloads/hvsmr_technical.csv (the registry's metadata ref, fetched before the zip: data_engine
.download defers archive refs until this list exists), whose column HVSMR2016 is 'train' (pat0-9), 'test' (pat10-19) or
'no' (pat20-59, new in HVSMR-2.0). Then only the end records and central directory of the approved cropped.zip
(figshare file 44561792), by HTTP range requests through figshare's signed storage redirect
(fetchers.figshare_file_source): member names, sizes and CRC-32s, no member data.
Selected: cropped/pat<N>_cropped.nii.gz and cropped/pat<N>_cropped_seg.nii.gz of every case whose HVSMR2016 value is not
'test' (registry batch 4 checklist item 4b, user 2026-11-26: the HVSMR 2016 challenge test cases are skipped).
Never selected: the HVSMR 2016 test cases (all three files each), every pat<N>_cropped_seg_endpoints.nii.gz (optional
vessel zones, registry adapter_args.not_used), __MACOSX/ resource forks and directory entries. A member that fits none
of these rules (layout drift), a case missing from the CSV, an HVSMR2016 value other than train/test/no, or a case
without both selected files raises.
"""
from __future__ import annotations

import csv
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

OUT = Path(__file__).with_name("hvsmr2_members.json")
GROUP = "hvsmr2"
ENTRY = "hvsmr2_whole_heart"
URL = "https://ndownloader.figshare.com/files/44561792"
CSV = Path("/home/prachh/work/mmbu/raw/hvsmr2/_downloads/hvsmr_technical.csv")
MEMBER = re.compile(r"^cropped/pat(?P<n>\d+)_cropped(?P<kind>|_seg|_seg_endpoints)\.nii\.gz$")
WANT = {"": "image", "_seg": "label"}


def hvsmr2016_split(path: Path) -> dict[int, str]:
    """pat number -> HVSMR2016 value ('train' | 'test' | 'no') from hvsmr_technical.csv (blank trailing rows ignored)."""
    out: dict[int, str] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if not (row.get("Pat") or "").strip():
                continue
            value = row["HVSMR2016"].strip().lower()
            if value not in ("train", "test", "no"):
                raise ValueError(f"hvsmr2: unexpected HVSMR2016 value {value!r} for Pat {row['Pat']}")
            out[int(row["Pat"])] = value
    return out


def select(names: list[str], split: dict[int, str]) -> tuple[list[str], dict]:
    keep, counts, seen = [], Counter(), Counter()
    for n in names:
        if n.endswith("/") or n.startswith("__MACOSX/"):
            counts["skipped:dir_or_macosx"] += 1
            continue
        m = MEMBER.match(n)
        if not m:
            raise ValueError(f"hvsmr2: unexpected member {n!r}")
        pid, kind = int(m["n"]), m["kind"]
        if pid not in split:
            raise ValueError(f"hvsmr2: case pat{pid} is not in hvsmr_technical.csv")
        if split[pid] == "test":
            counts["skipped:hvsmr2016_test"] += 1
            continue
        if kind not in WANT:
            counts["skipped:endpoints"] += 1
            continue
        keep.append(n)
        seen[pid] += 1
        counts[f"{WANT[kind]}:{split[pid]}"] += 1
    incomplete = sorted(p for p, v in split.items() if v != "test" and seen[p] != 2)
    if incomplete:
        raise ValueError(f"hvsmr2: cases without both image and label map: {incomplete}")
    return sorted(keep), dict(counts)


def build() -> dict:
    from data_engine.fetchers import _RangeFile, figshare_file_source
    from data_engine.registry.ledger import assert_download_allowed
    assert_download_allowed(ENTRY, URL)
    split = hvsmr2016_split(CSV)
    fetch, size = figshare_file_source(URL)
    with zipfile.ZipFile(_RangeFile(size, fetch)) as z:
        names = z.namelist()
    keep, counts = select(names, split)
    return {"group": GROUP, "source": URL, "archive_bytes": size, "archive_members": len(names),
            "rule": "cropped/pat<N>_cropped.nii.gz + cropped/pat<N>_cropped_seg.nii.gz of the cases whose "
                    "hvsmr_technical.csv HVSMR2016 value is not 'test'; never the HVSMR 2016 test cases, the "
                    "_cropped_seg_endpoints files or __MACOSX/",
            "hvsmr2016_test_cases": sorted(f"pat{p}" for p, v in split.items() if v == "test"),
            "counts": counts, "n_members": len(keep), "members": keep}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
