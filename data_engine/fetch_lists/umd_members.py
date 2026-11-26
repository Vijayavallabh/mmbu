"""Build the UMD member list (fetch_config.yaml umd_uterine_myoma.extract.include_from) for umd_uterine_myoma.

  uv run python -m data_engine.fetch_lists.umd_members     # writes umd_members.json beside it

Read: only the end records and central directory of the approved UMD.zip (figshare file 44111183), by HTTP range
requests through figshare's signed storage redirect (fetchers.figshare_file_source): member names, sizes and CRC-32s,
no member data.
Layout (read 2026-11-26): UMD/UMD_221129_<NNN>/ for NNN 001-300, each with the sagittal T2 volume
UMD_221129_<NNN>_t2.nii.gz, one label map and the DICOM series UMD_221129_<NNN>_<k>.dcm. The label map is
UMD_221129_<NNN>_seg.nii.gz in 266 cases, UMD_221129_<NNN>_seq.nii.gz in 33 and UMD_2221129_037_seg.nii.gz in case 037
(the authors' typos; LABEL below accepts these three spellings with the case's own number). Five cases hold an empty
numbered sub-folder (only .DS_Store); there are .DS_Store files and __MACOSX/ resource forks.
Selected: the T2 volume and the label map of every case. Never selected: the DICOM series (the NIfTI volumes are the
same acquisitions; the adapter reads only the NIfTI pair), .DS_Store, __MACOSX/ and directory entries. No official
split exists, so nothing is test material. A member that fits none of the rules (layout drift), a case without exactly
one T2 volume and one label map, or a case number outside 001-300 raises.
"""
from __future__ import annotations

import json
import re
import zipfile
from collections import Counter
from pathlib import Path

OUT = Path(__file__).with_name("umd_members.json")
GROUP = "umd_uterine_myoma"
ENTRY = "umd_uterine_myoma"
URL = "https://ndownloader.figshare.com/files/44111183"
CASE = re.compile(r"^UMD/UMD_221129_(?P<n>\d{3})/(?P<rest>.*)$")
T2 = re.compile(r"^UMD_221129_(?P<n>\d{3})_t2\.nii\.gz$")
LABEL = re.compile(r"^UMD_2?221129_(?P<n>\d{3})_se[gq]\.nii\.gz$")
DICOM = re.compile(r"^UMD_221129_(?P<n>\d{3})_\d+\.dcm$")
EMPTY_DIR = re.compile(r"^\d+/(\.DS_Store)?$")


def select(names: list[str]) -> tuple[list[str], dict]:
    keep, counts = [], Counter()
    per_case: dict[int, Counter] = {}
    for n in names:
        if n.startswith("__MACOSX/") or n in ("UMD/", "UMD/.DS_Store"):
            counts["skipped:macosx_or_root"] += 1
            continue
        m = CASE.match(n)
        if not m:
            raise ValueError(f"umd: unexpected member {n!r}")
        case, rest = int(m["n"]), m["rest"]
        if not 1 <= case <= 300:
            raise ValueError(f"umd: case number outside 001-300: {n!r}")
        c = per_case.setdefault(case, Counter())
        if rest == "":
            counts["skipped:dir"] += 1
            continue
        if rest == ".DS_Store" or EMPTY_DIR.match(rest):
            counts["skipped:ds_store_or_empty_dir"] += 1
            continue
        for kind, rx in (("t2", T2), ("label", LABEL), ("dicom", DICOM)):
            mm = rx.match(rest)
            if mm:
                if int(mm["n"]) != case:
                    raise ValueError(f"umd: file of another case in its folder: {n!r}")
                c[kind] += 1
                break
        else:
            raise ValueError(f"umd: unexpected member {n!r}")
        if kind == "dicom":
            counts["skipped:dicom"] += 1
            continue
        keep.append(n)
        counts[f"selected:{kind}"] += 1
        if kind == "label" and not rest.startswith(f"UMD_221129_{case:03d}_seg."):
            counts["label_name_typo"] += 1
    bad = sorted(k for k, c in per_case.items() if c["t2"] != 1 or c["label"] != 1)
    if bad or sorted(per_case) != list(range(1, 301)):
        raise ValueError(f"umd: cases without exactly one T2 volume and one label map, or missing cases: {bad[:10]}")
    return sorted(keep), dict(counts)


def build() -> dict:
    from data_engine.fetchers import _RangeFile, figshare_file_source
    from data_engine.registry.ledger import assert_download_allowed
    assert_download_allowed(ENTRY, URL)
    fetch, size = figshare_file_source(URL)
    with zipfile.ZipFile(_RangeFile(size, fetch)) as z:
        infos = z.infolist()
    names = [i.filename for i in infos]
    keep, counts = select(names)
    sizes = {i.filename: i.file_size for i in infos}
    return {"group": GROUP, "source": URL, "archive_bytes": size, "archive_members": len(names),
            "rule": "UMD/UMD_221129_<NNN>/<case>_t2.nii.gz + the case's label map (_seg / _seq / UMD_2221129_037_seg "
                    "spellings) for cases 001-300; never the DICOM series, .DS_Store or __MACOSX/",
            "counts": counts, "selected_bytes": sum(sizes[n] for n in keep), "n_members": len(keep), "members": keep}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
