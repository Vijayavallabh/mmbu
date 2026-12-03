"""Build the Chákṣu member list (fetch_config.yaml chaksu.extract.include_from) AFTER the ledger stamp.

  uv run python -m data_engine.fetch_lists.chaksu_members     # writes chaksu_members.json

Train.zip (figshare 20123135, file 37875672; registry chaksu_glaucoma, its one download ref) is the official TRAINING
archive; Test.zip is not a ref and is never read. Its central directory (read at registration, 2026-12-02, no member data)
holds 49,241 entries under Train/ and __MACOSX/:
  Train/1.0_Original_Fundus_Images/<device>/<photograph>   Bosch 104, Forus 95, Remidio 810 (.JPG / .jpg / .png)
  Train/2.0_ ... 5.0_<...>/                                 the experts' outlines and fused masks (large TIFF / PNG files)
  Train/6.0_Glaucoma_Decision/Majority/<device>.csv          disc / cup measurements of the fused majority outlines (the
                                                            member review of 2026-12-03 found no decision column for
                                                            Bosch and Forus; adapters/custom/chaksu.py)
  Train/6.0_Glaucoma_Decision/Glaucoma_Decision_Comparison_<device>_majority.csv
                                                            the five experts' decisions and their majority (the label
                                                            source)
  Train/6.0_Glaucoma_Decision/{Expert <k>,Mean,Median}/     per-expert decisions and comparison tables (not listed)
The list holds the 1,009 photographs and the six majority / comparison tables, nothing else. Only the end records and the
central directory are read here: HTTP range requests through figshare's storage redirect, after the ledger gate
(assert_download_allowed) and a check that the archive size equals the registered bytes. A member outside Train/ and
__MACOSX/ (e.g. a Test/ folder), a device folder other than the three, a photograph count other than the registered one,
a missing table or a listed member that matches fetch_config chaksu.extract.exclude raises (layout drift). With
extract.range_members, data_engine.download streams only the listed members (fetchers.remote_zip_members): the archive is
never stored and no annotation image is transferred.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

OUT = Path(__file__).with_name("chaksu_members.json")
ENTRY = "chaksu_glaucoma"
GROUP = "chaksu"
DEVICES = {"Bosch": 104, "Forus": 95, "Remidio": 810}        # registry adapter_args.devices
PHOTO = re.compile(r"^Train/1\.0_Original_Fundus_Images/(?P<device>[^/]+)/(?P<name>[^/]+)$")
TABLES = tuple(f"Train/6.0_Glaucoma_Decision/Majority/{d}.csv" for d in DEVICES) + \
    tuple(f"Train/6.0_Glaucoma_Decision/Glaucoma_Decision_Comparison_{d}_majority.csv" for d in DEVICES)
IMG_EXT = (".jpg", ".jpeg", ".png")
META = re.compile(r"(^|/)(\.DS_Store|Thumbs\.db|\._[^/]*)$")


def select(names: list[str]) -> tuple[list[str], dict]:
    """(sorted kept members, counts): the photographs of the three device folders and the six decision tables. Raises
    ValueError on a member outside Train/ and __MACOSX/, on an unknown device folder or file type there, on a photograph
    count other than DEVICES and on a missing table."""
    keep, counts = [], Counter()
    names = list(names)
    for name in names:
        top = name.split("/", 1)[0]
        if top not in ("Train", "__MACOSX"):
            raise ValueError(f"unexpected member {name!r} (only Train/ and __MACOSX/ belong to the training archive)")
        if top == "__MACOSX" or name.endswith("/") or META.search(name):
            counts["skipped_metadata_or_folders"] += 1
            continue
        m = PHOTO.match(name)
        if m:
            if m["device"] not in DEVICES:
                raise ValueError(f"unexpected device folder in {name!r}")
            if not m["name"].lower().endswith(IMG_EXT):
                raise ValueError(f"unexpected file type {name!r}")
            counts[f"photographs_{m['device']}"] += 1
            keep.append(name)
            continue
        if name in TABLES:
            counts["decision_tables"] += 1
            keep.append(name)
            continue
        counts["not_listed"] += 1
    for d, n in DEVICES.items():
        if counts[f"photographs_{d}"] != n:
            raise ValueError(f"{d}: {counts[f'photographs_{d}']} photographs, expected {n}")
    missing = sorted(set(TABLES) - set(keep))
    if missing:
        raise ValueError(f"decision tables missing: {missing}")
    return sorted(keep), dict(sorted(counts.items()))


def excluded(name: str, exclude) -> bool:
    """Same matching as data_engine.download extract excludes: a glob also covers everything below it."""
    name = name.lstrip("/")
    return any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(name, p.rstrip("/") + "/*") for p in exclude)


def config_exclude() -> list[str]:
    from data_engine.fetchers import load_config
    return list(((load_config().get(GROUP) or {}).get("extract") or {}).get("exclude") or [])


def build() -> dict:
    from data_engine.fetchers import _RangeFile, figshare_file_source
    from data_engine.registry.ledger import assert_download_allowed, load_entries
    entry = load_entries()[ENTRY]
    (ref,) = entry["source"]["download"]
    url = str(ref["ref"])
    assert_download_allowed(ENTRY, url)                  # before any request: an unstamped row stops here
    fetch, size = figshare_file_source(url)
    if size != int(ref["bytes"]):
        raise SystemExit(f"{url}: {size} bytes, registered {ref['bytes']}: not listing a different file")
    with zipfile.ZipFile(_RangeFile(size, fetch)) as z:
        infos = z.infolist()
    names = [i.filename for i in infos]
    keep, counts = select(names)
    exclude = config_exclude()                           # parsed once (fetch_config.yaml is large)
    hit = [n for n in keep if excluded(n, exclude)]
    if hit:
        raise SystemExit(f"{len(hit)} listed members match {GROUP}.extract.exclude, e.g. {hit[:3]}")
    by = {i.filename: i for i in infos}
    return {"group": GROUP, "source": url, "archive_bytes": size, "archive_members": len(names),
            "archive_files": sum(not i.is_dir() for i in infos),
            "rule": "Train/1.0_Original_Fundus_Images/{Bosch,Forus,Remidio}/<photograph> (104 / 95 / 810) and "
                    "Train/6.0_Glaucoma_Decision/Majority/<device>.csv + Glaucoma_Decision_Comparison_<device>_majority.csv",
            "counts": counts, "n_members": len(keep), "compressed_bytes": sum(by[n].compress_size for n in keep),
            "uncompressed_bytes": sum(by[n].file_size for n in keep),
            "sha256_of_names": hashlib.sha256("\n".join(keep).encode()).hexdigest(), "members": keep}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
