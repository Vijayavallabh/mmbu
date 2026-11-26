"""Build the Wound-Healing Collagen member list (fetch_config.yaml wound_collagen.extract.include_from) for the registry
entry wound_collagen_shg_timepoint (role msv_ood, evaluation only).

  uv run python -m data_engine.fetch_lists.wound_collagen_members     # writes wound_collagen_members.json beside it

Read: only the end records and the central directory of the approved Zenodo zip (record 22161880, the entry's one
download ref; the ledger gate is checked first), by HTTP range requests: member names, sizes and CRC-32s, no member data.
Selected (the second-harmonic generation part only, as the registry ref note asks):
  Wound_Healing_Collagen_Dataset/README.md                                             dataset README (both parts)
  Wound_Healing_Collagen_Dataset/SHG_dataset/SHG_image_metadata.csv                    image-level metadata
  Wound_Healing_Collagen_Dataset/SHG_dataset/SHG_animal_level_cross_validation_splits/fold<k>_{train,test}.txt
  Wound_Healing_Collagen_Dataset/SHG_dataset/SHG_images/<d>day/mice<n>/<d>day_mice<n>_image<i>.png
Never selected: Wound_Healing_Collagen_Dataset/MT_dataset/ (the Masson's trichrome brightfield part, not registered).
The 'fold<k>_test' lists are the authors' animal-level cross-validation folds, not an official test split (the record has
none). Any member that fits none of these rules (layout drift) raises, as does an SHG image whose folder and file name
disagree on the day or the animal.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

OUT = Path(__file__).with_name("wound_collagen_members.json")
ENTRY = "wound_collagen_shg_timepoint"
ROOT = "Wound_Healing_Collagen_Dataset"
SHG_IMAGE = re.compile(rf"^{ROOT}/SHG_dataset/SHG_images/(?P<d>\d+)day/mice(?P<n>\d+)/"
                       r"(?P<d2>\d+)day_mice(?P<n2>\d+)_image(?P<i>\d+)\.png$")
SHG_FOLD = re.compile(rf"^{ROOT}/SHG_dataset/SHG_animal_level_cross_validation_splits/fold\d+_(?:train|test)\.txt$")
SHG_TABLES = {f"{ROOT}/README.md", f"{ROOT}/SHG_dataset/SHG_image_metadata.csv"}
MT_PREFIX = f"{ROOT}/MT_dataset/"


def classify(name: str) -> str:
    """'dir', 'shg_image', 'shg_fold', 'table' or 'mt' (never selected); any other member raises."""
    if name.endswith("/"):
        return "dir"
    if name.startswith(MT_PREFIX):
        return "mt"
    if name in SHG_TABLES:
        return "table"
    if SHG_FOLD.match(name):
        return "shg_fold"
    m = SHG_IMAGE.match(name)
    if m:
        if (m["d"], m["n"]) != (m["d2"], m["n2"]):
            raise ValueError(f"folder and file name disagree: {name!r}")
        return "shg_image"
    raise ValueError(f"unexpected member {name!r}")


def select(members: list[tuple[str, int, int]]) -> tuple[list[str], dict]:
    """[(member name, size, crc32)] -> (sorted selected members, counts)."""
    counts: Counter = Counter()
    keep, animals, days = [], set(), Counter()
    for name, size, _ in members:
        kind = classify(name)
        if kind == "dir":
            continue
        counts[kind] += 1
        counts[f"{kind}_bytes"] += size
        if kind == "mt":
            continue
        keep.append(name)
        if kind == "shg_image":
            m = SHG_IMAGE.match(name)
            animals.add((m["d"], m["n"]))
            days[f"day_{m['d']}"] += 1
    for t in sorted(SHG_TABLES):
        if t not in keep:
            raise ValueError(f"{t} not in the archive")
    counts.update({f"shg_images_{k}": v for k, v in days.items()})
    counts["shg_animals"] = len(animals)
    return sorted(keep), dict(sorted(counts.items()))


def ref_url() -> str:
    from data_engine.registry.ledger import load_entries
    refs = load_entries()[ENTRY]["source"]["download"]
    if len(refs) != 1:
        raise SystemExit(f"{ENTRY}: expected one download ref, found {len(refs)}")
    return str(refs[0]["ref"])


def build() -> dict:
    import zipfile
    from data_engine.fetchers import _http_size, _pinned_range, _RangeFile
    from data_engine.registry.ledger import assert_download_allowed
    url = ref_url()
    assert_download_allowed(ENTRY, url)
    size = _http_size(url)
    with zipfile.ZipFile(_RangeFile(size, _pinned_range(url))) as z:
        infos = z.infolist()
    keep, counts = select([(i.filename, i.file_size, i.CRC) for i in infos])
    return {"entry": ENTRY, "source": {"url": url, "archive_bytes": size, "archive_members": len(infos)},
            "rule": "README.md, SHG_dataset/SHG_image_metadata.csv, SHG_dataset/SHG_animal_level_cross_validation_splits/"
                    "fold<k>_{train,test}.txt and SHG_dataset/SHG_images/<d>day/mice<n>/*.png; never MT_dataset/",
            "counts": counts, "n_members": len(keep),
            "sha256_of_names": hashlib.sha256("\n".join(keep).encode()).hexdigest(), "members": keep}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
