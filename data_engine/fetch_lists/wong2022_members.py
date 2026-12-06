"""Build the Wong 2022 member list (fetch_config.yaml wong2022_amyloid.extract.include_from) for the registry entry
wong2022_amyloid_consensus, after the ledger row is approved and the four fold CSVs (the entry's GitHub refs) are fetched.

  uv run python -m data_engine.download wong2022_amyloid_consensus      # fetches the CSVs; the zip ref is deferred
  uv run python -m data_engine.fetch_lists.wong2022_members            # writes wong2022_members.json beside it
  uv run python -m data_engine.download wong2022_amyloid_consensus      # range-fetches only the listed members

Read: the four training-fold CSVs on disk (their git blob SHA-1s are checked against the registry), and only the end
records and the central directory of tile_seg.zip (the entry's zip ref; the ledger gate is checked first), by HTTP range
requests: member names, sizes and CRC-32s, no member data. Selected: tile_seg/blobs/<imagename> for every imagename of
the folds. Never selected: every other candidate image, including the phase-one hold-out test and phase-two images (the
test CSVs are never fetched, so their names are never known here). A named image missing from the archive raises.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

OUT = Path(__file__).with_name("wong2022_members.json")
ENTRY = "wong2022_amyloid_consensus"
PREFIX = "tile_seg/blobs/"


def select(image_names: list[str], archive_names: set[str]) -> list[str]:
    keep = sorted(PREFIX + n for n in set(image_names))
    missing = [n for n in keep if n not in archive_names]
    if missing:
        raise ValueError(f"{len(missing)} fold images are not in tile_seg.zip, e.g. {missing[:3]}")
    if any("test" in n.lower() for n in keep):
        raise ValueError("a selected member looks like test material")
    return keep


def build() -> dict:
    import zipfile
    from data_engine.adapters.core import Context
    from data_engine.adapters.custom.wong2022_amyloid import fold_rows
    from data_engine.download import raw_dir
    from data_engine.fetchers import _http_size, _pinned_range, _RangeFile
    from data_engine.registry.ledger import assert_download_allowed, load_entries
    entry = load_entries()[ENTRY]
    raw = raw_dir(entry)
    rows = fold_rows(Context(entry, raw, raw.parent / f"{raw.name}__work", entry["adapter_args"]))
    (ref,) = [r for r in entry["source"]["download"] if str(r.get("filename", "")).endswith(".zip")]
    url = str(ref["ref"])
    assert_download_allowed(ENTRY, url)
    size = _http_size(url)
    if size != int(ref["bytes"]):
        raise SystemExit(f"tile_seg.zip is {size} bytes, registered {ref['bytes']}")
    with zipfile.ZipFile(_RangeFile(size, _pinned_range(url))) as z:
        names = {i.filename for i in z.infolist()}
    keep = select(list(rows), names)
    return {"entry": ENTRY, "source": {"url": url, "archive_bytes": size, "archive_members": len(names)},
            "rule": "tile_seg/blobs/<imagename> of the four training-fold CSVs (val_fold_<k>_thresholding_2.csv)",
            "n_members": len(keep), "sha256_of_names": hashlib.sha256("\n".join(keep).encode()).hexdigest(),
            "members": keep}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
