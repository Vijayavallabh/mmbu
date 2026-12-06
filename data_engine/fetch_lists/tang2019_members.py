"""Build the Tang 2019 member list (fetch_config.yaml tang2019_plaques.extract.include_from) for the registry entry
tang2019_amyloid_plaques, after the ledger row is approved.

  uv run python -m data_engine.fetch_lists.tang2019_members     # writes tang2019_members.json beside it

Read: only the end records and the central directory of Tiles.zip (Zenodo record 1470797, the entry's one download ref;
the ledger gate is checked first), by HTTP range requests: member names, sizes and CRC-32s, no member data.
Selected: tiles/train.csv and the training tiles tiles/train/<WSI>/(neg_)<WSI>_<row>_<col>_<k>.jpg.
Never selected: tiles/validation/, tiles/hold-out/ and their CSVs (the official validation and hold-out test sets).
Any other member raises (layout drift), as do per-WSI counts that differ from the registry's adapter_args.wsi_tiles and a
selection whose name digest differs from adapter_args.members_sha256 (the selection read at registration, 2026-12-04).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

OUT = Path(__file__).with_name("tang2019_members.json")
ENTRY = "tang2019_amyloid_plaques"
TRAIN_TILE = re.compile(r"^tiles/train/(?P<wsi>[^/]+)/(?:neg_)?(?P=wsi)_\d+_\d+_\d+\.jpg$")
HELD = re.compile(r"^tiles/(?:validation|hold-out)(?:/|\.csv$)")
TABLES = {"tiles/train.csv"}


def classify(name: str) -> str:
    """'dir', 'tile', 'table' or 'held' (never selected); any other member raises."""
    if name.endswith("/"):
        return "dir"
    if HELD.match(name):
        return "held"
    if name in TABLES:
        return "table"
    if TRAIN_TILE.match(name):
        return "tile"
    raise ValueError(f"unexpected member {name!r}")


def select(names: list[str], wsi_tiles: dict[str, int]) -> tuple[list[str], dict]:
    counts, per_wsi, keep = Counter(), Counter(), []
    for name in names:
        kind = classify(name)
        counts[kind] += 1
        if kind in ("dir", "held"):
            continue
        keep.append(name)
        if kind == "tile":
            per_wsi[TRAIN_TILE.match(name)["wsi"]] += 1
    if TABLES - set(keep):
        raise ValueError(f"{sorted(TABLES - set(keep))} not in the archive")
    if dict(per_wsi) != {str(k): int(v) for k, v in wsi_tiles.items()}:
        raise ValueError(f"per-WSI training tiles {dict(per_wsi)} differ from the registry's wsi_tiles")
    return sorted(keep), dict(sorted(counts.items()))


def build() -> dict:
    import zipfile
    from data_engine.fetchers import _http_size, _pinned_range, _RangeFile
    from data_engine.registry.ledger import assert_download_allowed, load_entries
    entry = load_entries()[ENTRY]
    refs = entry["source"]["download"]
    if len(refs) != 1:
        raise SystemExit(f"{ENTRY}: expected one download ref, found {len(refs)}")
    url = str(refs[0]["ref"])
    assert_download_allowed(ENTRY, url)
    size = _http_size(url)
    if size != int(refs[0]["bytes"]):
        raise SystemExit(f"Tiles.zip is {size} bytes, registered {refs[0]['bytes']}")
    with zipfile.ZipFile(_RangeFile(size, _pinned_range(url))) as z:
        names = [i.filename for i in z.infolist()]
    keep, counts = select(names, entry["adapter_args"]["wsi_tiles"])
    digest = hashlib.sha256("\n".join(keep).encode()).hexdigest()
    if digest != entry["adapter_args"]["members_sha256"]:
        raise SystemExit(f"selected members' digest {digest} differs from the registry's members_sha256")
    return {"entry": ENTRY, "source": {"url": url, "archive_bytes": size, "archive_members": len(names)},
            "rule": "tiles/train.csv and tiles/train/<WSI>/(neg_)<WSI>_<row>_<col>_<k>.jpg; never tiles/validation*, "
                    "tiles/hold-out*", "counts": counts, "n_members": len(keep), "sha256_of_names": digest,
            "members": keep}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
