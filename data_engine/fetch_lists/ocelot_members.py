"""Build the OCELOT member list (fetch_config.yaml ocelot.extract.include_from).

  uv run python -m data_engine.fetch_lists.ocelot_members      # writes ocelot_members.json beside it

ocelot2023_v1.0.1.zip (Zenodo record 8417503, registry ocelot_*) packs the official train, val and test splits in one
archive. The registry entries use only the official TRAINING split (split.use [train], organizer clarification
2026-10-19), so the list holds exactly the four files of every train id (adapter_args.split_ids.train, 001-400:
images/train/{cell,tissue}/NNN.jpg, annotations/train/cell/NNN.csv, annotations/train/tissue/NNN.png) plus the
split-agnostic metadata.json. With fetch_config ocelot.extract.range_members, data_engine.download streams only these
members by HTTP range requests (data_engine.fetchers.remote_zip_members), so no validation or test byte is downloaded.
The names follow the layout in the registry's source.download note (central directory read 2026-10-25); a name the
archive does not hold is simply not selected, and the download log records how many members were selected.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

OUT = Path(__file__).with_name("ocelot_members.json")
ROOT = "ocelot2023_v1.0.1"


def train_range() -> tuple[int, int]:
    """(first, last) train id from the registry (identical in all 12 ocelot_* entries, else an error)."""
    from data_engine.registry.ledger import load_entries
    ranges = {tuple((e.get("adapter_args") or {}).get("split_ids", {}).get("train") or ())
              for e in load_entries().values() if (e.get("source") or {}).get("download_group") == "ocelot"}
    if len(ranges) != 1 or len(next(iter(ranges))) != 2:
        raise SystemExit(f"ocelot entries disagree on split_ids.train: {sorted(ranges)}")
    return next(iter(ranges))


def build(first: int, last: int) -> dict:
    members = [f"{ROOT}/metadata.json"]
    for i in range(first, last + 1):
        members += [f"{ROOT}/images/train/cell/{i:03d}.jpg", f"{ROOT}/images/train/tissue/{i:03d}.jpg",
                    f"{ROOT}/annotations/train/cell/{i:03d}.csv", f"{ROOT}/annotations/train/tissue/{i:03d}.png"]
    members = sorted(members)
    return {"group": "ocelot",
            "rule": f"the four files of every official train id {first:03d}-{last:03d} (images/train/{{cell,tissue}}/NNN.jpg, "
                    "annotations/train/cell/NNN.csv, annotations/train/tissue/NNN.png) + metadata.json; no val or test member",
            "sha256_of_names": hashlib.sha256("\n".join(members).encode()).hexdigest(),
            "members": members}


def main() -> int:
    data = build(*train_range())
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print(f"{OUT}: {len(data['members'])} members")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
