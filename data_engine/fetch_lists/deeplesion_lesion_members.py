"""Build the DeepLesion member list (fetch_config.yaml deeplesion_lesion.extract.include_from).

  uv run python -m data_engine.fetch_lists.deeplesion_lesion_members   # writes deeplesion_lesion_members.json beside it

Two passes of `uv run python -m data_engine.download deeplesion_lesion`:
  1. No list yet: DL_info.csv and MD5_checksums.txt are fetched and the 56 Images_png zips are deferred.
  2. With the list: each zip in turn is downloaded, md5-checked, and only its listed members are written; then it is
     deleted.
The list holds the exact member names 'Images_png/<patient>_<study>_<series>/<slice>.png' of the key slice of every
official TRAINING slice (DL_info.csv Train_Val_Test == 1) that the adapter uses, i.e. no row with Possibly_noisy == 1
(data_engine.adapters.custom.deeplesion_lesion.train_members, the same rule the adapter applies). Validation and test
slices and all context slices are never written. Test rows are dropped as the table is read.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from data_engine.adapters.custom.deeplesion_lesion import read_table, train_members

OUT = Path(__file__).with_name("deeplesion_lesion_members.json")
TABLE = Path("/home/prachh/work/mmbu/raw/deeplesion_lesion/_downloads/DL_info.csv")


def build(table: Path = TABLE) -> dict:
    stats = Counter()
    rows, _ = read_table(table, stats)
    members = train_members(rows)
    return {"group": "deeplesion_lesion",
            "rule": "key slice of every official training slice (Train_Val_Test == 1) without a Possibly_noisy row",
            "table": str(table), "table_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
            "table_rows": {k.split(":")[1]: v for k, v in sorted(stats.items())},
            "n_members": len(members), "members": members}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
