"""Member list of PBC_dataset_normal_DIB.zip for the WBCAtt entries (download group pbc_acevedo2020).

  uv run python -m data_engine.fetch_lists.pbc_acevedo2020_members

Reads only WBCAtt's official training list (raw/pbc_acevedo2020/_downloads/pbc_attr_v1_train.csv, checked against the git
blob id of the registry ref) and writes the `path` of each of its 6,169 images to pbc_acevedo2020_members.json, the
extract.include_from list of fetch_config. The authors' validation and test lists are never fetched, so their images are
simply not on the list and stay in the archive.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

TABLE = Path("/home/prachh/work/mmbu/raw/pbc_acevedo2020/_downloads/pbc_attr_v1_train.csv")
GIT_OID = "c9e54e40bf24860b69bb88cffe6546f89d8b6589"
OUT = Path(__file__).with_name("pbc_acevedo2020_members.json")


def main() -> None:
    raw = TABLE.read_bytes()
    oid = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
    if oid != GIT_OID:
        raise SystemExit(f"{TABLE.name}: git blob id {oid}, expected {GIT_OID}")
    members = sorted(r["path"].strip() for r in csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    if len(members) != 6169 or len(set(members)) != 6169 or \
            not all(m.startswith("PBC_dataset_normal_DIB/") and m.endswith(".jpg") for m in members):
        raise SystemExit(f"unexpected image paths ({len(members)} rows)")
    OUT.write_text(json.dumps({"archive": "PBC_dataset_normal_DIB.zip", "from": TABLE.name, "table_git_oid": oid,
                               "rule": "images of the official WBCAtt training list only", "members": members}, indent=0) + "\n")
    print(f"{len(members)} members -> {OUT}")


if __name__ == "__main__":
    main()
