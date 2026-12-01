"""Print a dataset's licence tier for mmbu_image_read_guard.sh, or nothing when it cannot be established.

  uv run --no-project python -I mmbu_ledger_tier.py <main ledger.csv> <dataset_id> [<worktrees dir>]

The main checkout's ledger decides when it has the row (tier printed if the row is approved or pending; nothing for a
rejected row). A dataset registered on a branch that is not merged yet is looked up in the ledgers of the git worktrees
under <worktrees dir>: its tier is printed only if every worktree row for it agrees on the tier and is approved or
pending.
"""
import csv
import sys
from pathlib import Path

ACTIVE = ("approved", "pending")


def find(ledger: Path, dataset_id: str):
    try:
        with open(ledger, newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("dataset_id") == dataset_id:
                    return row
    except (OSError, csv.Error, UnicodeDecodeError):
        return None
    return None


main_ledger, dataset_id = Path(sys.argv[1]), sys.argv[2]
row = find(main_ledger, dataset_id)
if row is not None:
    if row["status"] in ACTIVE:
        print(row["tier"])
    sys.exit(0)
if len(sys.argv) > 3:
    rows = [r for r in (find(p, dataset_id) for p in sorted(Path(sys.argv[3]).glob("*/docs/license_ledger.csv"))) if r]
    tiers = {r["tier"] for r in rows}
    if rows and len(tiers) == 1 and all(r["status"] in ACTIVE for r in rows):
        print(tiers.pop())
