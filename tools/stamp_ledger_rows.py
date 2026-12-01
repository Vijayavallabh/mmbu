"""Human approval stamp for pending licence-ledger rows (run by the human approver, never by an agent).

The licence ledger (docs/license_ledger.csv) is a human gate: agents register entries and generate their rows as
`pending`, and a person approves them. This tool records that approval on exactly the rows named, after checking that
each row is still `pending`, that its terms_hash equals the hash of its current registry YAML, and that its tier is
allowed. Nothing but status, approved_by, approved_date and notes may change, on no other row.

Dry run (default; prints what would change):
  uv run python tools/stamp_ledger_rows.py --ids a,b,c --by Vijayavallabh --note "basis of the approval"
Write:
  uv run python tools/stamp_ledger_rows.py --ids a,b,c --by Vijayavallabh --note "basis of the approval" --write
Options: --date YYYY-MM-DD (default today), --allow-tier-c (tier C rows need it explicitly).
--ratify: for rows that are ALREADY approved (for example stamped by an agent on the user's chat approval before
the stamps became a human-only step), append a human ratification note instead; the row must be approved and its
terms_hash must still match its YAML; only the notes column changes.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_engine.registry import ledger as L  # noqa: E402

EDITABLE = {"status", "approved_by", "approved_date", "notes"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ids", required=True, help="comma-separated dataset_ids to approve")
    ap.add_argument("--by", required=True, help="approver name written to approved_by")
    ap.add_argument("--note", required=True, help="basis of the approval, appended to each row's notes")
    ap.add_argument("--date", default=dt.date.today().isoformat())
    ap.add_argument("--allow-tier-c", action="store_true")
    ap.add_argument("--write", action="store_true", help="write the ledger (default: dry run)")
    ap.add_argument("--ratify", action="store_true", help="ratify rows that are already approved (notes only)")
    a = ap.parse_args(argv)
    ids = [i.strip() for i in a.ids.split(",") if i.strip()]
    if not ids or len(set(ids)) != len(ids):
        raise SystemExit("give each dataset_id once")
    old_text = open(L.LEDGER, newline="").read()
    rows = list(csv.DictReader(io.StringIO(old_text, newline="")))
    by_id = {r["dataset_id"]: r for r in rows}
    entries = L.load_entries()
    problems = []
    for i in ids:
        r, e = by_id.get(i), entries.get(i)
        if r is None or e is None:
            problems.append(f"{i}: no ledger row or no registry entry")
            continue
        tiers = ("A", "B", "C") if a.allow_tier_c else ("A", "B")
        want = "approved" if a.ratify else "pending"
        if r["status"] != want:
            problems.append(f"{i}: status is {r['status']!r}, not {want!r}")
        if r["terms_hash"] != L.terms_hash(e):
            problems.append(f"{i}: terms_hash {r['terms_hash']} does not match its YAML ({L.terms_hash(e)}); regenerate first")
        if r["tier"] not in tiers:
            problems.append(f"{i}: tier {r['tier']} needs --allow-tier-c" if r["tier"] == "C" else f"{i}: tier {r['tier']}")
    if problems:
        print("NOT STAMPED:\n  " + "\n  ".join(problems))
        return 1
    for i in ids:
        r = by_id[i]
        if a.ratify:
            note = f"Ratified by {a.by} on {a.date} (human ratification, tools/stamp_ledger_rows.py --ratify): {a.note}"
            r.update(notes=(r["notes"] + " | " + note) if r["notes"] else note)
            continue
        note = f"Approved by {a.by} on {a.date} (human stamp, tools/stamp_ledger_rows.py): {a.note}"
        r.update(status="approved", approved_by=a.by, approved_date=a.date,
                 notes=(r["notes"] + " | " + note) if r["notes"] else note)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=L.COLUMNS, lineterminator="\r\n")
    w.writeheader()
    w.writerows(rows)
    new_text = buf.getvalue()
    before = {r["dataset_id"]: r for r in csv.DictReader(io.StringIO(old_text, newline=""))}
    after = {r["dataset_id"]: r for r in csv.DictReader(io.StringIO(new_text, newline=""))}
    changed = sorted(k for k in before if before[k] != after.get(k))
    if set(changed) != set(ids) or len(before) != len(after):
        raise SystemExit(f"refusing: the rows that would change are {changed}")
    for k in ids:
        diff = {c for c in L.COLUMNS if before[k][c] != after[k][c]}
        if not diff <= ({"notes"} if a.ratify else EDITABLE):
            raise SystemExit(f"refusing: {k} would change {sorted(diff)}")
    for k in ids:
        print(f"{('RATIFY' if a.ratify else 'STAMP') if a.write else ('would ratify' if a.ratify else 'would stamp')} {k}: tier {after[k]['tier']}, {after[k]['license_terms'][:70]}")
    if not a.write:
        print("dry run: nothing written (add --write to stamp)")
        return 0
    with open(L.LEDGER, "w", newline="") as fh:
        fh.write(new_text)
    for k in ids:
        L.assert_dataset_approved(k)
    print(f"stamped {len(ids)} row(s) in {L.LEDGER}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
