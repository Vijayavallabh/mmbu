"""Human decisions on licence-ledger rows: stamp, ratify or reject (run by the human approver, never by an agent).

The licence ledger (docs/license_ledger.csv) is a human gate: agents register entries and generate their rows as
`pending`, and a person decides. Every operation checks each row first (status, terms_hash equal to the hash of its
current registry YAML, tier), writes nothing unless every check passes, and changes only the decision columns
(status, approved_by, approved_date, notes) of exactly the rows named.

Operations:
  stamp   pending -> approved (approved_by, approved_date, note). Tier C needs --allow-tier-c.
  ratify  approved rows (e.g. stamped by an agent on the user's chat approval before stamps became human-only):
          append a human ratification note; only the notes column changes.
  reject  pending or approved -> rejected (the decision is recorded in approved_by / approved_date and the note).

Single operation (dry run by default; add --write):
  uv run python tools/stamp_ledger_rows.py --ids a,b --by Vijayavallabh --note "basis" [--ratify | --reject] [--write]
Several operations in one all-or-nothing write:
  uv run python tools/stamp_ledger_rows.py --batch decisions.json [--write]
  where decisions.json = {"by": "...", "date": "YYYY-MM-DD" (optional), "allow_tier_c": true|false (optional),
                          "stamp": {"ids": [...], "note": "..."}, "ratify": {...}, "reject": {...}} (each optional).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_engine.registry import ledger as L  # noqa: E402

DECISION_COLUMNS = {"status", "approved_by", "approved_date", "notes"}
WANT = {"stamp": ("pending",), "ratify": ("approved",), "reject": ("pending", "approved")}
VERB = {"stamp": "Approved", "ratify": "Ratified", "reject": "Rejected"}
KIND = {"stamp": "human stamp", "ratify": "human ratification", "reject": "human decision"}


def _append(notes: str, note: str) -> str:
    return f"{notes} | {note}" if notes else note


def plan(ops: dict[str, tuple[list[str], str]], by: str, date: str, allow_tier_c: bool) -> tuple[str, str, list[str]]:
    """Validate and apply the operations in memory. Returns (old_text, new_text, report lines); raises SystemExit."""
    ids_all = [i for ids, _ in ops.values() for i in ids]
    if not ids_all or len(set(ids_all)) != len(ids_all):
        raise SystemExit("name each dataset_id once, in one operation only")
    if not by.strip():
        raise SystemExit("--by is required")
    old_text = open(L.LEDGER, newline="").read()
    rows = list(csv.DictReader(io.StringIO(old_text, newline="")))
    by_id = {r["dataset_id"]: r for r in rows}
    entries = L.load_entries()
    problems = []
    for op, (ids, note) in ops.items():
        if ids and not note.strip():
            problems.append(f"{op}: a note (the basis of the decision) is required")
        for i in ids:
            r, e = by_id.get(i), entries.get(i)
            if r is None or e is None:
                problems.append(f"{i}: no ledger row or no registry entry")
                continue
            if r["status"] not in WANT[op]:
                problems.append(f"{i}: status is {r['status']!r}; {op} needs {' or '.join(WANT[op])}")
            if r["terms_hash"] != L.terms_hash(e):
                problems.append(f"{i}: terms_hash {r['terms_hash']} does not match its YAML ({L.terms_hash(e)}); regenerate first")
            if op != "reject" and r["tier"] not in (("A", "B", "C") if allow_tier_c else ("A", "B")):
                problems.append(f"{i}: tier {r['tier']} needs --allow-tier-c" if r["tier"] == "C" else f"{i}: tier {r['tier']}")
    if problems:
        raise SystemExit("NOTHING WRITTEN:\n  " + "\n  ".join(problems))
    for op, (ids, note) in ops.items():
        for i in ids:
            r = by_id[i]
            text = f"{VERB[op]} by {by} on {date} ({KIND[op]}, tools/stamp_ledger_rows.py): {note}"
            if op == "ratify":
                r.update(notes=_append(r["notes"], text))
            else:
                r.update(status="approved" if op == "stamp" else "rejected", approved_by=by, approved_date=date,
                         notes=_append(r["notes"], text))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=L.COLUMNS, lineterminator="\r\n")
    w.writeheader()
    w.writerows(rows)
    new_text = buf.getvalue()
    before = {r["dataset_id"]: r for r in csv.DictReader(io.StringIO(old_text, newline=""))}
    after = {r["dataset_id"]: r for r in csv.DictReader(io.StringIO(new_text, newline=""))}
    changed = sorted(k for k in before if before[k] != after.get(k))
    if set(changed) != set(ids_all) or len(before) != len(after):
        raise SystemExit(f"refusing: the rows that would change are {changed}")
    report = []
    for op, (ids, _) in ops.items():
        for k in ids:
            diff = {c for c in L.COLUMNS if before[k][c] != after[k][c]}
            if not diff <= ({"notes"} if op == "ratify" else DECISION_COLUMNS):
                raise SystemExit(f"refusing: {k} would change {sorted(diff)}")
            if op in ("stamp", "ratify"):
                L.assert_dataset_approved(k, ledger=after, entries=entries)
            elif after[k]["status"] != "rejected":
                raise SystemExit(f"refusing: {k} would not end rejected")
            report.append(f"{op:6s} {k}: tier {after[k]['tier']}, {after[k]['license_terms'][:70]}")
    return old_text, new_text, report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ids", help="comma-separated dataset_ids (single operation)")
    ap.add_argument("--by", help="the human decider, written to approved_by")
    ap.add_argument("--note", help="basis of the decision, appended to each row's notes")
    ap.add_argument("--date", default=None)
    ap.add_argument("--allow-tier-c", action="store_true")
    ap.add_argument("--ratify", action="store_true", help="ratify rows that are already approved (notes only)")
    ap.add_argument("--reject", action="store_true", help="record a rejection (pending or approved -> rejected)")
    ap.add_argument("--batch", type=Path, help="JSON file with several operations, written all-or-nothing")
    ap.add_argument("--write", action="store_true", help="write the ledger (default: dry run)")
    a = ap.parse_args(argv)
    if a.batch:
        spec = json.loads(a.batch.read_text())
        by, date = spec.get("by", ""), spec.get("date") or a.date or dt.date.today().isoformat()
        allow_c = bool(spec.get("allow_tier_c", a.allow_tier_c))
        ops = {op: (list(spec[op].get("ids", [])), spec[op].get("note", "")) for op in ("stamp", "ratify", "reject")
               if op in spec and spec[op].get("ids")}
    else:
        if not (a.ids and a.by and a.note) or (a.ratify and a.reject):
            ap.error("give --ids, --by and --note (and at most one of --ratify / --reject), or --batch")
        op = "ratify" if a.ratify else "reject" if a.reject else "stamp"
        by, date, allow_c = a.by, a.date or dt.date.today().isoformat(), a.allow_tier_c
        ops = {op: ([i.strip() for i in a.ids.split(",") if i.strip()], a.note)}
    old_text, new_text, report = plan(ops, by, date, allow_c)
    print("\n".join(report))
    if not a.write:
        print("dry run: nothing written (add --write)")
        return 0
    with open(L.LEDGER, "w", newline="") as fh:
        fh.write(new_text)
    print(f"wrote {len(report)} decision(s) to {L.LEDGER}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
