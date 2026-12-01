"""tools/stamp_ledger_rows.py: the human decision tool for licence-ledger rows (stamp, ratify, reject, batch)."""
import csv
import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import stamp_ledger_rows as S  # noqa: E402
from data_engine.registry import ledger as L  # noqa: E402


def _row(i, status, tier="A", h=None):
    r = {c: "" for c in L.COLUMNS}
    r.update(dataset_id=i, status=status, tier=tier, terms_hash=h or f"h_{i}", license_terms="CC BY 4.0")
    if status in ("approved", "rejected"):
        r.update(approved_by="Someone", approved_date="2026-11-30")
    return r


@pytest.fixture
def fake(tmp_path, monkeypatch):
    rows = [_row("p1", "pending"), _row("p2", "pending", tier="C"), _row("a1", "approved"), _row("x1", "pending", h="stale"),
            _row("other", "approved")]
    path = tmp_path / "ledger.csv"
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=L.COLUMNS, lineterminator="\r\n")
    w.writeheader()
    w.writerows(rows)
    path.write_text(buf.getvalue(), newline="")
    entries = {r["dataset_id"]: {"id": r["dataset_id"], "license": {"tier": r["tier"], "permission": "yes"}} for r in rows}
    monkeypatch.setattr(L, "LEDGER", path)
    monkeypatch.setattr(L, "load_entries", lambda *a, **k: entries)
    monkeypatch.setattr(L, "terms_hash", lambda e: f"h_{e['id']}")
    return path


def _read(path):
    return {r["dataset_id"]: r for r in csv.DictReader(open(path, newline=""))}


def test_dry_run_writes_nothing(fake):
    before = fake.read_text()
    assert S.main(["--ids", "p1", "--by", "Human", "--note", "basis"]) == 0
    assert fake.read_text() == before


def test_stamp_changes_only_decision_columns_of_named_rows(fake):
    before = _read(fake)
    assert S.main(["--ids", "p1", "--by", "Human", "--note", "basis", "--date", "2026-12-01", "--write"]) == 0
    after = _read(fake)
    assert after["p1"]["status"] == "approved" and after["p1"]["approved_by"] == "Human"
    assert "human stamp" in after["p1"]["notes"]
    assert {k for k in before if before[k] != after[k]} == {"p1"}


def test_refusals_write_nothing(fake):
    before = fake.read_text()
    for args in (["--ids", "a1"], ["--ids", "x1"], ["--ids", "p2"], ["--ids", "missing"]):
        with pytest.raises(SystemExit):
            S.main(args + ["--by", "Human", "--note", "basis", "--write"])
    assert fake.read_text() == before


def test_ratify_touches_notes_only_and_reject_records_decision(fake):
    assert S.main(["--ids", "a1", "--by", "Human", "--note", "ok", "--ratify", "--write"]) == 0
    r = _read(fake)["a1"]
    assert r["status"] == "approved" and r["approved_by"] == "Someone" and "human ratification" in r["notes"]
    assert S.main(["--ids", "p1", "--by", "Human", "--note", "dropped", "--reject", "--write"]) == 0
    r = _read(fake)["p1"]
    assert r["status"] == "rejected" and r["approved_by"] == "Human" and "human decision" in r["notes"]


def test_batch_is_all_or_nothing(fake, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"by": "Human", "stamp": {"ids": ["p1"], "note": "n"}, "ratify": {"ids": ["p2"], "note": "n"}}))
    before = fake.read_text()
    with pytest.raises(SystemExit):
        S.main(["--batch", str(bad), "--write"])
    assert fake.read_text() == before
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"by": "Human", "allow_tier_c": True, "stamp": {"ids": ["p1", "p2"], "note": "n"},
                                "ratify": {"ids": ["a1"], "note": "n"}}))
    assert S.main(["--batch", str(good), "--write"]) == 0
    after = _read(fake)
    assert after["p1"]["status"] == after["p2"]["status"] == "approved" and after["other"]["notes"] == ""
