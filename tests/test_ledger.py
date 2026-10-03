import copy

import pytest

from data_engine.guard import ComplianceError
from data_engine.registry.ledger import assert_download_allowed, regenerate, row_for
from data_engine.registry.validate import validate_entry
from tests.test_registry import GOOD


def _approved(entry):
    row = row_for(entry)
    row.update(status="approved", approved_by="human", approved_date="2026-10-03")
    return {entry["id"]: row}


def test_download_gate_requires_human_approval_and_allowlisted_host():
    e = copy.deepcopy(GOOD)
    entries = {e["id"]: e}
    with pytest.raises(ComplianceError, match="human must approve"):
        assert_download_allowed(e["id"], "https://example.org/data.zip", {e["id"]: row_for(e)}, entries)
    ledger = _approved(e)
    assert_download_allowed(e["id"], "https://example.org/data.zip", ledger, entries)
    with pytest.raises(ComplianceError, match="allowlist"):
        assert_download_allowed(e["id"], "https://huggingface.co/mirror/data.zip", ledger, entries)


def test_license_change_invalidates_approval():
    e = copy.deepcopy(GOOD)
    ledger = _approved(e)
    e2 = copy.deepcopy(e)
    e2["license"]["terms"] = "CC BY-NC 4.0"
    with pytest.raises(ComplianceError, match="changed since approval"):
        assert_download_allowed(e["id"], "https://example.org/data.zip", ledger, {e["id"]: e2})
    rows = regenerate({e["id"]: e2}, ledger)
    assert rows[0]["status"] == "pending" and rows[0]["approved_by"] == "" and "decision cleared" in rows[0]["notes"]
    kept = regenerate({e["id"]: e}, ledger)
    assert kept[0]["status"] == "approved"


def test_tier_c_is_registered_but_blocked():
    e = copy.deepcopy(GOOD)
    e["license"].update(tier="C", needs_human="no license stated - ask the authors")
    assert validate_entry(e) == []
    row = row_for(e)
    assert row["status"] == "blocked"
    forged = {e["id"]: dict(row, status="approved", approved_by="x", approved_date="2026-10-03")}
    assert regenerate({e["id"]: e}, forged)[0]["status"] == "blocked"
    with pytest.raises(ComplianceError, match="tier C"):
        assert_download_allowed(e["id"], "https://example.org/data.zip", forged, {e["id"]: e})


def test_rejected_rows_persist_and_are_refused():
    e = copy.deepcopy(GOOD)
    row = row_for(e)
    row.update(status="rejected", approved_by="human", approved_date="2026-10-03", notes="excluded by user")
    kept = regenerate({e["id"]: e}, {e["id"]: row})[0]
    assert kept["status"] == "rejected" and kept["notes"] == "excluded by user"
    with pytest.raises(ComplianceError, match="rejected"):
        assert_download_allowed(e["id"], "https://example.org/data.zip", {e["id"]: kept}, {e["id"]: e})
