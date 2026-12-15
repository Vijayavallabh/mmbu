"""License ledger: generated from registry YAMLs, approved by a human, enforced as the download gate.

  uv run python -m data_engine.registry.ledger            # regenerate docs/license_ledger.csv (keeps approvals)
  uv run python -m data_engine.registry.ledger --pending  # list rows awaiting human approval

Rules (docs/compliance.md section 6):
- A row is approved only when a human fills `approved_by` and `approved_date`. Regeneration keeps approvals
  unless the license-relevant fields changed (terms_hash), in which case the approval is cleared.
- Tier C rows are `blocked` unless the YAML carries written `permission`; they can never be approved otherwise. A
  permission that starts with PENDING (permission_on_file) is a placeholder: the permission is reported but its text is
  not on file yet, so the row stays blocked and no stamp or download passes until the text is recorded.
- A human may also set `status: rejected` (with approved_by/approved_date as the decider); regeneration keeps it.
- assert_download_allowed(): approved row, unchanged terms, and the URL's host is on the dataset's own allowlist.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

import yaml

from data_engine.guard import ComplianceError

REPO = Path(__file__).resolve().parents[2]
LEDGER = REPO / "docs" / "license_ledger.csv"
DATASETS = Path(__file__).resolve().parent / "datasets"
COLUMNS = ["dataset_id", "name", "source_url", "host", "revision_or_version", "license_terms", "license_url", "tier",
           "redistribution_ok", "derivatives_ok", "commercial_ok", "attribution_text", "split_policy", "mmbu_source_risk",
           "generator", "license_evidence", "needs_human", "permission", "download_refs", "terms_hash", "status",
           "approved_by", "approved_date", "notes"]


def _hosts(entry: dict) -> list[str]:
    refs = entry["source"].get("download", [])
    urls = [entry["source"].get("url", "")] + [r.get("ref", "") for r in refs
                                                if r.get("method") in ("http", "https", "wget", "curl", None)]
    hosts = {urlparse(u).netloc.lower() for u in urls if u.startswith("http")}
    if any(r.get("method") == "hf" for r in refs):
        hosts.add("huggingface.co")                    # approved hf refs (repo ids pass guard.assert_allowed_hf_repo)
    return sorted(hosts)


PERMISSION_PENDING = "PENDING"


def permission_on_file(lic: dict) -> bool:
    """True when license.permission records written permission. Empty, or a placeholder starting with PENDING (a
    permission the user reports but whose text is not yet on file), counts as no permission."""
    p = lic.get("permission")
    return bool(p) and not str(p).lstrip().upper().startswith(PERMISSION_PENDING)


def terms_hash(entry: dict) -> str:
    lic = entry["license"]
    key = {k: lic.get(k) for k in ("terms", "url", "tier", "redistribution_ok", "derivatives_ok", "commercial_ok",
                                   "generator", "permission")}
    key["download"] = entry["source"].get("download", [])
    return hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12]


def row_for(entry: dict) -> dict:
    lic, split = entry["license"], entry["split"]
    blocked = lic.get("tier") == "C" and not permission_on_file(lic)
    return {
        "dataset_id": entry["id"], "name": entry["name"], "source_url": entry["source"].get("url", ""),
        "host": " ".join(_hosts(entry)), "revision_or_version": str(entry.get("version", "")),
        "license_terms": lic.get("terms", ""), "license_url": lic.get("url", ""), "tier": lic.get("tier", ""),
        "redistribution_ok": lic.get("redistribution_ok", ""), "derivatives_ok": lic.get("derivatives_ok", ""),
        "commercial_ok": lic.get("commercial_ok", ""), "attribution_text": lic.get("attribution", ""),
        "split_policy": f"use={'+'.join(split.get('use', []))}; group={split.get('group_key', '')}",
        "mmbu_source_risk": entry["mmbu_source_risk"], "generator": lic.get("generator") or "",
        "license_evidence": lic.get("evidence", ""), "needs_human": lic.get("needs_human") or "",
        "permission": lic.get("permission") or "",
        "download_refs": " ".join(f"{r.get('method')}:{r.get('ref')}" for r in entry["source"].get("download", [])),
        "terms_hash": terms_hash(entry), "status": "blocked" if blocked else "pending",
        "approved_by": "", "approved_date": "", "notes": "",
    }


def load_ledger(path: Path = LEDGER) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {r["dataset_id"]: r for r in csv.DictReader(f)}


def load_entries(directory: Path = DATASETS) -> dict[str, dict]:
    return {d["id"]: d for d in (yaml.safe_load(p.read_text()) for p in sorted(directory.glob("*.yaml")))}


def regenerate(entries: dict[str, dict], old: dict[str, dict]) -> list[dict]:
    rows = []
    for ds_id in sorted(entries):
        row = row_for(entries[ds_id])
        prev = old.get(ds_id)
        if prev:
            row["notes"] = prev.get("notes", "")
            same_terms = prev.get("terms_hash") == row["terms_hash"]
            if prev.get("status") == "rejected" and same_terms:
                row.update(approved_by=prev["approved_by"], approved_date=prev["approved_date"], status="rejected")
            elif prev.get("approved_by") and same_terms and row["status"] != "blocked":
                row.update(approved_by=prev["approved_by"], approved_date=prev["approved_date"], status="approved")
            elif prev.get("approved_by"):
                row["notes"] = (row["notes"] + " | decision cleared: license fields changed").strip(" |")
        rows.append(row)
    return rows


def write_ledger(rows: list[dict], path: Path = LEDGER) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def assert_dataset_approved(dataset_id: str, ledger: dict[str, dict] | None = None,
                            entries: dict[str, dict] | None = None) -> None:
    """Approval, unchanged terms and tier checks (tool-based fetchers add their own fixed service hosts)."""
    ledger = load_ledger() if ledger is None else ledger
    entries = load_entries() if entries is None else entries
    row, entry = ledger.get(dataset_id), entries.get(dataset_id)
    if row is None or entry is None:
        raise ComplianceError(f"{dataset_id}: no ledger row / registry entry; downloads are blocked")
    if row.get("status") != "approved" or not row.get("approved_by") or not row.get("approved_date"):
        raise ComplianceError(f"{dataset_id}: ledger row is {row.get('status') or 'unapproved'}; a human must approve it")
    if row.get("terms_hash") != terms_hash(entry):
        raise ComplianceError(f"{dataset_id}: license fields changed since approval; re-approval required")
    if entry["license"].get("tier") == "C" and not permission_on_file(entry["license"]):
        raise ComplianceError(f"{dataset_id}: tier C without written permission")


def assert_download_allowed(dataset_id: str, url: str, ledger: dict[str, dict] | None = None,
                            entries: dict[str, dict] | None = None) -> None:
    ledger = load_ledger() if ledger is None else ledger
    entries = load_entries() if entries is None else entries
    row, entry = ledger.get(dataset_id), entries.get(dataset_id)
    if row is None or entry is None:
        raise ComplianceError(f"{dataset_id}: no ledger row / registry entry; downloads are blocked")
    if row.get("status") != "approved" or not row.get("approved_by") or not row.get("approved_date"):
        raise ComplianceError(f"{dataset_id}: ledger row is {row.get('status') or 'unapproved'}; a human must approve it")
    if row.get("terms_hash") != terms_hash(entry):
        raise ComplianceError(f"{dataset_id}: license fields changed since approval; re-approval required")
    if entry["license"].get("tier") == "C" and not permission_on_file(entry["license"]):
        raise ComplianceError(f"{dataset_id}: tier C without written permission")
    host = urlparse(url).netloc.lower()
    if host not in _hosts(entry):
        raise ComplianceError(f"{dataset_id}: host {host!r} is not on this dataset's allowlist {_hosts(entry)}")


def main(argv: list[str]) -> int:
    entries = load_entries()
    rows = regenerate(entries, load_ledger())
    if "--pending" in argv:
        for r in rows:
            if r["status"] != "approved":
                print(f"{r['dataset_id']:<40} {r['status']:<8} tier={r['tier']} {r['license_terms'][:60]}"
                      + (f"  NEEDS: {r['needs_human'][:80]}" if r["needs_human"] else ""))
        return 0
    write_ledger(rows)
    counts = {s: sum(r["status"] == s for r in rows) for s in ("approved", "pending", "blocked", "rejected")}
    print(f"ledger: {len(rows)} rows {counts} -> {LEDGER.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
