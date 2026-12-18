"""The Claude Code Read-tool guard for compliance section 6 (.claude/hooks/mmbu_image_read_guard.sh, project hook in
.claude/settings.json): image reads pass only under scratch/qa/<id>/ or scratch/qa_tier_a/<id>/ when the ledger gives
<id> tier A; everything doubtful is denied; non-image reads pass silently."""
import csv
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HOOK = ROOT / ".claude/hooks/mmbu_image_read_guard.sh"
QA = "/home/prachh/work/mmbu/scratch/qa"
QA2 = "/home/prachh/work/mmbu/scratch/qa_tier_a"
LEDGER = Path("/home/prachh/v/mmbu/docs/license_ledger.csv")

pytestmark = pytest.mark.skipif(not (shutil.which("jq") and Path("/home/prachh/.local/bin/uv").exists() and LEDGER.exists()),
                                reason="needs jq, uv and the main checkout's ledger on this machine")


def decide(path: str) -> str:
    out = subprocess.run([str(HOOK)], input=json.dumps({"tool_name": "Read", "tool_input": {"file_path": path}}),
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    if not out.stdout.strip():
        return "allow"
    return json.loads(out.stdout)["hookSpecificOutput"]["permissionDecision"]


@pytest.fixture(scope="module")
def ids():
    rows = list(csv.DictReader(open(LEDGER, newline="")))
    pick = lambda tier: next(r["dataset_id"] for r in rows if r["tier"] == tier and r["status"] == "approved")
    return {"A": pick("A"), "B": pick("B"), "C": pick("C")}


def test_project_settings_register_the_hook():
    s = json.loads((ROOT / ".claude/settings.json").read_text())
    (entry,) = [e for e in s["hooks"]["PreToolUse"] if e["matcher"] == "Read"]
    assert "mmbu_image_read_guard.sh" in entry["hooks"][0]["command"]
    assert HOOK.stat().st_mode & 0o111


def test_non_images_pass(tmp_path):
    (tmp_path / "plain.txt").write_text("not an image")
    assert decide(str(ROOT / "CLAUDE.md")) == "allow"
    assert decide(str(tmp_path / "plain.txt")) == "allow"


def test_tier_a_qa_folders_pass(ids):
    assert decide(f"{QA}/{ids['A']}/sheet.png") == "allow"
    assert decide(f"{QA2}/{ids['A']}/sub/x.JPG") == "allow"


def test_everything_else_is_denied(ids, tmp_path):
    (tmp_path / "disguised.txt").write_bytes(b"\x89PNG\r\n\x1a\n0000")
    for p in (f"{QA}/{ids['B']}/sheet.png", f"{QA2}/{ids['C']}/x.webp", f"{QA}/no_such_dataset/x.png", f"{QA}/sheet.png",
              f"{QA}/{ids['A']}/../{ids['B']}/x.png", "/tmp/X.PNG", "/home/prachh/work/mmbu/scratch/agents/a/b.jpeg",
              str(tmp_path / "disguised.txt")):
        assert decide(p) == "deny", p


def test_pdfs_are_denied_everywhere(ids, tmp_path):
    """Incident of 2026-12-18 (docs/compliance_incidents.md): the Read tool returns PDF pages as images, figures
    included, so every PDF read is denied, by extension or by the %PDF- signature, inside a tier-A QA folder too."""
    (tmp_path / "doc.txt").write_bytes(b"%PDF-1.6\n%\xe2\xe3\xcf\xd3\n")
    (tmp_path / "real.pdf").write_bytes(b"%PDF-1.6\n")
    (tmp_path / "alias.md").symlink_to(tmp_path / "real.pdf")
    for p in (str(ROOT / "MMBU_challenge_update.pdf"), "/home/prachh/work/mmbu/scratch/x/report.PDF",
              f"{QA}/{ids['A']}/paper.pdf", str(tmp_path / "doc.txt"), str(tmp_path / "alias.md"),
              str(tmp_path / "missing.pdf")):
        assert decide(p) == "deny", p


def test_pdf_denial_points_to_text_extraction():
    out = subprocess.run([str(HOOK)], input=json.dumps({"tool_name": "Read", "tool_input": {"file_path": "/x/brief.pdf"}}),
                         capture_output=True, text=True, timeout=60)
    reason = json.loads(out.stdout)["hookSpecificOutput"]["permissionDecisionReason"]
    assert "PDF" in reason and "pdftotext" in reason


def test_symlink_from_a_tier_a_folder_to_outside_is_denied(tmp_path, ids):
    target = tmp_path / "outside.png"
    target.write_bytes(b"\x89PNG\r\n\x1a\n0000")
    parent = Path(QA) / ids["A"]
    existed = parent.exists()
    d = parent / f"_guard_test_{os.getpid()}"
    d.mkdir(parents=True, exist_ok=True)
    try:
        (d / "link.png").symlink_to(target)
        assert decide(str(d / "link.png")) == "deny"
    finally:
        shutil.rmtree(d)
        if not existed:
            parent.rmdir()
