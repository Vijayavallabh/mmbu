"""BUSI (busi): the 2026-11-28 route change (download_group busi, the official zip as a manual drop because the host
answers this server with a browser check), the member-review guards written before any member name was seen (the expected
image and mask names pass, test / validation names and macOS metadata do not; manual_reviewed was set only after the member
review of 2026-11-30), the manual-drop behaviour of the downloader, and the re-stamped ledger row. The build itself (custom
adapter, 2026-11-30) is tested in tests/test_busi_adapter.py."""
import yaml

from data_engine.download import _excluded, _extract_cfg, download_dataset, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_entries, load_ledger

ENTRY = yaml.safe_load((DATASETS / "busi.yaml").read_text())


def test_route_is_a_manual_drop_from_the_official_host():
    assert ENTRY["source"]["download_group"] == "busi" and raw_dir(ENTRY).name == "busi"
    (ref,) = ENTRY["source"]["download"]
    assert ref["method"] == "manual" and ref["filename"] == "Dataset_BUSI.zip"
    assert ref["ref"] == "https://scholar.cu.edu.eg/Dataset_BUSI.zip" and "HUMAN STEP" in ref["needs_human"]
    assert "challenge" in ref["needs_human"] and "No user-agent" in ref["needs_human"]
    assert ENTRY["license"]["tier"] == "C" and ENTRY["license"]["permission"]
    assert ENTRY["mmbu_source_risk"] == "possible_source" and "BUILT 2026-11-30" in ENTRY["notes"]


def test_member_guards_kept_after_review():
    cfg = _extract_cfg("busi")
    assert cfg["manual_reviewed"] is True                        # set 2026-11-30 after the member list was reviewed
    expected = ["Dataset_BUSI_with_GT/benign/benign (1).png", "Dataset_BUSI_with_GT/benign/benign (1)_mask.png",
                "Dataset_BUSI_with_GT/malignant/malignant (12)_mask_1.png", "Dataset_BUSI_with_GT/normal/normal (133).png"]
    assert not [n for n in expected if _excluded(n, cfg["exclude"])]
    for name in ("Dataset_BUSI_with_GT/test/x.png", "Test/x.png", "Dataset_BUSI_with_GT/val/x.png", "Validation/x.png",
                 "__MACOSX/Dataset_BUSI_with_GT/._x.png", "Dataset_BUSI_with_GT/.DS_Store"):
        assert _excluded(name, cfg["exclude"]), name


def test_downloader_never_fetches_it(tmp_path):
    log = download_dataset("busi", raw_root=tmp_path, dry_run=True)
    assert not log["files"] and len(log["human_actions"]) == 1 and log["human_actions"][0].startswith("manual: ")


def test_ledger_row_is_re_stamped():
    row = load_ledger()["busi"]
    assert row["status"] == "approved" and row["approved_by"] == "Vijayavallabh" and row["approved_date"] == "2026-11-28"
    assert "route change 2026-11-28" in row["notes"] and row["download_refs"] == "manual:https://scholar.cu.edu.eg/Dataset_BUSI.zip"
    assert_dataset_approved("busi", entries=load_entries())
