import copy
import io
import zipfile

import pytest

from data_engine import download as DL
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import row_for
from tests.test_registry import GOOD


def _approved(e):
    r = row_for(e)
    r.update(status="approved", approved_by="human", approved_date="2026-10-03")
    return {e["id"]: r}


def test_gate_human_methods_and_extraction(tmp_path, monkeypatch):
    e = copy.deepcopy(GOOD)
    e["source"]["download"] = [{"method": "http", "ref": "https://example.org/data.zip", "size_gb": 0.001},
                               {"method": "kaggle", "ref": "someone/some-dataset"}]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("train/a/x.png", b"png")
    monkeypatch.setattr(DL, "fetch_http", lambda url, out: (out.parent.mkdir(parents=True, exist_ok=True), out.write_bytes(buf.getvalue())))
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    entries = {e["id"]: e}
    with pytest.raises(ComplianceError, match="human must approve"):
        DL.download_dataset(e["id"], tmp_path, {e["id"]: row_for(e)}, entries)
    log = DL.download_dataset(e["id"], tmp_path, _approved(e), entries)
    assert (tmp_path / e["id"] / "train" / "a" / "x.png").exists() and len(log["files"]) == 1
    assert log["human_actions"] and "kaggle" in log["human_actions"][0]


def test_hf_refs_need_approval_and_guard(tmp_path):
    e = copy.deepcopy(GOOD)
    e["source"]["download"] = [{"method": "hf", "ref": "nirschl-lab/acevedo_et_al_2020"}]
    with pytest.raises(ComplianceError):
        DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e}, dry_run=True)
    e["source"]["download"] = [{"method": "hf", "ref": "someorg/clean-dataset"}]
    log = DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e}, dry_run=True)
    assert log["files"][0]["dry_run"]


def test_budget_refuses_when_home_would_be_too_full(tmp_path, monkeypatch):
    import shutil
    monkeypatch.setattr(shutil, "disk_usage", lambda p: type("U", (), {"free": 301e9})())
    with pytest.raises(DL.BudgetError):
        DL.check_budget(5.0, tmp_path)


def test_zip_path_traversal_refused(tmp_path):
    buf = tmp_path / "evil.zip"
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../escape.txt", b"x")
    with pytest.raises(ComplianceError):
        DL.extract(buf, tmp_path / "dest")


def test_split_entries_share_one_raw_dir(tmp_path):
    a, b = copy.deepcopy(GOOD), copy.deepcopy(GOOD)
    a["id"], b["id"] = "cbis_ddsm_pathology", "cbis_ddsm_density"
    for e in (a, b):
        e["source"]["download_group"] = "cbis_ddsm"
    assert DL.raw_dir(a, tmp_path) == DL.raw_dir(b, tmp_path) == tmp_path / "cbis_ddsm"
    assert DL.raw_dir(GOOD, tmp_path) == tmp_path / GOOD["id"]
