"""Test-session settings: guard audit logs (hub_downloads / reference_access / dev_access) go to a temporary
directory so tests never write fake entries into /home/prachh/work/mmbu/logs (the real compliance audit trail), and
tests never see the team's real Kaggle API token (they pass their own fake token where needed)."""
import os
import tempfile

import pytest


@pytest.fixture(autouse=True, scope="session")
def _isolated_guard_logs():
    if os.environ.get("MMBU_TEST_REAL_LOGS") == "1":
        yield
        return
    old = os.environ.get("MMBU_LOG_DIR")
    with tempfile.TemporaryDirectory(prefix="mmbu-test-logs-") as d:
        os.environ["MMBU_LOG_DIR"] = d
        yield
    if old is None:
        os.environ.pop("MMBU_LOG_DIR", None)
    else:
        os.environ["MMBU_LOG_DIR"] = old


@pytest.fixture(autouse=True)
def _no_real_kaggle_token(monkeypatch, tmp_path_factory):
    import data_engine.fetchers as F
    monkeypatch.setattr(F, "KAGGLE_TOKEN_FILE", tmp_path_factory.getbasetemp() / "no_kaggle_token")
