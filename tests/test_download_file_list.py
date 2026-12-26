"""data_engine.download: refs with file_list fetch exactly the stamped list of single files, each through the ledger gate."""
import hashlib
import json
import subprocess

import pytest

from data_engine import download as D
from data_engine.guard import ComplianceError

REF = "https://data.example.org/files/"


@pytest.fixture
def env(tmp_path, monkeypatch):
    lists = tmp_path / "pkg" / "fetch_lists"
    lists.mkdir(parents=True)
    monkeypatch.setattr(D, "__file__", str(tmp_path / "pkg" / "download.py"))
    monkeypatch.setattr(D, "_extract_cfg", lambda group: {"exclude": ["*/test/*"]})
    monkeypatch.setattr(D, "check_budget", lambda *a, **k: None)
    asked = []
    monkeypatch.setattr(D, "assert_download_allowed", lambda ds, url, *a, **k: asked.append(url))
    body = {"train/a/1.tif": b"one", "train/b/2.tif": b"twotwo"}
    files = [{"path": p, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(), "url": f"{REF}{i}/file"}
             for i, (p, b) in enumerate(body.items())]
    served = {f["url"]: body[f["path"]] for f in files}

    def fetch(url, out):
        out.parent.mkdir(parents=True, exist_ok=True)
        if url not in served:
            raise subprocess.CalledProcessError(22, "curl")
        out.write_bytes(served[url])

    def run(fs=files, dry=False):
        (lists / "x.json").write_text(json.dumps({"files": fs}))
        log = {"files": [], "flags": []}
        D._fetch_file_list("ds", {"file_list": "x.json"}, REF, tmp_path / "raw", tmp_path, {}, {}, dry, log, fetch=fetch)
        return log
    return run, files, served, asked, tmp_path / "raw"


def test_exactly_the_list_is_fetched_and_checked(env):
    run, files, served, asked, raw = env
    log = run()
    assert log["files"][0]["files"] == 2 and not log["flags"]
    assert (raw / "train/b/2.tif").read_bytes() == b"twotwo" and set(asked) == {f["url"] for f in files}
    served.clear()                                       # everything is there: nothing is requested again
    assert not run()["flags"]


def test_wrong_content_is_flagged_and_removed(env):
    run, files, served, _, raw = env
    served[files[0]["url"]] = b"other"
    assert "1 of 2 listed files failed" in run()["flags"][0]
    assert not (raw / files[0]["path"]).exists() and (raw / files[1]["path"]).exists()


@pytest.mark.parametrize("change", [{"url": "https://elsewhere.org/1"}, {"path": "../x.tif"}, {"path": "/abs.tif"},
                                    {"path": "all/test/3.tif"}, {"path": "train/b/2.tif"}])
def test_a_bad_list_stops_before_the_first_request(env, change):
    run, files, _, _, raw = env
    with pytest.raises(ComplianceError):
        run([dict(files[0], **change), files[1]])
    assert not raw.exists()


def test_dry_run_requests_nothing(env):
    run, _, _, _, raw = env
    assert run(dry=True)["files"][0]["dry_run"] and not raw.exists()
