"""Back-off retries for range reads from hosts that refuse connections for minutes at a time (ftp.ebi.ac.uk, 2026-12-03):
fetchers.backoff_wait / retry_call, _pinned_range's wait, and fetch_config <group>.extract.range_attempts in the
downloader's range_members route."""
import copy
import json
import urllib.error

import pytest

from data_engine import download as DL
from data_engine import fetchers as F


class Resp:
    status = 206

    def __init__(self, data=b"ab", url="https://ftp.example.org/x.zip"):
        self.data, self.url = data, url

    def geturl(self):
        return self.url

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_backoff_wait_doubles_up_to_the_cap():
    w = F.backoff_wait(15, 300)
    assert [w(i) for i in range(8)] == [15, 30, 60, 120, 240, 300, 300, 300]
    assert F.backoff_wait(cap=100)(3) == 100


def test_pinned_range_retries_refused_connections_with_the_given_wait(monkeypatch):
    calls, pauses = [], []

    def urlopen(req, timeout):
        calls.append(req.headers["Range"])
        if len(calls) <= 3:
            raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
        return Resp()
    monkeypatch.setattr(F.urllib.request, "urlopen", urlopen)
    fetch = F._pinned_range("https://ftp.example.org/x.zip", attempts=5, pause=pauses.append, wait=F.backoff_wait(15, 300))
    assert fetch(0, 1) == b"ab" and pauses == [15, 30, 60] and calls == ["bytes=0-1"] * 4
    calls.clear()
    pauses.clear()
    with pytest.raises(urllib.error.URLError):                # attempts exhausted: the refusal is raised
        F._pinned_range("https://ftp.example.org/x.zip", attempts=3, pause=pauses.append)(0, 1)
    assert pauses == [10, 20]                                 # the default wait is unchanged: 10 * (i + 1)


def test_retry_call_retries_network_errors_and_5xx_only():
    pauses = []
    seq = iter([urllib.error.URLError("refused"), urllib.error.HTTPError("u", 503, "busy", {}, None), 42])

    def fn():
        x = next(seq)
        if isinstance(x, Exception):
            raise x
        return x
    assert F.retry_call(fn, 5, F.backoff_wait(15, 300), pause=pauses.append) == 42 and pauses == [15, 30]

    def not_found():
        raise urllib.error.HTTPError("u", 404, "not found", {}, None)
    with pytest.raises(urllib.error.HTTPError):
        F.retry_call(not_found, 5, F.backoff_wait(), pause=lambda s: pytest.fail("a 404 is not retried"))

    def refused():
        raise urllib.error.URLError("refused")
    pauses.clear()
    with pytest.raises(urllib.error.URLError):
        F.retry_call(refused, 3, F.backoff_wait(15, 300), pause=pauses.append)
    assert pauses == [15, 30]


def test_download_range_attempts_pass_a_retrying_fetch_and_size(tmp_path, monkeypatch):
    from data_engine.registry.ledger import row_for
    from tests.test_registry import GOOD
    e = copy.deepcopy(GOOD)
    e["source"]["download"] = [{"method": "http", "ref": "https://example.org/data.zip", "size_gb": 2}]
    lst = tmp_path / "members.json"
    lst.write_text(json.dumps({"members": ["d/train.zip"]}))
    cfg = {"include_from": str(lst), "range_members": True, "range_workers": 1, "range_attempts": 4,
           "range_backoff_max": 60}
    monkeypatch.setattr(DL, "_extract_cfg", lambda group: cfg)
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    monkeypatch.setattr(DL, "fetch_http", lambda *a: pytest.fail("the archive must never be downloaded"))
    heads, pauses = [], []
    monkeypatch.setattr("time.sleep", pauses.append)          # retry_call's default pause

    def http_size(url):
        heads.append(url)
        if len(heads) < 3:
            raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
        return 1234
    monkeypatch.setattr(F, "_http_size", http_size)
    calls = []

    def fake(url, names, dest, state, budget, max_bytes, workers, fetch, size):
        calls.append((url, sorted(names), workers, size, callable(fetch)))
        return {"ref": url, "members_listed": len(names), "selected": 1, "fetched": 1, "already": 0, "deferred": 0,
                "bytes": 10}
    monkeypatch.setattr(F, "remote_zip_members", fake)
    r = row_for(e)
    r.update(status="approved", approved_by="human", approved_date="2026-11-01")
    log = DL.download_dataset(e["id"], tmp_path / "raw", {e["id"]: r}, {e["id"]: e})
    assert calls == [("https://example.org/data.zip", ["d/train.zip"], 1, 1234, True)]
    assert heads == ["https://example.org/data.zip"] * 3 and pauses == [15, 30] and log["files"][0]["fetched"] == 1
    cfg.pop("range_attempts")                                 # without the option the route is unchanged
    (tmp_path / "raw" / e["id"] / "_downloads" / "data.zip.done").unlink()

    def fake_plain(url, names, dest, state, budget, max_bytes, workers):
        calls.append("plain")
        return {"ref": url, "members_listed": 1, "selected": 1, "fetched": 1, "already": 0, "deferred": 0, "bytes": 10}
    monkeypatch.setattr(F, "remote_zip_members", fake_plain)
    DL.download_dataset(e["id"], tmp_path / "raw", {e["id"]: r}, {e["id"]: e})
    assert calls[-1] == "plain"
