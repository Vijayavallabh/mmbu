"""Refused connections during http downloads and web-directory crawls (ftp.ebi.ac.uk refused about one connection in
three on 2026-12-07): curl retries them (--retry-connrefused) and crawl_index retries a refused listing request."""
import subprocess
import urllib.error
import urllib.request

import pytest

from data_engine import download as DL


def test_fetch_http_retries_refused_connections(tmp_path, monkeypatch):
    seen = []

    def run(cmd, *a, **k):
        seen.append(cmd)
        out = cmd[cmd.index("-o") + 1]
        with open(out, "wb") as f:
            f.write(b"data")
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(DL.subprocess, "run", run)
    DL.fetch_http("https://ftp.example.org/a/b.png", tmp_path / "x" / "b.png")
    (cmd,) = seen
    assert "--retry-connrefused" in cmd and cmd[cmd.index("--retry") + 1] == "5"
    assert cmd[cmd.index("--retry-delay") + 1] == "10" and cmd[-1] == "https://ftp.example.org/a/b.png"
    assert (tmp_path / "x" / "b.png").read_bytes() == b"data" and not (tmp_path / "x" / "b.png.part").exists()


def test_fetch_http_still_raises_when_curl_gives_up(tmp_path, monkeypatch):
    monkeypatch.setattr(DL.subprocess, "run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 7))
    with pytest.raises(subprocess.CalledProcessError):
        DL.fetch_http("https://ftp.example.org/a/b.png", tmp_path / "b.png")
    assert not (tmp_path / "b.png").exists()


class _Page:
    def __init__(self, text: str):
        self.text = text

    def read(self) -> bytes:
        return self.text.encode()


def test_crawl_index_retries_a_refused_listing(tmp_path, monkeypatch):
    pages = {"https://h.org/d/": '<html>Index of /d<a href="sub/">sub</a><a href="f1.png">f</a></html>',
             "https://h.org/d/sub/": '<html>Index of /d/sub<a href="f2.png">f</a></html>'}
    refusals = {"https://h.org/d/": 2, "https://h.org/d/sub/": 1}
    sleeps, calls = [], []

    def urlopen(url, timeout=None):
        calls.append(url)
        if refusals[url]:
            refusals[url] -= 1
            raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
        return _Page(pages[url])
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr("time.sleep", sleeps.append)
    monkeypatch.setattr(DL, "fetch_http", lambda url, out: (out.parent.mkdir(parents=True, exist_ok=True),
                                                             out.write_bytes(b"png")))
    got = DL.crawl_index("https://h.org/d/", tmp_path / "dl", max_bytes=1e6)
    assert sorted(p.relative_to(tmp_path / "dl").as_posix() for p in got) == ["f1.png", "sub/f2.png"]
    assert calls.count("https://h.org/d/") == 3 and calls.count("https://h.org/d/sub/") == 2
    assert sleeps == [5.0, 10.0, 5.0]


def test_crawl_index_gives_up_after_six_refusals(tmp_path, monkeypatch):
    def urlopen(url, timeout=None):
        raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)
    with pytest.raises(urllib.error.URLError):
        DL.crawl_index("https://h.org/d/", tmp_path / "dl", max_bytes=1e6)
    assert sleeps == [5.0, 10.0, 20.0, 40.0, 60.0]
