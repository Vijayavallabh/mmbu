"""fetchers.remote_zip_members with prime_bytes (one range request per small member) and _pinned_range's HTTP 429
backoff (Zenodo guest quota, OCELOT download 2026-11-26)."""
import io
import urllib.error
import zipfile

import pytest

from data_engine import fetchers as F


def _zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    return buf.getvalue()


MEMBERS = {"r/images/train/cell/001.jpg": bytes(range(256)) * 40, "r/images/test/cell/538.jpg": b"T" * 50_000,
           "r/annotations/train/cell/001.csv": b"1,2,2\n3,4,1\n", "r/metadata.json": b'{"a": 1}'}


def test_prime_bytes_one_request_per_member_and_no_neighbour_bytes(tmp_path):
    blob = _zip(MEMBERS)
    reads = []

    def fetch(a, b):
        reads.append((a, b))
        return blob[a:b + 1]
    names = ["r/images/train/cell/001.jpg", "r/annotations/train/cell/001.csv", "r/metadata.json"]
    out = F.remote_zip_members("https://zenodo.org/x.zip", names, tmp_path / "raw", tmp_path / "s.json", fetch=fetch,
                               size=len(blob), workers=1, prime_bytes=1 << 20)
    assert out["fetched"] == 3
    for n in names:
        assert (tmp_path / "raw" / n).read_bytes() == MEMBERS[n]
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        cd_start = z.start_dir
        spans = F.member_spans(z.infolist(), cd_start)
        test_lo, test_hi = spans["r/images/test/cell/538.jpg"]
        local = {i.filename: (i.header_offset, i.header_offset + 30 + len(i.filename) + len(i.extra) + i.compress_size - 1)
                 for i in z.infolist()}
    assert spans == local                       # writestr members: local extra == central extra, no descriptor
    member_reads = [r for r in reads if r[1] < cd_start]
    # the first member stands alone (the test member follows it); the csv and metadata.json are adjacent: one request
    assert sorted(member_reads) == sorted([spans["r/images/train/cell/001.jpg"],
                                           (spans["r/annotations/train/cell/001.csv"][0], spans["r/metadata.json"][1])])
    assert not any(a <= test_hi and b >= test_lo for a, b in reads)      # no byte of the unlisted test member
    reads.clear()
    out = F.remote_zip_members("https://zenodo.org/x.zip", names, tmp_path / "raw2", tmp_path / "s2.json", fetch=fetch,
                               size=len(blob), workers=1, prime_bytes=40)     # windows too small: per-member reads
    assert out["fetched"] == 3 and len([r for r in reads if r[1] < cd_start]) > 3


def test_pinned_range_waits_out_429(monkeypatch):
    class Resp:
        status = 206

        def geturl(self):
            return "https://zenodo.org/x.zip"

        def read(self):
            return b"ab"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    calls, pauses = [], []

    def urlopen(req, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.HTTPError("https://zenodo.org/x.zip", 429, "Too Many Requests", {"Retry-After": "120"}, None)
        return Resp()
    monkeypatch.setattr(F.urllib.request, "urlopen", urlopen)
    fetch = F._pinned_range("https://zenodo.org/x.zip", attempts=3, pause=pauses.append)
    assert fetch(0, 1) == b"ab" and pauses == [120.0]

    def always_429(req, timeout):
        raise urllib.error.HTTPError("https://zenodo.org/x.zip", 429, "Too Many Requests", {}, None)
    monkeypatch.setattr(F.urllib.request, "urlopen", always_429)
    with pytest.raises(F.FetchError, match="HTTP 429"):
        F._pinned_range("https://zenodo.org/x.zip", attempts=2, pause=lambda s: None)(0, 1)
