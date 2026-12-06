"""fetchers: Mendeley Data files by HTTP range requests (2026-12-05, zn_tb_sputum_bacilli). data.mendeley.com answers a
public-files URL with a redirect to an object of Mendeley's public-files bucket on S3; range reads may follow exactly
that redirect (https, that bucket, a uuid object name) and nothing else, so remote_zip_members (fetch_config
extract.range_members) can stream listed members of a Mendeley zip without the other members' bytes."""
import io
import zipfile

import pytest

from data_engine import fetchers as F

DL = ("https://data.mendeley.com/public-files/datasets/34gymtj5yc/files/1ce83ec1-c157-45f1-a32d-b5f6a745d6b1/"
      "file_downloaded")
STORE = "https://prod-dcd-datasets-public-files-eu-west-1.s3.eu-west-1.amazonaws.com/be7f76fa-89b4-4f87-98e7-6bff09b0231d"


def test_mendeley_storage_ok_accepts_only_the_public_files_bucket():
    assert F.mendeley_storage_ok(DL, STORE)
    assert F.mendeley_storage_ok(DL, STORE + "?response-content-disposition=attachment")
    assert not F.mendeley_storage_ok(DL, STORE.replace("https:", "http:"))                       # not TLS
    assert not F.mendeley_storage_ok(DL, STORE.replace("public-files-eu-west-1.s3", "other-bucket.s3"))
    assert not F.mendeley_storage_ok(DL, STORE + "/extra")                                       # not one object
    assert not F.mendeley_storage_ok(DL, "https://evil.example.com/be7f76fa-89b4-4f87-98e7-6bff09b0231d")
    assert not F.mendeley_storage_ok(DL, STORE.replace(".amazonaws.com/", ".amazonaws.com.evil.com/"))
    assert not F.mendeley_storage_ok(DL.replace("https:", "http:"), STORE)                        # not a TLS ref
    assert not F.mendeley_storage_ok("https://zenodo.org/records/1/files/x.zip", STORE)          # not a Mendeley ref
    assert not F.mendeley_storage_ok(DL.replace("/file_downloaded", "/other"), STORE)


def _zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    return buf.getvalue()


class _Server:
    """Fake urlopen: a range request for `src` ends (after redirects) at `final` and gets bytes of `blob`."""

    def __init__(self, blob: bytes, src: str, final: str):
        self.blob, self.src, self.final, self.ranges = blob, src, final, []

    def __call__(self, req, timeout=None):
        assert req.full_url == self.src and req.get_method() == "GET"
        a, b = (int(x) for x in req.headers["Range"].split("=")[1].split("-"))
        self.ranges.append((a, b))
        body, total, final = self.blob[a:b + 1], len(self.blob), self.final

        class Resp:
            status = 206
            headers = {"Content-Range": f"bytes {a}-{b}/{total}"}

            def geturl(self):
                return final

            def read(self):
                return body

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False
        return Resp()


def test_remote_zip_members_reads_a_mendeley_zip_without_head_and_without_unlisted_bytes(tmp_path, monkeypatch):
    members = {"images/train/sputum_train_0001.jpg": b"A" * 5000, "images/test/sputum_test_0001.jpg": b"T" * 7000,
               "labels/train/sputum_train_0001.txt": b"0 0.5 0.5 0.1 0.1\n"}
    blob = _zip(members)
    server = _Server(blob, DL, STORE)
    monkeypatch.setattr(F.urllib.request, "urlopen", server)
    monkeypatch.setattr(F, "_http_size", lambda url: pytest.fail("HEAD must not be used for Mendeley"))
    want = ["images/train/sputum_train_0001.jpg", "labels/train/sputum_train_0001.txt"]
    out = F.remote_zip_members(DL, want, tmp_path / "raw", tmp_path / "s.json", workers=1)
    assert out["fetched"] == 2 and out["selected"] == 2
    for n in want:
        assert (tmp_path / "raw" / n).read_bytes() == members[n]
    assert not (tmp_path / "raw" / "images/test").exists()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        spans = F.member_spans(z.infolist(), z.start_dir)
    lo, hi = spans["images/test/sputum_test_0001.jpg"]
    assert server.ranges[0] == (0, 0)                                  # the size probe: one byte, no HEAD
    assert not any(a <= hi and b >= lo for a, b in server.ranges[1:])  # no byte of the unlisted test member


def test_mendeley_file_source_refuses_other_urls_and_foreign_redirects(monkeypatch):
    with pytest.raises(F.FetchError, match="not a Mendeley Data public file URL"):
        F.mendeley_file_source("https://zenodo.org/records/1/files/x.zip")
    monkeypatch.setattr(F.urllib.request, "urlopen", _Server(b"x" * 10, DL, "https://evil.example.com/f"))
    with pytest.raises(F.FetchError, match="outside Mendeley's public-files bucket"):
        F.mendeley_file_source(DL)
    monkeypatch.setattr(F.urllib.request, "urlopen", _Server(b"x" * 10, DL, STORE))
    fetch, size = F.mendeley_file_source(DL)
    assert size == 10 and fetch(2, 4) == b"xxx"
    monkeypatch.setattr(F.urllib.request, "urlopen", _Server(b"x" * 10, DL, "https://evil.example.com/f"))
    with pytest.raises(F.FetchError, match="redirected off its host"):
        fetch(0, 1)                                                    # every later request is checked again
