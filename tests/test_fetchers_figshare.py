"""fetchers: figshare files by HTTP range requests (registry batch 4, 2026-11-26). ndownloader.figshare.com answers every
request with a redirect to a 10 s signed URL of the same file in figshare's storage; range reads may follow exactly that
redirect (same file id, https, figshare's storage bucket) and nothing else, and other hosts stay pinned as before."""
import io
import zipfile

import pytest

from data_engine import fetchers as F

DL = "https://ndownloader.figshare.com/files/44561792"
STORE = "https://44c1cec316ec56bca76dfd65d2882b20.r2.cloudflarestorage.com/figshare-com-storage/44561792/cropped.zip"


def test_figshare_storage_ok_accepts_only_the_same_file_in_figshare_storage():
    assert F.figshare_storage_ok(DL, STORE + "?X-Amz-Expires=10&X-Amz-Signature=ab")
    assert F.figshare_storage_ok(DL, STORE)
    assert not F.figshare_storage_ok(DL, STORE.replace("44561792", "44561793"))           # another file
    assert not F.figshare_storage_ok(DL, STORE.replace("https:", "http:"))                 # not TLS
    assert not F.figshare_storage_ok(DL, STORE.replace("figshare-com-storage", "other-bucket"))
    assert not F.figshare_storage_ok(DL, "https://evil.example.com/figshare-com-storage/44561792/cropped.zip")
    assert not F.figshare_storage_ok(DL, "https://x.r2.cloudflarestorage.com.evil.com/figshare-com-storage/44561792/a")
    assert not F.figshare_storage_ok("https://zenodo.org/files/44561792", STORE)            # not a figshare ref
    assert not F.figshare_storage_ok(DL.replace("https:", "http:"), STORE)


def test_figshare_storage_ok_accepts_springer_nature_figshare_storage():
    """Files of springernature.figshare.com (Sci Data records) redirect to Springer Nature's S3 bucket (PALM.zip,
    2026-11-30); only that bucket, the same file id and https pass."""
    dl = "https://ndownloader.figshare.com/files/37786152"
    npg = "https://s3-eu-west-1.amazonaws.com/pstorage-npg-968563215/37786152/PALM.zip"
    assert F.figshare_storage_ok(dl, npg + "?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Expires=10")
    assert not F.figshare_storage_ok(dl, npg.replace("37786152/", "37786153/"))             # another file
    assert not F.figshare_storage_ok(dl, npg.replace("https:", "http:"))                    # not TLS
    assert not F.figshare_storage_ok(dl, npg.replace("pstorage-npg-968563215", "pstorage-npg-1"))   # another bucket
    assert not F.figshare_storage_ok(dl, npg.replace("pstorage-npg-968563215", "pstorage-ucl-2748466690"))
    assert not F.figshare_storage_ok(dl, npg.replace("s3-eu-west-1.amazonaws.com", "s3.evil.example.com"))
    assert not F.figshare_storage_ok("https://zenodo.org/files/37786152", npg)              # not a figshare ref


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


def test_pinned_range_refuses_a_foreign_redirect_unless_followed(monkeypatch):
    blob = bytes(range(256))
    monkeypatch.setattr(F.urllib.request, "urlopen", _Server(blob, DL, STORE + "?sig=1"))
    with pytest.raises(F.FetchError, match="redirected off its host"):
        F._pinned_range(DL, attempts=1)(0, 9)
    assert F._pinned_range(DL, attempts=1, follow=F.figshare_storage_ok)(3, 9) == blob[3:10]
    monkeypatch.setattr(F.urllib.request, "urlopen", _Server(blob, DL, "https://evil.example.com/f"))
    with pytest.raises(F.FetchError, match="redirected off its host"):
        F._pinned_range(DL, attempts=1, follow=F.figshare_storage_ok)(0, 9)


def test_remote_zip_members_reads_a_figshare_zip_without_head_and_without_unlisted_bytes(tmp_path, monkeypatch):
    members = {"cropped/pat1_cropped.nii.gz": b"A" * 5000, "cropped/pat0_cropped.nii.gz": b"T" * 7000,
               "cropped/pat1_cropped_seg.nii.gz": b"B" * 3000}
    blob = _zip(members)
    server = _Server(blob, DL, STORE + "?X-Amz-Expires=10")
    monkeypatch.setattr(F.urllib.request, "urlopen", server)
    monkeypatch.setattr(F, "_http_size", lambda url: pytest.fail("HEAD must not be used for figshare"))
    want = ["cropped/pat1_cropped.nii.gz", "cropped/pat1_cropped_seg.nii.gz"]
    out = F.remote_zip_members(DL, want, tmp_path / "raw", tmp_path / "s.json", workers=1)
    assert out["fetched"] == 2 and out["selected"] == 2
    for n in want:
        assert (tmp_path / "raw" / n).read_bytes() == members[n]
    assert not (tmp_path / "raw" / "cropped/pat0_cropped.nii.gz").exists()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        spans = F.member_spans(z.infolist(), z.start_dir)
    lo, hi = spans["cropped/pat0_cropped.nii.gz"]
    assert server.ranges[0] == (0, 0)                                  # the size probe: one byte, no HEAD
    assert not any(a <= hi and b >= lo for a, b in server.ranges[1:])  # no byte of the unlisted member


def test_figshare_file_source_refuses_other_hosts_and_foreign_redirects(monkeypatch):
    with pytest.raises(F.FetchError, match="not a figshare download URL"):
        F.figshare_file_source("https://zenodo.org/records/1/files/x.zip")
    monkeypatch.setattr(F.urllib.request, "urlopen", _Server(b"x" * 10, DL, "https://evil.example.com/f"))
    with pytest.raises(F.FetchError, match="outside figshare storage"):
        F.figshare_file_source(DL)
