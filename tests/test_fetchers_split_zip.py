"""Range-read helpers for split/spanned zips (data_engine.fetchers): concatenated parts, the rewritten single-disk view of
a real Info-ZIP split archive, a STORED inner zip read through a window, the bounded read-ahead (never a byte of another
member), WinZip-AES members through aes_opener, and that only listed members' bytes are requested."""
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest

from data_engine import fetchers as F


def _local(path: Path, log: list | None = None):
    data = path.read_bytes()

    def fetch(start, end):
        if log is not None:
            log.append((path.name, start, end))
        assert 0 <= start <= end < len(data)
        return data[start:end + 1]
    return fetch, len(data)


def test_concat_and_window():
    parts = [(lambda s, e: b"abcd"[s:e + 1], 4), (lambda s, e: b"efg"[s:e + 1], 3)]
    f, n = F.concat_fetch(parts)
    assert n == 7 and f(0, 6) == b"abcdefg" and f(3, 4) == b"de"
    w = F.window_fetch(f, 2, 4)
    assert w(0, 3) == b"cdef"
    with pytest.raises(F.FetchError):
        w(0, 4)


@pytest.mark.skipif(shutil.which("zip") is None, reason="Info-ZIP zip not installed")
def test_split_zip_view_reads_members_of_a_real_split_archive(tmp_path):
    src = tmp_path / "src"
    (src / "train").mkdir(parents=True)
    (src / "test").mkdir()
    rng = np.random.default_rng(0)
    blobs = {}
    for name in ("train/a.bin", "train/b.bin", "test/c.bin"):
        blobs[name] = rng.integers(0, 256, 150_000, dtype=np.uint8).tobytes()
        (src / name).write_bytes(blobs[name])
    out = tmp_path / "arc" / "x.zip"
    out.parent.mkdir()
    subprocess.run(["zip", "-q", "-r", "-0", "-s", "100k", str(out), "train", "test"], cwd=src, check=True)
    parts = sorted(out.parent.glob("x.z0*")) + [out]
    assert len(parts) >= 3
    log = []
    view, size, entries = F.split_zip_view([_local(p, log) for p in parts])
    assert set(entries) >= set(blobs)
    rec = F.remote_zip_members("local", ["train/a.bin", "train/b.bin"], tmp_path / "dst", tmp_path / "state.json",
                               fetch=view, size=size)
    assert rec["selected"] == rec["fetched"] == 2
    for name in ("train/a.bin", "train/b.bin"):
        assert (tmp_path / "dst" / name).read_bytes() == blobs[name]
    # no byte of the unlisted member was requested: map each logged range to absolute offsets and compare
    starts, acc = {}, 0
    for p in parts:
        starts[p.name] = acc
        acc += p.stat().st_size
    c0 = entries["test/c.bin"]
    joined = b"".join(p.read_bytes() for p in parts)
    nlen, xlen = int.from_bytes(joined[c0 + 26:c0 + 28], "little"), int.from_bytes(joined[c0 + 28:c0 + 30], "little")
    with zipfile.ZipFile(F._RangeFile(size, view)) as z:
        csize = z.getinfo("test/c.bin").compress_size
    nxt = c0 + 30 + nlen + xlen + csize                  # end of the unlisted member's data
    for name, s, e in log:
        a, b = starts[name] + s, starts[name] + e
        assert b < c0 or a >= nxt, f"requested bytes {a}-{b} of the unlisted member"


def test_stored_member_view_and_readahead_bounds(tmp_path):
    inner = tmp_path / "inner.zip"
    with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("images/a.txt", "A" * 5000)
        z.writestr("images/b.txt", "B" * 5000)
    outer = tmp_path / "outer.zip"
    with zipfile.ZipFile(outer, "w", zipfile.ZIP_STORED) as z:
        z.write(inner, "pkg/inner.zip")
    log = []
    f, n = _local(outer, log)
    wf, wn = F.stored_member_view(f, n, "pkg/inner.zip")
    rec = F.remote_zip_members("x", ["images/a.txt"], tmp_path / "d", tmp_path / "s.json", fetch=wf, size=wn)
    assert rec["fetched"] == 1 and (tmp_path / "d/images/a.txt").read_text() == "A" * 5000
    with zipfile.ZipFile(inner) as z:
        b_off = z.getinfo("images/b.txt").header_offset
    base = n - n                                         # outer offsets: inner data start found via the window
    data_start = F.stored_member_view(f, n, "pkg/inner.zip")[0](0, 3)
    assert data_start == b"PK\x03\x04"
    # read-ahead never crosses into member b: bounds stop it at b's local header
    bounds = [0, b_off]
    calls = []
    ra = F._readahead(lambda s, e: calls.append((s, e)) or bytes(e - s + 1), 100_000, bounds, block=1 << 16)
    ra(10, 20)
    assert calls[-1] == (10, b_off - 1) and base == 0


def test_aes_opener_reads_winzip_aes(tmp_path):
    pyzipper = pytest.importorskip("pyzipper")
    p = tmp_path / "aes.zip"
    with pyzipper.AESZipFile(p, "w", compression=pyzipper.ZIP_DEFLATED, encryption=pyzipper.WZ_AES) as z:
        z.setpassword(b"pw")
        z.writestr("imagesTr/a.nii.gz", b"x" * 10000)
        z.writestr("imagesTs/t.nii.gz", b"y" * 10000)
    f, n = _local(p)
    rec = F.remote_zip_members("aes", ["imagesTr/a.nii.gz"], tmp_path / "o", tmp_path / "s.json", fetch=f, size=n,
                               opener=F.aes_opener("pw"))
    assert rec["fetched"] == 1 and (tmp_path / "o/imagesTr/a.nii.gz").read_bytes() == b"x" * 10000
    assert not (tmp_path / "o/imagesTs").exists()
