"""fetchers.tiff_levels_fetch / s3_fetch(tiff_levels=...): coarse pyramid levels of a remote tiled TIFF by range requests."""
import json
import struct

import numpy as np
import pytest
from PIL import Image

from data_engine import fetchers as F

TILE = 16


def _tags(w, h, extra=None):
    """Tags of one uncompressed RGB tiled IFD (values in little-endian bytes, as tiff_ifds returns them)."""
    def e(typ, vals, fmt):
        return [typ, len(vals), struct.pack(f"<{len(vals)}{fmt}", *vals), None]
    t = {256: e(4, [w], "I"), 257: e(4, [h], "I"), 258: e(3, [8, 8, 8], "H"), 259: e(3, [1], "H"), 262: e(3, [2], "H"),
         277: e(3, [3], "H"), 284: e(3, [1], "H"), 322: e(3, [TILE], "H"), 323: e(3, [TILE], "H"),
         282: [5, 1, struct.pack("<II", 20000, 1), None], 296: e(3, [3], "H")}
    t.update(extra or {})
    return t


def _tiles(a):
    h, w = a.shape[:2]
    out = []
    for y in range(0, h, TILE):
        for x in range(0, w, TILE):
            t = np.zeros((TILE, TILE, 3), np.uint8)
            part = a[y:y + TILE, x:x + TILE]
            t[:part.shape[0], :part.shape[1]] = part
            out.append(t.tobytes())
    return out


def _pyramid():
    rng = np.random.default_rng(0)
    levels = [rng.integers(0, 255, (48 // 2 ** k, 64 // 2 ** k, 3), dtype=np.uint8) for k in range(3)]
    label = rng.integers(0, 255, (10, 30, 3), dtype=np.uint8)           # a tiled non-pyramid image (other aspect ratio)
    ifds = [(_tags(a.shape[1], a.shape[0]), _tiles(a)) for a in levels] + [(_tags(30, 10), _tiles(label))]
    return levels, F.tiff_subset_bytes("<", ifds)


def _server(data, calls):
    def fetch(start, end):
        calls.append((start, end))
        return data[start:end + 1]
    return fetch


def test_tiff_levels_fetch_keeps_coarse_levels_byte_identical(tmp_path, monkeypatch):
    levels, data = _pyramid()
    calls = []
    small = F._block_reader
    monkeypatch.setattr(F, "_block_reader", lambda fetch, size: small(fetch, size, block=64))   # tiny file: small blocks
    out = tmp_path / "s.levels.tif"
    got = F.tiff_levels_fetch("https://b.s3.amazonaws.com/s.tif", len(data), out, 2, etag="e1", fetch=_server(data, calls),
                              max_fraction=0.5)
    assert got == out and not list(tmp_path.glob(".*part"))
    meta = json.loads((tmp_path / "s.levels.json").read_text())
    assert meta["level0"] == [64, 48] and [k["ifd"] for k in meta["levels"]] == [1, 2] and meta["etag"] == "e1"
    assert meta["levels"][0]["downsample"] == [2.0, 2.0] and meta["level0_resolution"]["x_resolution"] == 20000.0
    assert meta["fetched_bytes"] == 5 * TILE * TILE * 3
    with Image.open(out) as im:
        frames = []
        for k in range(im.n_frames):
            im.seek(k)
            frames.append(np.asarray(im.convert("RGB")))
    assert len(frames) == 2 and all(np.array_equal(a, b) for a, b in zip(frames, levels[1:]))
    f = F._RangeFile(len(data), _server(data, []))
    _, ifds = F.tiff_ifds(f)
    tiles0 = list(zip(F.tiff_ints(f, "<", ifds[0][324]), F.tiff_ints(f, "<", ifds[0][325])))
    touched = sum(max(0, min(e + 1, o + n) - max(s, o)) for s, e in calls for o, n in tiles0)
    assert touched < 2 * 64                            # level 0's tiles: at most block-alignment slack next to its IFD


def test_tiff_levels_fetch_refuses_level_zero_and_missing_levels(tmp_path):
    _, data = _pyramid()
    with pytest.raises(F.FetchError, match="more than"):
        F.tiff_levels_fetch("u", len(data), tmp_path / "a.levels.tif", 1, fetch=_server(data, []))
    with pytest.raises(F.FetchError, match="no tiled pyramid level"):
        F.tiff_levels_fetch("u", len(data), tmp_path / "a.levels.tif", 8, fetch=_server(data, []))
    assert not list(tmp_path.iterdir())
    with pytest.raises(F.FetchError, match="not a TIFF"):
        F.tiff_levels_fetch("u", 16, tmp_path / "b.levels.tif", 2, fetch=_server(b"\x89PNG" + b"\0" * 12, []))


def test_bigtiff_ifds_and_narrowing():
    """A hand-made little-endian BigTIFF with one 2-tile IFD whose tile offsets are LONG8 (out of line)."""
    tiles = [b"A" * 768, b"B" * 768]                     # 16 x 16 x 3 bytes each
    inline = [(256, 4, 1, 32), (257, 4, 1, 16), (277, 3, 1, 3), (322, 3, 1, 16), (323, 3, 1, 16)]
    n = len(inline) + 2
    ifd_at = 16 + sum(map(len, tiles))
    extra = ifd_at + 8 + 20 * n + 8
    data = bytearray(struct.pack("<2sHHHQ", b"II", 43, 8, 0, ifd_at)) + b"".join(tiles) + struct.pack("<Q", n)
    for tag, typ, cnt, val in inline:
        data += struct.pack("<HHQQ", tag, typ, cnt, val)
    data += struct.pack("<HHQQ", 324, 16, 2, extra)                        # 2 x LONG8 = 16 bytes: out of line
    data += struct.pack("<HHQ", 325, 4, 2) + struct.pack("<2I", 768, 768)   # 2 x LONG = 8 bytes: inline
    data += struct.pack("<Q", 0) + struct.pack("<2Q", 16, 16 + 768)
    data = bytes(data)
    f = F._RangeFile(len(data), lambda s, e: data[s:e + 1])
    bo, ifds = F.tiff_ifds(f)
    assert bo == "<" and len(ifds) == 1
    assert F.tiff_ints(f, bo, ifds[0][324]) == [16, 784] and F.tiff_ints(f, bo, ifds[0][325]) == [768, 768]
    sub = F.tiff_subset_bytes(bo, [(ifds[0], tiles)])
    g = F._RangeFile(len(sub), lambda s, e: sub[s:e + 1])
    bo2, ifds2 = F.tiff_ifds(g)
    assert sub[:4] == b"II*\x00" and ifds2[0][324][0] == 4 and ifds2[0][325][0] == 4
    assert [sub[o:o + 768] for o in F.tiff_ints(g, bo2, ifds2[0][324])] == tiles
    assert F.tiff_ints(g, bo2, ifds2[0][256]) == [32] and F.tiff_ints(g, bo2, ifds2[0][322]) == [16]


def test_s3_fetch_routes_tiffs_under_the_prefix_to_the_level_fetcher(tmp_path):
    ns = 'xmlns="http://s3.amazonaws.com/doc/2006-03-01/"'
    keys = [("wsibulk/images/A1.tif", 5000), ("wsibulk/images/notes.txt", 3)]
    listing = (f"<ListBucketResult {ns}><IsTruncated>false</IsTruncated>" +
               "".join(f"<Contents><Key>{k}</Key><Size>{s}</Size><ETag>\"etag{i}\"</ETag></Contents>"
                       for i, (k, s) in enumerate(keys)) + "</ListBucketResult>").encode()
    seen, fetched = [], []

    def levels(url, size, out, min_downsample, etag=None):
        seen.append((url.rsplit("/", 1)[1], size, out.name, min_downsample, etag))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"II*\x00")

    def curl(url, out):
        fetched.append(url.rsplit("/", 1)[1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"x")
    got = F.s3_fetch("bkt", "wsibulk/images/", tmp_path, get=lambda u: listing, curl=curl, levels=levels,
                     tiff_levels={"prefix": "wsibulk/images/", "min_downsample": 16})
    assert seen == [("A1.tif", 5000, "A1.levels.tif", 16.0, "etag0")] and fetched == ["notes.txt"]
    assert sorted(p.name for p in got) == ["A1.levels.tif", "notes.txt"] and not (tmp_path / "A1.tif").exists()
    # an annotation prefix of the same group is fetched whole
    other = listing.replace(b"wsibulk/images/", b"wsibulk/annotations-tumor-bulk/masks/")
    seen.clear()
    F.s3_fetch("bkt", "wsibulk/annotations-tumor-bulk/", tmp_path / "ann", get=lambda u: other, curl=curl, levels=levels,
               tiff_levels={"prefix": "wsibulk/images/", "min_downsample": 16})
    assert not seen and (tmp_path / "ann" / "masks" / "A1.tif").exists()


def test_s3_fetch_reports_the_level_fetch_error(tmp_path):
    ns = 'xmlns="http://s3.amazonaws.com/doc/2006-03-01/"'
    listing = (f"<ListBucketResult {ns}><IsTruncated>false</IsTruncated><Contents><Key>im/A.tif</Key><Size>9</Size>"
               "</Contents></ListBucketResult>").encode()

    def levels(url, size, out, min_downsample, etag=None):
        raise F.FetchError("no tiled pyramid level")
    with pytest.raises(F.FetchError, match="first error: FetchError: no tiled pyramid level"):
        F.s3_fetch("bkt", "im/", tmp_path, get=lambda u: listing, curl=None, levels=levels,
                   tiff_levels={"prefix": "im/", "min_downsample": 16})
