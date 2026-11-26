"""fetchers.s3_fetch / run_fetcher scope options added for czii_cryoet and camelyon16 (2026-11-26):
include_keys (key-relative globs), glob refs (key_glob, one scope per ref) and tiff_levels.max_fraction (byte cap and
pass-through to tiff_levels_fetch). Without these options the behaviour is unchanged (tests/test_fetchers*.py)."""
import pytest

from data_engine import fetchers as F

NS = 'xmlns="http://s3.amazonaws.com/doc/2006-03-01/"'


def _listing(keys):
    return (f"<ListBucketResult {NS}><IsTruncated>false</IsTruncated>" +
            "".join(f"<Contents><Key>{k}</Key><Size>{s}</Size><ETag>\"e{i}\"</ETag></Contents>"
                    for i, (k, s) in enumerate(keys)) + "</ListBucketResult>").encode()


def _curl(fetched):
    def curl(url, out):
        fetched.append(url.split(".amazonaws.com/", 1)[1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"x")
    return curl


def test_include_keys_selects_one_processing_folder(tmp_path):
    keys = [("10440/TS_1/Rec/VS10/Tomograms/100/TS_1.mrc", 10), ("10440/TS_1/Rec/VS10/Tomograms/101/TS_1.mrc", 10),
            ("10440/TS_1/Rec/VS5/Tomograms/102/TS_1.mrc", 80), ("10440/TS_1/Rec/VS10/Annotations/100/a-2.0_point.ndjson", 1),
            ("10440/TS_1/Rec/VS10/Annotations/107/a-1.0_orientedpoint.ndjson", 1), ("10440/dataset_metadata.json", 1)]
    fetched = []
    got = F.s3_fetch("bkt", "10440/", tmp_path, get=lambda u: _listing(keys), curl=_curl(fetched), max_bytes=30,
                     include_keys=["*/Rec/VS10/Tomograms/100/*.mrc", "*/Rec/VS10/Annotations/10[0-5]/*-2.0_point.ndjson",
                                   "dataset_metadata.json"])
    assert sorted(fetched) == ["10440/TS_1/Rec/VS10/Annotations/100/a-2.0_point.ndjson",
                               "10440/TS_1/Rec/VS10/Tomograms/100/TS_1.mrc", "10440/dataset_metadata.json"]
    assert (tmp_path / "TS_1/Rec/VS10/Tomograms/100/TS_1.mrc").exists() and len(got) == 3
    # the cap counts only the selected keys (10 + 1 + 1 <= 30); without include_keys the 80-byte tomogram breaks it
    with pytest.raises(F.FetchError, match="byte cap"):
        F.s3_fetch("bkt", "10440/", tmp_path / "all", get=lambda u: _listing(keys), curl=_curl([]), max_bytes=30)


def test_key_glob_keeps_only_the_refs_own_keys(tmp_path):
    keys = [("C16/masks/normal_001_mask.tif", 5), ("C16/masks/tumor_001_mask.tif", 5), ("C16/masks/test_001_mask.tif", 5)]
    fetched = []
    F.s3_fetch("bkt", "C16/masks/", tmp_path, get=lambda u: _listing(keys), curl=_curl(fetched),
               include=["tumor_*", "normal_001*"], key_glob="C16/masks/tumor_*_mask.tif")
    assert fetched == ["C16/masks/tumor_001_mask.tif"]


def test_run_fetcher_lists_a_glob_refs_folder(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(F, "load_config", lambda: {"grp": {"s3": {"prefix": "IGNORED/", "include": ["tumor_*"],
                                                                  "include_keys": ["x"], "tiff_levels": {"prefix": "C16/images/"}}}})
    monkeypatch.setattr(F, "s3_fetch", lambda bucket, prefix, dest, include, exclude, cap, **kw: seen.append(
        (bucket, prefix, include, kw["key_glob"], kw["include_keys"], kw["tiff_levels"])) or [])
    F.run_fetcher("s3", "s3://camelyon-dataset/C16/images/tumor_*.tif", "grp", tmp_path, 1.0)
    F.run_fetcher("s3", "s3://camelyon-dataset/C16/annotations/", "grp", tmp_path, 1.0)
    assert seen[0] == ("camelyon-dataset", "C16/images/", ["tumor_*"], "C16/images/tumor_*.tif", ["x"], {"prefix": "C16/images/"})
    assert seen[1][1] == "IGNORED/" and seen[1][3] is None          # plain ref: <group>.s3.prefix as before


def test_tiff_levels_max_fraction_counts_and_passes_through(tmp_path):
    keys = [("im/A.tif", 1000), ("im/B.tif", 1000)]
    calls = []

    def levels(url, size, out, min_downsample, etag=None, **kw):
        calls.append((url.rsplit("/", 1)[1], kw))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"II*\x00")
    cfg = {"prefix": "im/", "min_downsample": 4}
    with pytest.raises(F.FetchError, match="byte cap"):           # full sizes (2000) count without max_fraction
        F.s3_fetch("bkt", "im/", tmp_path, get=lambda u: _listing(keys), curl=None, levels=levels, max_bytes=500,
                   tiff_levels=cfg)
    got = F.s3_fetch("bkt", "im/", tmp_path, get=lambda u: _listing(keys), curl=None, levels=levels, max_bytes=500,
                     tiff_levels={**cfg, "max_fraction": 0.2, "keep_description": True, "workers": 6})
    assert sorted(p.name for p in got) == ["A.levels.tif", "B.levels.tif"]
    assert sorted(calls) == [("A.tif", {"max_fraction": 0.2, "keep_description": True, "workers": 6}),
                             ("B.tif", {"max_fraction": 0.2, "keep_description": True, "workers": 6})]
