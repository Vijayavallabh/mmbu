import io
import json
import zipfile

from data_engine import fetchers as F


def _writer(store):
    def curl(url, out):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(store.get(url, b"data"))
    return curl


def test_osf_recursion_include_and_pagination(tmp_path):
    api = "https://api.osf.io/v2/nodes/n1/files/osfstorage/"
    pages = {
        api: {"data": [{"attributes": {"name": "license.txt", "kind": "file"}, "links": {"download": "https://osf.io/d/lic"}},
                       {"attributes": {"name": "labeled-images", "kind": "folder"},
                        "relationships": {"files": {"links": {"related": {"href": "https://api.osf.io/f/lab"}}}}},
                       {"attributes": {"name": "labeled-videos", "kind": "folder"},
                        "relationships": {"files": {"links": {"related": {"href": "https://api.osf.io/f/vid"}}}}}],
              "links": {"next": None}},
        "https://api.osf.io/f/lab": {"data": [{"attributes": {"name": "a.jpg", "kind": "file"}, "links": {"download": "https://osf.io/d/a"}}],
                                     "links": {"next": "https://api.osf.io/f/lab?page=2"}},
        "https://api.osf.io/f/lab?page=2": {"data": [{"attributes": {"name": "b.jpg", "kind": "file"}, "links": {"download": "https://osf.io/d/b"}}],
                                            "links": {"next": None}}}
    got = F.osf_fetch("https://osf.io/n1/", tmp_path, include=["license.txt", "labeled-images"],
                      get=lambda u: json.dumps(pages[u]).encode(), curl=_writer({}))
    assert sorted(p.relative_to(tmp_path).as_posix() for p in got) == ["labeled-images/a.jpg", "labeled-images/b.jpg", "license.txt"]


def test_s3_listing_continuation_and_exclude(tmp_path):
    ns = 'xmlns="http://s3.amazonaws.com/doc/2006-03-01/"'
    p1 = f'<ListBucketResult {ns}><IsTruncated>true</IsTruncated><NextContinuationToken>t2</NextContinuationToken>' \
         f'<Contents><Key>raw/x_proj.tif</Key></Contents><Contents><Key>raw/x_stack.tif</Key></Contents></ListBucketResult>'
    p2 = f'<ListBucketResult {ns}><IsTruncated>false</IsTruncated><Contents><Key>raw/y_proj.tif</Key></Contents></ListBucketResult>'
    get = lambda u: (p2 if "continuation-token=t2" in u else p1).encode()          # noqa: E731
    got = F.s3_fetch("bkt", "raw/", tmp_path, exclude=["*_stack.tif"], get=get, curl=_writer({}))
    assert sorted(p.name for p in got) == ["x_proj.tif", "y_proj.tif"]


def test_tcia_manifest_only_listed_series_modality_filter_and_resume(tmp_path):
    manifest = "downloadServerUrl=https://x\nincludeAnnotation=true\nListOfSeriesToDownload=\n1.2.3\n9.9.9\n"
    series = [{"SeriesInstanceUID": "1.2.3", "PatientID": "P1", "Modality": "CT"},
              {"SeriesInstanceUID": "9.9.9", "PatientID": "P2", "Modality": "DX"},
              {"SeriesInstanceUID": "7.7.7", "PatientID": "P3", "Modality": "CT"}]          # not in the manifest
    assert F.parse_tcia_manifest(manifest) == ["1.2.3", "9.9.9"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("000001.dcm", b"DICM")
    calls = []

    def curl(url, out):
        calls.append(url)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(manifest.encode() if url.endswith(".tcia") else buf.getvalue())
    get = lambda u: json.dumps(series).encode()                                       # noqa: E731
    got = F.tcia_fetch("https://www.cancerimagingarchive.net/x/LIDC.tcia", tmp_path, "LIDC-IDRI", "CT", get=get, curl=curl)
    assert [p.name for p in got] == ["1.2.3"] and (tmp_path / "P1" / "1.2.3" / "000001.dcm").exists()
    assert not any("7.7.7" in c for c in calls)                                         # never fetches unlisted series
    n = len(calls)
    F.tcia_fetch("https://www.cancerimagingarchive.net/x/LIDC.tcia", tmp_path, "LIDC-IDRI", "CT", get=get, curl=curl)
    assert len(calls) == n                                                              # resume


def test_tcia_budget_charges_only_missing_series(tmp_path):
    manifest = "ListOfSeriesToDownload=\n1.1\n2.2\n"
    series = [{"SeriesInstanceUID": "1.1", "PatientID": "P1", "FileSize": "3e9"},
              {"SeriesInstanceUID": "2.2", "PatientID": "P2", "FileSize": "5e9"}]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("000001.dcm", b"DICM")

    def curl(url, out):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(manifest.encode() if url.endswith(".tcia") else buf.getvalue())
    get = lambda u: json.dumps(series).encode()                                       # noqa: E731
    (tmp_path / "P1" / "1.1").mkdir(parents=True)
    (tmp_path / "P1" / "1.1" / ".done").write_text("{}")                              # already on disk
    asked = []
    F.tcia_fetch("https://www.cancerimagingarchive.net/x/C.tcia", tmp_path, "C", get=get, curl=curl, budget=asked.append)
    assert asked == [5.0]
    asked.clear()
    F.tcia_fetch("https://www.cancerimagingarchive.net/x/C.tcia", tmp_path, "C", get=get, curl=curl, budget=asked.append)
    assert asked == [0.0]                                                               # complete: needs no headroom


def test_kaggle_dataset_fetch_token_handling_and_resume(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("video01/frame_1_endo.png", b"png")
    seen = []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req, timeout=0):
        seen.append(req)
        return Resp(buf.getvalue())
    got = F.kaggle_fetch("newslab/cholecseg8k", tmp_path, token="KGAT_test", opener=opener)
    assert got == [tmp_path] and (tmp_path / "video01" / "frame_1_endo.png").exists()
    req = seen[0]
    assert req.full_url == "https://www.kaggle.com/api/v1/datasets/download/newslab/cholecseg8k"
    assert req.unredirected_hdrs.get("Authorization") == "Bearer KGAT_test" and "Authorization" not in req.headers
    assert not list(tmp_path.glob("*.zip"))                                            # archive removed
    F.kaggle_fetch("newslab/cholecseg8k", tmp_path, token="KGAT_test", opener=opener)
    assert len(seen) == 1                                                              # resume via marker
    import pytest
    with pytest.raises(F.FetchError):
        F.kaggle_fetch("competitions/rsna-2024-lumbar", tmp_path, token="KGAT_test", opener=opener)


def test_kaggle_without_token_is_a_human_action(tmp_path, monkeypatch):
    import copy
    from tests.test_download import GOOD, _approved
    import data_engine.download as DL
    monkeypatch.setattr(F, "kaggle_token", lambda: None)
    e = copy.deepcopy(GOOD)
    e["source"]["download"] = [{"method": "kaggle", "ref": "owner/slug", "size_gb": 0.1}]
    log = DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e})
    assert log["human_actions"] and not log["files"]


def test_tcia_series_of_one_patient_get_distinct_zips(tmp_path):
    manifest = "ListOfSeriesToDownload=\n1.2.840.5.111\n1.2.840.5.222\n"
    series = [{"SeriesInstanceUID": "1.2.840.5.111", "PatientID": "P1"},
              {"SeriesInstanceUID": "1.2.840.5.222", "PatientID": "P1"}]          # same patient, same UID prefix
    zips = []

    def curl(url, out):
        out.parent.mkdir(parents=True, exist_ok=True)
        if url.endswith(".tcia"):
            out.write_text(manifest)
            return
        zips.append(out.name)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("1.dcm", url.encode())
        out.write_bytes(buf.getvalue())
    get = lambda u: json.dumps(series).encode()                                       # noqa: E731
    F.tcia_fetch("https://www.cancerimagingarchive.net/x/P.tcia", tmp_path, "C", get=get, curl=curl, workers=1)
    assert sorted(zips) == ["1.2.840.5.111.zip", "1.2.840.5.222.zip"]
    a = (tmp_path / "P1" / "1.2.840.5.111" / "1.dcm").read_bytes()
    b = (tmp_path / "P1" / "1.2.840.5.222" / "1.dcm").read_bytes()
    assert a.endswith(b"1.2.840.5.111") and b.endswith(b"1.2.840.5.222")
