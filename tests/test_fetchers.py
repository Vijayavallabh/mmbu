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


def test_kaggle_archive_sha256_reaches_the_download_log(tmp_path, monkeypatch):
    """The archive is hashed while it streams (2026-12-01): sha256, bytes and member count go into the .done marker
    before the archive is deleted, and the ledger-gated download writes them into download_log.jsonl."""
    import copy
    import hashlib
    import urllib.request
    import data_engine.download as DL
    from tests.test_download import GOOD, _approved
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("COVID/Covid (1).png", b"png-1")
        z.writestr("non-COVID/Non-Covid (1).png", b"png-2")
    data, calls = buf.getvalue(), []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout=0):
        calls.append(req.full_url)
        return Resp(data)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(F, "kaggle_token", lambda: "KGAT_test")
    monkeypatch.setattr(F, "load_config", lambda: {})
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    e = copy.deepcopy(GOOD)
    e["source"]["url"] = "https://www.kaggle.com/datasets/owner/slug"          # the host the Kaggle route is gated on
    e["source"]["download"] = [{"method": "kaggle", "ref": "owner/slug/2", "size_gb": 0.001}]
    log = DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e})
    want = {"file": "owner__slug.zip", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "members": 2,
            "archive_deleted": True}
    assert calls == ["https://www.kaggle.com/api/v1/datasets/download/owner/slug?datasetVersionNumber=2"]
    rec = log["files"][0]
    assert {k: rec.get(k) for k in want} == want and rec["method"] == "kaggle" and rec["time"]
    fetch = tmp_path / e["id"] / "_fetch" / "kaggle"
    assert (fetch / "COVID" / "Covid (1).png").read_bytes() == b"png-1" and not list(fetch.glob("*.zip"))
    logged = json.loads((tmp_path / e["id"] / "download_log.jsonl").read_text().splitlines()[-1])
    assert logged["files"][0]["sha256"] == want["sha256"]
    # a refetch run finds the marker: no request, and the log repeats the hash recorded when the archive was fetched
    (tmp_path / e["id"] / "download_log.jsonl").unlink()
    log2 = DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e})
    assert len(calls) == 1 and log2["files"][0]["sha256"] == want["sha256"]
    # a marker from before 2026-12-01 holds no hash: logged as None, never guessed
    (fetch / "owner__slug.done").write_text(json.dumps({"ref": "owner/slug/2", "bytes": 5}))
    assert F.kaggle_archive_log("owner/slug/2", fetch) == {"bytes": 5, "sha256": None}


def test_kaggle_marker_is_written_before_the_archive_is_deleted(tmp_path, monkeypatch):
    """The .done marker, with the sha256 taken from the stream, is written before the extracted archive is deleted, so
    a crash between the two steps keeps the hash; the next call finds the marker, removes the leftover archive and
    fetches nothing."""
    import hashlib
    import pathlib
    import pytest
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("COVID/Covid (1).png", b"png-1")
    data, calls = buf.getvalue(), []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req, timeout=0):
        calls.append(req.full_url)
        return Resp(data)
    marker, archive = tmp_path / "owner__slug.done", tmp_path / "owner__slug.zip"
    at_unlink, orig = [], pathlib.Path.unlink

    def crash(self, *a, **k):
        if self == archive:
            at_unlink.append(json.loads(marker.read_text()) if marker.exists() else None)
            raise OSError("simulated crash before the archive is deleted")
        return orig(self, *a, **k)
    monkeypatch.setattr(pathlib.Path, "unlink", crash)
    with pytest.raises(OSError, match="simulated crash"):
        F.kaggle_fetch("owner/slug/2", tmp_path, token="KGAT_test", opener=opener)
    sha = hashlib.sha256(data).hexdigest()
    assert at_unlink and at_unlink[0] is not None                       # the marker existed when the deletion began
    assert at_unlink[0]["sha256"] == sha and at_unlink[0]["bytes"] == len(data) and at_unlink[0]["members"] == 1
    assert archive.exists() and (tmp_path / "COVID" / "Covid (1).png").exists()
    assert not list(tmp_path.glob("*.part"))                            # the marker was written whole (no temp file)
    monkeypatch.setattr(pathlib.Path, "unlink", orig)
    assert F.kaggle_fetch("owner/slug/2", tmp_path, token="KGAT_test", opener=opener) == [tmp_path]
    assert len(calls) == 1 and not archive.exists()                     # no second request; leftover archive removed
    assert F.kaggle_archive_log("owner/slug/2", tmp_path)["sha256"] == sha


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


def test_tcia_allowlist_narrows_but_never_adds(tmp_path):
    manifest = "ListOfSeriesToDownload=\n1.1\n2.2\n3.3\n"
    series = [{"SeriesInstanceUID": u, "PatientID": f"P{i}", "Modality": "MR"} for i, u in enumerate(["1.1", "2.2", "3.3", "4.4"])]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("1-1.dcm", b"DICM")
    calls = []

    def curl(url, out):
        calls.append(url)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(manifest.encode() if url.endswith(".tcia") else buf.getvalue())
    got = F.tcia_fetch("https://www.cancerimagingarchive.net/x/Duke.tcia", tmp_path, "Duke-Breast-Cancer-MRI",
                       get=lambda u: json.dumps(series).encode(), curl=curl, allow_uids={"2.2", "4.4"})
    assert [p.name for p in got] == ["2.2"]                     # 4.4 is allowlisted but not in the manifest
    assert not any(u in c for c in calls for u in ("1.1", "3.3", "4.4"))


def test_duke_series_rules():
    from data_engine.fetch_lists.duke_breast_mri_series import build
    rows = [{"PatientID": "A", "SeriesInstanceUID": "a1", "SeriesDescription": "ax dyn pre", "FileSize": "10"},
            {"PatientID": "A", "SeriesInstanceUID": "a2", "SeriesDescription": "ax dyn 1st pass", "FileSize": "10"},
            {"PatientID": "A", "SeriesInstanceUID": "a3", "SeriesDescription": "ax dyn 2nd pass", "FileSize": "10"},
            {"PatientID": "A", "SeriesInstanceUID": "a4", "SeriesDescription": "ax t1", "FileSize": "10"},
            {"PatientID": "B", "SeriesInstanceUID": "b1", "SeriesDescription": "ax 3d dyn", "FileSize": "10"},
            {"PatientID": "B", "SeriesInstanceUID": "b2", "SeriesDescription": "Ph1/ax 3d dyn", "FileSize": "10"},
            {"PatientID": "B", "SeriesInstanceUID": "b3", "SeriesDescription": "Ph2/ax 3d dyn", "FileSize": "10"},
            {"PatientID": "C", "SeriesInstanceUID": "c1", "SeriesDescription": "ax dyn", "FileSize": "10"},
            {"PatientID": "C", "SeriesInstanceUID": "c2", "SeriesDescription": "ax dyn", "FileSize": "10"}]
    res = build(rows)
    assert {(s["patient"], s["role"], s["uid"]) for s in res["series"]} == {
        ("A", "pre", "a1"), ("A", "post_1", "a2"), ("B", "pre", "b1"), ("B", "post_1", "b2")}
    assert [u["patient"] for u in res["unmatched"]] == ["C"] and res["patients_kept"] == 2


def test_remote_zip_member_reads_one_member(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("ds/meta.csv", "image_id;split\ns0001;test\n")
        z.writestr("ds/s0001/ct.nii.gz", b"\0" * 5000)
    blob = buf.getvalue()
    reads = []

    def fetch(a, b):
        reads.append((a, b))
        return blob[a:b + 1]
    out = F.remote_zip_member("https://zenodo.org/x.zip", len(blob), "meta.csv", tmp_path / "meta.csv", fetch=fetch)
    assert out.read_text() == "image_id;split\ns0001;test\n"
    assert sum(b - a + 1 for a, b in reads) < len(blob)              # never the whole archive


def _gdrive_listing(dest, folder, names):
    from types import SimpleNamespace
    return [SimpleNamespace(id=f"id{i:03d}", path=n, local_path=str(dest / folder / n)) for i, n in enumerate(names)]


def test_gdrive_exclude_lists_folder_and_never_requests_excluded_files(tmp_path):
    import pytest
    names = ["TCGA-A1-A0SK-DX1_xmin1_ymin2_MPP-0.2500.png", "TCGA-OL-A5D6-DX1_xmin3_ymin4_MPP-0.2500.png",
             "TCGA-A2-A04P-DX1_xmin5_ymin6_MPP-0.2500.png", "sub/TCGA-E2-A14N-DX1_xmin7_ymin8_MPP-0.2500.png"]
    exclude = ["TCGA-OL-*", "TCGA-E2-*", "TCGA-A2-A04P-*"]          # site globs + one patient glob (bcss style)
    requested = []

    def fetch_file(fid, out):
        requested.append(fid)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"png")
    lister = lambda ref, dest: _gdrive_listing(dest, "masks", names)                # noqa: E731
    url = "https://drive.google.com/drive/folders/abc"
    got = F.gdrive_fetch(url, tmp_path, exclude=exclude, lister=lister, fetch_file=fetch_file)
    assert requested == ["id000"]                              # the test-site file in a subfolder is matched by name too
    assert [p.relative_to(tmp_path).as_posix() for p in got] == ["masks/" + names[0]]
    assert sorted(p.name for p in tmp_path.rglob("*.png")) == [names[0]]
    F.gdrive_fetch(url, tmp_path, exclude=exclude, lister=lister, fetch_file=fetch_file)
    assert requested == ["id000"]                              # resume: a file on disk is not requested again
    (tmp_path / "masks" / names[1]).write_bytes(b"png")        # e.g. left over from a whole-folder fetch
    with pytest.raises(F.FetchError, match="excluded file on disk"):
        F.gdrive_fetch(url, tmp_path, exclude=exclude, lister=lister, fetch_file=fetch_file)
    with pytest.raises(F.FetchError, match="outside"):
        F.gdrive_fetch(url, tmp_path, exclude=exclude, fetch_file=fetch_file,
                       lister=lambda ref, dest: _gdrive_listing(dest, "..", ["x.png"]))


def test_gdrive_exclude_reports_failures_after_trying_every_file(tmp_path):
    import pytest
    names = ["a.png", "b.png", "c.png"]

    def fetch_file(fid, out):
        if fid == "id001":
            raise RuntimeError("quota")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"png")
    with pytest.raises(F.FetchError, match="1 file"):
        F.gdrive_fetch("https://drive.google.com/drive/folders/abc", tmp_path, exclude=["zzz*"],
                       lister=lambda ref, dest: _gdrive_listing(dest, "rgb", names), fetch_file=fetch_file)
    assert sorted(p.name for p in (tmp_path / "rgb").iterdir()) == ["a.png", "c.png"]


def test_run_fetcher_passes_gdrive_exclude_from_config(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(F, "load_config", lambda: {"grp": {"gdrive": {"exclude": ["TCGA-OL-*"]}}})
    monkeypatch.setattr(F, "gdrive_fetch", lambda ref, dest, exclude=None: seen.update(ref=ref, exclude=exclude) or [])
    F.run_fetcher("gdrive", "folderid", "grp", tmp_path, 0.1)
    assert seen == {"ref": "https://drive.google.com/drive/folders/folderid", "exclude": ["TCGA-OL-*"]}


def test_aspera_fetch_selects_groups_by_directory_and_resumes(tmp_path):
    import json as _json

    import pytest

    from data_engine.fetchers import FetchError, aspera_fetch
    tree = {"/": [{"path": "/a.sums", "type": "file", "size": 10}, {"path": "/P", "type": "directory"}],
            "/P": [{"path": "/P/s1", "type": "directory"}, {"path": "/P/s2", "type": "directory"}],
            "/P/s1": [{"path": "/P/s1/t1.nii.gz", "type": "file", "size": 5}, {"path": "/P/s1/dwi.nii.gz", "type": "file", "size": 9}],
            "/P/s2": [{"path": "/P/s2/t1.nii.gz", "type": "file", "size": 5}]}
    calls = []

    def run(args, timeout=0):
        calls.append(args)
        if args[2] == "browse":
            return _json.dumps(tree[args[3]])
        to = [a for a in args if a.startswith("--to-folder=")][0].split("=", 1)[1]
        for path in args[3:]:
            if not path.startswith("--"):
                (tmp_path / "out" / to.split("/out/", 1)[1] / path.rsplit("/", 1)[1]).write_bytes(b"x")
        return "[]"
    link = "https://faspex.cancerimagingarchive.net/aspera/faspex/public/package?context=abc"
    got = aspera_fetch(link, tmp_path / "out", include=["/P/*"], exclude=["*/dwi.nii.gz"], run=run)
    assert sorted(p.relative_to(tmp_path / "out").as_posix() for p in got) == ["P/s1/t1.nii.gz", "P/s2/t1.nii.gz"]
    receives = [c for c in calls if c[2] == "receive"]
    assert len(receives) == 2 and all("/P/s1/dwi.nii.gz" not in c for c in receives)
    calls.clear()
    aspera_fetch(link, tmp_path / "out", include=["/P/*"], exclude=["*/dwi.nii.gz"], run=run)
    assert not [c for c in calls if c[2] == "receive"]                       # .aspera_done markers: no re-fetch
    with pytest.raises(FetchError):
        aspera_fetch("https://example.org/aspera/faspex/public/package?context=abc", tmp_path / "o2", run=run)
    with pytest.raises(FetchError):
        aspera_fetch(link, tmp_path / "o3", include=["/P/*"], max_bytes=4, run=run)


def test_aspera_fetch_receive_dirs_whole_folders(tmp_path):
    import json as _json
    from pathlib import Path

    import pytest

    from data_engine.fetchers import FetchError, aspera_fetch
    listing = {"/Pkg/data": [{"path": "/Pkg/data/ABE", "type": "directory"}, {"path": "/Pkg/data/BAS", "type": "directory"},
                             {"path": "/Pkg/data/notes.txt", "type": "file", "size": 3}]}
    calls = []

    def run(args, timeout=0):
        calls.append(args)
        if args[2] == "browse":
            return _json.dumps(listing[args[3]])
        to = Path([a for a in args if a.startswith("--to-folder=")][0].split("=", 1)[1])
        (to / args[3].rsplit("/", 1)[1]).mkdir(parents=True, exist_ok=True)
        (to / args[3].rsplit("/", 1)[1] / "x_00001.jpg").write_bytes(b"j")
        return "[]"
    link = "https://faspex.cancerimagingarchive.net/aspera/faspex/public/package?context=abc"
    got = aspera_fetch(link, tmp_path / "out", receive_dirs=["/Pkg/data/*"], exclude=["*/BAS"], run=run)
    assert [p.relative_to(tmp_path / "out").as_posix() for p in got] == ["Pkg/data/ABE/x_00001.jpg"]
    assert [c[3] for c in calls if c[2] == "receive"] == ["/Pkg/data/ABE"]
    calls.clear()
    aspera_fetch(link, tmp_path / "out", receive_dirs=["/Pkg/data/*"], exclude=["*/BAS"], run=run)
    assert not [c for c in calls if c[2] == "receive"]
    with pytest.raises(FetchError):
        aspera_fetch(link, tmp_path / "out", receive_dirs=["/Pkg/*/x"], run=run)
