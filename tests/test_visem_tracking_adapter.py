"""VISEM-Tracking (visem_tracking): the training-only member list (no validation member can be listed), the hf range route
(download._hf_range_members over fetchers.hf_file_source and remote_zip_members: only listed members are transferred, size
and sha256 are checked first, a listed excluded member stops everything, the done marker is keyed to the member list),
fetchers.hf_file_source against a fake opener and fake storage (the 302 and its X-Linked-Etag / X-Linked-Size /
X-Repo-Commit headers, the commit pin, the re-resolve of an expired signed URL), the adapter on a synthetic fetch (YOLO
boxes, detection_ok, video groups, the guards decided before anything is read), the registry entry and fetch_config, and
the real fetched frames when they are on disk."""
import copy
import email.message
import hashlib
import io
import json
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

from data_engine import download as DL
from data_engine import fetchers as F
from data_engine.adapters.core import AdapterError, Context, iter_dataset, raw_available
from data_engine.fetch_lists import visem_tracking_members as VM
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "visem_tracking.yaml").read_text())
TRAIN = ENTRY["adapter_args"]["train_videos"]
RAW = Path("/home/prachh/work/mmbu/raw/visem_tracking")
R = "VISEM_Tracking_Train_v4/Train"


def _names(frames=range(0, 151), videos=None, extra=()) -> list[str]:
    out = []
    for v in videos or TRAIN + list(VM.VAL):
        d = f"{R}/{v}"
        out += [f"{d}/{v}.mp4", f"{d}/{v}.txt"]
        for n in frames:
            out += [f"{d}/images/{v}_frame_{n}.jpg", f"{d}/labels/{v}_frame_{n}.txt",
                    f"{d}/labels_ftid/{v}_frame_{n}_with_ftid.txt"]
    out += [f"{VM.CLIP_DIRS[0]}1_0_30.mp4", f"{VM.CLIP_DIRS[1]}52_30_60.mp4", f"{VM.CLIP_DIRS[1]}11_30_60.mp4"]
    return out + sorted(VM.ROOT_FILES) + list(extra)


# ---- member list ----------------------------------------------------------------------------------------------------
def test_classify_keeps_only_training_frames_on_the_grid():
    keep, reason, counts = VM.classify(_names(), TRAIN, 50)
    assert len(keep) == 16 * 4 * 2 and counts["kept_frames"] == 64                  # frames 0, 50, 100, 150
    assert all(VM.TRAIN_MEMBER.match(n) and int(VM.TRAIN_MEMBER.match(n)["v"]) in TRAIN for n in keep)
    assert f"{R}/11/images/11_frame_150.jpg" in keep and f"{R}/11/labels/11_frame_150.txt" in keep
    assert f"{R}/11/images/11_frame_52.jpg" not in keep                             # off the grid, despite '52'
    for v in VM.VAL:
        assert not [n for n in keep if f"/{v}/" in n]
        assert reason[f"{R}/{v}/images/{v}_frame_0.jpg"].startswith("skip:official validation")
    assert reason[f"{VM.CLIP_DIRS[1]}52_30_60.mp4"].startswith("skip:unlabelled clip of an official validation")
    assert reason["sperm_counts_per_frame.csv"].startswith("skip:per-frame counts")
    assert counts["skip:tracking-id copy of the labels"] == 16 * 151 and len(reason) == len(_names())


def test_classify_needs_both_files_and_rejects_drift():
    names = [n for n in _names(frames=range(0, 101)) if n != f"{R}/12/labels/12_frame_50.txt"]
    keep, reason, _ = VM.classify(names, TRAIN, 50)
    assert f"{R}/12/images/12_frame_50.jpg" not in keep
    assert reason[f"{R}/12/images/12_frame_50.jpg"] == "skip:frame without a label file"
    for bad in (_names(extra=["notes/readme.md"]), _names(extra=[f"{R}/99/images/99_frame_0.jpg"]),
                _names(extra=[f"{R}/11/images/12_frame_0.jpg"]), _names(extra=[f"{VM.CLIP_DIRS[0]}clip.mp4"])):
        with pytest.raises(ValueError):
            VM.classify(bad, TRAIN, 50)
    with pytest.raises(ValueError):
        VM.classify(_names(), TRAIN + [52], 50)                                     # a validation id as training


def test_every_validation_member_is_excluded_and_no_kept_member_is():
    excl = VM.config_exclude()
    keep, reason, _ = VM.classify(_names(frames=list(range(0, 60)) + [520, 540, 600, 820, 1052]), TRAIN, 50)
    assert not [n for n in keep if VM.excluded(n, excl)]
    val = [n for n, r in reason.items() if "validation" in r]
    assert val and all(VM.excluded(n, excl) for n in val)
    assert all(DL._excluded(n, excl) for n in val) and not any(DL._excluded(n, excl) for n in keep)


def test_committed_member_list_and_fetch_config():
    data = json.loads(VM.OUT.read_text())
    members = data["members"]
    assert data["n_members"] == len(members) == 950 and data["counts"]["kept_frames"] == 475
    assert hashlib.sha256("\n".join(members).encode()).hexdigest() == data["sha256_of_names"]
    excl = VM.config_exclude()
    for n in members:
        m = VM.TRAIN_MEMBER.match(n)
        assert m and m["kind"] in ("images", "labels") and int(m["v"]) in TRAIN and int(m["n"]) % 50 == 0, n
        assert not VM.excluded(n, excl), n
    frames = Counter(int(VM.TRAIN_MEMBER.match(n)["v"]) for n in members if "/images/" in n)
    assert frames == {**{v: 30 for v in TRAIN}, 23: 26, 35: 29}
    ref = next(r for r in ENTRY["source"]["download"] if r["method"] == "hf")
    assert data["archive_bytes"] == ref["bytes"] and data["archive_sha256"] == ref["sha256"]
    cfg = F.load_config()["visem_tracking"]
    assert cfg["hf"]["range_members"] is True and cfg["hf"]["range_file"] == ref["filename"]
    assert cfg["hf"]["include_from"] == "fetch_lists/visem_tracking_members.json" and "allow_from" not in cfg["hf"]


# ---- the hf range route ---------------------------------------------------------------------------------------------
def _zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    return buf.getvalue()


ZM = {f"{R}/11/images/11_frame_0.jpg": b"jpeg-11-0", f"{R}/11/labels/11_frame_0.txt": b"0 0.5 0.5 0.1 0.1\n",
      f"{R}/52/images/52_frame_0.jpg": b"VALIDATION", "sperm_counts_per_frame.csv": b"VALIDATION ROWS"}


def _hf_entry(blob: bytes, filename: str = "VISEM_tracking.zip") -> tuple[dict, dict]:
    from data_engine.registry.ledger import row_for
    from tests.test_registry import GOOD
    e = copy.deepcopy(GOOD)
    e["source"]["download"] = [{"method": "hf", "ref": "Example-Org/example-set", "revision": "a" * 40,
                                "filename": filename, "bytes": len(blob), "size_gb": 0.001,
                                "sha256": hashlib.sha256(blob).hexdigest()}]
    r = row_for(e)
    r.update(status="approved", approved_by="human", approved_date="2026-11-27")
    return e, r


def _patch(monkeypatch, tmp_path, blob: bytes, listed, sha=None, size=None, exclude=("*/52/*",)):
    lst = tmp_path / "members.json"
    lst.write_text(json.dumps({"members": list(listed)}))
    hcfg = {"range_members": True, "range_file": "VISEM_tracking.zip", "include_from": str(lst), "range_workers": 1}
    monkeypatch.setattr(F, "load_config", lambda: {"example_endoscopy": {"hf": hcfg, "extract": {"exclude": list(exclude)}}})
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    requested = []

    def source(repo, filename, revision):
        assert (repo, filename, revision) == ("Example-Org/example-set", "VISEM_tracking.zip", "a" * 40)

        def fetch(start, end):
            requested.append((start, end))
            return blob[start:end + 1]
        return fetch, size or len(blob), {"url": "https://huggingface.co/datasets/x/resolve/a/VISEM_tracking.zip",
                                          "sha256": sha or hashlib.sha256(blob).hexdigest(), "commit": "a" * 40}
    monkeypatch.setattr(F, "hf_file_source", source)
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: pytest.fail("never a snapshot"))
    return requested


def test_hf_range_route_fetches_only_listed_members(tmp_path, monkeypatch):
    blob = _zip(ZM)
    keep = [n for n in ZM if "/11/" in n]
    requested = _patch(monkeypatch, tmp_path, blob, keep)
    e, r = _hf_entry(blob)
    log = DL.download_dataset(e["id"], tmp_path / "raw", {e["id"]: r}, {e["id"]: e})
    dest = tmp_path / "raw" / e["id"]
    assert not log["flags"] and log["files"][0]["fetched"] == 2 and log["files"][0]["method"] == "hf_range_members"
    for n in keep:
        assert (dest / n).read_bytes() == ZM[n]
    assert not (dest / f"{R}/52").exists() and not (dest / "sperm_counts_per_frame.csv").exists()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:                       # no byte of the unlisted members was requested
        info = {i.filename: i for i in z.infolist()}
    for n in ("sperm_counts_per_frame.csv", f"{R}/52/images/52_frame_0.jpg"):
        lo = info[n].header_offset + 30 + len(n)
        hi = lo + info[n].compress_size - 1
        assert not any(s <= hi and e_ >= lo for s, e_ in requested), n
    assert (dest / "_downloads" / "VISEM_tracking.zip.done").is_file() and not (dest / "_downloads" / "VISEM_tracking.zip").exists()


def test_hf_range_route_checks_size_sha_and_exclude(tmp_path, monkeypatch):
    blob = _zip(ZM)
    e, r = _hf_entry(blob)
    _patch(monkeypatch, tmp_path, blob, [n for n in ZM if "/11/" in n], sha="0" * 64)
    log = DL.download_dataset(e["id"], tmp_path / "raw", {e["id"]: r}, {e["id"]: e})
    assert log["flags"] and "nothing fetched" in log["flags"][0] and not log["files"]
    assert not (tmp_path / "raw" / e["id"] / R).exists()
    requested = _patch(monkeypatch, tmp_path, blob, list(ZM))          # a validation member on the list
    with pytest.raises(ComplianceError, match="extract.exclude"):
        DL.download_dataset(e["id"], tmp_path / "raw", {e["id"]: r}, {e["id"]: e})
    assert not requested and not (tmp_path / "raw" / e["id"] / R).exists()     # refused before any byte was read


def test_hf_range_route_defers_without_member_list(tmp_path, monkeypatch):
    blob = _zip(ZM)
    e, r = _hf_entry(blob)
    _patch(monkeypatch, tmp_path, blob, [])
    (tmp_path / "members.json").unlink()
    log = DL.download_dataset(e["id"], tmp_path / "raw", {e["id"]: r}, {e["id"]: e})
    assert log["deferred"] and "not built yet" in log["deferred"][0] and not log["files"]


ZM2 = {**ZM, f"{R}/11/images/11_frame_50.jpg": b"jpeg-11-50", f"{R}/11/labels/11_frame_50.txt": b"0 0.4 0.4 0.1 0.1\n"}
FIRST = [f"{R}/11/images/11_frame_0.jpg", f"{R}/11/labels/11_frame_0.txt"]
SECOND = FIRST + [f"{R}/11/images/11_frame_50.jpg", f"{R}/11/labels/11_frame_50.txt"]


def _no_source(*a, **k):
    pytest.fail("the HF file was contacted although the done marker covers the member list")


def _member_spans(blob: bytes) -> dict[str, tuple[int, int]]:
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        return {i.filename: (i.header_offset + 30 + len(i.filename), i.header_offset + 30 + len(i.filename)
                             + i.compress_size - 1) for i in z.infolist()}


def test_hf_range_done_marker_is_keyed_to_the_member_list(tmp_path, monkeypatch):
    blob = _zip(ZM2)
    e, r = _hf_entry(blob)
    dest = tmp_path / "raw" / e["id"]
    done = dest / "_downloads" / "VISEM_tracking.zip.done"
    run = lambda: DL.download_dataset(e["id"], tmp_path / "raw", {e["id"]: r}, {e["id"]: e})     # noqa: E731
    _patch(monkeypatch, tmp_path, blob, FIRST)
    log = run()
    marker = json.loads(done.read_text())
    assert not log["flags"] and marker["names_sha256"] == DL.names_sha256(FIRST)
    assert marker["names_sha256"] == hashlib.sha256("\n".join(sorted(FIRST)).encode()).hexdigest()   # = sha256_of_names
    monkeypatch.setattr(F, "hf_file_source", _no_source)
    log = run()                                                        # same list: the marker ends the run, no request
    assert not log["flags"] and log["files"] == [marker]
    requested = _patch(monkeypatch, tmp_path, blob, SECOND)            # e.g. another frame_step: the list changed
    log = run()
    assert len(log["flags"]) == 1 and "changed since VISEM_tracking.zip.done" in log["flags"][0]
    assert DL.names_sha256(FIRST) in log["flags"][0] and "0 member(s) fetched earlier" in log["flags"][0]
    assert log["files"][0]["fetched"] == 2 and log["files"][0]["already"] == 2
    assert all((dest / n).read_bytes() == ZM2[n] for n in SECOND)
    spans = _member_spans(blob)
    for n in FIRST + [f"{R}/52/images/52_frame_0.jpg"]:               # fetched before / never listed: not requested
        lo, hi = spans[n]
        assert not any(s <= hi and e_ >= lo for s, e_ in requested), n
    assert json.loads(done.read_text())["names_sha256"] == DL.names_sha256(SECOND)
    monkeypatch.setattr(F, "hf_file_source", _no_source)
    assert not run()["flags"]                                          # the new marker covers the new list
    _patch(monkeypatch, tmp_path, blob, FIRST)                         # a shorter list: flagged, nothing deleted
    log = run()
    assert "2 member(s) fetched earlier are no longer listed" in log["flags"][0] and (dest / SECOND[-1]).exists()


def test_hf_range_marker_without_key_falls_back_to_the_fetched_members(tmp_path, monkeypatch):
    blob = _zip(ZM2)
    e, r = _hf_entry(blob)
    done = tmp_path / "raw" / e["id"] / "_downloads" / "VISEM_tracking.zip.done"
    run = lambda: DL.download_dataset(e["id"], tmp_path / "raw", {e["id"]: r}, {e["id"]: e})     # noqa: E731
    _patch(monkeypatch, tmp_path, blob, FIRST)
    run()
    legacy = {k: v for k, v in json.loads(done.read_text()).items() if k != "names_sha256"}
    done.write_text(json.dumps(legacy))                                # as the 2026-11-27 VISEM run wrote it
    monkeypatch.setattr(F, "hf_file_source", _no_source)
    log = run()                                                        # the members fetched under it equal the list
    assert not log["flags"] and log["files"] == [legacy]
    _patch(monkeypatch, tmp_path, blob, SECOND)
    log = run()
    assert f"sha256 of names {DL.names_sha256(FIRST)}" in log["flags"][0] and log["files"][0]["fetched"] == 2


def test_hf_range_list_with_a_wrong_sha256_of_names_is_refused(tmp_path, monkeypatch):
    blob = _zip(ZM)
    e, r = _hf_entry(blob)
    requested = _patch(monkeypatch, tmp_path, blob, FIRST)
    lst = tmp_path / "members.json"
    lst.write_text(json.dumps({"members": FIRST, "sha256_of_names": DL.names_sha256(FIRST[:1])}))   # edited by hand
    with pytest.raises(ValueError, match="sha256_of_names"):
        DL.download_dataset(e["id"], tmp_path / "raw", {e["id"]: r}, {e["id"]: e})
    assert not requested and not (tmp_path / "raw" / e["id"] / R).exists()
    lst.write_text(json.dumps({"members": FIRST, "sha256_of_names": DL.names_sha256(FIRST)}))
    log = DL.download_dataset(e["id"], tmp_path / "raw", {e["id"]: r}, {e["id"]: e})
    assert not log["flags"] and log["files"][0]["fetched"] == 2
    data = json.loads(VM.OUT.read_text())                              # the committed list carries the matching key
    assert data["sha256_of_names"] == DL.names_sha256(data["members"])


# ---- fetchers.hf_file_source: the resolve redirect, the commit pin and the re-resolve (fake opener, no network) --------
REV = "b" * 40
SHA = "ab" * 32
SIGNED = ("https://cas-bridge.xethub.hf.co/xet-bridge-us/f/VISEM_tracking.zip?X-Amz-Signature=1",
          "https://cas-bridge.xethub.hf.co/xet-bridge-us/f/VISEM_tracking.zip?X-Amz-Signature=2")
BLOB = bytes(range(256)) * 8


def _http_error(url: str, code: int, **headers) -> urllib.error.HTTPError:
    h = email.message.Message()
    for k, v in headers.items():
        h[k.replace("_", "-")] = v
    return urllib.error.HTTPError(url, code, "x", h, None)


def _redirect(location: str, commit: str = REV, sha: str = SHA, size: int = len(BLOB)) -> urllib.error.HTTPError:
    return _http_error("https://huggingface.co/resolve", 302, Location=location, X_Linked_Etag=f'"{sha}"',
                       X_Linked_Size=str(size), X_Repo_Commit=commit)


class _FakeOpener:
    """Stands in for the no-redirect opener of the resolve HEAD request: each open() answers with the next item."""

    def __init__(self, *answers):
        self.answers, self.requests = list(answers), []

    def open(self, req, timeout=None):
        self.requests.append(req)
        a = self.answers.pop(0)
        if isinstance(a, BaseException):
            raise a
        return a


class _Resp:
    def __init__(self, url: str, data: bytes, status: int = 206):
        self.url, self.data, self.status = url, data, status

    def geturl(self):
        return self.url

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _storage(monkeypatch, fail=None) -> list:
    """Fake signed storage for fetchers._pinned_range (urllib.request.urlopen): fail = (url, code) answers that HTTP code
    for that URL; any other URL serves BLOB's requested byte range with HTTP 206. Returns the (url, start, end) calls."""
    calls = []

    def urlopen(req, timeout=None):
        url = req.full_url
        lo, hi = (int(v) for v in req.get_header("Range").split("=")[1].split("-"))
        calls.append((url, lo, hi))
        if fail and url == fail[0]:
            raise _http_error(url, fail[1])
        return _Resp(url, BLOB[lo:hi + 1])
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(F, "_range_total", lambda url: pytest.fail("the size comes from X-Linked-Size"))
    return calls


def test_hf_file_source_follows_the_302_and_reads_its_headers(monkeypatch):
    calls = _storage(monkeypatch)
    op = _FakeOpener(_redirect(SIGNED[0]))
    fetch, size, meta = F.hf_file_source("Example-Org/example-set", "VISEM_tracking.zip", REV, opener=op)
    url = f"https://huggingface.co/datasets/Example-Org/example-set/resolve/{REV}/VISEM_tracking.zip"
    assert size == len(BLOB) and meta == {"url": url, "sha256": SHA, "commit": REV, "size": len(BLOB)}
    (req,) = op.requests
    assert req.get_method() == "HEAD" and req.full_url == url and req.get_header("User-agent") == "mmbu-data-engine"
    assert not req.has_header("Authorization")                        # public, ungated repositories only: no token
    assert fetch(10, 19) == BLOB[10:20] and calls == [(SIGNED[0], 10, 19)]      # range reads go to the signed URL


def test_hf_file_source_refuses_another_commit_and_foreign_redirects(monkeypatch):
    _storage(monkeypatch)
    src = lambda answer: F.hf_file_source("Example-Org/example-set", "x.zip", REV, opener=_FakeOpener(answer))   # noqa: E731
    with pytest.raises(F.FetchError, match=f"resolved commit {'c' * 40}, pinned {REV}"):
        src(_redirect(SIGNED[0], commit="c" * 40))
    for loc in ("https://example.org/x.zip", "http://cas-bridge.xethub.hf.co/x.zip", "https://huggingface.co/x.zip"):
        with pytest.raises(F.FetchError, match="outside HF storage"):
            src(_redirect(loc))
    with pytest.raises(F.FetchError, match="expected a redirect"):
        src(_Resp("https://huggingface.co", b"", 200))
    with pytest.raises(F.FetchError, match="HTTP 401"):                # a gated or private repository: no redirect
        src(_http_error("https://huggingface.co/resolve", 401))


@pytest.mark.parametrize("code", [400, 401, 403])
def test_hf_file_source_resolves_again_when_the_signed_url_expires(monkeypatch, code):
    calls = _storage(monkeypatch, fail=(SIGNED[0], code))
    op = _FakeOpener(_redirect(SIGNED[0]), _redirect(SIGNED[1]))
    fetch, size, meta = F.hf_file_source("Example-Org/example-set", "VISEM_tracking.zip", REV, opener=op)
    assert fetch(0, 15) == BLOB[:16]                                  # expired -> HEAD again -> the new signed URL
    assert len(op.requests) == 2 and [c[0] for c in calls] == [SIGNED[0], SIGNED[1]]
    assert fetch(16, 31) == BLOB[16:32] and len(op.requests) == 2 and calls[-1] == (SIGNED[1], 16, 31)


def test_hf_file_source_re_resolve_keeps_the_pin_and_other_errors_raise(monkeypatch):
    _storage(monkeypatch, fail=(SIGNED[0], 403))
    op = _FakeOpener(_redirect(SIGNED[0]), _redirect(SIGNED[1], commit="c" * 40))
    fetch, _, _ = F.hf_file_source("Example-Org/example-set", "VISEM_tracking.zip", REV, opener=op)
    with pytest.raises(F.FetchError, match="resolved commit"):        # the repository moved meanwhile: refused
        fetch(0, 15)
    calls = _storage(monkeypatch, fail=(SIGNED[0], 404))
    op = _FakeOpener(_redirect(SIGNED[0]), _redirect(SIGNED[1]))
    fetch, _, _ = F.hf_file_source("Example-Org/example-set", "VISEM_tracking.zip", REV, opener=op)
    with pytest.raises(F.FetchError, match="HTTP 404"):               # not an expiry: no second resolve
        fetch(0, 15)
    assert len(op.requests) == 1 and len(calls) == 1


def test_hf_storage_hosts():
    assert F.hf_storage_ok("us.aws.cdn.hf.co") and F.hf_storage_ok("cas-bridge.xethub.hf.co")
    assert F.hf_storage_ok("cdn-lfs-us-1.huggingface.co")
    assert not F.hf_storage_ok("huggingface.co") and not F.hf_storage_ok("hf.co.evil.example")
    assert not F.hf_storage_ok("example.org")
    with pytest.raises(F.FetchError):
        F.hf_file_source("not a repo", "x.zip", "a" * 40)
    with pytest.raises(F.FetchError):
        F.hf_file_source("owner/name", "x.zip", "main")                # a pinned 40-hex revision only


# ---- adapter --------------------------------------------------------------------------------------------------------
def make_raw(tmp_path: Path, videos=(11, 12, 29), frames=(0, 50, 100)) -> Path:
    raw = tmp_path / "raw" / "visem_tracking"
    for v in videos:
        d = raw / R / str(v)
        (d / "images").mkdir(parents=True)
        (d / "labels").mkdir()
        for n in frames:
            Image.new("RGB", (640, 480), (90, 90, 90)).save(d / "images" / f"{v}_frame_{n}.jpg")
            lines = ["0 0.5 0.5 0.05 0.05"] * (12 if (v, n) == (11, 0) else 3)
            if (v, n) == (12, 50):
                lines += ["1 0.25 0.25 0.1 0.08", "2 0.75 0.75 0.02 0.03"]
            (d / "labels" / f"{v}_frame_{n}.txt").write_text("\n".join(lines) + "\n")
    (raw / "_downloads").mkdir()
    (raw / "_downloads" / "VISEM_tracking.zip.members.txt").write_text("review\n")
    return raw


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or copy.deepcopy(ENTRY), raw, raw.parent / "work", st, source="raw"))
    return {(r["video"], r["frame"]): r for r in recs}, st


def test_records_boxes_detection_and_groups(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert len(by) == 9 and {r["official_split"] for r in by.values()} == {"train"}
    r = by[(12, 50)]
    assert r["box_labels"] == ["0", "0", "0", "1", "2"] and r["labels"] == ["0", "1", "2"] and r["size"] == [640, 480]
    assert r["boxes"][0] == pytest.approx([304.0, 228.0, 32.0, 24.0])
    assert r["boxes"][3] == pytest.approx([128.0, 100.8, 64.0, 38.4])
    assert r["relpath"] == f"{R}/12/images/12_frame_50.jpg" and r["group"] == "12" and r["detection_ok"] is True
    assert by[(11, 0)]["detection_ok"] is False and by[(11, 50)]["detection_ok"] is True     # 12 vs 3 sperm, nothing rarer
    assert st["videos_holdout"] == 1 and st["videos_train"] == 2                              # 29 hashes to holdout
    assert {r["split"] for r in by.values() if r["video"] == 29} == {"holdout"}


def test_holdout_must_not_be_empty(tmp_path):
    raw = make_raw(tmp_path, videos=(11, 12))
    with pytest.raises(AdapterError, match="holdout_frac"):
        _run(raw)


@pytest.mark.parametrize("damage", ["val_folder", "val_file", "csv", "off_grid", "no_label", "class", "fields", "extra_dir"])
def test_guards_raise(tmp_path, damage):
    raw = make_raw(tmp_path)
    d = raw / R / "11"
    if damage == "val_folder":
        (raw / R / "52" / "images").mkdir(parents=True)
    elif damage == "val_file":
        (d / "images" / "52_frame_0.jpg").write_bytes(b"")
    elif damage == "csv":
        (raw / "sperm_counts_per_frame.csv").write_text("x")
    elif damage == "off_grid":
        (d / "images" / "11_frame_7.jpg").write_bytes(b"")
    elif damage == "no_label":
        (d / "labels" / "11_frame_100.txt").unlink()
    elif damage == "class":
        (d / "labels" / "11_frame_50.txt").write_text("3 0.5 0.5 0.1 0.1\n")
    elif damage == "fields":
        (d / "labels" / "11_frame_50.txt").write_text("0 0.5 0.5 0.1\n")
    else:
        (d / "labels_ftid").mkdir()
    with pytest.raises(AdapterError):
        _run(raw)


def test_no_usable_split_reads_nothing(tmp_path):
    e = copy.deepcopy(ENTRY)
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)
    assert not by and st["skipped_split:train"] == 1


def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "visem_tracking"
    assert ENTRY["split"]["use"] == ["train"] and a["status"].startswith("WRITTEN") and "HOLDOUT_TBD" not in a["status"]
    assert a["frame_step"] == 50 and a["detection_k"] == 10 and a["label_values"] == {"0": "0", "1": "1", "2": "2"}
    assert {lab["native"] for lab in ENTRY["labels"]} == {"0", "1", "2"}
    ctx = Context(ENTRY, Path("/nonexistent"), Path("/nonexistent"), a)
    assert a["holdout_frac"] == 0.15                                   # audit fix 2026-11-28 (registry split.notes)
    assert {str(v) for v in TRAIN if ctx.assign(str(v)) == "holdout"} == {"29", "47"}
    default = Context(ENTRY, Path("/nonexistent"), Path("/nonexistent"), {k: v for k, v in a.items() if k != "holdout_frac"})
    assert {str(v) for v in TRAIN if default.assign(str(v)) == "holdout"} == {"29"}   # 0.08: one video, no class '2'


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / R).is_dir(), reason="VISEM-Tracking fetched frames not on disk")
def test_real_frames_counts():
    by, st = _run(RAW, ENTRY)
    assert len(by) == 475 and {v for v, _ in by} == set(TRAIN)
    assert Counter(lab for r in by.values() for lab in r["box_labels"]) == {"0": 10183, "1": 365, "2": 278}
    assert Counter(r["split"] for r in by.values()) == {"train": 415, "holdout": 60}
    assert {r["group"] for r in by.values() if r["split"] == "holdout"} == {"29", "47"}
    held = Counter(lab for r in by.values() if r["split"] == "holdout" for lab in r["box_labels"])
    assert held == {"0": 238, "1": 10, "2": 15}                        # every class has holdout boxes (MSV-ID)
    assert sum(r["detection_ok"] for r in by.values()) == 403
    assert sum(r["detection_ok"] for r in by.values() if r["split"] == "holdout") == 60
    excl = VM.config_exclude()
    assert not [p for p in RAW.rglob("*") if p.is_file() and VM.excluded(p.relative_to(RAW).as_posix(), excl)]
