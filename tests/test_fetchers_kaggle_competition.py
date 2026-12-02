"""Kaggle competition files (data_engine.fetchers.kaggle_competition_fetch and the download route): the listing is paged,
only the files that fetch_config <group>.kaggle.competition_files selects are requested, one by one, and a selection that
differs from `expect` or holds a test-named file stops everything before any file request. The token goes only to
www.kaggle.com (unredirected header); the signed storage URL is fetched without it. Files served wrapped in a one-member
zip (as Kaggle serves many APTOS 2019 PNGs; others come as is) are unwrapped and size-checked; a rerun requests nothing
but the listing. Each file's record (size, sha256) is on disk before the next file is requested, and a file whose record
a killed run never wrote is recorded from disk by the next run."""
import copy
import email.message
import hashlib
import io
import json
import urllib.error
import urllib.parse
import zipfile

import pytest

from data_engine import fetchers as F

COMP = "eye-comp-2019"
FILES = {"sample_submission.csv": b"id_code,diagnosis\n", "test.csv": b"id_code\nt1\n",
         "train.csv": b"id_code,diagnosis\na1,0\nb2,4\n", "test_images/t1.png": b"\x89PNG-test",
         "train_images/a1.png": b"\x89PNG-a1" * 10, "train_images/b2.png": b"\x89PNG-b2" * 20}
WRAPPED = {"train_images/a1.png", "train_images/b2.png", "test_images/t1.png"}      # served as <name>.zip
CFG = {"include": ["train.csv", "train_images/*.png"], "exclude": ["test*", "sample_submission.csv"],
       "expect": {"train.csv": 1, "train_images/*.png": 2}, "workers": 2}


class Resp(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _wrap(name: str, data: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(name.rsplit("/", 1)[-1], data)
    return buf.getvalue()


class FakeKaggle:
    """The API (listing pages of 2 files, a 302 per download) and the storage host, recording every request."""

    def __init__(self, files=FILES, wrapped=WRAPPED, host="storage.googleapis.com", body=None):
        self.files, self.wrapped, self.host, self.body = files, wrapped, host, body or {}
        self.api, self.storage = [], []

    def opener(self, req, timeout=0):
        self.api.append(req)
        u = urllib.parse.urlparse(req.full_url)
        assert u.hostname == "www.kaggle.com" and req.unredirected_hdrs.get("Authorization") == "Bearer KGAT_test"
        assert "Authorization" not in req.headers
        if "/competitions/data/list/" in u.path:
            q = urllib.parse.parse_qs(u.query)
            names, start = sorted(self.files), int((q.get("pageToken") or ["0"])[0])
            page = names[start:start + 2]
            nxt = str(start + 2) if start + 2 < len(names) else ""
            return Resp(json.dumps({"files": [{"name": n, "totalBytes": len(self.files[n])} for n in page],
                                    "nextPageToken": nxt}).encode())
        assert "/competitions/data/download/" in u.path and "/download-all/" not in u.path
        name = urllib.parse.unquote(u.path.split(f"/download/{COMP}/", 1)[1])
        assert "/" not in u.path.split(f"/download/{COMP}/", 1)[1]                     # '/' sent as %2F
        hdrs = email.message.Message()
        hdrs["Location"] = f"https://{self.host}/bucket/{COMP}/{name}{'.zip' if name in self.wrapped else ''}?Signature=x"
        raise urllib.error.HTTPError(req.full_url, 302, "Found", hdrs, None)

    def storage_opener(self, req, timeout=0):
        self.storage.append(req)
        assert "Authorization" not in req.headers and "Authorization" not in req.unredirected_hdrs
        path = urllib.parse.urlparse(req.full_url).path.split(f"/{COMP}/", 1)[1]
        name = path[:-4] if path.endswith(".zip") and path[:-4] in self.wrapped else path
        if name in self.body:
            return Resp(self.body[name])
        return Resp(_wrap(name, self.files[name]) if name in self.wrapped else self.files[name])


def _fetch(tmp_path, k, cfg=CFG):
    return F.kaggle_competition_fetch(COMP, tmp_path, cfg, token="KGAT_test", opener=k.opener,
                                      storage_opener=k.storage_opener, pause=lambda s: None)


def test_selected_files_only_wrapped_and_raw_and_resume(tmp_path):
    k = FakeKaggle()
    got = _fetch(tmp_path, k)
    root = tmp_path / COMP
    assert sorted(p.relative_to(root.resolve()).as_posix() for p in got) == ["train.csv", "train_images/a1.png",
                                                                            "train_images/b2.png"]
    for name in ("train.csv", "train_images/a1.png", "train_images/b2.png"):
        assert (root / name).read_bytes() == FILES[name]
    assert not (root / "test.csv").exists() and not (root / "test_images").exists()
    asked = [urllib.parse.unquote(r.full_url.rsplit("/", 1)[1]) for r in k.api if "/data/download/" in r.full_url]
    assert sorted(asked) == ["train.csv", "train_images/a1.png", "train_images/b2.png"]       # nothing else requested
    assert len([r for r in k.api if "/data/list/" in r.full_url]) == 3                        # 6 files, 2 per page
    state = json.loads((root / "_files.json").read_text())
    assert state["train_images/a1.png"]["wrapped"] and not state["train.csv"]["wrapped"]
    done = json.loads((root / "_complete.json").read_text())
    assert done["files"] == 3 and done["listed_files"] == 6 and done["bytes"] == sum(len(FILES[n]) for n in state)
    assert not list(root.rglob("*.part")) and not list(root.rglob("*.unwrap"))
    k2 = FakeKaggle()
    _fetch(tmp_path, k2)
    assert not k2.storage and not [r for r in k2.api if "/data/download/" in r.full_url]     # rerun: listing only


def test_expect_mismatch_and_test_names_stop_before_any_file_request(tmp_path):
    k = FakeKaggle()
    with pytest.raises(F.FetchError, match="expects 3"):
        _fetch(tmp_path, k, {**CFG, "expect": {"train.csv": 1, "train_images/*.png": 3}})
    with pytest.raises(F.FetchError, match="test-named"):
        _fetch(tmp_path, k, {**CFG, "include": ["*"], "exclude": ["sample_submission.csv"],
                             "expect": {"*.csv": 2, "*_images/*.png": 3}})
    with pytest.raises(F.FetchError, match="expect glob"):
        _fetch(tmp_path, k, {**CFG, "expect": {"train.csv": 1, "train_images/a1.png": 1}})
    with pytest.raises(F.FetchError, match="include globs and expect"):
        _fetch(tmp_path, k, {"include": ["train.csv"]})
    assert not k.storage and not [r for r in k.api if "/data/download/" in r.full_url]
    assert not (tmp_path / COMP / "train.csv").exists()


def test_storage_host_and_wrapper_checks(tmp_path):
    with pytest.raises(F.FetchError, match="failed"):
        _fetch(tmp_path / "a", FakeKaggle(host="evil.example.com"))
    assert not list((tmp_path / "a").rglob("*.png"))
    two = io.BytesIO()
    with zipfile.ZipFile(two, "w") as z:
        z.writestr("a1.png", FILES["train_images/a1.png"])
        z.writestr("extra.png", b"x")
    k = FakeKaggle(body={"train_images/a1.png": two.getvalue()})
    with pytest.raises(F.FetchError, match="1 file"):
        _fetch(tmp_path / "b", k)
    assert not (tmp_path / "b" / COMP / "train_images" / "a1.png").exists()
    assert (tmp_path / "b" / COMP / "train_images" / "b2.png").exists()                     # the others completed
    k = FakeKaggle(body={"train.csv": FILES["train.csv"] + b"c3,1\n"})                       # size differs from listing
    with pytest.raises(F.FetchError, match="1 file"):
        _fetch(tmp_path / "c", k)
    assert not (tmp_path / "c" / COMP / "train.csv").exists() and not list((tmp_path / "c").rglob("*.part"))


class RateLimited(FakeKaggle):
    """Answers 429 (Retry-After 145) to the first `n` API requests of a kind, then behaves."""

    def __init__(self, n_list=0, n_download=0, **kw):
        super().__init__(**kw)
        self.left = {"list": n_list, "download": n_download}

    def opener(self, req, timeout=0):
        kind = "list" if "/data/list/" in req.full_url else "download"
        if self.left[kind] > 0:
            self.left[kind] -= 1
            self.api.append(req)
            hdrs = email.message.Message()
            hdrs["Retry-After"] = "145"
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", hdrs, None)
        return super().opener(req, timeout)


def test_rate_limit_waits_as_told_and_slows_down(tmp_path):
    waits = []
    k = RateLimited(n_list=1, n_download=3)
    got = F.kaggle_competition_fetch(COMP, tmp_path, {**CFG, "min_interval": 0.1, "workers": 1}, token="KGAT_test",
                                     opener=k.opener, storage_opener=k.storage_opener, pause=waits.append)
    assert len(got) == 3 and all(p.exists() for p in got)
    assert any(w >= 144 for w in waits)                                  # Retry-After honoured (fake clock: no sleep)
    done = json.loads((tmp_path / COMP / "_complete.json").read_text())
    assert done["rate_limit_waits_this_run"] == 4 and done["requested_this_run"] == 3   # 1 listing + 3 file 429s
    assert done["rate_limit_events_this_run"][0]["wait"] == 145.0 and done["min_interval"] == 0.1
    p = F.KagglePacer(0.5, max_interval=2.0, pause=lambda s: None, clock=lambda: 0.0)
    for _ in range(5):                       # one event: the other in-flight 429s extend the pause, no extra slowdown
        p.rate_limited("10")
    assert p.interval == 1.0 and p.next_at >= 10.0 and p.limited == 5
    p.rate_limited("not-a-number")
    assert p.next_at >= 60.0 and p.interval == 1.0                       # no usable Retry-After: 60 s
    t = [0.0]
    q = F.KagglePacer(0.5, max_interval=2.0, pause=lambda s: None, clock=lambda: t[0])
    seen = []
    for t[0] in (0.0, 1.0, 20.0, 21.0, 40.0):                           # events at 0, 20 and 40 s; stragglers at 1 and 21
        q.rate_limited("10")
        seen.append(q.interval)
    assert seen == [1.0, 1.0, 2.0, 2.0, 2.0] and q.next_at >= 50.0      # doubles once per event, capped at max_interval
    assert [e["t"] for e in q.events] == [0.0, 20.0, 40.0] and q.limited == 5


def test_block_pause_keeps_quiet_after_a_rate_limit_event(tmp_path):
    t = [0.0]
    p = F.KagglePacer(7.0, pause=lambda s: None, clock=lambda: t[0], block_pause=900)
    p.rate_limited("40")                                                # Retry-After 40, but 900 s of quiet
    assert p.next_at >= 900.0 and p.events == [{"t": 0.0, "wait": 900.0, "interval": 8.0}]
    for t[0] in (1.0, 2.0):                                             # in-flight stragglers: no new event, no reset
        p.rate_limited("40")
    assert len(p.events) == 1 and p.next_at >= 900.0 and p.limited == 3
    t[0] = 901.0
    p.rate_limited("40")                                                # a 429 after the quiet period: a new event
    assert len(p.events) == 2 and p.next_at >= 1801.0
    q = F.KagglePacer(7.0, pause=lambda s: None, clock=lambda: 0.0)     # default: Retry-After as before
    q.rate_limited("40")
    assert q.events[0]["wait"] == 40.0 and q.block_pause == 0.0
    waits = []
    k = RateLimited(n_download=1)
    got = F.kaggle_competition_fetch(COMP, tmp_path, {**CFG, "min_interval": 0.1, "workers": 1, "block_pause": 600},
                                     token="KGAT_test", opener=k.opener, storage_opener=k.storage_opener,
                                     pause=waits.append)
    assert len(got) == 3 and any(w >= 599 for w in waits)
    done = json.loads((tmp_path / COMP / "_complete.json").read_text())
    assert done["block_pause"] == 600.0 and done["rate_limit_events_this_run"][0]["wait"] == 600.0


def test_each_record_is_written_with_its_file_and_lost_records_are_recovered(tmp_path):
    k = FakeKaggle()
    root = tmp_path / COMP
    on_disk = []

    def storage(req, timeout=0):                   # the records on disk when the next file is requested
        p = root / "_files.json"
        on_disk.append(sorted(json.loads(p.read_text())) if p.exists() else [])
        return k.storage_opener(req, timeout)
    F.kaggle_competition_fetch(COMP, tmp_path, {**CFG, "workers": 1}, token="KGAT_test", opener=k.opener,
                               storage_opener=storage, pause=lambda s: None)
    assert on_disk == [[], ["train.csv"], ["train.csv", "train_images/a1.png"]]    # no record waits for a batch
    state = json.loads((root / "_files.json").read_text())
    assert state["train_images/a1.png"]["sha256"] == hashlib.sha256(FILES["train_images/a1.png"]).hexdigest()
    # a run killed after a file's rename but before its record: the next run records the file from disk and does not
    # request it again; a file killed mid-transfer (.part only) is fetched again
    lost = state.pop("train_images/b2.png")
    (root / "train_images" / "a1.png").rename(root / "train_images" / "a1.png.part")
    del state["train_images/a1.png"]
    (root / "_files.json").write_text(json.dumps(state))
    k2 = FakeKaggle()
    F.kaggle_competition_fetch(COMP, tmp_path, {**CFG, "workers": 1}, token="KGAT_test", opener=k2.opener,
                               storage_opener=k2.storage_opener, pause=lambda s: None)
    assert [urllib.parse.urlparse(r.full_url).path.rsplit("/", 1)[1] for r in k2.storage] == ["a1.png.zip"]
    new = json.loads((root / "_files.json").read_text())
    b2 = new["train_images/b2.png"]
    assert b2["sha256"] == lost["sha256"] and b2["bytes"] == lost["bytes"] and "wrapped" not in b2
    assert "fetched by an earlier run" in b2["backfilled"]
    assert not new["train_images/a1.png"].get("backfilled") and new["train_images/a1.png"]["wrapped"]
    assert not list(root.rglob("*.part")) and new["train.csv"] == state["train.csv"]      # other records unchanged
    done = json.loads((root / "_complete.json").read_text())
    assert done["requested_this_run"] == 1 and done["records_recovered_this_run"] == 1


def test_max_interval_never_lowers_the_configured_spacing(tmp_path):
    p = F.KagglePacer(30.0, pause=lambda s: None, clock=lambda: 0.0)   # the default cap (8 s) is below min_interval
    p.rate_limited("10")
    assert p.interval == 30.0
    t = [0.0]
    q = F.KagglePacer(7.0, max_interval=40.0, pause=lambda s: None, clock=lambda: t[0])
    seen = []
    for t[0] in (0.0, 100.0, 200.0, 300.0):                            # four rate-limit events
        q.rate_limited("10")
        seen.append(q.interval)
    assert seen == [14.0, 28.0, 40.0, 40.0]
    k = RateLimited(n_download=1)
    F.kaggle_competition_fetch(COMP, tmp_path, {**CFG, "min_interval": 7, "max_interval": 40, "workers": 1},
                               token="KGAT_test", opener=k.opener, storage_opener=k.storage_opener,
                               pause=lambda s: None)
    done = json.loads((tmp_path / COMP / "_complete.json").read_text())
    assert done["max_interval"] == 40.0 and done["rate_limit_events_this_run"][0]["interval"] == 14.0


def test_failures_stop_the_run_early(tmp_path):
    files = {"train.csv": FILES["train.csv"], **{f"train_images/i{n:02d}.png": b"\x89PNG" + bytes([n]) * 50
                                                for n in range(30)}}
    k = FakeKaggle(files=files, wrapped=set(), body={n: b"short" for n in files if n != "train.csv"})
    cfg = {"include": ["train.csv", "train_images/*.png"], "expect": {"train.csv": 1, "train_images/*.png": 30},
           "workers": 1, "min_interval": 0}
    with pytest.raises(F.FetchError, match=r"20 file\(s\) failed.*not attempted"):
        F.kaggle_competition_fetch(COMP, tmp_path, cfg, token="KGAT_test", opener=k.opener,
                                   storage_opener=k.storage_opener, pause=lambda s: None)
    assert len(k.storage) < 31                                           # stopped before trying every file


def test_unsafe_names_and_slug_refused():
    with pytest.raises(F.FetchError, match="unsafe"):
        F.kaggle_competition_select([{"name": "train_images/../x.png", "bytes": 3}],
                                    {"include": ["train_images/*"], "expect": {"train_images/*": 1}})
    with pytest.raises(F.FetchError, match="slug"):
        F.kaggle_competition_files("../other", token="KGAT_test", opener=lambda *a, **k: None)
    assert F.TEST_NAME.search("contest.csv") is None and F.TEST_NAME.search("latest") is None
    assert F.TEST_NAME.search("test_images") and F.TEST_NAME.search("public_test.csv")


def test_download_routes_competition_refs_only_with_a_selection(tmp_path, monkeypatch):
    from data_engine import download as DL
    from tests.test_download import GOOD, _approved
    e = copy.deepcopy(GOOD)
    e["source"].update(url=f"https://www.kaggle.com/competitions/{COMP}", download_group="eyecomp",
                       download=[{"method": "kaggle", "ref": f"competitions/{COMP}", "size_gb": 0.001}])
    monkeypatch.setattr(F, "kaggle_token", lambda: "KGAT_test")
    calls, real_run_fetcher, charged = [], F.run_fetcher, []
    monkeypatch.setattr(F, "run_fetcher", lambda *a, **kw: calls.append(a) or {"items": 3})
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: charged.append(gb))
    monkeypatch.setattr(F, "load_config", lambda: {})
    log = DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e})
    assert log["human_actions"] and not calls                       # no competition_files block: a human action
    monkeypatch.setattr(F, "load_config", lambda: {"eyecomp": {"kaggle": {"competition_files": CFG}}})
    log = DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e})
    assert not log["human_actions"] and calls and calls[0][:3] == ("kaggle", f"competitions/{COMP}", "eyecomp")
    assert not charged                     # no up-front charge: the fetcher charges the missing bytes after listing
    calls[0][5](0.5)
    assert charged == [0.5]
    e2 = copy.deepcopy(e)
    e2["source"]["url"] = "https://example.org/data"                # www.kaggle.com not on the entry's host list
    from data_engine.guard import ComplianceError
    with pytest.raises(ComplianceError, match="allowlist"):
        DL.download_dataset(e2["id"], tmp_path, _approved(e2), {e2["id"]: e2})
    monkeypatch.setattr(F, "load_config", lambda: {})
    with pytest.raises(F.FetchError, match="competition_files"):
        real_run_fetcher("kaggle", f"competitions/{COMP}", "eyecomp", tmp_path / "x", 0.001)
    assert len(calls) == 1
