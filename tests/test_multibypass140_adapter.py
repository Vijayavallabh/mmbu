import copy
import io
import json
import zipfile
import zlib
from collections import Counter

import pytest

from data_engine import download as DL
from data_engine import fetchers as F


# ---- fetchers.remote_zip_members and the download hook (fetch_config extract.range_members) --------------------------
def _zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    return buf.getvalue()


def _served(blob: bytes, reads: list):
    def fetch(a, b):
        reads.append((a, b))
        return blob[a:b + 1]
    return fetch


MEMBERS = {"BernBypass70/videos/BBP40.mp4": b"A" * 300_000, "BernBypass70/videos/BBP45.mp4": b"T" * 900_000,
           "BernBypass70/videos/BBP41.mp4": bytes(range(256)) * 1000}


def test_remote_zip_members_streams_only_listed_members(tmp_path):
    blob = _zip(MEMBERS)
    reads = []
    names = ["BernBypass70/videos/BBP40.mp4", "/BernBypass70/videos/BBP41.mp4", "StrasBypass70/videos/SBP01.mp4"]
    out = F.remote_zip_members("https://s3.example.org/v.zip", names, tmp_path / "raw", tmp_path / "state.json",
                               fetch=_served(blob, reads), size=len(blob), workers=2, chunk=4096)
    assert (out["selected"], out["fetched"], out["already"], out["deferred"]) == (2, 2, 0, 0)
    for n in ("BBP40", "BBP41"):
        assert (tmp_path / "raw" / f"BernBypass70/videos/{n}.mp4").read_bytes() == MEMBERS[f"BernBypass70/videos/{n}.mp4"]
    assert not (tmp_path / "raw" / "BernBypass70/videos/BBP45.mp4").exists()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:                     # no byte of the unlisted member was requested
        info = z.getinfo("BernBypass70/videos/BBP45.mp4")
        start = info.header_offset
        end = start + 30 + len(info.filename) + len(info.extra) + info.compress_size
    assert not any(a < end and b >= start for a, b in reads)
    state = json.loads((tmp_path / "state.json").read_text())
    assert sorted(state) == ["BernBypass70/videos/BBP40.mp4", "BernBypass70/videos/BBP41.mp4"]
    (tmp_path / "raw" / "BernBypass70/videos/BBP40.mp4").unlink()  # e.g. deleted after frame extraction: never refetched
    reads.clear()
    out = F.remote_zip_members("https://s3.example.org/v.zip", names, tmp_path / "raw", tmp_path / "state.json",
                               fetch=_served(blob, reads), size=len(blob))
    assert (out["fetched"], out["already"]) == (0, 2) and sum(b - a + 1 for a, b in reads) < 10_000


def test_remote_zip_members_budget_cap_and_crc(tmp_path):
    blob = _zip(MEMBERS)
    names = list(MEMBERS)
    seen = []

    def budget(gb):
        seen.append(gb)
        if len(seen) == 2:
            raise DL.BudgetError("full")
    with pytest.raises(DL.BudgetError):
        F.remote_zip_members("https://s3.example.org/v.zip", names, tmp_path / "a", tmp_path / "a.json", budget=budget,
                             fetch=_served(blob, []), size=len(blob), workers=1)
    assert len(json.loads((tmp_path / "a.json").read_text())) == 1     # the member fetched before the refusal is kept
    out = F.remote_zip_members("https://s3.example.org/v.zip", names, tmp_path / "b", tmp_path / "b.json",
                               max_bytes=5_000, fetch=_served(blob, []), size=len(blob))
    assert out["fetched"] >= 1 and out["fetched"] + out["deferred"] == 3 and out["bytes"] <= 5_000
    bad = bytearray(blob)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        i = z.getinfo("BernBypass70/videos/BBP40.mp4")
        bad[i.header_offset + 30 + len(i.filename) + 5] ^= 0xFF     # corrupt the member's data
    with pytest.raises((zipfile.BadZipFile, zlib.error)):
        F.remote_zip_members("https://s3.example.org/v.zip", ["BernBypass70/videos/BBP40.mp4"], tmp_path / "c",
                             tmp_path / "c.json", fetch=_served(bytes(bad), []), size=len(bad))
    assert not (tmp_path / "c" / "BernBypass70/videos/BBP40.mp4").exists() and not (tmp_path / "c.json").exists()


def test_pinned_range_refuses_other_hosts_and_ignored_ranges(monkeypatch):
    class Resp:
        def __init__(self, url, status, data):
            self.url, self.status, self.data = url, status, data

        def geturl(self):
            return self.url

        def read(self):
            return self.data

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    answers = iter([Resp("https://evil.example.com/x.zip", 206, b"ab"), Resp("https://s3.example.org/x.zip", 200, b"ab"),
                    Resp("https://s3.example.org/x.zip", 206, b"a"), Resp("https://s3.example.org/x.zip", 206, b"ab")])
    monkeypatch.setattr(F.urllib.request, "urlopen", lambda req, timeout: next(answers))
    fetch = F._pinned_range("https://s3.example.org/x.zip", attempts=2, pause=lambda s: None)
    with pytest.raises(F.FetchError, match="off its host"):
        fetch(0, 1)
    with pytest.raises(F.FetchError, match="ignored the Range"):
        fetch(0, 1)
    assert fetch(0, 1) == b"ab"                                     # a short read is retried


def test_download_range_members_hook(tmp_path, monkeypatch):
    from data_engine.registry.ledger import row_for
    from tests.test_registry import GOOD
    e = copy.deepcopy(GOOD)
    e["source"]["download"] = [{"method": "http", "ref": "https://example.org/videos.zip", "size_gb": 100,
                                "needs_human": "write only the train members, or fetch just those members by HTTP "
                                               "range requests"}]
    lst = tmp_path / "members.json"
    cfg = {"include_from": str(lst), "range_members": True, "max_gb_per_run": 1,
           "resolves": ["fetch just those members by HTTP range requests"]}
    monkeypatch.setattr(DL, "_extract_cfg", lambda group: cfg)
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    monkeypatch.setattr(DL, "fetch_http", lambda *a: pytest.fail("the archive must never be downloaded"))
    calls = []

    def fake(url, names, dest, state, budget, max_bytes, workers):
        calls.append((url, sorted(names), dest, state.name, max_bytes, workers))
        budget(0.5)
        return {"ref": url, "members_listed": len(names), "selected": 1, "fetched": 1, "already": 0, "deferred": 0,
                "bytes": 10}
    monkeypatch.setattr(F, "remote_zip_members", fake)
    r = row_for(e)
    r.update(status="approved", approved_by="human", approved_date="2026-11-01")
    raw = tmp_path / "raw"
    log = DL.download_dataset(e["id"], raw, {e["id"]: r}, {e["id"]: e})
    assert not calls and "not built yet" in log["deferred"][0] and not log["human_actions"]
    lst.write_text(json.dumps({"members": ["v/BBP40.mp4"]}))
    log = DL.download_dataset(e["id"], raw, {e["id"]: r}, {e["id"]: e})
    assert calls == [("https://example.org/videos.zip", ["v/BBP40.mp4"], raw / e["id"], "videos.zip.members.json",
                      1e9, 2)]
    assert (raw / e["id"] / "_downloads" / "videos.zip.done").exists() and log["files"][0]["fetched"] == 1
    log = DL.download_dataset(e["id"], raw, {e["id"]: r}, {e["id"]: e})       # done marker: not contacted again
    assert len(calls) == 1 and log["files"][0]["fetched"] == 1


# ---- adapter: labels, guards and sampling ----------------------------------------------------------------------------
import pickle                                                    # noqa: E402
from fractions import Fraction                                   # noqa: E402
from pathlib import Path                                         # noqa: E402

import numpy as np                                               # noqa: E402
from PIL import Image                                            # noqa: E402

from data_engine.adapters.core import AdapterError, Context      # noqa: E402
from data_engine.adapters.custom import multibypass140 as M      # noqa: E402

PHASES = {"0": "preparation", "1": "gastric_pouch_creation", "12": None}
STEPS = {"0": None, "1": "s1_cavity_exploration", "5": "s5_his_angle_dissection", "43": "s43_calibration"}


def test_video_member_and_archive():
    assert M.video_member("BBP01") == "multibypass01_corrected/BernBypass70/videos/BBP01.mp4"
    assert M.video_member("BBP39") == "multibypass01_corrected/BernBypass70/videos/BBP39.mp4"
    assert M.video_member("BBP40") == "BernBypass70/videos/BBP40.mp4"
    assert M.video_member("SBP29") == "StrasBypass70/videos/SBP29.mp4" == M.video_member("SBP29")
    assert [M.video_archive(v) for v in ("BBP39", "BBP40", "SBP29", "SBP30")] == \
        ["multibypass01_corrected.zip", "multibypass02.zip", "multibypass04.zip", "multibypass05.zip"]
    for bad in ("BBP00", "BBP71", "XBP01", "BBP1", "bbp01"):
        with pytest.raises(AdapterError):
            M.video_member(bad)


def test_no_globals_unpickler_refuses_any_global(tmp_path):
    ok = tmp_path / "ok.pickle"
    ok.write_bytes(pickle.dumps({"SBP01": [{"Frame_id": "SBP01_00000001", "Original_frame_id": 0}]}))
    assert M.load_pickle(ok)["SBP01"][0]["Original_frame_id"] == 0
    evil = tmp_path / "evil.pickle"
    evil.write_bytes(b"cos\nsystem\n(S'echo pwned'\ntR.")                         # os.system('echo pwned') if executed
    with pytest.raises(AdapterError, match="refused"):
        M.load_pickle(evil)
    np_scalar = tmp_path / "np.pickle"
    np_scalar.write_bytes(pickle.dumps({"x": np.int64(3)}))
    with pytest.raises(AdapterError, match="refused"):
        M.load_pickle(np_scalar)


def _rows(video, first, phases, steps=None, prefixed=True, **extra):
    out = []
    for i, p in enumerate(phases):
        n = first + i
        r = {"Frame_id": f"{video}_{n + 1:08d}" if prefixed else f"{n + 1:08d}", "Original_frame_id": n,
             "Phase_gt": p, "Step_gt": (steps[i] if steps else 1), "unique_id": n}
        for k, v in extra.items():
            r[k] = v[i] if isinstance(v, list) else v
        out.append(r)
    return out


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(obj))


def test_read_train_labels_checks_keys_rows_and_exclusions(tmp_path):
    files = {"strasbourg": "s.pickle", "bern": "b.pickle"}
    _write(tmp_path / "s.pickle", {"SBP01": _rows("SBP01", 0, [0, 0]), "SBP03": _rows("SBP03", 5, [1, 1])})
    _write(tmp_path / "b.pickle", {"BBP02": _rows("BBP02", 13, [0])})
    with pytest.raises(AdapterError, match="1 keys"):
        M.read_train_labels(tmp_path, files, per_centre=2)
    _write(tmp_path / "b.pickle", {"BBP02": _rows("BBP02", 13, [0]), "SBP09": _rows("SBP09", 0, [0])})
    with pytest.raises(AdapterError, match="not BBPNN"):
        M.read_train_labels(tmp_path, files, per_centre=2)
    _write(tmp_path / "b.pickle", {"BBP02": _rows("BBP02", 13, [0]), "BBP04": _rows("BBP04", 0, [0, 0])})
    got = M.read_train_labels(tmp_path, files, per_centre=2)
    assert sorted(got) == ["BBP02", "BBP04", "SBP01", "SBP03"]
    assert sorted(M.read_train_labels(tmp_path, files, 2, exclude=["BBP04"])) == ["BBP02", "SBP01", "SBP03"]
    with pytest.raises(AdapterError, match="not keys"):
        M.read_train_labels(tmp_path, files, 2, exclude=["BBP38"])
    gap = _rows("BBP04", 0, [0, 0, 0])
    del gap[1]
    _write(tmp_path / "b.pickle", {"BBP02": _rows("BBP02", 13, [0]), "BBP04": gap})
    with pytest.raises(AdapterError, match="expected 1"):
        M.read_train_labels(tmp_path, files, per_centre=2)
    bad = _rows("BBP04", 0, [0, 0])
    bad[1]["Frame_id"] = "BBP04_00000001"
    _write(tmp_path / "b.pickle", {"BBP02": _rows("BBP02", 13, [0]), "BBP04": bad})
    with pytest.raises(AdapterError, match="Frame_id"):
        M.read_train_labels(tmp_path, files, per_centre=2)


def test_pick_seconds_strides_margins_and_run_ends():
    # seconds 10..29: A for 10-19, None at 20, A for 21-24, B for 25-29
    labs = ["A"] * 10 + [None] + ["A"] * 4 + ["B"] * 5
    st = Counter()
    picks = M.pick_seconds(10, labs, {"A": 2, "B": 1}, 2, st)
    # A run 10-19: multiples of 2 are 10..18; margin 2 drops 10 (start) and 18 (2nd last is 18? 19 - 18 = 1 < 2)
    # A run 21-24: 22 and 24 -> both within 2 of a run end; B run 25-29: 27 only (25, 26, 28, 29 too close)
    assert picks == [(12, "A"), (14, "A"), (16, "A"), (27, "B")]
    assert st["skip:near_label_change"] == 2 + 2 + 4
    assert M.pick_seconds(10, labs, {"A": 2, "B": 1}, 0, Counter(), keep=lambda s, n: n == "B") == \
        [(25, "B"), (26, "B"), (27, "B"), (28, "B"), (29, "B")]
    unknown = ["A", ("unknown", "13"), "A"]
    assert M.pick_seconds(0, unknown, {"A": 1}, 0, Counter()) == [(0, "A"), (2, "A")]


def test_whole_second_strides():
    assert M.whole_second_strides({"A": 3, "B": 1}, ["A", "B"], "x") == {"A": 3, "B": 1}
    for bad in ({"A": 3}, {"A": 3, "B": 1, "C": 1}, {"A": 0, "B": 1}, {"A": 1.5, "B": 1}, {"A": True, "B": 1}, None):
        with pytest.raises(AdapterError):
            M.whole_second_strides(bad, ["A", "B"], "x")


def test_phase_and_step_labels():
    st = Counter()
    rows = _rows("SBP01", 0, [0, 1, 12, 13 - 2], [1, 5, 0, 43])
    assert M.phase_labels("SBP01", rows, PHASES, st) == ["preparation", "gastric_pouch_creation", None, ("unknown", "11")]
    assert st["unknown_label:11"] == 1
    st = Counter()
    hier = {"0": [0, 1], "1": [5], "9": [43]}
    labs = M.step_labels("SBP01", _rows("SBP01", 0, [0, 1, 12, 1], [1, 5, 1, 43]), STEPS, {12}, hier, st)
    assert labs == ["s1_cavity_exploration", "s5_his_angle_dissection", None, "s43_calibration"]
    assert st["skip:phase_value"] == 1 and st["hierarchy_outside_rows:s43_calibration"] == 1
    with pytest.raises(AdapterError, match="outside 0-12"):
        M.step_labels("SBP01", _rows("SBP01", 0, [13], [1]), STEPS, {12}, hier, Counter())


def _iae_row(n, **on):
    r = {"Frame_id": f"{n + 1:08d}", "Original_frame_id": n, "Phase_gt": 1, "Step_gt": 5}
    for f in M.IAE_FIELDS:
        r[f] = 0
    for f in ("Bleeding", "Mechanical injury", "Thermal injury"):
        for g in range(1, 6):
            r[f"{f} - {g}"] = 0
    r["Ischemic injury - 0"] = r["Ischemic injury - 1"] = r["Ischemic injury - 2"] = 0
    r["Insufficient closure of anastomosis - 1"] = 0
    r["Bleeding - rectified"] = 0
    for f, g in on.items():
        f = f.replace("_", " ").capitalize()
        r[f] = 1
        r[f"{f} - {g}"] = 1
    return r


def test_iae_class_rules():
    st = Counter()
    assert M.iae_class("SBP01", _iae_row(0), M.IAE_FIELDS, st) == ("no IAE", 0)
    assert M.iae_class("SBP01", _iae_row(0, bleeding=3), M.IAE_FIELDS, st) == ("Bleeding", 3)
    assert M.iae_class("SBP01", _iae_row(0, thermal_injury=4), M.IAE_FIELDS, st) == ("Thermal injury", 4)
    assert M.iae_class("SBP01", _iae_row(0, bleeding=1, mechanical_injury=2), M.IAE_FIELDS, st) == (None, 0)
    assert st["skip:multi_iae"] == 1
    bad = _iae_row(0, bleeding=2)
    bad["Bleeding - 4"] = 1
    with pytest.raises(AdapterError, match="grade columns"):
        M.iae_class("SBP01", bad, M.IAE_FIELDS, st)
    bad = _iae_row(0)
    bad["Bleeding"] = 2
    with pytest.raises(AdapterError, match="expected 0 or 1"):
        M.iae_class("SBP01", bad, M.IAE_FIELDS, st)
    bad = _iae_row(0)
    del bad["Thermal injury"]
    with pytest.raises(AdapterError, match="without field"):
        M.iae_class("SBP01", bad, M.IAE_FIELDS, st)


def test_far_from():
    ev = [100, 200]
    assert M.far_from(ev, 90, 10) and M.far_from(ev, 110, 10) and M.far_from(ev, 150, 10)
    assert not M.far_from(ev, 91, 10) and not M.far_from(ev, 109, 10) and not M.far_from(ev, 200, 10)
    assert M.far_from([], 5, 10)


def test_iae_rows_key_mismatch_and_join(tmp_path):
    train = {"SBP01": _rows("SBP01", 0, [1] * 6, [5, 5, 5, 6, 6, 6]), "BBP38": _rows("BBP38", 0, [1]),
             "BBP05": _rows("BBP05", 3, [1, 1], [5, 5])}
    iae = {"SBP01": [_iae_row(n) for n in range(6)], "BBP05": [_iae_row(n) for n in (3, 4)]}
    for i, s in enumerate([5, 5, 6, 6, 6, 6]):                     # one-second shift of the 5 -> 6 change
        iae["SBP01"][i]["Step_gt"] = s
    bern = {"BBP05": iae["BBP05"], "BBP04": [_iae_row(n) for n in range(4)]}
    _write(tmp_path / "s.pickle", {"SBP01": iae["SBP01"]})
    _write(tmp_path / "b.pickle", bern)
    a = {"label_files": {"strasbourg": "s.pickle", "bern": "b.pickle"}, "exclude_videos": ["BBP38"],
         "iae_key_mismatch": {"only_iae": ["BBP04"], "only_train": ["BBP38"]}}
    use = {k: v for k, v in train.items() if k != "BBP38"}
    st = Counter()
    got = M.iae_rows(tmp_path, a, use, st)
    assert sorted(got) == ["BBP05", "SBP01"] and st["iae_label_shift_rows"] == 1 and st["iae_keys_dropped_unread"] == 1
    with pytest.raises(AdapterError, match="beyond iae_key_mismatch"):
        M.iae_rows(tmp_path, {**a, "iae_key_mismatch": {"only_train": ["BBP38"]}}, use, Counter())
    with pytest.raises(AdapterError, match="must be in exclude_videos"):
        M.iae_rows(tmp_path, {**a, "exclude_videos": []}, use, Counter())
    iae["SBP01"][0]["Phase_gt"] = 3                                # disagreement away from any label change
    _write(tmp_path / "s.pickle", {"SBP01": iae["SBP01"]})
    with pytest.raises(AdapterError, match="away from a label change"):
        M.iae_rows(tmp_path, a, use, Counter())
    late = [_iae_row(n) for n in range(4, 10)]                      # shares 2 of 6 seconds (labels agree)
    for r in late:
        r["Step_gt"] = 6
    _write(tmp_path / "s.pickle", {"SBP01": late})
    with pytest.raises(AdapterError, match="share a second"):
        M.iae_rows(tmp_path, a, use, Counter())


# ---- frames: decoding (ffmpeg fps=1 rule) and the content filter ------------------------------------------------------
W, H = 64, 48


def _level(i):
    return 20 + (i * 37) % 220


def _video(path, n, make=None, fps=25):
    import av
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=fps)
        s.width, s.height, s.pix_fmt = W, H, "yuv420p"
        s.codec_context.gop_size = 12
        for i in range(n):
            arr = make(i) if make else np.full((H, W, 3), _level(i), np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, fps)
            for pkt in s.encode(frame):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


def _ffmpeg_fps1_levels(path):
    """Mean grey level of each frame that `ffmpeg -vf fps=1` outputs (the fps filter of libavfilter, through PyAV)."""
    import av
    out = []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        g = av.filter.Graph()
        src = g.add_buffer(template=s)
        fps = g.add("fps", "1")
        sink = g.add("buffersink")
        src.link_to(fps)
        fps.link_to(sink)
        g.configure()

        def drain():
            while True:
                try:
                    out.append(float(g.pull().to_ndarray(format="gray").mean()))
                except (av.error.BlockingIOError, av.error.EOFError):
                    return
        for f in c.decode(s):
            g.push(f)
            drain()
        g.push(None)
        drain()
    return out


def test_decode_seconds_writes_the_ffmpeg_fps1_frame(tmp_path):
    video = tmp_path / "v.mp4"
    _video(video, 25 * 6 + 5)                                       # 6.2 s
    wanted = {s: tmp_path / "out" / f"t{s:05d}.jpg" for s in (0, 1, 3, 5, 9)}
    st = Counter()
    info = M.decode_seconds(video, wanted, 95, 1, st)
    assert info["fps"] == "25/1" and info["width"] == W and info["beyond_end"] == [9] and not wanted[9].exists()
    assert st["frames_written"] == 4 and st["frames_not_decoded"] == 1 and info["odd_frames"] == {}
    ref = _ffmpeg_fps1_levels(video)                                # output n of fps=1 = input frame 25 n + 12
    for s in (0, 1, 3, 5):
        mean = float(np.asarray(Image.open(wanted[s]).convert("L"), dtype=np.float32).mean())
        assert abs(mean - _level(25 * s + 12)) < 6 and abs(mean - ref[s]) < 6, (s, mean)
    before = wanted[1].stat().st_mtime_ns
    M.decode_seconds(video, {1: wanted[1]}, 95, 1, st)              # an existing frame is not rewritten
    assert wanted[1].stat().st_mtime_ns == before


def _textured(seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    a = np.zeros((H, W, 3), np.uint8)
    a[..., 0] = np.clip(150 + np.where((yy // 4 + xx // 4) % 2 == 0, 40, -40) + rng.integers(-10, 10, (H, W)), 0, 255)
    a[..., 1] = 60
    a[..., 2] = 50
    return a


def test_content_filter(tmp_path):
    cfg = {"min_luma": 10, "min_lit": 0.05, "min_edge": 1.0}
    flat = tmp_path / "flat.jpg"
    Image.fromarray(np.full((H, W, 3), (90, 55, 50), np.uint8)).save(flat, quality=95)   # anonymised out-of-body frame
    dark = tmp_path / "dark.jpg"
    Image.fromarray(np.full((H, W, 3), 3, np.uint8)).save(dark, quality=95)
    tex = tmp_path / "tex.jpg"
    Image.fromarray(_textured()).save(tex, quality=95)
    assert M.content_reject(M.frame_content(flat), cfg) == "featureless"
    assert M.content_reject(M.frame_content(dark), cfg) == "near_black"
    m = M.frame_content(tex)
    assert M.content_reject(m, cfg) is None and (m["width"], m["height"]) == (W, H)
    assert M.content_reject(M.frame_content(flat), {}) is None


# ---- end to end: extraction (with video deletion) and the three modes on a synthetic release ---------------------------
FLAT = (90, 55, 50)                       # the release's anonymised out-of-body frames are one flat brown colour
CF = {"min_luma": 10, "min_lit": 0.05, "min_edge": 1.0}


def _phase_step(n_s, phase_change, steps):
    return [0 if s < phase_change else 1 for s in range(n_s)], steps


def _entries():
    phase_vals = {"0": "preparation", "1": "gastric_pouch_creation", "12": None}
    step_vals = {"0": None, "1": "s1_cavity_exploration", "5": "s5_his_angle_dissection", "43": "s43_calibration"}
    common = {"label_files": {"strasbourg": "_downloads/strasbourg_train_1fps_100_0.pickle",
                              "bern": "_downloads/bern_train_1fps_100_0.pickle"},
              "videos_per_centre": 2, "exclude_videos": ["BBP38"], "group_from": r"re:(?P<g>[BS]BP\d{2})",
              "holdout_namespace": "multibypass140", "content_filter": CF, "jpeg_quality": 95, "workers": 1}
    src = {"download_group": "multibypass140"}
    phase = {"id": "multibypass140_phase", "source": src, "split": {"use": ["train"]},
             "labels": [{"native": "preparation"}, {"native": "gastric_pouch_creation"},
                        {"native": "out_of_body", "use": False}],
             "adapter_args": {**common, "mode": "phase", "label_values": phase_vals,
                              "phase_stride_s": {"preparation": 2, "gastric_pouch_creation": 3}, "boundary_margin_s": 1}}
    step = {"id": "multibypass140_step", "source": src, "split": {"use": ["train"]},
            "labels": [{"native": "s0_null_step", "use": False}, {"native": "s1_cavity_exploration"},
                       {"native": "s5_his_angle_dissection"}, {"native": "s43_calibration", "use": False}],
            "adapter_args": {**common, "mode": "step", "label_values": step_vals, "skip_phase_values": [12],
                             "step_stride_s": {"s1_cavity_exploration": 4, "s5_his_angle_dissection": 1},
                             "boundary_margin_s": 1}}
    ae_args = {**common, "mode": "adverse_event",
               "label_files": {"strasbourg": "multibypass06_corrected/labels/strasbourg/labels/train/1fps_100_0_with_iae.pickle",
                               "bern": "multibypass06_corrected/labels/bern/labels/train/1fps_100_0_with_iae.pickle"},
               "reference_files": common["label_files"],
               "iae_key_mismatch": {"only_iae": ["BBP04"], "only_train": ["BBP38"]}, "skip_phase_values": [12],
               "class_stride_s": {"no IAE": 5, "Bleeding": 1, "Mechanical injury": 1, "Thermal injury": 1},
               "boundary_margin_s": 1, "no_iae_min_distance_s": 4}
    ae = {"id": "multibypass140_adverse_event", "source": src, "split": {"use": ["train"]},
          "labels": [{"native": "no IAE"}, {"native": "Bleeding"}, {"native": "Mechanical injury"},
                     {"native": "Thermal injury"}, {"native": "Ischemic injury", "use": False},
                     {"native": "Insufficient closure of anastomosis", "use": False}],
          "adapter_args": ae_args}
    return [phase, step, ae]


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    """Videos SBP01 (30 s), SBP03 (30 s; its first 4 labelled seconds show the flat anonymisation colour) and BBP40
    (30 s, labelled seconds 3-27); BBP38 is GitHub-train only (excluded, never on disk), BBP04 IAE-train only."""
    raw = tmp_path_factory.mktemp("mbp_raw")
    n = 25 * 30
    _video(raw / "StrasBypass70/videos/SBP01.mp4", n, make=lambda i: _textured(i))
    _video(raw / "StrasBypass70/videos/SBP03.mp4", n, make=lambda i: np.full((H, W, 3), FLAT, np.uint8) if i < 25 * 4
           else _textured(i))
    _video(raw / "BernBypass70/videos/BBP40.mp4", n, make=lambda i: _textured(i))
    sbp01 = _rows("SBP01", 0, [0] * 12 + [1] * 18, [1] * 12 + [5] * 13 + [43] * 5)
    sbp03 = _rows("SBP03", 0, [0] * 30, [1] * 20 + [0] * 10)
    bbp40 = _rows("BBP40", 3, [0] * 10 + [1] * 15, [1] * 10 + [5] * 15)
    bbp38 = _rows("BBP38", 0, [0] * 5)
    _write(raw / "_downloads/strasbourg_train_1fps_100_0.pickle", {"SBP01": sbp01, "SBP03": sbp03})
    _write(raw / "_downloads/bern_train_1fps_100_0.pickle", {"BBP40": bbp40, "BBP38": bbp38})

    def iae(rows, events):
        out = []
        for r in rows:
            on = events.get(r["Original_frame_id"], {})
            x = _iae_row(r["Original_frame_id"], **on)
            x.update(Phase_gt=r["Phase_gt"], Step_gt=r["Step_gt"])
            out.append(x)
        return out
    ev01 = {s: {"bleeding": 2} for s in range(14, 21)} | {s: {"bleeding": 2, "mechanical_injury": 1} for s in (21, 22)}
    ev40 = {s: {"thermal_injury": 4} for s in range(16, 23)}
    _write(raw / "multibypass06_corrected/labels/strasbourg/labels/train/1fps_100_0_with_iae.pickle",
           {"SBP01": iae(sbp01, ev01), "SBP03": iae(sbp03, {})})
    _write(raw / "multibypass06_corrected/labels/bern/labels/train/1fps_100_0_with_iae.pickle",
           {"BBP40": iae(bbp40, ev40), "BBP04": [_iae_row(k) for k in range(3)]})
    summary = M.extract(raw, _entries(), workers=1, delete=True, quality=95, threads=1)
    return raw, summary


def _records(raw, entry):
    ctx = Context(entry, raw, raw / "work", entry["adapter_args"])
    return list(M.iter_records(ctx)), ctx.stats


def test_extract_writes_planned_frames_and_deletes_videos(release):
    raw, summary = release
    assert summary["videos_on_disk"] == 3 and summary["complete"] == 3 and summary["deleted"] == 3
    assert not list(raw.glob("*/videos/*.mp4"))
    meta = json.loads((raw / "_derived/frames/BBP40/frames.json").read_text())
    assert meta["complete"] and meta["labels_inside_stream"] and meta["missing"] == [] and meta["odd_frames"] == {}
    assert (meta["label_first"], meta["label_last"], meta["stream_seconds"]) == (3, 27, 30.0)
    assert set(meta["probes"]) == {"1", "2", "3", "4", "26", "27", "28", "29"}
    assert (raw / "_derived/probes/BBP40/BBP40_t00001.jpg").exists()
    assert not (raw / "_derived/frames/BBP38").exists() and not (raw / "_derived/frames/BBP04").exists()
    log = [json.loads(x) for x in (raw / "_derived/frames/extract_log.jsonl").read_text().splitlines()]
    assert sorted(x["video"] for x in log) == ["BBP40", "SBP01", "SBP03"] and all(x["video_deleted"] for x in log)


def test_iter_records_three_modes(release):
    raw, _ = release
    phase, step, ae = _entries()
    recs, st = _records(raw, phase)
    got = {(r["group"], r["relpath"].split("#t")[1], r["labels"][0]) for r in recs}
    # SBP01: preparation 0-11 (stride 2, margin 1: 2..10), pouch 12-29 (stride 3: 15..27); SBP03: preparation 0-29,
    # seconds 0-3 are flat (content filter) -> 2 is dropped; BBP40 (seconds 3-27): preparation 3-12 -> 4..10, pouch 13-27
    # -> 15..24 (27 is the last labelled second)
    want = {("SBP01", f"{s:05d}", "preparation") for s in (2, 4, 6, 8, 10)} | \
        {("SBP01", f"{s:05d}", "gastric_pouch_creation") for s in (15, 18, 21, 24, 27)} | \
        {("SBP03", f"{s:05d}", "preparation") for s in range(4, 29, 2)} | \
        {("BBP40", f"{s:05d}", "preparation") for s in (4, 6, 8, 10)} | \
        {("BBP40", f"{s:05d}", "gastric_pouch_creation") for s in (15, 18, 21, 24)}
    assert got == want
    assert st["skip:featureless:preparation"] == 1 and "skip:frame_not_extracted" not in st
    r = next(x for x in recs if x["group"] == "BBP40")
    assert r["relpath"].startswith("BernBypass70/videos/BBP40.mp4#t") and r["official_split"] == "train"
    assert r["size"] == [W, H] and "/_derived/frames/BBP40/" in r["image"]
    split = {r["group"]: r["split"] for r in recs}
    recs_s, st_s = _records(raw, step)
    assert {(r["group"], r["labels"][0]) for r in recs_s} == {("SBP01", "s1_cavity_exploration"),
                                                             ("SBP01", "s5_his_angle_dissection"),
                                                             ("SBP03", "s1_cavity_exploration"),
                                                             ("BBP40", "s1_cavity_exploration"),
                                                             ("BBP40", "s5_his_angle_dissection")}
    assert st_s["skip:unused_label:s43_calibration"] == 5 and not any(k.startswith("unknown_label") for k in st_s)
    recs_a, st_a = _records(raw, ae)
    by = Counter((r["group"], r["labels"][0]) for r in recs_a)
    # SBP01 bleeding 14-20 (margin 1 -> 15..19), 21-22 bleeding+mechanical (skipped, multi); BBP40 thermal 16-22 -> 17..21
    assert by[("SBP01", "Bleeding")] == 5 and by[("BBP40", "Thermal injury")] == 5 and st_a["skip:multi_iae"] == 2
    assert all(r["iae_severity"] == 2 for r in recs_a if r["labels"] == ["Bleeding"])
    assert all(r["iae_severity"] == 0 for r in recs_a if r["labels"] == ["no IAE"])
    noiae = sorted(int(r["relpath"].split("#t")[1]) for r in recs_a if r["group"] == "SBP01" and r["labels"] == ["no IAE"])
    assert noiae == [5, 10] and st_a["iae_keys_dropped_unread"] == 1  # 25 lies 3 s from the event at 22 (< 4)
    for rs in (recs_s, recs_a):                                      # one holdout side per video, whatever the entry
        assert all(r["split"] == split[r["group"]] for r in rs)


def test_iter_records_guards(release, tmp_path):
    raw, _ = release
    phase = _entries()[0]
    stray = raw / "BernBypass70/videos/BBP45.mp4"                     # not a training video: must never be on disk
    stray.write_bytes(b"")
    try:
        with pytest.raises(AdapterError, match="not fold-0 training videos"):
            _records(raw, phase)
    finally:
        stray.unlink()
    bad = copy.deepcopy(phase)
    bad["adapter_args"]["phase_stride_s"] = {"preparation": 2}
    with pytest.raises(AdapterError, match="without a stride"):
        _records(raw, bad)
    bad["adapter_args"]["phase_stride_s"] = {"preparation": 2, "gastric_pouch_creation": 3}
    bad["adapter_args"]["label_values"] = {"0": "preparation", "1": "gastric_pouch_creation"}   # 12 unmapped
    recs, st = _records(raw, bad)
    assert recs and "unknown_label:12" not in st                    # no training row has Phase_gt 12
    with pytest.raises(AdapterError, match="unknown mode"):
        _records(raw, {**phase, "adapter_args": {**phase["adapter_args"], "mode": "tool"}})


# ---- registry entries and the member list ----------------------------------------------------------------------------
def _registry():
    import yaml
    from data_engine.registry.ledger import DATASETS
    return {e: yaml.safe_load((DATASETS / f"multibypass140_{e}.yaml").read_text()) for e in ("phase", "step", "adverse_event")}


def test_registry_entries_agree_and_cover_their_classes():
    reg = _registry()
    shared = ("exclude_videos", "group_from", "holdout_namespace", "content_filter", "jpeg_quality", "videos_per_centre")
    for k in shared:
        assert len({json.dumps(e["adapter_args"].get(k), sort_keys=True) for e in reg.values()}) == 1, k
    assert reg["phase"]["adapter_args"]["exclude_videos"] == ["BBP38"]
    assert reg["phase"]["adapter_args"]["holdout_namespace"] == reg["phase"]["source"]["download_group"] == "multibypass140"
    assert set(reg["phase"]["adapter_args"]["content_filter"]) == M.CONTENT_KEYS
    assert reg["adverse_event"]["adapter_args"]["reference_files"] == reg["phase"]["adapter_args"]["label_files"]
    for mode, key in (("phase", "phase_stride_s"), ("step", "step_stride_s")):
        e = reg[mode]
        vals = {v for v in e["adapter_args"]["label_values"].values() if v}
        natives = M.sampled_natives(e, vals)
        M.whole_second_strides(e["adapter_args"][key], natives, key)
    ae = reg["adverse_event"]
    M.whole_second_strides(ae["adapter_args"]["class_stride_s"], M.sampled_natives(ae, ["no IAE", *M.IAE_FIELDS]), "c")
    assert {lab["native"] for lab in reg["step"]["labels"] if lab.get("use") is False} == {"s0_null_step", "s43_calibration"}
    ctx = Context(reg["phase"], Path("/x"), Path("/x"), reg["phase"]["adapter_args"])
    assert ctx.group("multibypass01_corrected/BernBypass70/videos/BBP01.mp4#t00012") == "BBP01"
    assert ctx.group("StrasBypass70/videos/SBP65.mp4#t00012") == "SBP65"


def test_member_list_matches_the_registry():
    path = Path(M.__file__).resolve().parents[2] / "fetch_lists" / "multibypass140_members.json"
    if not path.exists():
        pytest.skip("member list not built")
    data = json.loads(path.read_text())
    excluded = set(_registry()["phase"]["adapter_args"]["exclude_videos"])
    videos = {Path(m).stem for m in data["members"] if m.endswith(".mp4")}
    assert len(videos) == 79 and not videos & (excluded | {"BBP04"}) and data["excluded_videos"] == sorted(excluded)
    assert all(m == M.video_member(Path(m).stem) for m in data["members"] if m.endswith(".mp4"))
    assert sum(1 for m in data["members"] if m.endswith("_with_iae.pickle")) == 2
    assert all("/train/" in m for m in data["members"] if m.endswith(".pickle"))


def test_member_list_build_refuses_unexcluded_iae_gaps(tmp_path, monkeypatch):
    from data_engine.fetch_lists import multibypass140_members as ML
    monkeypatch.setattr(ML, "read_train_labels", lambda raw: {"SBP01": [], "BBP38": [], "BBP40": []})
    monkeypatch.setattr(ML, "load_pickle", lambda p: {"SBP01": [], "BBP40": [], "BBP04": []} if "bern" in str(p) else {})
    for m in ML.IAE_MEMBERS:
        (tmp_path / m).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / m).write_bytes(b"x")
    for f in M.TRAIN_LABELS.values():
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_bytes(b"x")
    with pytest.raises(SystemExit, match="must be excluded"):
        ML.build(tmp_path, exclude=set())
    data = ML.build(tmp_path, exclude={"BBP38"})
    assert data["members"] == sorted(ML.IAE_MEMBERS + ["BernBypass70/videos/BBP40.mp4", "StrasBypass70/videos/SBP01.mp4"])
    assert data["iae_only_keys"] == ["BBP04"]
