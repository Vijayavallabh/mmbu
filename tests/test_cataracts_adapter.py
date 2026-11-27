import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import cataracts as m

DATASETS = Path(__file__).resolve().parent.parent / "data_engine" / "registry" / "datasets"
RAW = Path("/home/prachh/work/mmbu/raw/cataracts")
CADIS_CACHE = Path("/home/prachh/work/mmbu/compact/insegcat_2_cadis")
USABLE = [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 20, 21, 23, 24, 25]
# header of every CATARACTS_2017/train_gt/trainNN.csv after 'Frame' (verified 2026-11-27 on all 21 files)
TOOL_COLUMNS = ["biomarker", "Charleux canula", "hydrodissection canula", "Rycroft canula", "viscoelastic cannula", "cotton",
                "capsulorhexis cystotome", "Bonn forceps", "capsulorhexis forceps", "Troutman forceps", "needle holder",
                "irrigation/aspiration handpiece", "phacoemulsifier handpiece", "vitrectomy handpiece", "implant injector",
                "primary incision knife", "secondary incision knife", "micromanipulator", "suture needle", "Mendez ring",
                "Vannas scissors"]
SHARED_ARGS = ("train_videos", "excluded_videos", "max_video", "frame_size", "jpeg_quality", "group_format",
               "holdout_namespace", "holdout_frac", "holdout_videos")


def _yaml(eid):
    return yaml.safe_load((DATASETS / f"{eid}.yaml").read_text())


# ---- splits -----------------------------------------------------------------------------------------------------------
def test_video_splits_guards():
    assert m.video_splits({"train_videos": [1, 3], "excluded_videos": [2]}) == {1: "train", 3: "train", 2: "test"}
    with pytest.raises(AdapterError, match="listed as train and as test"):
        m.video_splits({"train_videos": [2], "excluded_videos": [2]})
    for bad in (0, 26, "5", 5.0, True):
        with pytest.raises(AdapterError, match="not a CATARACTS training video number"):
            m.video_splits({"train_videos": [bad]})
    with pytest.raises(AdapterError, match="train_videos is empty"):
        m.video_splits({"excluded_videos": [2]})
    assert m.video_splits({"train_videos": [30], "max_video": 30}) == {30: "train"}


def test_member_split_from_the_name_alone():
    s = {1: "train", 3: "train", 2: "test"}
    assert m.member_split("train01", s) == "train"
    assert m.member_split("train02", s) == "test"                     # CaDIS test video: never opened
    assert m.member_split("test01", s) == "test" and m.member_split("test25", s) == "test"
    for name in ("train04", "train1", "train001", "tray01", "train01_tray", "Train01", "micro_train01"):
        assert m.member_split(name, s) == "unknown", name


# ---- ground truth -----------------------------------------------------------------------------------------------------
def _write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(",".join(header) + "\n" + "".join(",".join([str(k + 1)] + [str(v) for v in r]) + "\n"
                                                      for k, r in enumerate(rows)))


def test_read_tool_csv_and_states(tmp_path):
    p = tmp_path / "train01.csv"
    cols = ["cotton", "Charleux canula", "micromanipulator"]
    _write_csv(p, ["Frame"] + cols, [(0, 0, 0), (1, 0, 0), (0, 1, 0.5), (1, 0, 1), (0, "1", "0")])
    tools, rows = m.read_tool_csv(p, set(cols))
    assert tools == cols and len(rows) == 5
    assert m.tool_states(tools, rows) == [m.NO_TOOL, "cotton", m.DISPUTED, m.SEVERAL, "Charleux canula"]
    with pytest.raises(AdapterError, match="missing \\['Mendez ring'\\]"):
        m.read_tool_csv(p, set(cols) | {"Mendez ring"})
    with pytest.raises(AdapterError, match="not in label_values \\['micromanipulator'\\]"):
        m.read_tool_csv(p, {"cotton", "Charleux canula"})
    _write_csv(p, ["Frame"] + cols, [(0, 0, 0), (2, 0, 0), (0.25, 0, 0)])
    with pytest.raises(AdapterError, match="outside 0 / 0.5 / 1"):
        m.read_tool_csv(p, set(cols))
    p.write_text("Frame,cotton\n1,0\n3,0\n")
    with pytest.raises(AdapterError, match="Frame '3' on row 3, expected 2"):
        m.read_tool_csv(p, {"cotton"})
    p.write_text("Frame,cotton\n1,0,1\n")
    with pytest.raises(AdapterError, match="has 3 fields"):
        m.read_tool_csv(p, {"cotton"})
    p.write_text("Index,cotton\n1,0\n")
    with pytest.raises(AdapterError, match="first column 'Index'"):
        m.read_tool_csv(p, {"cotton"})
    p.write_text("Frame,cotton\r\n1,1\r\n2,0\r\n\r\n")                  # CRLF and a trailing blank line are fine
    assert m.read_tool_csv(p, {"cotton"}) == (["cotton"], [["1"], ["0"]])


def test_read_step_csv(tmp_path):
    p = tmp_path / "train01.csv"
    p.write_text("Frame,Steps\n1,0\n2,3\n3,3\n")
    assert m.read_step_csv(p) == ["0", "3", "3"]
    p.write_text("Frame,Phase\n1,0\n")
    with pytest.raises(AdapterError, match="expected \\['Frame', 'Steps'\\]"):
        m.read_step_csv(p)
    p.write_text("")
    with pytest.raises(AdapterError, match="empty file"):
        m.read_step_csv(p)


def test_label_values_and_cap_checks():
    natives = {"cotton", "Charleux cannula"}
    lv = {"cotton": "cotton", "Charleux canula": "Charleux cannula", "x": None}
    assert m.check_label_values(lv, natives) == lv
    assert m.check_label_values({0: "cotton"}, natives) == {"0": "cotton"}
    with pytest.raises(AdapterError, match="non-natives \\['Charleux canula'\\]"):
        m.check_label_values({"Charleux canula": "Charleux canula"}, natives)
    with pytest.raises(AdapterError, match="empty"):
        m.check_label_values({}, natives)
    assert m.check_cap(None, natives) is None and m.check_cap(40, natives) == 40
    assert m.check_cap({"cotton": 3}, natives) == {"cotton": 3}
    for bad in (0, -1, True, 2.5, "40", {"knife": 3}, {"cotton": 0}):
        with pytest.raises(AdapterError, match="max_per_video"):
            m.check_cap(bad, natives)


# ---- sampling ---------------------------------------------------------------------------------------------------------
def test_pick_frames_grid_reasons_and_margin():
    # 10 frames per second: no tool 0-9, cotton 10-29, disputed 30-34, Charleux 35-49, several 50-59
    states = [m.NO_TOOL] * 10 + ["cotton"] * 20 + [m.DISPUTED] * 5 + ["Charleux canula"] * 15 + [m.SEVERAL] * 10
    native_of = {"cotton": "cotton", "Charleux canula": "Charleux cannula"}
    st = Counter()
    assert m.pick_frames(states, 10.0, 0.0, native_of, st) == [(1, 10, "cotton"), (2, 20, "cotton"),
                                                              (4, 40, "Charleux cannula")]
    assert st == Counter({"skip:no_tool": 1, "skip:disputed": 1, "skip:several_tools": 1})
    st = Counter()      # 0.5 s margin: frames 5-15 around frame 10 hold a change; frames 35-45 are all Charleux
    assert m.pick_frames(states, 10.0, 0.5, native_of, st) == [(2, 20, "cotton"), (4, 40, "Charleux cannula")]
    assert st["skip:near_boundary:cotton"] == 1 and "skip:near_boundary:Charleux cannula" not in st
    st = Counter()      # 0.6 s margin: frames 34-46 around frame 40 include the disputed frame 34
    assert m.pick_frames(states, 10.0, 0.6, native_of, st) == [(2, 20, "cotton")]
    assert st["skip:near_boundary:cotton"] == 1 and st["skip:near_boundary:Charleux cannula"] == 1
    # a non-integer rate: second s takes frame round(s * rate); the grid stops at the last frame
    picks = m.pick_frames(["a"] * 100, 29.19, 0.0, {"a": "A"}, Counter())
    assert [i for _, i, _ in picks] == [0, 29, 58, 88] and [s for s, _, _ in picks] == [0, 1, 2, 3]
    # the first and last frames are no transitions; unmapped and null values are counted under their reasons
    st = Counter()
    assert m.pick_frames(["3"] * 30, 10.0, 2.0, {"3": "Incision"}, st) == [(s, 10 * s, "Incision") for s in range(3)]
    st = Counter()
    assert m.pick_frames(["0"] * 10 + ["9"] * 10, 10.0, 0.0, {"0": None}, st, {"0": "skip:unused_label:Idle"}) == []
    assert st == Counter({"skip:unused_label:Idle": 1, "skip:unsampled_value:9": 1})
    assert m.pick_frames([], 10.0, 0.0, {}, Counter()) == [] and m.pick_frames(["a"], 0.0, 0.0, {"a": "A"}, Counter()) == []


def test_cap_per_class_keeps_evenly_spaced_picks():
    picks = [(s, 10 * s, "A") for s in range(10)] + [(s, 10 * s, "B") for s in range(10, 13)]
    st = Counter()
    got = m.cap_per_class(picks, 4, st)
    assert [s for s, _, lab in got if lab == "A"] == [1, 3, 6, 8] and [s for s, _, lab in got if lab == "B"] == [10, 11, 12]
    assert st == Counter({"skip:per_video_cap:A": 6}) and got == sorted(got)
    assert [s for s, _, _ in m.cap_per_class(picks, 1, Counter())] == [5, 11]
    assert m.cap_per_class(picks, None, Counter()) == picks
    got = m.cap_per_class(picks, {"B": 2}, Counter())                  # natives without a cap keep everything
    assert [s for s, _, lab in got if lab == "B"] == [10, 12] and sum(lab == "A" for _, _, lab in got) == 10


def _textured(base, seed, h=48, w=72):
    rng = np.random.default_rng(seed)
    return np.clip(np.asarray(base, np.float32) + rng.normal(0, 25, (h, w, 1)), 0, 255).astype(np.uint8)


def test_uninformative_frames(tmp_path):
    frames = {0: _textured((180, 110, 100), 0), 1: np.full((48, 72, 3), 250, np.uint8), 2: _textured((12, 10, 8), 2)}
    paths = {}
    for i, a in frames.items():
        paths[i] = tmp_path / f"{i}.png"
        Image.fromarray(a).save(paths[i])
    paths[7] = tmp_path / "missing.png"
    assert m.uninformative_frames(paths, {"min_lit": 0.5, "min_edge": 2.0}) == {1, 2}
    assert m.uninformative_frames(paths, {}) == set()


# ---- registry consistency ---------------------------------------------------------------------------------------------
def test_registry_entries_share_videos_frames_and_holdout():
    tool, step = _yaml("cataracts_tool"), _yaml("cataracts_step")
    for e, mode in ((tool, "tool"), (step, "step")):
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "cataracts" and a["mode"] == mode
        assert e["split"]["use"] == ["train"] and str(a["status"]).startswith("WRITTEN 2026-11-27")
        splits = m.video_splits(a)
        assert sorted(v for v, s in splits.items() if s == "train") == USABLE
        assert sorted(v for v, s in splits.items() if s == "test") == [2, 12, 19, 22] and sorted(splits) == list(range(1, 26))
        assert a["workers"] <= m.MAX_WORKERS and set(a.get("content_filter") or {}) in (set(), {"min_lit", "min_edge"})
        assert a["group_format"] == "Video{n}" and a["holdout_namespace"] == "insegcat_2_cadis"
        assert set(a["holdout_videos"]) == {5, 7, 16} and m.check_cap(a["max_per_video"], set())
    assert {k: tool["adapter_args"][k] for k in SHARED_ARGS} == {k: step["adapter_args"][k] for k in SHARED_ARGS}
    assert tool["adapter_args"]["ground_truth"] == "ground_truth/CATARACTS_2017/train_gt/{name}.csv"
    assert step["adapter_args"]["ground_truth"] == "ground_truth/CATARACTS_2020/train_gt/{name}.csv"


def test_tool_label_values_cover_the_csv_columns_one_to_one():
    e = _yaml("cataracts_tool")
    lv = m.check_label_values(e["adapter_args"]["label_values"], {lab["native"] for lab in e["labels"]})
    assert sorted(lv) == sorted(TOOL_COLUMNS) and len(set(lv.values())) == 21
    assert set(lv.values()) == {lab["native"] for lab in e["labels"]}                  # every registry tool, no merging
    assert {k: v for k, v in lv.items() if k != v} == {"Charleux canula": "Charleux cannula",
                                                       "hydrodissection canula": "hydrodissection cannula",
                                                       "Rycroft canula": "Rycroft cannula"}
    assert e["adapter_args"]["boundary_margin_s"] == 0 and not any(lab.get("use") is False for lab in e["labels"])


def test_step_label_values_follow_the_paper_numbering():
    e = _yaml("cataracts_step")
    natives = [lab["native"] for lab in e["labels"]]
    lv = m.check_label_values(e["adapter_args"]["label_values"], set(natives))
    assert sorted(lv, key=int) == [str(i) for i in range(19)] and len(set(lv.values())) == 19
    assert [lv[str(i)] for i in range(1, 19)] == natives[:18] and lv["0"] == "Idle" == natives[18]
    assert [lab["native"] for lab in e["labels"] if lab.get("use") is False] == ["Idle"]
    assert e["adapter_args"]["boundary_margin_s"] == 2.0


def _cadis():
    """{n: 'holdout' | 'train'} that insegcat_2_cadis gives CATARACTS training video n (official val counts as not
    trained), from its registry entry and core's hash, as its adapter does."""
    e = _yaml("insegcat_2_cadis")
    a = e["adapter_args"]
    assert "holdout_namespace" not in a and not (e["source"].get("download_group"))      # it hashes under its own id
    ctx = Context(e, Path("/x"), Path("/x"), a)
    val = {5, 7, 16}                                       # its official validation videos (split.official.val)
    assert "videos 5, 7, 16" in e["split"]["official"]["val"]
    return {n: "holdout" if (n in val or ctx.assign(f"Video{n}") == "holdout") else "train" for n in USABLE}, a


def test_every_video_takes_the_insegcat_2_cadis_side():
    cadis, cadis_args = _cadis()
    assert {n for n, s in cadis.items() if s == "holdout"} == {5, 7, 16, 25}
    assert set(cadis_args["test_videos"]) <= {2, 12, 19, 22}           # CaDIS test videos are excluded here
    for eid in ("cataracts_tool", "cataracts_step"):
        e = _yaml(eid)
        a = e["adapter_args"]
        assert a["holdout_frac"] == cadis_args["holdout_frac"]
        ctx = Context(e, Path("/x"), Path("/x"), a)
        got = {n: m.holdout_side(ctx, n, a["group_format"].format(n=n)) for n in USABLE}
        assert got == cadis, eid


@pytest.mark.skipif(not (CADIS_CACHE / "records.jsonl").exists(), reason="insegcat_2_cadis compact cache absent")
def test_holdout_matches_the_built_insegcat_2_cadis_cache():
    side = {}
    with open(CADIS_CACHE / "records.jsonl") as f:
        for line in f:
            r = json.loads(line)
            trained = r["split"] == "train" and r["official_split"] == "train"
            assert side.setdefault(r["group"], trained) == trained
    e = _yaml("cataracts_tool")
    ctx = Context(e, Path("/x"), Path("/x"), e["adapter_args"])
    assert sorted(side) == sorted(f"Video{n}" for n in USABLE)
    for n in USABLE:
        assert (m.holdout_side(ctx, n, f"Video{n}") == "train") == side[f"Video{n}"], n


@pytest.mark.skipif(not (RAW / "ground_truth").is_dir(), reason="CATARACTS raw ground truth absent")
def test_real_ground_truth_layout():
    tool, step = _yaml("cataracts_tool"), _yaml("cataracts_step")
    names = sorted(p.stem for p in (RAW / m.VIDEO_DIR).glob("*.mp4"))
    assert names == [f"train{n:02d}" for n in USABLE]
    for name in names:
        tools, rows = m.read_tool_csv(RAW / tool["adapter_args"]["ground_truth"].format(name=name), set(TOOL_COLUMNS))
        assert tools == TOOL_COLUMNS
        steps = m.read_step_csv(RAW / step["adapter_args"]["ground_truth"].format(name=name))
        assert len(steps) == len(rows) and set(steps) <= set(step["adapter_args"]["label_values"])


# ---- end to end on synthetic data -------------------------------------------------------------------------------------
H, W, FPS = 48, 64, 10
COLS = ["cotton", "Charleux canula", "micromanipulator"]
TOOL_LV = {"cotton": "cotton", "Charleux canula": "Charleux cannula", "micromanipulator": "micromanipulator"}
STEP_LV = {"0": "Idle", "3": "Incision", "5": "Capsulorhexis"}


def _level(i):
    return 10 + 4 * i


def _video(path, n_frames):
    import av
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=FPS)
        s.width, s.height, s.pix_fmt, s.bit_rate = W, H, "yuv420p", 20_000_000
        for i in range(n_frames):
            a = np.full((H, W, 3), _level(i), np.uint8)               # grey level encodes the frame index
            frame = av.VideoFrame.from_ndarray(a, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, FPS)
            for pkt in s.encode(frame):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


TOOL_ROWS = ([(0, 0, 0)] * 10 + [(1, 0, 0)] * 20 + [(0, 0.5, 0)] * 5 + [(0, 1, 0)] * 15 + [(1, 0, 1)] * 10)   # 60 frames
STEP_ROWS = [(0,)] * 15 + [(3,)] * 30 + [(5,)] * 15


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    root = tmp_path_factory.mktemp("cataracts")
    vids = root / "videos" / "micro"
    vids.mkdir(parents=True)
    t17, t20 = root / "ground_truth/CATARACTS_2017/train_gt", root / "ground_truth/CATARACTS_2020/train_gt"
    _video(vids / "train01.mp4", 60)
    _write_csv(t17 / "train01.csv", ["Frame"] + COLS, TOOL_ROWS)
    _write_csv(t20 / "train01.csv", ["Frame", "Steps"], STEP_ROWS)
    _video(vids / "train03.mp4", 30)
    _write_csv(t17 / "train03.csv", ["Frame"] + COLS, [(0, 0, 1)] * 30)
    _write_csv(t20 / "train03.csv", ["Frame", "Steps"], [(5,)] * 30)
    _video(vids / "train04.mp4", 20)
    _write_csv(t17 / "train04.csv", ["Frame"] + COLS, [(1, 0, 0)] * 25)          # 25 rows for 20 frames
    _write_csv(t20 / "train04.csv", ["Frame", "Steps"], [(3,)] * 25)
    for name in ("train02", "test01", "train26", "tray01"):                      # CaDIS test / test / unlisted / tray
        (vids / f"{name}.mp4").write_bytes(b"never opened")
        for d in (t17, t20):
            (d / f"{name}.csv").write_bytes(b"\xff never opened")
    (vids / "notes.txt").write_text("x")
    (root / "ground_truth/CATARACTS_2017/test_gt").mkdir(parents=True)
    (root / "ground_truth/CATARACTS_2017/test_gt/test01.csv").write_bytes(b"\xff never opened")
    return root


def _entry(mode, workers=1, **over):
    natives = ["cotton", "Charleux cannula", "micromanipulator"] if mode == "tool" else ["Incision", "Capsulorhexis", "Idle"]
    args = {"mode": mode, "train_videos": [1, 3, 4], "excluded_videos": [2], "max_video": 25,
            "ground_truth": ("ground_truth/CATARACTS_2017/train_gt/{name}.csv" if mode == "tool"
                             else "ground_truth/CATARACTS_2020/train_gt/{name}.csv"),
            "label_values": dict(TOOL_LV if mode == "tool" else STEP_LV),
            "boundary_margin_s": 0.0 if mode == "tool" else 0.5, "max_per_video": None, "frame_size": None,
            "jpeg_quality": 95, "decode_threads": 1, "workers": workers, "content_filter": None,
            "group_format": "Video{n}", "holdout_namespace": "toy", "holdout_frac": 0.0, "holdout_videos": [3], **over}
    labels = [{"native": n, **({"use": False} if n == "Idle" else {})} for n in natives]
    return {"id": f"cataracts_{mode}", "labels": labels, "split": {"use": ["train"]},
            "source": {"download_group": "cataracts"}, "adapter_args": args}, args


def _frame_index(path):
    level = float(np.asarray(Image.open(path).convert("L")).mean())
    return min(range(60), key=lambda i: abs(_level(i) - level))


@pytest.mark.parametrize("workers", [1, 2])
def test_tool_end_to_end(raw, workers):
    entry, args = _entry("tool", workers)
    ctx = Context(entry, raw, raw / "work", args)
    recs = list(m.iter_records(ctx))
    assert ctx.stats["skipped_split:test"] == 2 and ctx.stats["skipped_split:unknown"] == 2     # train02 + test01 / 26 + tray
    assert ctx.stats["skip:unexpected_file:videos/micro/notes.txt"] == 1 and ctx.stats["videos"] == 3
    assert ctx.stats["skip:gt_rows_vs_frames:train04"] == 1
    assert ctx.stats["skip:no_tool"] == 1 and ctx.stats["skip:disputed"] == 1 and ctx.stats["skip:several_tools"] == 1
    got = {r["relpath"]: r["labels"] for r in recs}
    assert got == {"videos/micro/train01.mp4#f000010": ["cotton"], "videos/micro/train01.mp4#f000020": ["cotton"],
                   "videos/micro/train01.mp4#f000040": ["Charleux cannula"],
                   "videos/micro/train03.mp4#f000000": ["micromanipulator"],
                   "videos/micro/train03.mp4#f000010": ["micromanipulator"],
                   "videos/micro/train03.mp4#f000020": ["micromanipulator"]}
    for r in recs:
        assert _frame_index(r["image"]) == int(r["relpath"][-6:]), r["relpath"]          # the labelled frame itself
        assert r["size"] == [W, H] and r["official_split"] == "train"
        assert r["group"] == f"Video{int(r['relpath'][18:20])}"
        assert Path(r["image"]).parent == raw / "_derived" / "frames_native" / r["relpath"][13:20]
    assert {r["group"]: r["split"] for r in recs} == {"Video1": "train", "Video3": "holdout"}
    assert list(m.iter_records(Context(entry, raw, raw / "work", args))) == recs


def test_step_end_to_end_shares_frames_and_skips_idle(raw):
    tool_entry, tool_args = _entry("tool")
    tool_recs = list(m.iter_records(Context(tool_entry, raw, raw / "work", tool_args)))
    shared = next(r["image"] for r in tool_recs if r["relpath"].endswith("train01.mp4#f000020"))
    before = Path(shared).stat().st_mtime_ns
    entry, args = _entry("step")
    ctx = Context(entry, raw, raw / "work", args)
    got = {r["relpath"]: r["labels"][0] for r in m.iter_records(ctx)}
    # train01: frames 0 and 10 are idle (use: false); 40 lies within 0.5 s of the change at 45; train03: step 5 throughout
    assert got == {"videos/micro/train01.mp4#f000020": "Incision", "videos/micro/train01.mp4#f000030": "Incision",
                   "videos/micro/train01.mp4#f000050": "Capsulorhexis", "videos/micro/train03.mp4#f000000": "Capsulorhexis",
                   "videos/micro/train03.mp4#f000010": "Capsulorhexis", "videos/micro/train03.mp4#f000020": "Capsulorhexis"}
    assert ctx.stats["skip:unused_label:Idle"] == 2 and ctx.stats["skip:near_boundary:Incision"] == 1
    assert Path(shared).stat().st_mtime_ns == before                         # the tool entry's frame is reused
    assert ctx.stats["frames_written"] == 2                                  # only train01 frames 30 and 50 are new


def test_cap_frame_size_and_holdout_hash(raw):
    entry, args = _entry("tool", max_per_video=1, frame_size=[32, 24], holdout_videos=[], holdout_frac=1.0)
    ctx = Context(entry, raw, raw / "work", args)
    recs = list(m.iter_records(ctx))
    assert {r["relpath"]: r["labels"][0] for r in recs} == {
        "videos/micro/train01.mp4#f000020": "cotton", "videos/micro/train01.mp4#f000040": "Charleux cannula",
        "videos/micro/train03.mp4#f000010": "micromanipulator"}
    assert ctx.stats["skip:per_video_cap:cotton"] == 1 and ctx.stats["skip:per_video_cap:micromanipulator"] == 2
    for r in recs:
        assert r["size"] == [32, 24] and Image.open(r["image"]).size == (32, 24)
        assert Path(r["image"]).parent.parent == raw / "_derived" / "frames_32x24"
        assert r["split"] == "holdout"                                       # holdout_frac 1.0 under the namespace
    ns = Context({"id": "toy"}, raw, raw, {"holdout_frac": 0.5})
    entry, args = _entry("tool", holdout_videos=[], holdout_frac=0.5)
    sides = {r["group"]: r["split"] for r in m.iter_records(Context(entry, raw, raw / "work", args))}
    assert sides == {g: ns.assign(g) for g in ("Video1", "Video3")}


def test_use_false_and_null_values_are_never_sampled(raw):
    entry, args = _entry("tool", label_values={**TOOL_LV, "micromanipulator": None})
    entry["labels"] = [{"native": "cotton"}, {"native": "Charleux cannula", "use": False}, {"native": "micromanipulator"}]
    ctx = Context(entry, raw, raw / "work", args)
    got = {r["relpath"]: r["labels"][0] for r in m.iter_records(ctx)}
    assert set(got.values()) == {"cotton"} and len(got) == 2
    assert ctx.stats["skip:unused_label:Charleux cannula"] == 1 and ctx.stats["skip:null_label:micromanipulator"] == 3


def test_bad_ground_truth_stops_the_run_before_decoding(tmp_path):
    for mode, rows in (("tool", [(0, 0, 2)] * 5), ("step", [(7,)] * 5)):
        bad = tmp_path / mode
        (bad / "videos" / "micro").mkdir(parents=True)
        (bad / "videos" / "micro" / "train01.mp4").write_bytes(b"not decoded: the check runs first")
        entry, args = _entry(mode, train_videos=[1])
        gt = bad / args["ground_truth"].format(name="train01")
        _write_csv(gt, ["Frame"] + (COLS if mode == "tool" else ["Steps"]), rows)
        with pytest.raises(AdapterError, match="outside 0 / 0.5 / 1" if mode == "tool" else "step ids outside label_values"):
            list(m.iter_records(Context(entry, bad, bad / "work", args)))
        assert not (bad / "_derived").exists()


def test_rejects_bad_args(raw):
    entry, args = _entry("tool")
    for over, msg in (({"mode": "phase"}, "unknown mode"), ({"holdout_namespace": None}, "holdout_namespace"),
                      ({"group_format": ""}, "group_format"), ({"ground_truth": None}, "ground_truth"),
                      ({"max_per_video": 0}, "max_per_video"), ({"frame_size": [32]}, "frame_size"),
                      ({"content_filter": {"min_lit": 0.5}}, "content_filter"),
                      ({"label_values": {**TOOL_LV, "cotton": "swab"}}, "non-natives"),
                      ({"train_videos": [1, 2]}, "listed as train and as test"),
                      ({"train_videos": [26]}, "not a CATARACTS training video number")):
        with pytest.raises(AdapterError, match=msg):
            list(m.iter_records(Context(entry, raw, raw / "work", {**args, **over})))
    with pytest.raises(AdapterError, match="holdout_videos"):
        list(m.iter_records(Context(entry, raw, raw / "work", {k: v for k, v in args.items() if k != "holdout_videos"})))
