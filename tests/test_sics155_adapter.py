import hashlib
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import sics155 as m

DATASETS = Path(__file__).resolve().parent.parent / "data_engine" / "registry" / "datasets"
MAPPING_TEXT = "0 background\n1 peritomy\n2 cautery\n3 tunnel_suture\n"


def _yaml(eid="sics155_phase"):
    return yaml.safe_load((DATASETS / f"{eid}.yaml").read_text())


# ---- splits -----------------------------------------------------------------------------------------------------------
def test_listed_splits_guards():
    a = {"train_videos": ["BN_0001", "SD_0255"], "val_videos": ["BL_0102"], "test_videos_known": ["BN_0011"]}
    assert m.listed_splits(a) == {"BN_0001": "train", "SD_0255": "train", "BL_0102": "val", "BN_0011": "test"}
    with pytest.raises(AdapterError, match="listed as train and as test"):
        m.listed_splits({"train_videos": ["BN_0001"], "test_videos_known": ["BN_0001"]})
    for bad in ("BN_001", "XX_0001", "BN_00011", "bn_0001", "BN-0001"):
        with pytest.raises(AdapterError, match="not a SICS-155 video ID"):
            m.listed_splits({"train_videos": [bad]})
    with pytest.raises(AdapterError, match="train_videos is empty"):
        m.listed_splits({"val_videos": ["BL_0102"]})


def test_member_split_needs_train_folder_and_train_id():
    s = {"BN_0001": "train", "BL_0102": "val", "BN_0011": "test"}
    assert m.member_split("train", "BN_0001", s) == "train"
    assert m.member_split("train", "BL_0102", s) == "val"            # a validation ID inside train/: never opened
    assert m.member_split("train", "BN_0011", s) == "test"
    assert m.member_split("val", "BN_0001", s) == "val"              # a training ID in another folder: not train
    assert m.member_split("test", "BN_0001", s) == "test"
    assert m.member_split("train", "SD_0999", s) == "unknown"         # not listed: never opened
    assert m.member_split("extra", "BN_0001", s) == "unknown"


# ---- labels -----------------------------------------------------------------------------------------------------------
def test_read_mapping(tmp_path):
    p = tmp_path / "mapping.txt"
    p.write_text(MAPPING_TEXT)
    md5 = hashlib.md5(MAPPING_TEXT.encode()).hexdigest()
    assert m.read_mapping(p, md5) == ["background", "peritomy", "cautery", "tunnel_suture"]
    assert m.read_mapping(p) == m.read_mapping(p, None)
    with pytest.raises(AdapterError, match="not the approved"):
        m.read_mapping(p, "0" * 32)
    for bad in ("0 background\n2 peritomy\n", "0 background\n1 two words\n", "x background\n", "0 a\n1 a\n"):
        p.write_text(bad)
        with pytest.raises(AdapterError):
            m.read_mapping(p)


def test_read_phase_file_variants(tmp_path):
    p = tmp_path / "gt.txt"
    cases = {
        "peritomy\ncautery\ncautery\n": (["peritomy", "cautery", "cautery"], {}),
        "peritomy\r\ncautery \n": (["peritomy", "cautery"], {}),
        "Frame level recognition\nperitomy\ncautery\n": (["peritomy", "cautery"], {"gt:header_line_dropped": 1}),
        "peritomy cautery  cautery\n": (["peritomy", "cautery", "cautery"], {"gt:single_line_split": 1}),
        "peritomy\ncautery\n\n": (["peritomy", "cautery"], {"gt:trailing_empty_line_dropped": 1}),
        "peritomy\n\ncautery\n": (["peritomy", "", "cautery"], {}),       # an inner blank line stays (unknown string)
    }
    for text, (want, stats) in cases.items():
        p.write_text(text)
        st = Counter()
        assert m.read_phase_file(p, st) == want, text
        assert st == Counter(stats), text


def test_label_values_and_string_check():
    mapping = ["background", "peritomy", "cautery", "tunnel_suture"]
    lv = {"background": None, "peritomy": "peritomy", "cautery": "cautery", "tunnel_suture": "tunnel_suture"}
    natives = {"background", "peritomy", "cautery", "tunnel_suture"}
    assert m.check_label_values(lv, mapping, natives) == lv
    with pytest.raises(AdapterError, match="missing \\['tunnel_suture'\\]"):
        m.check_label_values({k: v for k, v in lv.items() if k != "tunnel_suture"}, mapping, natives)
    with pytest.raises(AdapterError, match="not in it \\['conjunctival_cautery'\\]"):
        m.check_label_values({**lv, "conjunctival_cautery": "cautery"}, mapping, natives)
    with pytest.raises(AdapterError, match="non-natives"):
        m.check_label_values({**lv, "cautery": "diathermy"}, mapping, natives)
    m.check_strings(Counter({"peritomy": 5, "background": 2}), mapping)
    with pytest.raises(AdapterError, match="'conjunctival_cautery' x3"):
        m.check_strings(Counter({"peritomy": 5, "conjunctival_cautery": 3}), mapping)


def test_whole_second_strides():
    assert m.whole_second_strides({"A": 2, "B": 1}, ["A", "B"]) == {"A": 2, "B": 1}
    assert m.whole_second_strides({"A": 2, "B": 1}, ["A"], ["A", "B"]) == {"A": 2, "B": 1}   # B mapped, not sampled
    assert m.whole_second_strides({"A": 2}, ["A"], ["A", "B"]) == {"A": 2}
    for bad in ({"A": 2}, {"A": 2, "B": 1, "C": 1}, {"A": 0, "B": 1}, {"A": 1.5, "B": 1}, {"A": True, "B": 1}):
        with pytest.raises(AdapterError):
            m.whole_second_strides(bad, ["A", "B"])
    with pytest.raises(AdapterError, match="unknown classes \\['C'\\]"):
        m.whole_second_strides({"A": 2, "C": 1}, ["A"], ["A", "B"])


LV = {"background": None, "peritomy": "peritomy", "cautery": "cautery", "tunnel_suture": "tunnel_suture"}


def test_pick_seconds_strides_margin_and_background():
    # 10 lines per second: background 0-1.9 s, peritomy 2-5.9 s, cautery 6-9.9 s, background 10-10.9 s
    phases = ["background"] * 20 + ["peritomy"] * 40 + ["cautery"] * 40 + ["background"] * 10
    st = Counter()
    picks = m.pick_seconds(phases, 10.0, 11.0, LV, {"peritomy": 1, "cautery": 2, "tunnel_suture": 1}, 1.0, st)
    # 2 s and 6 s lie on transitions, 5 s and 9 s within 1 s of the next one (lines 60 and 100)
    assert picks == [(3, "peritomy"), (4, "peritomy"), (8, "cautery")]
    assert st == Counter({"skip:near_phase_boundary:peritomy": 2, "skip:near_phase_boundary:cautery": 1})
    st = Counter()
    picks = m.pick_seconds(phases, 10.0, 11.0, LV, {"peritomy": 1, "cautery": 1, "tunnel_suture": 1}, 0.0, st)
    assert picks == [(s, "peritomy") for s in range(2, 6)] + [(s, "cautery") for s in range(6, 10)] and not st
    # the first and last lines are no transitions; the horizon is min(duration, lines / fps)
    one = ["cautery"] * 50
    assert m.pick_seconds(one, 10.0, 99.0, LV, {"peritomy": 1, "cautery": 1, "tunnel_suture": 1}, 1.0,
                          Counter()) == [(s, "cautery") for s in range(5)]
    assert m.pick_seconds(one, 10.0, 2.5, LV, {"peritomy": 1, "cautery": 1, "tunnel_suture": 1}, 1.0,
                          Counter()) == [(0, "cautery"), (1, "cautery"), (2, "cautery")]
    with pytest.raises(KeyError):                                           # unchecked strings never pass silently
        m.pick_seconds(["conjunctival_cautery"] * 20, 10.0, 2.0, LV, {"cautery": 1}, 0.0, Counter())


def test_pick_seconds_line_of_a_second_at_15_fps():
    phases = ["peritomy"] * 22 + ["cautery"] * 23          # line 15 s: 1 s -> line 15 peritomy, 2 s -> line 30 cautery
    picks = m.pick_seconds(phases, 15.0, 3.0, LV, {"peritomy": 1, "cautery": 1, "tunnel_suture": 1}, 0.0, Counter())
    assert picks == [(0, "peritomy"), (1, "peritomy"), (2, "cautery")]


def test_due_targets():
    targets = [1.0, 2.0, 2.01, 5.0]
    assert m.due_targets(targets, 0, 0.96, 1 / 30) == 0
    assert m.due_targets(targets, 0, 0.97, 1 / 30) == 1                    # the frame nearest to 1.0 s at 15 fps
    assert m.due_targets(targets, 1, 2.0, 1 / 30) == 3 and m.due_targets(targets, 3, 9.0, 1 / 30) == 4


def _textured(base, seed, h=48, w=72):
    rng = np.random.default_rng(seed)
    return np.clip(np.asarray(base, np.float32) + rng.normal(0, 25, (h, w, 1)), 0, 255).astype(np.uint8)


def test_uninformative_frames(tmp_path):
    frames = {0: _textured((180, 110, 100), 0), 1: np.full((48, 72, 3), 250, np.uint8), 2: _textured((12, 10, 8), 2)}
    paths = {}
    for s, a in frames.items():
        paths[s] = tmp_path / f"{s}.png"
        Image.fromarray(a).save(paths[s])
    paths[7] = tmp_path / "missing.png"
    assert m.uninformative_frames(paths, {"min_lit": 0.5, "min_edge": 2.0}) == {1, 2}
    assert m.uninformative_frames(paths, {}) == set()


# ---- registry consistency ---------------------------------------------------------------------------------------------
def test_registry_entry_lists_values_and_strides():
    e = _yaml()
    a = e["adapter_args"]
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "sics155" and a["mode"] == "phase"
    assert e["split"]["use"] == ["train"] and a["holdout_namespace"] == "sics155"
    splits = m.listed_splits(a)
    assert Counter(splits.values()) == Counter({"train": 100, "test": 23, "val": 15})
    assert Counter(v[:2] for v, s in splits.items() if s == "train") == Counter({"BN": 44, "SD": 29, "BL": 27})
    natives = {lab["native"] for lab in e["labels"]}
    mapping = ["background", "peritomy", "cautery", "scleral_groove", "incision", "tunnel", "sideport",
               "AB_injection_and_wash", "OVD_injection", "capsulorrhexis", "main_incision_entry", "hydroprocedure",
               "nucleus_prolapse", "nucleus_delivery", "cortical_wash", "OVD_IOL_insertion", "OVD_wash",
               "stromal_hydration", "tunnel_suture"]                     # mapping.txt, md5 8d337f55763c77d054dd90e7e1d18524
    lv = m.check_label_values(a["label_values"], mapping, natives)
    assert lv["background"] is None and all(lv[k] == k for k in mapping[1:])    # identity: no merging or renaming
    assert {lab["native"] for lab in e["labels"] if lab.get("use", True)} == set(a["phase_stride_s"]) == set(mapping[1:])
    m.whole_second_strides(a["phase_stride_s"], sorted(set(mapping[1:])))
    md5 = next(r["md5"] for r in e["source"]["download"] if r["filename"] == "mapping.txt")
    assert a["mapping_md5"] == md5 == "8d337f55763c77d054dd90e7e1d18524"
    assert a["workers"] <= m.MAX_WORKERS and a["gt_fps"] == 15 and a["crop_top_px"] == 44
    assert set(a.get("content_filter") or {}) in (set(), {"min_lit", "min_edge"})
    ctx = Context(e, Path("/x"), Path("/x"), a)
    assert all(ctx.group(f"train/videos/{v}.mp4#s00010") == v for v in splits)


def test_holdout_is_keyed_by_the_download_group():
    e = _yaml()
    a = e["adapter_args"]
    ctx = Context(e, Path("/x"), Path("/x"), a)
    ns = Context({"id": a["holdout_namespace"]}, Path("/x"), Path("/x"), a)
    train = [v for v, s in m.listed_splits(a).items() if s == "train"]
    assert [ctx.assign(v) for v in train] == [ns.assign(v) for v in train]
    assert 0 < sum(ctx.assign(v) == "holdout" for v in train) < 20


# ---- end to end on synthetic data -------------------------------------------------------------------------------------
H, W, FPS = 48, 72, 15


def _video(path, seconds, fps=FPS):
    import av
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=fps)
        s.width, s.height, s.pix_fmt, s.bit_rate = W, H, "yuv420p", 20_000_000
        for i in range(int(seconds * fps)):
            level = 40 + 20 * (i // fps) % 200          # grey level of the lower-left patch encodes the second
            a = _textured((min(255, level + 60), level, max(0, level - 20)), i, H, W)
            a[:8, :] = 255                               # top band: cropped by crop_top_px
            a[-10:, :10] = level
            frame = av.VideoFrame.from_ndarray(a, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, fps)
            for pkt in s.encode(frame):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


def _gt(path, phases):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{p}\n" for p in phases))


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    root = tmp_path_factory.mktemp("sics155")
    (root / "_downloads").mkdir()
    (root / "_downloads" / "mapping.txt").write_text(MAPPING_TEXT)
    vids = root / "train" / "videos"
    vids.mkdir(parents=True)
    _video(vids / "BN_0001.mp4", 8)
    _gt(root / "train" / "groundTruth" / "BN_0001.txt",
        ["background"] * 15 + ["peritomy"] * 45 + ["cautery"] * 30 + ["tunnel_suture"] * 30)        # 8 s at 15 fps
    _video(vids / "SD_0255.mp4", 4)
    _gt(root / "train" / "groundTruth" / "SD_0255.txt", ["tunnel_suture"] * 60)
    _video(vids / "BL_0101.mp4", 4)
    _gt(root / "train" / "groundTruth" / "BL_0101.txt", ["cautery"] * 30)    # 30 lines for 4 s: rate mismatch
    for vid in ("BL_0102", "BN_0011", "SD_0999"):                              # validation / test / unlisted: never opened
        (vids / f"{vid}.mp4").write_bytes(b"never opened")
        (root / "train" / "groundTruth" / f"{vid}.txt").write_bytes(b"\xff never opened")
    (root / "val" / "videos").mkdir(parents=True)
    (root / "val" / "videos" / "BN_0001.mp4").write_bytes(b"never opened")
    (vids / "notes.txt").write_text("x")
    (root / "train" / "train_annotations.csv").write_text("not read\n")
    return root


def _entry(workers=1, **over):
    natives = ["background", "peritomy", "cautery", "tunnel_suture"]
    args = {"mode": "phase", "train_videos": ["BN_0001", "SD_0255", "BL_0101"], "val_videos": ["BL_0102"],
            "test_videos_known": ["BN_0011"], "group_from": r"re:(?P<g>(?:BL|BN|SD)_\d{4})",
            "holdout_namespace": "sics155", "mapping": "_downloads/mapping.txt",
            "mapping_md5": hashlib.md5(MAPPING_TEXT.encode()).hexdigest(), "label_values": dict(LV),
            "gt_fps": 15, "max_rate_diff": 0.01, "phase_stride_s": {"peritomy": 1, "cautery": 1, "tunnel_suture": 2},
            "boundary_margin_s": 0.0, "crop_top_px": 8, "jpeg_quality": 95, "decode_threads": 1, "content_filter": None,
            "workers": workers, **over}
    return {"id": "sics155_phase", "labels": [{"native": n} for n in natives], "split": {"use": ["train"]},
            "source": {"download_group": "sics155"}, "adapter_args": args}, args


@pytest.mark.parametrize("workers", [1, 2])
def test_phase_end_to_end(raw, workers):
    entry, args = _entry(workers)
    ctx = Context(entry, raw, raw / "work", args)
    recs = list(m.iter_records(ctx))
    assert ctx.stats["skipped_split:val"] == 2 and ctx.stats["skipped_split:test"] == 1
    assert ctx.stats["skipped_split:unknown"] == 1 and ctx.stats["skip:unexpected_file:train/videos/notes.txt"] == 1
    assert ctx.stats["skip:gt_rate_mismatch"] == 1 and ctx.stats["videos"] == 3
    got = {r["relpath"]: r["labels"] for r in recs}
    assert got == {"train/videos/BN_0001.mp4#s00001": ["peritomy"], "train/videos/BN_0001.mp4#s00002": ["peritomy"],
                   "train/videos/BN_0001.mp4#s00003": ["peritomy"], "train/videos/BN_0001.mp4#s00004": ["cautery"],
                   "train/videos/BN_0001.mp4#s00005": ["cautery"], "train/videos/BN_0001.mp4#s00006": ["tunnel_suture"],
                   "train/videos/SD_0255.mp4#s00000": ["tunnel_suture"],
                   "train/videos/SD_0255.mp4#s00002": ["tunnel_suture"]}
    levels = {s: 40 + 20 * s % 200 for s in range(8)}
    for r in recs:
        im = np.asarray(Image.open(r["image"]).convert("RGB"))
        assert im.shape[:2] == (H - 8, W) and r["size"] == [W, H - 8]          # the top band is cropped
        assert im[:4].mean() < 240                                             # ... and gone
        corner = float(im[-8:, :8, 1].mean())
        assert min(levels, key=lambda s: abs(levels[s] - corner)) == int(r["relpath"][-5:]), (r["relpath"], corner)
        assert r["group"] == r["relpath"].split("/")[-1][:7] and r["official_split"] == "train"
        assert r["split"] == Context({"id": "sics155"}, raw, raw, args).assign(r["group"])
        assert Path(r["image"]).parent == raw / "_derived" / "frames_crop8" / r["group"]
    first = Path(recs[0]["image"]).stat().st_mtime_ns
    assert list(m.iter_records(Context(entry, raw, raw / "work", args))) == recs
    assert Path(recs[0]["image"]).stat().st_mtime_ns == first                  # cached frames are not rewritten


def test_phase_use_false_label_is_never_sampled(raw):
    entry, args = _entry()
    entry["labels"] = [{"native": n, **({"use": False} if n in ("background", "tunnel_suture") else {})}
                       for n in ("background", "peritomy", "cautery", "tunnel_suture")]
    ctx = Context(entry, raw, raw / "work", args)
    got = {r["relpath"]: r["labels"][0] for r in m.iter_records(ctx)}
    assert set(got.values()) == {"peritomy", "cautery"} and len(got) == 5
    args = {**args, "phase_stride_s": {"peritomy": 1, "cautery": 1}}       # no stride needed for an unused label
    assert {r["relpath"]: r["labels"][0] for r in m.iter_records(Context(entry, raw, raw / "work", args))} == got


def test_phase_margin_and_unknown_strings_stop_the_run(raw, tmp_path):
    entry, args = _entry(boundary_margin_s=1.0)
    ctx = Context(entry, raw, raw / "work", args)
    got = {r["relpath"]: r["labels"][0] for r in m.iter_records(ctx)}
    # BN_0001 changes at lines 15, 60 and 90 (1, 4 and 6 s): only 2 s lies a full second from every change
    assert got == {"train/videos/BN_0001.mp4#s00002": "peritomy", "train/videos/SD_0255.mp4#s00000": "tunnel_suture",
                   "train/videos/SD_0255.mp4#s00002": "tunnel_suture"}
    assert ctx.stats["skip:near_phase_boundary:peritomy"] == 2 and ctx.stats["skip:near_phase_boundary:cautery"] == 2
    assert ctx.stats["skip:near_phase_boundary:tunnel_suture"] == 1
    bad = tmp_path / "bad"
    (bad / "_downloads").mkdir(parents=True)
    (bad / "_downloads" / "mapping.txt").write_text(MAPPING_TEXT)
    (bad / "train" / "videos").mkdir(parents=True)
    (bad / "train" / "videos" / "BN_0001.mp4").write_bytes(b"not decoded: the check runs first")
    _gt(bad / "train" / "groundTruth" / "BN_0001.txt", ["peritomy"] * 10 + ["conjunctival_cautery"] * 5)
    entry, args = _entry()
    with pytest.raises(AdapterError, match="'conjunctival_cautery' x5"):
        list(m.iter_records(Context(entry, bad, bad / "work", args)))
    assert not (bad / "_derived").exists()


def test_phase_rejects_bad_args(raw):
    entry, args = _entry()
    for over, msg in (({"mode": "tool"}, "unknown mode"), ({"gt_fps": None}, "gt_fps"),
                      ({"mapping_md5": "0" * 32}, "not the approved"),
                      ({"phase_stride_s": {"peritomy": 1}}, "classes without a stride"),
                      ({"label_values": {**LV, "tunnel_suture": "x"}}, "non-natives"),
                      ({"content_filter": {"min_lit": 0.5}}, "content_filter"),
                      ({"train_videos": ["BL_0102"]}, "listed as train and as val")):
        with pytest.raises(AdapterError, match=msg):
            list(m.iter_records(Context(entry, raw, raw / "work", {**args, **over})))
