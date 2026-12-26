"""Cataract-101 (cataract101_phase) on a synthetic release: intervals from starting points, sampling inside the margins, the
side shared with insegcat_1, and the guards on tables and files."""
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest
import yaml

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import cataract101 as m
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "cataract101_phase.yaml").read_text())
FPS, FRAMES = 5, 100                                           # 20 s per synthetic video


def _video(path):
    import av
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=Fraction(FPS))
        s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
        rng = np.random.default_rng(0)
        for _ in range(FRAMES):
            for pkt in s.encode(av.VideoFrame.from_ndarray(rng.integers(60, 255, (48, 64, 3), dtype=np.uint8), "rgb24")):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


@pytest.fixture
def release(tmp_path):
    root = tmp_path / "raw" / "cataract-101"
    (root / "videos").mkdir(parents=True)
    names = [lab["native"] for lab in ENTRY["labels"]]
    (root / "phases.csv").write_text("Phase;Meaning\n" + "".join(f"{i};{n}\n" for i, n in enumerate(names, 1)))
    (root / "videos.csv").write_text("VideoID;Frames;FPS;Surgeon;Experience\r\n"
                                     + "".join(f"{v};{FRAMES};{FPS};1;1\r\n" for v in (801, 280)))
    (root / "annotations.csv").write_text("VideoID;FrameNo;Phase\r\n" + "".join(
        f"{v};{f};{p}\r\n" for v in (801, 280) for f, p in ((10, 1), (35, 2), (45, 2), (70, 3))))
    for v in (801, 280):
        _video(root / "videos" / f"case_{v}.mp4")
    return tmp_path / "raw"


def _ctx(raw):
    a = {**ENTRY["adapter_args"], "expected_videos": 2, "boundary_margin_s": 1.0, "end_trim_s": 2, "workers": 1,
         "phase_stride_s": {lab["native"]: 1 for lab in ENTRY["labels"]}, "content_filter": {}, "max_green_minus_red": 300}
    return Context(ENTRY, raw, raw.parent / "work", a, Counter())


def test_intervals_join_repeats_and_trim_the_end():
    got = m.intervals([(10, "A"), (35, "B"), (45, "B"), (70, "C")], 100, 5, 2)
    assert got == [(2.0, 7.0, "A"), (7.0, 14.0, "B"), (14.0, 18.0, "C")]
    assert m.intervals([(95, "A")], 100, 5, 5) == [(19.0, 19.0, "A")]            # never reversed
    for bad in ([], [(5, "A"), (5, "B")], [(100, "A")]):
        with pytest.raises(AdapterError):
            m.intervals(bad, 100, 5, 2)


def test_end_to_end(release):
    recs = list(m.iter_records(_ctx(release)))
    by = {g: [(int(r["relpath"][-5:]), r["labels"][0]) for r in recs if r["group"] == g] for g in ("case280", "case801")}
    n = [lab["native"] for lab in ENTRY["labels"]][:3]
    want = [(s, n[0]) for s in range(3, 6)] + [(s, n[1]) for s in range(9, 13)] + [(s, n[2]) for s in range(16, 18)]
    assert by["case280"] == by["case801"] == want
    assert {(r["group"], r["split"]) for r in recs} == {("case280", "train"), ("case801", "holdout")}
    assert all(r["size"] == [64, 48] and r["official_split"] == "train" for r in recs)


def test_same_side_as_insegcat_1():
    other = yaml.safe_load((DATASETS / "insegcat_1.yaml").read_text())
    a = ENTRY["adapter_args"]
    assert (other["source"].get("download_group") or other["id"]) == a["holdout_namespace"]
    theirs = Context(other, None, None, other["adapter_args"])
    ours = Context({"id": a["holdout_namespace"]}, None, None, a)
    for v in range(269, 940):
        g = theirs.group(f"case{v}_00100.png")
        assert g == f"case{v}" and theirs.assign(g) == ours.assign(g)


def test_out_of_view_filter(release):
    from PIL import Image
    ctx = _ctx(release)
    first = next(m.iter_records(ctx))
    Image.new("RGB", (64, 48), (60, 90, 60)).save(first["image"], quality=95)            # a drape-like green frame
    assert m.green_minus_red(first["image"]) > 25
    ctx = _ctx(release)
    ctx.args["max_green_minus_red"] = 20
    got = {r["relpath"] for r in m.iter_records(ctx)}
    assert first["relpath"] not in got and got and sum(v for k, v in ctx.stats.items() if "out_of_view" in k) == 1


@pytest.mark.parametrize("name,old,new", [("phases.csv", "Rhexis", "Other"), ("annotations.csv", ";70;3", ";70;77"),
                                          ("annotations.csv", "FrameNo", "Frame"), ("videos.csv", "280;", "281;")])
def test_guards(release, name, old, new):
    p = release / "cataract-101" / name
    p.write_text(p.read_text().replace(old, new))
    with pytest.raises(AdapterError):
        list(m.iter_records(_ctx(release)))
