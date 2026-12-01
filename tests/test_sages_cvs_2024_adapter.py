"""SAGES CVS Challenge 2024 (sages_cvs_2024_*): frame.csv parsing and guards, the mode-of-three consensus, frame extraction
by pts index, the end-to-end adapter on a synthetic release (two clips, metadata, no test folder; a test folder raises),
the allow-list builder's rule on a synthetic listing, and the three registry entries."""
import copy
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import sages_cvs_2024 as m
from data_engine.fetch_lists import sages_cvs_2024_allow as A
from data_engine.registry.ledger import DATASETS

IDS = ("two_structures", "hepatocystic_triangle", "cystic_plate")
E = {k: yaml.safe_load((DATASETS / f"sages_cvs_2024_{k}.yaml").read_text()) for k in IDS}
CLIP_A = "0a2bffca-9ac9-496a-8cc5-06c8a9684fbf"
CLIP_B = "f63b6fd5-f0ca-492f-a3d0-34c8821a906c"
W, H, N = 64, 48, 320                    # 320 frames at 30 fps; annotated frames 0, 150 and 300


def _level(i):
    """Grey level of synthetic frame i: neighbouring frames differ by >= 37 levels."""
    return 40 + (i * 37) % 176


def _video(path, n=N, make=None, rate=30):
    import av
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=rate)
        s.width, s.height, s.pix_fmt = W, H, "yuv420p"
        for i in range(n):
            arr = make(i) if make else np.full((H, W, 3), _level(i), np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, rate)
            for pkt in s.encode(frame):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


def _frame_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(",".join(m.HEADER) + "\n" + "".join(",".join(str(x) for x in r) + "\n" for r in rows))


def test_header_names_all_criteria_and_raters():
    assert m.HEADER == ["frame_id", "c1_rater1", "c1_rater2", "c1_rater3", "c2_rater1", "c2_rater2", "c2_rater3",
                        "c3_rater1", "c3_rater2", "c3_rater3"]


def test_read_frame_csv_and_guards(tmp_path):
    p = tmp_path / "frame.csv"
    _frame_csv(p, [[0, 1, 1, 0, 0, 0, 0, 1, 0, 0], [150, 0, 0, 0, 1, 1, 1, 0, 1, 1]])
    assert m.read_frame_csv(p) == [(0, {1: (1, 1, 0), 2: (0, 0, 0), 3: (1, 0, 0)}),
                                   (150, {1: (0, 0, 0), 2: (1, 1, 1), 3: (0, 1, 1)})]
    for bad_rows, msg in (([[0, 2, 0, 0, 0, 0, 0, 0, 0, 0]], "vote other than"),
                          ([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 1, 1, 1, 0, 0, 0, 0, 0, 0]], "occurs twice"),
                          ([[-5, 0, 0, 0, 0, 0, 0, 0, 0, 0]], "non-negative integer"),
                          ([[0, 0, 0]], "fields")):
        _frame_csv(p, bad_rows)
        with pytest.raises(AdapterError, match=msg):
            m.read_frame_csv(p)
    p.write_text("frame_id,c1_rater1\n0,1\n")
    with pytest.raises(AdapterError, match="header"):
        m.read_frame_csv(p)


def test_consensus_is_the_mode_of_three_votes():
    assert [m.consensus(v) for v in [(0, 0, 0), (1, 0, 0), (0, 1, 1), (1, 1, 1)]] == [("0", 0), ("0", 1), ("1", 2), ("1", 3)]


def test_read_metadata(tmp_path):
    p = tmp_path / "metadata.csv"
    p.write_text(f"video_name,icg,ioc,robotic,country,device\n{CLIP_A},1,0,0,3,7\n{CLIP_B},,1,1,2,\n")
    assert m.read_metadata(p) == {CLIP_A: {"icg": 1, "ioc": 0, "robotic": 0}, CLIP_B: {"icg": None, "ioc": 1, "robotic": 1}}
    assert m.read_metadata(tmp_path / "missing.csv") == {}


def test_extract_frames_writes_the_frame_of_each_index(tmp_path):
    video = tmp_path / "clip.mp4"
    _video(video)
    wanted = {f: tmp_path / "out" / f"f{f:06d}.jpg" for f in (0, 150, 151, 300, 319, 400)}    # 400: past the end
    st = Counter()
    m.extract_frames(video, wanted, 30, 95, 1, st)
    assert st["frames_written"] == 5 and st["frames_not_decoded"] == 1 and not wanted[400].exists()
    for f in (0, 150, 151, 300, 319):
        mean = float(np.asarray(Image.open(wanted[f]).convert("L"), dtype=np.float32).mean())
        assert abs(mean - _level(f)) < 8, (f, mean)                 # the frame of index f, not a neighbour
    before = wanted[150].stat().st_mtime_ns
    m.extract_frames(video, {150: wanted[150]}, 30, 95, 1, st)       # existing JPEGs are not rewritten
    assert wanted[150].stat().st_mtime_ns == before and st["frames_written"] == 5
    other = tmp_path / "clip25.mp4"
    _video(other, n=10, rate=25)
    with pytest.raises(AdapterError, match="expected 30"):
        m.extract_frames(other, {0: tmp_path / "x.jpg"}, 30, 95, 1, Counter())


def test_is_blank(tmp_path):
    black, scene = tmp_path / "black.jpg", tmp_path / "scene.jpg"
    Image.fromarray(np.zeros((H, W, 3), np.uint8)).save(black)
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (H, W, 3), dtype=np.uint8)).save(scene)
    cfg = {"max_mean": 8, "max_std": 4}
    assert m.is_blank(black, cfg) and not m.is_blank(scene, cfg) and not m.is_blank(black, {})


def _fake_release(root: Path) -> Path:
    snap = root / "_hf" / "CAMMA-public__SAGES_CVS_Challenge_2024"
    rows_a = [[0, 1, 1, 0, 0, 0, 1, 0, 0, 0], [150, 1, 1, 1, 1, 0, 0, 1, 1, 0], [300, 0, 0, 1, 1, 1, 1, 0, 0, 0]]
    rows_b = [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [150, 0, 1, 0, 1, 1, 0, 1, 1, 1]]
    for clip, rows in ((CLIP_A, rows_a), (CLIP_B, rows_b)):
        _video(snap / "train" / "videos" / f"{clip}.mp4")
        _frame_csv(snap / "train" / "labels" / clip / "frame.csv", rows)
        (snap / "train" / "labels" / clip / "video.csv").write_text("c1_rater1\n1\n")
    (snap / "train" / "labels" / "metadata.csv").write_text(
        f"video_name,icg,ioc,robotic,country,device\n{CLIP_A},1,0,0,3,7\n")
    (snap / "train" / "labels" / "not-a-clip").mkdir()
    return snap


def _ctx(raw: Path, entry: int, **over) -> Context:
    e = copy.deepcopy(E[IDS[entry - 1]])
    for k in ("drop_clips", "drop_frames", "same_procedure"):     # the registry's reviewed lists name real clips
        e["adapter_args"].pop(k, None)
    e["adapter_args"].update(workers=1, **over)
    return Context(e, raw, raw / "work", e["adapter_args"])


@pytest.fixture(scope="module")
def fake_raw(tmp_path_factory):
    raw = tmp_path_factory.mktemp("sages_raw")
    _fake_release(raw)
    return raw


@pytest.mark.parametrize("criterion", [1, 2, 3])
def test_iter_records_end_to_end(fake_raw, criterion):
    ctx = _ctx(fake_raw, criterion)
    recs = list(m.iter_records(ctx))
    rel = {r["relpath"]: r for r in recs}
    assert sorted(rel) == [f"train/videos/{CLIP_A}.mp4#f{f:06d}" for f in (0, 150, 300)] + \
        [f"train/videos/{CLIP_B}.mp4#f{f:06d}" for f in (0, 150)]
    votes = {1: [2, 3, 1, 0, 1], 2: [1, 1, 3, 0, 2], 3: [0, 2, 0, 0, 3]}[criterion]
    assert [rel[k]["cvs_votes"] for k in sorted(rel)] == votes
    assert [rel[k]["labels"] for k in sorted(rel)] == [["achieved" if v >= 2 else "not achieved"] for v in votes]
    for r in recs:
        assert r["official_split"] == "train" and r["group"] in (CLIP_A, CLIP_B) and r["size"] == [W, H]
        assert "/_derived/frames/" in r["image"] and Image.open(r["image"]).size == (W, H)
        assert r["split"] == ctx.assign(r["group"])                      # whole clips on one side
    assert rel[f"train/videos/{CLIP_A}.mp4#f000150"]["icg"] == 1 and rel[f"train/videos/{CLIP_B}.mp4#f000000"]["icg"] is None
    assert ctx.stats["clips"] == 2 and ctx.stats["clips_without_metadata"] == 1
    assert ctx.stats["skip:unexpected_folder:not-a-clip"] == 1 and ctx.stats["frames_not_decoded"] == 0


def test_unanimous_only_and_blank_filter(fake_raw):
    ctx = _ctx(fake_raw, 1, unanimous_only=True)
    assert sorted(r["cvs_votes"] for r in m.iter_records(ctx)) == [0, 3]
    assert ctx.stats["skip:split_vote"] == 3
    ctx = _ctx(fake_raw, 1, blank_filter={"max_mean": 255, "max_std": 255})          # every frame counts as blank
    assert list(m.iter_records(ctx)) == [] and ctx.stats["skip:blank_frame"] == 5


def test_reviewed_drops(fake_raw):
    ctx = _ctx(fake_raw, 1, drop_clips={CLIP_B: "duplicate: same procedure as clip A"},
               drop_frames={f"{CLIP_A}#f000150": "title_card: text slide of an edited video"})
    recs = list(m.iter_records(ctx))
    assert sorted(r["relpath"] for r in recs) == [f"train/videos/{CLIP_A}.mp4#f{f:06d}" for f in (0, 300)]
    assert ctx.stats["skip:drop_clip:duplicate"] == 1 and ctx.stats["skip:drop_frame:title_card"] == 1
    assert ctx.stats["clips"] == 1
    for bad in ({"drop_clips": {"0a2bffca-0000-4000-8000-000000000000": "duplicate: unknown clip"}},
                {"drop_frames": {f"{CLIP_A}#f000151": "blank: not an annotated frame"}},
                {"drop_frames": {f"{CLIP_B}#f000000": "blank: x"}, "drop_clips": {CLIP_B: "duplicate: y"}}):
        with pytest.raises(AdapterError, match="do not exist"):
            list(m.iter_records(_ctx(fake_raw, 1, **bad)))
    for bad in ({"drop_clips": {CLIP_B: "no kind given"}}, {"drop_frames": {CLIP_A: "blank: no frame id"}}):
        with pytest.raises(AdapterError, match="want"):
            list(m.iter_records(_ctx(fake_raw, 1, **bad)))


def test_parse_same_procedure():
    other = "0b000000-0000-4000-8000-000000000000"
    group, kinds = m.parse_same_procedure({"same_procedure": {CLIP_A: {"clips": [CLIP_B, other],
                                                                         "reason": "offset_copy: shifted window"}}})
    assert group == {CLIP_A: CLIP_A, CLIP_B: CLIP_A, other: CLIP_A} and kinds == {CLIP_B: "offset_copy", other: "offset_copy"}
    assert m.parse_same_procedure({}) == ({}, {})
    for bad, msg in (({CLIP_B: {"clips": [CLIP_A], "reason": "offset_copy: x"}}, "lowest clip id"),
                     ({CLIP_A: {"clips": [CLIP_B], "reason": "no kind"}}, "want"),
                     ({CLIP_A: {"clips": [], "reason": "offset_copy: x"}}, "want"),
                     ({CLIP_A: {"clips": ["not-a-clip"], "reason": "offset_copy: x"}}, "want"),
                     ({CLIP_A: {"clips": [CLIP_A], "reason": "offset_copy: x"}}, "twice"),
                     ({CLIP_A: {"clips": [CLIP_B], "reason": "offset_copy: x"},
                       other: {"clips": [CLIP_B], "reason": "offset_copy: y"}}, "twice")):
        with pytest.raises(AdapterError, match=msg):
            m.parse_same_procedure({"same_procedure": bad})


def test_same_procedure_merges_the_clips_into_one_group(fake_raw):
    same = {CLIP_A: {"clips": [CLIP_B], "reason": "offset_copy: one procedure, shifted window"}}
    ctx = _ctx(fake_raw, 1, same_procedure=same)
    recs = list(m.iter_records(ctx))
    assert len(recs) == 5 and {r["group"] for r in recs} == {CLIP_A}           # CLIP_B's frames join CLIP_A's group
    assert {r["split"] for r in recs} == {ctx.assign(CLIP_A)}                     # one side for the whole procedure
    assert {r["relpath"].split("/")[2][:8] for r in recs} == {CLIP_A[:8], CLIP_B[:8]}
    assert ctx.stats["group_merged:offset_copy"] == 1 and ctx.stats["clips"] == 2
    unknown = "0a2bffca-0000-4000-8000-000000000000"
    with pytest.raises(AdapterError, match="do not exist"):
        list(m.iter_records(_ctx(fake_raw, 1, same_procedure={unknown: {"clips": [CLIP_A], "reason": "offset_copy: x"}})))
    with pytest.raises(AdapterError, match="dropped clips"):
        list(m.iter_records(_ctx(fake_raw, 1, same_procedure=same, drop_clips={CLIP_B: "duplicate: y"})))


def test_clip_read_from_extracted_frames_when_its_video_is_gone(tmp_path):
    """Videos may be fetched in parts and deleted after extraction: a clip whose every annotated frame is in _derived/frames
    is still read (same records); one frame missing and no video -> the clip is skipped."""
    raw = tmp_path / "raw"
    snap = _fake_release(raw)
    first = {r["relpath"]: r for r in m.iter_records(_ctx(raw, 1))}
    (snap / "train" / "videos" / f"{CLIP_B}.mp4").unlink()
    ctx = _ctx(raw, 1)
    again = {r["relpath"]: r for r in m.iter_records(ctx)}
    assert again.keys() == first.keys() and ctx.stats["clips_from_extracted_frames"] == 1
    assert all(again[k]["labels"] == first[k]["labels"] and again[k]["image"] == first[k]["image"] for k in first)
    (raw / "_derived" / "frames" / CLIP_B / f"{CLIP_B}_f000150.jpg").unlink()
    ctx = _ctx(raw, 1)
    left = list(m.iter_records(ctx))
    assert {r["group"] for r in left} == {CLIP_A} and ctx.stats["skip:clip_missing_video_or_labels"] == 1


def test_test_folder_and_bad_arguments_raise(tmp_path):
    raw = tmp_path / "raw"
    snap = _fake_release(raw)
    (snap / "test").mkdir()
    with pytest.raises(AdapterError, match="never be on disk"):
        list(m.iter_records(_ctx(raw, 1)))
    (snap / "test").rmdir()
    with pytest.raises(AdapterError, match="criterion"):
        list(m.iter_records(_ctx(raw, 1, criterion=4)))
    with pytest.raises(AdapterError, match="label_values"):
        list(m.iter_records(_ctx(raw, 1, label_values={"1": "yes", "0": "no"})))


# ---- allow-list builder -----------------------------------------------------------------------------------------------
def _listing(train=(CLIP_A, CLIP_B), test=("1d7d4b5e-0000-4000-8000-000000000001",)):
    files = ["README.md", "LICENSE_CC_BY_NC_4.0.txt", "train/labels/metadata.csv", "test/labels/metadata.csv",
             "splits/subchallenge_c_splits.json", "tools/compute_metrics.py", "train/labels/.~lock.metadata.csv#"]
    for c in train:
        files += [f"train/videos/{c}.mp4", f"train/labels/{c}/frame.csv", f"train/labels/{c}/video.csv"]
    for c in test:
        files += [f"test/videos/{c}.mp4", f"test/labels/{c}/frame.csv", f"test/labels/{c}/video.csv"]
    return files


def test_allow_list_rule(monkeypatch):
    monkeypatch.setattr(A, "EXPECTED_TRAIN", 2)
    files = _listing()
    data = A.select(files)
    assert data["ids"] == sorted([CLIP_A, CLIP_B])
    cfg = yaml.safe_load((Path(A.__file__).resolve().parents[1] / "fetch_config.yaml").read_text())[A.GROUP]["hf"]
    chosen = A.expand(data["ids"], files, cfg["allow_templates"], cfg["allow_patterns"])
    assert sorted(chosen) == sorted([f for f in files if f.startswith(("train/videos/", "train/labels/0", "train/labels/f"))
                                     and not f.endswith("#")] + ["README.md", "LICENSE_CC_BY_NC_4.0.txt",
                                                                 "train/labels/metadata.csv"])
    assert not [f for f in chosen if f.startswith(A.NEVER)]
    with pytest.raises(ValueError, match="also occur under test/"):
        A.select(_listing(test=(CLIP_A,)))                           # an id named anywhere below test/ is refused
    with pytest.raises(ValueError, match="also occur under test/"):
        A.select(_listing(test=(CLIP_B,)) + [f"test/labels/{CLIP_A}/frame.csv"])
    monkeypatch.setattr(A, "EXPECTED_TRAIN", 700)
    with pytest.raises(ValueError, match="expected 700"):
        A.select(files)
    incomplete = [f for f in files if f != f"train/labels/{CLIP_B}/video.csv"]
    monkeypatch.setattr(A, "EXPECTED_TRAIN", 1)
    assert A.select(incomplete)["ids"] == [CLIP_A]                    # a clip without both label files is not listed


def test_allow_list_build_requests_no_repository_file(tmp_path, monkeypatch):
    """build() works from the file listing alone (since 2026-12-01 it no longer fetches splits/subchallenge_c_splits.json):
    no hf_hub_download or snapshot_download call, and the written list follows the rule."""
    import huggingface_hub

    files = _listing()

    class Sibling:
        def __init__(self, name):
            self.rfilename, self.size = name, 10

    class Api:
        def dataset_info(self, repo, revision=None, files_metadata=False):
            assert repo == A.REPO and revision == "rev0"
            return type("Info", (), {"sha": "rev0", "siblings": [Sibling(f) for f in files]})()

    def refuse(*args, **kwargs):
        raise AssertionError("the allow-list build must not request a repository file")
    monkeypatch.setattr(A, "EXPECTED_TRAIN", 2)
    monkeypatch.setattr(A, "gate", lambda entries: "rev0")
    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", refuse)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", refuse)
    A.build(raw_root=tmp_path)
    hf = tmp_path / A.GROUP / "_fetch" / "hf"
    out = json.loads((hf / "allow_ids.json").read_text())
    assert out["ids"] == sorted([CLIP_A, CLIP_B]) and out["files_requested_by_build"] == 0
    assert out["files_selected"] == 9 and out["bytes_selected"] == 90      # 2 clips x 3 files + the 3 allow_patterns files
    assert sorted(p.name for p in hf.iterdir()) == ["allow_ids.json"]


# ---- registry ---------------------------------------------------------------------------------------------------------
def test_registry_entries():
    refs = {json.dumps(e["source"]["download"], sort_keys=True) for e in E.values()}
    assert len(refs) == 1                                             # one download, one ledger terms hash
    for k, (eid, e) in zip((1, 2, 3), E.items()):
        a = e["adapter_args"]
        assert e["source"]["download_group"] == "sages_cvs_2024" and e["adapter"] == "custom"
        assert a["criterion"] == k and a["fps"] == 30 and a["workers"] <= m.MAX_WORKERS
        assert set(a["label_values"].values()) == {lab["native"] for lab in e["labels"]} == {"achieved", "not achieved"}
        assert e["split"]["use"] == ["train"] and e["split"]["group_key"] == "video_id"
        ref = e["source"]["download"][0]
        assert ref["method"] == "hf" and ref["ref"] == A.REPO and ref["revision"] == "60c3362d7d4ed32a7cd1189652cbf0573f06e374"
        ctx = Context(e, Path("/nonexistent"), Path("/nonexistent"), a)
        assert ctx.group(f"train/videos/{CLIP_A}.mp4#f000150") == CLIP_A
        assert e["license"]["tier"] == "B" and e["mmbu_source_risk"] == "nc_hidden_only"
    assert [E[k]["question"]["options_name"] for k in IDS] == [
        yaml.safe_load((DATASETS / f"endoscapes_cvs_{k}.yaml").read_text())["question"]["options_name"] for k in IDS]
    assert set(A.ENTRIES) == {f"sages_cvs_2024_{k}" for k in IDS}


TWIN_TRAIN = "23198b07-a2cb-42f3-85fa-d2891af1602f"         # offset_copy_check: one procedure, windows shifted by 2.0 s
TWIN_SHIFTED = "66f83c08-67a7-4708-98a9-5eea5eaf25ef"


def test_registry_reviewed_drops_are_shared_and_well_formed():
    """The three entries drop the same clips and frames and merge the same clips (one holdout, one clip set); every duplicate
    reason names a kept clip that is itself not dropped, and no merged clip is dropped."""
    import re
    args = [E[k]["adapter_args"] for k in IDS]
    assert all(a["drop_clips"] == args[0]["drop_clips"] and a["drop_frames"] == args[0]["drop_frames"] for a in args)
    assert all(a["same_procedure"] == args[0]["same_procedure"] for a in args)
    assert all(a["holdout_frac"] == args[0]["holdout_frac"] for a in args)
    clips, frames = m.parse_drops(args[0])
    assert len(clips) == 39 and set(clips.values()) == {"duplicate"}
    assert len(frames) == 5 and set(frames.values()) == {"title_card", "blank"}
    for clip, reason in args[0]["drop_clips"].items():
        kept = re.search(rf"kept clip ({m.CLIP.pattern})", reason).group(1)
        assert kept != clip and kept not in clips
    assert not {c for c, _ in frames} & set(clips)
    group, kinds = m.parse_same_procedure(args[0])
    assert group == {TWIN_TRAIN: TWIN_TRAIN, TWIN_SHIFTED: TWIN_TRAIN} and kinds == {TWIN_SHIFTED: "offset_copy"}
    assert not set(group) & set(clips)


def test_registry_same_procedure_group_lies_on_one_side():
    """The merged procedure is trained or held out as a whole (core's group hash of its group id): the shifted copy, held
    out on its own on 2026-11-30 while its twin trained, now trains with it."""
    a = E["two_structures"]["adapter_args"]
    ctx = Context(E["two_structures"], Path("/nonexistent"), Path("/nonexistent"), a)
    group, _ = m.parse_same_procedure(a)
    assert ctx.assign(TWIN_SHIFTED) == "holdout" and ctx.assign(TWIN_TRAIN) == "train"
    assert {ctx.assign(g) for g in group.values()} == {"train"}


def test_registry_build_records_agree():
    """The three entries record one build (same clips, groups, records, holdout and checks), and each entry's label and vote
    counts add up: achieved = 2 or 3 votes, 18 frames per kept clip minus the dropped frames, one group fewer per merged
    clip."""
    args = [E[k]["adapter_args"] for k in IDS]
    first = args[0]["verified_counts"]
    for a in args:
        vc = a["verified_counts"]
        assert vc["records"] == first["records"] and vc["groups"] == first["groups"] and vc["clips"] == first["clips"]
        for s in ("train", "holdout"):
            assert vc["achieved"][s] + vc["not achieved"][s] == vc["records"][s]
        assert sum(vc["cvs_votes"].values()) == sum(vc["records"].values())
        assert vc["cvs_votes"]["2"] + vc["cvs_votes"]["3"] == sum(vc["achieved"].values())
        for k in ("status", "verify_on_download", "near_duplicate_check", "offset_copy_check", "cross_entry_check"):
            assert a[k] == args[0][k]
    clips, frames = m.parse_drops(args[0])
    _, merged = m.parse_same_procedure(args[0])
    assert sum(first["clips"].values()) == A.EXPECTED_TRAIN - len(clips)
    assert sum(first["groups"].values()) == sum(first["clips"].values()) - len(merged)
    assert sum(first["records"].values()) == 18 * sum(first["clips"].values()) - len(frames)


def test_ledger_rows_current():
    """One download, one terms hash: each row equals its YAML's hash and is approved or pending a re-stamp (never pinned to a
    stamp's date or author); the licence fields are CC BY-NC 4.0, tier B."""
    from data_engine.registry.ledger import load_ledger, terms_hash
    led = load_ledger()
    for k in IDS:
        row = led[f"sages_cvs_2024_{k}"]
        assert row["status"] in ("approved", "pending") and row["terms_hash"] == terms_hash(E[k])
        assert row["tier"] == "B" and row["commercial_ok"] == "False"
        assert row["license_url"] == "https://creativecommons.org/licenses/by-nc/4.0/"


def test_download_note_states_what_was_fetched():
    """The download note no longer says splits/ was never requested: it names the split file and what it was used for."""
    note = " ".join(E["two_structures"]["source"]["download"][0]["note"].split())
    assert "splits/ (the subchallenge C variant sets, all of them test clips) and tools/ are never requested" not in note
    assert "splits/subchallenge_c_splits.json" in note and "was fetched" in note
