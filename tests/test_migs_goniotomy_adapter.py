import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import migs_goniotomy as m
from data_engine.download import _excluded

DATASETS = Path(__file__).resolve().parent.parent / "data_engine" / "registry" / "datasets"
ENTRIES = ("migs_goniotomy_phase", "migs_goniotomy_instrument", "migs_goniotomy_anatomy")


def _yaml(eid):
    return yaml.safe_load((DATASETS / f"{eid}.yaml").read_text())


# ---- splits -----------------------------------------------------------------------------------------------------------
def test_key_case_and_video_key():
    assert m.key_case("284_1") == "284" and m.key_case("16") == "16"
    for bad in ("284_3", "0", "016", "x", "284 1"):
        with pytest.raises(AdapterError):
            m.key_case(bad)
    assert m.video_key("284 1.mp4") == ("284", "284_1") and m.video_key("16.mp4") == ("16", "16")
    for bad in ("313 Full Version.mp4", "330-306 Concise.mp4", "284 3.mp4", "16.MP4", "a16.mp4"):
        assert m.video_key(bad) is None


def _ann(**subsets):
    return {k: {"video_id": int(m.key_case(k)), "subset": s, "annotations": []} for k, s in subsets.items()}


def test_case_splits_two_part_cases_and_test_copies():
    ann = _ann(**{"16": "validation", "17": "training", "309_1": "training", "309_2": "testing", "308_1": "testing",
                  "373_1": "training", "26": "testing"})
    usable, test = m.case_splits(ann, {"373": "308"})
    assert usable == {"16": "val", "17": "train"} and test == {"309", "308", "373", "26"}
    with pytest.raises(AdapterError, match="not a test case"):
        m.case_splits(ann, {"373": "17"})
    with pytest.raises(AdapterError, match="several usable subsets"):
        m.case_splits(_ann(**{"300_1": "training", "300_2": "validation"}))
    with pytest.raises(AdapterError, match="video_id"):
        m.case_splits({"16": {"video_id": 17, "subset": "training"}})
    with pytest.raises(AdapterError, match="unknown subset"):
        m.case_splits(_ann(**{"16": "dev"}))


def test_listed_splits_guards():
    a = {"train_cases": [17, 273], "val_cases": ["16"], "test_cases": [26]}
    assert m.listed_splits(a) == {"17": "train", "273": "train", "16": "val", "26": "test"}
    with pytest.raises(AdapterError, match="listed as train and as test"):
        m.listed_splits({"train_cases": [17], "test_cases": [17]})
    with pytest.raises(AdapterError, match="copy 273"):
        m.listed_splits({**a, "duplicates": {"273": "16"}})
    with pytest.raises(AdapterError, match="original 26"):
        m.listed_splits({"train_cases": [17], "test_cases": [26], "duplicates": {"99": "26"}})
    with pytest.raises(AdapterError, match="not a case number"):
        m.listed_splits({"train_cases": ["284_1"]})


def test_check_splits_against_the_annotation():
    ann = _ann(**{"16": "validation", "17": "training", "309_1": "training", "309_2": "testing"})
    m.check_splits({"16": "val", "17": "train", "309": "test"}, ann, None)
    m.check_splits({"17": "train", "309": "test"}, ann, None)                 # a usable case may stay unlisted
    with pytest.raises(AdapterError, match="listed as train but the annotation gives val"):
        m.check_splits({"16": "train", "309": "test"}, ann, None)
    with pytest.raises(AdapterError, match="listed as train but the annotation gives test"):
        m.check_splits({"309": "train"}, ann, None)
    with pytest.raises(AdapterError, match=r"missing from test_cases: \['309'\]"):
        m.check_splits({"17": "train"}, ann, None)


# ---- extract exclude --------------------------------------------------------------------------------------------------
def test_digit_class():
    assert m.digit_class([7]) == "7" and m.digit_class(range(10)) == "[0-9]"
    assert m.digit_class([0, 1, 2, 3, 5, 6, 7, 8, 9]) == "[0-35-9]" and m.digit_class([1, 2, 5]) == "[125]"
    with pytest.raises(ValueError):
        m.digit_class([])


def test_extract_exclude_keeps_exactly_the_kept_cases():
    keep = {"16", "17", "84", "105", "112", "284", "313"}
    excl = m.extract_exclude(keep, ["284 2.mp4", "313 Full Version.mp4"])
    for n in list(range(0, 1000)) + [1000, 12345]:
        for s in {str(n), f"{n:02d}", f"{n:03d}"}:
            kept = s in keep
            assert _excluded(f"{s}.mp4", excl) is not kept, s
            assert _excluded(f"S frame 30/{s}_S_O/{s}_S_O_frame_00001.jpg", excl) is not kept, s
            assert _excluded(f"Grayscale Images/F frame 50/{s}_F_C/{s}_F_C_frame_00001.png", excl) is not kept, s
    assert not _excluded("284 1.mp4", excl) and _excluded("284 2.mp4", excl) and _excluded("313 Full Version.mp4", excl)
    assert _excluded("330-306 Concise.mp4", excl) and _excluded("317 1.mp4", excl)
    assert not _excluded("Task I annotation.json", excl)


def test_fetch_config_exclude_is_generated_from_the_phase_lists():
    from data_engine.fetchers import load_config
    a = _yaml("migs_goniotomy_phase")["adapter_args"]
    keep = [str(c) for c in a["train_cases"] + a["val_cases"]] + list(a["duplicates"])
    extra = ["284 2.mp4", "302 2.mp4", "307 2.mp4", "311 2.mp4", "312 2.mp4", "321 2.mp4", "313 Full Version.mp4"]
    assert load_config()["migs_goniotomy"]["extract"]["exclude"] == m.extract_exclude(keep, extra)
    excl = load_config()["migs_goniotomy"]["extract"]["exclude"]
    for c in a["test_cases"]:                             # no file of a test case can be written
        for name in (f"{c}.mp4", f"{c} 1.mp4", f"{c} 2.mp4", f"T frame 50/{c}_T_O/{c}_T_O_frame_00000.jpg"):
            assert _excluded(name, excl), name


# ---- phase labels and sampling ----------------------------------------------------------------------------------------
LV = {"Gonioscopy": "Gonioscopy", "Goniotomy": "Goniotomy", "OVDs injection": "OVDs injection",
      "Would closure": "Wound closure"}
NESTED = {("Gonioscopy", "Goniotomy")}


def _video_meta(segs):
    return {"annotations": [{"segment(frames)": [a, b], "label": lab} for a, b, lab in segs]}


def test_phase_intervals_and_label_at():
    st = Counter()
    iv = m.phase_intervals(_video_meta([(10, 50, "Gonioscopy"), (20, 30, "Goniotomy"), (40, 60, "OVDs injection"),
                                        (70, 80, "Would closure"), (90, 95, "Mystery"), (5, 4, "Gonioscopy")]), LV, st)
    assert st == Counter({"unknown_label:Mystery": 1, "skip:inverted_interval": 1})
    at = lambda f: m.label_at(f, iv, "Other", NESTED)                         # noqa: E731
    assert [at(f) for f in (0, 10, 19, 20, 30, 31, 39, 61, 70, 80, 81)] == [
        "Other", "Gonioscopy", "Gonioscopy", "Goniotomy", "Goniotomy", "Gonioscopy", "Gonioscopy", "Other",
        "Wound closure", "Wound closure", "Other"]
    assert at(45) == m.CONFLICT and at(92) == m.CONFLICT                       # overlap outside the nesting; unknown
    assert m.label_at(25, iv, "Other", set()) == m.CONFLICT                    # without the nested pair


def test_pick_seconds_strides_margin_and_nesting():
    # 10 fps: Gonioscopy 0-99 s with Goniotomy 40-59 s inside, Other from 100 s, video 130 s
    iv = [(0, 999, "Gonioscopy"), (400, 599, "Goniotomy")]
    st = Counter()
    picks = m.pick_seconds(iv, 10.0, 130.0, "Other", NESTED, {"Gonioscopy": 10, "Goniotomy": 5, "Other": 20}, 1.0, st)
    assert picks == [(0, "Gonioscopy"), (10, "Gonioscopy"), (20, "Gonioscopy"), (30, "Gonioscopy"),
                     (45, "Goniotomy"), (50, "Goniotomy"), (55, "Goniotomy"), (70, "Gonioscopy"),
                     (80, "Gonioscopy"), (90, "Gonioscopy"), (120, "Other")]
    # 0 s: the video start is no transition; 40 s, 60 s and 100 s lie on transitions (1 s margin)
    assert st == Counter({"skip:near_phase_boundary:Goniotomy": 1, "skip:near_phase_boundary:Gonioscopy": 1,
                          "skip:near_phase_boundary:Other": 1})
    st = Counter()
    picks = m.pick_seconds(iv, 10.0, 130.0, "Other", NESTED, {"Gonioscopy": 10, "Goniotomy": 5, "Other": 20}, 0.0, st)
    assert (40, "Goniotomy") in picks and (60, "Gonioscopy") in picks and (100, "Other") in picks and not st
    st = Counter()                                                           # a conflict is never sampled
    assert m.pick_seconds([(0, 49, "Gonioscopy"), (0, 49, "OVDs injection")], 10.0, 5.0, "Other", NESTED,
                          {"Gonioscopy": 1, "OVDs injection": 1, "Other": 1}, 0.0, st) == []
    assert st["skip:conflicting_phases"] == 5
    with pytest.raises(AdapterError, match="no stride"):
        m.pick_seconds(iv, 10.0, 5.0, "Other", NESTED, {"Goniotomy": 1}, 0.0, Counter())


def test_pick_seconds_uses_time_not_frame_count():
    # a '30.303 fps' JSON video: second s maps to JSON frame floor(30.303 s)
    iv = [(0, 302, "Gonioscopy"), (303, 605, "Goniotomy")]                     # 0-9.99 s and 10-19.99 s
    picks = m.pick_seconds(iv, 30.303, 20.0, "Other", set(), {"Gonioscopy": 1, "Goniotomy": 1, "Other": 1}, 0.0,
                           Counter())
    assert dict(picks)[9] == "Gonioscopy" and dict(picks)[10] == "Goniotomy" and max(dict(picks)) == 19


def test_whole_second_strides():
    assert m.whole_second_strides({"A": 2, "B": 1}, ["A", "B"]) == {"A": 2, "B": 1}
    for bad in ({"A": 2}, {"A": 2, "B": 1, "C": 1}, {"A": 0, "B": 1}, {"A": 1.5, "B": 1}, {"A": True, "B": 1}):
        with pytest.raises(AdapterError):
            m.whole_second_strides(bad, ["A", "B"])


def test_other_skip_reason():
    globs = ["PEI_*", "PEI+GT"]
    op = lambda s: {"operation type": s}                                       # noqa: E731
    assert m.other_skip_reason("78", "78", op("PEI_GT120"), {"78"}, globs) == "unannotated_phases"   # the case list wins
    for s in ("PEI_GT120", "PEI_GSL_GT120", "PEI_GSL_GT180", "PEI_GT240", "PEI+GT"):
        assert m.other_skip_reason("369_1", "369", op(s), {"78"}, globs) == "combined_cataract_surgery", s
    for s in ("GT120", "GT240", "GSL_GT120", "SPI_GSL_GT120", "GATT360", "pei_gt120", "XPEI_GT120", "PEI", "PEI+GT2"):
        assert m.other_skip_reason("17", "17", op(s), {"78"}, globs) is None, s
    assert m.other_skip_reason("17", "17", {}, set(), []) is None                # no globs: the field is not needed
    for bad in ({}, op(""), op(" "), op(None), op(5)):
        with pytest.raises(AdapterError, match="'284_1': no 'operation type'"):
            m.other_skip_reason("284_1", "284", bad, {"78"}, globs)


def test_display_size_and_due_targets():
    assert m.display_size(720, 480, Fraction(32, 27)) == (853, 480)
    assert m.display_size(720, 480, Fraction(8, 9)) == (720, 540)
    assert m.display_size(720, 480, None) == m.display_size(720, 480, Fraction(1, 1)) == (720, 480)
    targets = [1.0, 2.0, 2.01, 5.0]
    assert m.due_targets(targets, 0, 0.96, 0.02) == 0
    assert m.due_targets(targets, 0, 0.98, 0.02) == 1                          # the frame nearest to 1.0 s
    assert m.due_targets(targets, 1, 2.0, 0.02) == 3 and m.due_targets(targets, 3, 9.0, 0.02) == 4


# ---- content filter ---------------------------------------------------------------------------------------------------
CF = {"ref_rgb": [110, 90, 85], "min_lit": 0.5, "min_edge": 2.0, "min_tissue": 0.15, "max_blue": 0.4}


def _textured(base, seed, h=96, w=128):
    rng = np.random.default_rng(seed)
    return np.clip(np.asarray(base, np.float32) + rng.normal(0, 25, (h, w, 1)), 0, 255).astype(np.uint8)


def test_uninformative_frames(tmp_path):
    frames = {
        0: _textured((180, 110, 100), 0),                       # pink operating field: kept
        1: _textured((175, 120, 105), 1),                       # kept
        2: _textured((70, 110, 190), 2),                        # blue drape (bluish after the video's gains)
        3: np.full((96, 128, 3), 250, np.uint8),                # overexposed, no texture
        4: _textured((15, 12, 10), 4),                          # dark
        5: _textured((150, 150, 150), 5),                       # grey: no reddish tissue after the gains
    }
    paths = {}
    for s, a in frames.items():
        paths[s] = tmp_path / f"{s}.png"
        Image.fromarray(a).save(paths[s])
    paths[9] = tmp_path / "missing.png"
    assert m.uninformative_frames(paths, CF) == {2, 3, 4, 5}
    assert m.uninformative_frames(paths, {}) == set()
    # a green-cast recording: the per-video gains make its frames pink again, so they are kept
    green = {s: tmp_path / f"g{s}.png" for s in range(4)}
    for s, p in green.items():
        Image.fromarray(_textured((120, 150, 140), 10 + s)).save(p)
    assert m.uninformative_frames(green, CF) == set()


def test_video_gain_ignores_dark_and_flat_frames():
    ms = [{"lit": 0.9, "edge": 5.0, "mean_r": 100.0, "mean_g": 100.0, "mean_b": 50.0},
          {"lit": 0.1, "edge": 5.0, "mean_r": 1.0, "mean_g": 1.0, "mean_b": 1.0},
          {"lit": 0.9, "edge": 0.5, "mean_r": 1.0, "mean_g": 1.0, "mean_b": 1.0}]
    assert np.allclose(m.video_gain(ms, [110, 90, 85], 0.5, 2.0), [1.1, 0.9, 1.7])
    assert np.allclose(m.video_gain(ms[1:], [110, 90, 85], 0.5, 2.0), [1, 1, 1])


# ---- masks ------------------------------------------------------------------------------------------------------------
def test_largest_component_and_box_purity():
    lm = np.ones((40, 60), np.uint8)
    lm[5:15, 5:25] = 16                     # 200 px
    lm[30:32, 40:44] = 16                   # 8 px
    lm[5:15, 25:35] = 10                    # neighbouring gonioscope
    assert m.largest_component(lm, 16) == (200, (5, 5, 20, 10))
    assert m.largest_component(lm, 3) == (0, (0, 0, 0, 0))
    assert m.box_purity(lm, 16, (5, 5, 30, 10), [10, 16]) == pytest.approx(200 / 300)
    assert m.box_purity(lm, 16, (5, 5, 30, 10), [16]) == 1.0
    assert m.box_purity(lm, 16, (50, 30, 5, 5), [16]) == 0.0


def test_mask_fields_presence_boxes_and_unknown_values():
    values = {10: "Gonioscope", 16: "TMH"}
    known = {1, 10, 11, 16, 18}
    lm = np.ones((100, 100), np.uint8)
    lm[0:50, 0:50] = 10                     # 2,500 px, fills its box
    lm[60:62, 0:100] = 16                   # 200 px line
    lm[90:92, 90:92] = 11                   # another entry's class: ignored here
    st = Counter()
    f = m.mask_fields(lm, values, known, 100, 150, 0.5, st)
    assert f["mask_labels"] == f["labels"] == ["Gonioscope", "TMH"] and f["mask_values"] == {"10": "Gonioscope", "16": "TMH"}
    assert f["boxes"] == [[0.0, 0.0, 50.0, 50.0], [0.0, 60.0, 100.0, 2.0]] and f["count"] is None
    assert f["size"] == [100, 100]
    f = m.mask_fields(lm, values, known, 100, 150, 0.5, st, box_min_fill=0.5)
    assert f["box_labels"] == ["Gonioscope", "TMH"]                             # a straight line fills its box
    lm2 = lm.copy()
    lm2[60:62, :] = 1
    lm2[np.arange(60, 100), np.arange(0, 40)] = 16                              # 40 px diagonal: sparse box
    st = Counter()
    f = m.mask_fields(lm2, values, known, 10, 10, 0.5, st, box_min_fill=0.5)
    assert f["box_labels"] == ["Gonioscope"] and st["box_skip:sparse:TMH"] == 1 and f["mask_labels"] == ["Gonioscope", "TMH"]
    st = Counter()
    f = m.mask_fields(lm2, values, known, 100, 150, 0.5, st)
    assert f["mask_labels"] == ["Gonioscope"] and st["below_min_area:TMH"] == 1
    st = Counter()
    lm4 = lm.copy()
    lm4[95:97, 0:3] = 7                                                         # a value nobody listed
    assert m.mask_fields(lm4, values, known, 100, 150, 0.5, st) is None and st["unknown_label:mask_value_7"] == 1
    st = Counter()
    assert m.mask_fields(np.ones((10, 10), np.uint8), values, known, 1, 1, 0.5, st) is None
    assert st["skip:no_entry_class"] == 1


def test_mask_fields_impure_and_sparse_boxes():
    values = {10: "Gonioscope", 16: "TMH"}
    known = {1, 10, 16}
    idx = np.arange(10, 50)
    lm = np.ones((100, 100), np.uint8)
    lm[0:60, 0:60] = 10
    lm[idx, idx] = 16                       # a hook seen through the prism: its box is mostly gonioscope
    st = Counter()
    f = m.mask_fields(lm, values, known, 30, 30, 0.6, st)
    assert f["mask_labels"] == ["Gonioscope", "TMH"] and f["box_labels"] == ["Gonioscope"]
    assert st["box_skip:impure:TMH"] == 1
    lm2 = np.ones((100, 100), np.uint8)
    lm2[0:30, 0:30] = 10
    lm2[idx + 50, idx] = 16                 # the same diagonal outside the prism: pure (background is no class)
    st = Counter()
    assert m.mask_fields(lm2, values, known, 30, 30, 0.6, st)["box_labels"] == ["Gonioscope", "TMH"]
    f = m.mask_fields(lm2, values, known, 30, 30, 0.6, st, box_min_fill=0.1)
    assert f["box_labels"] == ["Gonioscope"] and st["box_skip:sparse:TMH"] == 1


# ---- registry consistency ---------------------------------------------------------------------------------------------
def test_registry_entries_share_lists_groups_and_values():
    e = {eid: _yaml(eid) for eid in ENTRIES}
    pa = e["migs_goniotomy_phase"]["adapter_args"]
    for eid in ENTRIES:
        a = e[eid]["adapter_args"]
        assert e[eid]["adapter"] == "custom" and e[eid]["source"]["download_group"] == "migs_goniotomy"
        assert a["test_cases"] == pa["test_cases"] and a["test_duplicates"] == pa["test_duplicates"]
        assert set(a["train_cases"]) <= set(pa["train_cases"]) and set(a["val_cases"]) <= set(pa["val_cases"])
        assert a["workers"] <= m.MAX_WORKERS and a["holdout_namespace"] == "migs_goniotomy"
        m.listed_splits(a)
    ia, aa = e["migs_goniotomy_instrument"]["adapter_args"], e["migs_goniotomy_anatomy"]["adapter_args"]
    assert set(ia["mask_values"]) == set(aa["mask_values"])                     # the same 13 values are known
    mapped_i = {k for k, v in ia["mask_values"].items() if v}
    mapped_a = {k for k, v in aa["mask_values"].items() if v}
    assert not mapped_i & mapped_a and mapped_i | mapped_a == {2, 3, 4, 9, 10, 11, 12, 15, 16}
    for eid, a in (("migs_goniotomy_instrument", ia), ("migs_goniotomy_anatomy", aa)):
        natives = {lab["native"] for lab in e[eid]["labels"]}
        assert {v for v in a["mask_values"].values() if v} <= natives
        assert a["train_cases"] == ia["train_cases"] and a["val_cases"] == ia["val_cases"]
    natives = {lab["native"] for lab in e["migs_goniotomy_phase"]["labels"]}
    assert set(pa["label_values"].values()) | {pa["other_native"]} == natives == set(pa["phase_stride_s"])
    # coordinator decisions 2026-10-24: 'Other' only from videos without combined cataract surgery (PEI) and not from
    # the SPI_GSL_GT120 videos 17 and 97; 78 stays skipped
    globs = pa["other_skip_operation_types"]
    assert globs == ["PEI_*", "PEI+GT", "SPI_*"] and set(map(str, pa["other_skip_cases"])) == {"78"}
    for op in ("PEI_GT120", "PEI_GSL_GT120", "PEI_GT240", "PEI_GSL_GT180", "PEI_GSL_GT210", "PEI_GSL_GT240", "PEI+GT",
               "SPI_GSL_GT120"):
        assert m.other_skip_reason("17", "17", {"operation type": op}, set(), globs) == "combined_cataract_surgery", op
    for op in ("GT120", "GT240", "GSL_GT120", "GSL_GT240"):                       # 'Other' still comes from these
        assert m.other_skip_reason("16", "16", {"operation type": op}, set(), globs) is None, op
    holdout = Context(e["migs_goniotomy_phase"], Path("/x"), Path("/x"), {}).assign
    for eid in ENTRIES[1:]:
        assign = Context(e[eid], Path("/x"), Path("/x"), {}).assign
        assert all(assign(str(c)) == holdout(str(c)) for c in pa["train_cases"] + pa["val_cases"])


# ---- end to end on synthetic data -------------------------------------------------------------------------------------
H, W = 48, 72


def _mask_case(root, folder, stage="S frame 30", n=3, corrupt=False):
    fd, md = root / stage / folder, root / "Grayscale Images" / stage / folder
    fd.mkdir(parents=True)
    md.mkdir(parents=True)
    for i in range(n):
        stem = f"{folder}_frame_{i:05d}"
        Image.fromarray(_textured((170, 110, 100), i, H, W)).save(fd / f"{stem}.jpg")
        if corrupt:                          # a test case: any read would raise
            (md / f"{stem}.png").write_bytes(b"not a png")
            continue
        lm = np.ones((H, W), np.uint8)
        lm[0:30, 0:30] = 10                  # gonioscope 900 px
        lm[30:32, 0:40] = 12                 # TM line 80 px
        if i == 1:
            lm[40:46, 40:70] = 16            # TMH 180 px
        if i == 2:
            lm[:] = 1                        # background only
        Image.fromarray(lm).save(md / f"{stem}.png")


def _mask_entry(eid, values, natives, workers=1):
    args = {"mode": "masks", "train_cases": [83], "val_cases": [84], "test_cases": [26], "test_duplicates": {},
            "background_value": 1, "mask_values": values, "min_area": 50, "box_min_area": 50, "box_min_purity": 0.5,
            "box_min_fill": 0.0, "holdout_namespace": "migs_goniotomy", "workers": workers}
    return {"id": eid, "labels": [{"native": n} for n in natives], "split": {"use": ["train", "val"]},
            "source": {"download_group": "migs_goniotomy"}, "adapter_args": args}, args


ANN = {"83": {"video_id": 83, "subset": "training"}, "84": {"video_id": 84, "subset": "validation"},
       "26": {"video_id": 26, "subset": "testing"}}


@pytest.fixture(scope="module")
def mask_raw(tmp_path_factory):
    root = tmp_path_factory.mktemp("migs_masks")
    (root / "_downloads").mkdir()
    (root / "_downloads" / "Task I annotation.json").write_text(json.dumps(ANN))
    _mask_case(root, "83_S_O")
    _mask_case(root, "84_S_O", stage="T frame 50", n=2)
    _mask_case(root, "26_S_O", corrupt=True)                # test case: never opened
    _mask_case(root, "172_S_C", corrupt=True)               # not in the JSON: unknown, never opened
    (root / "S frame 30" / "notes").mkdir()
    return root


@pytest.mark.parametrize("workers", [1, 2])
def test_masks_mode_end_to_end(mask_raw, workers):
    values = {10: "Gonioscope", 16: "TMH", 12: None}
    entry, args = _mask_entry("migs_goniotomy_instrument", values, ["Gonioscope", "TMH", "KDB"], workers)
    ctx = Context(entry, mask_raw, mask_raw / "work", args)
    recs = list(m.iter_records(ctx))
    assert ctx.stats["skipped_split:test"] == 1 and ctx.stats["skipped_split:unknown"] == 1
    assert ctx.stats["skip:unexpected_folder:notes"] == 1 and ctx.stats["folders"] == 2
    assert ctx.stats["masks_read"] == 5 and ctx.stats["skip:no_entry_class"] == 1
    rel = {r["relpath"]: r for r in recs}
    assert sorted(rel) == ["S frame 30/83_S_O/83_S_O_frame_00000.jpg", "S frame 30/83_S_O/83_S_O_frame_00001.jpg",
                           "T frame 50/84_S_O/84_S_O_frame_00000.jpg", "T frame 50/84_S_O/84_S_O_frame_00001.jpg"]
    r = rel["S frame 30/83_S_O/83_S_O_frame_00001.jpg"]
    assert r["mask_labels"] == ["Gonioscope", "TMH"] and r["mask_values"] == {"10": "Gonioscope", "16": "TMH"}
    assert r["boxes"] == [[0.0, 0.0, 30.0, 30.0], [40.0, 40.0, 30.0, 6.0]] and r["count"] is None
    assert r["mask"].endswith("Grayscale Images/S frame 30/83_S_O/83_S_O_frame_00001.png") and r["size"] == [W, H]
    assert {x["official_split"] for x in recs if x["group"] == "84"} == {"val"}
    assert {x["group"] for x in recs} == {"83", "84"}
    anatomy, a_args = _mask_entry("migs_goniotomy_anatomy", {12: "Trabecular Meshwork", 10: None, 16: None},
                                  ["Trabecular Meshwork", "Iris"])
    a_ctx = Context(anatomy, mask_raw, mask_raw / "work", a_args)
    a_recs = list(m.iter_records(a_ctx))
    assert len(a_recs) == 4 and all(x["mask_labels"] == ["Trabecular Meshwork"] for x in a_recs)
    assert all(x["split"] == rel[x["relpath"]]["split"] for x in a_recs if x["relpath"] in rel)


def test_masks_mode_rejects_bad_args(mask_raw):
    entry, args = _mask_entry("x", {10: "Gonioscope"}, ["Gonioscope"])
    for bad, msg in (({"mask_values": {1: "Gonioscope"}}, "not a class pixel value"),
                     ({"mask_values": {10: "Iris"}}, "not a registry native"),
                     ({"mask_values": {10: None}}, "maps no value"),
                     ({"mode": "tools"}, "unknown mode"),
                     ({"train_cases": [26]}, "listed as test and as train|listed as train"),
                     ({"test_cases": []}, "missing from test_cases")):
        with pytest.raises(AdapterError, match=msg):
            list(m.iter_records(Context(entry, mask_raw, mask_raw / "work", {**args, **bad})))


def _video(path, seconds, fps=25, sar=None):
    import av
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=fps)
        s.width, s.height, s.pix_fmt, s.bit_rate = W, H, "yuv420p", 20_000_000
        if sar:
            s.codec_context.sample_aspect_ratio = sar
        for i in range(int(seconds * fps)):
            level = 40 + 20 * (i // fps) % 200          # grey level encodes the second
            a = _textured((min(255, level + 60), level, max(0, level - 20)), i, H, W)
            a[:8, :8] = level
            frame = av.VideoFrame.from_ndarray(a, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, fps)
            for pkt in s.encode(frame):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


@pytest.fixture(scope="module")
def phase_raw(tmp_path_factory):
    root = tmp_path_factory.mktemp("migs_phase")
    (root / "_downloads").mkdir()
    ann = {"83": {"video_id": 83, "subset": "training", "fps": 25.0, "duration": 8.0, "frame_count": 200,
                  "annotations": [{"segment(frames)": [0, 99], "label": "Gonioscopy"},
                                  {"segment(frames)": [50, 74], "label": "Goniotomy"}]},
           "84_1": {"video_id": 84, "subset": "validation", "fps": 25.0, "duration": 4.0, "frame_count": 100,
                    "annotations": [{"segment(frames)": [0, 99], "label": "Would closure"}]},
           "85": {"video_id": 85, "subset": "training", "fps": 25.0, "duration": 30.0, "frame_count": 750,
                  "annotations": []},
           "26": {"video_id": 26, "subset": "testing", "fps": 25.0, "duration": 4.0, "frame_count": 100,
                  "annotations": []},
           "112": {"video_id": 112, "subset": "validation", "fps": 25.0, "duration": 4.0, "frame_count": 100,
                   "annotations": []}}
    (root / "_downloads" / "Task I annotation.json").write_text(json.dumps(ann))
    _video(root / "83.mp4", 8)
    _video(root / "84 1.mp4", 4, sar=Fraction(3, 2))
    _video(root / "85.mp4", 4)                       # 4 s on disk, 30 s in the JSON: duration mismatch
    (root / "26.mp4").write_bytes(b"test video: never opened")
    (root / "273.mp4").write_bytes(b"copy of 112: never opened")
    (root / "313 Full Version.mp4").write_bytes(b"x")
    return root


def _phase_entry():
    natives = ["Gonioscopy", "Goniotomy", "Wound closure", "Other"]
    args = {"mode": "phase", "train_cases": [83, 85], "val_cases": [84, 112], "test_cases": [26],
            "test_duplicates": {}, "duplicates": {"273": "112"},
            "label_values": {"Gonioscopy": "Gonioscopy", "Goniotomy": "Goniotomy", "Would closure": "Wound closure"},
            "other_native": "Other", "nested": [["Gonioscopy", "Goniotomy"]],
            "phase_stride_s": {"Gonioscopy": 1, "Goniotomy": 1, "Wound closure": 2, "Other": 1},
            "boundary_margin_s": 0.0, "max_duration_diff_s": 0.5, "jpeg_quality": 95, "decode_threads": 1,
            "content_filter": {}, "holdout_namespace": "migs_goniotomy", "workers": 1}
    return {"id": "migs_goniotomy_phase", "labels": [{"native": n} for n in natives],
            "split": {"use": ["train", "val"]}, "source": {"download_group": "migs_goniotomy"},
            "adapter_args": args}, args


def test_phase_mode_end_to_end(phase_raw):
    entry, args = _phase_entry()
    ctx = Context(entry, phase_raw, phase_raw / "work", args)
    recs = list(m.iter_records(ctx))
    assert ctx.stats["skipped_split:test"] == 1 and ctx.stats["skip:duplicate_of:112"] == 1
    assert ctx.stats["skip:unexpected_video:313 Full Version.mp4"] == 1 and ctx.stats["skip:duration_mismatch"] == 1
    got = {r["relpath"]: r["labels"] for r in recs}
    assert got == {"83.mp4#s00000": ["Gonioscopy"], "83.mp4#s00001": ["Gonioscopy"], "83.mp4#s00002": ["Goniotomy"],
                   "83.mp4#s00003": ["Gonioscopy"], "83.mp4#s00004": ["Other"], "83.mp4#s00005": ["Other"],
                   "83.mp4#s00006": ["Other"], "83.mp4#s00007": ["Other"],
                   "84 1.mp4#s00000": ["Wound closure"], "84 1.mp4#s00002": ["Wound closure"]}
    levels = {s: 40 + 20 * s % 200 for s in range(8)}
    for r in recs:                                                   # the frame of that second was written
        corner = float(np.asarray(Image.open(r["image"]).convert("RGB"))[:6, :6, 1].mean())
        assert min(levels, key=lambda s: abs(levels[s] - corner)) == int(r["relpath"][-5:]), (r["relpath"], corner)
        assert r["group"] == r["relpath"].split(".")[0].split(" ")[0]
    sizes = {r["relpath"].split("#")[0]: tuple(r["size"]) for r in recs}
    assert sizes == {"83.mp4": (W, H), "84 1.mp4": (108, H)}           # 3:2 pixels widened to square pixels
    assert all(Image.open(r["image"]).size == tuple(r["size"]) for r in recs)
    assert {r["official_split"] for r in recs if r["group"] == "84"} == {"val"}
    first = Path(recs[0]["image"]).stat().st_mtime_ns
    assert list(m.iter_records(Context(entry, phase_raw, phase_raw / "work", args))) == recs
    assert Path(recs[0]["image"]).stat().st_mtime_ns == first          # cached frames are not rewritten


def test_phase_mode_other_skip_cases(phase_raw):
    entry, args = _phase_entry()
    full = {r["relpath"]: r["labels"] for r in m.iter_records(Context(entry, phase_raw, phase_raw / "work", args))}
    args = {**args, "other_skip_cases": {83: "annotation misses phases"}}
    ctx = Context(entry, phase_raw, phase_raw / "work", args)
    got = {r["relpath"]: r["labels"] for r in m.iter_records(ctx)}
    assert got == {k: v for k, v in full.items() if not (k.startswith("83.mp4") and v == ["Other"])}
    assert ctx.stats["skip:other_unannotated_phases"] == 4                # 83: 4-7 s; its phases are kept
    assert got["83.mp4#s00002"] == ["Goniotomy"] and got["84 1.mp4#s00000"] == ["Wound closure"]
    with pytest.raises(AdapterError, match="other_skip_cases"):
        list(m.iter_records(Context(entry, phase_raw, phase_raw / "work", {**args, "other_skip_cases": {26: "x"}})))


def test_phase_mode_other_skip_operation_types(phase_raw):
    entry, args = _phase_entry()
    full = {r["relpath"]: r["labels"] for r in m.iter_records(Context(entry, phase_raw, phase_raw / "work", args))}
    ann = json.loads((phase_raw / "_downloads" / "Task I annotation.json").read_text())
    for k, op in {"83": "PEI_GSL_GT120", "84_1": "GT120", "85": "PEI+GT", "26": "PEI_GT120", "112": "GT240"}.items():
        ann[k]["operation type"] = op
    (phase_raw / "_downloads" / "ops.json").write_text(json.dumps(ann))
    args = {**args, "annotation": "_downloads/ops.json", "other_skip_operation_types": ["PEI_*", "PEI+GT"]}
    ctx = Context(entry, phase_raw, phase_raw / "work", args)
    got = {r["relpath"]: r["labels"] for r in m.iter_records(ctx)}
    assert got == {k: v for k, v in full.items() if not (k.startswith("83.mp4") and v == ["Other"])}
    assert got["83.mp4#s00002"] == ["Goniotomy"] and got["84 1.mp4#s00000"] == ["Wound closure"]
    assert ctx.stats["skip:other_combined_cataract_surgery"] == 4 and not ctx.stats["skip:other_unannotated_phases"]
    assert ctx.stats["videos_other_skipped:combined_cataract_surgery"] == 2      # 83 and 85 (85: duration mismatch)
    ctx = Context(entry, phase_raw, phase_raw / "work", {**args, "other_skip_cases": {83: "x"}})
    assert {r["relpath"] for r in m.iter_records(ctx)} == set(got)                # 83 in both: counted once, as a case
    assert ctx.stats["skip:other_unannotated_phases"] == 4 and ctx.stats["skip:other_combined_cataract_surgery"] == 0
    for bad in ("PEI_*", ["PEI_*", ""], [3]):
        bad_args = {**args, "other_skip_operation_types": bad}
        with pytest.raises(AdapterError, match="other_skip_operation_types"):
            list(m.iter_records(Context(entry, phase_raw, phase_raw / "work", bad_args)))
    with pytest.raises(AdapterError, match="no 'operation type'"):         # globs but no field: refuse, never guess
        list(m.iter_records(Context(entry, phase_raw, phase_raw / "work", {**args, "annotation": m.ANNOTATION})))
