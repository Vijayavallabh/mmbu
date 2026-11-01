import json
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import riva_pap_smear as m

LV = {k: k for k in ("SCC", "HSIL", "ASCH", "LSIL", "ASCUS", "INFL", "ENDO", "NILM")}


def test_slide_of_keeps_two_word_categories():
    assert m.slide_of("HSIL_LSIL_1_20") == "HSIL_LSIL_1"
    assert m.slide_of("LSIL_45_3") == "LSIL_45" and m.slide_of("ASCUS_6_11") == "ASCUS_6"
    for bad in ("LSIL_45", "lsil_45_3", "LSIL_45_3.png", "LSIL_X_3"):
        with pytest.raises(AdapterError):
            m.slide_of(bad)


def test_mean_shift_separates_blobs_and_merges_close_points():
    X = np.array([[10.0, 10.0], [10.5, 10.2], [9.8, 10.4], [30.0, 30.0], [30.4, 29.9]])
    centres, labels = m.mean_shift(X, 2.0)
    assert len(centres) == 2
    assert labels[0] == labels[1] == labels[2] != labels[3] == labels[4]
    big = centres[labels[0]]
    assert np.allclose(big, X[:3].mean(axis=0))                  # flat kernel: the mode is the blob mean
    c1, l1 = m.mean_shift(np.array([[5.0, 5.0]]), 2.0)
    assert len(c1) == 1 and l1.tolist() == [0]


def test_cluster_keypoints_never_holds_one_annotator_twice():
    # annotator a marked two nuclei 1.5 % apart (inside one 2.0 bandwidth); b and c marked each once near them
    X = np.array([[50.0, 50.0], [51.5, 50.0], [50.1, 50.1], [51.4, 49.9]])
    who = ["a", "a", "b", "c"]
    st = Counter()
    out = m.cluster_keypoints(X, who, 2.0, 1 / 64, st)
    assert st["cluster_conflicts_bw2"] == 1
    groups = sorted(sorted(idx.tolist()) for idx, _ in out)
    assert groups == [[0, 2], [1, 3]]
    for idx, _ in out:
        names = [who[i] for i in idx]
        assert len(names) == len(set(names))
    with pytest.raises(AdapterError):                           # identical points of one annotator never separate
        m.cluster_keypoints(np.array([[1.0, 1.0], [1.0, 1.0]]), ["a", "a"], 2.0, 0.5)


def test_majority_is_strict():
    assert m.majority(["A"]) == "A"
    assert m.majority(["A", "A", "B"]) == "A" and m.majority(["A", "A", "A", "B"]) == "A"
    for tie in (["A", "B"], ["A", "A", "B", "B"], ["A", "A", "B", "C"], ["A", "B", "C"], []):
        assert m.majority(tie) is None


def test_patch_cells_single_annotator_scales_percent_to_pixels():
    ann = {"annotator_3": [{"x": 50.0, "y": 25.0, "keypointlabels": "LSIL"},
                           {"x": 10.0, "y": 10.0, "keypointlabels": ["INFL"]}]}
    cells, n = m.patch_cells(ann, 1024, 1024, LV, 2.0, 1 / 64)
    assert n == 1 and len(cells) == 2
    assert (cells[0].x, cells[0].y, cells[0].label) == (102.4, 102.4, "INFL")       # raster order
    assert (cells[1].x, cells[1].y, cells[1].label, cells[1].votes) == (512.0, 256.0, "LSIL", {"LSIL": 1})
    with pytest.raises(AdapterError, match="unknown keypoint label"):
        m.patch_cells({"annotator_1": [{"x": 1, "y": 1, "keypointlabels": "CA"}]}, 1024, 1024, LV, 2.0, 1 / 64)


def test_patch_cells_four_annotators_vote_and_take_the_central_keypoint():
    ann = {"annotator_1": [{"x": 40.0, "y": 40.0, "keypointlabels": "HSIL"},
                           {"x": 80.0, "y": 80.0, "keypointlabels": "INFL"}],
           "annotator_2": [{"x": 40.6, "y": 40.0, "keypointlabels": "HSIL"},
                           {"x": 80.2, "y": 80.0, "keypointlabels": "ASCUS"}],
           "annotator_3": [{"x": 40.3, "y": 40.1, "keypointlabels": "ASCH"}],
           "annotator_4": []}
    cells, n = m.patch_cells(ann, 1000, 1000, LV, 2.0, 1 / 64)
    assert n == 4 and len(cells) == 2
    hsil, tie = cells
    assert hsil.label == "HSIL" and hsil.votes == {"ASCH": 1, "HSIL": 2}
    assert (hsil.x, hsil.y) == pytest.approx((403.0, 401.0))      # the keypoint closest to the cluster centre
    assert tie.label is None and tie.votes == {"ASCUS": 1, "INFL": 1}


def test_square_and_crop_window_stay_inside_the_image():
    assert m.square(500, 500, 100, 1024, 1024) == [450.0, 450.0, 100.0, 100.0]
    assert m.square(20, 1010, 100, 1024, 1024) == [0.0, 960.0, 70.0, 64.0]
    assert m.crop_window(500.4, 500.6, 256, 1024, 1024) == (372, 373)
    assert m.crop_window(10, 1020, 256, 1024, 1024) == (0, 768)                       # shifted inward, never padded
    assert m.crop_window(10, 10, 256, 200, 1024) is None


def test_purity_rejects_other_classes_and_unlabelled_nuclei():
    cells = [m.Cell(100, 100, "LSIL"), m.Cell(130, 100, "LSIL"), m.Cell(300, 300, "INFL"), m.Cell(160, 160, None)]
    assert m.pure(0, cells, 50, 50, 100, 100)                    # cell 1 (same class) inside, cell 3 at 160 outside
    assert not m.pure(0, cells, 50, 50, 120, 120)                # the unlabelled nucleus at (160, 160) is inside
    assert not m.pure(0, cells, 50, 50, 300, 300)                # INFL at (300, 300) is inside
    assert not m.pure(3, cells, 0, 0, 1000, 1000)                # a cell without a class is never pure


def test_iou_of_square_windows():
    assert m.iou((0, 0), (0, 0), 256) == 1.0
    assert m.iou((0, 0), (256, 0), 256) == 0.0
    assert m.iou((0, 0), (128, 0), 256) == pytest.approx(1 / 3)


def test_select_crops_rare_first_quota_and_overlap():
    cells = [m.Cell(100 + 300 * i, 100, "NILM") for i in range(3)] + [m.Cell(100, 850, "NILM"),
                                                                       m.Cell(160, 900, "ASCUS"),
                                                                       m.Cell(700, 700, "ASCUS", {"ASCUS": 1}),
                                                                       m.Cell(730, 700, "ASCUS", {"ASCUS": 3})]
    rank = {"ASCUS": 0, "NILM": 1}
    st = Counter()
    picks = m.select_crops("LSIL_1_1", cells, 1024, 1024, 256, 2, 0.25, rank, st)
    chosen = [i for i, _ in picks]
    # NILM cell 3 and ASCUS cell 4 lie in each other's window: both impure. ASCUS (rarer) goes first and cell 6
    # (3 votes) beats cell 5 (1 vote), whose window overlaps cell 6's by IoU 0.79. The NILM quota (2) stops the third
    # of the NILM cells 0-2.
    assert chosen[0] == 6 and picks[0][1] == (602, 572)
    assert st["skip:crop_impure"] == 2 and st["skip:crop_overlap"] == 1 and st["skip:crop_quota"] == 1
    assert Counter(cells[i].label for i in chosen) == {"ASCUS": 1, "NILM": 2}
    assert set(chosen[1:]) < {0, 1, 2}


def _toy(tmp_path, side=400):
    raw = tmp_path / "raw"
    (raw / "images").mkdir(parents=True)
    (raw / "annotations").mkdir()
    rng = np.random.default_rng(0)
    for stem in ("LSIL_1_1", "LSIL_1_2", "HSIL_LSIL_1_1"):
        Image.fromarray(rng.integers(0, 255, (side, side, 3), dtype=np.uint8)).save(raw / "images" / f"{stem}.png")
    pct = lambda px: px * 100.0 / side                                              # noqa: E731
    ann = {
        "LSIL_1_1": {"annotator_2": [{"x": pct(60), "y": pct(60), "keypointlabels": "LSIL"},
                                     {"x": pct(70), "y": pct(70), "keypointlabels": "INFL"},
                                     {"x": pct(300), "y": pct(300), "keypointlabels": "NILM"}]},
        "LSIL_1_2": {f"annotator_{k}": [{"x": pct(200), "y": pct(200), "keypointlabels": lab}]
                     for k, lab in zip((1, 2, 3, 4), ("ASCH", "ASCH", "HSIL", "ASCH"))},
        "HSIL_LSIL_1_1": {"annotator_1": [{"x": pct(100), "y": pct(320), "keypointlabels": "ENDO"}]},
    }
    (raw / "annotations" / "annotations.json").write_text(json.dumps(ann))
    entry = {"id": "toy_riva", "source": {"download_group": "riva_pap_smear"}, "adapter": "custom",
             "labels": [{"native": n, "target": n, "provenance": "x"} for n in LV],
             "split": {"use": ["train", "val"], "group_key": "slide_id"},
             "adapter_args": {"label_values": LV, "point_box": 40, "crop_size": 128, "max_crops_per_class": 3,
                              "crop_max_iou": 0.25, "jpeg_quality": 95, "holdout_namespace": "riva_pap_smear",
                              "group_from": r're:(?:^|/)(?P<g>[A-Z]+(?:_[A-Z]+)?_\d+)_\d+\.png$',
                              "context_override": "crop context"}}
    return raw, entry


def test_end_to_end_records(tmp_path, monkeypatch):
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "compact"))
    raw, entry = _toy(tmp_path)
    st = Counter()
    recs = list(iter_dataset(entry, raw, stats=st, source="raw"))
    assert st["invalid_records"] == 0 and st["patches"] == 3 and st["cells"] == 5
    patches = {r["relpath"]: r for r in recs if r["boxes"]}
    crops = [r for r in recs if not r["boxes"]]
    # LSIL_1_1: the LSIL and INFL nuclei 14 px apart fall inside each other's 40-px box -> both dropped, NILM kept
    p = patches["images/LSIL_1_1.png"]
    assert p["box_labels"] == ["NILM"] and p["boxes"] == [[280.0, 280.0, 40.0, 40.0]] and p["labels"] == []
    assert p["count"] is None and p["detection_ok"] is False and p["n_annotators"] == 1 and p["group"] == "LSIL_1"
    assert st["skip:box_impure"] == 2
    # LSIL_1_2: one four-annotator cluster, ASCH by 3 of 4 votes
    q = patches["images/LSIL_1_2.png"]
    assert q["box_labels"] == ["ASCH"] and q["cell_votes"] == [{"ASCH": 3, "HSIL": 1}] and q["n_annotators"] == 4
    assert patches["images/HSIL_LSIL_1_1.png"]["group"] == "HSIL_LSIL_1"
    by_label = {r["labels"][0]: r for r in crops}
    assert set(by_label) == {"NILM", "ASCH", "ENDO"}                                # LSIL / INFL crops are impure
    endo = by_label["ENDO"]
    assert endo["crop_box"] == [36, 256, 128, 128] and endo["nucleus_xy"] == [64.0, 64.0]
    assert endo["relpath"] == "images/HSIL_LSIL_1_1.png#crop128_x36_y256" and endo["group"] == "HSIL_LSIL_1"
    assert endo["context_override"] == "crop context" and endo["source_patch"] == "images/HSIL_LSIL_1_1.png"
    with Image.open(endo["image"]) as im:
        assert im.size == (128, 128) and im.format == "JPEG"
    assert endo["image"].endswith("_derived/crops128_q95/HSIL_LSIL_1/HSIL_LSIL_1_1_x0036_y0256.jpg")
    # one slide, one side of the holdout; namespace = download group here, so core's own hash agrees
    for r in recs:
        assert r["split"] == Context({"id": "riva_pap_smear"}, raw, raw, {}).assign(r["group"])
    assert len({r["relpath"] for r in recs}) == len(recs)
    # a second run reuses the written crops
    st2 = Counter()
    again = list(iter_dataset(entry, raw, stats=st2, source="raw"))
    assert st2["crops_written"] == 0 and [r["relpath"] for r in again] == [r["relpath"] for r in recs]


def test_exclude_patches_skips_the_patch_and_rejects_unknown_stems(tmp_path, monkeypatch):
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "compact"))
    raw, entry = _toy(tmp_path)
    entry["adapter_args"]["exclude_patches"] = {"LSIL_1_2": "keypoints rotated against the stored image"}
    st = Counter()
    recs = list(iter_dataset(entry, raw, stats=st, source="raw"))
    assert st["skip:excluded_patch"] == 1 and st["patches"] == 2 and st["invalid_records"] == 0
    assert recs and not any(r["relpath"].startswith("images/LSIL_1_2.png") for r in recs)
    assert "ASCH" not in {lab for r in recs for lab in r["labels"] + r["box_labels"]}   # its only cell is gone
    assert not (raw / "_derived" / "crops128_q95" / "LSIL_1" / "LSIL_1_2_x0136_y0136.jpg").exists()
    entry["adapter_args"]["exclude_patches"] = {"LSIL_1_9": "typo"}
    with pytest.raises(AdapterError, match="exclude_patches names patches"):
        list(iter_dataset(entry, raw, source="raw"))


def test_unknown_label_string_fails_the_adapter(tmp_path, monkeypatch):
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "compact"))
    raw, entry = _toy(tmp_path)
    ann = json.loads((raw / "annotations" / "annotations.json").read_text())
    ann["LSIL_1_1"]["annotator_2"][0]["keypointlabels"] = "Sin lesion"
    (raw / "annotations" / "annotations.json").write_text(json.dumps(ann))
    with pytest.raises(AdapterError, match="LSIL_1_1: unknown keypoint label 'Sin lesion'"):
        list(iter_dataset(entry, raw, source="raw"))
