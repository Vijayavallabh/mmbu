"""The identical-file rule shared by the glaucoma adapters (data_engine/adapters/custom/identical_files.py): natural order,
groups of equal digests, the check against the registry's record, keep-one / drop-all by label agreement, the kept-count
check and the merging of holdout units (patients) that share an identical file."""
from collections import Counter
from pathlib import Path

import pytest

from data_engine.adapters.core import AdapterError, Context
import data_engine.adapters.custom.identical_files as m


def ctx(**args) -> Context:
    return Context({"id": "toy", "split": {"use": ["train"]}}, Path("/nonexistent"), Path("/nonexistent"), args)


def test_sha256_file(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"abc")
    assert m.sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_natural_order():
    keys = ["Bosch/Image120.JPG", "Bosch/Image102.JPG", "110_0.jpg", "65_5.jpg", "early_glaucoma/193.png",
            "normal_control/706.png", "Bosch/P7_Image2.JPG"]
    assert sorted(keys, key=m.natural_key) == ["65_5.jpg", "110_0.jpg", "Bosch/Image102.JPG", "Bosch/Image120.JPG",
                                               "Bosch/P7_Image2.JPG", "early_glaucoma/193.png", "normal_control/706.png"]


def test_identical_groups_are_sorted_and_singletons_left_out():
    digests = {"110_0.jpg": "x", "65_5.jpg": "x", "1_0.jpg": "y", "9_1.jpg": "z", "9_0.jpg": "z", "9_2.jpg": "z"}
    assert m.identical_groups(digests) == [["9_0.jpg", "9_1.jpg", "9_2.jpg"], ["65_5.jpg", "110_0.jpg"]]


@pytest.mark.parametrize("recorded", [None, [["a"]], [["a", "b"], ["b", "a"]], [["a", "b"], ["b", "c"]]])
def test_check_recorded_refuses_a_missing_or_malformed_record(recorded):
    with pytest.raises(AdapterError):
        m.check_recorded([["a", "b"]], recorded, "toy")


def test_check_recorded_compares_sets_of_sets():
    m.check_recorded([["a", "b"], ["c", "d", "e"]], [["e", "c", "d"], ["b", "a"]], "toy")
    m.check_recorded([], [], "toy")
    with pytest.raises(AdapterError, match="found but not recorded"):
        m.check_recorded([["a", "b"]], [], "toy")
    with pytest.raises(AdapterError, match="recorded but not found"):
        m.check_recorded([], [["a", "b"]], "toy")
    with pytest.raises(AdapterError):                                     # a third copy the record does not name
        m.check_recorded([["a", "b", "c"]], [["a", "b"]], "toy")


def test_resolve_keeps_the_first_of_an_agreeing_group_and_drops_a_disagreeing_group_whole():
    groups = [["a1", "a2", "a3"], ["b1", "b2"]]
    labels = {"a1": ("x",), "a2": ("x",), "a3": ("x",), "b1": ("x",), "b2": ("y",)}
    assert m.resolve(groups, labels) == {"a2": "identical_copy", "a3": "identical_copy",
                                         "b1": "identical_label_conflict", "b2": "identical_label_conflict"}


def test_apply_counts_and_checks():
    digests = {"k1": "d1", "k2": "d1", "k3": "d2", "k4": "d2", "k5": "d3"}
    labels = {"k1": ("x",), "k2": ("x",), "k3": ("x",), "k4": ("y",), "k5": ("y",)}
    c = ctx(identical_groups=[["k1", "k2"], ["k3", "k4"]], expected_kept_counts={"x": 1, "y": 1})
    kept, groups = m.apply_rule(c, "toy", digests, labels)
    assert kept == {"k1", "k5"} and groups == [["k1", "k2"], ["k3", "k4"]]
    assert c.stats == Counter({"identical_groups": 2, "identical_files": 4, "identical_label_conflict_groups": 1,
                               "drop:identical_copy": 1, "drop:identical_label_conflict": 2})
    with pytest.raises(AdapterError, match="expected_kept_counts"):
        m.apply_rule(ctx(identical_groups=[["k1", "k2"], ["k3", "k4"]], expected_kept_counts={"x": 2, "y": 1}), "toy",
                     digests, labels)
    with pytest.raises(AdapterError, match="needs its labels"):
        m.apply_rule(ctx(identical_groups=[]), "toy", {"k1": "d1"}, {})


def test_components_merge_units_through_chains_whatever_the_labels():
    unit_of = {"65_5": "65", "110_0": "110", "81_0": "81", "110_2": "110", "81_2": "81", "180_2": "180", "7_0": "7",
               "56_0": "56", "56_1": "56"}
    groups = [["65_5", "110_0"], ["81_0", "110_2"], ["81_2", "180_2"], ["56_0", "56_1"]]
    linked = m.components(unit_of, groups)
    assert linked["65"] == linked["81"] == linked["110"] == linked["180"] == ("65", "81", "110", "180")
    assert linked["7"] == ("7",) and linked["56"] == ("56",) and len(set(linked.values())) == 3
