import copy

from data_engine.registry.qa import check_entry, label_change
from tests.test_registry import GOOD


def test_label_change_classes():
    assert label_change("subclavian_artery_right", "right subclavian artery") == "reordered"
    assert label_change("rib_left_1", "left 1st rib") == "reordered"
    assert label_change("hip_left", "left hip bone") == "expansion"
    assert label_change("BAS", "basophil") == "code_expansion"
    assert label_change("Astrocitoma T1C+", "astrocytoma") == "rename"          # drops the class qualifier
    assert label_change("Rest", "no instrument activity") == "rename"


def test_context_and_licence_flags():
    e = copy.deepcopy(GOOD)
    e["question"]["context"] = "A dermoscopic image of a possibly malignant area acquired with ISIC protocol showing barretts"
    e["license"].update(terms="CC BY-NC 4.0", tier="A")
    w = "\n".join(check_entry(e))
    assert "disease/malignancy" in w and "acronyms ['ISIC']" in w and "names class 'barretts'" in w
    assert "tier A but terms look non-commercial" in w and "nc_hidden_only" in w


def test_clean_entry_has_no_warnings():
    assert check_entry(copy.deepcopy(GOOD)) == []


def test_split_spaces_partitions_labels(tmp_path):
    import pytest
    import yaml

    from data_engine.registry.split_spaces import split_entry
    e = copy.deepcopy(GOOD)
    e["labels"] = [{"native": n, "target": n.lower(), "provenance": "README"} for n in ("B", "M", "F", "D")]
    (tmp_path / f"{e['id']}.yaml").write_text(yaml.safe_dump(e))
    with pytest.raises(ValueError, match="missing"):
        split_entry(e["id"], [{"suffix": "x", "options_name": "x", "natives": ["B"], "tasks": ["grounded_box"]}], tmp_path)
    ids = split_entry(e["id"], [
        {"suffix": "pathology", "options_name": "pathology", "natives": ["B", "M"], "tasks": ["grounded_box"],
         "targets": {"B": "benign"}},
        {"suffix": "density", "options_name": "breast density", "natives": ["F", "D"], "tasks": ["ungrounded_classification"]}],
        tmp_path)
    a = yaml.safe_load((tmp_path / f"{ids[0]}.yaml").read_text())
    assert [l["target"] for l in a["labels"]] == ["benign", "m"] and a["question"]["options_name"] == "pathology"
    assert "b" in a["labels"][0]["renderings"] and not (tmp_path / f"{e['id']}.yaml").exists()
