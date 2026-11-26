"""tools/gmai_vl_audit.py: path parsing, format/label helpers, matching rules, scope guard and the inert audit entry.
No network access and no audit data needed."""
import copy
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import gmai_vl_audit as G  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ENTRY = yaml.safe_load((REPO / "data_engine/registry/datasets/gmai_vl_5_5m_audit.yaml").read_text())


def test_parse_image_path_both_layouts():
    p = G.parse_image_path("images/2d/cls/fundus_photography/PARAGUAY_757/images/train/1. No DR signs/115.jpg")
    assert (p["root"], p["task"], p["folder"], p["modality"]) == ("2d", "cls", "PARAGUAY_757", "fundus photography")
    assert p["rest"][-2:] == ["1. No DR signs", "115.jpg"] and G.class_dir(p["rest"]) == "1. No DR signs"
    q = G.parse_image_path("images/image-text/3d_seg_images/CT/TotalSegmentator_v2/liver/raw_img/s0001_axial_slice9.png")
    assert q["task_label"].startswith("3D segmentation") and q["modality"] == "CT" and G.class_dir(q["rest"]) == "liver"
    assert G.parse_image_path("images/2d/cls/x.png") is None


def test_split_evidence_tokens():
    assert G.split_evidence("images/test/45804.png") == "test"
    assert G.split_evidence("images/validation_data/C-NMC_test_prelim_phase_data/1.bmp") == "test"
    assert G.split_evidence("images/ultra-widefield-validation/62/62_r1.jpg") == "val"
    assert G.split_evidence("images/train/testis_01_contest.png") == ""


@pytest.mark.parametrize("subset,q,a,fmt", [
    ("percept", "<image>\nHighlight <ref>liver</ref>.", "<ref>liver</ref><box>[[1,2,3,4]]</box>", "box_output"),
    ("percept", "<image>\nIn the box <box>[[1,2,3,4]]</box>, what is shown?", "The area contains <ref>polyp</ref>.", "region_label"),
    ("percept", "<image>\nWhich type? A) Horizontal B) Vertical C) Transverse", "C", "multiple_choice"),
    ("percept", "<image>\nIs the spleen shown?", "Yes, the spleen is shown in this ultrasound image.", "yes_no"),
    ("percept", "<image>\nCount the lymphocytes.", "40", "count_number"),
    ("percept", "<image>\nWhat abnormality?", "Diabetic macular edema", "short_answer"),
    ("caption", "<image>\nDescribe.", " ".join(["word"] * 40), "caption"),
    ("instruct", "<image>\nExplain.", " ".join(["word"] * 40), "open_ended"),
])
def test_answer_format(subset, q, a, fmt):
    assert G.answer_format(subset, q, a) == fmt


def test_labels_boxes_and_refs():
    row = {"label": "glaucoma", "conversations": [
        {"from": "human", "value": "<image>\nWhere?"},
        {"from": "gpt", "value": "<ref>left femur</ref><box>[776, 594, 840, 703]</box><ref>tumor</ref><box>[[1,2,3,4],[5,6,7,8]]</box>"}]}
    assert G.explicit_labels(row)[0] == ("label_field", "glaucoma")
    assert G.ref_box_pairs(row["conversations"][1]["value"]) == [
        ("left femur", [776.0, 594.0, 840.0, 703.0]), ("tumor", [1.0, 2.0, 3.0, 4.0]), ("tumor", [5.0, 6.0, 7.0, 8.0])]
    assert G.iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0 and G.iou([0, 0, 1, 1], [5, 5, 6, 6]) == 0.0


def test_classify_label_tables():
    forms = G._label_forms({"labels": [{"native": "DC", "target": "ductal carcinoma"}, {"native": "F", "target": "fibroadenoma"}]})
    assert G.classify_label("Ductal carcinoma", ["DC"], forms) == "agree"
    assert G.classify_label("fibroadenoma", ["DC"], forms) == "other_class"
    assert G.classify_label("malignant", ["DC"], forms, "breakhis_40x") == "agree_equiv"
    assert G.classify_label("malignant", ["F"], forms, "breakhis_40x") == "other_class"
    assert G.classify_label("something else", ["DC"], forms) == "unresolved"
    bkl = G._label_forms({"labels": [{"native": "BKL", "target": "benign keratosis"}]})
    assert G.classify_label("seborrheic keratosis", ["BKL"], bkl, "isic2018") == "renamed"
    ben = G._label_forms({"labels": [{"native": "benign", "target": "benign"}]})
    assert G.classify_label("benign melanoma", ["benign"], ben, "isic2020") == "other_class"
    lym = G._label_forms({"labels": [{"native": "LYM", "target": "lymphocytes"}]})
    assert G.classify_label("lymphocyte", ["LYM"], lym) == "agree"          # plural/singular


def test_match_requires_folder_for_non_distinctive_stems():
    rec = lambda rel, lab: {"dataset_id": "x", "relpath": rel, "labels": [lab]}  # noqa: E731
    idx = {"115": [rec("1. No DR signs/115.jpg", "No DR signs")],
           "isic_0000001": [rec("ISIC_Input/ISIC_0000001.jpg", "NV")],
           "isic_0000002": [rec("T12/ISIC_0000002.jpg", "lesion"), rec("T12/ISIC_0000002.jpg", "streaks")]}
    assert G._match(idx, ["images", "train", "6. PDR", "115.jpg"]) is None             # same number, other class folder
    assert G._match(idx, ["images", "train", "1. No DR signs", "115.jpg"])["labels"] == ["No DR signs"]
    assert G._match(idx, ["images", "train", "ISIC_0000001.jpg"])["labels"] == ["NV"]   # distinctive stem
    assert G._match(idx, ["images", "train", "ISIC_0000002.png"])["labels"] == ["lesion", "streaks"]   # records merged
    assert G.distinctive("ISIC_0026319") and not G.distinctive("48_l1") and not G.distinctive("115")


def test_scope_guard_accepts_only_the_four_approved_files():
    assert sorted(G.approved_scope(ENTRY)) == sorted(G.APPROVED_FILES)
    extra = copy.deepcopy(ENTRY)
    extra["source"]["download"].append({"method": "http", "ref": ENTRY["source"]["download"][0]["ref"].replace(
        "annotations/GMAI-MM-Percept-1.3M.jsonl", "annotations/GMAI_Text_Single_1M.jsonl")})
    with pytest.raises(SystemExit, match="outside the approved audit scope"):
        G.approved_scope(extra)
    other = copy.deepcopy(ENTRY)
    other["source"]["download"][0]["ref"] = other["source"]["download"][0]["ref"].replace("General-Medical-AI", "someone")
    with pytest.raises(SystemExit):
        G.approved_scope(other)
    snapshot = copy.deepcopy(ENTRY)
    snapshot["source"]["download"] = [{"method": "hf", "ref": G.HF_REPO}]
    with pytest.raises(SystemExit):
        G.approved_scope(snapshot)


def test_audit_entry_is_inert_and_ledger_row_is_audit_only(tmp_path):
    from data_engine.build_shards import MixConfig, build_dataset
    from data_engine.registry.ledger import load_ledger, terms_hash
    from data_engine.registry.validate import validate_entry
    # GMAI-VL-5.5M was dropped as training data on 2026-11-26 (configs/denylist.yaml): the entry now fails validation
    errs = validate_entry(ENTRY)
    assert len(errs) == 1 and "is excluded (GMAI-VL-5.5M" in errs[0]
    assert ENTRY["role"] == "msv_ood" and ENTRY["audit_only"] is True and ENTRY["split"]["use"] == []
    assert ENTRY["adapter"] == "none"
    with pytest.raises(SystemExit, match="never enters training shards"):
        build_dataset(ENTRY, tmp_path, tmp_path, MixConfig())
    row = load_ledger()[G.DS_ID]
    assert row["status"] == "approved" and row["approved_by"] == "user" and row["approved_date"] == "2026-11-26"
    assert row["terms_hash"] == terms_hash(ENTRY) and "AUDIT SAMPLE ONLY" in row["notes"] and "no training" in row["notes"]


def test_source_map_consistency():
    from data_engine.guard import ComplianceError, assert_dataset_not_excluded
    from data_engine.registry.ledger import load_entries
    entries = load_entries()
    for folder, m in G.SOURCE_MAP.items():
        assert all(r in entries for r in m["registry"]), folder
        if m["excluded"]:
            with pytest.raises(ComplianceError):
                assert_dataset_not_excluded(m["source"])
    # the folder spelling 'fizpatrick17k' slips past the name guard; the map must catch it
    assert G.source_of("fizpatrick17k")["excluded"] == "Fitzpatrick17k"
