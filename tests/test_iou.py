import pytest

from eval.harness_replica import scoring as S


def test_iou_basic():
    assert S.iou_xywh((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert S.iou_xywh((0, 0, 10, 10), (10, 10, 5, 5)) == 0.0
    assert S.iou_xywh((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_max_iou_rule_over_all_pairs():
    gt = [(0, 0, 10, 10), (100, 100, 20, 20)]
    pred = [(50, 50, 5, 5), (101, 101, 20, 20)]
    assert S.detection_correct(pred, gt)
    assert not S.detection_correct([(50, 50, 5, 5)], gt)
    assert not S.detection_correct([], gt)


def test_judge_prompt_and_verdict():
    p = S.judge_prompt_v3(["A) melanoma", "B. nevus", "C) None of the above"], "Q?", "melanoma", "melanoma")
    assert "- melanoma\n- nevus\n- None of the above" in p
    assert p.rstrip().endswith("Rationale:")
    assert S.parse_judge_verdict("Rationale: same label. [RESULT] 1") == 1
    assert S.parse_judge_verdict("Rationale: hedged. [RESULT] 0") == 0
    assert S.parse_judge_verdict("garbage") is None


def test_metadata_field_semantics():
    syn = {"magnetic resonance imaging": {"mri"}}
    assert S.field_match("MRI", "magnetic resonance imaging") == 0.0
    assert S.field_match("MRI", "magnetic resonance imaging", synonyms=syn, mode="synonym") == 1.0
    assert S.field_match("lung", "Chest|Lung", mode="any_of") == 1.0
    assert S.field_match("pathology", "['pathology']") == 1.0
    assert S.field_match("", "x") == 0.0
    c = S.example_context_score({"modality": "light microscopy", "stain": "h&e"},
                                {"modality": "Light Microscopy", "stain": "Giemsa", "specimen": ""})
    assert c == pytest.approx(0.5)
