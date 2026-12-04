import json

from eval.metadata_eval import score, score_one


def test_score_one_synonyms_sets_and_parse():
    gt = {"modality": "mri", "medical_domain": "cardiology, radiology", "body_part": "heart"}
    ok = score_one('{"modality": "MRI", "medical_domain": ["radiology", "cardiology"], "body_part": "heart"}', gt)
    assert ok["parsed"] and ok["all_correct"] and ok["credit"] == 1.0
    part = score_one('{"modality": "ct", "medical_domain": "radiology", "body_part": "heart"}', gt)
    assert not part["all_correct"] and abs(part["credit"] - (0 + 0.5 + 1) / 3) < 1e-9
    bad = score_one("not json", gt)
    assert not bad["parsed"] and bad["credit"] == 0.0


def test_score_aggregates(tmp_path):
    items = [{"id": "a", "metadata_gt": {"modality": "mri"}}, {"id": "b", "metadata_gt": {"modality": "ct"}}]
    preds = [{"id": "a", "raw": '{"modality": "mri"}'}, {"id": "b", "raw": '{"modality": "mri"}'}]
    (tmp_path / "i.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
    (tmp_path / "p.jsonl").write_text("".join(json.dumps(x) + "\n" for x in preds))
    res = score(tmp_path / "i.jsonl", tmp_path / "p.jsonl", non_selection="smoke")   # not an MSV file (eval.msv)
    assert res["n"] == 2 and res["parse_rate"] == 1.0 and res["mean_field_credit"] == 0.5 and res["all_fields_correct"] == 0.5
    assert res["non_selection"] == "smoke"


def test_official_pass2_schema_is_scored():
    from eval.metadata_eval import OFFICIAL_PASS2, official_fields, score_one
    gt = {"body_part": "chest", "modality": "x-ray"}
    prompt = OFFICIAL_PASS2.format(fields=official_fields(gt))
    assert "identify the following metadata: body part, modality." in prompt and prompt.endswith("example: body part, modality")
    raw = '{"predicted_metadata": {"body part": "chest", "modality": "x-ray"}, "perception_rationale": "ribs visible"}'
    res = score_one(raw, gt)
    assert res["parsed"] and res["all_correct"]
