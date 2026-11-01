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
    res = score(tmp_path / "i.jsonl", tmp_path / "p.jsonl")
    assert res["n"] == 2 and res["parse_rate"] == 1.0 and res["mean_field_credit"] == 0.5 and res["all_fields_correct"] == 0.5
