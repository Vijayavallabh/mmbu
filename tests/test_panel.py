import json

import eval.msv as M
from eval.panel.run_panel import correct_map


def test_judge_verdicts_keyed_by_model_slug(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "MSV_ROOT", tmp_path)            # MSV-Hard reads filtered MSV files only (eval.msv)
    items = tmp_path / "items_f2.jsonl"
    items.write_text(json.dumps({"id": "i1", "task": "classification | toy", "answer": "PDR", "synonyms": [],
                                 "options": ["A) PDR", "B) NPDR"]}) + "\n")
    preds = tmp_path / "preds_Qwen__Qwen3-VL-8B-Instruct.jsonl"
    preds.write_text(json.dumps({"id": "i1", "raw": "<answer>proliferative diabetic retinopathy</answer>"}) + "\n")
    assert correct_map(items, preds, {}) == {"i1": False}
    assert correct_map(items, preds, {"Qwen__Qwen3-VL-8B-Instruct::i1": 1}) == {"i1": True}
