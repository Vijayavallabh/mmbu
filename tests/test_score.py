from eval.harness_replica.score import score


def test_score_mixed_tasks_and_gates():
    items = {
        "a": {"id": "a", "task": "classification | derm", "answer": "melanocytic nevus", "options": ["A) melanoma", "B) melanocytic nevus"],
              "synonyms": ["nevus"], "question": "Q"},
        "b": {"id": "b", "task": "object detection | polyp", "answer": "", "gt_boxes": [[10, 10, 50, 50]]},
        "c": {"id": "c", "task": "counting | nuclei", "answer": "12"},
        "d": {"id": "d", "task": "fine-grained classification (from segmentation) | cxr", "answer": "effusion, cardiomegaly"},
        "e": {"id": "e", "task": "classification | derm", "answer": "melanoma", "options": [], "question": "Q"},
    }
    preds = [
        {"id": "a", "raw": "Brown network. <answer>Nevus</answer>", "container": "tags"},
        {"id": "b", "raw": "<answer>[12, 11, 48, 50]</answer>", "container": "tags"},
        {"id": "c", "raw": '{"rationale": "x", "answer": "12"}', "container": "rationale_answer"},
        {"id": "d", "raw": "<answer>cardiomegaly, effusion</answer>", "container": "tags", "truncated": False},
        {"id": "e", "raw": "Rationale: x [RESULT] 1", "container": "tags", "truncated": True},
    ]
    report, reqs = score(items, preds)
    assert report["n"] == 5
    assert report["parse_rate"] == 4 / 5            # e has no tags
    assert report["truncation_rate"] == 1 / 5
    assert report["grader_directed_outputs"] == 1
    pt = report["per_task"]
    assert pt["detection"]["acc"] == 1.0
    assert pt["segmentation_multilabel"]["acc"] == 1.0
    assert pt["single_answer"]["correct"] == 2      # a (synonym) + c (count); e wrong
    assert {r["id"] for r in reqs} == {"a", "d", "e"}
