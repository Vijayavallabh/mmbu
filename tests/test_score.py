from eval.harness_replica.score import score


def test_score_mixed_tasks_and_gates():
    items = {
        "a": {"id": "a", "task": "classification | derm", "answer": "melanocytic nevus", "options": ["A) melanoma", "B) melanocytic nevus"],
              "synonyms": ["nevus"], "question": "Q"},
        "b": {"id": "b", "task": "object detection | polyp", "answer": "", "gt_boxes": [[10, 10, 50, 50]]},
        "c": {"id": "c", "task": "counting | nuclei", "answer": "12"},
        "d": {"id": "d", "task": "fine-grained classification (from segmentation) | cxr", "answer": "cardiomegaly",
              "synonyms": ["enlarged cardiac silhouette"]},
        "f": {"id": "f", "task": "fine-grained classification (from segmentation) | cxr", "answer": "effusion"},
        "e": {"id": "e", "task": "classification | derm", "answer": "melanoma", "options": [], "question": "Q"},
    }
    preds = [
        {"id": "a", "raw": "Brown network. <answer>Nevus</answer>", "container": "tags"},
        {"id": "b", "raw": "<answer>[12, 11, 48, 50]</answer>", "container": "tags"},
        {"id": "c", "raw": '{"rationale": "x", "answer": "12"}', "container": "rationale_answer"},
        {"id": "d", "raw": "<answer>Enlarged cardiac silhouette</answer>", "container": "tags", "truncated": False},
        {"id": "f", "raw": "<answer>effusion, cardiomegaly</answer>", "container": "tags"},     # a list: no match
        {"id": "e", "raw": "Rationale: x [RESULT] 1", "container": "tags", "truncated": True},
    ]
    report, reqs = score(items, preds)
    assert report["n"] == 6
    assert report["parse_rate"] == 5 / 6            # e has no tags
    assert report["truncation_rate"] == 1 / 6
    assert report["grader_directed_outputs"] == 1
    pt = report["per_task"]
    assert pt["detection"]["acc"] == 1.0
    # mask items: one label per item (organizer reply 2026-12-04): a documented synonym matches, a label list does not
    assert pt["segmentation_multilabel"] == {"n": 2, "correct": 1, "acc": 0.5}
    assert pt["single_answer"]["correct"] == 2      # a (synonym) + c (count); e wrong
    assert {r["id"] for r in reqs} == {"a", "d", "e", "f"}


def test_official_exact_match_takes_one_label_for_mask_items():
    from eval.harness_replica.official_parse import Pass1
    from eval.harness_replica.official_score import exact_match, needs_judge
    from eval.pilot_report import item_correct
    item = {"task": "fine-grained classification (from segmentation) | x", "answer": "liver",
            "synonyms": ["hepar"], "options": ["A) liver", "B) spleen", "C) None of the above"]}
    p1 = lambda t: Pass1(status="ok", value=t, text=t)                                # noqa: E731
    assert exact_match(item, p1("Liver")) and exact_match(item, p1("hepar"))
    assert not exact_match(item, p1("liver, spleen")) and needs_judge(item, p1("liver, spleen"))
    pred = {"raw": '{"final_answer": "spleen, liver", "rationale": "r"}', "container": "final_answer_rationale"}
    assert item_correct(item, pred, None) == (False, True) and item_correct(item, pred, 1) == (True, True)
