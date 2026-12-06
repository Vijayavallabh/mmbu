import json

from eval.pilot_report import item_correct, main, paired_diff


def test_report_scores_items_and_pairs_runs(tmp_path, capsys):
    items = [{"id": "c1", "task": "classification | toy", "answer": "PDR", "synonyms": ["proliferative DR"]},
             {"id": "c2", "task": "classification | toy", "answer": "NPDR", "synonyms": []},
             {"id": "d1", "task": "object detection | toy", "answer": "", "gt_boxes": [[10, 10, 20, 20]]}]
    (tmp_path / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    a = [{"id": "c1", "raw": "<answer>PDR</answer>"}, {"id": "c2", "raw": "<answer>mild NPDR</answer>"},
         {"id": "d1", "raw": "<answer>[50, 50, 5, 5]</answer>"}]
    b = [{"id": "c1", "raw": "<answer>proliferative DR</answer>"}, {"id": "c2", "raw": "<answer>mild NPDR</answer>"},
         {"id": "d1", "raw": "<answer>[11, 10, 20, 19]</answer>"}]
    for name, rows in (("a", a), ("b", b)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "vb.jsonl").write_text(json.dumps({"id": "c2", "verdict": 1}) + "\n")      # judge accepts 'mild NPDR'
    main(["--items", str(tmp_path / "items.jsonl"), "--run", f"a={tmp_path / 'a.jsonl'}",     # not an MSV file:
          "--run", f"b={tmp_path / 'b.jsonl'},{tmp_path / 'vb.jsonl'}", "--boot", "200",    # a smoke use (eval.msv)
          "--non-selection", "smoke"])
    rep = json.loads(capsys.readouterr().out)
    assert rep["runs"]["a"]["accuracy"] == 1 / 3 and rep["runs"]["b"]["accuracy"] == 1.0
    assert rep["paired_vs_a"]["b"]["diff"] == 2 / 3 and rep["non_selection"] == "smoke"


def test_paired_diff_interval_brackets_mean():
    a = {str(i): {"ok": i % 2 == 0} for i in range(100)}
    b = {str(i): {"ok": True} for i in range(100)}
    d = paired_diff(a, b, boot=500)
    assert d["ci95"][0] <= d["diff"] <= d["ci95"][1] and d["n"] == 100


def test_mask_items_are_scored_as_one_label():
    """Organizer reply 2026-12-04: a mask-grounded item is judged as a single label. Its answer matches exactly or as a
    documented synonym, else only by the judge; a list of labels is no match, and a one-label answer that holds a comma
    must come in its own order (no label-set equality)."""
    seg = "fine-grained classification (from segmentation) | toy"
    item = {"id": "m1", "task": seg, "answer": "liver", "synonyms": ["hepar"]}
    tag = lambda t: {"id": "m1", "raw": f"<answer>{t}</answer>"}                       # noqa: E731
    assert item_correct(item, tag("Liver"), None) == (True, True)
    assert item_correct(item, tag("hepar"), None) == (True, True)                     # a documented synonym
    assert item_correct(item, tag("liver, spleen"), None) == (False, True)            # a label list
    assert item_correct(item, tag("liver, spleen"), 1) == (True, True)                # the judge accepted it
    zone = {"id": "m2", "task": seg, "answer": "transition zone, central zone", "synonyms": []}
    assert item_correct(zone, tag("transition zone, central zone"), None)[0]
    assert not item_correct(zone, tag("central zone, transition zone"), None)[0]
