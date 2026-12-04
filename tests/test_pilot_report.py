import json

from eval.pilot_report import main, paired_diff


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
