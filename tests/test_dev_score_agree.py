"""dev_score agree (2026-12-07): aggregate Pass-1 agreement of two runs, per task group; counts only. Synthetic files
in tmp_path only; no quarantined file is read and no judge model is loaded."""
import json

import pytest

from eval.harness_replica.official_score import judge_prompt
from eval.harness_replica.official_parse import parse_pass1
from eval.harness_replica.sanity import dev_access as A
from eval.harness_replica.sanity import dev_score as D

SHA = "cf3445eb" + "0" * 32
OTHER = "0123456789ab" + "0" * 28


def _rec(uid, task, answer):
    return {"unique_id": uid, "task": task, "answer": answer, "options": "[]", "question": f"Q {uid}?",
            "metadata_modality": "ct", "metadata_medical_domain": "['Radiology']", "file_name": f"images/{uid}.png"}


RECS = [_rec("u0", "classification | x", "alpha"), _rec("u1", "classification | x", "beta"),
        _rec("u2", "object detection | polyp", "[1, 2, 3, 4]"), _rec("u3", "classification | x", "eta"),
        _rec("u4", "classification | x", "iota")]
REPLIES = {"ra": {"u0": "alpha", "u1": "gamma", "u2": [[1, 2, 3, 4]], "u3": "zeta", "u4": "iota"},
           "rb": {"u0": "alpha", "u1": "gamma", "u2": [[50, 50, 3, 4]], "u3": "delta"}}
VERDICTS = {"ra": {"u1": 1}, "rb": {"u1": 0, "u3": 1}}           # ra's u3 is never judged: it counts as wrong


def _raw(answer):
    return json.dumps({D.PASS1_ANSWER_KEY: answer, "rationale": "r"})


@pytest.fixture
def two_runs(tmp_path, monkeypatch):
    for mod in (A, D):
        monkeypatch.setattr(mod, "DEV", tmp_path)
    root = tmp_path / D.LIVE
    root.mkdir()
    (root / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in RECS))
    monkeypatch.setattr(D, "ROOT", root)
    monkeypatch.setattr(D, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(D, "SCORES", tmp_path / "scores")
    by_uid = {r["unique_id"]: r for r in RECS}
    for run, replies in REPLIES.items():
        d = tmp_path / "runs" / run
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"n": len(replies), "model": "m", "opened_think": {}}))
        (d / "pass1.jsonl").write_text("".join(json.dumps({"uid": u, "raw": _raw(a)}) + "\n"
                                               for u, a in replies.items()))
        with open(d / "verdicts.jsonl", "w") as f:
            for u, v in VERDICTS[run].items():
                p1 = parse_pass1(_raw(replies[u]), D.PASS1_ANSWER_KEY)
                f.write(json.dumps({"uid": u, "prompt_sha": D._sha(judge_prompt(D.item_for(by_uid[u]), p1)),
                                    "verdict": v}) + "\n")
    return tmp_path


def test_agree_counts_per_task_group_and_nothing_per_item(two_runs):
    out = D.agree("ra", "rb")
    assert out["per_run"] == {"a": {"n": 5, "correct": 4, "unjudged": 1}, "b": {"n": 4, "correct": 2, "unjudged": 0}}
    assert out["items_in_one_run_only"] == {"a": 1, "b": 0}
    assert out["by_task"]["classification"] == {"n": 3, "both": 1, "a_only": 1, "b_only": 1, "neither": 0,
                                                "same_reply": 2, "same_answer": 2, "same_reply_discordant": 1}
    assert out["by_task"]["object detection"] == {"n": 1, "both": 0, "a_only": 1, "b_only": 0, "neither": 0,
                                                  "same_reply": 0, "same_answer": 0, "same_reply_discordant": 0}
    assert out["overall"] == {"n": 4, "both": 1, "a_only": 2, "b_only": 1, "neither": 0, "same_reply": 2,
                              "same_answer": 2, "same_reply_discordant": 1}
    assert out["discordant_routes"] == {"a_only: detection / detection": 1, "a_only: judged / judged": 1,
                                        "b_only: unjudged / judged": 1}
    text = json.dumps(out)
    for leak in ("u0", "u3", "alpha", "gamma", "zeta", "Q u1"):
        assert leak not in text
    # the per-run totals are those of score
    for run, key in (("ra", "a"), ("rb", "b")):
        p1 = D.score(run)["pass1"]
        assert round(p1["accuracy_strict"] * p1["n"]) == out["per_run"][key]["correct"]


def test_agree_cli_and_refusals(two_runs, capsys):
    assert D.main(["agree", "--runs", "ra", "rb"]) == 0
    assert json.loads(capsys.readouterr().out) == D.agree("ra", "rb")
    assert D.main(["agree", "--runs", "ra", "ra"]) == 2
    assert D.main(["--snapshot", SHA, "agree", "--runs", "ra", "rb", "--snapshot", OTHER]) == 2
    meta = two_runs / "runs" / "rb" / "meta.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "dev_snapshot": D.LIVE + "@" + SHA[:12]}))
    with pytest.raises(D.Refused):
        D.agree("ra", "rb")
