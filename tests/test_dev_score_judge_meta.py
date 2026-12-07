"""dev_score judge-meta over several runs (one judge load, shared prompts judged once) and score --score-tag (a new
aggregate file beside the earlier one), added 2026-12-06. Synthetic files in tmp_path only; no quarantined file is
read and no judge model is loaded."""
import json

import pytest

from eval.harness_replica.official_score import FIELD_JUDGE, field_judge_prompt
from eval.harness_replica.sanity import dev_score as D
from eval.judge import field_judge_check
from eval.judge import run_local_judge

REC = {"unique_id": "u0", "task": "classification | x", "answer": "a", "options": "[]", "question": "Q?",
       "metadata_modality": "ct", "metadata_submodality": "", "metadata_specimen": "homo sapiens",
       "metadata_body_part": "chest", "metadata_stain": "", "metadata_medical_domain": "['Radiology']",
       "file_name": "images/u0.png"}
ANSWERS = {"r1": {"modality": "ct", "specimen": "human tissue", "body part": "lung", "medical domain": "radiology"},
           "r2": {"modality": "ct", "specimen": "homo sapiens", "body part": "abdomen", "medical domain": "radiology"}}


def _rows(path):
    return [json.loads(line) for line in open(path)]


@pytest.fixture
def fake_runs(tmp_path, monkeypatch):
    root = tmp_path / "mmbu-public"
    root.mkdir()
    (root / "metadata.jsonl").write_text(json.dumps(REC) + "\n")
    monkeypatch.setattr(D, "ROOT", root)
    monkeypatch.setattr(D, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(D, "SCORES", tmp_path / "scores")
    for run, ans in ANSWERS.items():
        d = tmp_path / "runs" / run
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"n": 1, "model": "m", "opened_think": {}}))
        raw = json.dumps({"predicted_metadata": ans, "perception_rationale": "x"})
        (d / "pass2.jsonl").write_text(json.dumps({"uid": "u0", "raw": raw}) + "\n")
    # r1: a verdict on the pre-ruling prompt (another prompt, so it is never used); r2: one current prompt judged before
    old = field_judge_check.FIELD_JUDGE_V1.format(field="specimen", true_value="homo sapiens", model_value="human tissue")
    (tmp_path / "runs" / "r1" / "meta_verdicts.jsonl").write_text(json.dumps(
        {"prompt_sha": D._sha(old), "verdict": None, "judge_output": "Rationale: narrower. [RESULT] 0"}) + "\n")
    cached = field_judge_prompt("body part", "chest", "abdomen")
    (tmp_path / "runs" / "r2" / "meta_verdicts.jsonl").write_text(json.dumps(
        {"prompt_sha": D._sha(cached), "verdict": 0, "judge_output": "Rationale: different region. [RESULT] 0"}) + "\n")
    calls = []

    def fake_judge(prompts, model=None, gpu_mem=0.85):
        calls.append(list(prompts))
        return ["Rationale: ok. [RESULT] 1" for _ in prompts], [1 for _ in prompts]

    monkeypatch.setattr(run_local_judge, "judge", fake_judge)
    return tmp_path, calls


def test_judge_meta_judges_shared_prompts_once_in_one_load(fake_runs):
    tmp, calls = fake_runs
    out = D.judge_meta(["r1", "r2", "r1"], model="judge")
    assert len(calls) == 1 and len(calls[0]) == len(set(calls[0])) == 5     # 6 distinct prompts, 1 judged before
    assert out == {"judged_now": 5, "cached": 2, "hedged_not_judged": 0,
                   "runs": {"r1": {"new": 4, "cached": 1, "hedged_not_judged": 0},
                            "r2": {"new": 3, "cached": 1, "hedged_not_judged": 0}}}
    assert len(_rows(tmp / "runs" / "r1" / "meta_verdicts.jsonl")) == 1 + 4
    assert len(_rows(tmp / "runs" / "r2" / "meta_verdicts.jsonl")) == 1 + 3
    assert D.judge_meta("r1", model="judge") == {"judged_now": 0, "cached": 5, "hedged_not_judged": 0}
    assert len(calls) == 1


def test_score_tag_writes_beside_the_earlier_aggregate(fake_runs):
    tmp, _ = fake_runs
    D.judge_meta(["r1", "r2"], model="judge")
    (tmp / "scores").mkdir()
    (tmp / "scores" / "r1.json").write_text("earlier")
    r1 = D.score("r1", score_tag="judgev2")
    assert (tmp / "scores" / "r1.json").read_text() == "earlier"
    assert json.loads((tmp / "scores" / "r1.judgev2.json").read_text()) == r1
    assert r1["score_tag"] == "judgev2"
    judge = r1["pass2"]["judge"]
    assert judge["field_credit_strict"] == 1.0 and judge["missing_verdicts"] == 0      # the old-prompt 0 is not used
    assert judge["prompt_template_sha1"] == D._sha(FIELD_JUDGE)[:12]
    # deterministic matcher (meta-lenient, merged 2026-12-07): the narrower two now earn credit; the exact-match
    # variant keeps the old reading
    assert r1["pass2"]["field_credit_strict"] == 1.0 and r1["pass2"]["field_credit_strict_exact_match"] == 0.5
    r2 = D.score("r2")
    assert "score_tag" not in r2 and (tmp / "scores" / "r2.json").exists()
    assert r2["pass2"]["judge"]["field_credit_strict"] == 0.75                        # the cached 0 for 'abdomen'


@pytest.mark.parametrize("bad", ["", "../x", "a/b", ".x", "a b", "judge.v2"])
def test_score_tag_refuses_path_like_tags(fake_runs, bad):
    with pytest.raises(ValueError):
        D.score("r1", score_tag=bad)
    assert D.score_path("r1", "judgev2").name == "r1.judgev2.json" and D.score_path("r1").name == "r1.json"
