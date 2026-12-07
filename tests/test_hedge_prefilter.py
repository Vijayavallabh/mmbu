"""Hedge pre-filter of the Pass-2 field judge (2026-12-07): a MODEL VALUE that offers alternatives scores 0 without a
judge call (official_score.hedged_value; docs/compliance.md section 7). Synthetic values and files only; no
quarantined file is read and no judge model is loaded."""
import json

import pytest

from eval.harness_replica.official_score import field_judge_prompt, hedged_value
from eval.harness_replica.sanity import dev_score as D
from eval.judge import field_judge_check as F
from eval.judge import run_local_judge

HEDGES = ["ct or mri", "CT OR MRI", "light or fluorescence microscopy", "either human tissue or human smear",
          "ct / mri", "ct and/or mri", "obstetrics and / or gynecology", "lung, possibly heart", "lung or possibly heart",
          "possibly lung", "ct (or mri)", "lung (possibly heart)", "ct (maybe mri)", "ct (vs. mri)", "ct (mri?)",
          "brain\nor spinal cord", ["ct", "or mri"]]
NOT_HEDGES = ["ct", "computed tomography (ct)", "hematoxylin and eosin (h&e)", "ob/gyn", "radiology, oncology",
              "radiology and oncology", "orthopedics", "neither", "lung (?)", "colorectal", "gram stain", "unknown",
              ["radiology", "oncology"], None]


@pytest.mark.parametrize("v", HEDGES)
def test_values_offering_alternatives_are_hedges(v):
    assert hedged_value(v)


@pytest.mark.parametrize("v", NOT_HEDGES)
def test_single_values_lists_and_spelled_out_abbreviations_are_not(v):
    assert not hedged_value(v)


def test_the_synthetic_case_set_flags_exactly_its_hedged_cases():
    cases = F.load_cases()
    assert {c["id"] for c in cases if hedged_value(c["model"])} == {c["id"] for c in cases
                                                                   if c["category"] == "hedged"}


def test_field_judge_check_prefilter_and_stored_rereport(tmp_path):
    cases = [{"id": "h1", "category": "hedged", "field": "modality", "true": "ct", "model": "ct or mri"},
             {"id": "s1", "category": "same", "field": "modality", "true": "ct", "model": "ct"}]
    rows = [{"version": ver, **c, "target": F.TARGET[c["category"]], "verdict": 1,
             "judge_output": "Rationale: matches. [RESULT] 1"} for ver in F.VERSIONS for c in cases]
    path = tmp_path / "check.json"
    path.write_text(json.dumps({"model": "judge", "cases": "x", "n_cases": 2, "rows": rows}))
    got_cases, verdicts, head = F.stored(path)
    assert [c["id"] for c in got_cases] == ["h1", "s1"] and head["model"] == "judge"
    assert F.report(got_cases, verdicts)["v2"]["wrong"] == ["h1"]
    pre, hedged = F.with_hedge_prefilter(got_cases, verdicts)
    assert hedged == ["h1"] and pre[("v2", "h1")] == 0 and pre[("v2", "s1")] == 1
    assert F.report(got_cases, pre)["v2"]["acc"] == 1.0
    out = tmp_path / "re.json"
    assert F.main(["--stored", str(path), "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["report"]["v2"]["acc"] == 0.5 and rep["report_with_hedge_prefilter"]["v2"]["acc"] == 1.0
    assert rep["hedge_prefiltered"] == ["h1"] and "rows" not in rep


REC = {"unique_id": "u0", "task": "classification | x", "answer": "a", "options": "[]", "question": "Q?",
       "metadata_modality": "ct", "metadata_submodality": "", "metadata_specimen": "", "metadata_body_part": "chest",
       "metadata_stain": "", "metadata_medical_domain": "['Radiology']", "file_name": "images/u0.png"}


@pytest.fixture
def hedging_run(tmp_path, monkeypatch):
    root = tmp_path / D.LIVE
    root.mkdir()
    (root / "metadata.jsonl").write_text(json.dumps(REC) + "\n")
    monkeypatch.setattr(D, "ROOT", root)
    monkeypatch.setattr(D, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(D, "SCORES", tmp_path / "scores")
    d = tmp_path / "runs" / "h"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"n": 1, "model": "m", "opened_think": {}}))
    raw = json.dumps({"predicted_metadata": {"modality": "ct", "body part": "lung or heart",
                                             "medical domain": "radiology"}})
    (d / "pass2.jsonl").write_text(json.dumps({"uid": "u0", "raw": raw}) + "\n")
    # a verdict of 1 judged for the hedge before the pre-filter existed: score must not use it
    hedge_prompt = field_judge_prompt("body part", "chest", "lung or heart")
    (d / "meta_verdicts.jsonl").write_text(json.dumps(
        {"prompt_sha": D._sha(hedge_prompt), "verdict": 1, "judge_output": "Rationale: lung. [RESULT] 1"}) + "\n")
    calls = []

    def fake_judge(prompts, model=None, gpu_mem=0.85):
        calls.append(list(prompts))
        return ["Rationale: ok. [RESULT] 1" for _ in prompts], [1 for _ in prompts]

    monkeypatch.setattr(run_local_judge, "judge", fake_judge)
    return tmp_path, calls


def test_judge_meta_never_sends_a_hedge_and_score_gives_it_0(hedging_run):
    tmp, calls = hedging_run
    out = D.judge_meta("h", model="judge")
    assert out == {"judged_now": 2, "cached": 1, "hedged_not_judged": 1}            # strict and lenient share it
    assert not any("lung or heart" in p for p in calls[0])
    res = D.score("h")
    judge = res["pass2"]["judge"]
    assert judge["hedged_scored_0"] == {"strict": 1, "lenient_parse": 1}
    assert judge["per_field_strict"]["body part"] == {"n": 1, "acc": 0.0}            # the stored 1 is not used
    assert judge["field_credit_strict"] == round(2 / 3, 4) and judge["missing_verdicts"] == 0
    assert res["field_judge_version"] == D.field_judge_version()
    assert judge["hedge_prefilter_sha1"] == D.field_judge_version()["hedge_prefilter_sha1"]


def test_an_aggregate_scored_before_the_prefilter_is_not_overwritten(hedging_run):
    tmp, _ = hedging_run
    (tmp / "scores").mkdir()
    before = {"run": "h", "pass2": {"judge": {"prompt_template_sha1": D.field_judge_version()["prompt_template_sha1"]}}}
    (tmp / "scores" / "h.json").write_text(json.dumps(before))                      # 2026-12-06: same prompt, no filter
    with pytest.raises(D.Refused):
        D.score("h")
    assert json.loads((tmp / "scores" / "h.json").read_text()) == before
    assert D.score("h", score_tag="hedge")["score_tag"] == "hedge"
