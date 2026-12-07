"""dev_score refusals (2026-12-07): a run name tagged twice or tagged for another snapshot, a run judged or scored
against a dev copy it was not inferred on, and score without --score-tag over an aggregate of another field-judge
version. Synthetic files in tmp_path only; no quarantined file is read and no judge model is loaded."""
import json

import pytest

from eval.harness_replica.official_score import FIELD_JUDGE
from eval.harness_replica.sanity import dev_access as A
from eval.harness_replica.sanity import dev_score as D
from eval.judge import run_local_judge
from eval.judge.field_judge_check import FIELD_JUDGE_V1

SHA = "cf3445eb" + "0" * 32
TAG = "@" + SHA[:12]
OTHER = "0123456789ab" + "0" * 28
REC = {"unique_id": "u0", "task": "classification | x", "answer": "a", "options": "[]", "question": "Q?",
       "metadata_modality": "ct", "metadata_submodality": "", "metadata_specimen": "", "metadata_body_part": "chest",
       "metadata_stain": "", "metadata_medical_domain": "['Radiology']", "file_name": "images/u0.png"}


@pytest.fixture
def fake(tmp_path, monkeypatch):
    for mod in (A, D):
        monkeypatch.setattr(mod, "DEV", tmp_path)
    monkeypatch.setattr(D, "ROOT", tmp_path / D.LIVE)
    monkeypatch.setattr(D, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(D, "SCORES", tmp_path / "scores")
    for name in (D.LIVE, D.LIVE + TAG):
        (tmp_path / name).mkdir()
        (tmp_path / name / "metadata.jsonl").write_text(json.dumps(REC) + "\n")
    raw1 = json.dumps({"answer": "a", "rationale": "x"})
    raw2 = json.dumps({"predicted_metadata": {"modality": "ct", "body part": "lung", "medical domain": "radiology"}})
    for run, snap in (("live", None), ("snap" + TAG, D.LIVE + TAG), ("mislabelled", D.LIVE + TAG)):
        d = tmp_path / "runs" / run
        d.mkdir(parents=True)
        meta = {"n": 1, "model": "m", "opened_think": {}, **({"dev_snapshot": snap} if snap else {})}
        (d / "meta.json").write_text(json.dumps(meta))
        (d / "pass1.jsonl").write_text(json.dumps({"uid": "u0", "raw": raw1}) + "\n")
        (d / "pass2.jsonl").write_text(json.dumps({"uid": "u0", "raw": raw2}) + "\n")

    def no_judge(*a, **k):
        raise AssertionError("no judge may be loaded")

    monkeypatch.setattr(run_local_judge, "judge", no_judge)
    return tmp_path


def test_run_name_tags_once_and_refuses_another_tag():
    assert D.run_name("r1", "") == "r1" and D.run_name("r1", TAG) == "r1" + TAG
    assert D.run_name("r1" + TAG, TAG) == "r1" + TAG                       # not tagged twice
    for tag in ("", "@" + OTHER[:12]):
        with pytest.raises(D.Refused):
            D.run_name("r1" + TAG, tag)
    assert D.run_name("r1@cf3445eb", "") == "r1@cf3445eb"                   # not a 12-hex tag: an ordinary name


def test_main_refuses_a_tagged_run_unless_snapshot_gives_that_tag(fake, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(D, "score", lambda run, score_tag=None: seen.append(run) or {"run": run})
    monkeypatch.setattr(D, "judge_meta", lambda runs, model=None, gpu_mem=0.85: seen.append(runs) or {})
    assert D.main(["score", "--run", "r1" + TAG]) == 2
    assert D.main(["--snapshot", OTHER, "score", "--run", "r1" + TAG]) == 2
    assert D.main(["--snapshot", SHA, "judge-meta", "--run", "r1", "r2" + TAG]) == 0
    assert D.main(["--snapshot", SHA, "score", "--run", "r1" + TAG]) == 0
    assert seen == [["r1" + TAG, "r2" + TAG], "r1" + TAG]
    assert "refused" in capsys.readouterr().err


def test_judge_judge_meta_and_score_refuse_a_run_of_another_copy(fake):
    for call in (lambda: D.judge("mislabelled"), lambda: D.judge_meta(["live", "mislabelled"]),
                 lambda: D.score("mislabelled")):
        with pytest.raises(D.Refused):
            call()
    assert D.main(["score", "--run", "mislabelled"]) == 2 and not (fake / "scores").exists()
    D.use_snapshot(SHA)                                     # the snapshot copy: its own run passes, a live run not
    for call in (lambda: D.judge("live"), lambda: D.judge_meta(["snap" + TAG, "live"]), lambda: D.score("live")):
        with pytest.raises(D.Refused):
            call()
    assert D.score("snap" + TAG)["dev_snapshot"] == D.LIVE + TAG


def test_score_refuses_to_overwrite_an_aggregate_of_another_judge_version(fake):
    scores = fake / "scores"
    scores.mkdir()
    old = {"run": "live", "pass2": {"judge": {"field_credit_strict": 0.5}}}           # written before the sha existed
    (scores / "live.json").write_text(json.dumps(old))
    assert D.aggregate_field_judge_version(old) == {"prompt_template_sha1": D._sha(FIELD_JUDGE_V1)[:12]}
    with pytest.raises(D.Refused):
        D.score("live")
    assert json.loads((scores / "live.json").read_text()) == old                       # untouched
    assert D.score("live", score_tag="judgev2")["score_tag"] == "judgev2"              # beside it: allowed
    (scores / "live.json").write_text("not json")
    with pytest.raises(D.Refused):
        D.score("live")
    (scores / "live.json").unlink()
    first = D.score("live")                                                            # no aggregate yet
    assert first["field_judge_version"] == D.field_judge_version()
    assert D.field_judge_version()["prompt_template_sha1"] == D._sha(FIELD_JUDGE)[:12]
    assert D.score("live")["run"] == "live"                                            # same version: rewritten
