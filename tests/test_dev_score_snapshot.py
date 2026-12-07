"""dev_score --snapshot (2026-12-05): a side-by-side dev snapshot is scored under its own run tag. Synthetic files in
tmp_path only; no quarantined file is read."""
import json

import pytest

from eval.harness_replica.sanity import dev_access as A
from eval.harness_replica.sanity import dev_score as D

SHA = "cf3445eb" + "0" * 32
TAG = "@" + SHA[:12]


@pytest.fixture
def fake_dev(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "DEV", tmp_path)
    monkeypatch.setattr(D, "DEV", tmp_path)
    monkeypatch.setattr(D, "ROOT", tmp_path / "mmbu-public")
    for name, n in (("mmbu-public", 3), ("mmbu-public" + TAG, 2)):
        (tmp_path / name).mkdir()
        with open(tmp_path / name / "metadata.jsonl", "w") as f:
            for i in range(n):
                f.write(json.dumps({"unique_id": f"u{i}", "task": "classification | x"}) + "\n")
    return tmp_path


def test_use_snapshot_switches_root_and_back(fake_dev):
    assert D.use_snapshot(SHA) == TAG
    assert D.ROOT == fake_dev / ("mmbu-public" + TAG)
    assert len(D.records()) == 2
    assert D.use_snapshot(None) == ""
    assert D.ROOT == fake_dev / "mmbu-public"
    assert len(D.records()) == 3


def test_snapshot_needs_a_full_commit_hash(fake_dev):
    with pytest.raises(ValueError):
        D.use_snapshot(SHA[:8])
    assert D.ROOT == fake_dev / "mmbu-public"          # unchanged after a refusal


def test_main_tags_the_run_name_only_for_a_snapshot(fake_dev, monkeypatch):
    seen = []
    monkeypatch.setattr(D, "score",
                        lambda run, score_tag=None: seen.append((run, D.ROOT.name, score_tag)) or {"run": run})
    assert D.main(["--snapshot", SHA, "score", "--run", "r1"]) == 0
    assert D.main(["score", "--run", "r1"]) == 0
    assert D.main(["--snapshot", SHA, "score", "--run", "r1", "--score-tag", "judgev2"]) == 0
    assert seen == [("r1" + TAG, "mmbu-public" + TAG, None), ("r1", "mmbu-public", None),
                    ("r1" + TAG, "mmbu-public" + TAG, "judgev2")]


def test_main_judge_meta_takes_several_runs_and_tags_each(fake_dev, monkeypatch):
    seen = []
    monkeypatch.setattr(D, "judge_meta", lambda runs, model=None, gpu_mem=0.85: seen.append(runs) or {})
    assert D.main(["--snapshot", SHA, "judge-meta", "--run", "r1", "r2"]) == 0
    assert D.main(["judge-meta", "--run", "r1"]) == 0
    assert seen == [["r1" + TAG, "r2" + TAG], ["r1"]]


def test_main_schema_reads_the_snapshot(fake_dev, capsys):
    assert D.main(["--snapshot", SHA, "schema"]) == 0
    assert json.loads(capsys.readouterr().out)["n"] == 2
