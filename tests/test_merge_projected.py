import json

import pytest

from train.merge_projected import merge


def _row(i, target):
    return {"messages": [{"role": "user", "content": f"<image>q{i}"}, {"role": "assistant", "content": target}],
            "images": [f"/img/{i}.jpg"]}


def test_merge_restores_order_and_counts_changes(tmp_path):
    data = tmp_path / "full.jsonl"
    data.write_text("".join(json.dumps(_row(i, f"t{i}")) + "\n" for i in range(4)))
    (tmp_path / "full.meta.jsonl").write_text("".join(json.dumps({"i": i}) + "\n" for i in range(4)))
    (tmp_path / "p0.jsonl").write_text("".join(json.dumps({"row": i, **_row(i, f"t{i}" if i else "new0")}) + "\n" for i in (0, 2)))
    (tmp_path / "p1.jsonl").write_text("".join(json.dumps({"row": i, **_row(i, f"t{i}")}) + "\n" for i in (3, 1)))
    res = merge(data, [tmp_path / "p0.jsonl", tmp_path / "p1.jsonl"], tmp_path / "out.jsonl")
    assert res == {"rows": 4, "changed_targets": 1, "reverted_prompt_echo": 0}
    out = [json.loads(l) for l in open(tmp_path / "out.jsonl")]
    assert [o["images"][0] for o in out] == [f"/img/{i}.jpg" for i in range(4)] and out[0]["messages"][-1]["content"] == "new0"
    assert (tmp_path / "out.meta.jsonl").read_text() == (tmp_path / "full.meta.jsonl").read_text()


def test_merge_rejects_missing_rows(tmp_path):
    data = tmp_path / "full.jsonl"
    data.write_text("".join(json.dumps(_row(i, "t")) + "\n" for i in range(2)))
    (tmp_path / "full.meta.jsonl").write_text("{}\n{}\n")
    (tmp_path / "p0.jsonl").write_text(json.dumps({"row": 0, **_row(0, "t")}) + "\n")
    with pytest.raises(SystemExit):
        merge(data, [tmp_path / "p0.jsonl"], tmp_path / "out.jsonl")


def test_merge_reverts_prompt_echo(tmp_path):
    from train.projection_sampling import PROMPT_ECHO
    data = tmp_path / "full.jsonl"
    data.write_text(json.dumps(_row(0, "t0")) + "\n")
    (tmp_path / "full.meta.jsonl").write_text("{}\n")
    (tmp_path / "p0.jsonl").write_text(json.dumps({"row": 0, **_row(0, "Matches the expert description.")}) + "\n")
    res = merge(data, [tmp_path / "p0.jsonl"], tmp_path / "out.jsonl", PROMPT_ECHO)
    assert res["reverted_prompt_echo"] == 1 and res["changed_targets"] == 0
