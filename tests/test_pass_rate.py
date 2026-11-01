import json

import pytest
from PIL import Image

from train.pass_rate import parse_mix, select, task_group, to_conversation


def _row(i, task, passes):
    return {"messages": [{"role": "user", "content": f"<image>q{i}"}], "images": [f"/x/{i}.png"],
            "gold": json.dumps({"task": task, "container": "tags"}), "task": task, "passes": passes,
            "rewards": [1.0] * passes + [0.0] * (8 - passes), "truncated": 0}


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_task_group():
    assert task_group("grounded_mask") == "classification"
    assert task_group("ungrounded_classification") == "classification"
    assert task_group("detection") == "detection"
    assert task_group("metadata") == "metadata"


def test_select_keeps_pass_band_and_grpo_columns(tmp_path):
    rows = [_row(i, "ungrounded_classification", p) for i, p in enumerate([0, 1, 3, 6, 7, 8])]
    _write(tmp_path / "r.jsonl", rows)
    res = select(tmp_path / "r.jsonl", tmp_path / "rl.jsonl")
    out = [json.loads(l) for l in open(tmp_path / "rl.jsonl")]
    assert res["kept"] == 3 and len(out) == 3
    assert res["pass_hist"] == {0: 1, 1: 1, 3: 1, 6: 1, 7: 1, 8: 1}
    assert all(set(r) == {"messages", "images", "gold"} for r in out)
    assert sorted(r["messages"][0]["content"] for r in out) == ["<image>q1", "<image>q2", "<image>q3"]


def test_select_mix_passes_shortfall_on(tmp_path):
    rows = ([_row(i, "ungrounded_classification", 3) for i in range(50)]
            + [_row(100 + i, "metadata", 2) for i in range(5)]
            + [_row(200 + i, "detection", 4) for i in range(50)])
    _write(tmp_path / "r.jsonl", rows)
    res = select(tmp_path / "r.jsonl", tmp_path / "rl.jsonl", total=40,
                 mix={"classification": 0.5, "metadata": 0.25, "detection": 0.25})
    assert res["kept"] == 40
    assert res["kept_by_group"]["metadata"] == 5                 # only 5 available; 5 of its 10 move on
    assert res["kept_by_group"]["classification"] + res["kept_by_group"]["detection"] == 35


def test_parse_mix():
    assert parse_mix("classification=0.6,metadata=0.2,detection=0.2") == {
        "classification": 0.6, "metadata": 0.2, "detection": 0.2}
    with pytest.raises(ValueError):
        parse_mix("classification=0.6,metadata=0.2")


def test_to_conversation_inlines_image(tmp_path):
    p = tmp_path / "a.png"
    Image.new("L", (8, 6), 128).save(p)
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "<image>What is shown?"}]
    conv = to_conversation(msgs, str(p))
    assert conv[0] == msgs[0] and msgs[1]["content"] == "<image>What is shown?"      # input untouched
    img_part, text_part = conv[1]["content"]
    assert img_part["type"] == "image_pil" and img_part["image_pil"].mode == "RGB"
    assert text_part == {"type": "text", "text": "What is shown?"}
    with pytest.raises(ValueError):
        to_conversation([{"role": "user", "content": "no marker"}], str(p))


def test_prepare_rl_refuses_undeduplicated_shards(tmp_path):
    from train.prepare_rl import prepare

    d = tmp_path / "shards" / "ds"
    d.mkdir(parents=True)
    (d / "part-00000.jsonl").write_text("")
    with pytest.raises(SystemExit, match="not deduplicated"):
        prepare([d], tmp_path / "rl.jsonl")


def test_select_task_threshold_recounts_passes(tmp_path):
    r = _row(0, "metadata", 8)
    r["rewards"] = [1.0, 1.0, 0.75, 0.75, 0.75, 0.5, 1.0, 0.75]      # every sample >= 0.5, three with all fields
    _write(tmp_path / "r.jsonl", [r])
    assert select(tmp_path / "r.jsonl", tmp_path / "a.jsonl")["kept"] == 0                    # 8/8 at 0.5
    res = select(tmp_path / "r.jsonl", tmp_path / "b.jsonl", thresholds={"metadata": 0.99})
    assert res["kept"] == 1 and res["pass_hist"] == {3: 1}
