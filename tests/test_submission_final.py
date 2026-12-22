"""MMBU_EVAL.md's last placeholders (package.submission): the Guide's eval-image-tag line, written from the versions the
dry run recorded (the official evaluation image was not available to us and is never claimed as tested), and the three
dev-set examples from eval/harness_replica/sanity/dev_examples.py (--dev-examples; refused when malformed, generated on
other weights or under other settings). validate_submission --final passes once nothing is left to fill and fails while
any placeholder remains. Synthetic folders and documents only (no dev data, no GPU)."""
from __future__ import annotations

import copy
import json
import re

import numpy as np
import pytest

from eval.harness_replica.prompts import pass1_messages, pass2_messages
from package import submission as S
from package.validate_submission import validate
from tests.test_model_card import REGISTRY, _meta, _tables
from tests.test_submission import TEMPLATE, _dry, _export, _section

V32 = {"vllm": "0.32.0", "transformers": "5.19.0", "torch": "2.13.0", "tokenizers": "0.23.3",
       "flashinfer-python": "0.7.0.post1"}
STACK32 = "vLLM 0.32.0 (transformers 5.19.0, torch 2.13.0, tokenizers 0.23.3, flashinfer-python 0.7.0.post1)"
COMMIT = "cf3445ebef3544cb974ee48926554502da9efa38"


def _request(msgs: list[dict], name: str) -> list[dict]:
    msgs = [dict(m) for m in msgs]
    msgs[-1]["content"] = [{"type": "image", "image": name}, {"type": "text", "text": msgs[-1]["content"]}]
    return msgs


def _example(i: int, task_type: str = "classification") -> dict:
    name = f"img_{i}.png"
    return {"dev_item_id": f"item-{i}", "task_type": task_type, "image_file_name": name, "order_key": "0" * 64,
            "pass1": {"messages": _request(pass1_messages(f"Which finding is shown in image {i}?",
                                                          "classification | finding"), name),
                      "reply": json.dumps({"final_answer": f"finding {i}", "rationale": "visible"}), "n_tokens": 12 + i,
                      "finish_reason": "stop"},
            "pass2": {"fields": ["modality", "body part"],
                      "messages": _request(pass2_messages(["modality", "body part"]), name),
                      "reply": json.dumps({"predicted_metadata": {"modality": "x-ray imaging", "body part": "chest"},
                                           "perception_rationale": "radiograph"}),
                      "n_tokens": 20 + i, "finish_reason": "stop"}}


def _doc(weights: dict, ycfg: dict | None = None) -> dict:
    """A dev-examples document as eval/harness_replica/sanity/dev_examples.py writes it."""
    return {"schema": S.DEV_EXAMPLES_SCHEMA, "created": "2026-12-10T09:00:00", "basis": "compliance 2 (b)",
            "package": "/x/pkg", "weights_sha256": dict(weights), "yaml": dict(ycfg or S.YAML_DEFAULTS),
            "dev_snapshot": {"commit": COMMIT, "copy": "snapshot"},
            "runner": {"versions": dict(V32), "gpu": "NVIDIA H100 80GB HBM3"},
            "selection": {"rule": "rule", "summary": "a rule summary."},
            "examples": [_example(1), _example(2, "counting"), _example(3, "fine-grained (from detection)")]}


def _base(tmp_path, exp):
    base = tmp_path / "base"
    base.mkdir()
    (base / "chat_template.jinja").write_text(TEMPLATE)
    for n in ("preprocessor_config.json", "config.json", "LICENSE"):
        (base / n).write_bytes((exp / n).read_bytes())
    return base


def _card(tmp_path):
    inv, led = _tables(tmp_path / "tables")
    meta = _meta(tmp_path / "full.meta.jsonl", {"ds_by": 3, "ds_cc0": 1})
    return {"meta": [meta], "inventory": inv, "ledger": led, "registry": REGISTRY}


@pytest.fixture
def full(tmp_path):
    """Every input a final package has: team name, base snapshot, training metadata, dry run and dev examples."""
    exp = _export(tmp_path / "export")
    kw = {"base": "Qwen/Qwen3.5-0.8B", "team_name": "Mithrl", "base_dir": _base(tmp_path, exp),
          "card": _card(tmp_path), "runtime": _dry(versions=dict(V32))}
    ycfg = dict(S.YAML_DEFAULTS, team_name="Mithrl")
    return exp, tmp_path / "pkg", kw, _doc(S.weights_sha256(exp), ycfg)


def _official_line(md: str) -> str:
    return next(x for x in md.splitlines() if x.startswith("- Official evaluation image:"))


# ---- A: the eval-image-tag line --------------------------------------------------------------------------------------
def test_official_image_line_names_the_tested_versions_and_never_claims_the_image(tmp_path):
    S.build(_export(tmp_path / "e"), tmp_path / "s", base="b", runtime=_dry(versions=dict(V32)))
    md = (tmp_path / "s" / "MMBU_EVAL.md").read_text()
    runner = _section(md, "Runner and versions tested")
    line = _official_line(md)
    assert line in runner and "TODO" not in runner
    assert line == ("- Official evaluation image: not tested. The image and its tag were not available to us; we tested "
                    f"with {STACK32} in our own offline environment instead.")
    assert not re.search(r"(tested|ran|run) (in|on|with) the official", md, re.I)


def test_official_image_line_without_a_dry_run_states_only_the_unavailable_image(tmp_path):
    S.build(_export(tmp_path / "e"), tmp_path / "s", base="b")
    md = (tmp_path / "s" / "MMBU_EVAL.md").read_text()
    assert _official_line(md) == ("- Official evaluation image: not tested. The image and its tag were not available "
                                  "to us.")
    assert "TODO: versions tested" in _section(md, "Runner and versions tested")     # the Runner bullet still asks


def test_official_image_line_lists_every_tested_stack_once(tmp_path):
    old = _dry()                                                    # vLLM 0.30.0 (transformers 5.18.0, torch 2.13.0)
    S.build(_export(tmp_path / "e"), tmp_path / "s", base="b", runtime=_dry(versions=dict(V32)),
            extra_runs=[old, _dry(versions=dict(V32))])
    line = _official_line((tmp_path / "s" / "MMBU_EVAL.md").read_text())
    assert line.endswith(f"we tested with {STACK32} and with vLLM 0.30.0 (transformers 5.18.0, torch 2.13.0) in our "
                         "own offline environment instead.")
    assert S.runner_stack({"vllm": "0.32.0", "transformers": None}) == "vLLM 0.32.0" and S.runner_stack({}) is None


# ---- B: the dev-set examples -----------------------------------------------------------------------------------------
def test_dev_examples_fill_the_section_and_final_validation_passes(full):
    exp, out, kw, doc = full
    rep = S.build(exp, out, dev_examples=doc, **kw)
    assert rep["ok"], rep["errors"]
    assert rep["dev_examples"] == {"examples": 3, "dev_snapshot": COMMIT, "weights_sha256": "equal to the package's"}
    final = validate(out, final=True)
    assert final["ok"], final["errors"]
    md = (out / "MMBU_EVAL.md").read_text()
    assert not re.search("TODO|PLACEHOLDER|TBD", md, re.I)
    sec = _section(md, "Dev-set examples with exact expected outputs")
    sha = doc["weights_sha256"]["model.safetensors"]
    assert f"public dev set (revision `{COMMIT}`)" in sec and f"(`model.safetensors` sha256 `{sha}`)" in sec
    assert ("- Selection, by a rule fixed in code before any run: a rule summary. The examples are a load check only. "
            "As items of the public dev set they also counted in the aggregate dev scores that we used to choose "
            "between finished checkpoints; they were not used individually.\n") in sec
    assert "never used for model selection" not in md
    assert ("- Settings: those in `mmbu_eval.yaml` (at most 4,096 new tokens, `enable_thinking: false`, `chat_template: "
            f"tokenizer`) with greedy decoding (temperature 0, seed 0, one generation); {STACK32} on 1x NVIDIA H100 80GB "
            "HBM3, fully offline, each request sent on its own.") in sec
    for i, e in enumerate(doc["examples"], 1):
        assert f"### Example {i}: {e['task_type']}, dev item `{e['dev_item_id']}`\n" in sec
        assert f"- Image: `{e['image_file_name']}` (the dev-set image file; not included here)" in sec
        for key, name in (("pass1", "Pass 1"), ("pass2", "Pass 2")):
            q = e[key]
            assert f"{name} request (chat messages):\n\n```json\n{S.request_json(q['messages'])}\n```" in sec
            assert f"Expected {name} reply ({q['n_tokens']:,} generated tokens):\n\n```\n{q['reply']}\n```" in sec
    assert "JSON string" not in sec                                     # no reply needs the exact-text note
    assert "<image" not in sec and "image_pil" not in sec


@pytest.mark.parametrize("drop,needle", [
    ("dev_examples", "MMBU_EVAL.md still has placeholders"), ("runtime", "MMBU_EVAL.md still has placeholders"),
    ("base_dir", "MMBU_EVAL.md still has placeholders"), ("team_name", "team_name is a placeholder"),
    ("card", "README.md still has placeholders"),
])
def test_final_validation_fails_while_any_placeholder_remains(full, drop, needle):
    exp, out, kw, doc = full
    kw = dict(kw, dev_examples=doc)
    if drop == "team_name":
        kw["team_name"] = S.TEAM_PLACEHOLDER
    else:
        kw.pop(drop)
    rep = S.build(exp, out, **kw)
    assert rep["ok"], rep["errors"]                                     # placeholders are warnings without --final
    final = validate(out, final=True)
    assert not final["ok"] and any(needle in e for e in final["errors"]), final["errors"]
    assert all(e.startswith("PLACEHOLDER") for e in final["errors"])


def test_text_only_rewrite_takes_the_dev_examples_and_keeps_every_other_file(full):
    exp, out, kw, doc = full
    assert S.build(exp, out, **kw)["ok"]
    assert "TODO(dev-sanity)" in (out / "MMBU_EVAL.md").read_text() and not validate(out, final=True)["ok"]
    before = {p.name: p.read_bytes() for p in out.iterdir() if p.name not in S.TEXT_FILES}
    rep = S.build(exp, out, text_only=True, dev_examples=doc, **kw)
    assert rep["ok"] and rep["text_only"] == ["README.md", "TRAINING_DATA.md", "MMBU_EVAL.md"]
    assert {p.name: p.read_bytes() for p in out.iterdir() if p.name not in S.TEXT_FILES} == before
    assert validate(out, final=True)["ok"]


def test_dev_examples_of_other_weights_are_refused_before_anything_is_written(full):
    exp, out, kw, doc = full
    other = copy.deepcopy(doc)
    other["weights_sha256"]["model.safetensors"] = "0" * 64
    with pytest.raises(SystemExit, match="generated on other weights"):
        S.build(exp, out, dev_examples=other, **kw)
    assert not out.exists()
    assert S.build(exp, out, **kw)["ok"]
    md = (out / "MMBU_EVAL.md").read_text()
    for bad in (other, dict(doc, weights_sha256={**doc["weights_sha256"], "model-00002.safetensors": "1" * 64})):
        with pytest.raises(SystemExit, match="generated on other weights"):
            S.build(exp, out, text_only=True, dev_examples=bad, **kw)
    assert (out / "MMBU_EVAL.md").read_text() == md                    # the text-only rewrite wrote nothing either


def _broken(doc: dict, what: str) -> dict:
    d = copy.deepcopy(doc)
    e = d["examples"][0]
    if what == "schema":
        d["schema"] = "mmbu-dev-examples/0"
    elif what == "two":
        d["examples"] = d["examples"][:2]
    elif what == "reply":
        del e["pass2"]["reply"]
    elif what == "truncated":
        e["pass1"]["finish_reason"] = "length"
    elif what == "path":
        e["image_file_name"] = "images/img_1.png"
    elif what == "repeat":
        d["examples"][1]["dev_item_id"] = e["dev_item_id"]
    elif what == "commit":
        d["dev_snapshot"]["commit"] = COMMIT[:12]
    elif what == "messages":
        e["pass1"]["messages"] = "a prompt"
    elif what == "runner":
        d["runner"]["versions"] = {"transformers": "5.19.0"}
    elif what == "sha":
        d["weights_sha256"] = {"model.safetensors": "abc"}
    return d


@pytest.mark.parametrize("what,needle", [
    ("schema", "schema"), ("two", "exactly 3"), ("reply", "pass2.reply"),
    ("truncated", "did not end on the model's stop"), ("path", "bare file name"), ("repeat", "repeat a dev item"),
    ("commit", "40-hex"), ("messages", "chat messages"), ("runner", "no vLLM version"), ("sha", "weights_sha256"),
])
def test_malformed_dev_examples_are_refused(full, what, needle):
    exp, out, kw, doc = full
    assert S.dev_examples_problems(doc) == []
    with pytest.raises(SystemExit, match=needle):
        S.build(exp, out, dev_examples=_broken(doc, what), **kw)
    assert not out.exists()


@pytest.mark.parametrize("key,value", [("max_new_tokens", 2048), ("enable_thinking", True), ("dtype", "float16"),
                                       ("chat_template", "organizer_default"),
                                       ("mm_processor_kwargs", {"max_pixels": 1}),
                                       ("max_model_len", 16384)])        # generated on a package before 32,768
def test_dev_examples_under_other_settings_are_refused(full, key, value):
    exp, out, kw, doc = full
    doc["yaml"][key] = value
    with pytest.raises(SystemExit, match=f"other mmbu_eval.yaml settings: {key} "):
        S.build(exp, out, dev_examples=doc, **kw)


def test_team_name_and_track_do_not_change_a_reply(full):
    exp, out, kw, doc = full
    doc["yaml"].update(team_name=S.TEAM_PLACEHOLDER, track=2)          # e.g. generated before the final team name
    assert S.build(exp, out, dev_examples=doc, **kw)["ok"]


def test_dev_examples_with_cast_fp32_need_the_text_only_rewrite(full):
    exp, out, kw, doc = full
    with pytest.raises(SystemExit, match="--text-only"):
        S.build(exp, out, cast_fp32=True, dev_examples=doc, **kw)
    assert not out.exists()
    assert S.build(exp, out, cast_fp32=True, **kw)["ok"]
    cast = _doc(S.weights_sha256(out), doc["yaml"])
    assert cast["weights_sha256"] != doc["weights_sha256"]
    assert S.build(exp, out, cast_fp32=True, text_only=True, dev_examples=cast, **kw)["ok"]
    assert validate(out, final=True)["ok"]


def test_cli_takes_the_dev_examples_json_and_refuses_one_inside_out(full, tmp_path):
    exp, out, kw, doc = full
    j = tmp_path / "pkg_work" / "dev_examples.json"
    j.parent.mkdir()
    j.write_text(json.dumps(doc))
    dry = tmp_path / "pkg_work" / "dry_run.json"
    dry.write_text(json.dumps(kw["runtime"]))
    args = ["--export", str(exp), "--out", str(out), "--base", kw["base"], "--team-name", "Mithrl", "--base-dir",
            str(kw["base_dir"]), "--dry-run-json", str(dry)]
    assert S.main(args + ["--dev-examples", str(j)]) == 0
    md = (out / "MMBU_EVAL.md").read_text()
    assert "### Example 3: fine-grained (from detection)" in md and "TODO(dev-sanity)" not in md
    inside = out / "dev_examples.json"
    inside.write_text(json.dumps(doc))
    with pytest.raises(SystemExit) as e:
        S.main(args + ["--text-only", "--dev-examples", str(inside)])
    assert e.value.code == 2
    bad = tmp_path / "pkg_work" / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(SystemExit) as e:
        S.main(args + ["--text-only", "--dev-examples", str(bad)])
    assert e.value.code == 2


def test_code_blocks_hold_any_reply_exactly(full):
    exp, out, kw, doc = full
    doc["examples"][0]["pass1"]["reply"] = 'Here:\n```json\n{"final_answer": "x"}\n```'
    doc["examples"][1]["pass2"]["reply"] = '{"predicted_metadata": {}}\n'
    assert S.build(exp, out, dev_examples=doc, **kw)["ok"]
    sec = _section((out / "MMBU_EVAL.md").read_text(), "Dev-set examples with exact expected outputs")
    assert '````\nHere:\n```json\n{"final_answer": "x"}\n```\n````' in sec          # a longer fence around backticks
    assert ("which the block above cannot show exactly):\n\n```json\n" + json.dumps('{"predicted_metadata": {}}\n')
            + "\n```") in sec
    assert validate(out, final=True)["ok"]


def test_weights_sha256_covers_every_safetensors_file(tmp_path):
    from tests.test_submission import _write_st
    tmp_path.joinpath("a").mkdir()
    for n in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
        _write_st(tmp_path / "a" / n, {"w": np.ones(2, np.float16) * len(n)})
    (tmp_path / "a" / "config.json").write_text("{}")
    got = S.weights_sha256(tmp_path / "a")
    assert list(got) == ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    import hashlib
    assert got["model-00001-of-00002.safetensors"] == hashlib.sha256(
        (tmp_path / "a" / "model-00001-of-00002.safetensors").read_bytes()).hexdigest()
