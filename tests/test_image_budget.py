"""max_model_len against the largest image (package.validate_submission.image_budget and check_image_budget; the
packages' mmbu_eval.yaml and MMBU_EVAL.md's known issue, package.submission).

The stock Qwen3.5 processor resizes an image to at most 16,777,216 pixels, one visual token per 32x32 pixels, so one
image gives up to 16,384 visual tokens. The 4,096-token limit counts only new tokens, but input plus output must fit
max_model_len (organizer ruling relayed on 2026-12-10), so the Guide's example max_model_len 16,384 leaves no room for
the question and the reply once an image reaches about 12.6 MP. Both packages therefore set 32,768, and validate checks
max_model_len >= the processor's largest image + 4,096 new tokens + a 1,024-token prompt margin, from the package's own
preprocessor_config.json. Synthetic folders only (no GPU); the stock processor configs of this machine's base snapshots
are read where present.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from package import submission as S
from package import validate_submission as V
from tests.test_submission import STOCK_PREPROCESSOR, _dry, _export, _section

HUB = Path("/home/prachh/work/cache/huggingface/hub")
BASE_SNAPSHOTS = (HUB / "models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17",
                  HUB / "models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a")
STOCK_BUDGET = {"max_pixels": 16777216, "source": "preprocessor_config.json size.longest_edge", "capped_by_yaml": False,
                "side": 32, "max_tokens": 16384, "max_model_len": 32768, "reply_tokens": 4096, "prompt_margin": 1024,
                "needed": 21504, "room": 12288}
HEAD = ("Very large images: the processor resizes an image to at most 16,777,216 pixels (`size.longest_edge` in "
        "`preprocessor_config.json`), that is at most 16,384 visual tokens (32x32 pixels per token), and `max_model_len` "
        "is {mml}.")
FITS = (" With an image of that size and the full 4,096 new tokens, 12,288 tokens of the context remain for the chat "
        "template and the question text (computed from these settings): no image size alone makes a request exceed "
        "`max_model_len`.")
NO_ROOM = (" From an image of about 12.6 megapixels (12,288 visual tokens) on, the image and a full 4,096-token reply "
           "leave no room for the question, so the request no longer fits `max_model_len` (vLLM rejects a prompt longer "
           "than `max_model_len` and stops a reply that reaches it). A `max_model_len` of at least 21,504, or a lower "
           "`max_pixels` in `mm_processor_kwargs`, would avoid this.")


def _yaml(out: Path) -> dict:
    return yaml.safe_load((out / "mmbu_eval.yaml").read_text())


def _set_yaml(out: Path, **kw) -> None:
    (out / "mmbu_eval.yaml").write_text(S.render_yaml(dict(_yaml(out), **kw)))


def _budget_errors(r: dict) -> list[str]:
    return [e for e in r["errors"] if e.startswith("max_model_len")]


def _built(tmp_path) -> Path:
    rep = S.build(_export(tmp_path / "e"), tmp_path / "s", base="b")
    assert rep["ok"], rep["errors"]
    return tmp_path / "s"


def _image_line(md: str) -> str:
    return next(x for x in _section(md, "Known issues and workarounds").splitlines()
                if x.startswith("- Very large images"))


# ---- the packages' yaml ------------------------------------------------------------------------------------------------
def test_constants_and_the_yaml_default():
    assert V.REPLY_TOKENS == 4096 == S.YAML_DEFAULTS["max_new_tokens"] and V.PROMPT_MARGIN == 1024
    assert S.YAML_DEFAULTS["max_model_len"] == 32768 >= 16384 + V.REPLY_TOKENS + V.PROMPT_MARGIN
    assert "max_model_len" in S.GENERATION_KEYS            # dev examples and dry runs must have been run with it


@pytest.mark.parametrize("track", [3, 2])
def test_both_tracks_ship_max_model_len_32768_and_validate(tmp_path, track):
    rep = S.build(_export(tmp_path / "e"), tmp_path / "s", base="b", overrides={"track": track})
    assert rep["ok"], rep["errors"]
    y = _yaml(tmp_path / "s")
    assert y["max_model_len"] == 32768 and y["track"] == track
    assert "max_model_len: 32768\n" in (tmp_path / "s" / "mmbu_eval.yaml").read_text()
    assert rep["image_budget"] == STOCK_BUDGET


# ---- validate: from the package's own preprocessor_config.json -------------------------------------------------------
def test_validate_refuses_a_max_model_len_without_room_for_the_largest_image(tmp_path):
    out = _built(tmp_path)
    _set_yaml(out, max_model_len=16384)                  # the Guide's example and the rc2 packages' value
    r = V.validate(out)
    assert not r["ok"] and _budget_errors(r) == r["errors"] == [
        "max_model_len 16,384 < 21,504: the processor turns an image into up to 16,384 visual tokens (16,777,216 pixels, "
        "preprocessor_config.json size.longest_edge; 32x32 pixels per token), and input plus output must fit "
        "max_model_len: 4,096 new tokens and a 1,024-token margin for the chat template and the question are needed "
        "next to it (vLLM rejects a prompt longer than max_model_len)"]
    assert r["image_budget"]["room"] == -4096
    for mml, ok in ((21503, False), (21504, True), (32768, True)):           # the bound itself
        _set_yaml(out, max_model_len=mml)
        assert V.validate(out)["ok"] is ok, mml


def test_validate_reads_the_folders_own_processor_config_and_the_yaml_cap(tmp_path):
    out = _built(tmp_path)
    big = dict(STOCK_PREPROCESSOR, size={"longest_edge": 2 * 16777216, "shortest_edge": 65536})   # 32,768 tokens
    (out / "preprocessor_config.json").write_text(json.dumps(big))
    r = V.validate(out)
    assert (r["image_budget"]["max_tokens"], r["image_budget"]["needed"]) == (32768, 37888)
    assert _budget_errors(r) == r["errors"] and r["errors"][0].startswith("max_model_len 32,768 < 37,888: ")
    # a cap in mm_processor_kwargs (the runner passes it to the processor) wins over the processor config's
    _set_yaml(out, mm_processor_kwargs={"max_pixels": 4194304})
    r = V.validate(out)
    assert r["ok"], r["errors"]
    assert r["image_budget"]["source"] == "mm_processor_kwargs max_pixels" and r["image_budget"]["capped_by_yaml"]
    assert (r["image_budget"]["max_tokens"], r["image_budget"]["room"]) == (4096, 32768 - 4096 - 4096)
    _set_yaml(out, mm_processor_kwargs={"size": {"longest_edge": 1048576}})
    r = V.validate(out)
    assert r["ok"] and r["image_budget"]["max_tokens"] == 1024
    assert r["image_budget"]["source"] == "mm_processor_kwargs size.longest_edge"
    (out / "preprocessor_config.json").write_text(json.dumps({"max_pixels": 2097152, "patch_size": 14,
                                                              "merge_size": 2}))     # Qwen2-VL style: 28x28 per token
    _set_yaml(out, mm_processor_kwargs={})
    r = V.validate(out)
    assert r["ok"] and (r["image_budget"]["side"], r["image_budget"]["max_tokens"]) == (28, 2097152 // 784)


@pytest.mark.parametrize("pp", [{"patch_size": 16, "merge_size": 2}, {"size": {"longest_edge": 16777216},
                                                                       "patch_size": 16},
                                {"size": {"longest_edge": "large"}, "patch_size": 16, "merge_size": 2},
                                {"size": {"longest_edge": 16777216}, "patch_size": 0, "merge_size": 2}, []])
def test_validate_refuses_a_processor_config_that_states_no_bound(tmp_path, pp):
    out = _built(tmp_path)
    (out / "preprocessor_config.json").write_text(json.dumps(pp))
    r = V.validate(out)
    assert _budget_errors(r) == r["errors"] and "cannot be checked against the largest image" in r["errors"][0]
    assert r["image_budget"] is None


def test_validate_checks_only_vision_models(tmp_path):
    out = _built(tmp_path)
    cfg = json.loads((out / "config.json").read_text())
    del cfg["vision_config"]
    (out / "config.json").write_text(json.dumps(cfg))
    (out / "preprocessor_config.json").write_text("{}")
    r = V.validate(out)
    assert not _budget_errors(r) and r["image_budget"] is None


def test_the_stock_processor_configs_of_this_machine():
    found = [p for p in BASE_SNAPSHOTS if (p / "preprocessor_config.json").is_file()]
    if not found:
        pytest.skip("no stock Qwen3.5 base snapshot on this machine")
    for snap in found:
        assert V.image_budget(snap, S.YAML_DEFAULTS) == STOCK_BUDGET, snap
        assert V.image_budget(snap, dict(S.YAML_DEFAULTS, max_model_len=16384))["room"] == -4096


# ---- MMBU_EVAL.md: the known issue states the bound ------------------------------------------------------------------
def test_known_issue_states_the_bound_computed_from_the_settings(tmp_path):
    md = (_built(tmp_path) / "MMBU_EVAL.md").read_text()
    assert _image_line(md) == "- " + HEAD.format(mml="32,768") + FITS
    assert "megapixels" not in md and "ran with this `max_model_len`" not in md


def test_known_issue_without_room_names_the_image_size_and_the_fix(tmp_path):
    exp = _export(tmp_path / "e")
    assert S.image_limit_issue(S.image_limit(exp, dict(S.YAML_DEFAULTS, max_model_len=16384))) == \
        HEAD.format(mml="16,384") + NO_ROOM
    rep = S.build(exp, tmp_path / "s", base="b", overrides={"max_model_len": 16384})
    assert not rep["ok"] and _budget_errors(rep) == rep["errors"]          # the build states it, validation refuses it
    assert _image_line((tmp_path / "s" / "MMBU_EVAL.md").read_text()) == "- " + HEAD.format(mml="16,384") + NO_ROOM
    assert S.image_limit_issue(None) is None


def test_known_issue_names_the_dry_runs_max_model_len_only_when_it_ran_with_it(tmp_path):
    run = _dry(yaml=dict(S.YAML_DEFAULTS, team_name="T"),
               engine_args={"model": "/x", "dtype": "bfloat16", "max_model_len": 32768})
    S.build(_export(tmp_path / "e"), tmp_path / "s", base="b", runtime=run)
    line = _image_line((tmp_path / "s" / "MMBU_EVAL.md").read_text())
    assert line == "- " + HEAD.format(mml="32,768") + FITS + " The dry run below ran with this `max_model_len`."
    lim = S.image_limit(tmp_path / "s", S.YAML_DEFAULTS)
    assert "ran with this" not in S.image_limit_issue(lim, _dry())      # the run recorded no max_model_len


# ---- the dry runs that fill MMBU_EVAL.md were run under the package's settings ---------------------------------------
def test_a_dry_run_under_other_yaml_settings_is_refused_before_anything_is_written(tmp_path):
    exp, out = _export(tmp_path / "e"), tmp_path / "s"
    old = _dry(yaml=dict(S.YAML_DEFAULTS, team_name="T", max_model_len=16384))       # e.g. an rc2 dry run
    with pytest.raises(SystemExit, match=r"^--dry-run-json was run under other mmbu_eval.yaml settings: max_model_len "
                                         r"16384 there, 32768 here: run package.dry_run again on this package$"):
        S.build(exp, out, base="b", runtime=old)
    assert not out.exists()
    with pytest.raises(SystemExit, match=r"^--extra-dry-run-json #2 was run under other mmbu_eval.yaml settings"):
        S.build(exp, out, base="b", runtime=_dry(), extra_runs=[_dry(), old])
    assert not out.exists()
    assert S.build(exp, out, base="b")["ok"]
    with pytest.raises(SystemExit, match="max_model_len 16384 there"):                 # --text-only as well
        S.build(exp, out, base="b", text_only=True, runtime=old)
    # the team name and the track do not change a run; a result without a yaml (synthetic) is not checked
    same = _dry(yaml=dict(S.YAML_DEFAULTS, team_name="Other", track=2))
    assert S.build(exp, out, base="b", text_only=True, runtime=same, extra_runs=[_dry()])["ok"]
