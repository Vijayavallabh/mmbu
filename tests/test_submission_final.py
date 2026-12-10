"""MMBU_EVAL.md's last placeholders (package.submission): the Guide's eval-image-tag line, written from the versions the
dry run recorded (the official evaluation image was not available to us and is never claimed as tested). Synthetic
folders only (no GPU)."""
from __future__ import annotations

import re

from package import submission as S
from tests.test_submission import _dry, _export, _section

V32 = {"vllm": "0.32.0", "transformers": "5.19.0", "torch": "2.13.0", "tokenizers": "0.23.3",
       "flashinfer-python": "0.7.0.post1"}
STACK32 = "vLLM 0.32.0 (transformers 5.19.0, torch 2.13.0, tokenizers 0.23.3, flashinfer-python 0.7.0.post1)"


def _official_line(md: str) -> str:
    return next(x for x in md.splitlines() if x.startswith("- Official evaluation image:"))


# ---- A: the eval-image-tag line ----------------------------------------------------------------------------------------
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
    assert _official_line(md) == "- Official evaluation image: not tested. The image and its tag were not available to us."
    assert "TODO: versions tested" in _section(md, "Runner and versions tested")     # the Runner bullet still asks


def test_official_image_line_lists_every_tested_stack_once(tmp_path):
    old = _dry()                                                    # vLLM 0.30.0 (transformers 5.18.0, torch 2.13.0)
    S.build(_export(tmp_path / "e"), tmp_path / "s", base="b", runtime=_dry(versions=dict(V32)),
            extra_runs=[old, _dry(versions=dict(V32))])
    line = _official_line((tmp_path / "s" / "MMBU_EVAL.md").read_text())
    assert line.endswith(f"we tested with {STACK32} and with vLLM 0.30.0 (transformers 5.18.0, torch 2.13.0) in our "
                         "own offline environment instead.")
    assert S.runner_stack({"vllm": "0.32.0", "transformers": None}) == "vLLM 0.32.0" and S.runner_stack({}) is None
