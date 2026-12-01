"""vLLM usage statistics stay off in every vLLM entry point of the repo.

vLLM records every engine start in ~/.config/vllm/usage_stats.json and sends it to stats.vllm.ai unless
VLLM_NO_USAGE_STATS=1 or DO_NOT_TRACK=1 is set (or ~/.config/vllm/do_not_track exists, which we never create: it would
change every job on this shared account). Our entry points set both variables: the env.sh files of the uv envs, the
eval/ and package/ shell scripts (before their first command), and the Python tools that load vLLM themselves
(package.dry_run, package.identity_check and the driver package/compat_official.sh writes), before vLLM is imported.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
VARS = ("VLLM_NO_USAGE_STATS", "DO_NOT_TRACK")
ENV_SH = sorted(REPO.glob("envs/*/env.sh"))
SCRIPTS = sorted(REPO.glob("eval/*.sh")) + sorted(REPO.glob("package/*.sh"))
EXPORT = re.compile(r"^\s*export\s+(.*)$")
FIRST_COMMAND = re.compile(r"\buv run\b|\bpython3? -m\b|\bbash -c\b|^\s*(gpu|cpu|run) ")


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if k not in VARS}


def test_the_entry_points_exist():
    assert len(ENV_SH) >= 3 and {p.parent.name for p in ENV_SH} >= {"train", "compat-vllm030"}
    assert {p.name for p in SCRIPTS} >= {"eval_official.sh", "eval_checkpoint.sh", "eval_devsize.sh", "robustness.sh",
                                          "compat_official.sh", "compat_matrix.sh"}


@pytest.mark.parametrize("env_sh", ENV_SH, ids=lambda p: p.parent.name)
def test_env_sh_turns_usage_stats_off(env_sh):
    out = subprocess.run(["bash", "-c", 'source "$1" >/dev/null 2>&1; echo "$VLLM_NO_USAGE_STATS $DO_NOT_TRACK"', "_",
                          str(env_sh)], env=_clean_env(), capture_output=True, text=True, check=True).stdout
    assert out.split() == ["1", "1"]


def _exported(line: str) -> set[str]:
    m = EXPORT.match(line)
    return {w.split("=", 1)[0] for w in m.group(1).split() if w.split("=", 1)[1:] == ["1"]} if m else set()


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_shell_scripts_export_both_variables_before_their_first_command(script):
    lines = script.read_text().splitlines()
    first = next(i for i, l in enumerate(lines) if FIRST_COMMAND.search(l) and not l.lstrip().startswith("#"))
    seen = set().union(*(_exported(l) for l in lines[:first]))
    assert set(VARS) <= seen, (script.name, first)


@pytest.mark.parametrize("module", ["package.dry_run", "package.identity_check"])
def test_python_tools_set_both_variables_on_import(module):
    code = f"import os, {module}; print(os.environ.get('VLLM_NO_USAGE_STATS'), os.environ.get('DO_NOT_TRACK'))"
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=_clean_env(), capture_output=True, text=True,
                         check=True).stdout
    assert out.split() == ["1", "1"]


@pytest.mark.parametrize("path", ["package/dry_run.py", "package/identity_check.py"])
def test_python_tools_set_the_variables_before_any_vllm_import(path):
    text = (REPO / path).read_text()
    first_vllm = min(i for i in (text.find("from vllm"), text.find("import vllm")) if i >= 0)
    for v in VARS:
        assert -1 < text.find(f'os.environ["{v}"] = "1"') < first_vllm, v


def test_compat_official_driver_sets_both_variables_before_vllm():
    sh = (REPO / "package" / "compat_official.sh").read_text()
    driver = sh.split("<<'PYEOF'", 1)[1].split("\nPYEOF", 1)[0]
    first_vllm = min(i for i in (driver.find("from vllm"), driver.find("import vllm")) if i >= 0)
    for v in VARS:
        assert -1 < driver.find(f'os.environ["{v}"] = "1"') < first_vllm, v
