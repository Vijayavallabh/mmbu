"""vLLM usage statistics stay off in every vLLM entry point of the repo.

vLLM records every engine start in ~/.config/vllm/usage_stats.json and sends it to stats.vllm.ai unless
VLLM_NO_USAGE_STATS=1 or DO_NOT_TRACK=1 is set (or ~/.config/vllm/do_not_track exists, which we never create: it would
change every job on this shared account). Both variables are set by:
- the env.sh files of the uv envs and the eval/ and package/ shell scripts (before their first command);
- every repo Python module that imports vllm: it imports eval.vllm_env at module level, before its first vllm import.
  A static scan (ast) finds those modules, so a new one without the helper fails here;
- the driver that package/compat_official.sh writes (its own assignments; it runs outside the repo's packages).
"""
from __future__ import annotations

import ast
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
SCAN_DIRS = ("data_engine", "eval", "train", "package", "tools", "tests")   # never envs/ (their .venv holds vLLM itself)
REPO_PACKAGES = ("data_engine", "eval", "train", "package", "tools", "tests")
HELPER = "eval.vllm_env"
# Modules known to import vllm on 2026-12-01: the scan must find at least these (a check on the scanner itself).
KNOWN = {"data_engine/tasks/paraphrase.py", "eval/harness_replica/run_official.py", "eval/harness_replica/run_vllm.py",
         "eval/harness_replica/sanity/dev_score.py", "eval/judge/run_local_judge.py", "eval/metadata_eval.py",
         "package/dry_run.py", "package/identity_check.py", "train/grpo_plugin.py", "train/pass_rate.py",
         "train/projection_sampling.py", "train/trim_vocab.py"}


def _clean_env() -> dict:
    """The environment without the two variables. GPUs are hidden: importing a module (in envs/train some import vLLM
    or swift, hence torch) never needs one, and the GPUs are shared."""
    return dict({k: v for k, v in os.environ.items() if k not in VARS}, CUDA_VISIBLE_DEVICES="")


def _is_vllm(name: str | None) -> bool:
    return bool(name) and (name == "vllm" or name.startswith("vllm."))


def vllm_import_lines(tree: ast.AST) -> list[int]:
    """Line of every import of vllm anywhere in a module (inside functions too): import / from-import statements and
    importlib.import_module("vllm...") / __import__("vllm...") calls."""
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(_is_vllm(a.name) for a in node.names):
            lines.append(node.lineno)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and _is_vllm(node.module):
            lines.append(node.lineno)
        elif isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            arg = node.args[0] if node.args else None
            if name in ("import_module", "__import__") and isinstance(arg, ast.Constant) and \
                    isinstance(arg.value, str) and _is_vllm(arg.value):
                lines.append(node.lineno)
    return sorted(lines)


def helper_import_line(tree: ast.Module) -> int | None:
    """Line of the module-level import of eval.vllm_env (`from eval import vllm_env` or `import eval.vllm_env`)."""
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (
                node.module == HELPER or (node.module == "eval" and any(a.name == "vllm_env" for a in node.names))):
            return node.lineno
        if isinstance(node, ast.Import) and any(a.name == HELPER for a in node.names):
            return node.lineno
    return None


def vllm_modules() -> dict[str, int]:
    """Every repo Python file that imports vllm -> the line of its first vllm import."""
    out = {}
    for d in SCAN_DIRS:
        for p in sorted((REPO / d).rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            lines = vllm_import_lines(ast.parse(p.read_text(), str(p)))
            if lines:
                out[p.relative_to(REPO).as_posix()] = lines[0]
    return out


VLLM_MODULES = vllm_modules()


def _module_name(rel: str) -> str:
    return rel[:-3].replace("/", ".")


def test_the_entry_points_exist():
    assert len(ENV_SH) >= 3 and {p.parent.name for p in ENV_SH} >= {"train", "compat-vllm030"}
    assert {p.name for p in SCRIPTS} >= {"eval_official.sh", "eval_checkpoint.sh", "eval_devsize.sh", "robustness.sh",
                                          "compat_official.sh", "compat_matrix.sh"}


def test_static_scan_finds_every_known_vllm_module():
    assert KNOWN <= set(VLLM_MODULES), sorted(KNOWN - set(VLLM_MODULES))
    assert "eval/vllm_env.py" not in VLLM_MODULES            # the helper never imports vLLM itself


def test_static_scan_sees_imports_inside_functions_and_dynamic_imports():
    src = ("import os\n\ndef f():\n    from vllm import LLM\n\ndef g():\n    import importlib\n"
           "    return importlib.import_module('vllm.usage')\n\nimport vllmx\n")
    assert vllm_import_lines(ast.parse(src)) == [4, 8]
    assert helper_import_line(ast.parse("from eval import vllm_env  # noqa\nimport vllm\n")) == 1
    assert helper_import_line(ast.parse("def f():\n    from eval import vllm_env\n")) is None    # module level only


@pytest.mark.parametrize("rel", sorted(VLLM_MODULES))
def test_every_vllm_module_turns_usage_stats_off_before_importing_vllm(rel):
    tree = ast.parse((REPO / rel).read_text())
    line = helper_import_line(tree)
    assert line is not None, f"{rel} imports vllm but not {HELPER} at module level"
    assert line < VLLM_MODULES[rel], f"{rel}: {HELPER} (line {line}) after the first vllm import ({VLLM_MODULES[rel]})"


def test_the_helper_sets_both_variables_on_import():
    code = f"import os, {HELPER}; print(os.environ.get('VLLM_NO_USAGE_STATS'), os.environ.get('DO_NOT_TRACK'))"
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=_clean_env(), capture_output=True, text=True,
                         check=True).stdout
    assert out.split() == ["1", "1"]


_CHILD = """
import importlib, os, sys
try:
    importlib.import_module(sys.argv[1])
except ModuleNotFoundError as e:                       # a third-party dependency this env lacks (torch, swift, ...)
    if (e.name or '').split('.')[0] not in {packages!r}:
        print('SKIP', e.name)
        sys.exit(0)
    raise
print(os.environ.get('VLLM_NO_USAGE_STATS'), os.environ.get('DO_NOT_TRACK'))
"""


@pytest.mark.parametrize("rel", sorted(VLLM_MODULES))
def test_importing_a_vllm_module_turns_usage_stats_off(rel):
    """Runtime check in a clean environment, for the modules whose dependencies this env has."""
    out = subprocess.run([sys.executable, "-c", _CHILD.format(packages=REPO_PACKAGES), _module_name(rel)], cwd=REPO,
                         env=_clean_env(), capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    if out.stdout.startswith("SKIP"):
        pytest.skip(f"{rel}: {out.stdout.strip()} not installed in this env")
    assert out.stdout.split()[-2:] == ["1", "1"]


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


def test_shell_scripts_with_embedded_vllm_code_are_covered():
    """Python embedded in a shell script (heredoc) is not a module the scan above sees: each such script needs its own
    test, as compat_official.sh has below."""
    shells = [p for d in SCAN_DIRS for p in (REPO / d).rglob("*.sh")] + sorted(REPO.glob("envs/*/*.sh")) + \
        sorted(REPO.glob("*.sh"))
    hits = {p.relative_to(REPO).as_posix() for p in shells
            if re.search(r"^\s*(from vllm\b|import vllm\b)", p.read_text(), re.M)}
    assert hits == {"package/compat_official.sh"}


def test_compat_official_driver_sets_both_variables_before_vllm():
    sh = (REPO / "package" / "compat_official.sh").read_text()
    driver = sh.split("<<'PYEOF'", 1)[1].split("\nPYEOF", 1)[0]
    first_vllm = min(i for i in (driver.find("from vllm"), driver.find("import vllm")) if i >= 0)
    for v in VARS:
        assert -1 < driver.find(f'os.environ["{v}"] = "1"') < first_vllm, v
