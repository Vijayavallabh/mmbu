"""Tests of tools/v96/pins.py and tools/v96/PINS.txt (the v9.6a pins; addendum section 5.6, NA-15), on a throwaway clone
of this repository that holds the working PINS.txt and pins.py as its own commit. The pinned files are read, never
written: a test that changes a file changes a copy."""
from __future__ import annotations

import datetime as dt
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PINNED_DATA = Path("/home/prachh/work/mmbu/msv/v1cu/items_f_f2.jsonl")
pytestmark = pytest.mark.skipif(not PINNED_DATA.is_file(), reason="the pinned files are not on this machine")

spec = importlib.util.spec_from_file_location("v96_pins_under_test", REPO / "tools" / "v96" / "pins.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
ADDENDUM = "docs/overhaul_addendum_newdata_2026-12-21.md"


def run_git(repo: Path, *args: str) -> str:
    who = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    return subprocess.run(["git", "-C", str(repo), *who, *args], check=True, capture_output=True, text=True).stdout


@pytest.fixture(scope="module")
def clone(tmp_path_factory):
    c = tmp_path_factory.mktemp("v96pins") / "repo"
    subprocess.run(["git", "clone", "-q", "--shared", str(REPO), str(c)], check=True, capture_output=True)
    for rel in (P.PINS_REL, "tools/v96/pins.py"):
        (c / rel).parent.mkdir(parents=True, exist_ok=True)
        (c / rel).write_bytes((REPO / rel).read_bytes())
    run_git(c, "add", "-A")
    run_git(c, "commit", "-q", "--allow-empty", "-m", "pins under test")
    return c


@pytest.fixture
def repo(clone):
    start = run_git(clone, "rev-parse", "HEAD").strip()
    yield clone
    run_git(clone, "reset", "-q", "--hard", start)
    run_git(clone, "clean", "-fdq")


def set_pin(repo: Path, key: str, value: str, commit: bool = True) -> None:
    f = repo / P.PINS_REL
    text, n = re.subn(rf"(?m)^{key}=.*$", lambda _: f"{key}={value}", f.read_text())
    assert n == 1
    f.write_text(text)
    if commit:
        run_git(repo, "commit", "-qam", key)


def problems(repo: Path, stage: int = 1) -> list[str]:
    return P.check(stage, repo)[1]


# --- the real pins -----------------------------------------------------------------------------------------------------
def test_stage_1_holds_on_the_real_files_and_opens_no_dev_file_and_nothing_of_x(clone):
    code = ("import sys\nopened = []\n"
            "sys.addaudithook(lambda e, a: opened.append(str(a[0])) if e == 'open' else None)\n"
            f"sys.path.insert(0, {str(clone / 'tools' / 'v96')!r})\nimport pins\n"
            "rc = pins.main(['check-pins', '--stage', '1'])\n"
            "assert any(p.endswith('v1cu/items_f_f2.jsonl') for p in opened)\n"
            "print([p for p in opened if 'dev_scores' in p or 'dev_quarantine' in p or 'eval_moe' in p])\nsys.exit(rc)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=clone)
    assert r.returncode == 0, r.stdout + r.stderr
    verdict, touched = r.stdout.splitlines()
    assert verdict.startswith("PINS OK stage 1: ") and touched == "[]"


def test_the_cutoffs_are_the_times_the_rules_name():
    rules, pins = P.rule_sections((REPO / ADDENDUM).read_text()), P.parse((REPO / P.PINS_REL).read_text())[0]
    phrases = {"CUTOFF_READY_EARLIEST": "READY cutoff:** max({}", "CUTOFF_READY_LATEST": "at the latest {}",
               "CUTOFF_FREEZE_N2_N3": "by {} for N2 and N3", "CUTOFF_FREEZE_N2_ALONE": "by {} for N2 alone",
               "CUTOFF_LAST_TRAIN_START": "No N training stage starts after {}",
               "CUTOFF_N3_GPUS36_STOP": "launch + 8.8 h ≤ {}", "CUTOFF_N3": "its seventh export, or {}",
               "CUTOFF_N3_FOURTH_EXPORT": "at its fourth export, by {}", "CUTOFF_N2": "exist, by {} at the latest",
               "CUTOFF_X_DUE": "K4's latest time ({})", "UPLOAD_TARGET": "chain, by {} (target)",
               "UPLOAD_LATEST": "(target), {} at the latest"}
    assert set(phrases) == {k for k, kind in P.KIND[1].items() if kind == "time"}
    flat = " ".join(rules.replace("\n> ", "\n").split())
    for key, phrase in phrases.items():
        assert phrase.format(dt.datetime.fromisoformat(pins[key]).strftime("%a %d %H:%M")) in flat, key


# --- refusals ----------------------------------------------------------------------------------------------------------
def test_a_changed_file_refuses(repo, tmp_path):
    sha, path = P.parse((repo / P.PINS_REL).read_text())[0]["MSD01_P1"].split("  ")
    copy = tmp_path / "items_f2.jsonl"
    copy.write_bytes(Path(path).read_bytes())
    set_pin(repo, "MSD01_P1", f"{sha}  {copy}")
    assert problems(repo) == []
    copy.write_bytes(copy.read_bytes() + b"\n")
    assert [p.split(":")[0] for p in problems(repo)] == ["MSD01_P1"]
    copy.unlink()
    assert problems(repo) == [f"MSD01_P1: {copy} is missing"]


def test_changed_code_refuses_in_the_checkout_and_when_committed(repo):
    for rel in ("data_engine/guard.py", "eval/msv.py"):
        with open(repo / rel, "a") as f:
            f.write("# changed\n")
    assert [p.split(":")[0] for p in problems(repo)] == ["CODE_GUARD", "EVAL_TREE"]
    run_git(repo, "commit", "-qam", "changed code")
    assert [p.split(":")[0] for p in problems(repo)] == ["CODE_GUARD", "EVAL_TREE"]


def test_to_fill_refuses_only_the_stage_that_needs_it(repo):
    for key in P.KIND[2]:
        set_pin(repo, key, P.TO_FILL, commit=False)
    run_git(repo, "commit", "-qam", "stage 2 open", "--allow-empty")
    assert P.check(2, repo)[1] == [f"{k} is TO_FILL" for k in P.KIND[2]]
    set_pin(repo, "N2_SEED", P.TO_FILL)
    assert problems(repo) == ["N2_SEED is TO_FILL"]


def test_absent_is_a_filled_value_for_the_probe_only(repo):
    for key in P.KIND[2]:
        set_pin(repo, key, P.ABSENT, commit=False)
    run_git(repo, "commit", "-qam", "absent")
    got = P.check(2, repo)[1]
    assert len(got) == len(P.KIND[2]) - 1 and not any(p.startswith("OOD_V3") for p in got)


def test_an_uncommitted_edit_refuses(repo):
    set_pin(repo, "N3_MIN_RUNS", "3", commit=False)
    assert len(problems(repo)) == 1 and "differs from the file committed at HEAD" in problems(repo)[0]


@pytest.mark.parametrize("edit,why", [
    (lambda t: t.replace("N2_SEED=42\n", ""), "N2_SEED is missing"),
    (lambda t: t + "NEW_KEY=1\n", "NEW_KEY is not a known key"),
    (lambda t: t + "N2_SEED=43\n", "N2_SEED is given twice"),
    (lambda t: t.replace("N2_SEED=42\n", "") + "N2_SEED=42\n", "N2_SEED stands outside the STAGE 1 block"),
    (lambda t: t.replace("N2_SEED=42", " N2_SEED=42"), "not a whole KEY=value line"),
    (lambda t: t.replace("CUTOFF_N2=2026-12-25T20:00:00+01:00", "CUTOFF_N2=2026-12-25T20:00:00"), "CUTOFF_N2="),
])
def test_a_malformed_pins_file_refuses(repo, edit, why):
    f = repo / P.PINS_REL
    f.write_text(edit(f.read_text()))
    run_git(repo, "commit", "-qam", "malformed")
    assert any(why in p for p in problems(repo))


# --- the rule sections -------------------------------------------------------------------------------------------------
def test_a_wrong_rule_section_span_refuses(repo):
    text = P.rule_sections((repo / ADDENDUM).read_text())
    six_only = text[text.index("\n## 6. ") + 1:].encode()
    set_pin(repo, "RULES_BYTES", str(len(six_only)), commit=False)
    set_pin(repo, "RULES_TEXT_SHA256", P.sha256(six_only))
    got = problems(repo)
    assert len(got) == 3 and all(p.startswith("RULES_TEXT_SHA256: sections 5-6 at ") for p in got)


def test_the_rule_span_ends_at_the_next_section_and_a_changed_rule_refuses(repo):
    f = repo / ADDENDUM
    f.write_text(f.read_text() + "## 7. A later section\nThis text is outside the span.\n")
    run_git(repo, "commit", "-qam", "text after the span")
    assert problems(repo) == []
    f.write_text(f.read_text().replace("No N training stage starts after Thu 24 08:00", "No N training stage starts after "
                                       "Thu 24 20:00"))
    got = problems(repo)
    assert len(got) == 1 and "at the checkout are" in got[0]


def test_rule_sections_needs_one_section_5_followed_by_section_6():
    five, six = "## 5. Pre-registered decision rules (x)\na\n", "## 6. Amendments\nb\n"
    assert P.rule_sections("## 4. y\n" + five + six + "## 7. z\nc\n") == five + six
    for doc in (five, six, five + five + six, five + "## 7. z\n" + six):
        with pytest.raises(ValueError):
            P.rule_sections(doc)


# --- the mixture before and after the round ----------------------------------------------------------------------------
def test_the_mixture_may_only_gain_scale_lines_at_the_end_of_dataset_scale():
    pre = b"seed: 0\ndataset_scale:\n  old_a: 0.5  # why\nsize_line_prob: 0.0\npad_prob: 0.1\n"
    pin, tail = P.sha256(pre), b"size_line_prob:"
    assert P.mixture_is_pre_round(pre, pin)
    assert P.mixture_is_pre_round(pre.replace(tail, b"  new_b: 1.0\n  new_c: 0.25  # cap\n" + tail), pin)
    for bad in (pre.replace(b"old_a: 0.5", b"old_a: 0.25"), pre.replace(tail, b"extra_key: 1\n" + tail),
                pre.replace(b"  old_a", b"  new_b: 1.0\n  old_a"), pre + b"  new_b: 1.0\n", b""):
        assert not P.mixture_is_pre_round(bad, pin)
