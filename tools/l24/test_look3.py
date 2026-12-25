"""Tests of look3.py on made-up data only: no model, no GPU, no dev score file. They use the small tree of the gate's own tests (test_l24.World, Track 2): the
gate runs its real code, with a real prelook of a made-up candidate; the addendum is the real text of commit 450d300 with a made-up yes; the runs of the look are
made-up score files and lines of an access log in the test's folder. Real are also the numbers of rc5's single run of 2026-12-16 (records of its gates).
The job look3.sh: test_look3_job.py. The whole job on a stand-in set with real models: rehearse_look3.py.

  cd <this checkout> && env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \\
      uv run --project /home/prachh/v/mmbu-moe --no-sync python -m pytest -q -p no:cacheprovider tools/l24/test_look3.py
"""
import contextlib
import datetime as dt
import fcntl
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

import pytest
from test_l24 import RUN, T, World, engine_log, g, mg, put, rival, score_file, sha, v

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("look3_under_test", HERE / "look3.py")
look = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(look)
look.g = g                                                                   # one gate for both: the one whose places the World moves into the test's folder
NEW, RC5, TAG = RUN[2], "reference_t2_rc5", v.DEV_TAG                        # the names of the two models' runs
REAL = subprocess.run(["git", "-C", str(look.REPO), "show", f"{look.TEXT_COMMIT}:{look.ADDENDUM}"], capture_output=True, text=True, check=True).stdout
YES = {"approved": True, "at": "2026-12-25T20:48:30+01:00", "words": "yes, three runs each, as written"}
LINE = "- LOOK3: " + json.dumps(YES)
APPROVED = "**Status: APPROVED by the user on 2026-12-25 at 20:48:30 CET.**"
C_YES, C_TEXT, C_OLD = "e" * 40, "f" * 40, "9" * 40                           # made-up commits: the yes, the last change of the text, one before it
UNITS = ["new_run1", "rc5_run1", "new_run2", "rc5_run2", "new_run3", "rc5_run3"]


def approved_text(status=APPROVED, line=LINE):
    text = re.sub(r"(?m)^\*\*Status: PROPOSED.*?\*\*", lambda m: status, REAL)
    assert text.count("- (open)") == 1 and status in text
    return text.replace("- (open)", line)


class Look(World):
    """The gate's tree of Track 2 with an approved addendum, committed pins of look3, Track 3's look of the day before, and made-up runs."""

    def __init__(self, mp, w):
        super().__init__(mp, w, 2)
        mp.setattr(look, "PINS_REL", str(w / "LOOK3_PINS.txt"))
        self.versions = [[C_YES, "2026-12-25T20:50:00+01:00", approved_text()], [C_TEXT, "2026-12-25T20:23:07+01:00", REAL], [C_OLD, "2026-12-25T20:22:09+01:00", REAL.replace("three runs", "two runs")]]
        self.dirty, self.files = "", {look.PY_REL: (look.REPO / look.PY_REL).read_bytes(), look.SH_REL: (look.REPO / look.SH_REL).read_bytes()}
        show, git = mg.git_show, mg.git

        def show2(rev, rel):
            if rel == look.ADDENDUM:
                return next((x.encode() for c, _, x in self.versions if rev in (c, g.MAIN_REF)), None)
            if rev == look.BRANCH:
                return self.own_committed if rel == look.PINS_REL else self.files.get(rel)
            return show(rev, rel)

        def git2(*a, **q):
            if a[0] == "log" and a[-1] == look.ADDENDUM:
                return 0, "".join(f"{c} {t}\n" for c, t, _ in self.versions)
            return (0, self.dirty) if a[0] == "status" and a[-1] == "tools/l24" else git(*a, **q)
        mp.setattr(mg, "git_show", show2)
        mp.setattr(mg, "git", git2)
        self.own = {**look.FIXED, "LOOK3_PY_SHA256": sha(look.REPO / look.PY_REL), "LOOK3_SH_SHA256": sha(look.REPO / look.SH_REL)}
        self.own = {k: self.own.get(k) for k in look.PIN_KEYS}
        self.own["INDEPENDENT_CHECK"] = self.own_check()
        self.own_commit()
        put(w / "eval_l24/gate/T3/LOOK", {"X": "l24_t3_x5cd"})                 # Track 3's look, as it was
        for at, text, who in (("16:56:17", "MOE-DEV-LOOK-START cand=T3 run=l24_t3_x5cd prelook_sha256=x", None), ("16:59:40", f"/q/runs/l24_t3_x5cd{TAG}/pass1.jsonl", g.DEV_SCORER),
                              ("16:59:41", "/q/images/a.png", g.DEV_SCORER), ("17:03:15", "MOE-DEV-LOOK-END cand=T3 run=l24_t3_x5cd rc=0 aggregate_sha256=y", None)):
            self.line(T(f"2026-12-25T{at}"), text, who)

    def own_check(self, who="somebody else, 2026-12-26 09:55", **kw):
        return f"PASS; {who}; " + " ".join(f"{k}={kw.get(k, self.own[k])}" for k in look.CHECKED)

    def own_commit(self, **kw):
        self.own.update(kw)
        self.own_committed = "".join(f"{k}={x}\n" for k, x in self.own.items() if x is not None).encode()
        (self.w / "LOOK3_PINS.txt").write_bytes(self.own_committed)

    def say(self, status=APPROVED, line=LINE):
        """The addendum on registry-v1 with another status or another yes."""
        self.versions[0][2] = approved_text(status, line)

    # --- the commands
    def call(self, *a):
        """(exit code, what it printed, its messages)."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = look.main([*map(str, a)])
        return code, out.getvalue().strip(), err.getvalue()

    def ready(self, **kw):
        """Authorized by the gate's own prelook at 10:00; then it is 12:00."""
        assert self.prelook(**kw) == 0, self.refused()
        self.t = T("2026-12-26T12:00:00")
        return self

    def begin_run(self, gpu=0, gpus="0", pid=None):
        return self.call("run-start", "--gpu", gpu, "--gpus", gpus, "--pid", pid or os.getpid())

    @property
    def psha(self):
        return sha(self.dir() / "prelook.json")

    def begin_line(self, name):
        self.line(self.t, f"MOE-DEV-LOOK-START cand=T2 run={name} prelook_sha256={self.psha}", look.SH_REL)

    def write_score(self, name, pkg, **numbers):
        return put(look.score_file(name), score_file(2, **{"run": name, "package": pkg, **numbers}), self.t)

    def end_line(self, name, rc=0):
        f = look.score_file(name)
        self.line(self.t, f"MOE-DEV-LOOK-END cand=T2 run={name} rc={rc} aggregate_sha256={sha(f) if f.is_file() else ''}", look.SH_REL)

    def one(self, gpu=0, gpus="0", rc=0, score=True, **numbers):
        """The next run on a GPU from start to end, 9 minutes, as look3.sh makes it. Returns (exit code of run-end, name)."""
        code, out, err = self.begin_run(gpu, gpus)
        assert code == 0 and out, err
        name, pkg = out.split()
        self.t += dt.timedelta(seconds=3)
        self.begin_line(name)
        self.line(self.t + dt.timedelta(seconds=9), f"/q/dev/runs/{name}{TAG}/pass1.jsonl", g.DEV_SCORER)
        self.line(self.t + dt.timedelta(seconds=9), "/q/dev/images/b.png", g.DEV_SCORER)
        self.t += dt.timedelta(minutes=9)
        if score:
            self.write_score(name, pkg, **numbers)
        self.end_line(name, rc)
        put(v.LOGS / f"eval_dev_{name}{TAG}.log", "".join(engine_log(m) for m in (pkg, "/judge", "/judge")))
        self.t += dt.timedelta(seconds=2)
        return self.call("run-end", "--of", self.run, "--name", name, "--rc", rc)[0], name

    def six(self, new=({}, {}, {}), rc5=({}, {}, {}), only=6):
        """The first `only` runs, all on one GPU: new 1, rc5 1, new 2, ... with these numbers."""
        names = []
        for k in range(only):
            code, name = self.one(**(new if k % 2 == 0 else rc5)[k // 2])
            assert code == 0 and name == f"{(NEW, RC5)[k % 2]}_look3_run{k // 2 + 1}"
            names.append(name)
        return names

    def decide(self):
        return self.call("decide")

    def book(self):
        return look.Book(self.run)

    def lock(self):
        return g.lock_file(g.TRACKS[2])

    def quiet(self):
        """Nothing was begun: no lock file, no run."""
        return not self.lock().exists() and not list(self.dir().glob("look3/*run*"))


@pytest.fixture
def world(monkeypatch, tmp_path):
    cwd = os.getcwd()
    monkeypatch.setitem(g.TRACKS, 2, g.TRACKS[2])
    yield Look(monkeypatch, tmp_path)
    os.chdir(cwd)


@pytest.fixture
def ready(world):
    return world.ready()


def refuses(w, why, *a):
    code, out, err = w.call(*a)
    assert code == 2 and why in err and out == "", (code, out, err)


START = ("run-start", "--gpu", 0, "--gpus", "0", "--pid", os.getpid())


# --- the rule and the code ------------------------------------------------------------------------------------------------------------------------
def test_the_numbers_in_the_code_are_those_of_the_text():
    s = " ".join(look.sections(REAL).split())
    assert look.text_sha(look.sections(REAL)) == look.TEXT_SHA256 and s.startswith("## 1. What changes") and s.endswith("points in 48.") and "## 4." not in s
    for words in ("three runs of the chosen model and three runs of rc5", "a new start of the engine", "(cf3445eb)", "the same code, settings, GPUs and judge for both models", "The means over the three runs decide",
                  "T, base, and base without counting of the new model must each be at least the mean of rc5 (exact comparison)", "In every single run of the new model at most 5 replies may be malformed",
                  "(T 0.3939, base 0.4696) no longer decide", "There is one look, and no second look", "Nobody looks at any number before all six runs are finished and scored", "is made again as a whole, and this is recorded",
                  "The look begins by Sat Dec 26 19:58 CET", "frozen and checked by Sun Dec 27 08:00 and uploaded privately by Sun Dec 27 12:00"):
        assert words in s, words
    assert (look.NUMBERS, look.MALFORMED, look.MODELS, [x for x, _ in look.MEANS]) == ((1, 2, 3), 5, ("new", "rc5"), ["T", "BASE", "BASE_WITHOUT_COUNTING"])
    assert mg.iso(look.BEGIN_BY) == "2026-12-26T19:58:00+01:00" and mg.iso(g.FROZEN_BY) == "2026-12-27T08:00:00+01:00" and mg.iso(g.UPLOAD_BY) == "2026-12-27T12:00:00+01:00"
    assert look.GPUS == (0, 1, 2, 7) and look.MEMORY == "0.85" and g.DEV_N == 3107 and look.T2().ref_run == "sft_t2_9b_v94_mlp" and g.reference_name(look.T2()) == RC5


def test_the_text_on_registry_v1_is_still_the_one_that_this_tool_was_written_for():
    text = look.addendum(g.MAIN_REF)
    assert look.text_sha(look.sections(text)) == look.TEXT_SHA256
    if "**Status: PROPOSED" in text:
        with pytest.raises(g.Refused, match="not approved"):
            look.approval()
    else:
        assert look.approval()["approved"] is True


def test_the_committed_pins_name_these_files():
    """LOOK3_PINS.txt, look3.py and look3.sh are committed as they are here; only the independent check may be open."""
    pins, p = look.own_pins()
    assert [x for x in p if "INDEPENDENT_CHECK is TO_FILL" not in x] == [] and set(pins) == set(look.PIN_KEYS)


def test_the_gate_and_its_job_are_the_ones_of_the_branch_l24_gate():
    assert sha(look.GATE_FILE) == look.GATE_SHA256 and sha(HERE / "score_l24.sh") == look.SCORE_JOB_SHA256
    for rel in (g.GATE_REL, g.JOB_REL, "tools/l24/PINS.txt"):
        assert mg.git_show(g.GATE_REF, rel) == (look.REPO / rel).read_bytes(), rel


# --- the user's yes ---------------------------------------------------------------------------------------------------------------------------------
def line(**kw):
    return "- LOOK3: " + json.dumps({**YES, **kw})


NO_YES = {
    "proposed": (dict(status="**Status: PROPOSED, waiting for the user's yes to this text.**"), "is not approved"), "approved without a time": (dict(status="**Status: APPROVED.**"), "is not approved"),
    "not approved": (dict(status="**Status: NOT APPROVED by the user on 2026-12-25 at 20:48 CET.**"), "is not approved"), "by somebody else": (dict(status=APPROVED.replace("the user", "the assistant")), "is not approved"),
    "both words": (dict(status=APPROVED + " (was PROPOSED)"), "is not approved"), "still waiting": (dict(status=APPROVED + " Still waiting for an answer."), "is not approved"),
    "two status lines": (dict(status=f"{APPROVED}\n{APPROVED}"), "is not approved"), "a second status": (dict(status=f"{APPROVED}\n**Status: DRAFT.**"), "is not approved"),
    "no line": (dict(line="- (open)"), "exactly one line"), "two lines": (dict(line=f"{LINE}\n{LINE}"), "exactly one line"), "a second line elsewhere": (dict(status=f"{LINE}\n\n{APPROVED}"), "exactly one line"),
    "another gate's line": (dict(line=LINE.replace("LOOK3", "L24-GATE")), "exactly one line"), "not true": (dict(line=line(approved=False)), "needs exactly approved"), "true as a word": (dict(line=line(approved="true")), "needs exactly approved"),
    "one as true": (dict(line=line(approved=1)), "needs exactly approved"), "no words": (dict(line=line(words=" ")), "needs exactly approved"), "a key more": (dict(line=line(by="agent")), "needs exactly approved"),
    "no zone": (dict(line=line(at="2026-12-25T20:48:30")), "needs exactly approved"), "no time": (dict(line=line(at="this evening")), "needs exactly approved"), "not json": (dict(line="- LOOK3: yes"), "needs exactly approved"),
    "a yes to an older text": (dict(line=line(at="2026-12-25T20:23:06+01:00")), "is not between the last change of sections 1 to 3 (2026-12-25T20:23:07+01:00)"),
    "the wish before the text": (dict(line=line(at="2026-12-25T20:20:00+01:00", words="i want several runs")), "is not between"), "a yes from after its commit": (dict(line=line(at="2026-12-25T20:55:01+01:00")), "is not between")}


@pytest.mark.parametrize("kw,why", NO_YES.values(), ids=NO_YES)
def test_nothing_begins_without_the_users_yes_to_this_text(ready, kw, why):
    ready.say(**kw)
    refuses(ready, why, *START)
    refuses(ready, why, "decide")
    code, out, _ = ready.call("check")
    assert code == 2 and why in out and ready.quiet()


@pytest.mark.parametrize("a,b", [("three runs of the chosen model", "four runs of the chosen model"), ("at most 5 replies", "at most 6 replies"), ("19:58 CET", "20:58 CET"), ("0.4759", "0.4760"), ("## 2. ", "## 5. "), ("## 1. ", "## 1 ")])
def test_another_text_of_sections_1_to_3_refuses(ready, a, b):
    ready.versions[0][2] = ready.versions[0][2].replace(a, b, 1)
    code, _, err = ready.begin_run()
    assert code == 2 and ("not the text that this tool was written for" in err or "not there once each" in err) and ready.quiet()


def test_what_stands_outside_sections_1_to_3_may_change(ready):
    ready.versions[0][2] = ready.versions[0][2].replace("proposed 2026-12-25", "approved 2026-12-25").replace("six scorings instead of one", "six scorings and not one") + "\nThe user answered the question ..\n"
    assert ready.begin_run()[0] == 0


@pytest.mark.parametrize("status", [APPROVED, "**Status: APPROVED by the user on 2026-12-25 20:48 CET (see Approval).**", "**Status: APPROVED by the user on 2026-12-25 at 20:48 CET.**"])
def test_the_forms_of_the_approved_status_line(ready, status):
    ready.say(status=status)
    assert look.approval() == {**YES, "commit": C_YES, "committed_at": "2026-12-25T20:50:00+01:00", "text_last_changed_at": "2026-12-25T20:23:07+01:00"}


def test_the_yes_is_that_of_the_first_commit_that_holds_the_line(world):
    later = world.versions[0][2] + "\nMore words.\n"
    world.versions.insert(0, ["d" * 40, "2026-12-26T09:00:00+01:00", later])
    assert look.approval()["commit"] == C_YES
    world.versions[0][2] = later.replace(YES["words"], "another yes")             # a line that was changed later counts from its change on
    assert look.approval()["commit"] == "d" * 40


def test_the_printed_form_is_the_accepted_one(world):
    code, out, err = world.call("approval-form")
    status, yes = out.splitlines()
    world.say(status.replace("<YYYY-MM-DD>", "2026-12-25").replace("<HH:MM:SS>", "20:48:30"), yes.replace("<ISO time with zone, e.g. 2026-12-25T21:00:00+01:00>", YES["at"]))
    assert code == 0 and look.approval()["words"] == "<the user's own words>" and "Only the user can approve" in err


def test_an_addendum_that_cannot_be_read_is_no_yes(ready):
    keep, ready.versions = ready.versions, []
    refuses(ready, f":{look.ADDENDUM} failed", *START)
    ready.versions = keep
    git = mg.git
    ready.mp.setattr(mg, "git", lambda *a, **q: (1, "") if a[0] == "log" and a[-1] == look.ADDENDUM else git(*a, **q))
    refuses(ready, "the history of", *START)
    ready.mp.setattr(mg, "git", git)
    assert ready.quiet() and ready.begin_run()[0] == 0


# --- the pins of look3 and of the gate ------------------------------------------------------------------------------------------------------------
def test_the_files_must_be_the_pinned_and_committed_ones(ready):
    for change, why in ((dict(LOOK3_PY_SHA256="0" * 64), f"{look.PY_REL} is not the pinned file"), (dict(LOOK3_SH_SHA256="0" * 64), f"{look.SH_REL} is not the pinned file"), (dict(TEXT_SHA256="0" * 64), "TEXT_SHA256 must be"),
                        (dict(GATE_SHA256="0" * 64), "GATE_SHA256 must be"), (dict(SCORE_JOB_SHA256="0" * 64), "SCORE_JOB_SHA256 must be"), (dict(PINS_FORMAT="x"), "PINS_FORMAT must be"), (dict(MORE="x"), "unknown key MORE"),
                        (dict(INDEPENDENT_CHECK=None), "missing key INDEPENDENT_CHECK")):
        good = dict(ready.own)
        ready.own_commit(**change)
        refuses(ready, why, *START)
        ready.own = good
        ready.own_commit()
    committed = ready.own_committed
    ready.own_committed += b"# not committed\n"
    refuses(ready, "pins count only as committed", *START)
    ready.own_committed = committed
    for rel in (look.PY_REL, look.SH_REL):
        old, ready.files[rel] = ready.files[rel], b"another version is committed"
        refuses(ready, f"{rel} is not the pinned file, here and as committed on l24-look3", *START)
        ready.files[rel] = old
    ready.dirty = " M tools/l24/README.md\n"
    refuses(ready, "uncommitted changes in tools/l24", *START)
    ready.dirty = ""
    (ready.w / "LOOK3_PINS.txt").unlink()
    refuses(ready, "LOOK3_PINS.txt is missing", *START)
    ready.own_commit()
    assert ready.quiet() and ready.begin_run()[0] == 0


@pytest.mark.parametrize("seen,why", [("TO_FILL", "nobody else has checked"), ("PASS; somebody, 2026-12-26 09:55", "is not 'PASS;"), ("FAIL; somebody, 2026-12-26 09:55; {}", "is not 'PASS;"),
                                      ("PASS; not finished, 2026-12-26 09:55; {}", "did not end well"), ("PASS; somebody, today; {}", "is not 'PASS;"), ("PASS; somebody, 2026-12-26 09:55; {} and more", "is not 'PASS;")])
def test_somebody_else_must_have_checked_exactly_these_files(ready, seen, why):
    ready.own_commit(INDEPENDENT_CHECK=seen.format(" ".join(f"{k}={ready.own[k]}" for k in look.CHECKED)))
    refuses(ready, why, *START)
    for k in look.CHECKED:
        ready.own_commit(INDEPENDENT_CHECK=ready.own_check(**{k: "0" * 64}))
        refuses(ready, "is not 'PASS;", *START)
    ready.own_commit(INDEPENDENT_CHECK=ready.own_check())
    assert ready.begin_run()[0] == 0


def test_the_gates_own_pins_and_approval_count_too(ready):
    ready.commit(INDEPENDENT_CHECK=g.TO_FILL)
    refuses(ready, "INDEPENDENT_CHECK is TO_FILL", *START)
    ready.commit(INDEPENDENT_CHECK=ready.checked())
    keep, ready.lines = ready.lines, []
    refuses(ready, "the user's approval is not recorded", *START)
    ready.lines = keep
    assert ready.quiet() and ready.begin_run()[0] == 0


def test_the_gate_must_be_the_one_that_this_tool_was_written_for(ready, monkeypatch):
    for k in ("GATE_SHA256", "SCORE_JOB_SHA256"):
        with monkeypatch.context() as mp:
            mp.setattr(look, k, "0" * 64)                                    # a corrected gate has other sums than the constant
            refuses(ready, "names another gate or another scoring job", *START)
    with monkeypatch.context() as mp:
        mp.setattr(look, "GATE_FILE", put(ready.w / "gate.py", "corrected"))
        with pytest.raises(SystemExit, match="is not the gate that this file was written for"):
            look._load_gate()
    assert ready.quiet()


def test_the_two_models_must_be_two(ready, monkeypatch):
    ref = g.the_reference(g.TRACKS[2], ready.pins)[0]
    for other in (g.Model(NEW, ref.package, ref.began), g.Model(ref.name, {**ref.package, "dir": str(ready.pkg)}, ref.began)):
        with monkeypatch.context() as mp:
            mp.setattr(g, "the_reference", lambda *a: (other, {}))
            refuses(ready, "the same name or the same folder", *START)
    assert ready.quiet()


# --- before the first run --------------------------------------------------------------------------------------------------------------------------
def test_the_gates_prelook_must_have_authorized_the_look(world):
    refuses(world, "never began", *START)
    world.score()
    refuses(world, "no authorized look (prelook: none)", *START)
    refuses(world, "no authorized look (prelook: none)", "decide")
    assert world.cmd("decide", "--phase", "prelook") == 0
    world.t = T("2026-12-26T12:00:00")
    assert world.begin_run()[0] == 0


def test_no_look_after_a_missed_bar(world):
    assert world.prelook({"m1": 0}) == 10
    refuses(world, "no authorized look (prelook: NOT_PASSED)", *START)
    refuses(world, "no authorized look (prelook: NOT_PASSED)", "decide")
    code, out, _ = world.call("check")
    assert code == 2 and "the gate's prelook says NOT_PASSED: rc5 stays" in out and world.quiet()


def test_the_first_run_makes_the_gates_lock_file_once(ready):
    code, out, _ = ready.begin_run()
    assert code == 0 and out == f"{NEW}_look3_run1 {ready.pkg}"
    f = ready.lock()
    first = f.read_bytes()
    assert json.loads(first) == {"track": 2, "X": NEW, "at": "2026-12-26T12:00:00+01:00", "prelook_sha256": ready.psha, "package": str(ready.pkg), "note": "the one dev look of this track; never delete this file"}
    assert oct(f.stat().st_mode)[-3:] == "400"
    ready.t += dt.timedelta(minutes=1)
    code, out, _ = ready.begin_run(1, "0 1")                                       # a second GPU: the same look
    assert code == 0 and out == f"{RC5}_look3_run2 {ready.tr.ref_package}" and f.read_bytes() == first
    for a in (("take-look",), ("verify",), ("decide", "--phase", "final")):       # and the gate gives no look any more
        assert ready.cmd(*a) == 2
    assert ready.rec("final") is None


def test_the_lock_file_is_the_one_that_the_gate_writes_itself(monkeypatch, tmp_path):
    texts = []
    for how in ("gate", "look3"):
        with monkeypatch.context() as mp:
            mp.setitem(g.TRACKS, 2, g.TRACKS[2])
            w = Look(mp, tmp_path / how).ready()
            assert (w.cmd("take-look") if how == "gate" else w.begin_run()[0]) == 0
            texts.append(w.lock().read_text().replace(str(tmp_path / how), "").replace(w.psha, "sha"))
    assert texts[0] == texts[1] and '"X"' in texts[0]


def test_a_look_that_was_begun_by_the_old_rule_is_not_gone_on_with(ready):
    ready.look(at="2026-12-26T12:00:00")                                        # one run, as score_l24.sh decide takes it
    refuses(ready, "names another dev look of this round", *START)
    ready.lock().unlink()
    refuses(ready, "names another dev look of this round", *START)
    assert ready.book().every() == []


def test_a_lock_file_of_another_candidate_refuses(ready):
    put(ready.lock(), {"X": "l24_t2_other", "prelook_sha256": ready.psha, "package": str(ready.pkg)})
    refuses(ready, "belongs to l24_t2_other", *START)
    put(ready.lock(), {"X": NEW, "prelook_sha256": "0" * 64, "package": str(ready.pkg)})
    refuses(ready, "not to this authorization", *START)
    assert ready.book().every() == []


def test_a_lock_file_that_is_gone_refuses(ready):
    ready.one()
    ready.lock().unlink()
    refuses(ready, "is gone: stop and ask", *START)
    assert ready.decide()[0] == 3                                               # five runs are missing


def test_the_gate_has_the_last_word_before_the_lock_file(ready):
    """A better candidate was scored after the authorization: the gate's take-look refuses, and nothing begins."""
    rival(ready, "l24_t2_better", cell=100)
    ready.t = T("2026-12-26T12:00:00")
    refuses(ready, "the gate did not give the look", *START)
    assert "has a higher E" in ready.refused() and ready.quiet()


def test_a_score_file_of_a_run_that_never_began_refuses(ready):
    name, pkg = ready.begin_run()[1].split()
    ready.write_score(name, pkg)
    refuses(ready, "never began: stop and ask", "run-end", "--of", NEW, "--name", name, "--rc", 0)
    assert ready.book().done == {}


@pytest.mark.parametrize("trace", ["score file", "log", "line"])
def test_a_trace_of_the_run_without_a_record_refuses(ready, trace):
    name = f"{NEW}_look3_run1"
    {"score file": lambda: put(look.score_file(name), "{}"), "log": lambda: put(v.LOGS / f"eval_dev_{name}{TAG}.log", ""), "line": lambda: ready.line(ready.t, f"/q/runs/{name}{TAG}/pass1.jsonl", "somebody")}[trace]()
    refuses(ready, "there is a trace of", *START)
    assert ready.quiet()


def test_another_dev_look_of_this_round_stops_the_runs(ready):
    f = ready.w / "logs/dev_access.log"
    clean = f.read_text()
    for text, who in ((f"/q/runs/x5_moe_p16{TAG}/pass1.jsonl", g.DEV_SCORER), ("MOE-DEV-LOOK-START cand=X run=other prelook_sha256=y", "somebody"), (f"MOE-DEV-LOOK-START cand=T2 run={NEW} prelook_sha256=y", g.JOB_CALLER)):
        ready.line(ready.t, text, who)
        refuses(ready, "names another dev look of this round", *START)
        f.write_text(clean)
    ready.line(T("2026-12-24T18:09"), f"/q/runs/x5_moe_p16{TAG}/pass1.jsonl", g.DEV_SCORER)          # before the round began
    assert ready.begin_run()[0] == 0


@pytest.mark.parametrize("a", [("--gpu", 3, "--gpus", "3"), ("--gpu", 0, "--gpus", "0 4"), ("--gpu", 1, "--gpus", "0"), ("--gpu", 0, "--gpus", "")])
def test_only_the_four_gpus(ready, a):
    refuses(ready, "are made on GPUs 0, 1, 2, 7", "run-start", *a, "--pid", os.getpid())
    assert ready.quiet()


def test_the_run_needs_a_living_process(ready):
    p = subprocess.Popen(["true"])
    p.wait()
    refuses(ready, "there is no process", "run-start", "--gpu", 0, "--gpus", "0", "--pid", p.pid)
    assert ready.quiet()


# --- times -----------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("at,ok", [("19:56:00", True), ("19:56:01", False), ("19:58:00", False), ("20:30:00", False)])
def test_the_look_begins_in_time_or_not_at_all(ready, at, ok):
    ready.t = T(f"2026-12-26T{at}")
    if ok:
        assert ready.begin_run()[0] == 0
        return
    refuses(ready, "no look may begin any more", *START)
    code, out, _ = ready.call("check")
    assert code == 4 and "the look has not begun, and it had to by 2026-12-26T19:58:00+01:00" in out and "TOO LATE: rc5 stays" in out and ready.quiet()
    ready.say(line="- (open)")
    assert ready.call("check")[0] == 2                                           # something else is missing too
    ready.say()
    if at == "20:30:00":
        code, out, _ = ready.decide()
        r = ready.rec("final")
        assert code == 10 and (r["status"], r["look_begun"]) == ("ABANDONED", False) and "no dev look by" in r["why"] and "bars" not in r and "rc5 stays" in out + r["why"]


def test_a_look_that_began_in_time_goes_on_later(ready):
    ready.t = T("2026-12-26T19:55")
    ready.one()
    ready.t = T("2026-12-26T21:30")
    for _ in range(5):
        assert ready.one()[0] == 0
    assert ready.decide()[0] == 0 and ready.rec("final")["status"] == "PASSED"


def test_a_lock_file_without_a_first_run_in_time_is_abandoned(ready):
    ready.t = T("2026-12-26T19:55:30")
    dead = subprocess.Popen(["sleep", "60"])
    assert ready.begin_run(pid=dead.pid)[0] == 0
    dead.kill(), dead.wait()                                                   # the job dies before its START line
    ready.t = T("2026-12-26T20:10")
    refuses(ready, "no look may begin any more", *START)
    assert ready.decide()[0] == 10
    r = ready.rec("final")
    assert (r["status"], r["look_begun"], r["lock_file_made"]) == ("ABANDONED", False, True)


@pytest.mark.parametrize("at,ok", [("07:40:00", True), ("07:40:01", False)])
def test_no_run_begins_shortly_before_the_decision_is_due(ready, at, ok):
    ready.one()
    ready.t = T(f"2026-12-27T{at}")
    code, out, err = ready.begin_run()
    assert (code == 0 and out != "") if ok else (code == 2 and "no run begins any more" in err)


def test_a_look_that_is_not_decided_in_time_reads_no_number(ready, monkeypatch):
    ready.six()
    monkeypatch.setattr(g, "look_numbers", lambda *a: pytest.fail("read"))
    ready.t = T("2026-12-27T08:00:01")
    code, out, _ = ready.call("check")
    assert code == 4 and "it had to be by 2026-12-27T08:00:00+01:00" in out
    assert ready.decide()[0] == 10
    r = ready.rec("final")
    assert (r["status"], r["look_begun"]) == ("ABANDONED", True) and "not decided by 2026-12-27T08:00:00+01:00: rc5 stays" in r["why"] and "dev" not in r and "bars" not in r


def test_a_first_run_after_the_limit_decides_nothing(ready, monkeypatch):
    ready.t = T("2026-12-26T19:55:50")
    ready.six()
    monkeypatch.setattr(look, "BEGIN_BY", T("2026-12-26T19:55:52"))               # it began a second too late
    code, _, err = ready.decide()
    assert code == 2 and "the first run began at 2026-12-26T19:55:53+01:00, after 2026-12-26T19:55:52+01:00" in err and ready.rec("final") is None
    monkeypatch.setattr(look, "BEGIN_BY", T("2026-12-26T19:55:53"))               # just in time
    assert ready.decide()[0] == 0


def test_a_decision_that_takes_too_long_is_none(ready, monkeypatch):
    ready.six()
    ready.t = T("2026-12-27T07:59:59")
    real = g.look_numbers
    monkeypatch.setattr(g, "look_numbers", lambda *a: setattr(ready, "t", T("2026-12-27T08:00:01")) or real(*a))
    code, _, err = ready.decide()
    assert code == 2 and "ask again, the look is then recorded as ABANDONED" in err and ready.rec("final") is None
    assert ready.decide()[0] == 10 and ready.rec("final")["status"] == "ABANDONED"


# --- the order of the runs, their GPUs and names -------------------------------------------------------------------------------------------------------
def plan(gpus, fast=()):
    """The runs that a job makes on these GPUs side by side, as (model, number, GPU) in the order of their starts. fast: GPUs that end a run first."""
    b, busy, out, clock = type("B", (), {"done": {}, "going": {}, "broken": []})(), {}, [], 0
    while True:
        for x in gpus:
            if x not in busy and (u := look.choose(b, x, set(gpus))):        # a GPU asks only when its run has ended
                clock += 1
                b.going[u] = {"gpu": x, "start": f"{clock:03d}"}
                busy[x] = u
                out.append((*u, x))
        if not busy:
            return out
        x = next((y for y in fast if y in busy), next(iter(busy)))
        u = busy.pop(x)
        b.done[u] = b.going.pop(u)


@pytest.mark.parametrize("gpus,fast", [([0], ()), ([0, 1], ()), ([0, 1], (1,)), ([0, 1, 2], ()), ([0, 1, 2], (2, 1)), ([0, 1, 2, 7], ()), ([0, 1, 2, 7], (7,)), ([7, 2], (2,))])
def test_both_models_meet_the_same_conditions(gpus, fast):
    got = plan(gpus, fast)
    assert sorted((m, k) for m, k, _ in got) == sorted(look.UNITS)
    on = {(m, k): x for m, k, x in got}
    assert all(on["new", k] == on["rc5", k] for k in (1, 2, 3))                   # a pair on one GPU
    first = [m for m, _, _ in got][:min(len(gpus), 3)]
    assert first == ["new", "rc5", "new"][:len(first)]                          # side by side the starts alternate too
    if len(gpus) == 1:
        assert [(m, k) for m, k, _ in got] == list(look.UNITS)                   # new 1, rc5 1, new 2, rc5 2, new 3, rc5 3


def test_a_pair_whose_gpu_is_gone_ends_on_another_one(ready):
    ready.one(gpu=2, gpus="0 2")
    code, out, _ = ready.begin_run(0, "0 2")
    assert code == 0 and out.startswith(f"{RC5}_look3_run2 ")                    # not the other half of the first pair: that waits for GPU 2
    assert look.choose(ready.book(), 1, {0, 1, 2})[1] == 3
    assert look.choose(ready.book(), 7, {0, 7}) == ("rc5", 1)                     # without GPU 2 anybody takes it


def test_every_run_has_a_name_that_tells_it(ready):
    names = ready.six()
    assert names == [f"{m}_look3_run{k}" for k in (1, 2, 3) for m in (NEW, RC5)] and ready.begin_run()[:2] == (0, "")
    d = ready.dir() / "look3"
    assert sorted(f.stem for f in d.glob("*.json")) == sorted(UNITS) and all(oct(f.stat().st_mode)[-3:] == "400" for f in d.glob("*.json"))
    r = json.loads((d / "rc5_run2.json").read_text())
    assert set(r) == look.DONE_KEYS and (r["name"], r["model"], r["run"], r["try"], r["gpu"], r["exit_code"]) == (f"{RC5}_look3_run2", "rc5", 2, 1, 0, 0)
    assert r["package"] == {"dir": str(ready.tr.ref_package), "sha256": ready.ref.digest} and r["score_sha256"] == sha(look.score_file(r["name"])) and r["yes_commit"] == C_YES
    log = (ready.w / "logs/dev_access.log").read_text()
    for n in names:                                                          # one START and one END line each, from this job
        assert [len(re.findall(rf"\ttools/l24/look3\.sh\tMOE-DEV-LOOK-{x} cand=T2 run={n} ", log)) for x in ("START", "END")] == [1, 1]
        assert re.fullmatch(r"[a-z0-9_]+", n) and re.sub(r"_look3_run\d(_try\d+)?$", "", n) in (NEW, RC5)
    book = (d / "book.log").read_text()
    assert book.count("\tstart\t") == book.count("\tfinished\t") == 6


# --- runs that break off ------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rc,score,why", [(5, False, "exit code 5"), (124, False, "exit code 124: it was stopped, by a time limit or by hand"), (0, False, "exit code 0, but no complete score file")])
def test_a_run_that_breaks_off_is_put_aside_and_made_again_as_a_whole(ready, rc, score, why):
    code, name = ready.one(rc=rc, score=score)
    assert code == 10 and name == f"{NEW}_look3_run1" and ready.book().done == {} and ready.book().going == {}
    r = json.loads((ready.dir() / f"look3/broken/{name}.json").read_text())
    assert (r["why"], r["exit_code"], r["model"], r["run"], r["try"]) == (why, rc, "new", 1, 1)
    assert ready.call("runs", "--of", NEW)[1] == " ".join(UNITS)
    code, name = ready.one()
    assert (code, name) == (0, f"{NEW}_look3_run1_try2")                        # as a whole, under a name of its own
    for k in range(5):
        assert ready.one()[0] == 0
    assert ready.decide()[0] == 0
    f, text = ready.rec("final"), (ready.dir() / "final.txt").read_text()
    assert [(x["name"], x["why"]) for x in f["look"]["broke_off_and_made_again"]] == [(f"{NEW}_look3_run1", why)] and f"{NEW}_look3_run1 ({why})" in text and "(attempt 2)" in text
    assert [x["name"] for x in f["look"]["runs"]].count(f"{NEW}_look3_run1_try2") == 1 and len(f["look"]["runs"]) == 6


def test_half_a_score_file_is_no_result(ready):
    code, out, _ = ready.begin_run()
    name = out.split()[0]
    ready.begin_line(name)
    f = ready.write_score(name, "x")
    f.write_text(f.read_text()[:-40])
    ready.end_line(name, 1)
    assert ready.call("run-end", "--of", NEW, "--name", name, "--rc", 1)[0] == 10
    put(look.score_file(f"{NEW}_look3_run1_try2"), "")                          # nor may a file lie where the next one will be written
    refuses(ready, "there is a trace of", *START)


def test_a_run_with_a_complete_score_file_is_finished_whatever_happened_then(ready):
    code, name = ready.one(rc=143)
    assert code == 0 and ready.book().done["new", 1]["exit_code"] == 143
    assert ready.begin_run()[1].split()[0] == f"{RC5}_look3_run1"                    # it is not made again


@pytest.mark.parametrize("when", ["before the START line", "in the middle", "after the score file"])
def test_a_crash_of_the_job_is_seen_at_the_next_start(ready, when):
    ready.one()
    dead = subprocess.Popen(["sleep", "60"])
    code, out, _ = ready.begin_run(pid=dead.pid)
    name, pkg = out.split()
    ready.t += dt.timedelta(seconds=2)
    if when != "before the START line":
        ready.begin_line(name)
    ready.t += dt.timedelta(minutes=5)
    if when == "after the score file":
        ready.write_score(name, pkg)
    assert ready.call("runs", "--of", NEW)[1] == " ".join(UNITS[1:]) and ready.book().going != {}           # still going: its process lives
    dead.kill(), dead.wait()
    ready.t += dt.timedelta(minutes=30)
    left = ready.call("runs", "--of", NEW)[1].split()
    log = (ready.w / "logs/dev_access.log").read_text()
    ends = re.findall(rf"\tMOE-DEV-LOOK-END cand=T2 run={name} rc=(\S+) aggregate_sha256=(\S*) written_later=", log)
    if when == "after the score file":
        assert left == UNITS[2:] and ready.book().done["rc5", 1]["exit_code"] is None and ends == [("0", sha(look.score_file(name)))]          # it is finished and never made again
    else:
        why = json.loads((ready.dir() / f"look3/broken/{name}.json").read_text())["why"]
        assert left == UNITS[1:] and why.startswith("the job ended before this run did") and ("no dev access" in why) == (when == "before the START line")
        assert ends == ([] if when == "before the START line" else [("none", "")])
        assert ready.one()[1] == f"{name}_try2"
    while ready.call("runs", "--of", NEW)[1]:
        assert ready.one()[0] == 0
    assert ready.decide()[0] == 0, ready.decide()


def test_a_run_whose_engine_still_lives_is_not_made_again(ready):
    dead = subprocess.Popen(["sleep", "60"])
    name = ready.begin_run(pid=dead.pid)[1].split()[0]
    dead.kill(), dead.wait()
    f = ready.dir() / f"look3/.alive_{name}"
    engine = subprocess.Popen(["bash", "-c", f"exec 7> {f}; flock 7; echo held; exec sleep 60"], stdout=subprocess.PIPE)
    assert engine.stdout.readline() == b"held\n"
    ready.call("runs", "--of", NEW)
    assert [x["name"] for x in ready.book().going.values()] == [name] and ready.begin_run()[1] == "" and ready.decide()[0] == 3               # nobody touches it
    engine.kill(), engine.wait()
    assert ready.call("runs", "--of", NEW)[1] == " ".join(UNITS) and [x["name"] for x in ready.book().broken] == [name]


def test_a_finished_run_is_never_closed_or_made_again(ready):
    name = ready.one()[1]
    refuses(ready, "closed already", "run-end", "--of", NEW, "--name", name, "--rc", 0)
    refuses(ready, "was not begun", "run-end", "--of", NEW, "--name", f"{RC5}_look3_run1", "--rc", 0)
    refuses(ready, "was never authorized", "run-end", "--of", "l24_t2_other", "--name", name, "--rc", 0)
    refuses(ready, "was never authorized", "runs", "--of", "../x")
    assert ready.begin_run()[1].split()[0] == f"{RC5}_look3_run1"


def test_two_gpus_never_get_the_same_run(ready):
    a, b, c = (ready.begin_run(x, "0 1 2 7")[1].split()[0] for x in (0, 1, 2))
    assert [a, b, c] == [f"{NEW}_look3_run1", f"{RC5}_look3_run2", f"{NEW}_look3_run3"] and ready.begin_run(7, "0 1 2 7")[:2] == (0, "")


def test_entries_wait_for_each_other(ready):
    ready.one()
    with open(ready.dir() / "look3/.lock") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        p = subprocess.run([sys.executable, "-c", f"import fcntl; fcntl.flock(open({str(ready.dir() / 'look3/.lock')!r}), fcntl.LOCK_EX | fcntl.LOCK_NB)"], capture_output=True, text=True)
    assert "BlockingIOError" in p.stderr


# --- the decision: every bar on both sides of its limit --------------------------------------------------------------------------------------------------
# rc5's made-up runs have the numbers of its real single run: T 1224 of 3,107, base 0.4696, 1095 right of the 2,900 others, C 0.7723
S = {}
BARS = [
    ("all equal", [S, S, S], [S, S, S], []),
    ("T: one answer below in one run", [S, dict(counting=128), S], [S, S, S], ["T"]), ("T: one below, one above", [dict(counting=128), S, dict(counting=130)], [S, S, S], []),
    ("T: one answer above", [S, S, dict(counting=130)], [S, S, S], []), ("T: rc5 one answer above in one run", [S, S, S], [S, S, dict(counting=130)], ["T"]),
    ("T: two below, one far above", [dict(counting=128), dict(counting=128), dict(counting=131)], [S, S, S], []), ("T: two below, one not enough above", [dict(counting=128), dict(counting=128), dict(counting=130)], [S, S, S], ["T"]),
    ("base: 0.0001 below in one run", [S, S, dict(base="0.4695")], [S, S, S], ["BASE"]), ("base: one below, one above", [dict(base="0.4697"), S, dict(base="0.4695")], [S, S, S], []),
    ("base: rc5 0.0001 above in one run", [S, S, S], [dict(base="0.4697"), S, S], ["BASE"]), ("base: 0.0001 above", [dict(base="0.4697"), S, S], [S, S, S], []),
    ("without counting: one answer below", [dict(other=1094, counting=130), S, S], [S, S, S], ["BASE_WITHOUT_COUNTING"]), ("without counting: C 0.0001 below", [S, dict(C="0.7722"), S], [S, S, S], ["BASE_WITHOUT_COUNTING"]),
    ("without counting: one below, one above", [dict(other=1094, counting=130), S, dict(other=1096, counting=128)], [S, S, S], []),
    ("without counting: rc5 one answer above", [S, S, S], [S, dict(other=1096, counting=128), S], ["BASE_WITHOUT_COUNTING"]),
    ("malformed: 5 in every run", [dict(malformed=5)] * 3, [S, S, S], []), ("malformed: 6 in the first run", [dict(malformed=6), S, S], [S, S, S], ["MALFORMED"]),
    ("malformed: 6 in the last run, 0 in the others", [S, S, dict(malformed=6)], [S, S, S], ["MALFORMED"]), ("malformed: rc5's do not count", [S, S, S], [dict(malformed=9)] * 3, []),
    ("everything below", [dict(counting=100, other=1000, base="0.4000", C="0.7000", malformed=7)] * 3, [S, S, S], ["T", "BASE", "BASE_WITHOUT_COUNTING", "MALFORMED"])]


@pytest.mark.parametrize("new,rc5,failed", [x[1:] for x in BARS], ids=[x[0] for x in BARS])
def test_every_bar_on_the_means_of_three_runs(ready, new, rc5, failed):
    ready.six(new, rc5)
    code, out, err = ready.decide()
    assert code == (10 if failed else 0), err
    r = ready.rec("final")
    assert r["status"] == ("NOT_PASSED" if failed else "PASSED") and ready.failed("final") == failed and set(r["bars"]) == {"T", "BASE", "BASE_WITHOUT_COUNTING", "MALFORMED"}
    assert out == f"TRACK 2 look: {r['status']} (record: {ready.dir()}/final.json, summary: final.txt)"


def test_the_means_are_exact_fractions():
    a = [{"T": F(1224, 3107), "base": F("0.4696"), "base_nc": F(4, 5) * F(1095, 2900) + F("0.7723") / 5, "T_nc": F(1095, 2900), "C": F("0.7723"), "malformed": 0} for _ in range(3)]
    b = [dict(x) for x in a]
    b[0]["base"], b[1]["base"] = F("0.4695"), F("0.4697")
    x = look.bars_of(b, a)
    assert all(y["passed"] for y in x.values()) and x["BASE"]["diff"] == 0 and x["T"]["candidate"] == F(1224, 3107) and x["BASE"]["exactly"] == {"candidate": "587/1250", "reference": "587/1250"}
    b[1]["base"] = F("0.4697") - F(1, 10 ** 30)                                 # no tolerance
    assert not look.bars_of(b, a)["BASE"]["passed"] and look.bars_of(b, a)["BASE"]["diff"] == -F(1, 3 * 10 ** 30)
    for bad in ((a[:2], a), (a, a[:2]), (a + a[:1], a), ([], [])):
        with pytest.raises(g.Refused, match="runs, not 3 of each model"):
            look.bars_of(*bad)


def test_the_numbers_are_those_of_the_gate(ready):
    """T, base, base without counting, C and the malformed replies of a run, as look_numbers reads them; the gate's own bars of a single run agree with these."""
    new = [dict(counting=131, other=1101, base="0.4711", C="0.7750", malformed=2), dict(counting=127, other=1099, base="0.4702", C="0.7711", malformed=4), dict(counting=133, other=1090, base="0.4699", C="0.7802")]
    ready.six(new)
    assert ready.decide()[0] == 0
    r = ready.rec("final")
    one = [x["numbers"] for x in r["look"]["runs"] if x["model"] == "new"]
    assert [round(x["T"] * 3107, 6) for x in one] == [1232, 1226, 1223] and [x["base"] for x in one] == [0.4711, 0.4702, 0.4699] and [x["malformed"] for x in one] == [2, 4, 0]
    assert [round(x["base_nc"], 9) for x in one] == [round(0.8 * n["other"] / 2900 + 0.2 * float(n["C"]), 9) for n in new]
    d = r["dev"]["candidate"]
    assert d["T"] == pytest.approx((1232 + 1226 + 1223) / 3 / 3107, abs=1e-15) and d["base"] == pytest.approx((0.4711 + 0.4702 + 0.4699) / 3, abs=1e-15) and (d["malformed"], d["malformed_each_run"], d["n"], d["runs"]) == (4, [2, 4, 0], 3107, 3)
    pins = {k: x for k, x in ready.pins.items()}
    ref = g.reference_on_dev(g.TRACKS[2], pins)
    same = [g.look_numbers(f"{NEW}_look3_run{k}", str(ready.pkg), look.score_file(f"{NEW}_look3_run{k}")) for k in (1, 2, 3)]
    assert look.mean([ref] * 3) == {k: ref[k] for k in look.PARTS} and look.bars_of(same[:1] * 3, [ref] * 3)["BASE"]["passed"] == g.look_bars(g.TRACKS[2], same[0], ref, 1)["BASE"]["passed"]


def test_rc5s_old_single_run_decides_nothing_and_is_reported(ready):
    low = dict(counting=120, other=1080, base="0.4600", C="0.7600")              # both models far below the single run of 2026-12-16
    ready.six([low] * 3, [low] * 3)
    assert ready.decide()[0] == 0
    r, text = ready.rec("final"), (ready.dir() / "final.txt").read_text()
    old = r["single_run_of_2026_12_16"]["rc5"]
    assert (old["base"], round(old["T"], 4), old["C"]) == (0.4696, 0.3939, 0.7723) and "rc5's single run of 2026-12-16 (reported, no longer decides): T 0.3939, base 0.4696" in text


def test_the_new_model_must_beat_the_three_runs_and_not_the_old_one(ready):
    ready.six([dict(counting=130, other=1096, base="0.4699", C="0.7730")] * 3, [dict(counting=131, other=1097, base="0.4700", C="0.7731")] * 3)
    assert ready.decide()[0] == 10 and ready.failed("final") == ["T", "BASE", "BASE_WITHOUT_COUNTING"]        # better than the single run of 2026-12-16, and still rc5 stays


@pytest.mark.parametrize("only", [0, 1, 5])
def test_no_number_before_all_six_runs_are_finished(ready, monkeypatch, only):
    ready.six(only=only)
    monkeypatch.setattr(g, "look_numbers", lambda *a: pytest.fail("read"))
    code, out, err = ready.decide()
    assert code == 3 and f"{6 - only} of the 6 runs are not finished" in err and out == "" and ready.rec("final") is None and not (ready.dir() / "final.txt").exists()


def test_five_runs_and_one_that_broke_off_are_not_six(ready):
    ready.six(only=5)
    assert ready.one(rc=1, score=False)[0] == 10 and ready.decide()[0] == 3 and ready.rec("final") is None
    assert ready.one()[0] == 0 and ready.decide()[0] == 0


# --- the decision: everything that must fit -----------------------------------------------------------------------------------------------------------------
def edit_record(w, u, **kw):
    f = w.dir() / f"look3/{u}.json"
    r = json.loads(f.read_text())
    os.chmod(f, 0o600)
    f.write_text(json.dumps({**r, **kw}))


def edit_log(w, a, b, n=1):
    f = w.w / "logs/dev_access.log"
    s = f.read_text()
    assert a in s, a
    f.write_text(s.replace(a, b, n))


def end_of(w, name):
    return next(x for x in (w.w / "logs/dev_access.log").read_text().splitlines(True) if f"LOOK-END cand=T2 run={name} " in x)


def change(f, text=" "):
    f.write_text(f.read_text() + text)


N1, R1, N3 = f"{NEW}_look3_run1", f"{RC5}_look3_run1", f"{NEW}_look3_run3"
FAULTS = {
    "a score file changed": (lambda w: change(look.score_file(R1)), "its score file is missing or changed"), "a score file is gone": (lambda w: look.score_file(N1).unlink(), "its score file is missing or changed"),
    "no END line": (lambda w: edit_log(w, end_of(w, N1), ""), "1 START and 0 END lines"), "two END lines": (lambda w: edit_log(w, end_of(w, N1), end_of(w, N1) * 2), "1 START and 2 END lines"),
    "another authorization in a START line": (lambda w: edit_log(w, f"run={N1} prelook_sha256={w.psha}", f"run={N1} prelook_sha256={'0' * 64}"), "do not name this run"),
    "another score file in an END line": (lambda w: edit_log(w, sha(look.score_file(N3)), "0" * 64), "do not name this run"),
    "somebody else opened a run": (lambda w: w.line(w.t, f"score run={R1}{TAG}", "somebody"), "names it outside its run"),
    "the scorer came back later": (lambda w: w.line(w.t, f"/q/runs/{N1}{TAG}/pass1.jsonl", g.DEV_SCORER), "names it outside its run"),
    "another model was scored meanwhile": (lambda w: w.line(w.t, f"/q/runs/f9_9b_p16{TAG}/pass1.jsonl", g.DEV_SCORER), "names another dev look of this round"),
    "a seventh run": (lambda w: w.line(w.t, f"MOE-DEV-LOOK-START cand=T2 run={NEW}_look3_run4 prelook_sha256=x", look.SH_REL), "names another dev look of this round"),
    "a run by the old rule": (lambda w: w.line(w.t, f"MOE-DEV-LOOK-START cand=T2 run={NEW} prelook_sha256=x", g.JOB_CALLER), "names another dev look of this round"),
    "a score file older than its run": (lambda w: os.utime(look.score_file(N3), (T("2026-12-26T12:00").timestamp(),) * 2), "do not fit"),
    "a record of another package": (lambda w: edit_record(w, "new_run2", package={"dir": str(w.pkg), "sha256": "0" * 64}), "another package, GPU or memory setting"),
    "a record of another GPU": (lambda w: edit_record(w, "new_run2", gpu=3), "another package, GPU or memory setting"), "a record of another memory setting": (lambda w: edit_record(w, "rc5_run2", gpu_memory_setting="0.92"), "another package, GPU"),
    "a record of another name": (lambda w: edit_record(w, "rc5_run2", name=N1), "not the name of attempt 1"), "a record with a key more": (lambda w: edit_record(w, "rc5_run2", more=1), "is that of something else"),
    "a record of another run": (lambda w: edit_record(w, "rc5_run2", run=3), "is that of something else"), "a run with changed code": (lambda w: edit_record(w, "rc5_run2", code_as_pinned=False), "changed while it ran"),
    "the package of the new model changed": (lambda w: change(w.pkg / "chat_template.jinja"), "wrong package"), "the package of rc5 changed": (lambda w: change(w.tr.ref_package / "tokenizer.json"), "wrong package of rc5"),
    "a file more in rc5's package": (lambda w: put(w.tr.ref_package / "more.py", "x"), "wrong package of rc5"), "a folder in rc5's package": (lambda w: put(w.tr.ref_package / "sub/x.py", "x"), "wrong package of rc5"),
    "a file less in rc5's package": (lambda w: (w.tr.ref_package / "video_preprocessor_config.json").unlink(), "wrong package of rc5"),
    "the lock file of another": (lambda w: (os.chmod(w.lock(), 0o600), put(w.lock(), {**json.loads(w.lock().read_text()), "X": "l24_t2_x"})), "belongs to l24_t2_x"),
    "no lock file": (lambda w: w.lock().unlink(), "LOOK is missing"), "the user's yes was withdrawn": (lambda w: w.say(line="- (open)"), "exactly one line"),
    "another yes": (lambda w: w.versions.insert(0, ["d" * 40, "2026-12-26T12:30:00+01:00", approved_text(line=line(words="other words"))]), "the user's yes or this tool changed since it began"),
    "another version of this tool": (lambda w: w.own_commit(INDEPENDENT_CHECK=w.own_check("a third one, 2026-12-26 13:00")), "or this tool changed since it began"),
    "the candidate file changed": (lambda w: w.edit_candidate(what="other words"), "changed since the look was authorized"), "the candidate was withdrawn": (lambda w: put(w.dir() / "withdrawn.json", {"why": "test", "written_at": "x"}), "was withdrawn: test"),
    "the harness changed": (lambda w: w.mp.setattr(g, "code_problems", lambda: ["eval/ must stay unchanged"]), "eval/ must stay unchanged")}


@pytest.mark.parametrize("fn,why", FAULTS.values(), ids=FAULTS)
def test_runs_that_are_not_those_of_the_rule_decide_nothing(ready, fn, why):
    ready.six()
    fn(ready)
    code, out, err = ready.decide()
    assert code == 2 and why in err and out == "" and ready.rec("final") is None and not (ready.dir() / "final.txt").exists(), err


SCORE_FAULTS = {"another run": dict(run="other"), "the export, not the package": dict(package="/x/export"), "another snapshot": dict(dev_snapshot="x"), "another judge": dict(field_judge_version={}), "a side score": dict(score_tag="x"),
                "another C": dict(base_score_C_source="pass2.exact"), "a dry run's dummy": {v.og().DUMMY: True}, "too few questions": dict(n_items=3000)}


@pytest.mark.parametrize("who", ["new", "rc5"])
@pytest.mark.parametrize("kw", SCORE_FAULTS.values(), ids=SCORE_FAULTS)
def test_a_score_file_of_something_else_decides_nothing(ready, who, kw):
    if "run" in kw:                                                          # this one is no result at all: the run broke off
        assert ready.one(**kw)[0] == 10
        return
    ready.six(**{who: [S, kw, S]})
    code, _, err = ready.decide()
    assert code == 2 and ("not the one of this package and this harness" in err or "covers 3107 items" in err) and ready.rec("final") is None


def test_an_answer_without_a_verdict_decides_nothing(ready):
    ready.six(new=[S, S, dict(pass1={**score_file(2)["pass1"], "unjudged": 1})])
    code, _, err = ready.decide()
    assert code == 2 and "answers without a verdict" in err


@pytest.mark.parametrize("who", ["new", "rc5"])
def test_a_wrong_package_begins_no_run(ready, who):
    f = (ready.pkg if who == "new" else ready.tr.ref_package) / "tokenizer.json"
    old = f.read_text()
    change(f)
    refuses(ready, "wrong package", *START)
    assert ready.quiet()
    f.write_text(old)
    ready.one()
    change(f)
    refuses(ready, "wrong package", *START)                                    # nor a later run
    assert len(ready.book().every()) == 1


def test_the_texts_for_readers_may_change_while_the_look_runs(ready):
    ready.one()
    change(ready.pkg / "README.md")
    for _ in range(5):
        assert ready.one()[0] == 0
    assert ready.decide()[0] == 0


def test_a_broken_attempt_with_a_result_stops_the_decision(ready):
    name = ready.one(rc=5, score=False)[1]
    for _ in range(6):
        assert ready.one()[0] == 0
    ready.write_score(name, str(ready.pkg))                                      # it appears later
    code, _, err = ready.decide()
    assert code == 2 and "broke off, but it has a complete score file" in err


def test_a_score_file_that_changes_while_it_is_read_decides_nothing(ready, monkeypatch):
    ready.six()
    real = g.look_numbers
    monkeypatch.setattr(g, "look_numbers", lambda run, *a: {**real(run, *a), "aggregate_sha256": "0" * 64} if run == N3 else real(run, *a))
    code, _, err = ready.decide()
    assert code == 2 and f"the score file of {N3} changed while it was read" in err and ready.rec("final") is None


def test_two_runs_at_once_on_a_gpu_are_not_two_runs(ready):
    ready.six()
    r = json.loads((ready.dir() / "look3/new_run1.json").read_text())
    edit_record(ready, "new_run1", end=mg.iso(mg.parse_time(r["end"]) + dt.timedelta(minutes=5)))
    code, _, err = ready.decide()
    assert code == 2 and f"{RC5}_look3_run1 began on GPU 0 before {NEW}_look3_run1 had ended there" in err


# --- after the decision ---------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [False, True], ids=["passed", "not passed"])
def test_after_the_decision_nothing_runs_any_more(ready, bad):
    ready.six(new=[dict(malformed=6 if bad else 0), S, S])
    assert ready.decide()[0] == (10 if bad else 0)
    before = {f: f.read_bytes() for f in ready.dir().rglob("*") if f.is_file() and not f.name.startswith("refused")}
    log = (ready.w / "logs/dev_access.log").read_bytes()
    refuses(ready, "is decided already", *START)
    refuses(ready, "is decided already", "decide")
    code, out, _ = ready.call("check")
    assert code == 2 and "is decided already" in out
    for a in (("take-look",), ("verify",), ("decide", "--phase", "final"), ("decide", "--phase", "prelook")):
        assert ready.cmd(*a) == 2                                              # nor by the gate
    ready.another("l24_t2_second")                                              # nor for another candidate of the track
    ready.t = T("2026-12-26T15:00")
    g.main(["--track", "2", "begin"])
    assert ready.cmd("decide", "--phase", "prelook") == 2 and ready.cmd("take-look") == 2
    code, _, err = ready.begin_run()
    assert code == 2 and "no authorized look" in err
    assert {f: f.read_bytes() for f in before} == before and (ready.w / "logs/dev_access.log").read_bytes() == log
    assert all(oct((ready.dir(NEW) / x).stat().st_mode)[-3:] == "400" for x in ("final.json", "final.txt"))


def test_a_crash_while_recording_leaves_no_decision(ready, monkeypatch):
    ready.six()
    real = g.write_once
    monkeypatch.setattr(g, "write_once", lambda p, t: real(p, t) if p.suffix == ".txt" else 1 / 0)
    code, out, err = ready.decide()
    assert code == 1 and ready.rec("final") is None and (ready.dir() / "final.txt").exists() and out == "" and "ERROR ZeroDivisionError" in err
    monkeypatch.setattr(g, "write_once", real)
    assert ready.decide()[0] == 0


def test_no_number_of_the_look_is_shown_or_logged(ready, monkeypatch):
    said = []
    real = ready.call
    monkeypatch.setattr(ready, "call", lambda *a: said.append(real(*a)) or said[-1])
    ready.one(rc=5, score=False)
    ready.one(counting=131, other=1101, base="0.4711", C="0.7750", malformed=3)
    ready.decide()
    for _ in range(5):
        ready.one()
    ready.call("check"), ready.call("status"), ready.decide(), ready.call("status"), ready.call("check")
    text = "\n".join(x for _, out, err in said for x in (out, err)) + (ready.dir() / "look3/book.log").read_text() + "".join(f.read_text() for f in (ready.dir() / "look3").rglob("*.json"))
    text = re.sub(r"[0-9a-f]{40,64}", "", text)
    assert "TRACK 2 look: PASSED" in text and not re.search(r"0\.(?!85\b)\d\d", text) and not re.search(r"\b(1232|1224|3107|0?\.47|malformed)\b", text)


def test_the_text_of_an_unexpected_error_is_not_printed(ready, monkeypatch):
    ready.six()
    monkeypatch.setattr(g, "look_numbers", lambda *a: (_ for _ in ()).throw(ValueError("base 0.4711")))
    code, out, err = ready.decide()
    assert code == 1 and "ERROR ValueError in" in err and "0.4711" not in out + err and ready.rec("final") is None


# --- the record ---------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_record_holds_what_the_packaging_scripts_read(ready):
    """scratch/lift24/pkg2: p2.decision (look.py, dev_step.sh, freeze.sh, hf_upload.py) and make_freeze.py."""
    ready.six()
    assert ready.decide()[0] == 0
    f, pre = ready.rec("final"), ready.rec("prelook")
    assert (f["status"], f["X"], f["track"], f.get("trial")) == ("PASSED", NEW, 2, None) == ("PASSED", pre["X"], pre["track"], pre.get("trial")) and mg.parse_time(f["written_at"])
    assert f["prelook_sha256"] == ready.psha and pre["status"] == "LOOK_AUTHORIZED" and pre["reference"] == f["reference"] == "sft_t2_9b_v94_mlp"
    assert f["candidate"]["package"]["dir"] == str(ready.pkg) == pre["candidate"]["package"]["dir"] and f["candidate"]["package"]["files"] == g.file_hashes(ready.pkg)
    (t0, first), (t1, last) = f["look"]["start"], f["look"]["end"]
    assert mg.parse_time(t0) < mg.parse_time(t1) and ready.psha in first and " rc=0 " in last and last.split("aggregate_sha256=")[1].split()[0] == sha(look.score_file(f"{RC5}_look3_run3"))
    assert f"run={NEW}_look3_run1 " in first and f"run={RC5}_look3_run3 " in last
    look_, again = f["look"]["runs"], f["look"]["broke_off_and_made_again"]        # p2.the_six
    assert sorted((r["model"], r["run"]) for r in look_) == sorted((m, k) for m in ("new", "rc5") for k in (1, 2, 3)) and again == []
    for r in look_:
        assert re.fullmatch(rf"{NEW if r['model'] == 'new' else 'reference_t2_rc5'}_look3_run{r['run']}(_try\d+)?", r["name"]) and f" run={r['name']} " in r["start"][1] and ready.psha in r["start"][1]
        assert re.search(rf" run={r['name']} rc=\S+ aggregate_sha256=[0-9a-f]{{64}}\b", r["end"][1]) and mg.parse_time(r["start"][0]) < mg.parse_time(r["end"][0])
    names = re.findall(r"\teval/harness_replica/sanity/dev_score\.py\t\S*/runs/([^/\s]*_t2_[^/\s]*)/pass1\.jsonl", (ready.w / "logs/dev_access.log").read_text())
    assert {re.sub(r"_look3_run\d(_try\d+)?$", "", n.split("@")[0]) for n in names} == {NEW, RC5}          # look.py: how the models that were scored are counted


def test_the_record_and_the_summary_hold_everything_for_a_reader(ready):
    new = [dict(counting=131, other=1101, base="0.4711", C="0.7750", malformed=2), dict(counting=129, base="0.4700"), dict(counting=133, other=1099, base="0.4709", C="0.7760")]
    ready.six(new)
    assert ready.decide()[0] == 0
    r, text = ready.rec("final"), (ready.dir() / "final.txt").read_text()
    assert r["approval_of_three_runs"] == look.approval() and r["approval"]["words"] == "yes, both tracks" and r["rule_of_three_runs"]["sha256"] == look.TEXT_SHA256 and "## 3. " in r["rule_of_three_runs"]["text"]
    assert r["reading_of_three_runs"] == look.READING and r["reading"] == g.READING and r["gate"]["sha256"] == look.GATE_SHA256 and r["look3_pins"] == ready.own and "## L-4." in r["rules"]["text"]
    assert r["look3"] == {"look3.py": sha(HERE / "look3.py"), "look3.sh": sha(HERE / "look3.sh"), "LOOK3_PINS.txt": sha(ready.w / "LOOK3_PINS.txt")}
    runs = r["look"]["runs"]
    assert [(x["model"], x["run"], x["gpu"], x["minutes"], x["exit_code"]) for x in runs] == [(m, k, 0, 9.0, 0) for k in (1, 2, 3) for m in ("new", "rc5")]
    assert all(x["numbers"]["aggregate_sha256"] == sha(look.score_file(x["name"])) and x["package"]["sha256"] for x in runs) and r["look"]["broke_off_and_made_again"] == []
    sd = r["spread_between_runs"]
    assert sd["rc5"] == {k: 0.0 for k in look.PARTS} and sd["candidate"]["base"] == pytest.approx(0.000585947, abs=1e-8)                      # divided by 2, not by 3
    assert r["bars"]["T"]["exactly"] == {"candidate": str(F(1232 + 1224 + 1232, 3 * 3107)), "reference": str(F(1224, 3107))} and r["look"]["snapshot"] == "cf3445ebef35" and r["look"]["lock"]["X"] == NEW
    assert r["other_dev_accesses_of_this_round"] == {"the look of Track 3": 4}
    for words in ("DECISION: PASSED", "means of three runs", "base (0.8 T + 0.2 C)                0.47067  0.46960  +0.00107  needs at least rc5's mean: ok", "2, 0, 0 (at most 5 in each): ok", "Every single run", "standard deviation between the runs",
                  "runs that broke off and were made again as a whole: none", "the look of Track 3 4", "the log of each run shows: 1, 1, 1, 1, 1, 1 (one is right)", YES["words"], "yes, both tracks", "ask the user for the upload, by 2026-12-27T12:00:00+01:00"):
        assert words in text, words
    assert len(re.findall(r"(?m)^  (?:new|rc5) run [123] +0 \d\d:\d\d:\d\d +9\.0 +0\.\d{4} +0\.\d{4} +0\.\d{4} +0\.\d{4}  \d$", text)) == 6 and text.count("\n") < 50


def test_a_lost_look_says_that_rc5_stays(ready):
    ready.six(new=[dict(base="0.4690"), S, S])
    assert ready.decide()[0] == 10
    text = (ready.dir() / "final.txt").read_text()
    assert "failed at the dev look: BASE; rc5 stays, and there is no second look" in text and "rc5 stays the model of Track 2. No second look." in text and "ask the user" not in text


def test_status_and_check_say_where_the_look_stands(world):
    code, out, _ = world.call("check")
    assert code == 2 and "never began" in out
    world.ready()
    code, out, _ = world.call("check")
    assert code == 0 and out == f"LOOK3 OK: {NEW} against rc5; the user's yes of {YES['at']}; the gate's prelook: LOOK_AUTHORIZED" and world.quiet()
    assert "not begun" in world.call("status")[1]
    world.one(), world.one(rc=5, score=False), world.begin_run()
    out = world.call("status")[1]
    assert "taken or begun" in out and f"{NEW}: finished new_run1; going {RC5}_look3_run1_try2; broke off {RC5}_look3_run1; decision none" in out
    assert world.call("check")[0] == 0                                           # a look that has begun may go on


def test_check_names_everything_that_is_missing_at_once(world):
    world.own_commit(INDEPENDENT_CHECK=g.TO_FILL)
    world.say(line="- (open)")
    world.commit(INDEPENDENT_CHECK=g.TO_FILL)
    code, out, _ = world.call("check")
    assert code == 2 and out.splitlines()[-1] == "LOOK3 NOT READY: 3 open point(s)" and "nobody else has checked" in out and "exactly one line" in out and "INDEPENDENT_CHECK is TO_FILL but needed" in out


def test_check_says_how_to_bring_new_pins_of_the_gate_here(ready):
    ready.committed += b"# the gate's branch is further\n"
    code, out, _ = ready.call("check")
    assert code == 2 and "PINS.txt differs from the file committed on l24-gate" in out and f"git -C {look.REPO} merge --no-edit l24-gate" in out
    refuses(ready, "PINS.txt differs", *START)


def test_print_pins_gives_the_values_of_the_pins_file(world):
    code, out, err = world.call("print-pins")
    assert code == 0 and out == "\n".join(f"{k}={x}" for k, x in world.own.items()) and world.own_check("<who and when>").replace("<who and when>; ", "") .split("; ", 1)[1] in err


def test_the_command_line(world):
    for a in ([], ["go"], ["run-start"], ["run-end", "--name", "x"], ["decide", "x"], ["runs"]):
        with pytest.raises(SystemExit) as e:
            world.call(*a)
        assert e.value.code == 2


def test_nothing_is_opened_in_the_quarantined_folder(ready, monkeypatch):
    """The packages of the records are checked by the guard before they are opened."""
    from data_engine import guard
    q = ready.w / "quarantine"
    (q / "x").mkdir(parents=True)
    rules = guard.rules()
    monkeypatch.setattr(guard, "rules", lambda: {**rules, "quarantined_paths": [str(q)]})
    f = ready.tr.ref_package / "tokenizer.json"
    f.rename(q / "tokenizer.json"), f.symlink_to(q / "tokenizer.json")
    code, _, err = ready.begin_run()
    assert code == 2 and "is quarantined" in err and ready.quiet()
