"""Track 2's one look at the public dev set with three runs of the new model and three of rc5, the uploaded model (tools/l24/look3.py).

Rule: docs/addendum_track2_look_three_runs_2026-12-25.md, sections 1 to 3: the means over the three runs decide. READING says how this file reads it where it
leaves a choice. Everything else is done by the unchanged gate of the round, l24_gate.py of this checkout (sha256 checked): the bars before the look, the lock
file of the look, the pinned files and packages, and the way from a score file to T, base and base without counting. look3.sh makes the runs and calls this
file. CPU only; it runs no model.

  check            is everything there that the look needs? Records nothing, never touches dev. Exit 0: the look may begin or go on; 4: only its time is over
  runs --of RUN    the runs that are not finished. Closes the records of runs whose job ended before they did
  run-start --gpu G --gpus "0 1 2" --pid P
                   the next run for GPU G: prints its name and the folder of its package, or nothing if none is left for G. The first call makes the gate's
                   lock file LOOK (with the gate's own command take-look): it can be made once per track, so there can be no second look
  run-end --of RUN --name N --rc C [--code-changed]
                   the end of a run. Exit 0: it is finished; 10: it broke off, is put aside and will be made again as a whole
  decide           after all six runs: the means, the bars, final.json and final.txt. Exit 0: PASSED; 10: NOT_PASSED or ABANDONED; 3: asked too early
  status           what is recorded (no number)
  print-pins       the values for LOOK3_PINS.txt
  approval-form    the forms of the approved status line and of the line of the user's yes in the addendum
Exit 2: REFUSED (nothing is decided; the message says why). Exit 1: an error (nothing is decided).
Records: eval_l24/gate/T2/<run>/look3/, one file for every run, and beside the gate's prelook.json the decision: final.json and final.txt, written once,
read-only. A number of the look stands nowhere else: not on the screen, not in a log. No score file is read for its numbers before all six runs are finished.

  cd <this checkout> && env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \\
      uv run --project /home/prachh/v/mmbu-moe --no-sync python tools/l24/look3.py <command>
Tests: test_look3.py and test_look3_job.py (made-up data), rehearse_look3.py (the whole job on a stand-in set). Steps: README.md, "Track 2's look".
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import collections  # noqa: E402
import contextlib  # noqa: E402
import datetime as dt  # noqa: E402
import fcntl  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import statistics  # noqa: E402
import traceback  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
GATE_FILE = REPO / "tools" / "l24" / "l24_gate.py"
GATE_SHA256 = "14e816fe548ca2519abd5d04c2bf9bfd55179799337abd2553a3a961dd21e41c"          # the gate that this file was written for
SCORE_JOB_SHA256 = "6e40200f9b163a391930684670333b54ba5ac5241886a1adab07243bb39ad56d"     # score_l24.sh, whose functions look3.sh runs


def _load_gate():
    if hashlib.sha256(GATE_FILE.read_bytes()).hexdigest() != GATE_SHA256:
        raise SystemExit(f"look3: REFUSED: {GATE_FILE} is not the gate that this file was written for ({GATE_SHA256[:12]}..)")
    spec = importlib.util.spec_from_file_location("l24_gate_for_look3", GATE_FILE)
    m = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


g = _load_gate()                         # the functions below look everything up in it when they run: folders, clock, pins
CET = dt.timezone(dt.timedelta(hours=1))
BRANCH = "l24-look3"
PINS_REL, PY_REL, SH_REL = "tools/l24/LOOK3_PINS.txt", "tools/l24/look3.py", "tools/l24/look3.sh"

# --- the rule ----------------------------------------------------------------------------------------------------------------
ADDENDUM = "docs/addendum_track2_look_three_runs_2026-12-25.md"
TEXT_COMMIT = "450d3001a37619bdca7f08f9185ea838e0644776"           # registry-v1, 2026-12-25 20:23:07: the text of sections 1 to 3 that this file was written for
TEXT_SHA256 = "b03b1e0b4c6fffd4b2b3706cc6893d2cdfaa27edb85a716cccbddef216bf4641"
BEGIN_BY = dt.datetime(2026, 12, 26, 19, 58, tzinfo=CET)           # the first run
MARGIN = dt.timedelta(minutes=2)                                    # between the lock file and the first START line of a slow start
LAST_START = dt.timedelta(minutes=20)                               # no run begins later than this before the decision is due (g.FROZEN_BY)
NUMBERS = (1, 2, 3)                                                 # three runs of each model
MODELS = ("new", "rc5")
UNITS = tuple((m, k) for k in NUMBERS for m in MODELS)
GPUS = (0, 1, 2, 7)
MEMORY = "0.85"                                                     # vLLM's memory setting for both models, as at rc5's look
MALFORMED = 5                                                       # in every single run of the new model
FORMAT = "l24-look3-run-1"
MEANS = (("T", "T"), ("BASE", "base"), ("BASE_WITHOUT_COUNTING", "base_nc"))         # bar -> number of a run
PARTS = ("T", "base", "base_nc", "T_nc", "C")                       # exact numbers of a run that are averaged
MINUTE, CLOCK = dt.timedelta(minutes=1), dt.timedelta(seconds=5)

READING = """\
How look3.py reads the addendum where it leaves a choice. Written on 2026-12-25 between 20:30 and 22:00, before any dev number of a Track 2 model of this round
existed. What the writer knew: the failed look of Track 3 with its numbers, and from progress.md the results of f9, f10 and f10cb on our own sets.
1. Which model. The one that PINS.txt of the gate names as T2_CANDIDATE and that the gate's own prelook has authorized. This file chooses nothing.
2. A run is one start of the four commands of the earlier looks, for one package: all answers, the verdicts of the judge on them, the verdicts on the metadata
   fields, the score. Every run has a name, answers, verdicts and a score file of its own; nothing is shared between two runs. rc5's runs are named
   reference_t2_rc5_look3_run1 to 3, as the gate calls the runs of the uploaded model.
3. The same GPUs for both models: run k of the new model and run k of rc5 are made on the same GPU, one after the other. The starts alternate between the two
   models, also when several GPUs work side by side. If a pair is half done and its GPU is no longer given to the job, the other half goes to another GPU; the
   record names the GPU of every run.
4. A run is finished when its score file is there and complete. Then it is never made again, whatever its exit code was. Any other end is a run that broke off:
   an exit code, a time limit, a stopped job, a crash. Its record says why, its answers, log and lines in the access log stay under its name, and the run is made
   again as a whole under a new name (.._try2). Nobody has seen a number of it: it has no score file, or one that breaks off in the middle.
5. The look begins with the first START line, by Sat Dec 26 19:58:00 CET. The lock file is therefore given only until 19:56. Runs that follow may begin later,
   but not less than 20 minutes before the decision is due, Sun Dec 27 08:00. If the look has not begun by its time, or if it is not decided by 08:00, rc5
   stays: the record then says ABANDONED, and no number is read.
6. The numbers of a run are those of the gate (look_numbers): T = right answers out of 3,107; base = the score file's own number with four decimals; base without
   counting = 0.8 x the share right among the 2,900 other questions + 0.2 x C. A mean is the sum of the three divided by 3, as a fraction, without rounding.
   Equal is enough.
7. At most 5 malformed replies (Pass 1) in every single run of the new model. The malformed replies of rc5 are reported and decide nothing.
8. rc5 is the package with which the gate made the runs of the uploaded model. The newest freeze names every file of it with its sha256. Its single run of
   2026-12-16 is reported from the records of the gates that decided it, and so is the spread between the runs. Neither decides anything.
9. One look: after the lock file is made there is no other one, for no model of the track. After the decision no run begins any more. A dev look of this round
   under a name that is neither one of this look's runs nor the look of Track 3 stops the decision."""


def T2():
    return g.TRACKS[2]


def text_sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


# --- the addendum and the user's yes --------------------------------------------------------------------------------------------
STATUS = "**Status: APPROVED by the user on {} CET.**"
STATUS_RX = re.compile(r"\*\*Status: APPROVED by the user on \d{4}-\d\d-\d\d (?:at )?\d\d:\d\d(?::\d\d)? CET(?: \(see Approval\))?\.\*\*(?: (.*))?")
NOT_YET = re.compile(r"(?i)\b(proposed|waiting|not approved|withdrawn|draft|on condition)\b")


def addendum(rev: str) -> str:
    raw = g.mg.git_show(rev, ADDENDUM)
    if raw is None:
        raise g.Refused(f"git show {rev}:{ADDENDUM} failed")
    return raw.decode()


def sections(text: str) -> str:
    """Sections 1 to 3 of the addendum: from '## 1. ' to the last line before '## 4. '."""
    lines = text.split("\n")
    at = [[i for i, x in enumerate(lines) if x.startswith(f"## {k}. ")] for k in (1, 2, 3, 4)]
    if any(len(x) != 1 for x in at) or at != sorted(at):
        raise g.Refused(f"{ADDENDUM}: the sections 1 to 4 are not there once each and in their order")
    return "\n".join(lines[at[0][0]:at[3][0]]).rstrip() + "\n"


def yes_line(text: str, where: str) -> dict:
    """The user's yes: exactly one line '- LOOK3: {json}' in the whole file, and it stands in '## Approval'."""
    sec = [p for p in re.split(r"(?m)^## ", text) if p.startswith("Approval")]
    got = [g.g3.bare(x) for p in sec for x in p.split("\n") if g.g3.bare(x).startswith("LOOK3:")]
    if len(sec) != 1 or len(got) != 1 or sum(g.g3.bare(x).startswith("LOOK3:") for x in text.split("\n")) != 1:
        raise g.Refused(f"the user's yes is not recorded: {where} does not hold exactly one line '- LOOK3: {{json}}', in '## Approval'")
    try:
        d = json.loads(got[0].removeprefix("LOOK3:"))
        ok = isinstance(d, dict) and set(d) == {"approved", "at", "words"} and d["approved"] is True and isinstance(d["words"], str) and d["words"].strip()
        at = dt.datetime.fromisoformat(d["at"]) if ok else None
    except (ValueError, TypeError):
        ok, at = False, None
    if not ok or at.tzinfo is None:
        raise g.Refused(f"{where}: the LOOK3 line needs exactly approved (true), at (a time with its zone) and words (the user's own)")
    return d


def approval() -> dict:
    """The user's yes to the addendum as it stands on registry-v1 now, or Refused."""
    text, where = addendum(g.MAIN_REF), f"{ADDENDUM} on {g.MAIN_REF}"
    if text_sha(sections(text)) != TEXT_SHA256:
        raise g.Refused(f"sections 1 to 3 of {where} are not the text that this tool was written for (commit {TEXT_COMMIT[:7]}): stop and ask")
    status = [x for x in text.split("\n") if x.startswith("**Status:")]
    m = STATUS_RX.fullmatch(status[0]) if len(status) == 1 else None
    if not m or NOT_YET.search(m[1] or ""):
        raise g.Refused(f"the addendum is not approved: the one status line of {where} does not begin with '{STATUS.format('YYYY-MM-DD at HH:MM:SS')}'")
    d = yes_line(text, where)
    rc, out = g.mg.git("log", "--format=%H %cI", g.MAIN_REF, "--", ADDENDUM)
    since = yes = None                                                       # when the sections got this text; the commit with the yes
    for line in out.split("\n") if rc == 0 else []:
        if not line.strip():
            continue
        commit, when = line.split()
        old = addendum(commit)
        try:
            if text_sha(sections(old)) != TEXT_SHA256:
                break
            since = g.mg.parse_time(when)
            if yes is None or yes[2]:
                same = yes_line(old, commit[:12]) == d
                yes = (commit, since, True) if same else (*yes[:2], False) if yes else None
        except g.Refused:
            if yes is None:
                break
            yes = (*yes[:2], False)
    at = dt.datetime.fromisoformat(d["at"])
    if since is None or yes is None:
        raise g.Refused(f"the history of {ADDENDUM} on {g.MAIN_REF} cannot be read")
    if not since <= at <= yes[1] + 5 * MINUTE:
        raise g.Refused(f"the time of the yes, {d['at']}, is not between the last change of sections 1 to 3 ({g.mg.iso(since)}) and the commit that records it ({g.mg.iso(yes[1])})")
    return {**d, "commit": yes[0], "committed_at": g.mg.iso(yes[1]), "text_last_changed_at": g.mg.iso(since)}


# --- this file's own pins --------------------------------------------------------------------------------------------------------
CHECKED = ("LOOK3_PY_SHA256", "LOOK3_SH_SHA256", "TEXT_SHA256")            # what the independent check is about
FIXED = {"PINS_FORMAT": "l24-look3-pins-1", "GATE_SHA256": GATE_SHA256, "SCORE_JOB_SHA256": SCORE_JOB_SHA256, "TEXT_SHA256": TEXT_SHA256}
PIN_KEYS = ("PINS_FORMAT", "LOOK3_PY_SHA256", "LOOK3_SH_SHA256", "GATE_SHA256", "SCORE_JOB_SHA256", "TEXT_SHA256", "INDEPENDENT_CHECK")
CHECK_RX = re.compile(r"PASS; (\w+(?: \w+){0,3}, \d{4}-\d\d-\d\d \d\d:\d\d(?: CET)?); " + " ".join(f"{k}=[0-9a-f]{{64}}" for k in CHECKED))
BAD_WORDS = re.compile(r"(?i)\b(pass|fail\w*|false|not|no|never|open|pending|without|withheld|problems?)\b")


def own_pins() -> tuple[dict, list[str]]:
    """(LOOK3_PINS.txt, what is wrong): the files here are the pinned ones, committed on l24-look3 and clean, and somebody else has checked exactly them."""
    f = REPO / PINS_REL
    if not f.is_file():
        return {}, [f"{f} is missing"]
    data = f.read_bytes()
    pins, p = g.v.parse_pins(data.decode())
    if g.mg.git_show(BRANCH, PINS_REL) != data:
        p.append(f"{PINS_REL} differs from the file committed on {BRANCH} (pins count only as committed)")
    p += [f"LOOK3_PINS: {'unknown key' if k in pins else 'missing key'} {k}" for k in sorted(set(pins) ^ set(PIN_KEYS))]
    p += [f"LOOK3_PINS: {k} must be {x}" for k, x in FIXED.items() if k in pins and pins[k] != x]
    for key, rel in (("LOOK3_PY_SHA256", PY_REL), ("LOOK3_SH_SHA256", SH_REL)):
        want, c, h = pins.get(key), g.mg.git_show(BRANCH, rel), REPO / rel
        if not h.is_file() or g.v.sha256_file(h) != want or c is None or hashlib.sha256(c).hexdigest() != want:
            p.append(f"{rel} is not the pinned file, here and as committed on {BRANCH}")
    rc, out = g.mg.git("status", "--porcelain", "--untracked-files=no", "--", "tools/l24")
    if rc != 0 or out.strip():
        p.append(f"{REPO} has uncommitted changes in tools/l24")
    seen = pins.get("INDEPENDENT_CHECK", "")
    m = CHECK_RX.fullmatch(seen)
    if seen in ("", g.TO_FILL):
        p.append("LOOK3_PINS: INDEPENDENT_CHECK is TO_FILL: nobody else has checked look3.py, look3.sh and the text of the rule yet")
    elif not m or BAD_WORDS.search(m[1]) or not seen.endswith("; " + " ".join(f"{k}={pins.get(k)}" for k in CHECKED)):
        p.append(f"LOOK3_PINS: INDEPENDENT_CHECK is not 'PASS; <who and when>; {' '.join(k + '=..' for k in CHECKED)}' with the pinned sums, or it names a check that did not end well")
    return pins, p


# --- the state of everything that the look relies on -----------------------------------------------------------------------------
@dataclass
class State:
    own: dict                            # LOOK3_PINS.txt
    yes: dict                            # the user's yes to the addendum
    pins: dict                           # the gate's pins
    approval: dict                       # the user's yes to the rules of the round
    c: dict                              # the candidate file
    sha: str
    recs: dict                           # the gate's records of the candidate
    models: dict                         # new and rc5: {run, package: {dir, files}, digest}

    @property
    def run(self) -> str:
        return self.c["run"]


def state() -> State:
    """Every pin, both approvals, the candidate and the two packages as they are named now, or Refused."""
    own, p = own_pins()
    if p:
        raise g.Refused("; ".join(p))
    yes, t = approval(), T2()
    pins, appr = g.require("decide", t)
    if (pins["GATE_SHA256"], pins["SCORE_JOB_SHA256"]) != (GATE_SHA256, SCORE_JOB_SHA256):
        raise g.Refused("PINS.txt names another gate or another scoring job than look3.py was written for: stop and ask")
    c, sha = g.candidate(t, pins)
    recs = g.records(t, c["run"])
    if "scoring" not in recs:
        raise g.Refused(f"the scoring of {c['run']} never began")
    ref = g.the_reference(t, pins)[0]                                        # the package of the gate's runs of rc5, which the newest freeze names
    models = {"new": {"run": c["run"], "package": c["package"], "digest": g.the_candidate(c, recs["scoring"]).digest},
              "rc5": {"run": ref.name, "package": ref.package, "digest": ref.digest}}        # reference_t2_rc5, as the gate calls the runs of the uploaded model
    if models["new"]["run"] == models["rc5"]["run"] or models["new"]["package"]["dir"] == models["rc5"]["package"]["dir"]:
        raise g.Refused("the new model and rc5 have the same name or the same folder")
    return State(own, yes, pins, appr, c, sha, recs, models)


def right_packages(s: State) -> None:
    """Every file that a model reads has the sha256 of the records, for both packages. Reads all of them."""
    for m, x in s.models.items():
        d = Path(x["package"]["dir"])
        g.guard_files([d])
        if more := g.no_folders(d):
            raise g.Refused(f"wrong package of {m}, {d}: {more[0]}")
        have, want = g.model_files({"files": g.file_hashes(d)}), g.model_files(x["package"])
        if bad := sorted(n for n in {*have, *want} if have.get(n) != want.get(n)):
            raise g.Refused(f"wrong package of {m}, {d}: not the files of the records: {', '.join(bad[:5])}")


def stands(s: State) -> dict:
    """The gate's authorization of the look still holds, and nothing is decided yet. Returns the prelook record."""
    if "final" in s.recs:
        raise g.Refused(f"{s.run} is decided already: there is one look and no further run")
    right_packages(s)
    return g.standing(T2(), s.pins, s.c, s.sha, s.recs)                      # LOOK_AUTHORIZED, the same pins, candidate and package, not withdrawn


def the_lock(s: State, pre: dict) -> dict:
    """The gate's lock file of the look, which must be this candidate's."""
    held = g.v.load_json(g.lock_file(T2()), "the lock file of the look")
    if (held.get("X"), held.get("prelook_sha256"), held.get("package")) != (s.run, pre["_sha256"], s.c["package"]["dir"]):
        raise g.Refused(f"the look of Track 2 belongs to {held.get('X')}, not to this authorization of {s.run}: there is one look; stop and ask")
    return held


# --- the book of the six runs ------------------------------------------------------------------------------------------------------
# eval_l24/gate/T2/<run>/look3/new_run1.json .. rc5_run3.json: the finished runs; <unit>.running.json: a run that is going; broken/<name>.json: an attempt
# that broke off; book.log: every start and end, only ever added to; .alive_<name>: locked by the job's processes of this run as long as one of them lives
LIVE_KEYS = {"format", "track", "name", "model", "run", "try", "package", "gpu", "gpu_memory_setting", "start", "prelook_sha256", "yes_commit", "look3_pins", "pid", "pid_started"}
DONE_KEYS = LIVE_KEYS - {"pid", "pid_started"} | {"end", "exit_code", "code_as_pinned", "score_file", "score_sha256"}


def folder(run: str) -> Path:
    return g.rec_dir(T2(), run) / "look3"


def unit(u: tuple) -> str:
    return f"{u[0]}_run{u[1]}"


def name_of(model_run: str, k: int, attempt: int) -> str:
    """<run>_look3_run<k>, where run is the candidate's name or reference_t2_rc5; for a run that is made again with _try<n>. Every name is used once."""
    return f"{model_run}_look3_run{k}" + (f"_try{attempt}" if attempt > 1 else "")


def score_file(name: str) -> Path:
    return g.v.DEV_SCORES / f"{name}{g.v.DEV_TAG}.json"


@contextlib.contextmanager
def the_book(run: str):
    """One entry at a time: several GPUs make runs side by side."""
    folder(run).mkdir(parents=True, exist_ok=True)
    with open(folder(run) / ".lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


class Book:
    """What is recorded: done {unit: record}, going {unit: record}, broken [records]."""

    def __init__(self, run: str):
        d = folder(run)

        def read(end):
            return {u: json.loads(f.read_text()) for u in UNITS for f in [d / f"{unit(u)}{end}"] if f.is_file()}
        self.done = read(".json")
        self.going = {u: x for u, x in read(".running.json").items() if u not in self.done}
        self.broken = [json.loads(f.read_text()) for f in sorted(d.glob("broken/*.json"))]

    def every(self) -> list[dict]:
        return [*self.done.values(), *self.going.values(), *self.broken]

    def missing(self) -> list[tuple]:
        return [u for u in UNITS if u not in self.done]


def note(run: str, name: str, what: str, **more) -> None:
    with open(folder(run) / "book.log", "a") as f:
        f.write("\t".join([g.mg.iso(g.now()), name, what, *(f"{k}={x}" for k, x in more.items())]) + "\n")


def choose(b: Book, gpu: int, gpus: set[int]) -> tuple | None:
    """The next run for this GPU, or None (reading 3). A pair belongs to the GPU on which its first run was made, as long as the job has this GPU. A new pair
    begins with the model that has begun fewer runs so far; at first with the new one. No run for a GPU on which one is still going."""
    if any(r["gpu"] == gpu for r in b.going.values()):
        return None
    taken, home = {**b.done, **b.going}, {}
    for (_, k), r in sorted(taken.items(), key=lambda x: x[1]["start"]):
        home.setdefault(k, r["gpu"])
    left = [u for u in UNITS if u not in taken]
    if mine := [u for u in left if home.get(u[1]) == gpu]:
        return mine[0]
    free = [u for u in left if home.get(u[1]) not in gpus]
    if not free:
        return None
    k = free[0][1]
    first = min(MODELS, key=lambda m: sum(u[0] == m for u in taken))
    return next(u for u in ((first, k), *free) if u in free)


# --- the lines of the look in logs/dev_access.log -------------------------------------------------------------------------------------
def access_log():
    """(time or None, caller, text) of every line."""
    if g.v.DEV_ACCESS_LOG.is_file():
        with open(g.v.DEV_ACCESS_LOG, errors="replace") as f:
            for line in f:
                c = line.rstrip("\n").split("\t")
                try:
                    at = g.mg.parse_time(c[0])
                except ValueError:
                    at = None
                yield at, c[1] if len(c) == 3 else "", c[2] if len(c) == 3 else line.rstrip("\n")


def lines_of(names: set[str]) -> dict[str, list[tuple]]:
    """{name of a run: its lines in the access log}."""
    rx, out = re.compile(r"(?<![A-Za-z0-9_])[a-z0-9_]+_look3_run\d+(?:_try\d+)?(?![A-Za-z0-9_])"), collections.defaultdict(list)
    for at, caller, text in access_log():
        if "_look3_run" in text:
            for n in set(rx.findall(text)) & names:
                out[n].append((at, caller, text))
    return out


def marks(lines: list[tuple], what: str) -> list[tuple]:
    """The START or END lines among the lines of a run."""
    return [x for x in lines if x[1] == SH_REL and x[2].startswith(f"MOE-DEV-LOOK-{what} cand=T2 run=")]


def other_looks(names: set[str]) -> list[str]:
    """Lines of this round that belong to a dev look which is neither one of these runs nor the one that Track 3's lock file holds."""
    held, out = set(), []
    for t in g.TRACKS.values():
        if t.no != 2 and g.lock_file(t).exists():
            held.add(json.loads(g.lock_file(t).read_text()).get("X"))
    for at, caller, text in access_log():
        if (at is None or at >= g.ROUND_START) and ("DEV-LOOK" in text or (caller == g.DEV_SCORER and "/runs/" in text)):
            m = re.search(r" run=([^\s@]+)" if "DEV-LOOK" in text else r"/runs/([^\s/@]+)", text)
            if not m or m[1] not in names | held:
                out.append(f"{g.mg.iso(at) if at else '?'} {caller[:60]} {m[1] if m else text[:60]}")
    return out


def write_line(text: str) -> None:
    """A line in the form that the job writes (dev_line in look3.sh)."""
    with open(g.v.DEV_ACCESS_LOG, "a") as f:
        f.write(f"{g.now():%Y-%m-%dT%H:%M:%S}\t{SH_REL}\t{text}\n")


# --- a run ----------------------------------------------------------------------------------------------------------------------------
def scored(name: str) -> str | None:
    """The sha256 of a run's score file if it is there and complete, else None. This looks at the form of the file, never at a number in it."""
    try:
        raw = score_file(name).read_bytes()
        d = json.loads(raw)
    except (OSError, ValueError):
        return None
    ok = isinstance(d, dict) and d.get("run") == name + g.v.DEV_TAG and {"pass1", "pass2", "base_score_0.8T_0.2C"} <= set(d)
    return hashlib.sha256(raw).hexdigest() if ok else None


def settle(run: str, u: tuple, live: dict, rc: int | None, code_as_pinned: bool = True) -> bool:
    """Closes the record of a run: True if it is finished, False if it broke off. rc: the exit code; None: the job ended before the run did. code_as_pinned:
    False if the job saw after the run that eval/ or the pinned code had changed; the decision then refuses."""
    name, got = live["name"], scored(live["name"])
    mine = lines_of({name})[name]
    begun, ended = marks(mine, "START"), marks(mine, "END")
    if got and not begun:
        raise g.Refused(f"{score_file(name)} exists, but {name} never began: stop and ask")
    if begun and not ended:                                                  # every START line gets its END line
        write_line(f"MOE-DEV-LOOK-END cand=T2 run={name} rc={0 if got else 'none'} aggregate_sha256={got or ''} written_later=the_job_ended_before_this_line")
    rec = {**{k: x for k, x in live.items() if k not in ("pid", "pid_started")}, "end": g.mg.iso(g.now()), "exit_code": rc, "code_as_pinned": code_as_pinned}
    d = folder(run)
    if got:
        g.write_once(d / f"{unit(u)}.json", json.dumps({**rec, "score_file": str(score_file(name)), "score_sha256": got}, indent=1) + "\n")
        note(run, name, "finished", record_sha256=g.v.sha256_file(d / f"{unit(u)}.json"))
    else:
        why = "the job ended before this run did" if rc is None else "exit code 0, but no complete score file" if rc == 0 else f"exit code {rc}" + (
            ": it was stopped, by a time limit or by hand" if rc in (124, 130, 137, 143) else "")
        g.write_once(d / "broken" / f"{name}.json", json.dumps({**rec, "why": why + ("" if begun else ". It ended before its START line: no dev access")}, indent=1) + "\n")
        note(run, name, "broke off")
    (d / f"{unit(u)}.running.json").unlink()
    return bool(got)


def still_going(run: str, live: dict) -> bool:
    """Whether the job's process for this run lives, or any process that it started: they all hold the lock on the file .alive_<name>."""
    if live["pid_started"] and g.born(live["pid"]) == live["pid_started"]:
        return True
    f = folder(run) / f".alive_{live['name']}"
    if not f.exists():
        return False
    with open(f) as h:
        try:
            fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
    return False


def settle_the_dead(run: str) -> None:
    """Closes the records of the runs whose job ended before they did."""
    for u, live in Book(run).going.items():
        if not still_going(run, live):
            settle(run, u, live, None)
    for u in Book(run).done:                                                 # a crash between the record and this file's end
        (folder(run) / f"{unit(u)}.running.json").unlink(missing_ok=True)


def cmd_runs(a) -> int:
    with the_book(the_run(a.of)):
        settle_the_dead(a.of)
        print(" ".join(map(unit, Book(a.of).missing())))
    return 0


def the_run(of: str) -> str:
    """The name of a candidate whose look was authorized."""
    if not re.fullmatch(r"l24_t2_[a-z0-9_]+", of) or not (g.rec_dir(T2(), of) / "prelook.json").is_file():
        raise g.Refused(f"the look of {of} was never authorized")
    return of


def cmd_run_start(a) -> int:
    gpus = {int(x) for x in a.gpus.split()} if re.fullmatch(r"\d( \d)*", a.gpus) else set()
    if not gpus or not gpus <= set(GPUS) or a.gpu not in gpus:
        raise g.Refused(f"the runs of the look are made on GPUs {', '.join(map(str, GPUS))}, not on GPU {a.gpu} of '{a.gpus}'")
    if not g.born(a.pid):
        raise g.Refused(f"there is no process {a.pid} that could make this run")
    s = state()
    g.authorized(s.recs)
    with the_book(s.run):
        s.recs = g.records(T2(), s.run)
        pre = stands(s)
        settle_the_dead(s.run)
        b, t0 = Book(s.run), g.now()
        u = choose(b, a.gpu, gpus)
        if u is None:
            return 0
        names = {r["name"] for r in b.every()}
        if t0 > g.FROZEN_BY - LAST_START:
            raise g.Refused(f"it is less than {LAST_START.seconds // 60} minutes before {g.mg.iso(g.FROZEN_BY)}, when the decision is due: no run begins any more")
        if not any(marks(x, "START") for x in lines_of(names).values()) and t0 > BEGIN_BY - MARGIN:
            raise g.Refused(f"the look has not begun, and it is less than {MARGIN.seconds // 60} minutes before {g.mg.iso(BEGIN_BY)} or later: no look may begin any more")
        if x := other_looks(names):
            raise g.Refused(f"logs/dev_access.log names another dev look of this round ({x[0]}): stop and ask")
        x, attempt = s.models[u[0]], 1 + sum((r["model"], r["run"]) == u for r in b.broken)
        name = name_of(x["run"], u[1], attempt)
        if name in names or g.v.dev_traces(name):
            raise g.Refused(f"there is a trace of {name} already, and no record of this look says where it comes from: stop and ask")
        if g.lock_file(T2()).exists():
            the_lock(s, pre)
        elif names:
            raise g.Refused(f"runs of the look are recorded, but its lock file {g.lock_file(T2())} is gone: stop and ask")
        else:
            with contextlib.redirect_stdout(sys.stderr):
                rc = g.main(["--track", "2", "take-look", "--run", s.run])       # the gate's own command: it checks once more and writes the lock file
            if rc != 0:
                raise g.Refused(f"the gate did not give the look (see above and {g.rec_dir(T2(), s.run)}/refused_*): no run was begun; stop and ask")
            the_lock(s, pre)
        live = {"format": FORMAT, "track": 2, "name": name, "model": u[0], "run": u[1], "try": attempt,
                "package": {"dir": x["package"]["dir"], "sha256": x["digest"]}, "gpu": a.gpu, "gpu_memory_setting": MEMORY, "start": g.mg.iso(g.now()), "prelook_sha256": pre["_sha256"],
                "yes_commit": s.yes["commit"], "look3_pins": s.own, "pid": a.pid, "pid_started": g.born(a.pid)}
        tmp = folder(s.run) / f".{unit(u)}.{os.getpid()}"
        tmp.write_text(json.dumps(live, indent=1) + "\n")
        os.replace(tmp, folder(s.run) / f"{unit(u)}.running.json")
        note(s.run, name, "start", gpu=a.gpu, pid=a.pid)
    print(name, x["package"]["dir"])
    return 0


def cmd_run_end(a) -> int:
    """Asks for no pins and no approval, so that the end of a run is never lost because somebody commits in that minute; run-start did, and decide does."""
    run = the_run(a.of)
    with the_book(run):
        got = [(u, x) for u, x in Book(run).going.items() if x["name"] == a.name]
        if len(got) != 1:
            raise g.Refused(f"{a.name} was not begun, or it is closed already")
        ok = settle(run, *got[0], a.rc, not a.code_changed)
    print(f"{a.name} is finished" if ok else f"{a.name} broke off: it is put aside and will be made again as a whole")
    return 0 if ok else 10


# --- the decision ------------------------------------------------------------------------------------------------------------------------
class TooEarly(Exception):
    pass


def windows(s: State, pre: dict, held: dict, b: Book) -> dict:
    """{name: (START line, END line)} of the six runs, after everything about the runs is checked that needs no number: names, packages, GPUs, times, score files,
    lines of the access log, also of the attempts that broke off. Refused if anything does not fit."""
    bad, out, names = [], {}, {r["name"] for r in b.every()}
    lines = lines_of(names)
    tries = collections.Counter((r["model"], r["run"]) for r in b.broken)
    for u, r in b.done.items():
        n, x = r.get("name", unit(u)), s.models[u[0]]
        if set(r) != DONE_KEYS or (r["format"], r["track"], r["model"], r["run"]) != (FORMAT, 2, *u):
            bad.append(f"the record of {unit(u)} is that of something else")
            continue
        if r["try"] != tries[u] + 1 or n != name_of(x["run"], u[1], r["try"]):
            bad.append(f"{n}: not the name of attempt {tries[u] + 1} of this run")
        if r["package"] != {"dir": x["package"]["dir"], "sha256": x["digest"]} or r["gpu"] not in GPUS or r["gpu_memory_setting"] != MEMORY:
            bad.append(f"{n}: it was made with another package, GPU or memory setting")
        if (r["prelook_sha256"], r["yes_commit"], r["look3_pins"]) != (pre["_sha256"], s.yes["commit"], s.own):
            bad.append(f"{n}: the authorization, the user's yes or this tool changed since it began")
        if r["code_as_pinned"] is not True:
            bad.append(f"{n}: eval/ or the pinned scoring code changed while it ran")
        f, st, en = score_file(n), marks(lines[n], "START"), marks(lines[n], "END")
        if r["score_file"] != str(f) or not f.is_file() or g.v.sha256_file(f) != r["score_sha256"]:
            bad.append(f"{n}: its score file is missing or changed")
            continue
        if len(st) != 1 or len(en) != 1:
            bad.append(f"{n}: {len(st)} START and {len(en)} END lines in logs/dev_access.log, not one of each")
            continue
        (ts, _, start), (te, _, end) = out[n] = st[0], en[0]
        if start != f"MOE-DEV-LOOK-START cand=T2 run={n} prelook_sha256={pre['_sha256']}" or not re.match(
                rf"MOE-DEV-LOOK-END cand=T2 run={n} rc=\S+ aggregate_sha256={r['score_sha256']}(?: |$)", end):
            bad.append(f"{n}: its lines do not name this run, this authorization and this score file")
        a, e = g.mg.parse_time(r["start"]), g.mg.parse_time(r["end"])
        if not (g.mg.parse_time(pre["written_at"]) <= g.mg.parse_time(held["at"]) <= ts + CLOCK and a - CLOCK <= ts <= te <= e + CLOCK and ts - CLOCK <= g.v.file_time(f) <= te + CLOCK):
            bad.append(f"{n}: the times of lock file, start, score file and end do not fit")
        if any(c not in (SH_REL, g.DEV_SCORER) or not ts <= at <= te for at, c, _ in lines[n]):
            bad.append(f"{n}: logs/dev_access.log names it outside its run")
    for r in b.broken:
        n, st, en = r["name"], marks(lines[r["name"]], "START"), marks(lines[r["name"]], "END")
        if len(st) > 1 or len(en) != len(st) or scored(n) or any(c not in (SH_REL, g.DEV_SCORER) for _, c, _ in lines[n]):
            bad.append(f"{n} broke off, but it has a complete score file, or its lines do not fit")
    firsts = [x[0][0] for x in ([y for y in marks(z, "START")] for z in lines.values()) if x]
    if firsts and min(firsts) > BEGIN_BY:
        bad.append(f"the first run began at {g.mg.iso(min(firsts))}, after {g.mg.iso(BEGIN_BY)}")
    on = collections.defaultdict(list)
    for r in (*b.done.values(), *b.broken):
        on[r["gpu"]].append((r["start"], r["end"], r["name"]))
    for gpu, x in on.items():
        x.sort()
        bad += [f"{q[2]} began on GPU {gpu} before {p[2]} had ended there" for p, q in zip(x, x[1:]) if g.mg.parse_time(q[0]) < g.mg.parse_time(p[1]) - CLOCK]
    if x := other_looks(names):
        bad.append(f"logs/dev_access.log names another dev look of this round ({x[0]})")
    if bad:
        raise g.Refused("the runs are not those of the rule: " + "; ".join(bad[:4]) + (f" (+{len(bad) - 4} more)" if bad[4:] else "") + ". Stop and ask")
    return out


def mean(each: list[dict]) -> dict:
    """The exact means over the runs of one model."""
    return {k: sum((Fraction(x[k]) for x in each), Fraction(0)) / len(each) for k in PARTS}


def bars_of(new: list[dict], ref: list[dict]) -> dict:
    """Section 1, point 2: T, base and base without counting in the mean at least those of rc5; at most 5 malformed replies in every run of the new model."""
    if len(new) != len(NUMBERS) or len(ref) != len(NUMBERS):
        raise g.Refused(f"{len(new)} and {len(ref)} runs, not {len(NUMBERS)} of each model")
    N, R = mean(new), mean(ref)
    out = {k: {"candidate": N[x], "reference": R[x], "diff": N[x] - R[x], "exactly": {"candidate": str(N[x]), "reference": str(R[x])}, "needs": "in the mean at least the reference",
               "passed": N[x] >= R[x]} for k, x in MEANS}
    each = [x["malformed"] for x in new]
    return {**out, "MALFORMED": {"value": max(each), "each_run": each, "allowed": MALFORMED, "needs": "in every run of the new model", "passed": all(x <= MALFORMED for x in each)}}


def spread(each: list[dict]) -> dict:
    """The standard deviation between the runs of one model (three runs, so divided by 2). Reported only."""
    return {k: statistics.stdev(float(x[k]) for x in each) for k in PARTS}


def side(each: list[dict]) -> dict:
    """A model at the look: its means, under the names that the gate uses for a single run."""
    return {**mean(each), "n": each[0]["n"], "runs": len(each), "malformed": max(x["malformed"] for x in each), "malformed_each_run": [x["malformed"] for x in each],
            "aggregates": {x["aggregate"]: x["aggregate_sha256"] for x in each}}


def other_accesses(seen: dict) -> dict:
    """What else logs/dev_access.log holds since the round began: {who: how many lines}, without this look."""
    out = collections.Counter()
    spans = [(a[0], e[0]) for a, e in seen.values()]
    third = [at for at, _, text in access_log() if at and "DEV-LOOK-" in text and " cand=T3 " in text and at >= g.ROUND_START]
    for at, caller, text in access_log():
        if at is None or at < g.ROUND_START or "_look3_run" in text or (caller == g.DEV_SCORER and any(a <= at <= e for a, e in spans)):
            continue
        out["the look of Track 3" if third and min(third) <= at <= max(third) else caller[:80]] += 1
    return dict(out)


def engine_starts(name: str, package: str) -> int:
    """How many starts of an engine with this package the run's own log shows. Every run is a process of its own, so it can only be one: reported only. Nothing
    but the lines of a start is looked at."""
    f = g.v.LOGS / f"eval_dev_{name}{g.v.DEV_TAG}.log"
    return g.ENGINE_RX.findall(f.read_text(errors="replace")).count(package) if f.is_file() else 0


def decision(s: State) -> dict:
    t, t0, lock = T2(), g.now(), g.lock_file(T2())
    pre = g.authorized(s.recs)
    rec = {"phase": "final", "track": 2, "written_at": t0, "X": s.run, "reference": t.ref_run, "pins": s.pins, "approval": s.approval, "look3_pins": s.own, "approval_of_three_runs": s.yes,
           "prelook_sha256": pre["_sha256"], "candidate_file_sha256": s.sha, "candidate": s.c, "package": pre["package"], "reference_package": {"dir": s.models["rc5"]["package"]["dir"], "sha256": s.models["rc5"]["digest"]},
           "lock_file_made": lock.exists()}
    settle_the_dead(s.run)
    b = Book(s.run)
    rec["look_begun"] = any(marks(x, "START") for x in lines_of({r["name"] for r in b.every()}).values())
    if t0 > BEGIN_BY and not rec["look_begun"]:
        return {**rec, "status": "ABANDONED", "why": f"no dev look by {g.mg.iso(BEGIN_BY)}: {t.ref} stays"}
    if t0 > g.FROZEN_BY:
        return {**rec, "status": "ABANDONED", "why": f"not decided by {g.mg.iso(g.FROZEN_BY)}: {t.ref} stays"}              # no number is read
    if left := b.missing():
        raise TooEarly(f"{len(left)} of the {len(UNITS)} runs are not finished ({', '.join(map(unit, left))}): no number before all of them are")
    pre = stands(s)
    held = the_lock(s, pre)
    seen = windows(s, pre, held, b)
    old = g.reference_on_dev(t, s.pins)
    each = {m: [g.look_numbers(r["name"], r["package"]["dir"], score_file(r["name"])) for k in NUMBERS for r in [b.done[m, k]]] for m in MODELS}
    if wrong := [r["name"] for m in MODELS for k, x in zip(NUMBERS, each[m]) for r in [b.done[m, k]] if x["aggregate_sha256"] != r["score_sha256"]]:
        raise g.Refused(f"the score file of {wrong[0]} changed while it was read: stop and ask")
    bars = bars_of(each["new"], each["rc5"])
    runs = [{"name": r["name"], "model": m, "run": k, "try": r["try"], "gpu": r["gpu"], "start": seen[r["name"]][0][::2], "end": seen[r["name"]][1][::2],
             "minutes": round((seen[r["name"]][1][0] - seen[r["name"]][0][0]).total_seconds() / 60, 1), "exit_code": r["exit_code"], "package": r["package"],
             "engine_starts_in_its_log": engine_starts(r["name"], r["package"]["dir"]), "numbers": x}
            for m in MODELS for k, x in zip(NUMBERS, each[m]) for r in [b.done[m, k]]]
    runs.sort(key=lambda r: (r["start"][0], r["name"]))
    ok = all(x["passed"] for x in bars.values())
    rec.update(written_at=g.now(), bars=bars, dev={"candidate": side(each["new"]), t.ref: side(each["rc5"])}, spread_between_runs={"candidate": spread(each["new"]), t.ref: spread(each["rc5"])},
               single_run_of_2026_12_16={t.ref: old},
               look={"start": runs[0]["start"], "end": max((r["end"] for r in runs), key=lambda x: x[0]), "lock": held, "snapshot": g.v.DEV_TAG[1:], "runs": runs,
                     "broke_off_and_made_again": [{k: r[k] for k in ("name", "model", "run", "try", "gpu", "start", "end", "exit_code", "why")} for r in b.broken]},
               other_dev_accesses_of_this_round=other_accesses(seen), status="PASSED" if ok else "NOT_PASSED",
               why=f"every bar passed in the mean of three runs: {s.run} replaces {t.ref} if it is frozen and checked by {g.mg.iso(g.FROZEN_BY)} and uploaded, with the user's yes, by {g.mg.iso(g.UPLOAD_BY)}"
               if ok else f"failed at the dev look: {', '.join(k for k, x in bars.items() if not x['passed'])}; {t.ref} stays, and there is no second look")
    if rec["written_at"] > g.FROZEN_BY:
        raise g.Refused(f"it is after {g.mg.iso(g.FROZEN_BY)}: ask again, the look is then recorded as ABANDONED")
    return rec


LABELS = {"T": "T (Pass 1, share right)", "BASE": "base (0.8 T + 0.2 C)", "BASE_WITHOUT_COUNTING": "base without counting questions"}


def final_text(rec: dict) -> str:
    t, yes = T2(), rec["approval_of_three_runs"]
    L = g.head_text(t, rec)[:-1] + [f"Three runs of both models at the look, approved by the user at {yes['at']}: \"{yes['words']}\" (commit {yes['commit'][:12]})", ""]
    if "bars" in rec:
        k, dev, sd, old = rec["look"], rec["dev"], rec["spread_between_runs"], rec["single_run_of_2026_12_16"][t.ref]
        L += [f"The one dev look: three runs of the new model and three of {t.ref}, {g.mg.iso(k['start'][0])} to {g.mg.iso(k['end'][0])}", f"  {'means of three runs':34} {'new':>8} {t.ref:>8} {'diff':>9}"]
        L += [f"  {LABELS[b]:34} {float(x['candidate']):8.5f} {float(x['reference']):8.5f} {float(x['diff']):+9.5f}  needs at least {t.ref}'s mean: {'ok' if x['passed'] else 'FAILED'}" for b, x in rec["bars"].items() if b in LABELS]
        m = rec["bars"]["MALFORMED"]
        L += [f"  replies that do not parse, in the three runs of the new model: {', '.join(map(str, m['each_run']))} (at most {m['allowed']} in each): {'ok' if m['passed'] else 'FAILED'}",
              f"  parts: C {float(dev['candidate']['C']):.5f} against {float(dev[t.ref]['C']):.5f}; Pass 1 without counting {float(dev['candidate']['T_nc']):.5f} against {float(dev[t.ref]['T_nc']):.5f}",
              "", "Every single run (decides nothing by itself)", f"  {'':10} {'GPU':>3} {'begin':>8} {'min':>5} {'T':>7} {'base':>7} {'no count.':>9} {'C':>7}  not parsed"]
        for r in k["runs"]:
            n = r["numbers"]
            L.append(f"  {r['model'] + ' run ' + str(r['run']):10} {r['gpu']:>3} {r['start'][0]:%H:%M:%S} {r['minutes']:5.1f} {float(n['T']):7.4f} {float(n['base']):7.4f} {float(n['base_nc']):9.4f} {float(n['C']):7.4f}  {n['malformed']}"
                     + (f"  (attempt {r['try']})" if r["try"] > 1 else ""))
        L += [f"  standard deviation between the runs: T {sd['candidate']['T']:.4f} and {sd[t.ref]['T']:.4f} ({t.ref}), base {sd['candidate']['base']:.4f} and {sd[t.ref]['base']:.4f}, "
              f"without counting {sd['candidate']['base_nc']:.4f} and {sd[t.ref]['base_nc']:.4f}",
              f"  {t.ref}'s single run of 2026-12-16 (reported, no longer decides): T {float(old['T']):.4f}, base {float(old['base']):.4f}, without counting {float(old['base_nc']):.4f}, C {float(old['C']):.4f}, not parsed {old['malformed']}",
              "  starts of the engine that the log of each run shows: " + ", ".join(str(r["engine_starts_in_its_log"]) for r in k["runs"]) + " (one is right)",
              "  runs that broke off and were made again as a whole: " + ("; ".join(f"{r['name']} ({r['why']})" for r in k["broke_off_and_made_again"]) or "none"),
              "  other entries in logs/dev_access.log since the round began: " + (", ".join(f"{w} {x}" for w, x in rec["other_dev_accesses_of_this_round"].items()) or "none")]
    L += ["", f"Next: freeze and check the package by {g.mg.iso(g.FROZEN_BY)}; ask the user for the upload, by {g.mg.iso(g.UPLOAD_BY)}." if rec["status"] == "PASSED"
          else f"Next: nothing. {t.ref} stays the model of Track 2. No second look."]
    return "\n".join(L) + "\n"


def look3_id() -> dict:
    return {k: g.v.sha256_file(REPO / rel) for k, rel in (("look3.py", PY_REL), ("look3.sh", SH_REL), ("LOOK3_PINS.txt", PINS_REL))}


def cmd_decide(a) -> int:
    with g.mg.GateLock():
        s = state()
        if "final" in s.recs:
            raise g.Refused(f"{s.run} is decided already ({g.rec_dir(T2(), s.run)}/final.json): it is decided once")
        g.authorized(s.recs)
        with the_book(s.run):
            rec = decision(s)
            d, text, rules = g.rec_dir(T2(), s.run), final_text(rec), g.rule_text(rec["approval"]["commit"])
            rule = sections(addendum(s.yes["commit"]))
            rec |= {"gate": g.gate_id(), "look3": look3_id(), "rules": {"doc": g.RULES_DOC, "commit": rec["approval"]["commit"], "sha256": text_sha(rules), "text": rules},
                    "rule_of_three_runs": {"doc": ADDENDUM, "commit": s.yes["commit"], "sha256": text_sha(rule), "text": rule}, "reading": g.READING, "reading_of_three_runs": READING}
            (d / "final.txt").unlink(missing_ok=True)                        # left by a crash before the .json, which is the decision
            g.write_once(d / "final.txt", text)
            g.write_once(d / "final.json", json.dumps(g.plain(rec), indent=1) + "\n")
    print(f"TRACK 2 look: {rec['status']} (record: {d}/final.json, summary: final.txt)")
    return 0 if rec["status"] == "PASSED" else 10


# --- what is there and what is missing -----------------------------------------------------------------------------------------------------
def missing_for_the_look() -> tuple[list[str], str, str]:
    """(every reason why the look may not begin or go on, but for the time; what the look is about; what is over). Nothing is written, no number is read."""
    t, p, about, late = T2(), own_pins()[1], "", ""

    def ask(f, *a):
        try:
            return f(*a)
        except g.Refused as e:
            p.append(str(e))
    yes = ask(approval)
    pins, q = g.check_pins("decide", t)
    p += [x + f". Bring them here: git -C {REPO} merge --no-edit {g.GATE_REF}" if x.startswith(f"{g.PINS_REL} differs") else x for x in q]
    if pins and pins.get("RULES_COMMIT", g.TO_FILL) != g.TO_FILL:
        ask(g.approval, pins["RULES_COMMIT"], pins["RULES_TEXT_SHA256"], t)
    if not p:
        s = ask(state)
        if s:
            pre = s.recs.get("prelook", {}).get("status", "not asked yet")
            about = f"{s.run} against {t.ref}; the user's yes of {yes['at']}; the gate's prelook: {pre}"
            ask(right_packages, s)
            if "final" in s.recs:
                p.append(f"{s.run} is decided already")
            elif pre not in ("LOOK_AUTHORIZED", "not asked yet"):
                p.append(f"the gate's prelook says {pre}: {t.ref} stays")
            elif pre == "LOOK_AUTHORIZED":
                ask(g.standing, t, s.pins, s.c, s.sha, s.recs)
            names = {r["name"] for r in Book(s.run).every()} if folder(s.run).is_dir() else set()
            if not any(marks(x, "START") for x in lines_of(names).values()) and g.now() > BEGIN_BY - MARGIN:
                late = f"the look has not begun, and it had to by {g.mg.iso(BEGIN_BY)}"
            elif g.now() > g.FROZEN_BY:
                late = f"the look is not decided, and it had to be by {g.mg.iso(g.FROZEN_BY)}"
            if g.lock_file(t).exists() and "prelook" in s.recs:
                ask(the_lock, s, s.recs["prelook"])
            if x := other_looks(names):
                p.append(f"logs/dev_access.log names another dev look of this round ({x[0]})")
    return p, about, late


def cmd_check(a) -> int:
    p, about, late = missing_for_the_look()
    for x in p + [late] * bool(late):
        print(f"  - {x}")
    print(f"LOOK3 {f'NOT READY: {len(p)} open point(s)' if p else 'TOO LATE: rc5 stays' if late else 'OK: ' + about}")
    return 2 if p else 4 if late else 0


def cmd_status(a) -> int:
    t = T2()
    print(f"the one look of Track 2: {'taken or begun' if g.lock_file(t).exists() else 'not begun'}")
    for d in sorted(g.rec_dir(t, "x").parent.glob("*/look3")):
        b, r = Book(d.parent.name), g.records(t, d.parent.name)
        print(f"{d.parent.name}: finished {', '.join(map(unit, b.done)) or 'none'}; going {', '.join(x['name'] for x in b.going.values()) or 'none'}; broke off {', '.join(x['name'] for x in b.broken) or 'none'}; "
              f"decision {r['final']['status'] if 'final' in r else 'none'}")
    return 0


def cmd_print_pins(a) -> int:
    f = REPO / PINS_REL
    old = g.v.parse_pins(f.read_text())[0] if f.is_file() else {}
    known = {**FIXED, "LOOK3_PY_SHA256": g.v.sha256_file(REPO / PY_REL), "LOOK3_SH_SHA256": g.v.sha256_file(REPO / SH_REL)}
    for k in PIN_KEYS:
        print(f"{k}={known.get(k, old.get(k, g.TO_FILL))}")
    print("# INDEPENDENT_CHECK, by somebody who did not write these files: PASS; <who and when>; " + " ".join(f"{k}={known[k]}" for k in CHECKED), file=sys.stderr)
    return 0


def cmd_approval_form(a) -> int:
    print(STATUS.format("<YYYY-MM-DD> at <HH:MM:SS>"))
    print('- LOOK3: {"approved": true, "at": "<ISO time with zone, e.g. 2026-12-25T21:00:00+01:00>", "words": "<the user\'s own words>"}')
    print("# forms only, for docs/addendum_track2_look_three_runs_2026-12-25.md on registry-v1: the one status line (words may follow it on the line) and the one line in '## Approval'. Only the user can approve", file=sys.stderr)
    return 0


COMMANDS = {"check": cmd_check, "runs": cmd_runs, "run-start": cmd_run_start, "run-end": cmd_run_end, "decide": cmd_decide, "status": cmd_status, "print-pins": cmd_print_pins, "approval-form": cmd_approval_form}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Track 2's look with three runs of each model (see the text at the top of the file)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in COMMANDS:
        p = sub.add_parser(n)
        for k, kind in {"runs": (("of", str),), "run-start": (("gpu", int), ("gpus", str), ("pid", int)), "run-end": (("of", str), ("name", str), ("rc", int))}.get(n, ()):
            p.add_argument(f"--{k}", type=kind, required=True)
        if n == "run-end":
            p.add_argument("--code-changed", action="store_true")
    a = ap.parse_args(argv)
    os.umask(0o077)
    os.chdir(REPO)                       # eval.* and data_engine.* are imported from this checkout
    g.use(T2())
    try:
        return COMMANDS[a.cmd](a)
    except TooEarly as e:
        print(f"LOOK3 {a.cmd}: asked too early: {e}", file=sys.stderr)
        return 3
    except g.Refused as e:
        print(f"LOOK3 {a.cmd}: REFUSED: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 -- an error outside the checks: nothing is decided. Its text is not printed, it could hold a number
        at = traceback.extract_tb(e.__traceback__)[-1]
        print(f"LOOK3 {a.cmd}: ERROR {type(e).__name__} in {Path(at.filename).name}, line {at.lineno} ({at.name}): nothing is decided; stop and ask", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
