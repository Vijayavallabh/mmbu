"""Tests of look3.sh, the job of Track 2's look with three runs of each model, on fakes only: no model, no GPU, no dev file. The tree is that of the gate's own
job tests (test_score_l24.Job): copies of score_l24.sh and of the pinned score_moe.sh with all places in the test's folder, stubs for uv, nvidia-smi and sleep. The
scorer dev_score is a stub that writes a made-up score file. The books are kept by the real look3.py; only its pins, approvals and the gate's records are made up
(they are tested in test_look3.py).

  uv run --project /home/prachh/v/mmbu-moe --no-sync python -m pytest -q -p no:cacheprovider tools/l24/test_look3_job.py   (environment as in test_look3.py)
"""
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pytest
from test_l24 import RUN, put, score_file, sha
from test_score_l24 import REAL_MAIN, REAL_MOE, REAL_W, UV, Job

HERE = Path(__file__).resolve().parent
NEW, RC5, SNAP = RUN[2], "reference_t2_rc5", "cf3445ebef3544cb974ee48926554502da9efa38"
FOUR = ["dev:infer", "dev:judge", "dev:judge-meta", "dev:score"]
SIX = [f"{m}_look3_run{k}" for k in (1, 2, 3) for m in (NEW, RC5)]
LOCKS = {"0": "eval_moe/locks/gpu0.lock", **{x: f"scratch/larger_models/locks/gpu{x}.lock" for x in "127"}}

REAL_LOOK3 = r'''import dataclasses, datetime as dt, importlib.util, json, os, sys
sys.dont_write_bytecode = True
from pathlib import Path
spec = importlib.util.spec_from_file_location("look3", "@HERE@/look3.py")
look = sys.modules["look3"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(look)
W, g = Path("@W@"), look.g
v, now, h = g.v, dt.datetime.now(look.CET), dt.timedelta(hours=1)
v.LOGS, v.DEV_SCORES, v.DEV_ACCESS_LOG, g.ROOT = W / "logs", W / "logs/dev_scores", W / "logs/dev_access.log", W / "eval_l24"
t = g.TRACKS[2] = dataclasses.replace(g.TRACKS[2], ref_package=W / "refpkg2")
RUN = json.loads((W / "scratch/lift24/gate/T2.json").read_text())["run"]
look.BEGIN_BY, g.FROZEN_BY = (now - h, now + 9 * h) if (W / "too_late").exists() else (now + h, now + 9 * h)
YES = {"approved": True, "at": "2026-12-25T21:00:00+01:00", "words": "made up", "commit": "e" * 40, "committed_at": "2026-12-25T21:01:00+01:00", "text_last_changed_at": "2026-12-25T20:23:07+01:00"}


def pack(d):
    return {"dir": str(W / d), "files": g.file_hashes(W / d)}


def state():
    if (W / "not_ready").exists():
        raise g.Refused("made up: a pin is missing")
    c = {"run": RUN, "what": "made up", "choice": "made up", "start": [{"name": "rc5"}], "data": [{"file": "/x/v0/full.jsonl"}], "vocab_check": None, "package": PACK["pkg2"]}
    m = {"new": {"run": RUN, "package": PACK["pkg2"], "digest": "1" * 64}, "rc5": {"run": g.reference_name(t), "package": PACK["refpkg2"], "digest": "2" * 64}}
    return look.State({"made": "up"}, YES, {}, {"at": "x", "words": "x", "commit": "0" * 40}, c, "0" * 64, g.records(t, RUN), m)


def take(a, t):
    if g.lock_file(t).exists():
        raise g.Refused("there is one look per track")
    g.write_once(g.lock_file(t), json.dumps({"track": 2, "X": a.run, "at": g.mg.iso(g.now()), "prelook_sha256": g.records(t, RUN)["prelook"]["_sha256"], "package": str(W / "pkg2")}))
    return 0


f = W / "hashes.json"                                                        # the packages as the records know them
if not f.exists():
    f.write_text(json.dumps({d: pack(d) for d in ("pkg2", "refpkg2")}))
PACK = json.loads(f.read_text())
look.state, look.addendum, g.rule_text, g.COMMANDS["take-look"] = state, lambda rev: g.mg.git_show(look.TEXT_COMMIT, look.ADDENDUM).decode(), lambda rev: "made up", take
look.missing_for_the_look = lambda: (["made up: a pin is missing"], "", "") if (W / "not_ready").exists() else ([], "made up", "made up" if (W / "too_late").exists() else "")
g.standing = lambda t, pins, c, sha, recs: g.authorized(recs)
g.reference_on_dev = lambda t, pins: {"base": 0.4696, "T": 0.3939, "T_nc": 0.3776, "C": 0.7723, "base_nc": 0.4566, "malformed": 1}
if sys.argv[1] == "decide" and (W / "too_early_is_fatal").exists():
    g.look_numbers = lambda *a: 1 / 0
sys.exit(look.main(sys.argv[1:]))
'''
# the scorer: what a run of dev_score leaves in our folders, and its line in the access log
STUB = r'''case "$a" in *tools/l24/look3.py*)
  while [ $# -gt 0 ]; do case $1 in */look3.py) shift; break ;; esac; shift; done
  echo "look3:$1 $*" >> $W/calls
  if [ "$mode" = "crash look3:$1" ]; then rm $W/mode; pkill -9 -s "$(ps -o sid= $$ | tr -d ' ')"; fi
  if [ "$mode" = "crash after look3:$1" ]; then rm $W/mode; @PY@ $W/real_look3.py "$@" > /dev/null 2>&1; pkill -9 -s "$(ps -o sid= $$ | tr -d ' ')"; fi
  exec @PY@ $W/real_look3.py "$@" ;;
esac
'''
SCORER = r'''  dev:*) r=$(arg run); G=$CUDA_VISIBLE_DEVICES
    printf '%s\t%s\t%s\n' "$(date +%Y-%m-%dT%H:%M:%S)" eval/harness_replica/sanity/dev_score.py "/q/runs/$r@cf3445ebef35/pass1.jsonl" >> $W/logs/dev_access.log
    if [ -n "$G" ]; then
      mkdir $W/busy$G 2>/dev/null || echo "two at once on $G" >> $W/overlap
      trap 'rmdir $W/busy$G' EXIT; trap 'exit 143' TERM
      case $G in 0) k=eval_moe/locks/gpu0.lock ;; *) k=scratch/larger_models/locks/gpu$G.lock ;; esac
      flock -n $W/$k true && echo "GPU $G is not locked" >> $W/unlocked
    fi
    if [ -e $W/orphan ]; then rm $W/orphan; ( trap '' TERM; exec /bin/sleep 300 ) & echo $! > $W/orphan_pid; exit 137; fi              # the engine is killed, its worker lives on
    if [ $name = dev:infer ]; then arg model > $W/model_of_$r; [ ! -e $W/slow ] || { /bin/sleep $(cat $W/slow) & wait $!; }; fi
    [ ! -e $W/change_code ] || mv $W/change_code $W/frozen
    [ $name != dev:score ] || { echo DEVNUMBER 0.4711; @PY@ $W/fake_score.py $r "$(cat $W/model_of_$r)"; } ;;
esac
'''


class Look3Job(Job):
    def __init__(self, w):
        super().__init__(w)
        text = (HERE / "look3.sh").read_text()
        gate_sha = re.search(r"(?m)^LOOK3_GATE_JOB_SHA=([0-9a-f]{64})$", text).group(1)
        assert gate_sha == sha(HERE / "score_l24.sh")
        text = re.sub(REAL_MAIN + r"(?![\w-])", str(w / "main"), text.replace(REAL_MOE, str(w / "moe")).replace(REAL_W, str(w)))
        self.look3 = put(w / "l24/tools/l24/look3.sh", text.replace(gate_sha, sha(self.job)))
        for n in ("pkg2", "refpkg2"):                                         # a package has weights
            put(w / n / "model.safetensors", n)
        put(w / "real_look3.py", REAL_LOOK3.replace("@HERE@", str(HERE)).replace("@W@", str(w)))
        put(w / "fake_score.py", "import json, sys\nsys.path.insert(0, %r)\nfrom pathlib import Path\nd = json.loads(Path(%r).read_text())\nr, m = sys.argv[1:]\nx = json.loads(Path(%r).read_text()) if Path(%r).exists() else {}\n"
            "d.update(run=r + '@cf3445ebef35', model=m, **x.get(r, {}))\nPath(%r, r + '@cf3445ebef35.json').write_text(json.dumps(d))\n"
            % (str(HERE), str(put(w / "score_template.json", score_file(2))), str(w / "numbers.json"), str(w / "numbers.json"), str(w / "logs/dev_scores")))
        old = UV.index("  dev:score)")
        uv = UV[:old] + SCORER + UV[UV.index("esac\nexit 0", old) + len("esac\n"):]
        uv = uv.replace("name=other\n", STUB + "name=other\n", 1).replace('\\"plan\\": {', '\\"written_at\\": \\"$(date -Is)\\", \\"package\\": {\\"layers\\": 32, \\"vocab_rows\\": 1, \\"active\\": 1, \\"total\\": 1, '
                                                                         '\\"origin\\": {\\"steps\\": [], \\"data_and_logs_checked\\": true}}, \\"plan\\": {', 1)
        assert "written_at" in uv and STUB in uv
        put(w / "bin/uv", uv.replace("@W@", str(w)).replace("@PY@", sys.executable)).chmod(0o755)
        self.dir = w / f"eval_l24/gate/T2/{NEW}"

    def go(self, *a, gpus="0", left="20000", wait=True, **env):
        e = self.env(GPUS=gpus, DEADLINE=f"@{int(time.time()) + int(left)}", **env)
        k = dict(args=["bash", str(self.look3), *(a or ("go",))], text=True, env=e, start_new_session=True)
        return subprocess.run(**k, capture_output=True, timeout=400) if wait else subprocess.Popen(**k, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def dev(self):
        """[(command, run, GPU, the whole call)] of the scorer."""
        f = self.w / "calls"
        out = []
        for x in f.read_text().splitlines() if f.exists() else []:
            if x.startswith("dev:"):
                out.append((x.split()[0], re.search(r"--run (\S+)", x).group(1), re.search(r"gpu=(\d?)", x).group(1), x))
        return out

    def said(self):
        f = self.w / "logs/look3_T2.log"
        return f.read_text() if f.exists() else ""

    def lines(self, what):
        return re.findall(rf"\ttools/l24/look3\.sh\tMOE-DEV-LOOK-{what} cand=T2 run=(\S+) ", (self.w / "logs/dev_access.log").read_text())

    def final(self):
        f = self.dir / "final.json"
        return json.loads(f.read_text()) if f.is_file() else None

    def records(self):
        return {f.stem: json.loads(f.read_text()) for f in (self.dir / "look3").glob("*_run?.json")}

    def clean(self):
        """No two runs at once on a GPU, every model step under the GPU's lock, no printed number in any log."""
        logs = "".join(f.read_text(errors="replace") for f in (self.w / "logs").glob("*.log"))
        return not (self.w / "overlap").exists() and not (self.w / "unlocked").exists() and "DEVNUMBER" not in logs and "0.4711" not in logs and not re.search(r"0\.\d{3}", re.sub(r"[0-9a-f]{30,}|/\S+|\d\d:\S+", "", logs))


@pytest.fixture
def job(tmp_path):
    return Look3Job(tmp_path)


def complete(job, again=0):
    """Six finished runs, every one of the four commands once for each, and the decision."""
    r = job.records()
    assert sorted(r) == sorted(f"{m}_run{k}" for m in ("new", "rc5") for k in (1, 2, 3)), job.said()
    assert job.final()["status"] == "PASSED" and job.clean() and len(list((job.dir / "look3/broken").glob("*.json"))) == again
    names = [x["name"] for x in r.values()]
    by = Counter((run, what) for what, run, _, _ in job.dev() if run in names)
    assert by == Counter({(n, x): 1 for n in names for x in FOUR})
    assert sorted(job.lines("START")) == sorted(job.lines("END")) and set(names) <= set(job.lines("START")) and len(set(job.lines("START"))) == len(job.lines("START"))
    assert all(len({x for w, run, x, _ in job.dev() if run == n and x}) == 1 for n in names)              # one GPU for the three model steps of a run
    return r


# --- the whole look -----------------------------------------------------------------------------------------------------------------------------
def test_the_whole_look_on_one_gpu(job):
    r = job.go()
    assert r.returncode == 0, job.said() + r.stdout
    complete(job)
    calls = job.dev()
    assert [(w, n) for w, n, _, _ in calls] == [(w, n) for n in SIX for w in FOUR]                       # new 1, rc5 1, new 2, ... each as a whole
    for w, n, gpu, x in calls:
        pkg = job.w / ("pkg2" if n.startswith(NEW) else "refpkg2")
        assert f"--project envs/train --no-sync python -m eval.harness_replica.sanity.dev_score --snapshot {SNAP} {w[4:]} " in x and gpu == ("" if w == "dev:score" else "0")
        assert (f" infer --model {pkg} --run {n} --gpu-mem 0.85" in x) if w == "dev:infer" else (f" --run {n}" + (f" --model {job.w}/judge_model" if w != "dev:score" else "") in x)
    assert job.lines("START") == job.lines("END") == SIX
    psha = sha(job.dir / "prelook.json")
    log = (job.w / "logs/dev_access.log").read_text()
    assert log.count(f" prelook_sha256={psha}\n") == 6 and all(f"run={n} rc=0 aggregate_sha256={sha(job.w / f'logs/dev_scores/{n}@cf3445ebef35.json')}\n" in log for n in SIX)
    text = job.said()
    assert f"Track 2 DECIDED for {NEW}: PASSED" in text and text.rstrip().endswith("end") and "all six runs are finished" in text and r.stdout == ""
    g_ = [x.split()[0] for x in (job.w / "calls").read_text().splitlines() if x.startswith(("gate:", "look3:"))]
    assert g_[:4] == ["gate:check-pins_--for_decide", "look3:check", "gate:decide_--phase_prelook", "look3:runs"] and g_[-1] == "look3:decide" and Counter(g_)["look3:run-start"] == 7 and Counter(g_)["look3:run-end"] == 6
    n = len(calls)
    assert job.go().returncode == 0 and len(job.dev()) == n and "is decided already: PASSED. Nothing runs" in job.said()                     # a second start after the decision
    assert not any(x.startswith("eval_dev") and "DEVNUMBER" in (job.w / "logs" / x).read_text() for x in os.listdir(job.w / "logs"))


@pytest.mark.parametrize("gpus", ["0 1", "0 1 2", "7 2 1 0"])
def test_several_gpus_side_by_side(job, gpus):
    put(job.w / "slow", "0.4")
    r = job.go(gpus=gpus)
    assert r.returncode == 0, job.said() + r.stdout
    rec = complete(job)
    on = {k: x["gpu"] for k, x in rec.items()}
    assert all(on[f"new_run{k}"] == on[f"rc5_run{k}"] for k in (1, 2, 3)) and len(set(on.values())) == min(3, len(gpus.split()))
    first = sorted(rec.values(), key=lambda x: job.lines("START").index(x["name"]))[:2]
    assert {x["model"] for x in first} == {"new", "rc5"}                       # side by side
    assert len(list(job.dir.glob("../LOOK"))) == 1


def test_no_run_without_the_gates_authorization(job):
    put(job.w / "pre", "NOT_PASSED")
    assert job.go().returncode == 0 and job.dev() == [] and f"Track 2 DECIDED for {NEW}: NOT_PASSED" in job.said()
    assert not (job.dir / "../LOOK").exists() and job.lines("START") == [] and "look3:run-start" not in (job.w / "calls").read_text()
    r = job.go()
    assert r.returncode == 0 and "decided already, before the look" in r.stdout and job.dev() == []


def test_a_look_that_does_not_pass(job):
    put(job.w / "numbers.json", {f"{NEW}_look3_run2": {"base_score_0.8T_0.2C": 0.4695}})
    r = job.go()
    assert r.returncode == 0 and job.final()["status"] == "NOT_PASSED" and f"Track 2 DECIDED for {NEW}: NOT_PASSED" in job.said() and job.clean()
    assert [k for k, x in job.final()["bars"].items() if not x["passed"]] == ["BASE"] and "BASE" not in job.said()          # the log says no more than the status


def test_nothing_runs_when_something_is_missing(job):
    put(job.w / "not_ready", "")
    r = job.go()
    assert r.returncode == 2 and "REFUSED: look3.py check says that something is missing" in r.stdout and job.dev() == [] and not (job.dir / "prelook.json").exists()
    r = job.go("check")
    assert r.returncode == 2 and "made up: a pin is missing" in r.stdout and "NOT READY" in r.stdout
    (job.w / "not_ready").unlink()
    assert job.go("check").returncode == 0 and job.dev() == [] and not (job.dir / "prelook.json").exists()
    for mode in ("fail gate:check-pins_--for_decide", "fail gate:decide_--phase_prelook"):
        put(job.w / "mode", mode)
        assert job.go().returncode != 0 and job.dev() == []


def test_a_prelook_that_was_made_before_is_used(job):
    put(job.dir / "prelook.json", {"status": "LOOK_AUTHORIZED", "X": NEW, "plan": {"k4_latest": "2099-01-01T00:00:00+01:00"}, "written_at": "2026-12-25T21:00:00+01:00",
                                   "package": {"layers": 32, "vocab_rows": 1, "active": 1, "total": 1, "origin": {"steps": [], "data_and_logs_checked": True}}})
    assert job.go(gpus="0 1 2").returncode == 0, job.said()
    complete(job)
    assert "decide_--phase_prelook" not in (job.w / "calls").read_text()


def test_after_the_gates_job_took_its_single_look_nothing_runs(job):
    assert job.run("decide", no=2).returncode == 0 and [w for w, _, _, _ in job.dev()] == FOUR                   # score_l24.sh decide, the look by the old rule
    (job.dir / "final.json").unlink()                                          # even if its decision were missing
    assert job.go(gpus="0 1").returncode == 1 and len(job.dev()) == 4 and job.lines("START") == [] and job.final() is None
    assert "the look of Track 2 belongs to" in job.said() or "names another dev look of this round" in job.said()


def test_the_gates_job_takes_no_look_after_this_one(job):
    put(job.w / "mode", "crash dev:judge")
    job.go()
    n = len(job.dev())
    assert (job.dir / "../LOOK").exists() and job.run("decide", no=2).returncode == 1 and len(job.dev()) == n             # the lock file stops it


# --- runs that break off, crashes, restarts ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("what", FOUR)
def test_a_run_that_breaks_off_is_made_again_as_a_whole(job, what):
    put(job.w / "mode", f"fail1 {what}")
    r = job.go()
    assert r.returncode == 0, job.said()
    rec = complete(job, again=1)
    assert rec["new_run1"]["name"] == f"{NEW}_look3_run1_try2" and [w for w, n, _, _ in job.dev() if n == f"{NEW}_look3_run1"] == FOUR[:FOUR.index(what) + 1]
    b = json.loads(next((job.dir / "look3/broken").glob("*.json")).read_text())
    assert (b["name"], b["exit_code"], b["why"]) == (f"{NEW}_look3_run1", 5, "exit code 5") and f"{NEW}_look3_run1 broke off (exit 5)" in job.said()
    assert re.search(rf"END cand=T2 run={NEW}_look3_run1 rc=5 aggregate_sha256=\n", (job.w / "logs/dev_access.log").read_text())


@pytest.mark.parametrize("mode", ["crash dev:infer", "crash dev:score", "crash look3:run-start", "crash after look3:run-start", "crash look3:run-end", "crash after look3:run-end", "crash look3:decide", "crash after look3:decide"])
@pytest.mark.parametrize("gpus", ["0", "0 1 2"])
def test_a_restart_goes_on_where_the_job_stopped(job, mode, gpus):
    put(job.w / "mode", mode)
    assert job.go(gpus=gpus).returncode != 0
    for x in "0127":
        shutil.rmtree(job.w / f"busy{x}", ignore_errors=True)
    before = {f: f.read_bytes() for f in (job.dir / "look3").glob("*_run?.json")}
    lock = (job.dir / "../LOOK").read_bytes() if (job.dir / "../LOOK").exists() else None
    r = job.go(gpus=gpus)
    assert r.returncode == 0, job.said() + r.stdout
    broken = len(list((job.dir / "look3/broken").glob("*.json")))
    assert broken <= len(gpus.split()) and (broken > 0) == ("dev:" in mode or mode == "crash after look3:run-start" or (len(gpus) > 1 and broken > 0))
    complete(job, again=broken)
    assert {f: f.read_bytes() for f in before} == before and lock in (None, (job.dir / "../LOOK").read_bytes())             # what was finished stays as it was


def test_runs_that_break_off_again_and_again_stop_the_job(job):
    put(job.w / "mode", "fail dev:infer")
    r = job.go()
    assert r.returncode == 1 and len(job.dev()) == 4 and job.final() is None                             # two in a row, in two rounds
    assert "two runs in a row broke off, it makes no more" in job.said() and "stopped: runs are missing, nothing is decided" in job.said() and "not finished: new_run1 rc5_run1" in job.said()
    (job.w / "mode").unlink()
    assert job.go().returncode == 0
    assert complete(job, again=4)["new_run1"]["name"] == f"{NEW}_look3_run1_try5"


@pytest.mark.parametrize("sig", [signal.SIGKILL, signal.SIGTERM])
def test_a_stopped_job_finishes_the_runs_that_are_going(job, sig):
    put(job.w / "slow", "2")
    p = job.go(gpus="0 1", wait=False)
    while len(job.dev()) < 2:
        time.sleep(0.05)
    os.kill(p.pid, sig)
    time.sleep(0.3)
    r = job.go()                                                                # the lock is still held by the two runs
    assert r.returncode == 1 and "another job for Track 2 holds" in r.stdout
    p.communicate(timeout=60)
    assert len(job.records()) == 2 and not list((job.dir / "look3").glob("*.running.json")) and not (job.dir / "look3/broken").exists() and job.final() is None
    put(job.w / "slow", "0")
    assert job.go(gpus="0 1").returncode == 0
    complete(job)


def test_a_run_whose_worker_dies_is_not_made_twice(job):
    """The commands of the run go on without their worker: the run counts, and nobody makes it again."""
    put(job.w / "slow", "4")
    p = job.go(gpus="0 1", wait=False)
    while len(job.dev()) < 2:
        time.sleep(0.05)
    live = [json.loads(f.read_text()) for f in (job.dir / "look3").glob("*.running.json")]
    victim = next(x for x in live if x["gpu"] == 0)
    put(job.w / "slow", "0")
    os.kill(victim["pid"], signal.SIGKILL)
    p.communicate(timeout=200)
    if job.final() is None:
        assert job.go(gpus="0 1").returncode == 0, job.said()
    rec = complete(job)
    x = next(x for x in rec.values() if x["name"] == victim["name"])
    assert x["exit_code"] is None and x["try"] == 1 and re.search(rf"END cand=T2 run={x['name']} rc=0 aggregate_sha256=\w+ written_later=", (job.w / "logs/dev_access.log").read_text())


def test_what_a_dead_engine_leaves_behind_is_ended(job):
    put(job.w / "orphan", "")
    other = subprocess.Popen(["/bin/sleep", "300"], stdout=open(job.w / "other.log", "w"))
    assert job.go().returncode == 0, job.said()
    pid = int((job.w / "orphan_pid").read_text())
    assert not Path(f"/proc/{pid}").exists() and other.poll() is None and f"(TERM): {pid}" in job.said() and f"(KILL): {pid}" in job.said()          # it ignores TERM; nobody else is touched
    other.kill(), other.wait()
    assert json.loads(next((job.dir / "look3/broken").glob("*.json")).read_text())["exit_code"] == 137
    complete(job, again=1)


def test_an_engine_that_hangs_is_ended_and_its_run_made_again(job):
    put(job.w / "slow", "300")
    put(job.w / "bin/uv", (job.w / "bin/uv").read_text().replace("/bin/sleep $(cat $W/slow)", "{ s=$(cat $W/slow); echo 0 > $W/slow; exec /bin/sleep $s; }"))          # only the first one
    t0 = time.time()
    assert job.go(LOOK3_RUN_MAX="62").returncode == 0, job.said()                                         # gpu_run starts nothing with 60 seconds or less
    assert time.time() - t0 > 60 and complete(job, again=1)["new_run1"]["name"].endswith("_try2") and json.loads(next((job.dir / "look3/broken").glob("*.json")).read_text())["exit_code"] == 124


# --- code, GPUs, times ------------------------------------------------------------------------------------------------------------------------------------
def test_changed_scoring_code_stops_the_look_before_dev_is_touched(job):
    put(job.w / "frozen", "eval/ is not as pinned")
    assert job.go().returncode == 1 and job.dev() == [] and job.lines("START") == [] and job.final() is None
    b = [json.loads(f.read_text()) for f in (job.dir / "look3/broken").glob("*.json")]
    assert b and all(x["exit_code"] == 125 and "no dev access" in x["why"] for x in b)


def test_code_that_changes_during_a_run_decides_nothing(job):
    put(job.w / "change_code", "eval/ is not as pinned")
    assert job.go().returncode == 1 and "changed during X's look" in job.said()
    assert job.records()["new_run1"]["code_as_pinned"] is False and [n for w, n, _, _ in job.dev()] == [f"{NEW}_look3_run1"] * 4
    (job.w / "frozen").unlink()                                                # changed back: the run does not count
    r = job.go()
    assert r.returncode == 1 and len(job.records()) == 6 and job.final() is None and "changed while it ran" in job.said() and "ABORT: decide exit 2" in job.said()


def test_a_busy_gpu_does_not_hold_up_the_others(job):
    put(job.w / "used2", "1500")
    with open(put(job.w / LOCKS["7"], ""), "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        assert job.go(gpus="7 2 0").returncode == 0, job.said()
    assert {x["gpu"] for x in complete(job).values()} == {0}


def test_no_run_begins_shortly_before_the_deadline(job):
    r = job.go(left="2000")
    assert r.returncode == 1 and job.dev() == [] and "stopped: runs are missing" in job.said() and not (job.dir / "../LOOK").exists()


def test_a_look_that_comes_too_late(job):
    put(job.w / "too_late", "")
    r = job.go()
    assert r.returncode == 0 and job.dev() == [] and job.final()["status"] == "ABANDONED" and f"DECIDED for {NEW}: ABANDONED" in job.said()
    assert "look3:run-start" not in (job.w / "calls").read_text() and "the time of the look is over" in job.said() and not (job.dir / "../LOOK").exists()


@pytest.mark.parametrize("a,gpus", [((), "3"), ((), "0 3"), ((), "8"), ((), ""), ((), "0 0"), ((), "0,1"), (("go", "x"), "0"), (("decide",), "0"), (("go", "--track", "2"), "0")])
def test_wrong_calls_run_nothing(job, a, gpus):
    assert job.go(*a, gpus=gpus).returncode == 2 and not (job.w / "calls").exists() and not (job.dir / "../LOOK").exists()


def test_a_deadline_is_needed(job):
    e = job.env(GPUS="0")
    e.pop("DEADLINE", None)
    r = subprocess.run(["bash", str(job.look3), "go"], capture_output=True, text=True, env=e)
    assert r.returncode == 2 and "DEADLINE are required" in r.stdout and not (job.w / "calls").exists()


def test_never_beside_the_gates_own_job(job):
    with open(job.w / "logs/score_l24_T2.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        r = job.go()
        assert r.returncode == 1 and "another job for Track 2 holds" in r.stdout and job.dev() == []


def test_the_gates_job_must_be_the_known_one(job):
    put(job.job, job.job.read_text() + "# edited\n")
    r = job.go()
    assert r.returncode == 2 and "is not the gate's job that this file was written for" in r.stdout and not (job.w / "calls").exists()


def test_a_candidate_that_is_not_pinned_runs_nothing(job):
    put(job.pins, re.sub(r"T2_CANDIDATE=.*", "T2_CANDIDATE=TO_FILL", job.pins.read_text()))
    r = job.go()
    assert r.returncode == 2 and "names no candidate file of Track 2" in r.stdout and not (job.w / "calls").exists()


# --- the same code path as the earlier looks ------------------------------------------------------------------------------------------------------------------
def test_only_names_and_places_differ_from_the_look_of_the_gates_job(job):
    one = f'SCORE_L24_TEST=1; source {job.job}; L24_T=T2; L24_RUN={NEW}; L24_PKG=/p; L24_EARLY=""; GPUS=0; DEADLINE=x; l24_load sets; '
    two = f"LOOK3_TEST=1; source {job.look3}; GPUS=0; DEADLINE=x; look3_load; "
    show = "declare -f dev_look look_lines dev_line gpu_run code_ok eval_frozen blobs_frozen usable3 l24_lock l24_empty gpu_release gate wait_pins"
    a, b = (subprocess.run(["bash", "-c", s + show], capture_output=True, text=True, check=True).stdout for s in (one, two))
    for x, y, n in (("tools/l24/score_l24.sh", "tools/l24/look3.sh", 2), ('" cand=T2 "', '" cand=T2 run=$LOOK3_X "', 1), ('X=$(jq -r .X "$pre")', "X=$LOOK3_X", 1), ('if past "$k4"; then', "if false; then", 2),
                    ('gpu_acquire "dev look X ($X)" "$DEV_MIN_LEFT" || {', '[ -n "$GPU" ] || {', 1), ("    l24_take || {", "    true || {", 1), ('score --run "$X" ) >>', 'score --run "$X" > /dev/null ) >>', 1),
                    ("the dev look did not complete (exit $rc): stop and ask", "this run did not complete (exit $rc) and will be made again as a whole", 1)):
        assert a.count(x) == n, (a.count(x), x)
        a = a.replace(x, y)
    i = a.index("look_lines ()")
    assert a[:i].count("        gpu_release;\n") == 2 and a[:i].count("    gpu_release;\n") == 3
    a = a[:i].replace("gpu_release;", "LOOK3_RC=${rc:-125};") + a[i:]
    assert a == b and len(a) > 5000
