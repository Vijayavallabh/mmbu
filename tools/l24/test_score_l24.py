"""Tests of score_l24.sh on fakes only: no model, no GPU, no dev file. The job is a copy whose roots point into the test's folder, on a copy
of the pinned score_moe.sh, with stubs for uv (every model and gate call), nvidia-smi and sleep. The stub keeps the books of the runs in a simple way; two
tests let the real gate keep them.

  uv run --project /home/prachh/v/mmbu-moe --no-sync python -m pytest -q -p no:cacheprovider tools/l24/test_score_l24.py   (environment as in test_l24.py)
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
from pathlib import Path

import pytest
from test_l24 import RUN, g, put, sha, v

HERE = Path(__file__).resolve().parent
REAL_W, REAL_MOE, REAL_MAIN = "/home/prachh/work/mmbu", "/home/prachh/v/mmbu-moe", "/home/prachh/v/mmbu"
UV = r'''#!/bin/bash
W=@W@; a="$*"; mode=$(cat $W/mode 2>/dev/null); t=$(sed -nE 's/.*--track ([32]) .*/\1/p' <<< "$a "); run=l24_t${t}_new; D=$W/eval_l24/gate/T$t/$run
case $t in 3) ref=reference_t3_x3 ;; *) ref=reference_t2_rc5 ;; esac
arg() { sed -nE "s/.* --$1 ([^ ]+).*/\1/p" <<< " $a "; }
name=other
case "$a" in
  *l24_gate.py*) name=${a##*--track $t }; name=${name#--before-approval }; name=${name/ --of*/}; name=gate:${name// /_}; name=${name/_--run*/} ;;
  *run_official*) name=preds ;; *run_local_judge*) name=judge ;; *package.dry_run*) name=dry ;;
  *dev_score*) name=dev:$(sed -E 's/.*--snapshot [0-9a-f]{40} ([a-z-]+) .*/\1/' <<< "$a") ;;
esac
echo "$name gpu=$CUDA_VISIBLE_DEVICES $a" >> $W/calls
if [ "$mode" = "crash $name" ]; then rm $W/mode; pkill -9 -s "$(ps -o sid= $$ | tr -d ' ')"; fi
if [ "$mode" = "fail1 $name" ] && mv $W/mode $W/mode_done 2>/dev/null; then exit 5; fi
[ "$mode" = "fail $name" ] && exit 5
case $name in gate:run*)                                         # the books of the runs, or the real gate that keeps them
  [ ! -e $W/real_gate.py ] || exec @PY@ $W/real_gate.py ${a##*l24_gate.py }
  T=$W/eval_l24/$run; p=$W/pkg$t; [ "$(arg of)" != reference ] || { T=$W/eval_l24/$ref; p=$W/refpkg$t; }
  u=$(arg unit); d=$T/${u%/*}; s=${u#*/}
  f=official_$s; case $s in msv_id) f=official_v1cu ;; m1) f=official_counting_m1_v1 ;; esac
  aside() { mkdir -p $T/broken; b=$(mktemp -d $T/broken/${u%/*}_${s}_XXXX); for x in $d/$s.* $d/${f}*; do [ ! -e "$x" ] || mv $x $b/; done; } ;;
esac
case $name in
  gate:begin-reference) [ ! -e $W/real_gate.py ] || exec @PY@ $W/real_gate.py ${a##*l24_gate.py }; mkdir -p $D/..; echo '{}' > $D/../reference.json ;;
  gate:runs) for s in msv_id covcheck_v1 unseen_v92 new_v9_ext6 new_v9_ext5 new_v9_ext7; do for r in r1 r2 r3; do [ -e $T/$r/$s.json ] || echo $r $s; done; done
             for r in m1 m2 m3 m4 m5 m6 m7 m8 m9; do [ -e $T/$r/m1.json ] || echo $r m1; done ;;
  gate:run-start) [ ! -e $d/$s.json ] || exit 2; [ ! -e $d/$s.running.json ] || aside; mkdir -p $d; echo "$a" > $d/$s.running.json; echo $p ;;
  gate:run-end) [ -e $d/$s.running.json ] || exit 2; if [ "$(arg rc)" = 0 ]; then mv $d/$s.running.json $d/$s.json; else aside; arg rc > $b/rc; exit 10; fi ;;
  preds) echo "Initializing a V1 LLM engine (v0) with config: model='$(arg model)', x $(arg out) $$ $(date +%N)"
         mkdir $W/busy$CUDA_VISIBLE_DEVICES || echo "two at once on $CUDA_VISIBLE_DEVICES" >> $W/overlap
         trap 'rmdir $W/busy$CUDA_VISIBLE_DEVICES' EXIT; trap 'exit 143' TERM
         [ ! -e $W/slow ] || { /bin/sleep $(cat $W/slow) & wait $!; }
         for k in items:out meta-items:meta-out; do
           case "$a" in *" --${k%:*} "*) ;; *) continue ;; esac
           i=$(arg ${k%:*}); f=${i%items.jsonl}items_f2.jsonl; [ -e "$f" ] || f=${i%.jsonl}_f2.jsonl; [ -e "$f" ] || f=$i; cp "$f" "$(arg ${k#*:})"
         done ;;
  judge) cp "$(arg requests)" "$(arg out)"; echo "INFO engine"; echo "judged 1; unparsable verdicts: 0; accuracy among parsed: 0.500" ;;
  dry) o=$(arg out); echo "Using TRITON Unquantized MoE backend"; echo '{}' > "$o/dry_run.json" ;;
  gate:pending) sed -E 's/.*--out ([^ ]+).*/\1/' <<< "$a" | xargs -I{} sh -c 'echo "{\"id\":1}" > {}'; echo '{"pending": 1}' ;;
  gate:begin) mkdir -p $D; echo '{}' > $D/scoring.json ;;
  gate:report) echo "OWN SET TABLE" ;;
  gate:plan) echo "{\"ingredients_final\": true, \"XP\": {\"exists\": true, \"candidate\": \"$run\"}}" ;;
  gate:decide_--phase_prelook) mkdir -p $D; echo "{\"status\": \"$(cat $W/pre)\", \"X\": \"$run\", \"plan\": {\"k4_latest\": \"$(cat $W/k4)\"}}" > $D/prelook.json ;;
  gate:take-look) [ ! -e $D/../LOOK ] || exit 2; echo '{}' > $D/../LOOK ;;
  gate:decide_--phase_final) echo '{"status": "PASSED"}' > $D/final.json ;;
  dev:score) echo '{"n": 1}' > $W/logs/dev_scores/$(arg run)@cf3445ebef35.json; echo DEVNUMBER ;;
esac
exit 0
'''
SMI = r'''#!/bin/bash
W=@W@; g=$(sed -nE 's/.*-i ([0-9]).*/\1/p' <<< "$*"); echo "$*" >> $W/smi
case "$*" in
  *memory.used*) cat $W/used$g 2>/dev/null || echo 3 ;;
  *query-gpu=uuid*) echo GPU-$g ;;
  *query-compute-apps*) [ -e $W/apps_fail ] && exit 9; cat $W/apps 2>/dev/null; true ;;
esac
'''
REF = {3: "reference_t3_x3", 2: "reference_t2_rc5"}


class Job:
    def __init__(self, w):
        self.w, moe, main = w, w / "moe", w / "main"
        jobs = w / "scratch/coordinator/jobs"
        for d in ("logs/dev_scores", "eval_moe/locks", "eval_v96/locks", "scratch/larger_models/locks", "scratch/lift24/full/locks", "scratch/lift24/loan/loan", "judge_model", "bin"):
            (w / d).mkdir(parents=True)
        for f in (moe / "envs/train/env.sh", main / "envs/compat-vllm032/env.sh", w / "judge_model/config.json", w / "logs/dev_access.log",
                  *(w / f"{p}{n}" / x for p in ("pkg", "refpkg") for n in (3, 2) for x in ("config.json", "mmbu_eval.yaml"))):
            put(f, "")
        n = 0
        for d, a, b in (("v1cu", "items_f", "items_f_f2"), *((s, "items", "items_f2") for s in ("new_v9_ext5", "new_v9_ext6", "unseen_v92", "new_v9_ext7"))):
            for raw, flt in ((a, b), ("metadata_items", "metadata_items_f2")):
                n += 1
                put(w / "msv" / d / f"{raw}.jsonl", '{"id": 0}\n' * 9), put(w / "msv" / d / f"{flt}.jsonl", '{"id": 1}\n' * n)
        put(w / "msv/covcheck_v1/items.jsonl", '{"id": 0}\n' * 9), put(w / "msv/covcheck_v1/items_f2.jsonl", '{"id": 1}\n' * 12)
        m1 = put(w / "m1.jsonl", '{"id": 1}\n' * 3)
        old_pins = put(moe / "tools/moe/PINS.txt", f"M1_SET=counting_m1_v1\nM1_ITEMS={'0' * 64}  {m1}\nJUDGE_SNAPSHOT={w}/judge_model\n")
        sub = lambda t: re.sub(REAL_MAIN + r"(?![\w-])", str(main), t.replace(REAL_MOE, str(moe)).replace(REAL_W, str(w)))  # noqa: E731
        real = Path(REAL_W) / "scratch/coordinator/jobs/score_moe.sh"
        mark = 'if [ "${SCORE_MOE_TEST:-0}" = 1 ]'
        text = real.read_text()
        assert text.count(mark) == 1
        old = put(jobs / "score_moe.sh", sub(text).replace(mark, "eval_frozen() { cat $W/frozen 2>/dev/null; true; }\n" + mark))   # git checks
        self.job = put(w / "l24/tools/l24/score_l24.sh", sub((HERE / "score_l24.sh").read_text()).replace(sha(real), sha(old)))
        cand = {n: put(w / f"scratch/lift24/gate/T{n}.json", {"run": RUN[n], "package": {"dir": f"{w}/pkg{n}"}}) for n in (3, 2)}
        self.pins = put(w / "l24/tools/l24/PINS.txt", f"SCORE_JOB_SHA256={sha(self.job)}\nOLD_PINS_SHA256={sha(old_pins)}\n" + "".join(f"T{n}_CANDIDATE={sha(f)}  {f}\n" for n, f in cand.items()))
        for name, t in (("uv", UV), ("nvidia-smi", SMI), ("sleep", "#!/bin/bash\nexit 0\n")):
            put(w / "bin" / name, t.replace("@W@", str(w)).replace("@PY@", sys.executable)).chmod(0o755)
        put(w / "pre", "LOOK_AUTHORIZED"), put(w / "k4", "2099-01-01T00:00:00+01:00")

    def env(self, **kw):
        return {**os.environ, "PATH": f"{self.w}/bin:{os.environ['PATH']}", **kw}

    def run(self, mode, *more, no=3, gpus="0", left="20000", wait=True, **env):
        e = self.env(GPUS=gpus, DEADLINE=f"@{int(time.time()) + int(left)}", **env)
        a = dict(args=["bash", str(self.job), mode, "--track", str(no), *more], text=True, env=e, start_new_session=True)
        return subprocess.run(**a, capture_output=True, timeout=240) if wait else subprocess.Popen(**a, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def made(self, model):
        """The finished runs of a model."""
        return sorted(f"{f.parent.name}/{f.stem}" for f in (self.w / "eval_l24" / model).glob("*/*.json") if ".running" not in f.name)

    def calls(self, models_only=True):
        f = self.w / "calls"
        xs = [x.split()[0] for x in f.read_text().splitlines()] if f.exists() else []
        return [x for x in xs if not (x.startswith("gate:") if models_only else x in ("gate:runs", "gate:run-start", "gate:run-end"))]

    def lines(self, start):
        return [x for x in (self.w / "calls").read_text().splitlines() if x.startswith(start)]

    def log(self, mode, no=3):
        f = self.w / f"logs/score_l24_{mode}_T{no}.log"
        return f.read_text() if f.exists() else ""

    def look(self, what, no=3):
        return (self.w / "logs/dev_access.log").read_text().count(f"\ttools/l24/score_l24.sh\tMOE-DEV-LOOK-{what} cand=T{no} run={RUN[no]} ")


@pytest.fixture
def job(tmp_path):
    return Job(tmp_path)


LOOK = ["dev:infer", "dev:judge", "dev:judge-meta", "dev:score"]
PRE = ["gate:check-pins_--for_decide", "gate:decide_--phase_prelook", "gate:verify", "gate:take-look"]


UNITS = sorted("/".join(u) for u in g.UNITS)


def units(lines):
    """[(model, run/set)] of the engine's calls."""
    of = {"official_v1cu_f": "msv_id", "official_counting_m1_v1": "m1"}
    out = [re.search(r"--out \S*/eval_l24/([^/]+)/([rm]\d)/(official_[^/]+)/preds.jsonl", x).groups() for x in lines]
    return [(m, f"{r}/{of.get(d, d.removeprefix('official_'))}") for m, r, d in out]


@pytest.mark.parametrize("no", [3, 2])
def test_reference_and_candidate_make_every_run_once_with_their_own_packages(job, no):
    r = job.run("sets", no=no)
    assert r.returncode == 0, job.log("sets", no)
    calls = job.lines("preds")
    got = units(calls)
    assert sorted(got) == sorted((m, u) for m in (REF[no], RUN[no]) for u in UNITS) and [m for m, _ in got] == [REF[no]] * 27 + [RUN[no]] * 27          # the reference first
    assert all("--gpu-mem 0.85" in x and f"--model {job.w}/{'refpkg' if m == REF[no] else 'pkg'}{no} " in x for x, (m, _) in zip(calls, got))
    assert job.calls()[-1] == "judge" and job.calls().count("judge") == 1 and "OWN SET TABLE" in r.stdout and "OWN SET TABLE" in job.log("sets", no)          # one judge stage, after all runs
    assert [x for x in job.calls(False) if x.startswith("gate:")] == ["gate:check-pins_--for_score", "gate:begin-reference", "gate:begin", "gate:pending", "gate:report"]
    assert all(f"--track {no} " in x for x in job.lines("gate:")) and job.made(REF[no]) == job.made(RUN[no]) == UNITS
    assert len(list((job.w / "eval_l24" / RUN[no]).glob("[rm]?/official_*/preds.jsonl"))) == 3 * 11 + 9 and all((job.w / "eval_l24" / m / f"{u}.log").exists() for m in (REF[no], RUN[no]) for u in UNITS)
    assert len(list((job.w / f"eval_l24/judge/T{no}").glob("S_*/verdicts.jsonl"))) == 1 and not any((job.w / "eval_moe").glob("*_*"))
    n = len(job.lines("preds"))
    assert job.run("sets", no=no).returncode == 0 and len(job.lines("preds")) == n                                            # nothing is made again


@pytest.mark.parametrize("no", [3, 2])
def test_the_reference_needs_no_candidate_and_is_made_once(job, no):
    put(job.pins, re.sub(r"T([32])_CANDIDATE=.*", r"T\1_CANDIDATE=TO_FILL", text := job.pins.read_text()))
    r = job.run("reference", "--before-approval", no=no, gpus="0 1 2")
    assert r.returncode == 0, job.log("reference", no)
    assert job.calls() == ["preds"] * 27 and job.made(REF[no]) == UNITS and not (job.w / "eval_l24" / RUN[no]).exists()               # no judge and no report: nothing to compare yet
    assert [x for x in job.calls(False) if x.startswith("gate:")] == ["gate:check-pins_--for_reference", "gate:begin-reference"] and all("--before-approval" in x for x in job.lines("gate:"))
    assert job.run("sets", no=no).returncode == 2 and "names no candidate file" in job.run("sets", no=no).stdout
    put(job.pins, text)
    assert job.run("sets", no=no).returncode == 0 and [m for m, _ in units(job.lines("preds"))] == [REF[no]] * 27 + [RUN[no]] * 27
    assert job.run("reference", no=no).returncode == 0 and job.calls().count("preds") == 54


def test_the_runs_are_spread_over_all_gpus_one_at_a_time_on_each(job):
    put(job.w / "slow", "0.05")
    assert job.run("sets", gpus="0 1 2 3 4 5 6 7").returncode == 0, job.log("sets")
    on = [re.search(r"gpu=(\d)", x).group(1) for x in job.lines("preds")]
    assert not (job.w / "overlap").exists() and set(on) == set("01234567") and max(on.count(x) for x in "01234567") <= 20
    assert sorted(units(job.lines("preds"))) == sorted((m, u) for m in (REF[3], RUN[3]) for u in UNITS)
    first = [u.split("/")[1] for m, u in units(job.lines("preds"))][:6]
    assert set(first) == {"msv_id", "covcheck_v1"}                               # the longest first


def test_a_crash_leaves_the_finished_runs_and_the_broken_one_is_made_again(job):
    put(job.w / "slow", "0.6")
    p = job.run("reference", gpus="0 1", wait=False)
    while len(job.made(REF[3])) < 4 or len(job.calls()) < len(job.made(REF[3])) + 2:        # both GPUs are in the middle of a run
        time.sleep(0.02)
    os.killpg(p.pid, signal.SIGKILL), subprocess.run(["pkill", "-9", "-s", str(p.pid)]), p.communicate()
    kept = {u: (job.w / "eval_l24" / REF[3] / f"{u}.json").stat().st_mtime_ns for u in job.made(REF[3])}
    going = [x for x in (job.w / "eval_l24" / REF[3]).glob("*/*.running.json")]
    assert 4 <= len(kept) < 27 and len(going) in (1, 2)                       # one may just have ended
    put(job.w / "slow", "0")
    for x in "01":
        shutil.rmtree(job.w / f"busy{x}", ignore_errors=True)
    assert job.run("reference", gpus="0 1").returncode == 0, job.log("reference")
    assert job.made(REF[3]) == UNITS and all((job.w / "eval_l24" / REF[3] / f"{u}.json").stat().st_mtime_ns == x for u, x in kept.items())
    assert len(list((job.w / "eval_l24" / REF[3] / "broken").iterdir())) == len(going)


def test_a_run_that_breaks_off_once_is_made_again_in_the_same_start(job):
    put(job.w / "mode", "fail1 preds")
    assert job.run("reference", gpus="0 1").returncode == 0, job.log("reference")
    assert job.made(REF[3]) == UNITS and job.calls().count("preds") == 28 and len(list((job.w / "eval_l24" / REF[3] / "broken").iterdir())) == 1
    assert next((job.w / "eval_l24" / REF[3] / "broken").glob("*/rc")).read_text() == "5\n"                       # the engine's own exit code


def test_runs_that_break_off_again_and_again_stop_the_job(job):
    put(job.w / "mode", "fail preds")
    r = job.run("sets", gpus="0 1")
    assert r.returncode == 1 and job.calls() == ["preds"] * 8 and "judge" not in job.calls() and "gate:begin" not in job.calls(False)        # two in a row on each GPU, in two rounds
    assert "two runs in a row broke off, it makes no more" in job.log("sets") and "stopped: 27 runs of reference_t3_x3 are not finished" in job.log("sets")
    (job.w / "mode").unlink()
    assert job.run("sets", gpus="0 1").returncode == 0 and job.made(RUN[3]) == UNITS


@pytest.mark.parametrize("what", ["run-start", "run-end"])
def test_nothing_runs_on_when_the_gate_refuses_a_run(job, what):
    put(job.w / "mode", f"fail gate:{what}")
    assert job.run("sets", gpus="0 1 2 3").returncode == 1 and "judge" not in job.calls()
    assert job.calls().count("preds") == (0 if what == "run-start" else job.calls().count("preds")) <= 4 and "ABORT: the " in job.log("sets")
    assert len(job.lines("gate:run-start")) == (12 if what == "run-start" else job.calls().count("preds"))                                    # three tries: somebody may be committing PINS.txt


def test_a_gate_that_refuses_once_is_asked_again(job):
    put(job.w / "mode", "fail1 gate:run-start")
    assert job.run("reference").returncode == 0 and job.made(REF[3]) == UNITS and job.calls().count("preds") == 27


@pytest.mark.parametrize("gpus", ["0", "0 1 2 7"])
def test_a_job_that_is_stopped_ends_its_runs_and_can_start_again(job, gpus):
    put(job.w / "slow", "30")
    p = job.run("reference", gpus=gpus, wait=False)
    while len(job.calls()) < len(gpus.split()):
        time.sleep(0.05)
    time.sleep(0.5)
    t0 = time.time()
    p.send_signal(signal.SIGTERM)
    p.communicate(timeout=20)
    assert p.returncode == 143 and time.time() - t0 < 15 and "stopped from outside" in job.log("reference") and job.made(REF[3]) == []
    old = list((job.w / "eval_l24" / REF[3] / "broken").iterdir())
    assert len(old) == len(gpus.split()) and {(x / "rc").read_text() for x in old} == {"143\n"}
    assert subprocess.run(["pgrep", "-s", str(p.pid)], capture_output=True, text=True).stdout == ""                   # nothing of it goes on
    (job.w / "slow").unlink()
    assert job.run("reference", gpus=gpus).returncode == 0 and job.made(REF[3]) == UNITS


def test_workers_whose_job_was_killed_finish_their_run_and_stop(job):
    put(job.w / "slow", "1")
    p = job.run("reference", gpus="0 1", wait=False)
    while len(job.calls()) < 2:
        time.sleep(0.05)
    os.kill(p.pid, signal.SIGKILL)
    r = job.run("reference")                                                 # the lock of the track is still held by the two runs
    assert r.returncode == 1 and "another instance holds" in r.stdout
    p.communicate(timeout=30)
    assert len(job.made(REF[3])) == job.calls().count("preds") == 2 and not list((job.w / "eval_l24" / REF[3]).glob("broken/*"))         # finished runs with their records


def test_no_run_starts_shortly_before_the_deadline(job):
    assert job.run("reference", left="1000", MIN_LEFT="900").returncode == 0
    job2 = job.w / "eval_l24"
    shutil.rmtree(job2)
    r = job.run("reference", left="905", MIN_LEFT="900")
    assert r.returncode in (0, 1)                                              # 5 seconds for the start; what is not finished then is said
    assert r.returncode == 0 or "no run starts less than 900s before the deadline" in job.log("reference")


def test_an_engine_that_hangs_is_ended_and_its_run_made_again(job):
    put(job.w / "slow", "300"), put(job.w / "bin/uv", (job.w / "bin/uv").read_text().replace("/bin/sleep $(cat $W/slow)", "{ s=$(cat $W/slow); echo 0 > $W/slow; exec /bin/sleep $s; }"))       # only the first one
    t0 = time.time()
    assert job.run("reference", L24_RUN_MAX="62").returncode == 0, job.log("reference")                     # gpu_run starts nothing with 60 seconds or less
    assert 60 < time.time() - t0 < 120 and job.made(REF[3]) == UNITS and [(x / "rc").read_text() for x in (job.w / "eval_l24" / REF[3] / "broken").iterdir()] == ["124\n"]


@pytest.mark.parametrize("passed", [True, False])
def test_a_model_that_missed_a_bar_gets_no_dry_runs(job, passed):
    f = job.w / f"eval_l24/gate/T3/{RUN[3]}"
    put(f / "own_20261226T090000.json", '{"own_sets_passed": false}' if passed else '{"own_sets_passed": true}')            # an older report does not count
    put(f / "own_20261226T100000.json", {"own_sets_passed": passed})
    assert job.run("prepare").returncode == 0 and job.calls().count("dry") == (2 if passed else 0) and ("a bar is missed: no dry runs" in job.log("prepare")) != passed


def test_the_judges_own_count_of_right_answers_is_not_kept(job):
    assert job.run("sets").returncode == 0
    text = next((job.w / "eval_l24/judge/T3").glob("S_*/judge.log")).read_text()
    assert text == "INFO engine\n" and not any("accuracy among parsed" in f.read_text(errors="replace") for f in job.w.rglob("*.log"))


def test_a_failed_judge_is_seen_behind_the_filter_of_its_log(job):
    put(job.w / "mode", "fail judge")
    assert job.run("sets").returncode == 1 and job.calls().count("judge") == 2 and "judge incomplete" in job.log("sets") and "OWN SET TABLE" not in job.log("sets")


def test_the_gate_is_told_when_the_approval_is_still_missing(job):
    assert job.run("prepare", "--before-approval").returncode == 0, job.log("prepare")
    assert all("--track 3 --before-approval " in x for x in job.lines("gate:")) and job.calls() == ["preds"] * 54 + ["judge"] + ["dry"] * 2
    n = len(job.calls(False))
    assert job.run("decide", "--before-approval").returncode == 2 and len(job.calls(False)) == n
    assert job.run("decide").returncode == 0 and not any("--before-approval" in x for x in job.lines("gate:")[-5:])


def test_prepare_is_sets_and_dry_runs_of_the_package(job):
    assert job.run("prepare", no=2).returncode == 0, job.log("prepare", 2)
    c = job.lines("dry ")
    assert [re.search(r"--gpu-mem (\S+)", x).group(1) for x in c] == ["0.92", "0.90"] and all(f"--repo {job.w}/pkg2 " in x for x in c)
    d = job.w / "eval_l24" / RUN[2]
    assert (d / "package.txt").read_text().strip() == f"{job.w}/pkg2" and (d / "dry_run_0.90/dry_run.json").exists() and job.log("prepare", 2).rstrip().endswith("end")
    assert job.run("dryrun", no=2).returncode == 0 and len(job.lines("dry ")) == 2                                              # recorded already


def test_a_wrong_call_runs_nothing(job):
    for a in ([], ["sets"], ["sets", "--track"], ["sets", "--track", "1"], ["sets", "--track", "32"], ["sets", "3"], ["sets", "--track", "3", "x"], ["--track", "3", "sets"], ["decide", "--track", "3", "--before-approval"],
              ["look", "--track", "3"], ["reference"], ["reference", "--track", "1"]):
        r = subprocess.run(["bash", str(job.job), *a], capture_output=True, text=True, env=job.env(GPUS="0", DEADLINE="@9999999999"))
        assert r.returncode == 2 and "usage" in r.stdout and job.calls(False) == [], a


def test_a_candidate_that_is_not_pinned_or_of_the_other_track_runs_nothing(job):
    text, d = job.pins.read_text(), f"{job.w}/scratch/lift24/gate"
    for bad in (re.sub(r"T3_CANDIDATE=.*", "T3_CANDIDATE=TO_FILL", text), text.replace(f"{d}/T3.json", f"{d}/T2.json"), text.replace(f"{d}/T3.json", f"{d}/none.json")):
        assert bad != text
        put(job.pins, bad)
        r = job.run("sets")
        assert r.returncode == 2 and "names no candidate file of Track 3" in r.stdout and job.calls(False) == []


def test_the_job_opens_a_candidate_file_only_in_the_rounds_own_folder(job):
    """It reads the file before the gate's quarantine guard has seen it. jq is replaced by one that notes what it is asked to open."""
    text, d = job.pins.read_text(), job.w / "scratch/lift24/gate"
    put(job.w / "bin/jq", f'#!/bin/bash\necho "$*" >> {job.w}/jq_calls\nexec {shutil.which("jq")} "$@"\n').chmod(0o755)
    outside = put(job.w / "elsewhere/T3.json", (d / "T3.json").read_text())
    (d / "link.json").symlink_to(outside), (d / "folder").symlink_to(outside.parent)
    for f in (outside, d / "link.json", d / "folder/T3.json", d / "../../../elsewhere/T3.json"):
        put(job.pins, text.replace(str(d / "T3.json"), str(f)))
        r = job.run("sets")
        assert r.returncode == 2 and "names no candidate file of Track 3" in r.stdout and job.calls(False) == [] and "elsewhere" not in (job.w / "jq_calls").read_text() and "link" not in (job.w / "jq_calls").read_text()
    put(job.pins, text)
    assert job.run("sets").returncode == 0 and str(d / "T3.json") in (job.w / "jq_calls").read_text()


def test_job_runs_nothing_when_the_gate_or_a_pin_refuses(job):
    for mode, name in (("fail gate:check-pins_--for_score", "sets"), ("fail gate:begin-reference", "sets"), ("fail gate:check-pins_--for_score", "dryrun"), ("fail gate:check-pins_--for_decide", "decide"),
                       ("fail gate:check-pins_--for_reference", "reference"), ("fail gate:begin-reference", "reference")):
        put(job.w / "mode", mode)
        assert job.run(name).returncode == 2 and job.calls() == []
    put(job.w / "mode", "fail gate:runs")
    assert job.run("reference").returncode == 1 and job.calls() == []
    put(job.w / "mode", "fail gate:begin")
    assert job.run("sets").returncode == 2 and job.calls() == ["preds"] * 27 and job.made(REF[3]) == UNITS and not (job.w / "eval_l24" / RUN[3]).exists()        # the reference's runs do not need the candidate
    (job.w / "mode").unlink(), (job.w / "calls").unlink(), shutil.rmtree(job.w / "eval_l24")
    f = job.w / "moe/tools/moe/PINS.txt"
    text = f.read_text()
    put(f, text + "# edited\n")                                                             # the pins the job reads the judge and the harness from
    assert job.run("sets").returncode == 2 and job.calls() == [] and "not the pin file of the earlier gates" in job.log("sets")
    put(f, text)
    put(job.job, job.job.read_text() + "# edited\n")                                       # not the pinned job
    assert job.run("sets").returncode == 2 and job.calls() == []
    put(job.w / "scratch/coordinator/jobs/score_moe.sh", "echo other")                       # not the job that scored X, X2 and X3
    r = job.run("sets")
    assert r.returncode == 2 and "not the job that scored X, X2 and X3" in r.stdout


def test_a_failed_report_or_an_open_judge_stops_before_the_dry_runs(job):
    put(job.w / "mode", "fail gate:report")
    assert job.run("prepare").returncode == 1 and "dry" not in job.calls() and "our own sets are complete" not in job.log("prepare")
    put(job.w / "mode", "fail gate:pending")
    assert job.run("prepare").returncode == 1 and "dry" not in job.calls() and "judge incomplete" in job.log("prepare")
    (job.w / "mode").unlink()
    assert job.run("prepare").returncode == 0 and job.calls().count("preds") == 54 and job.calls().count("dry") == 2


def test_changed_scoring_code_stops_every_model_step(job):
    put(job.w / "frozen", "eval/ is not as pinned")
    for mode in ("reference", "sets", "dryrun", "decide"):
        assert job.run(mode).returncode == 1 and job.calls() == [] and job.lines("gate:run-start") == []
    assert job.look("START") == 0 and "gate:take-look" not in job.calls(False)


@pytest.mark.parametrize("no,mem", [(3, "0.92"), (2, "0.85")])               # the look keeps the settings of the uploaded models' own looks
def test_one_look_with_the_package_only_after_authorization_and_lock(job, no, mem):
    r = job.run("decide", no=no)
    assert r.returncode == 0, job.log("decide", no)
    assert job.calls() == LOOK and job.look("START", no) == job.look("END", no) == 1 and job.look("START", 5 - no) == 0
    assert job.calls(False) == [*PRE, *LOOK, "gate:decide_--phase_final"]
    assert [x.split(" take-look ")[1] for x in job.lines("gate:take-look")] == [f"--run {RUN[no]}"]        # the lock is for this job's own run
    assert f"infer --model {job.w}/pkg{no} --run {RUN[no]} --gpu-mem {mem}" in job.lines("dev:infer")[0]
    assert f"Track {no} DECIDED for {RUN[no]}: PASSED" in job.log("decide", no) and "DEVNUMBER" not in job.log("decide", no) + r.stdout + r.stderr
    assert job.run("decide", no=no).returncode == 0 and job.calls() == LOOK                     # decided: nothing again


def test_the_two_tracks_have_a_look_each(job):
    assert job.run("decide").returncode == 0 and job.run("decide", no=2).returncode == 0
    assert job.calls() == LOOK * 2 and job.look("START") == job.look("START", 2) == 1


def test_no_second_look_for_another_candidate_of_the_track(job):
    assert job.run("decide").returncode == 0
    f = put(job.w / "scratch/lift24/gate/T3b.json", {"run": "l24_t3_b", "package": {"dir": f"{job.w}/pkg2"}})
    put(job.pins, re.sub(r"T3_CANDIDATE=.*", f"T3_CANDIDATE={sha(f)}  {f}", job.pins.read_text()))
    (job.w / "bin/uv").write_text((job.w / "bin/uv").read_text().replace("run=l24_t${t}_new", "run=l24_t3_b"))
    job.run("decide")                                                                       # even if a gate authorized it, the job sees the first look's lines
    assert job.calls() == LOOK and "its dev look was taken already" in job.log("decide")


def test_no_look_when_the_lock_exists(job):
    put(job.w / "eval_l24/gate/T3/LOOK", "{}")
    assert job.run("decide").returncode == 1 and job.calls() == [] and job.look("START") == 0
    assert "the gate did not give the look" in job.log("decide")


@pytest.mark.parametrize("status", ["NOT_PASSED", "ABANDONED"])
def test_no_look_without_authorization(job, status):
    put(job.w / "pre", status)
    assert job.run("decide").returncode == 0 and job.calls() == [] and f"DECIDED for {RUN[3]}: {status}" in job.log("decide")
    assert (job.w / "logs/dev_access.log").read_text() == "" and "gate:take-look" not in job.calls(False)


@pytest.mark.parametrize("mode", ["fail gate:decide_--phase_prelook", "fail gate:verify", "fail gate:take-look"])
def test_no_look_when_the_gate_refuses(job, mode):
    put(job.w / "mode", mode)
    assert job.run("decide").returncode == 1 and job.calls() == [] and job.look("START") == 0


@pytest.mark.parametrize("mode,ends", [("crash dev:infer", 0), ("crash dev:score", 0), ("fail dev:judge", 1)])
def test_a_broken_look_is_never_repeated(job, mode, ends):
    put(job.w / "mode", mode)
    assert job.run("decide").returncode != 0
    n = len(job.calls())
    (job.w / "mode").unlink(missing_ok=True)
    job.run("decide")
    assert len(job.calls()) == n and job.look("START") == 1 and job.look("END") == ends
    if not ends:
        assert "ABORT: T3: a dev look started and did not finish" in job.log("decide")
        assert not (job.w / f"eval_l24/gate/T3/{RUN[3]}/final.json").exists()


def test_a_crash_between_lock_and_start_line_ends_the_look_too(job):
    put(job.w / "mode", "crash gate:take-look")
    put(job.w / "bin/uv", (job.w / "bin/uv").read_text().replace('if [ "$mode" = "crash $name" ]; then', 'if [ "$mode" = "crash $name" ]; then echo x > $D/../LOOK;'))
    assert job.run("decide").returncode != 0 and (job.w / "eval_l24/gate/T3/LOOK").exists()
    assert job.run("decide").returncode == 1 and job.calls() == [] and job.look("START") == 0


@pytest.mark.parametrize("mode", ["crash gate:verify", "crash gate:decide_--phase_final"])
def test_job_resumes_between_the_steps_of_the_decision(job, mode):
    put(job.w / "mode", mode)
    assert job.run("decide").returncode != 0
    assert job.run("decide").returncode == 0 and job.calls() == LOOK and job.look("START") == job.look("END") == 1
    assert "DECIDED for l24_t3_new: PASSED" in job.log("decide")
    assert job.calls(False).count("gate:verify") == (2 if "verify" in mode else 1)                # never after the look: it would refuse


def test_no_look_after_the_cutoff_or_without_time(job):
    put(job.w / "k4", "2026-01-01T00:00:00+01:00")
    assert job.run("decide").returncode == 0 and job.calls() == []                              # the gate then records ABANDONED
    for f in (job.w / f"eval_l24/gate/T3/{RUN[3]}").iterdir():
        f.unlink()
    put(job.w / "k4", "2099-01-01T00:00:00+01:00")
    assert job.run("decide", left="14000").returncode == 1 and job.calls() == [] and not (job.w / "eval_l24/gate/T3/LOOK").exists()


@pytest.mark.parametrize("gpus,left", [("8", "9000"), ("0 a", "9000"), ("", "9000"), ("0", "-5")])
def test_job_refuses_other_gpus_and_missing_deadlines(job, gpus, left):
    assert job.run("sets", gpus=gpus, left=left).returncode == 2
    e = job.env(GPUS="0")
    e.pop("DEADLINE", None)
    assert subprocess.run(["bash", str(job.job), "sets", "--track", "3"], capture_output=True, env=e).returncode == 2 and job.calls(False) == []


def test_one_instance_per_track(job):
    with open(job.w / "logs/score_l24_T3.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        r = job.run("sets")
        assert r.returncode == 1 and "another instance" in r.stdout and job.calls(False) == []
        assert job.run("sets", no=2).returncode == 0                                              # the other track may run


def acquire(job, gpus, hold=(), no=3, before=""):
    """GPU taken and pauses made; which of GPU 1's locks are held meanwhile."""
    fs = [open(put(job.w / h, "") if not (job.w / h).exists() else job.w / h, "a") for h in hold]
    for f in fs:
        fcntl.flock(f, fcntl.LOCK_EX)
    sh = (f'SCORE_L24_TEST=1; source {job.job}; L24_T=T{no}; L24_RUN={RUN[no]}; L24_PKG=x; L24_EARLY=""; GPUS="{gpus}"; DEADLINE=$(date -Is -d "+20 minutes"); l24_load sets; deadlines_ok >/dev/null; {before}'
          'n=0; sleep() { n=$((n + 1)); [ $1 != 120 ] || DL0=1; }; gpu_acquire t 900; echo "GPU=$GPU naps=$n"; '
          f'for f in {job.w}/scratch/larger_models/locks/gpu1.lock {job.w}/eval_v96/locks/gpu1.lock; do [ -e $f ] && {{ flock -n $f true && echo free || echo held; }}; done')
    r = subprocess.run(["bash", "-c", sh], capture_output=True, text=True, timeout=60, env=job.env())
    for f in fs:
        f.close()
    return r.stdout.split()


def test_job_holds_every_lock_of_an_empty_gpu(job):
    put(job.w / "eval_v96/locks/gpu1.lock", "")
    assert acquire(job, "1") == ["GPU=1", "naps=2", "held", "held"]                              # 3 checks, a minute apart
    assert acquire(job, "0", ["eval_moe/locks/gpu0.lock"])[0] == "GPU="
    assert acquire(job, "1", ["eval_v96/locks/gpu1.lock"])[0] == "GPU="
    assert acquire(job, "1 2", ["scratch/larger_models/locks/gpu1.lock"])[0] == "GPU=2"
    assert acquire(job, "3", ["scratch/lift24/full/locks/gpu3.lock"])[0] == "GPU=" and acquire(job, "3")[0] == "GPU=3"
    assert acquire(job, "3", ["eval_moe/locks/gpu3.lock"])[0] == "GPU="
    put(job.w / "used2", "1500")
    assert acquire(job, "2")[0] == "GPU="                                                       # memory in use
    put(job.w / "apps", "GPU-7, 4242\n")
    assert acquire(job, "7")[0] == "GPU=" and acquire(job, "1")[0] == "GPU=1"                      # a process on 7 only
    put(job.w / "apps_fail", "")
    assert acquire(job, "1")[0] == "GPU="                                                       # a failed query is not empty


def test_only_our_own_placeholder_may_stay_on_a_lent_gpu(job):
    p = subprocess.Popen(["bash", "-c", "read x", "x", "--mmbu-27b-reservation"], stdin=subprocess.PIPE)
    other = subprocess.Popen(["bash", "-c", "read x"], stdin=subprocess.PIPE)
    try:
        put(job.w / "scratch/lift24/loan/loan/reservation.pid", f"{p.pid}\n")
        put(job.w / "used3", "1553"), put(job.w / "apps", f"GPU-3, {p.pid}\n")
        assert acquire(job, "3", no=2)[:2] == acquire(job, "3")[:2] == ["GPU=3", "naps=2"]                 # the runs and the judge of both tracks
        for no in (3, 2):
            assert acquire(job, "3", no=no, before='mode_dryrun() { :; }; l24_dryrun;')[0] == "GPU="          # 0.92 needs a whole GPU
        assert acquire(job, "3", before='wait_pins() { :; }; l24_status() { echo NOT_PASSED; }; GD=/nowhere; gate() { return 10; }; l24_decide;')[0] == "GPU="          # and Track 3's look
        assert acquire(job, "3", no=2, before='wait_pins() { :; }; l24_status() { echo NOT_PASSED; }; GD=/nowhere; gate() { return 10; }; l24_decide;')[0] == "GPU=3"
        for no, mode in ((3, "dryrun"), (3, "prepare"), (3, "decide"), (2, "dryrun"), (2, "prepare")):
            r = job.run(mode, no=no, gpus="3 6")
            assert r.returncode == 2 and "needs a whole GPU" in r.stdout and job.calls(False) == []                      # said at once, not after hours of waiting
        for no in (3, 2):
            assert job.run("reference", no=no, gpus="3").returncode == 0 and job.made(REF[no]) == UNITS and all("gpu=3 " in x for x in job.lines("preds"))
        (job.w / "calls").unlink()
        put(job.w / "used3", "2048")
        assert acquire(job, "3", no=2)[0] == "GPU="                                             # more memory than the placeholder needs
        put(job.w / "used3", "1553"), put(job.w / "apps", f"GPU-3, {p.pid}\nGPU-3, {other.pid}\n")
        assert acquire(job, "3", no=2)[0] == "GPU="                                             # somebody else is there too
        put(job.w / "apps", f"GPU-3, {other.pid}\n")
        assert acquire(job, "3", no=2)[0] == "GPU="
        put(job.w / "scratch/lift24/loan/loan/reservation.pid", f"{other.pid}\n")
        assert acquire(job, "3", no=2)[0] == "GPU="                                             # a process without the placeholder's mark
        put(job.w / "scratch/lift24/loan/loan/reservation.pid", f"{p.pid}\n")
        put(job.w / "used1", "900"), put(job.w / "apps", f"GPU-1, {p.pid}\n")
        assert acquire(job, "1", no=2)[0] == "GPU="                                             # only on GPUs 3 to 6
        assert job.run("prepare", gpus="3 0").returncode == 0 and {re.search(r"gpu=(\d)", x).group(1) for x in job.lines("preds")} <= {"0", "3"}
        assert len(job.lines("dry ")) == 2 and all("gpu=0 " in x for x in job.lines("dry "))                             # they take the whole one
    finally:
        for x in (p, other):
            x.stdin.close()
            x.wait()


@pytest.mark.parametrize("no", [3, 2])
def test_job_changes_only_names_and_places_in_the_functions_that_scored_x3(job, no):
    src = f"SCORE_MOE_TEST=1 source {job.w}/scratch/coordinator/jobs/score_moe.sh sets; "
    new = f'SCORE_L24_TEST=1; source {job.job}; L24_T=T{no}; L24_RUN={RUN[no]}; L24_PKG=/p; L24_EARLY=""; GPUS=0; DEADLINE=x; l24_load sets; '
    show = "declare -f predict preds_complete set_files predict_sets judge_stage judge mode_dryrun dev_look look_lines dev_line gpu_run code_ok"
    a, b = (subprocess.run(["bash", "-c", s + show], capture_output=True, text=True, check=True).stdout for s in (src, new))
    take = "    l24_take || { \n        gpu_release;\n        return 1\n    };\n"
    assert b.count(take + '    dev_line "MOE-DEV-LOOK-START') == 1 and b.count("l24_take") == 1
    case = '        covcheck_v1)\n            echo "$MSV/$s/items.jsonl $MSV/$s/items_f2.jsonl - - official_$s -"\n        ;;\n'
    assert b.count(case) == 1
    b = b.replace(take, "").replace(case, "")
    for x, y in ((f"{job.w}/eval_moe)", f"{job.w}/eval_l24/*)"), ("tools/moe/score_moe.sh", "tools/l24/score_l24.sh"), ("$GD/X/", f"$GD/{RUN[no]}/"), ("cand=X run", f"cand=T{no} run"), (" cand=X ", f" cand=T{no} "),
                 ('"X: ', f'"T{no}: '), ("ABORT: X: ", f"ABORT: T{no}: "), ("$C/$X/export", "$L24_PKG"), ("new_v9_ext6 | unseen_v92)", "new_v9_ext6 | new_v9_ext7 | unseen_v92)"),
                 # a run: its own folder and log, on a GPU that its worker already holds; the engine's exit code is kept for the record
                 ("$L/eval_moe_${R}_$S.log", "$MOE/$R/$S.log"), ('    gpu_acquire "$R $S" || return 1;\n', "    :;\n"),
                 ('    rc=$?;\n    gpu_release;\n    if [ $rc = 124 ]', '    rc=$?;\n    L24_RC=$rc;\n    if [ $rc = 124 ]'),
                 # the judge's log without its count of right answers
                 (') > "$d/judge.log" 2>&1;', ") 2>&1 | sed -u '/^judged [0-9]*; /d' > \"$d/judge.log\";")):
        assert a.count(x) >= 1, x
        a = a.replace(x, y)
    assert a == b and len(a) > 5000


@pytest.mark.parametrize("no", [3, 2])
def test_the_jobs_look_lines_are_what_the_gate_reads(job, monkeypatch, no):
    assert job.run("decide", no=no).returncode == 0
    monkeypatch.setattr(v, "DEV_ACCESS_LOG", job.w / "logs/dev_access.log")
    lines = [x for _, x in g.look_lines(g.TRACKS[no])]
    assert g.look_lines(g.TRACKS[5 - no]) == [] and [x.split()[0] for x in lines] == ["MOE-DEV-LOOK-START", "MOE-DEV-LOOK-END"]
    assert lines[0].endswith(f" run={RUN[no]} prelook_sha256={sha(job.w / f'eval_l24/gate/T{no}/{RUN[no]}/prelook.json')}")
    assert lines[1].endswith(f" run={RUN[no]} rc=0 aggregate_sha256={sha(job.w / 'logs/dev_scores' / (RUN[no] + v.DEV_TAG + '.json'))}")


def test_the_gate_knows_every_place_the_job_writes(job):
    """The prediction folders of the job are those the gate reads, for every set."""
    sh = f'SCORE_L24_TEST=1; source {job.job}; L24_T=T3; L24_RUN=x; L24_PKG=/p; L24_EARLY=""; GPUS=0; DEADLINE=x; l24_load sets; for s in {" ".join(g.SETS)}; do set_files $s; done'
    out = [x.split() for x in subprocess.run(["bash", "-c", sh], capture_output=True, text=True, check=True).stdout.splitlines()]
    assert sorted((x[4], x[5].replace("-", "")) for x in out) == sorted((x.dirs[0], x.dirs[1] or "") for x in g.SETS.values())
    real = {x: str(g.MSV / x) for y in g.SETS.values() for x in y.filtered if x}
    got = [x.replace(str(job.w / "msv"), str(g.MSV)) for y in out for x in (y[1], y[3]) if x != "-" and "m1" not in x]
    assert sorted(got) == sorted(x for x in real.values() if "m1" not in x)


# --- with the gate's own books ------------------------------------------------------------------------------------------------------
REAL_GATE = """import json, sys
sys.dont_write_bytecode = True
sys.path.insert(0, "@HERE@")
import l24_gate as g
from pathlib import Path
W, no = Path("@W@"), int(sys.argv[sys.argv.index("--track") + 1])
t = g.TRACKS[no]
g.ROOT = W / "eval_l24"
pins = {f"ITEMS_{s.upper()}_P{i}": f"{'0' * 64}  {W / 'm1.jsonl' if s == 'm1' else W / 'msv' / f}" for s, x in g.SETS.items() for i, f in enumerate(x.filtered, 1) if f}
pins["REFERENCE_FREEZE"] = "0" * 64 + "  made up"
g.require = lambda stage, t, early=False: (dict(pins), None)
g.history_pairs = lambda: []
g.reference_package = lambda t, pins: {"dir": f"{W}/refpkg{no}", "files": g.file_hashes(W / f"refpkg{no}")}
c = {"run": f"l24_t{no}_new", "package": {"dir": f"{W}/pkg{no}", "files": g.file_hashes(W / f"pkg{no}")}}
g.begun = lambda a, t: (dict(pins), c, "0", {"scoring": {"candidate": c, "written_at": "2026-12-25T00:00:00+01:00"}})
f = g.ROOT / "gate" / t.name / c["run"] / "scoring.json"
if f.parent.is_dir() and not f.is_file() or f.is_file() and f.read_text() == "{}\\n":
    f.write_text(json.dumps({"X": c["run"], "written_at": "2026-12-25T00:00:00+01:00", "candidate": c, "pins": pins}))
sys.exit(g.main(sys.argv[1:]))
"""


@pytest.mark.parametrize("no", [3, 2])
def test_the_job_and_the_gates_own_books_fit(job, no, monkeypatch):
    put(job.w / "real_gate.py", REAL_GATE.replace("@HERE@", str(HERE)).replace("@W@", str(job.w)))
    for n in (3, 2):                                                          # the gate wants weights in a package
        for p in ("pkg", "refpkg"):
            put(job.w / f"{p}{n}/model.safetensors", f"{p}{n}")
    put(job.w / "mode", "fail1 preds"), put(job.w / "slow", "1.1")             # the records' times are in whole seconds
    r = job.run("sets", no=no, gpus="0 1 2 3 4 5 6 7")
    assert r.returncode == 0, job.log("sets", no) + r.stdout
    monkeypatch.setattr(g, "ROOT", job.w / "eval_l24")
    models = [g.Model(m, {"dir": f"{job.w}/{p}{no}", "files": g.file_hashes(job.w / f"{p}{no}")}, "2026-12-25T00:00:00+01:00") for m, p in ((RUN[no], "pkg"), (REF[no], "refpkg"))]
    a, b = g.runs_of_both(*models)                                             # every record holds against its files, logs and times
    assert set(a) == set(b) == set(g.UNITS) and {x["gpu"] for y in (a, b) for x in y.values()} == set(range(8)) and {x["gpu_memory_setting"] for x in a.values()} == {"0.85"}
    again = g.made_again(REF[no])
    assert len(again) == 1 and again[0]["why"] == "exit code 5" and [u for u, x in b.items() if x["made_again_after"]] == [(again[0]["run"], again[0]["set"])]
    with pytest.raises(g.Refused, match="has more than the runs"):
        (job.w / "eval_l24" / RUN[no] / "r4").mkdir()
        g.runs_of_both(*models)


def test_a_stopped_job_leaves_the_gates_books_in_order(job, monkeypatch):
    put(job.w / "real_gate.py", REAL_GATE.replace("@HERE@", str(HERE)).replace("@W@", str(job.w)))
    put(job.w / "refpkg3/model.safetensors", "x"), put(job.w / "pkg3/model.safetensors", "y"), put(job.w / "slow", "20")
    p = job.run("reference", gpus="0 1", wait=False)
    while len(job.calls()) < 2:
        time.sleep(0.05)
    time.sleep(0.3)
    p.send_signal(signal.SIGTERM), p.communicate(timeout=30)
    monkeypatch.setattr(g, "ROOT", job.w / "eval_l24")
    assert p.returncode == 143 and [x["exit_code"] for x in g.made_again(REF[3])] == [143, 143] and not list((g.ROOT / REF[3]).glob("*/*.running.json")) and len(g.open_runs(REF[3])) == 27
    put(job.w / "slow", "0")
    assert job.run("reference", gpus="0 1 2 3 4 5 6 7").returncode == 0 and g.open_runs(REF[3]) == []
