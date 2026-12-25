"""Tests of score_l24.sh on fakes only: no model, no GPU, no dev file. The job is a copy whose roots point into the test's folder, on a copy
of the pinned score_moe.sh, with stubs for uv (every model and gate call), nvidia-smi and sleep.

  uv run --project /home/prachh/v/mmbu-moe --no-sync python -m pytest -q -p no:cacheprovider tools/l24/test_score_l24.py   (environment as in test_l24.py)
"""
import fcntl
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from test_l24 import RUN, g, put, sha, v

HERE = Path(__file__).resolve().parent
REAL_W, REAL_MOE, REAL_MAIN = "/home/prachh/work/mmbu", "/home/prachh/v/mmbu-moe", "/home/prachh/v/mmbu"
UV = r'''#!/bin/bash
W=@W@; a="$*"; mode=$(cat $W/mode 2>/dev/null); t=$(sed -nE 's/.*--track ([32]) .*/\1/p' <<< "$a "); run=l24_t${t}_new; D=$W/eval_l24/gate/T$t/$run
name=other
case "$a" in
  *l24_gate.py*) name=${a##*--track $t }; name=${name#--before-approval }; name=gate:${name// /_}; name=${name/_--run*/} ;;
  *run_official*) name=preds ;; *run_local_judge*) name=judge ;; *package.dry_run*) name=dry ;;
  *dev_score*) name=dev:$(sed -E 's/.*--snapshot [0-9a-f]{40} ([a-z-]+) .*/\1/' <<< "$a") ;;
esac
echo "$name gpu=$CUDA_VISIBLE_DEVICES $a" >> $W/calls
if [ "$mode" = "crash $name" ]; then rm $W/mode; pkill -9 -s "$(ps -o sid= $$ | tr -d ' ')"; fi
[ "$mode" = "fail $name" ] && exit 5
arg() { sed -E "s/.* --$1 ([^ ]+).*/\1/" <<< "$a "; }
case $name in
  preds) for k in items:out meta-items:meta-out; do
           case "$a" in *" --${k%:*} "*) ;; *) continue ;; esac
           i=$(arg ${k%:*}); f=${i%items.jsonl}items_f2.jsonl; [ -e "$f" ] || f=${i%.jsonl}_f2.jsonl; [ -e "$f" ] || f=$i; cp "$f" "$(arg ${k#*:})"
         done ;;
  judge) cp "$(arg requests)" "$(arg out)" ;;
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
SETS = ["v1cu/items_f", "unseen_v92/items", "covcheck_v1/items", "new_v9_ext5/items", "new_v9_ext6/items", "new_v9_ext7/items", "m1"]


class Job:
    def __init__(self, w):
        self.w, moe, main = w, w / "moe", w / "main"
        jobs = w / "scratch/coordinator/jobs"
        for d in ("logs/dev_scores", "eval_moe/locks", "eval_v96/locks", "scratch/larger_models/locks", "scratch/lift24/full/locks", "scratch/lift24/loan/loan", "judge_model", "bin"):
            (w / d).mkdir(parents=True)
        for f in (moe / "envs/train/env.sh", main / "envs/compat-vllm032/env.sh", w / "judge_model/config.json", w / "logs/dev_access.log",
                  *(w / f"pkg{n}" / x for n in (3, 2) for x in ("config.json", "mmbu_eval.yaml"))):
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
            put(w / "bin" / name, t.replace("@W@", str(w))).chmod(0o755)
        put(w / "pre", "LOOK_AUTHORIZED"), put(w / "k4", "2099-01-01T00:00:00+01:00")

    def env(self, **kw):
        return {**os.environ, "PATH": f"{self.w}/bin:{os.environ['PATH']}", **kw}

    def run(self, mode, *more, no=3, gpus="0", left="20000", **env):
        e = self.env(GPUS=gpus, DEADLINE=f"@{int(time.time()) + int(left)}", **env)
        return subprocess.run(["bash", str(self.job), mode, "--track", str(no), *more], capture_output=True, text=True, timeout=120, env=e, start_new_session=True)

    def calls(self, models_only=True):
        f = self.w / "calls"
        xs = [x.split()[0] for x in f.read_text().splitlines()] if f.exists() else []
        return [x for x in xs if not models_only or not x.startswith("gate:")]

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


@pytest.mark.parametrize("no,mem", [(3, "0.92"), (2, "0.85")])
def test_the_package_answers_every_set_once_and_a_crash_is_resumed(job, no, mem):
    put(job.w / "mode", "crash preds")
    assert job.run("sets", no=no).returncode != 0 and job.calls() == ["preds"]
    r = job.run("sets", no=no)
    assert r.returncode == 0, job.log("sets", no)
    assert job.calls() == ["preds"] * 8 + ["judge"] and "OWN SET TABLE" in r.stdout and "OWN SET TABLE" in job.log("sets", no)
    calls = job.lines("preds")
    assert all(f"--gpu-mem {mem}" in x and f"--model {job.w}/pkg{no} " in x for x in calls)
    assert [next(s for s in SETS if s in x) for x in calls[1:]] == SETS                     # the crashed one first, again
    order = [x for x in job.calls(False) if x.startswith("gate:")][-4:]
    assert order == ["gate:check-pins_--for_score", "gate:begin", "gate:pending", "gate:report"] and all(f"--track {no} " in x for x in job.lines("gate:"))
    assert not any((job.w / "eval_moe").glob("*_*")) and len(list((job.w / "eval_l24" / RUN[no]).glob("official_*/preds.jsonl"))) == 12
    assert len(list((job.w / f"eval_l24/judge/T{no}").glob("S_*/verdicts.jsonl"))) == 1
    assert job.run("sets", no=no).returncode == 0 and job.calls().count("preds") == 8                                            # nothing repeated


def test_the_gate_is_told_when_the_approval_is_still_missing(job):
    assert job.run("prepare", "--before-approval").returncode == 0, job.log("prepare")
    assert all("--track 3 --before-approval " in x for x in job.lines("gate:")) and job.calls() == ["preds"] * 7 + ["judge"] + ["dry"] * 2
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
              ["look", "--track", "3"]):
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
    for mode, name in (("fail gate:check-pins_--for_score", "sets"), ("fail gate:begin", "sets"), ("fail gate:check-pins_--for_score", "dryrun"), ("fail gate:check-pins_--for_decide", "decide")):
        put(job.w / "mode", mode)
        assert job.run(name).returncode == 2 and job.calls() == []
    (job.w / "mode").unlink()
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
    assert job.run("prepare").returncode == 0 and job.calls().count("preds") == 7 and job.calls().count("dry") == 2


def test_changed_scoring_code_stops_every_model_step(job):
    put(job.w / "frozen", "eval/ is not as pinned")
    for mode in ("sets", "dryrun", "decide"):
        assert job.run(mode).returncode == 1 and job.calls() == []
    assert job.look("START") == 0 and "gate:take-look" not in job.calls(False)


@pytest.mark.parametrize("no,mem", [(3, "0.92"), (2, "0.85")])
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
        assert acquire(job, "3", no=2)[:2] == ["GPU=3", "naps=2"]
        assert acquire(job, "3")[0] == "GPU=" and acquire(job, "3", no=2, before='mode_dryrun() { :; }; l24_dryrun;')[0] == "GPU="      # 0.92 needs a whole GPU
        for no, mode, ok in ((3, "sets", 0), (3, "dryrun", 0), (3, "decide", 0), (2, "dryrun", 0), (2, "prepare", 0)):
            r = job.run(mode, no=no, gpus="3 6")
            assert r.returncode == 2 and "needs a whole GPU" in r.stdout and job.calls(False) == []                      # said at once, not after hours of waiting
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
        assert job.run("prepare", gpus="3 0").returncode == 0 and all("gpu=0 " in x for x in job.lines("preds") + job.lines("dry "))      # it takes the whole one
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
    for x, y in ((f"{job.w}/eval_moe)", f"{job.w}/eval_l24)"), ("tools/moe/score_moe.sh", "tools/l24/score_l24.sh"), ("$GD/X/", f"$GD/{RUN[no]}/"), ("cand=X run", f"cand=T{no} run"), (" cand=X ", f" cand=T{no} "),
                 ('"X: ', f'"T{no}: '), ("ABORT: X: ", f"ABORT: T{no}: "), ("$C/$X/export", "$L24_PKG"), ("new_v9_ext6 | unseen_v92)", "new_v9_ext6 | new_v9_ext7 | unseen_v92)")):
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
    sh = f'SCORE_L24_TEST=1; source {job.job}; L24_T=T3; L24_RUN=x; L24_PKG=/p; L24_EARLY=""; GPUS=0; DEADLINE=x; l24_load sets; for s in $L24_SETS; do set_files $s; done'
    out = [x.split() for x in subprocess.run(["bash", "-c", sh], capture_output=True, text=True, check=True).stdout.splitlines()]
    assert sorted((x[4], x[5].replace("-", "")) for x in out) == sorted((x.dirs[0], x.dirs[1] or "") for x in g.SETS.values())
    real = {x: str(g.MSV / x) for y in g.SETS.values() for x in y.filtered if x}
    got = [x.replace(str(job.w / "msv"), str(g.MSV)) for y in out for x in (y[1], y[3]) if x != "-" and "m1" not in x]
    assert sorted(got) == sorted(x for x in real.values() if "m1" not in x)
