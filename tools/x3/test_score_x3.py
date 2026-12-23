"""Tests of score_x3.sh on fakes only: no model, no GPU, no dev file. The job is a copy whose roots point into the test's folder, on a copy
of the pinned score_moe.sh, with stubs for uv (every model and gate call), nvidia-smi and sleep.

  uv run --project /home/prachh/v/mmbu-moe --no-sync python -m pytest -q -p no:cacheprovider tools/x3/test_score_x3.py   (environment as in test_x3.py)
"""
import fcntl
import re
import subprocess
import time
import os
from pathlib import Path

import pytest
from test_x3 import U, X2, g, put, sha, v

HERE = Path(__file__).resolve().parent
RUN = g.x3_run(g.K)
NAMES = {"X3": RUN, "U": U}

# --- the job -----------------------------------------------------------------------------------------------------------------
REAL_W, REAL_MOE, REAL_MAIN = "/home/prachh/work/mmbu", "/home/prachh/v/mmbu-moe", "/home/prachh/v/mmbu"
UV = r'''#!/bin/bash
W=@W@; a="$*"; mode=$(cat $W/mode 2>/dev/null); cand=$(sed -nE 's/.*--cand (X3|U) .*/\1/p' <<< "$a "); D=$W/eval_x3/gate/$cand; run=@RUN@; [ "$cand" != U ] || run=@U@
name=other
case "$a" in
  *x3_gate.py*) name=${a##*x3_gate.py --cand $cand }; name=gate:${name// /_}; name=${name/_--runs*/} ;;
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
  gate:begin) mkdir -p $D; echo "{\"run\": {\"run\": \"$run\"}}" > $D/scoring.json ;;
  gate:plan) echo "{\"ingredients_final\": true, \"XP\": {\"exists\": true, \"candidate\": \"$run\"}}" ;;
  gate:decide_--phase_prelook) mkdir -p $D; echo "{\"status\": \"$(cat $W/pre)\", \"X\": \"$run\", \"plan\": {\"k4_latest\": \"$(cat $W/k4)\"}}" > $D/prelook.json ;;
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


class Job:
    def __init__(self, w):
        self.w, moe, main = w, w / "moe", w / "main"
        jobs = w / "scratch/coordinator/jobs"
        for d in ("logs/dev_scores", "eval_moe/locks", "eval_v96/locks", "scratch/larger_models/locks", f"ckpt/{RUN}/export", f"ckpt/{U}/export", f"ckpt/{X2}/export", "judge_model", "bin"):
            (w / d).mkdir(parents=True)
        for f in (moe / "envs/train/env.sh", main / "envs/compat-vllm032/env.sh", *(w / f"ckpt/{x}/export/config.json" for x in (RUN, U, X2)), w / "upkg/config.json", w / "upkg/mmbu_eval.yaml",
                  w / "judge_model/config.json", w / "pkg/config.json", w / "pkg/mmbu_eval.yaml", w / "logs/dev_access.log"):
            put(f, "")
        n = 0
        for d, a, b in (("v1cu", "items_f", "items_f_f2"), *((s, "items", "items_f2") for s in ("new_v9_ext5", "new_v9_ext6", "unseen_v92", "new_v9_ext7"))):
            for raw, flt in ((a, b), ("metadata_items", "metadata_items_f2")):
                n += 1
                put(w / "msv" / d / f"{raw}.jsonl", '{"id": 0}\n' * 9), put(w / "msv" / d / f"{flt}.jsonl", '{"id": 1}\n' * n)
        m1 = put(w / "m1.jsonl", '{"id": 1}\n' * 3)
        put(moe / "tools/moe/PINS.txt", f"M1_SET=counting_m1_v1\nM1_ITEMS={'0' * 64}  {m1}\nJUDGE_SNAPSHOT={w}/judge_model\n")
        sub = lambda t: re.sub(REAL_MAIN + r"(?![\w-])", str(main), t.replace(REAL_MOE, str(moe)).replace(REAL_W, str(w)))  # noqa: E731
        real = Path(REAL_W) / "scratch/coordinator/jobs/score_moe.sh"
        mark = 'if [ "${SCORE_MOE_TEST:-0}" = 1 ]'
        text = real.read_text()
        assert text.count(mark) == 1
        old = put(jobs / "score_moe.sh", sub(text).replace(mark, "eval_frozen() { cat $W/frozen 2>/dev/null; true; }\n" + mark))   # git checks
        self.job = put(w / "x3/tools/x3/score_x3.sh", sub((HERE / "score_x3.sh").read_text()).replace(sha(real), sha(old)))
        put(w / "x3/tools/x3/PINS.txt", f"SCORE_JOB_SHA256={sha(self.job)}\nX2_RUN={X2}\nX3_PACKAGE_DIR={w}/pkg\nU_PACKAGE_DIR={w}/upkg\n")
        for name, t in (("uv", UV), ("nvidia-smi", SMI), ("sleep", "#!/bin/bash\nexit 0\n")):
            put(w / "bin" / name, t.replace("@W@", str(w)).replace("@RUN@", RUN).replace("@U@", U)).chmod(0o755)
        put(w / "pre", "LOOK_AUTHORIZED"), put(w / "k4", "2099-01-01T00:00:00+01:00")

    def run(self, mode, gpus="0", left="20000", env=None, cand="X3"):
        e = {**os.environ, "PATH": f"{self.w}/bin:{os.environ['PATH']}", "GPUS": gpus, "DEADLINE": f"@{int(time.time()) + int(left)}", **(env or {})}
        return subprocess.run(["bash", str(self.job), mode, "--cand", cand], capture_output=True, text=True, timeout=120, env=e, start_new_session=True)

    def calls(self, models_only=True):
        f = self.w / "calls"
        xs = [x.split()[0] for x in f.read_text().splitlines()] if f.exists() else []
        return [x for x in xs if not models_only or not x.startswith("gate:")]

    def log(self, mode, cand="X3"):
        f = self.w / f"logs/score_x3_{mode}_{cand}.log"
        return f.read_text() if f.exists() else ""

    def look(self, what, cand="X3"):
        return (self.w / "logs/dev_access.log").read_text().count(f"\ttools/x3/score_x3.sh\tMOE-DEV-LOOK-{what} cand={cand} run={NAMES[cand]} ")


@pytest.fixture
def job(tmp_path):
    return Job(tmp_path)


LOOK = ["dev:infer", "dev:judge", "dev:judge-meta", "dev:score"]


@pytest.mark.parametrize("cand", ["X3", "U"])
def test_job_scores_every_set_once_into_eval_x3_and_resumes_after_a_crash(job, cand):
    run = NAMES[cand]
    put(job.w / "mode", "crash preds")
    assert job.run("sets", cand=cand).returncode != 0 and job.calls() == ["preds"]
    r = job.run("sets", cand=cand)
    assert r.returncode == 0, job.log("sets", cand)
    # the crashed one again, the rest of the bars' sets and their judge; then the seven new datasets for the candidate and X2
    assert job.calls() == ["preds"] * 6 + ["judge"] + ["preds"] * 2 + ["judge"]
    c = (job.w / "calls").read_text()
    calls = [x for x in c.splitlines() if x.startswith("preds")]
    assert all("--gpu-mem 0.92" in x for x in calls) and all(f"--model {job.w}/ckpt/{run}/export" in x for x in calls[:-1])
    assert f"--model {job.w}/ckpt/{X2}/export" in calls[-1] and "new_v9_ext7" in calls[-1] and "new_v9_ext7" in calls[-2] and not any("ext7" in x for x in calls[:-2])
    assert c.index("gate:check-pins_--for_score") < c.index("gate:begin") < c.index("preds") and c.count(f"--cand {cand} ") == c.count("x3_gate.py")
    assert not any((job.w / "eval_moe").glob("*_*")) and len(list((job.w / "eval_x3" / run).glob("official_*/preds.jsonl"))) == 11
    assert sorted(x.name for x in (job.w / "eval_x3" / X2).iterdir()) == ["official_new_v9_ext7", "official_new_v9_ext7_meta"]
    assert job.run("sets", cand=cand).returncode == 0 and job.calls().count("preds") == 8                                 # nothing repeated


def test_a_failure_on_the_reported_set_stops_nothing(job):
    (job.w / "msv/new_v9_ext7/items_f2.jsonl").write_text("")                                      # its predictions can never be complete
    (job.w / f"ckpt/{X2}/export/config.json").unlink()
    r = job.run("sets")
    assert r.returncode == 0 and "the sets of the bars are complete" in job.log("sets") and "new_v9_ext7 is incomplete (reported only" in job.log("sets")


def test_job_takes_the_candidates_own_package_and_needs_a_candidate(job):
    assert job.run("dryrun", cand="U").returncode == 0, job.log("dryrun", "U")
    assert (job.w / "eval_x3" / U / "package.txt").read_text().strip() == f"{job.w}/upkg" and not (job.w / "eval_x3" / RUN).exists()
    n = len(job.calls(False))
    for a in (["sets"], ["sets", "--cand"], ["sets", "--cand", "X2"], ["sets", "X3"], ["sets", "--cand", "X3", "x"], ["--cand", "X3", "sets"], []):
        r = subprocess.run(["bash", str(job.job), *a], capture_output=True, text=True, env={**os.environ, "PATH": f"{job.w}/bin:{os.environ['PATH']}", "GPUS": "0", "DEADLINE": "@9999999999"})
        assert r.returncode == 2 and "usage" in r.stdout and len(job.calls(False)) == n


def test_the_job_takes_no_second_look_for_the_other_candidate(job):
    """The gate refuses it; should an authorization of U exist all the same, the job sees X3's look and starts nothing."""
    assert job.run("decide").returncode == 0 and job.calls() == LOOK
    job.run("decide", cand="U")
    assert job.calls() == LOOK and job.look("START", "U") == 0 and "its dev look was taken already" in job.log("decide", "U")


def test_u_takes_the_look_under_its_own_name(job):
    assert job.run("decide", cand="U").returncode == 0, job.log("decide", "U")
    assert job.calls() == LOOK and job.look("START", "U") == job.look("END", "U") == 1 and job.look("START") == 0 and "U DECIDED: PASSED" in job.log("decide", "U")
    assert f"--model {job.w}/ckpt/{U}/export --run {U} " in (job.w / "calls").read_text()


def test_job_runs_nothing_when_the_gate_or_a_pin_refuses(job):
    for mode, name in (("fail gate:check-pins_--for_score", "sets"), ("fail gate:begin", "sets"), ("fail gate:check-pins_--for_decide", "dryrun"),
                       ("fail gate:check-pins_--for_decide", "decide")):
        put(job.w / "mode", mode)
        assert job.run(name).returncode == 2 and job.calls() == []
    (job.w / "mode").unlink()
    put(job.job, job.job.read_text() + "# edited\n")                                       # not the pinned job
    assert job.run("sets").returncode == 2 and job.calls() == []
    put(job.w / "scratch/coordinator/jobs/score_moe.sh", "echo other")                       # not the job that scored X
    r = job.run("sets")
    assert r.returncode == 2 and "not the job that scored X and X2" in r.stdout


def test_job_dry_runs_at_both_utilizations(job):
    assert job.run("dryrun").returncode == 0, job.log("dryrun")
    c = [x for x in (job.w / "calls").read_text().splitlines() if x.startswith("dry ")]
    assert [re.search(r"--gpu-mem (\S+)", x).group(1) for x in c] == ["0.92", "0.90"]
    d = job.w / "eval_x3" / RUN
    assert (d / "package.txt").read_text().strip() == f"{job.w}/pkg" and (d / "dry_run_0.90/moe_kernel.txt").read_text().strip()


def test_job_takes_one_look_only_after_the_authorization(job):
    r = job.run("decide")
    assert r.returncode == 0, job.log("decide")
    assert job.calls() == LOOK and job.look("START") == job.look("END") == 1
    assert job.calls(False) == ["gate:check-pins_--for_decide", "gate:decide_--phase_prelook", "gate:verify", *LOOK, "gate:decide_--phase_final"]
    assert "X3 DECIDED: PASSED" in job.log("decide") and "DEVNUMBER" not in job.log("decide") + r.stdout + r.stderr
    assert job.run("decide").returncode == 0 and job.calls() == LOOK                             # decided: nothing again


@pytest.mark.parametrize("status", ["NOT_PASSED", "ABANDONED"])
def test_job_takes_no_look_without_authorization(job, status):
    put(job.w / "pre", status)
    assert job.run("decide").returncode == 0 and job.calls() == [] and f"X3 DECIDED: {status}" in job.log("decide")
    assert (job.w / "logs/dev_access.log").read_text() == ""


@pytest.mark.parametrize("mode", ["fail gate:decide_--phase_prelook", "fail gate:verify"])
def test_job_takes_no_look_when_the_gate_refuses(job, mode):
    put(job.w / "mode", mode)
    assert job.run("decide").returncode == 1 and job.calls() == [] and job.look("START") == 0


@pytest.mark.parametrize("mode,ends", [("crash dev:infer", 0), ("crash dev:score", 0), ("fail dev:judge", 1)])
def test_job_never_repeats_a_broken_look(job, mode, ends):
    put(job.w / "mode", mode)
    assert job.run("decide").returncode != 0
    n = len(job.calls())
    (job.w / "mode").unlink(missing_ok=True)
    job.run("decide")
    assert len(job.calls()) == n and job.look("START") == 1 and job.look("END") == ends
    if not ends:
        assert "ABORT: X3: a dev look started and did not finish" in job.log("decide")
        assert not (job.w / "eval_x3/gate/X3/final.json").exists()


@pytest.mark.parametrize("mode", ["crash gate:verify", "crash gate:decide_--phase_final"])
def test_job_resumes_between_the_steps_of_the_decision(job, mode):
    put(job.w / "mode", mode)
    assert job.run("decide").returncode != 0
    assert job.run("decide").returncode == 0 and job.calls() == LOOK and job.look("START") == job.look("END") == 1
    assert "X3 DECIDED: PASSED" in job.log("decide")
    assert job.calls(False).count("gate:verify") == (2 if "verify" in mode else 1)                # never after the look: it would refuse


def test_job_takes_no_look_after_the_cutoff_or_without_time(job):
    put(job.w / "k4", "2026-01-01T00:00:00+01:00")
    assert job.run("decide").returncode == 0 and job.calls() == []                              # the gate then records ABANDONED
    for f in (job.w / "eval_x3/gate/X3").iterdir():
        f.unlink()
    put(job.w / "k4", "2099-01-01T00:00:00+01:00")
    assert job.run("decide", left="14000").returncode == 1 and job.calls() == []


@pytest.mark.parametrize("gpus,left", [("3", "9000"), ("0 6", "9000"), ("", "9000"), ("0", "-5")])
def test_job_refuses_other_gpus_and_missing_deadlines(job, gpus, left):
    assert job.run("sets", gpus=gpus, left=left).returncode == 2
    assert job.run("sets", env={"DEADLINE": ""}).returncode == 2 and job.calls(False) == []


def acquire(job, gpus, hold=()):
    fs = [open(put(job.w / h, "") if not (job.w / h).exists() else job.w / h, "a") for h in hold]
    for f in fs:
        fcntl.flock(f, fcntl.LOCK_EX)
    sh = (f'SCORE_X3_TEST=1 X3_CAND=X3; source {job.job}; GPUS="{gpus}"; DEADLINE=$(date -Is -d "+20 minutes"); x3_load sets; deadlines_ok >/dev/null; '
          'n=0; sleep() { n=$((n + 1)); [ $1 != 120 ] || DL0=1; }; gpu_acquire t 900; echo "GPU=$GPU naps=$n"; '
          f'for f in {job.w}/scratch/larger_models/locks/gpu1.lock {job.w}/eval_v96/locks/gpu1.lock; do [ -e $f ] && {{ flock -n $f true && echo free || echo held; }}; done')
    r = subprocess.run(["bash", "-c", sh], capture_output=True, text=True, timeout=60, env={**os.environ, "PATH": f"{job.w}/bin:{os.environ['PATH']}"})
    for f in fs:
        f.close()
    return r.stdout.split()


def test_job_holds_every_lock_of_an_empty_gpu(job):
    put(job.w / "eval_v96/locks/gpu1.lock", "")
    assert acquire(job, "1") == ["GPU=1", "naps=2", "held", "held"]                              # 3 checks, a minute apart
    assert acquire(job, "0", ["eval_moe/locks/gpu0.lock"])[0] == "GPU="
    assert acquire(job, "1", ["eval_v96/locks/gpu1.lock"])[0] == "GPU="
    assert acquire(job, "1 2", ["scratch/larger_models/locks/gpu1.lock"])[0] == "GPU=2"
    put(job.w / "used2", "1500")
    assert acquire(job, "2")[0] == "GPU="                                                       # memory in use
    put(job.w / "apps", "GPU-7, 4242\n")
    assert acquire(job, "7")[0] == "GPU=" and acquire(job, "1")[0] == "GPU=1"                      # a process on 7 only
    put(job.w / "apps_fail", "")
    assert acquire(job, "1")[0] == "GPU="                                                       # a failed query is not empty


def test_job_changes_only_the_names_in_the_functions_that_scored_x(job):
    src = f"SCORE_MOE_TEST=1 source {job.w}/scratch/coordinator/jobs/score_moe.sh sets; "
    new = f"SCORE_X3_TEST=1 X3_CAND=X3; source {job.job}; GPUS=0; DEADLINE=x; x3_load sets; "
    show = "declare -f predict preds_complete set_files predict_sets judge_stage judge mode_dryrun dev_look look_lines dev_line gpu_run code_ok"
    a, b = (subprocess.run(["bash", "-c", s + show], capture_output=True, text=True, check=True).stdout for s in (src, new))
    for x, y in ((f"{job.w}/eval_moe)", f"{job.w}/eval_x3)"), ("tools/moe/score_moe.sh", "tools/x3/score_x3.sh"), ("$GD/X/", "$GD/X3/"), ("cand=X run", "cand=X3 run"),
                 (' cand=X ', ' cand='), ('"X: ', '"X3: '), ("ABORT: X: ", "ABORT: X3: "), ("new_v9_ext6 | unseen_v92)", "new_v9_ext6 | unseen_v92 | new_v9_ext7)")):
        a = a.replace(x, y)
    assert a == b and len(a) > 5000


def test_the_jobs_look_lines_are_what_the_gate_reads(job, monkeypatch):
    assert job.run("decide").returncode == 0
    monkeypatch.setattr(v, "DEV_ACCESS_LOG", job.w / "logs/dev_access.log")
    lines = [x for _, x in g.look_lines()]
    assert [x.split()[0] for x in lines] == ["MOE-DEV-LOOK-START", "MOE-DEV-LOOK-END"] and all(x.split()[1] == "cand=X3" for x in lines)
    assert lines[0].endswith(f" run={RUN} prelook_sha256={sha(job.w / 'eval_x3/gate/X3/prelook.json')}")
    assert lines[1].endswith(f" run={RUN} rc=0 aggregate_sha256={sha(job.w / 'logs/dev_scores' / (RUN + v.DEV_TAG + '.json'))}")
