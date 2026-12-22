"""tools/v96/make_chain_v96.sh and the training chains it generates, in TEST mode: fake data, dummy training and export
commands, a fake nvidia-smi and a fake clock that the chain's own sleeps advance. No GPU, no real path is written."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BASE = Path("/home/prachh/work/tmp/claude-1004/v96_stage2")
N3 = ["sft_t3_08b_v96a"] + [f"sft_t3_08b_v96a_d{i}" for i in range(2, 8)]
N2 = "sft_t2_9b_v96a_mlp"
pytestmark = pytest.mark.skipif(not Path("/home/prachh/work/tmp").is_dir() or not shutil.which("jq"),
                                reason="needs the project's temporary folder and jq")

STUBS = {
    "uv": "exit 0",
    "pgrep": "exit 1",
    "df": 'echo Avail; echo "$(cat "$V96_TEST_ROOT/free_gb" 2>/dev/null || echo 1000)G"',
    # long waits run <speed> times faster than the short ones, so that a day passes in seconds
    "sleep": """
s=${1%.*}; [ "$s" -lt 300 ] || s=$((s * $(cat "$V96_TEST_ROOT/speed")))
exec 5>>"$V96_TEST_ROOT/clock.lock"; flock 5; t=$(($(cat "$V96_TEST_NOW") + s)); echo $t > "$V96_TEST_NOW.$$"; mv "$V96_TEST_NOW.$$" "$V96_TEST_NOW"
exec 5>&-; /bin/sleep 0.03""",
    "nvidia-smi": """
case "$*" in *memory.used*) cat "$V96_TEST_ROOT/gpu$2.mem" 2>/dev/null || echo 0 ;; *--query-gpu=uuid*) echo "GPU-$2" ;;
  *compute-apps*) cat "$V96_TEST_ROOT/apps" 2>/dev/null ;; esac; exit 0""",
    # the dummy training: <run>.<attempt> or <run> in behave/ says what it does; 'ok' trains hours/<gpu count> fake hours
    "sft.sh": r"""
M=$1; G=$2; D=$3; R=$4; T=$V96_TEST_ROOT; O=$T/ckpt/$R; n=$(ls -d $O/v* 2>/dev/null | wc -l); mkdir -p $O
echo "$R|$(cat $V96_TEST_NOW)|SEED=$SEED DATA_SEED=$DATA_SEED TRAINABLE=$TRAINABLE SAVE_STEPS=$SAVE_STEPS PORT=$MASTER_PORT|$*" >> $T/calls
echo training > $T/logs/sft_$R.log
b=$(cat $T/behave/$R.$((n+1)) 2>/dev/null || cat $T/behave/$R 2>/dev/null || echo ok); V=$O/v$n-x; mkdir -p $V
ck() { mkdir -p $V/checkpoint-$1/global_step$1; echo "{\"global_step\": $1, \"max_steps\": 100}" > $V/checkpoint-$1/trainer_state.json; }
case $b in
  fail) exit 1 ;;
  fail_ck) ck 50; mkdir -p $V/checkpoint-60; exit 1 ;;
  hang) setsid /bin/sleep 600 & echo $! > $T/hang.$R; ck 50; /bin/sleep 600 ;;
esac
end=$(($(cat $V96_TEST_NOW) + $(cat $T/hours) * 3600)); while [ $(cat $V96_TEST_NOW) -lt $end ]; do /bin/sleep 0.05; done
ck 100; echo '{"train_runtime": 1.0, "global_step/max_steps": "100/100"}' > $V/logging.jsonl
[ $b = nofp32 ] || touch $V/checkpoint-100/fp32_overrides.safetensors""",
    "fp32": 'touch "$1/fp32_overrides.safetensors"; echo "$1" >> "$V96_TEST_ROOT/fp32_calls"',
    "export": r"""
while [ $# -gt 1 ]; do case $1 in --checkpoint) K=$2 ;; --out) O=$2 ;; --sibling) S=$2 ;; --track) T=$2 ;; esac; shift 2; done
R=$(basename $(dirname $O)); echo "$R $K $S $T" >> $V96_TEST_ROOT/exports; mkdir -p $O
if [ -e $V96_TEST_ROOT/behave/$R.export_fails ]; then rm $V96_TEST_ROOT/behave/$R.export_fails; echo '"ok": false'; exit 1; fi
echo '{}' > $O/config.json; echo '{"ok": true}'""",
}
COPIED = ["train/sft.sh", "train/trainable_args.sh", "package/export.py", "package/fp32_from_zero.py",
          "package/safetensors_io.py", "package/param_count.py", "data_engine/guard.py", "envs/train/env.sh",
          "envs/train/uv.lock", "pyproject.toml", "uv.lock", "tools/v96/v96_gpu.sh", "tools/v96/make_chain_v96.sh",
          "tools/v96/make_chain_n2.sh", "tools/v96/make_chain_n3.sh"]


def epoch(day: int, hour: float) -> int:
    return int(dt.datetime(2026, 12, day, tzinfo=dt.timezone(dt.timedelta(hours=1))).timestamp() + hour * 3600)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class World:
    """A fake V96_TEST_ROOT with a small repository, the frozen data, the stubs and the clock."""

    def __init__(self, root: Path, now: int, verified: str = "2026-12-23T02:00:00+01:00"):
        self.root, self.W, self.repo = root, root, root / "repo"
        self.procs: list[subprocess.Popen] = []
        for d in ("bin", "behave", "logs", "sft/v96a", "scratch/v96_prep/round", "ckpt",
                  "eval_moe/gate/X", "eval_v96/state", "eval_v96/gate/N2", "main/envs/train/.venv"):
            (root / d).mkdir(parents=True)
        for name, body in STUBS.items():
            (root / "bin" / name).write_text("#!/bin/bash\n" + body.strip() + "\n")
            (root / "bin" / name).chmod(0o755)
        for name, v in (("now", now), ("speed", 12), ("hours", 8)):
            (root / name).write_text(f"{v}\n")
        shutil.copy(REPO / "envs/train/uv.lock", root / "main/envs/train/uv.lock")
        for f in COPIED:
            (self.repo / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / f, self.repo / f)
        (self.repo / "tools/v96/PINS.txt").write_text(
            (REPO / "tools/v96/PINS.txt").read_text().replace("/home/prachh/work/mmbu/eval_moe", f"{self.W}/eval_moe"))
        self.git("init", "-q")
        self.commit()
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("V96_")} | {
            "V96_TEST": "1", "V96_TEST_ROOT": str(root), "V96_TEST_NOW": str(root / "now"),
            "V96_TEST_RECIPE_BASE": self.git("rev-parse", "HEAD")}
        data = self.W / "sft/v96a"
        (data / "full.jsonl").write_text('{"a": 1}\n{"a": 2}\n{"a": 3}\n')
        (data / "V96A_TRAIN_GO").write_text("3\n")
        (data / "FREEZE_MANIFEST.json").write_text(
            json.dumps({"rows": 3, "verify": {"frozen_full.jsonl_sha256": sha(data / "full.jsonl")}}))
        (root / "report.md").write_text("PASS\n")
        self.verified = self.W / "scratch/v96_prep/round/V96A_VERIFIED.json"
        self.mark = {"verdict": "PASS", "verified_at": verified, "manifest_sha256": sha(data / "FREEZE_MANIFEST.json"),
                     "rows": 3, "d_sha": sha(data / "full.jsonl"), "minimum_wave_ok": True, "test": True,
                     "report": str(root / "report.md"), "report_sha256": sha(root / "report.md")}
        self.verified.write_text(json.dumps(self.mark))

    def git(self, *a: str) -> str:
        return subprocess.run(["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@example.org", *a],
                              check=True, capture_output=True, text=True).stdout.strip()

    def commit(self) -> None:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "x")

    def make(self, c: str, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(self.repo / f"tools/v96/make_chain_{c}.sh")], env=self.env | env,
                              capture_output=True, text=True, timeout=60)

    def chain(self, c: str) -> Path:
        return self.W / f"scratch/coordinator/chain_{c}/chain_{c}.sh"

    def state(self, c: str, name: str) -> Path:
        return self.chain(c).parent / "state" / name

    def start(self, c: str) -> subprocess.Popen:
        with open(self.root / f"outer_{c}", "a") as f:
            p = subprocess.Popen(["bash", str(self.chain(c))], env=self.env, stdout=f, stderr=f,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
        self.procs.append(p)
        return p

    def run(self, c: str, timeout: float = 50) -> int:
        return self.start(c).wait(timeout=timeout)

    def log(self, c: str) -> str:
        p = self.W / f"logs/chain_{c}.log"
        return p.read_text() if p.exists() else ""

    def calls(self) -> list[list[str]]:
        p = self.root / "calls"
        return [x.split("|") for x in p.read_text().splitlines()] if p.exists() else []

    def x(self, status: str, record: str = "final") -> None:
        (self.W / f"eval_moe/gate/X/{record}.json").write_text(json.dumps({"status": status}))

    def n2_done(self, status: str = "NOT_ADOPTED") -> None:
        d = self.W / "scratch/coordinator/chain_n2/state"
        d.mkdir(parents=True, exist_ok=True)
        (d / "N2_TRAIN_ENDED").write_text("x\n")
        (self.W / "eval_v96/gate/N2/prelook.json").write_text(json.dumps({"status": status}))

    def wait_for(self, cond, timeout: float = 20) -> None:
        end = time.time() + timeout
        while not cond():
            assert time.time() < end, "timeout; logs:\n" + self.log("n2") + self.log("n3")
            time.sleep(0.05)

    def stage_pids(self) -> list[int]:
        """Every process of this world's stages (they carry V96_STAGE and this root)."""
        out = []
        for d in Path("/proc").glob("[0-9]*"):
            try:
                e = (d / "environ").read_bytes()
            except OSError:
                continue
            if b"\0V96_STAGE=" in b"\0" + e and f"V96_TEST_ROOT={self.root}\0".encode() in e:
                out.append(int(d.name))
        return out

    def close(self) -> None:
        for p in self.procs:
            if p.poll() is None:
                p.kill()
                p.wait()
        for pid in self.stage_pids():
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.fixture
def world(request):
    BASE.mkdir(parents=True, exist_ok=True)
    made = []

    def new(now: int = epoch(23, 3), **kw) -> World:
        root = BASE / f"train_{os.getpid()}_{request.node.name[:40].replace('[', '_').rstrip(']')}_{len(made)}"
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir()
        made.append(World(root, now, **kw))
        return made[-1]
    yield new
    for w in made:
        w.close()
        shutil.rmtree(w.root, ignore_errors=True)


# --- the generator ---------------------------------------------------------------------------------------------------
def test_generator_writes_the_pinned_lines(world):
    w = world()
    for c, runs in (("n2", [N2]), ("n3", N3)):
        r = w.make(c)
        assert r.returncode == 0, r.stderr
        t = w.chain(c).read_text()
        lines = t.splitlines()
        assert [x for x in lines if x.startswith("D=")] == [f"D={w.W}/sft/v96a/full.jsonl"]
        assert [x for x in lines if x.startswith("D_SHA=")] == [f"D_SHA={w.mark['d_sha']}"]
        assert [x for x in lines if x.startswith("D_ROWS=")] == ["D_ROWS=3"]
        assert all(x in t for x in runs)
        assert w.chain(c).stat().st_mode & 0o777 == 0o400
        assert (w.chain(c).parent / "CODE_COMMIT").read_text().strip() == w.git("rev-parse", "HEAD")
        assert f"_TRAIN_CHAIN={sha(w.chain(c))}  {w.chain(c)}" in r.stdout
        assert (REPO / "tools/v96/v96_gpu.sh").read_text().split("\n", 1)[1] in t     # the lock functions, unchanged
        assert w.make(c).returncode == 2                                              # the folder exists
    assert not w.calls()


@pytest.mark.parametrize("break_it", ["no_marker", "fail", "small_wave", "other_manifest", "rows", "data", "report",
                                      "dirty", "recipe", "pinned_text", "ckpt", "main_lock"])
def test_generator_refuses(world, break_it):
    w = world()
    marker = {"fail": {"verdict": "FAIL"}, "small_wave": {"minimum_wave_ok": False}, "other_manifest": {"manifest_sha256": "0" * 64},
              "rows": {"rows": 4}, "report": {"report_sha256": "0" * 64}}
    if break_it in marker:
        w.verified.write_text(json.dumps(w.mark | marker[break_it]))
    elif break_it == "no_marker":
        w.verified.unlink()
    elif break_it == "data":
        (w.W / "sft/v96a/full.jsonl").write_text('{"a": 1}\n{"a": 2}\n{"a": 4}\n')
    elif break_it == "dirty":
        (w.repo / "train/new.py").write_text("x\n")
    elif break_it == "recipe":
        with open(w.repo / "train/sft.sh", "a") as f:
            f.write("# changed\n")
        w.commit()
    elif break_it == "pinned_text":
        p = w.repo / "tools/v96/PINS.txt"
        p.write_text(p.read_text().replace("LR 1e-5, cosine", "LR 2e-5, cosine"))
        w.commit()
    elif break_it == "ckpt":
        (w.W / "ckpt" / N2).mkdir()
    elif break_it == "main_lock":
        (w.root / "main/envs/train/uv.lock").write_text("other\n")
    r = w.make("n2")
    assert r.returncode == 2 and "refused" in r.stderr
    assert not w.chain("n2").parent.exists()


def test_test_mode_is_closed(world):
    w = world()
    gen = ["bash", str(w.repo / "tools/v96/make_chain_n2.sh")]
    real = {k: v for k, v in w.env.items() if k != "V96_TEST"}
    assert subprocess.run(gen, env=real, capture_output=True).returncode == 2             # V96_TEST_* without V96_TEST=1
    assert w.make("n2", V96_TEST_ROOT="/home/prachh/work/mmbu").returncode == 2
    assert w.make("n2").returncode == 0
    run = ["bash", str(w.chain("n2"))]
    assert subprocess.run(run, env=real, capture_output=True).returncode == 2
    bare = {k: v for k, v in real.items() if not k.startswith("V96_")}
    r = subprocess.run(run, env=bare, capture_output=True, text=True)
    assert r.returncode == 2 and "TEST mode" in r.stderr
    copy = w.root / "copy.sh"
    shutil.copy(w.chain("n2"), copy)
    assert subprocess.run(["bash", str(copy)], env=w.env, capture_output=True).returncode == 2


# --- N2 --------------------------------------------------------------------------------------------------------------
def test_n2_trains_exports_and_rearms(world):
    w = world()
    assert w.make("n2").returncode == 0
    assert w.run("n2") == 0, w.log("n2")
    [(run, _, env, args)] = w.calls()
    assert run == N2 and env == "SEED=42 DATA_SEED=42 TRAINABLE=mlp_gate_up SAVE_STEPS=500 PORT=29760"
    assert args == f"Qwen/Qwen3.5-9B 1,2,7 {w.W}/sft/v96a/full.jsonl {N2} 2 1e-5 zero3"
    assert (w.root / "exports").read_text().split()[2:] == ["Qwen/Qwen3.5-9B", "2"]
    assert w.state("n2", "N2_TRAIN_ENDED").exists() and w.state("n2", f"{N2}.exported").exists()
    ok = [x for x in w.log("n2").splitlines() if " data ok: " in x]
    assert len(ok) == 1 and ok[0].split(" ", 1)[1] == f"v96a data ok: 3 rows, sha256 {w.mark['d_sha']}"
    assert w.run("n2") == 0 and len(w.calls()) == 1                                    # armed again: nothing is repeated


def test_n2_waits_for_all_three_gpus_and_locks(world):
    w = world()
    (w.root / "gpu7.mem").write_text("20000\n")
    assert w.make("n2").returncode == 0
    (w.W / "eval_v95/locks").mkdir(parents=True)
    lock = open(w.W / "eval_v95/locks/gpu1.lock", "w")
    subprocess.run(["flock", "-n", str(lock.fileno())], pass_fds=[lock.fileno()], check=True)
    p = w.start("n2")
    w.wait_for(lambda: "waiting for a GPU" in w.log("n2"))
    (w.root / "gpu7.mem").unlink()
    time.sleep(1)
    assert not w.calls()                                                               # the lock of GPU 1 is still held
    lock.close()
    w.wait_for(w.calls)
    # the stage holds the three locks, the driver's own copies are closed
    w.wait_for(lambda: "train on GPUs 1,2,7" in w.log("n2"))
    p.kill()
    p.wait()
    for g in (1, 2, 7):
        assert subprocess.run(["flock", "-n", str(w.W / f"eval_v96/locks/gpu{g}.lock"), "true"]).returncode == 1


def test_n2_resumes_once_from_the_last_complete_checkpoint(world):
    w = world()
    (w.root / f"behave/{N2}.1").write_text("fail_ck")
    assert w.make("n2").returncode == 0
    assert w.run("n2") == 0, w.log("n2")
    first, second = w.calls()
    assert second[2] == first[2]                                                       # same seeds, port and recipe
    assert second[3] == first[3] + f" -1 --resume_from_checkpoint {w.W}/ckpt/{N2}/v0-x/checkpoint-50"
    assert w.state("n2", f"{N2}_resumed").exists() and (w.W / f"logs/sft_{N2}.log.attempt1").exists()


def test_n2_second_failure_is_final(world):
    w = world()
    (w.root / f"behave/{N2}").write_text("fail")
    assert w.make("n2").returncode == 0
    assert w.run("n2") == 1 and len(w.calls()) == 2
    assert w.state("n2", f"{N2}.failed").exists() and w.state("n2", "N2_TRAIN_ENDED").exists()
    assert w.run("n2") == 1 and len(w.calls()) == 2


def test_failed_export_is_repeated_without_training_even_after_the_last_start(world):
    w = world(epoch(24, 7))
    (w.root / f"behave/{N2}.export_fails").touch()
    (w.root / f"behave/{N2}").write_text("nofp32")
    assert w.make("n2").returncode == 0
    assert w.run("n2") == 0, w.log("n2")
    assert len(w.calls()) == 1 and len((w.root / "exports").read_text().splitlines()) == 2
    assert (w.root / "fp32_calls").exists() and (w.W / f"ckpt/{N2}/export.attempt1").exists()


def test_driver_death_is_survived(world):
    w = world()
    assert w.make("n2").returncode == 0
    p = w.start("n2")
    w.wait_for(lambda: "train on GPUs" in w.log("n2"))
    second = subprocess.run(["bash", str(w.chain("n2"))], env=w.env, capture_output=True, text=True, timeout=20)
    assert second.returncode == 2 and "another driver" in second.stderr
    p.kill()
    p.wait()
    assert w.stage_pids()                                                              # the stage goes on
    assert w.run("n2") == 0, w.log("n2")
    assert len(w.calls()) == 1


@pytest.mark.parametrize("case,code", [("late_verified", 3), ("cancelled", 3), ("late_start", 3), ("data_changed", 2),
                                       ("fail_marker", 2), ("foreign_ckpt", 2), ("stop", 4), ("code_changed", 2),
                                       ("never_verified", 3)])
def test_n2_does_not_start(world, case, code):
    w = world(epoch(24, 8.1) if case == "late_start" else epoch(24, 6.5) if case in ("late_verified", "never_verified") else epoch(23, 3),
              verified="2026-12-24T06:00:01+01:00" if case == "late_verified" else "2026-12-23T02:00:00+01:00")
    assert w.make("n2").returncode == 0
    if case == "cancelled":
        (w.verified.parent / "WAVE_CANCELLED").write_text("x\n")
    elif case == "never_verified":
        w.verified.unlink()
    elif case == "data_changed":
        (w.W / "sft/v96a/full.jsonl").write_text('{"a": 1}\n{"a": 2}\n{"a": 4}\n')
    elif case == "fail_marker":
        w.verified.write_text(json.dumps(w.mark | {"verdict": "FAIL"}))
    elif case == "foreign_ckpt":
        (w.W / "ckpt" / N2).mkdir()
    elif case == "stop":
        w.state("n2", "STOP").touch()
    elif case == "code_changed":
        with open(w.chain("n2").parent / "code/train/sft.sh", "a") as f:
            f.write("#\n")
    assert w.run("n2") == code, w.log("n2")
    assert not w.calls()
    assert w.state("n2", "N2_TRAIN_ENDED").exists() == (code == 3)


def test_waits_for_the_verified_marker_and_disk(world):
    w = world()
    assert w.make("n2").returncode == 0
    w.verified.unlink()
    (w.root / "free_gb").write_text("479\n")
    p = w.start("n2")
    w.wait_for(lambda: "waiting for V96A_TRAIN_GO" in w.log("n2"))
    w.verified.write_text(json.dumps(w.mark))
    w.wait_for(lambda: "less than 480 GB" in w.log("n2"))
    assert not w.calls()
    (w.root / "free_gb").write_text("480\n")
    assert p.wait(timeout=30) == 0


# --- N3 --------------------------------------------------------------------------------------------------------------
def test_n3_launches_in_seed_order_on_the_free_gpus(world):
    w = world(epoch(23, 4))
    w.x("NOT_PASSED")
    w.n2_done()
    (w.W / "eval_v96/state/COMPARATORS_DONE").touch()
    assert w.make("n3").returncode == 0
    assert w.run("n3") == 0, w.log("n3")
    c = w.calls()
    assert [x[0] for x in c] == N3
    assert [x[3].split()[1] for x in c[:4]] == ["0", "2", "7", "1"]
    assert [x[2].split()[0] for x in c] == [f"SEED={s}" for s in (42, 2, 3, 4, 5, 6, 7)]
    assert len({x[2].split()[-1] for x in c}) == 7                                     # no shared port
    assert c[1][2] == "SEED=2 DATA_SEED=2 TRAINABLE=all SAVE_STEPS=1000 PORT=29762"
    assert c[1][3] == f"Qwen/Qwen3.5-0.8B 2 {w.W}/sft/v96a/full.jsonl {N3[1]} 2 2e-5 zero2"
    assert all(x.split()[2:] == ["Qwen/Qwen3.5-0.8B", "3"] for x in (w.root / "exports").read_text().splitlines())


def test_n3_gpu_rules(world):
    w = world(epoch(23, 3))
    (w.root / "speed").write_text("2\n")
    (w.root / "hours").write_text("100\n")
    assert w.make("n3").returncode == 0
    w.start("n3")
    w.wait_for(lambda: "waiting for a GPU" in w.log("n3"))
    w.x("LOOK_AUTHORIZED", "prelook")                                                  # X is still due
    w.n2_done("LOOK_AUTHORIZED")                                                       # N2 trained, not decided
    w.wait_for(lambda: len(w.calls()) == 2)
    assert [x[3].split()[1] for x in w.calls()] == ["2", "7"]
    lock = w.W / "scratch/coordinator/moe/MOE_TRAINING.lock"
    lock.parent.mkdir()
    lock.touch()
    held = open(lock)
    subprocess.run(["flock", "-n", str(held.fileno())], pass_fds=[held.fileno()], check=True)
    t0 = int((w.root / "now").read_text())
    w.x("DROPPED")                                                                     # decided: GPU 0 opens
    w.wait_for(lambda: int((w.root / "now").read_text()) > t0 + 9000, 40)
    assert len(w.calls()) == 2                                                         # the MoE training lock is held
    held.close()
    w.wait_for(lambda: len(w.calls()) == 3)                                            # no COMPARATORS_DONE: after 2 h
    assert w.calls()[2][3].split()[1] == "0"
    (w.W / "eval_v96/gate/N2/final.json").write_text('{"status": "ADOPTED"}')
    w.wait_for(lambda: len(w.calls()) == 4)
    assert w.calls()[3][3].split()[1] == "1"


def test_n3_gpu0_waits_two_hours_for_the_comparators(world):
    w = world(epoch(23, 3))
    (w.root / "speed").write_text("2\n")
    w.x("NOT_PASSED")
    assert w.make("n3").returncode == 0
    t0 = int((w.root / "now").read_text())
    w.start("n3")
    w.wait_for(w.calls)
    assert 7200 <= int(w.calls()[0][1]) - t0 <= 7200 + 1500


def test_n3_is_never_launched_when_x_passed(world):
    w = world()
    w.x("PASSED")
    w.n2_done()
    assert w.make("n3").returncode == 0
    assert w.run("n3") == 3 and not w.calls()
    assert w.state("n3", "N3_TRAIN_ENDED").exists()


def test_n3_stops_only_its_own_processes_when_x_passes(world):
    w = world()
    w.n2_done()
    for r in N3:
        (w.root / f"behave/{r}").write_text("hang")
    other = subprocess.Popen(["/bin/sleep", "600"], env=w.env)
    try:
        assert w.make("n3").returncode == 0
        p = w.start("n3")
        w.wait_for(lambda: len(w.calls()) == 3 and all((w.root / f"hang.{r}").exists() for r in N3[:3]))
        workers = [int((w.root / f"hang.{r}").read_text()) for r in N3[:3]]            # own sessions, as torchrun's
        w.x("PASSED")
        assert p.wait(timeout=40) == 3, w.log("n3")
        assert not w.stage_pids() and not any(Path(f"/proc/{x}").exists() for x in workers)
        assert other.poll() is None
        assert len(w.calls()) == 3 and w.state("n3", f"{N3[0]}.failed").exists()
    finally:
        other.kill()
        other.wait()


@pytest.mark.parametrize("hour,done,launched", [
    (3.15, 0, 4),          # each launch takes 2 minutes of GPU checks: one at 03:11 (+ 8.8 h = 11:59), three after 03:12
    (3.15, 4, 1),          # with four exports already, nothing starts after 03:12
    (3.3, 4, 0),
    (3.3, 3, 4),           # fewer than four can export by 12:00: every free GPU still starts one
    (7.98, 0, 0),          # 07:59, but 08:01 after the GPU checks: past the last training start
    (8.01, 0, 0)])
def test_n3_launch_rule(world, hour, done, launched):
    w = world(epoch(24, hour))
    w.x("NOT_PASSED")
    w.n2_done()
    (w.W / "eval_v96/state/COMPARATORS_DONE").touch()
    assert w.make("n3").returncode == 0
    for r in N3[:done]:
        for s in ("started", "exported"):
            w.state("n3", f"{r}.{s}").write_text("x\n")
    code = w.run("n3")
    assert [x[0] for x in w.calls()] == N3[done:done + launched], w.log("n3")
    assert code == (0 if launched or done else 3)
    assert w.state("n3", "N3_TRAIN_ENDED").exists()


def test_n3_failed_run_is_resumed_and_the_others_go_on(world):
    w = world(epoch(23, 4))
    w.x("NOT_PASSED")
    w.n2_done()
    (w.W / "eval_v96/state/COMPARATORS_DONE").touch()
    (w.root / f"behave/{N3[1]}").write_text("fail")
    assert w.make("n3").returncode == 0
    assert w.run("n3") == 1, w.log("n3")
    runs = [x[0] for x in w.calls()]
    assert runs.count(N3[1]) == 2 and all(runs.count(r) == 1 for r in N3 if r != N3[1])
    assert all(w.state("n3", f"{r}.exported").exists() for r in N3 if r != N3[1])


def test_a_killed_waiting_driver_leaves_no_lock_behind(world):
    w = world()
    assert w.make("n3").returncode == 0                                                # X is due, N2 has not trained
    (w.root / "bin/sleep").write_text("#!/bin/bash\nexec /bin/sleep 8\n")
    p = w.start("n3")
    w.wait_for(lambda: "waiting for a GPU" in w.log("n3"))
    time.sleep(0.5)
    p.kill()                                                                           # its waiting sleep goes on
    p.wait()
    w.state("n3", "STOP").touch()
    assert w.run("n3") == 4, (w.root / "outer_n3").read_text()                         # not 2: "another driver"
