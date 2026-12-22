"""The scoring job of 27B-a: own sets, judge, gate, and the one dev look of LA-3 if (and only if) the gate authorized it.

  score27.py deploy --commit HEX           archives that commit into judge27/code (what everything below runs from)
  score27.py plan --gpus G                 what would run and whether the GPUs may be used now; starts nothing
  score27.py run --phase own  --gpus G     LA-1 check, predictions on five own sets, judge, prelook
  score27.py run --phase look --gpus G     look-check, START line, the look, END line, the gate's decision
  score27.py run --phase all  --gpus G     own, and then look if the prelook says LOOK_AUTHORIZED
  G is 3,4,5,6 (or a part of it) or 0. --wait: wait for chain27's DONE marker. --hold: take chain27's training lock ourselves.

One model per GPU, one process group per step. GPUs 3-6 are used only while the user's yes is recorded (gpus_3_6), 27B-a's training
is over, our reservation lives and chain27's TRAINING.lock is held (by the hold job, or by this one with --hold), because the loan's
watcher returns the GPUs when that lock is free. GPU 0 needs the older jobs' gpu0 locks and three empty readings.
The job ends its own steps, and nothing else, when judge27/STOP exists, the clock runs out or the GPUs stop being ours.
Resumable: finished steps have a marker in judge27/state and are kept; a step gets one retry. The look too: nothing is read in
between, and a resumption adds a RESUME line to logs/dev_access.log. This job's logs hold status words, never a dev number.
Exit 0 decided or authorized, 10 not adopted or abandoned, 2 refused, 3 stopped (start it again to go on), 1 failed twice.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import fcntl  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shlex  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.t2_27b import gate27 as g  # noqa: E402

CODE = g.REPO
MAIN = g.GITREPO
STATE, LOG_DIR, STOP = g.J27 / "state", g.J27 / "logs", g.J27 / "STOP"
MSV = g.W / "msv"
LOAN = g.CHAIN / "loan"
TRAIN_LOCK = g.CHAIN / "state" / "TRAINING.lock"
GPU_LOCKS = g.BIG / "locks"
GPU0_LOCKS = [g.W / d / "locks" / "gpu0.lock" for d in ("eval_moe", "eval_v95", "eval_v96")]
LOANED = (3, 4, 5, 6)
END_LOAN = dt.datetime(2026, 12, 24, 11, 0, tzinfo=g.CET)       # 40 min before chain27's own kill time
END_HOLD = dt.datetime(2026, 12, 23, 17, 0, tzinfo=g.CET)       # judge27/hold/hold36.sh lets go then if 27B-b was not launched
POLL, EMPTY_GAP, GRACE = 10, 60, 20                              # seconds
LOOK_HOURS = {1: 4.0, 2: 3.0, 3: 2.5, 4: 2.5}                    # the least time left for a look, by number of GPUs
OWN = {"msv_id": ("v1cu/items_f.jsonl", "v1cu/metadata_items.jsonl", "official_v1cu_f", "official_v1cu_meta"),
       **{s: (f"{s}/items.jsonl", f"{s}/metadata_items.jsonl", f"official_{s}", f"official_{s}_meta")
          for s in ("unseen_v92", "new_v9_ext6", "new_v9_ext5")},
       g.M1_SET: (f"{g.M1_SET}/items.jsonl", None, f"official_{g.M1_SET}", None)}


class Stopped(Exception):
    """The job may not go on now; the finished steps stay."""


def say(msg: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"{g.iso(g.now())} {msg}"
    print(line, flush=True)
    with open(LOG_DIR / "score27.log", "a") as f:
        f.write(line + "\n")


# --- the GPUs ---------------------------------------------------------------------------------------------------------------------
def gpu_state(i: int) -> tuple[int, list[int]]:
    """(MiB used, pids with a compute context) of a GPU."""
    def q(*a):
        return subprocess.run(["nvidia-smi", "-i", str(i), *a, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                              check=True).stdout.split()
    return int(q("--query-gpu=memory.used")[0]), [int(x) for x in q("--query-compute-apps=pid")]


def reservation() -> int | None:
    try:
        pid = int((LOAN / "reservation.pid").read_text())
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except (OSError, ValueError):
        return None
    return pid if b"--mmbu-27b-reservation" in args else None


def lock_held(p: Path) -> bool:
    """Whether some process (this one too) holds a flock on p. Read-only."""
    if not p.exists():
        return False
    ino = p.stat().st_ino
    return any(f":{ino} " in x and " FLOCK " in x and "->" not in x for x in Path("/proc/locks").read_text().splitlines())


def take(p: Path, ours: bool = True):
    """An exclusive flock on p, or None. Another job's lock file is only opened for reading, never created."""
    if not ours and not p.exists():
        return False                                             # nothing to respect
    if ours:
        p.parent.mkdir(parents=True, exist_ok=True)
    f = open(p, "a" if ours else "r")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except OSError:
        f.close()
        return None


def loan_problem() -> str | None:
    """Why GPUs 3-6 are not ours to score on now."""
    if not (g.CHAIN / "state" / "gpus_free").exists():
        return "27B-a's training is not over (no state/gpus_free)"
    if reservation() is None:
        return "our reservation on GPUs 3-6 is gone"
    if not lock_held(TRAIN_LOCK):
        return "nobody holds chain27's TRAINING.lock: the watcher is about to return the GPUs (hold job, or --hold)"
    return None


@dataclass
class Gpus:
    ids: list[int]
    hold: bool = False
    locks: list = field(default_factory=list)
    holds: bool = False                                          # chain27's lock is this job's own, not the hold job's

    def __post_init__(self):
        if not self.ids or len(set(self.ids)) != len(self.ids) or not (set(self.ids) <= set(LOANED) or self.ids == [0]):
            raise g.Refused("--gpus must be 0, or some of 3,4,5,6")

    @property
    def loaned(self) -> bool:
        return self.ids != [0]

    def deadline(self) -> dt.datetime:
        if not self.loaned:
            return g.CUTOFF
        launched = (g.CHAIN_B / "state" / "attempt_1").exists()
        return min(END_LOAN, g.CUTOFF) if self.holds or launched else min(END_HOLD, END_LOAN, g.CUTOFF)

    def permitted(self, R: dict) -> None:
        if self.loaned and not R["gpus_3_6"]:
            raise g.Refused("the user did not give GPUs 3-6 for scoring (gpus_3_6 is false): use --gpus 0")

    def problem(self) -> str | None:
        """Checked every few seconds while a step runs."""
        if STOP.exists():
            return "judge27/STOP exists"
        if g.now() >= self.deadline():
            return f"the clock: {g.iso(self.deadline())}"
        return loan_problem() if self.loaned else None

    def busy(self, i: int) -> str | None:
        used, pids = gpu_state(i)
        mine = {reservation()} if self.loaned else set()
        if set(pids) - mine or used >= (2048 if self.loaned else 1000):
            return f"GPU {i} is in use ({used} MiB, {len(set(pids) - mine)} other processes)"
        return None

    def hold_loan(self) -> None:
        """With --hold, from the moment the training ends: the export still runs then, and the watcher waits only 10 minutes."""
        if self.loaned and self.hold and (g.CHAIN / "state" / "gpus_free").exists() and not lock_held(TRAIN_LOCK):
            f = take(TRAIN_LOCK, ours=False)
            if f:
                self.locks.append(f)
                self.holds = True
                say("holding chain27's TRAINING.lock: the watcher keeps GPUs 3-6 for us until this job ends")

    def acquire(self) -> None:
        self.hold_loan()
        why = self.problem()
        if why:
            raise Stopped(why)
        for p in [GPU_LOCKS / f"gpu{i}.lock" for i in self.ids] + ([] if self.loaned else GPU0_LOCKS):
            f = take(p, ours=p.parent == GPU_LOCKS)
            if f is None:
                raise Stopped(f"another job holds {p}")
            if f:
                self.locks.append(f)
        for k in range(3):
            for i in self.ids:
                why = self.busy(i)
                if why:
                    raise Stopped(why)
            if k < 2:
                time.sleep(EMPTY_GAP)

    def release(self) -> None:
        for f in self.locks:
            f.close()
        self.locks, self.holds = [], False


# --- steps ------------------------------------------------------------------------------------------------------------------------
@dataclass
class Step:
    name: str
    args: list[str]                                              # python arguments, run from the archived code
    log: Path
    after: tuple[str, ...] = ()
    gpu: bool = True
    quiet: bool = False                                          # stdout holds dev numbers: thrown away, never logged

    @property
    def done(self) -> Path:
        return STATE / f"{self.name}.done"


def child_env(gpu: int | None) -> dict:
    env = {k: v for k, v in os.environ.items() if not any(x in k for x in ("TOKEN", "SECRET", "API_KEY", "VIRTUAL_ENV"))}
    threads = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    return {**env, **{k: "4" for k in threads}, "NUMPY_MADVISE_HUGEPAGE": "0", "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TMPDIR": "/home/prachh/work/tmp", "GIT_OPTIONAL_LOCKS": "0",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "" if gpu is None else str(gpu)}


def command(args: list[str]) -> list[str]:
    return ["bash", "-c", f"source envs/train/env.sh && exec uv run --project envs/train --no-sync python {shlex.join(args)}"]


def end_group(p: subprocess.Popen) -> None:
    """Our own step and everything it started (its own session), nothing else."""
    for sig, wait in ((signal.SIGTERM, GRACE), (signal.SIGKILL, 5)):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            break
        end = time.time() + wait
        while time.time() < end and p.poll() is None:
            time.sleep(0.2)
    p.poll()


def run_steps(steps: list[Step], gpus: Gpus) -> None:
    """Runs what is not done, one GPU step per GPU; Stopped if the GPUs or the clock are lost, RuntimeError on a second failure."""
    STATE.mkdir(parents=True, exist_ok=True)
    todo, tries = [s for s in steps if not s.done.exists()], {}
    running: dict[str, tuple[Step, subprocess.Popen, int | None, float]] = {}
    told = time.time()
    try:
        while todo or running:
            why = gpus.problem()
            if why:
                raise Stopped(why)
            for n, (s, p, i, t0) in list(running.items()):
                rc = p.poll()
                if rc is None:
                    continue
                end_group(p)                                     # an engine process that outlived its parent
                del running[n]
                say(f"{n}: rc={rc} after {time.time() - t0:.0f}s" + ("" if i is None else f" on GPU {i}"))
                if rc == 0:
                    s.done.write_text(g.iso(g.now()) + "\n")
                    continue
                tries[n] = tries.get(n, 0) + 1
                if tries[n] >= 2:
                    raise RuntimeError(f"{n} failed twice (log {s.log})")
                todo.insert(0, s)
            free = [i for i in gpus.ids if i not in {x[2] for x in running.values()}]
            for s in list(todo):
                if any(not (STATE / f"{a}.done").exists() for a in s.after) or (s.gpu and not free):
                    continue
                i = None
                if s.gpu:
                    i = next((x for x in free if gpus.busy(x) is None), None)
                    if i is None:                                # the last step's memory is not yet given back, or a stranger
                        if time.time() - told > 600:
                            told = time.time()
                            say(f"{s.name} waits: {'; '.join(filter(None, map(gpus.busy, free)))}")
                        free = []
                        continue
                    free.remove(i)
                s.log.parent.mkdir(parents=True, exist_ok=True)
                with open(s.log, "a") as f:
                    f.write(f"--- {g.iso(g.now())} {s.name} {'' if i is None else f'GPU {i}'}\n")
                    f.flush()
                    p = subprocess.Popen(command(s.args), cwd=CODE, env=child_env(i), stdin=subprocess.DEVNULL, start_new_session=True,
                                         stdout=subprocess.DEVNULL if s.quiet else f, stderr=f)
                running[s.name] = (s, p, i, time.time())
                todo.remove(s)
                say(f"{s.name}: started" + ("" if i is None else f" on GPU {i}") + f" (log {s.log})")
            time.sleep(POLL)
    finally:
        for s, p, _, _ in running.values():
            end_group(p)
            say(f"{s.name}: ended by this job")


def engine(record: str, thinking: str, *rest: str) -> list[str]:
    return ["-m", "tools.t2_27b.engine27", "--thinking", thinking, "--record", str(g.RECORDS / f"{record}.json"), *rest]


def own_steps() -> list[Step]:
    out = []
    for s, (i1, i2, d1, d2) in OWN.items():
        d = g.PRED / g.RUN
        a = ["--model", str(g.SERVED), "--items", str(MSV / i1), "--out", str(d / d1 / "preds.jsonl")]
        if i2:
            a += ["--meta-items", str(MSV / i2), "--meta-out", str(d / d2 / "preds.jsonl")]
        out.append(Step(f"own_{s}", engine(f"{g.RUN}_{s}", "off", "run_official", *a), LOG_DIR / f"own_{s}.log"))
    return out


def judge_own(gpus: Gpus) -> None:
    """The prompts that no judged pair answers, by the pinned judge with its own settings."""
    if (STATE / "own_judge.done").exists():
        return
    for old in g.JUDGE_DIR.glob("S_*"):                          # a pair cut short by a stop is not a pair
        if not (old / "ok").exists():
            old.rename(g.JUDGE_DIR / f"X_{old.name[2:]}_{time.time_ns()}")
    d = g.JUDGE_DIR / f"S_{g.now():%Y%m%dT%H%M%S}"
    n = g.pending(d / "pending.jsonl")["pending"]
    say(f"judge: {n} prompts to judge")
    if n == 0:
        (d / "pending.jsonl").unlink()
        d.rmdir()
        (STATE / "own_judge.done").touch()
        return
    judge = g.pins()["JUDGE_SNAPSHOT"]
    run_steps([Step(f"own_judge_{d.name}", ["-m", "eval.judge.run_local_judge", "--model", judge, "--requests", str(d / "pending.jsonl"),
                                            "--out", str(d / "verdicts.jsonl")], LOG_DIR / "own_judge.log", quiet=True)], gpus)
    (d / "ok").touch()
    (STATE / "own_judge.done").touch()


def look_steps() -> list[Step]:
    judge, ds, out = g.pins()["JUDGE_SNAPSHOT"], ["dev_score", "--snapshot", g.DEV_COMMIT], []
    unmodified = ["-m", "eval.harness_replica.sanity.dev_score", "--snapshot", g.DEV_COMMIT]
    for run, (model, thinking, passes) in g.look_runs().items():
        log = g.LOGS / f"eval_dev_{run}{g.DEV_TAG}.log"
        out.append(Step(f"look_infer_{run}", engine(f"dev_{run}", thinking, *ds, "infer", "--model", str(model), "--run", run,
                                                    "--passes", *map(str, passes)), log))
        out.append(Step(f"look_judge_{run}", [*unmodified, "judge", "--run", run, "--model", judge], log, (f"look_infer_{run}",)))
        need = [f"look_judge_{run}"]
        if 2 in passes:
            out.append(Step(f"look_judge_meta_{run}", [*unmodified, "judge-meta", "--run", run, "--model", judge], log, tuple(need)))
            need.append(f"look_judge_meta_{run}")
        out.append(Step(f"look_score_{run}", [*unmodified, "score", "--run", run], log, tuple(need), gpu=False, quiet=True))
    return out


# --- the gate and the look's lines -----------------------------------------------------------------------------------------------------
def gate(*args: str) -> tuple[int, dict]:
    """gate27 in its own process; its status line."""
    r = subprocess.run([sys.executable, str(CODE / "tools" / "t2_27b" / "gate27.py"), *args], capture_output=True, text=True, cwd=CODE,
                       env=child_env(None))
    try:
        d = json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        d = {}
    say(f"gate {args[0]}: exit {r.returncode} {d.get('status', '')}. {d.get('why', '') or r.stderr.strip()[-400:]}")
    if r.returncode not in (0, 10):
        raise g.Refused(f"the gate's {args[0]} did not pass (exit {r.returncode})")
    return r.returncode, d


def dev_line(text: str) -> None:
    with open(g.DEV_ACCESS_LOG, "a") as f:
        f.write(f"{g.now():%Y-%m-%dT%H:%M:%S}\t{g.LOOK_CALLER}\t{text}\n")


def record_status(phase: str) -> str | None:
    f = g.GATE_DIR / f"{phase}.json"
    return g.load_json(f, phase).get("status") if f.is_file() else None


def own(gpus: Gpus) -> int:
    st = record_status("prelook")
    if st is None:
        gate("begin")
        run_steps(own_steps(), gpus)
        judge_own(gpus)
        gate("prelook")
        st = record_status("prelook")
    say(f"own sets: {st}")
    return 0 if st == "LOOK_AUTHORIZED" else 10


def look(gpus: Gpus) -> int:
    st = record_status("final")
    if st is None and record_status("prelook") != "LOOK_AUTHORIZED":
        raise g.Refused("no look is authorized")
    if st is None:
        kinds = [x.split()[0] for _, x in g.look_lines()]
        if "T2-27B-LOOK-END" not in kinds:
            left = (gpus.deadline() - g.now()).total_seconds() / 3600
            if not kinds and left < LOOK_HOURS[len(gpus.ids)]:
                raise g.Refused(f"{left:.1f} h left on these GPUs, a look needs {LOOK_HOURS[len(gpus.ids)]}: not started")
            _, d = gate("look-check")
            dev_line(f"T2-27B-LOOK-{'RESUME' if d['started'] else 'START'} run={g.RUN} prelook_sha256={d['prelook_sha256']} "
                     f"eval_tree={d['eval_tree']} code={d['code']} runs={','.join(g.look_runs())}")
            say("the look is resumed" if d["started"] else "the look has started")
            run_steps(look_steps(), gpus)
            sums = " ".join(f"sha256[{r}]={g.sha256_file(g.DEV_SCORES / f'{r}{g.DEV_TAG}.json')}" for r in g.look_runs())
            dev_line(f"T2-27B-LOOK-END run={g.RUN} rc=0 {sums}")
            say("the look has ended; nobody reads a number before the gate's decision")
        gate("final")
        st = record_status("final")
    say(f"DECIDED: 27B-a {st}")
    return 0 if st == "ADOPTED" else 10


def wait_done(gpus: Gpus) -> None:
    say("waiting for chain27's DONE marker")
    while not (g.CHAIN / "DONE").exists():
        for m in ("FAILED", "STOPPED"):
            if (g.CHAIN / m).exists():
                raise g.Refused(f"chain27 has a {m} marker: there is no 27B-a")
        if STOP.exists() or g.now() >= gpus.deadline():
            raise Stopped("STOP or the clock, before 27B-a was exported")
        gpus.hold_loan()
        time.sleep(POLL)


def deploy(commit: str) -> int:
    full = (g.git("rev-parse", "--verify", f"{commit}^{{commit}}") or "").strip()
    if not full:
        raise g.Refused(f"no commit {commit}")
    code = g.J27 / "code"
    mark = g.J27 / "CODE_COMMIT"
    if code.exists():
        if mark.is_file() and mark.read_text().strip() == full:
            print(f"{code} is {full[:12]} already")
            return 0
        if (g.GATE_DIR / "begin.json").exists():
            raise g.Refused("scoring has begun: the code stays as it is")
        code.rename(g.J27 / f"code.old_{time.time_ns()}")
    tmp = g.J27 / f"code.tmp{os.getpid()}"
    tmp.mkdir(parents=True)
    a = subprocess.Popen(["git", "-C", str(MAIN), "archive", full], stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", str(tmp)], stdin=a.stdout, check=True)
    if a.wait() != 0:
        raise g.Refused("git archive failed")
    (tmp / ".venv").symlink_to(MAIN / ".venv")
    (tmp / "envs" / "train" / ".venv").symlink_to(MAIN / "envs" / "train" / ".venv")
    tmp.rename(code)
    mark.write_text(full + "\n")
    print(f"deployed {full} to {code}")
    return 0


def plan(gpus: Gpus) -> int:
    try:
        R = g.rules()
        gpus.permitted(R)
        ok = "approved"
    except g.Refused as e:
        ok = f"REFUSED: {e}"
    print(f"rules: {ok}\nGPUs {gpus.ids}: {gpus.problem() or 'ours now'}; until {g.iso(gpus.deadline())}")
    for s in [*own_steps(), *look_steps()]:
        print(f"  {'done' if s.done.exists() else 'open'}  {s.name}")
    print(f"records: {({p: record_status(p) for p in ('begin', 'prelook', 'final')})}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("deploy").add_argument("--commit", required=True)
    for c in ("plan", "run"):
        q = sub.add_parser(c)
        q.add_argument("--gpus", required=True)
        if c == "run":
            q.add_argument("--phase", required=True, choices=("own", "look", "all"))
            q.add_argument("--wait", action="store_true")
            q.add_argument("--hold", action="store_true")
    a = ap.parse_args(argv)
    gpus = None
    try:
        if a.cmd == "deploy":
            return deploy(a.commit)
        gpus = Gpus([int(x) for x in a.gpus.split(",")], getattr(a, "hold", False))
        if a.cmd == "plan":
            return plan(gpus)
        gpus.permitted(g.rules())                                # before anything else: no approval, no run
        g.check_code()
        STATE.mkdir(parents=True, exist_ok=True)
        lock = take(STATE / "job.lock")
        if lock is None:
            raise g.Refused("another scoring job runs")
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(Stopped("SIGTERM")))
        say(f"job pid {os.getpid()}: phase {a.phase} on GPUs {a.gpus}")
        if a.wait:
            wait_done(gpus)
        gpus.acquire()
        rc = 0
        if a.phase in ("own", "all"):
            rc = own(gpus)
        if a.phase == "look" or (a.phase == "all" and rc == 0):
            rc = look(gpus)
        return rc
    except Stopped as e:
        say(f"STOPPED: {e}. Finished steps are kept; start the same command again when it may go on")
        return 3
    except RuntimeError as e:
        say(f"FAILED: {e}")
        return 1
    except Exception as e:
        if isinstance(e, g.Refused) or type(e).__name__ in ("Refused", "NotYet"):
            print(f"score27: REFUSED: {e}", file=sys.stderr) if a.cmd != "run" else say(f"REFUSED: {e}")
            return 2
        raise
    finally:
        if gpus:
            gpus.release()


if __name__ == "__main__":
    sys.exit(main())
