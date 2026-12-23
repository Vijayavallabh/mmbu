"""X3's chain (train/chain_x3.sh, train/x3_avg.py): the recipe and GO, waiting for N2, the rate, snapshots only in the second half, attempts, guards, the
average without the start model. The trainer, uv, nvidia-smi and df are stubs; start folder, export, average and verification are the real code on toys."""
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_export_moe import _config, _st  # noqa: E402
from test_x2_avg import flags, make_x, snaps, toy, z  # noqa: E402

from package.soup import soup  # noqa: E402
from train import x2_avg as x2  # noqa: E402
from train import x3_avg as x3  # noqa: E402
from train import x3_start  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
WORLD, STEPS, GPUS = 4, [30, 40], "3,4,5,6"                        # saves every 10 steps, snapshots only at 30 and 40
OUR_GPUS = "0,1,2,7"                                                # those of the first recipe: GPU 0 has three locks, 1, 2 and 7 were N2's
KW = {"num_stable_steps": 0, "num_decay_steps": 18, "min_lr_ratio": 0.5}


def settings(root, start, **kw):
    return {"run": "smoke_x3_t", "start_model": str(start), "k": 1, "form": "factor", "teacher": None, "data": str(root / "data/full.jsonl"), "data_sha256": "0", "steps": 40, "gpus": GPUS,
            "learning_rate": 1e-5, "lr_scheduler": "warmup_stable_decay", "lr_scheduler_kwargs": KW, "warmup_ratio": 0.03, "seed": 44, "data_seed": 44, "save_steps": 10,
            "snapshots": STEPS, "average": x3.recipe(5, "plain")["average"], **kw}


def args_of(s):
    return {**x3.FIXED, "model": s["start_model"], "dataset": [s["data"]], "max_steps": s["steps"], "learning_rate": s["learning_rate"], "lr_scheduler_type": s["lr_scheduler"],
            "lr_scheduler_kwargs": s["lr_scheduler_kwargs"], "seed": s["seed"], "data_seed": s["data_seed"], "save_steps": float(s["save_steps"]), "global_world_size": WORLD, "other": 1}


def hist(n, s, total=40):
    return [{"step": i, "loss": 0.07, "grad_norm": 0.5, "learning_rate": x3.rate(i, s["learning_rate"], math.ceil(total * 0.03), s["lr_scheduler_kwargs"])} for i in [1, *range(10, n + 1, 10)]]


def save(ck, s, shift=0.1, upto=99, edit=None):
    """A checkpoint as the trainer writes it, in its order; upto cuts the save short; edit changes the log history."""
    n = x2.step_of(ck)
    ck.mkdir(parents=True)
    h = hist(n, s)
    if edit:
        edit(h)
    for f in [lambda: _st(ck / "model.safetensors", start_tensors(s["start_model"], shift)),
              lambda: ((ck / "config.json").write_text(json.dumps(_config(top_k=1))), (ck / "args.json").write_text(json.dumps(args_of(s)))),
              lambda: ((ck / f"global_step{n}").mkdir(), [z(ck / f"global_step{n}" / f"{p}zero_pp_rank_{r}_mp_rank_00_{k}_states.pt")
                                                          for r in range(WORLD) for p, k in (("", "model"), ("bf16_", "optim"))]),
              lambda: (ck / "latest").write_text(f"global_step{n}"), lambda: [z(ck / f"rng_state_{r}.pth") for r in range(WORLD)],
              lambda: (ck / "trainer_state.json").write_text(json.dumps({"global_step": n, "max_steps": 40, "log_history": h}))][:upto]:
        f()
    return ck


def start_tensors(start, shift):
    """The start folder's tensors, moe_heal's moved by shift."""
    t = toy(shift)
    for n, (dt, sh, *_) in (a := x2.tensors_of(Path(start))).items():
        if not x2.TRAINED.match(n) and dt == "BF16":
            t[n] = (dt, x2.bf16(x2._bytes(a[n])).reshape(sh).astype(np.float64))
    return t


def make_start(root):
    base, sib, x, e = make_x(root)
    (root / "alpha.json").write_text(json.dumps({"1": [0.7, 0.8]}))
    out = root / "ckpt/x3_start_k1"
    assert x3_start.main(["make", "--x2", str(x), "--x2-verify", str(x.parent / "export_verify.json"), "--k", "1", "--form", "factor", "--out", str(out), "--alpha", str(root / "alpha.json"),
                          "--from-k", "2"]) == 0
    c = json.loads(Path(f"{out}_verify.json").read_text())["census"]["census"]
    return base, sib, out, {"total": c["total"], "active": c["active"], "experts": 4, "top_k": 1, "trained": e["trained"]}


@pytest.fixture(scope="module")
def master(tmp_path_factory):
    d = tmp_path_factory.mktemp("m")
    return d, make_start(d)


# ---- the recipe ---------------------------------------------------------------------------------------------------------
def test_every_field_of_the_recipe_counts():
    r = x3.recipe(5, "factor")
    assert x3.recipe_problems(r, True, None, None) == [] and len(r) == 18
    line = "X3-RECIPE: " + json.dumps(r)
    for text in (line, f"a\n\n    {line}\nb", f"- `{line}`"):
        assert x3.recipe_problems(r, True, None, text) == []
    other = {"run": "x", "start_model": "/x", "k": 4, "form": "plain", "teacher": "X", "data": "/d", "data_sha256": "0", "steps": 10258, "gpus": "0,1,2,3", "learning_rate": 1.1e-5, "lr_scheduler": "cosine",
             "lr_scheduler_kwargs": {**r["lr_scheduler_kwargs"], "num_decay_steps": 4821}, "warmup_ratio": 0.031, "seed": 43, "data_seed": True, "save_steps": 1000, "snapshots": r["snapshots"][1:], "average": "of six"}
    assert set(other) | {"data_seed"} == set(r)
    for f, v in other.items():
        wrong = {**r, f: v}
        assert f == "form" or any(f in p for p in x3.recipe_problems(wrong, True, None, None)), f          # the form is K_CHOSEN's (recipe_ok)
        assert any(f in p for p in x3.recipe_problems(r, True, None, "X3-RECIPE: " + json.dumps(wrong))), f
        assert x3.recipe_problems(r, True, None, "X3-RECIPE: " + json.dumps({q: w for q, w in r.items() if q != f})), f
    assert x3.recipe_problems(r, True, None, "X3-RECIPE: " + json.dumps({**r, "note": 1}))
    for text in ("", f"{line}\n{line}", line[:-1], line.replace('"k": 5', '"k": 5, "k": 5')):
        assert x3.recipe_problems(r, True, None, text), text
    assert x3.recipe_problems(x3.recipe(3, "plain"), True, None, None)


def test_the_example_settings_are_the_recipe():
    """chain_x3.sh's settings_json on x3.env.example, for each K and form."""
    fn = subprocess.run(["bash", "-c", f"sed -n '/^AVERAGE=/p;/^settings_json()/,/^}}/p' {REPO}/train/chain_x3.sh"], capture_output=True, text=True).stdout
    for k, form, active in ((6, "plain", 3634828656), (5, "factor", 3508999536), (4, "factor", 3383170416)):
        env = (REPO / "train/x3.env.example").read_text().replace("\nK=\n", f"\nK={k}\n").replace("\nFORM=\n", f"\nFORM={form}\n")
        out = subprocess.run(["bash", "-uc", f"{env}\n{fn}\nsettings_json; echo $EXPECT_TOPK $EXPECT_ACTIVE"], capture_output=True, text=True, check=True).stdout.splitlines()
        assert json.loads(out[0]) == x3.recipe(k, form) and out[1] == f"{k} {active}"


def test_the_rate_of_the_recipe():
    kw = x3.recipe(5, "plain")["lr_scheduler_kwargs"]
    r = [x3.rate(s, 1e-5, 308, kw) for s in range(10257)]
    assert r[0] == 5e-6 and r[308] == 1e-5 and r[308 + 2410] == pytest.approx(7.5e-6) and all(v == 5e-6 for v in r[5128:]) and all(a > b for a, b in zip(r[308:5128], r[309:5129]))


# ---- the run's record ---------------------------------------------------------------------------------------------------
def test_trained_checks_every_logged_step_the_arguments_and_the_time(master, tmp_path):
    s = settings(tmp_path, master[1][2])
    run = tmp_path / "run"
    for n in STEPS:
        save(run / "v0-a" / f"checkpoint-{n}", s, n / 100)
    f = run / "v0-a/checkpoint-40/trainer_state.json"
    text = f.read_text()
    x2.link(run, STEPS, WORLD)

    def judge(not_after=math.inf, **kw):
        a = {q: v for q, v in args_of({**s, **kw}).items() if q != "other"}
        return x3.trained(run, STEPS, WORLD, 40, 1e-5, KW, a, not_after)
    bad, info = judge()
    assert bad == [] and info["rates_checked"] == 5

    def edited(fn):
        t = json.loads(text)
        fn(t["log_history"])
        with open(f, "r+") as q:
            q.write(json.dumps(t)), q.truncate()
        out = " ".join(judge()[0])
        with open(f, "r+") as q:
            q.write(text), q.truncate()
        return out
    assert "off the curve at (step, rate) [(10" in edited(lambda h: h[1].update(learning_rate=h[1]["learning_rate"] * 1.0001))
    assert "off the curve" in edited(lambda h: h[-1].update(learning_rate=1e-5 * (1 - 38 / 40)))
    assert "steps are not logged" in edited(lambda h: h.pop(2)) and "non-finite" in edited(lambda h: h[2].update(loss=float("nan")))
    assert "too late" in judge(time.time() - 60)[0][0]
    assert "args.json: seed" in " ".join(judge(seed=43)[0]) and "lr_scheduler_type" in " ".join(judge(lr_scheduler="cosine")[0])
    assert judge()[0] == []
    shutil.rmtree(run / "snapshots/checkpoint-30")
    assert "snapshot 30" in " ".join(judge()[0])


# ---- the average --------------------------------------------------------------------------------------------------------
def test_the_average_is_of_the_snapshots_alone_and_keeps_k(master, tmp_path):
    base, sib, start, e = master[1]
    s = settings(tmp_path, start)
    run, parts = tmp_path / "run", []
    (run / "snapshot_exports").mkdir(parents=True)
    for i, n in enumerate(STEPS):
        save(run / "v0-a" / f"checkpoint-{n}", s, 0.1 * (i + 1))
        x2.link(run, STEPS, WORLD)
        parts.append(run / "snapshot_exports" / f"checkpoint-{n}")
        assert x3.main(["export", "--x", str(start), "--base", str(base), *flags(e), "--snapshot", str(run / "snapshots" / f"checkpoint-{n}"), "--out", str(parts[-1]), "--sibling", str(sib)]) == 0

    def verify(avg, name, use=parts, steps="30,40"):
        rc = x3.main(["verify", "--x", str(start), "--base", str(base), *flags(e), "--avg", str(avg), "--final", str(run / name), "--x-verify", f"{start}_verify.json", "--steps", steps,
                      "--checkpoint", str(run / "v0-a/checkpoint-40"), "--json", str(run / f"{name}_verify.json"), *map(str, use)])
        return rc, " ".join(json.loads((run / f"{name}_verify.json").read_text())["problems"])
    good, with_start = tmp_path / "good", tmp_path / "with_start"
    assert soup(parts, good)["ok"] and soup([start, *parts], with_start)["ok"]
    rc, why = verify(with_start, "w")
    assert rc == 1 and "not the 2 snapshots alone" in why and "the start model is in the average" in why and "not the mean" in why and not (run / "w").exists()
    k8 = tmp_path / "k8"
    shutil.copytree(good, k8)
    (k8 / "config.json").write_text((k8 / "config.json").read_text().replace('"num_experts_per_tok": 1', '"num_experts_per_tok": 2'))
    rc, why = verify(k8, "k")
    assert rc == 1 and "config.json differs from the start model's" in why and "top_k" in why
    assert "not the snapshots of steps" in verify(good, "s", steps="20,40")[1]
    assert verify(good, "export") == (0, "")
    v = json.loads((run / "export_verify.json").read_text())
    assert v["census"]["census"]["moe"]["top_k"] == 1 and v["snapshots"] == [str(p) for p in parts] and v["x"] == str(start)
    n = "model.language_model.layers.1.mlp.gate.weight"
    a, b = x2.tensors_of(run / "export")[n], x2.tensors_of(start)[n]
    assert np.allclose(x2.bf16(x2._bytes(a)) - x2.bf16(x2._bytes(b)), 0.15, atol=0.02)                          # (0.1 + 0.2) / 2, no start model in it


# ---- the chain with stubs -----------------------------------------------------------------------------------------------
STUB_SFT = r'''#!/bin/bash
# stub of train/sft.sh: runs a fake trainer whose command line carries --output_dir, as ms-swift's does
exec "$PY" "$X3_TEST_ROOT/trainer.py" "$PWD" "$@" --output_dir "$X3_TEST_ROOT/ckpt/$4" --end 1
'''
TRAINER = r'''
import json, os, shutil, sys, time
from pathlib import Path
args = sys.argv[2:]
sys.path[:0] = [os.environ["X3_REPO"], os.environ["X3_REPO"] + "/tests"]
import test_x3_chain as t
root = Path(os.environ["X3_TEST_ROOT"]); out = Path(args[args.index("--output_dir") + 1]); mode = os.environ.get("STUB", "")
(root / "calls").open("a").write(json.dumps({"args": args, "env": {k: os.environ.get(k) for k in ("SEED", "DATA_SEED", "TRAINABLE", "SAVE_STEPS", "MODEL_TYPE")}}) + "\n")
back = args[args.index("--resume_from_checkpoint") + 1] if "--resume_from_checkpoint" in args else None
k = len(list(out.glob("v*"))) if out.exists() else 0
v = out / f"v{k}-x"; v.mkdir(parents=True)
log = root / "logs" / f"sft_{args[3]}.log"; log.write_text("x\n")
total = 39 if mode == "steps" else 40
s0 = t.settings(root, args[0])
kw = json.loads(args[args.index("--lr_scheduler_kwargs") + 1]); s0["lr_scheduler_kwargs"] = kw
if mode == "wronglr": s0["lr_scheduler_kwargs"] = {**kw, "min_lr_ratio": 0.4}
rate = {i: t.x3.rate(i, 1e-5, 2, s0["lr_scheduler_kwargs"]) for i in range(41)}
def line(s):
    with (v / "logging.jsonl").open("a") as f: f.write(json.dumps({"loss": 0.07, "grad_norm": 0.1, "learning_rate": round(rate[s], 8), "global_step/max_steps": f"{s}/{total}"}) + "\n")
    with log.open("a") as f: f.write("s\n")
at = int(back.rsplit("-", 1)[1]) if back else 0
if not back: line(1)
time.sleep(0.8)
for s in range(at + 10, 41, 10):
    line(s - 5); time.sleep(0.5)
    line(s); time.sleep(0.2)
    crash = mode == "crash" and k == 0 and s == 40 or mode == "crash3" and s == 20 + 10 * min(k, 2) or mode == "crash1" and k == 0 and s == 10
    t.save(v / f"checkpoint-{s}", s0, s / 100, upto=5 if crash else 99)
    if crash: os._exit(9)
    for o in v.glob("checkpoint-*"):
        if o.name != f"checkpoint-{s}": shutil.rmtree(o)
    time.sleep(1.5 if s in t.STEPS else 0.5)
    if mode == "orphan" and s == 30: os.kill(int((root / "driver_pid").read_text()), 9); time.sleep(1)
    if mode == "slow" and s == 20: time.sleep(60)
    if mode == "stop" and s == 20 and k == 0: (root / "chain/STOP").write_text(""); time.sleep(30)
'''


@pytest.fixture
def world(tmp_path):
    base, sib, start, e = make_start(tmp_path)
    s, b = tmp_path / "chain", tmp_path / "bin"
    n2 = tmp_path / "n2state"
    for d in (s / "code/train", s / "state", s / "power", b, n2, tmp_path / "logs", tmp_path / "data", tmp_path / "scratch/larger_models/locks", tmp_path / "scratch/coordinator/moe",
              *[tmp_path / f"{q}/locks" for q in ("eval_moe", "eval_v95", "eval_v96")]):
        d.mkdir(parents=True)
    (n2 / "n2run.exported").write_text("")
    data = tmp_path / "data/full.jsonl"
    data.write_text("{}\n")
    (tmp_path / "boot").write_text("boot-1\n")
    (tmp_path / "trainer.py").write_text(TRAINER)
    for d in ("package", "tools", "data_engine", "configs"):
        shutil.copytree(REPO / d, s / "code" / d, ignore=shutil.ignore_patterns("__pycache__"))
    for f in ("x2_avg.py", "x3_avg.py"):
        shutil.copy(REPO / "train" / f, s / "code/train")
    for f, text in ((s / "code/train/sft.sh", STUB_SFT), (b / "uv", '#!/bin/bash\nshift 3; shift; exec "$PY" "$@"\n'),
                    (b / "nvidia-smi", '#!/bin/bash\ncase "$*" in *compute-apps*) cat "$X3_TEST_ROOT/apps_$2" 2>/dev/null; exit 0 ;; esac\ncat "$X3_TEST_ROOT/mem_$2" 2>/dev/null || echo 0\n'),
                    (b / "df", '#!/bin/bash\necho Avail; cat "$X3_TEST_ROOT/free" 2>/dev/null || echo 2000000000000\n'),
                    (s / "power/x3_power.sh", '#!/bin/bash\nexec 9>> "$(dirname "$0")/lock"; flock -n 9 || exit 1\necho "$RUNNAME $GPUS $OWN_W" >> "$X3_TEST_ROOT/power_calls"; sleep 1\n'),
                    (s / "power/x3_guard.sh", "#!/bin/bash\nexit 0\n")):
        f.write_text(text)
        f.chmod(0o755)
    (s / "CODE_COMMIT").write_text("0" * 40 + "\n")
    shutil.copy(REPO / "train/chain_x3.sh", s / "chain_x3.sh")
    env = {"TEST": 1, "K": 1, "FORM": "factor", "RUN": "smoke_x3_t", "START_MODEL": start, "START_VERIFY": f"{start}_verify.json", "PRUNED_BASE": base, "SIBLING": sib, "DATA": data, "DATA_SHA": 0,
           "MAX_STEPS": 40, "SAVE_STEPS": 10, "SNAP_STEPS": "30,40", "LR_KWARGS": f"'{json.dumps(KW)}'", "EXPECT_EXPERTS": 4, "EXPECT_TOPK": 1, "EXPECT_TOTAL": e["total"], "EXPECT_ACTIVE": e["active"],
           "EXPECT_TRAINED": e["trained"], "LATEST_START": "2099-01-01T00:00:00+01:00", "HARD_LATEST": "2099-01-02T00:00:00+01:00", "DROP_AT": "2099-01-03T00:00:00+01:00", "N2_STATE": n2, "N2_RUN": "n2run"}

    class World:
        root, chain, run, start, n2state, extra = tmp_path, s, tmp_path / "ckpt/smoke_x3_t", None, n2, {}

        def settings(self, **kw):
            env.update(kw)
            lines = (REPO / "train/x3.env.example").read_text().splitlines()
            (s / "x3.env").write_text("\n".join([ln for ln in lines if ln.split("=")[0] not in env] + [f"{k}={v}" for k, v in env.items()]) + "\n")
            for cmd in (f"cd {s}/code && find . -type f | sort | xargs sha256sum > ../PINS.code", f"sha256sum {start}/* {data} > {s}/PINS.files", f"cd {s} && sha256sum x3.env chain_x3.sh power/*.sh > PINS.env"):
                subprocess.run(cmd, shell=True, check=True)

        def env(self):
            return {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "PY": sys.executable, "X3_TEST_ROOT": str(tmp_path), "X3_REPO": str(REPO), "PYTHONDONTWRITEBYTECODE": "1", "X3_TEST_BOOT": str(tmp_path / "boot"),
                    "CONFIRM_S": "0", "POLL_S": "0.2", "WATCH_S": "0.2", "KEEP_S": "0.2", "GRACE_STEPS": "5", "GUARD_STEPS": "5", "LIVE_S": "1", "X3_TEST_REG": str(tmp_path / "reg"), **self.extra}

        def popen(self):
            p = subprocess.Popen([str(s / "chain_x3.sh"), "_drive", str(s)], env=self.env(), stdout=subprocess.DEVNULL, stderr=(s / "stderr").open("a"), start_new_session=True)
            (tmp_path / "driver_pid").write_text(str(p.pid))
            return p

        def drive(self, timeout=120):
            return self.popen().wait(timeout)

        def cmd(self, *a):
            return subprocess.run([str(s / "chain_x3.sh"), a[0], str(s), *a[1:]], env=self.env(), capture_output=True, text=True, timeout=60)

        def failed(self):
            return (s / "FAILED").read_text() if (s / "FAILED").exists() else ""

        def log(self):
            return (s / "chain.log").read_text()

        def calls(self):
            return [json.loads(q) for q in (tmp_path / "calls").read_text().splitlines()] if (tmp_path / "calls").exists() else []

        def resumed_from(self):
            return [c["args"][c["args"].index("--resume_from_checkpoint") + 1].removeprefix(str(self.run) + "/") if "--resume_from_checkpoint" in c["args"] else None for c in self.calls()]

        def kinds(self):
            return [(s / f"state/attempt_{i}").read_text().split("kind=")[1].split()[0] for i in range(1, 4) if (s / f"state/attempt_{i}").exists()]
    w = World()
    w.start = start
    w.settings()
    yield w
    subprocess.run(["pkill", "-f", str(tmp_path / "trainer.py")])


def test_the_chain_trains_averages_and_ends_done(world):
    assert world.drive() == 0, world.log()
    c, = world.calls()
    a = c["args"]
    assert a[:10] == [str(world.start), GPUS, str(world.root / "data/full.jsonl"), "smoke_x3_t", "2", "1e-5", "zero3", "40", "--router_aux_loss_coef", "0.001"]
    assert a[a.index("--lr_scheduler_type") + 1] == "warmup_stable_decay" and json.loads(a[a.index("--lr_scheduler_kwargs") + 1]) == KW and world.resumed_from() == [None]
    assert c["env"] == {"SEED": "44", "DATA_SEED": "44", "TRAINABLE": "moe_heal", "SAVE_STEPS": "10", "MODEL_TYPE": "qwen3_5_moe"}
    assert snaps(world.run) == ["checkpoint-30", "checkpoint-40"]                   # no snapshot of steps 10 and 20 is made or demanded
    v = json.loads((world.run / "export_verify.json").read_text())
    assert v["ok"] and [Path(p).name for p in v["snapshots"]] == ["checkpoint-30", "checkpoint-40"] and v["census"]["census"]["moe"]["top_k"] == 1
    assert [Path(i["export"]).name for i in json.loads((world.run / "export/soup_report.json").read_text())["ingredients"]] == ["checkpoint-30", "checkpoint-40"]
    log = world.log()
    assert (world.chain / "DONE").exists() and world.kinds() == ["start"] and log.index("released") < log.index("exporting") < log.index("averaging")
    assert (world.root / "power_calls").read_text().splitlines()[0] == f"smoke_x3_t {GPUS} 2600"
    assert "command not found" not in (world.chain / "stderr").read_text() and (world.chain / "stderr").read_text() == ""


@pytest.mark.parametrize("gpus", ["3,4,5,6", OUR_GPUS])
def test_all_locks_are_held_while_it_trains_and_free_afterwards(world, gpus):
    world.settings(GPUS=gpus)
    (world.root / "eval_moe/locks/gpu5.lock").write_text("")
    p = world.popen()
    until = time.time() + 30
    while not world.calls() and time.time() < until:
        time.sleep(0.05)
    locks = [world.root / f"{d}/locks/gpu0.lock" for d in ("eval_moe", "eval_v95", "eval_v96")] if gpus == OUR_GPUS else [world.root / "eval_moe/locks/gpu5.lock"]
    locks += [world.root / f"scratch/larger_models/locks/gpu{g}.lock" for g in gpus.split(",")]
    locks.append(world.root / "scratch/coordinator/moe/MOE_TRAINING.lock")
    free = [subprocess.run(["flock", "-n", str(k), "true"]).returncode == 0 for k in locks if k.exists() or pytest.fail(f"no {k}")]
    assert not any(free) and p.wait(90) == 0
    assert all(subprocess.run(["flock", "-n", str(k), "true"]).returncode == 0 for k in locks)


def test_a_crash_is_resumed_once_by_itself(world):
    world.extra = {"STUB": "crash"}
    assert world.drive() == 0, world.failed()
    assert world.resumed_from() == [None, "v0-x/checkpoint-30"] and world.kinds() == ["start", "auto"]
    src = [json.loads((world.run / f"snapshots/checkpoint-{s}/SNAPSHOT.json").read_text())["source"] for s in STEPS]
    assert src == [str(world.run / "v0-x/checkpoint-30"), str(world.run / "v1-x/checkpoint-40")]


def test_a_crash_before_the_first_save_starts_anew(world):
    world.extra = {"STUB": "crash1"}
    assert world.drive() == 0, world.failed()
    assert world.resumed_from() == [None, None]


def test_the_third_attempt_needs_a_reboot_and_is_the_last(world):
    world.extra = {"STUB": "crash3"}
    assert world.drive() == 1 and "needs a reboot" in world.failed() and world.kinds() == ["start", "auto"] and not (world.run / "export").exists()
    (world.chain / "FAILED").unlink()
    assert world.drive() == 1 and "needs a reboot" in world.failed() and len(world.calls()) == 2
    (world.chain / "FAILED").unlink()
    (world.root / "boot").write_text("boot-2\n")
    assert world.drive() == 1 and "all three attempts are used" in world.failed() and world.kinds() == ["start", "auto", "hand"]
    assert world.resumed_from() == [None, "v0-x/checkpoint-10", "v1-x/checkpoint-20"]
    (world.chain / "FAILED").unlink()
    (world.root / "boot").write_text("boot-3\n")
    assert world.drive() == 1 and "DROPPED: all three attempts are used" in world.failed() and len(world.calls()) == 3


def test_after_a_reboot_the_resume_by_hand_leaves_the_automatic_one(world):
    (world.chain / "state/attempt_1").write_text("2026-12-23T17:00:00+01:00 kind=start boot=boot-0\n")
    save(world.run / "v0-x/checkpoint-20", settings(world.root, world.start), 0.2)
    world.settings(LATEST_START="2020-01-01T00:00:00+01:00")                          # the latest start binds the start only
    world.extra = {"STUB": "crash3"}                                                 # its second run dies at step 30, its third at 40
    assert world.drive() == 1 and "all three attempts are used" in world.failed() and world.kinds() == ["start", "hand", "auto"] and world.resumed_from()[0] == "v0-x/checkpoint-20"


def test_the_driver_dies_and_no_snapshot_is_lost(world):
    world.extra = {"STUB": "orphan"}
    assert world.drive() == -9
    r = world.cmd("start")
    assert r.returncode == 1 and "still runs" in r.stdout
    until = time.time() + 40
    while subprocess.run(["pgrep", "-f", str(world.root / "trainer.py")], capture_output=True).stdout and time.time() < until:
        time.sleep(0.2)
    assert snaps(world.run) == ["checkpoint-30", "checkpoint-40"]
    assert world.drive() == 0 and len(world.calls()) == 1 and (world.chain / "DONE").exists()


def test_stop_ends_the_training_and_a_new_start_uses_the_resume(world):
    world.extra = {"STUB": "stop"}
    assert world.drive() == 1 and "STOP at step 20" in world.failed() and "DROPPED" not in world.failed()
    (world.chain / "FAILED").unlink(), (world.chain / "STOP").unlink()
    assert world.drive() == 0 and world.kinds() == ["start", "auto"] and world.resumed_from() == [None, "v0-x/checkpoint-20"]


@pytest.mark.parametrize("stub,why", [("wronglr", "DROPPED: learning rate off the curve"), ("steps", "DROPPED: the trainer plans 39 steps")])
def test_a_wrong_rate_or_length_ends_the_run_while_it_trains(world, stub, why):
    world.extra = {"STUB": stub}
    assert world.drive() == 1 and why in world.failed() and len(world.calls()) == 1 and "checkpoint-40" not in snaps(world.run)


def test_a_missing_snapshot_ends_the_run_before_the_next_save(world):
    (world.chain / "state/keeper.lock").write_text("")
    holder = subprocess.Popen(["flock", str(world.chain / "state/keeper.lock"), "sleep", "60"])      # no keeper can work
    time.sleep(0.2)
    assert world.drive() == 1
    holder.kill()
    assert "the snapshot of step 30 is missing" in world.failed() and "at step 35 before" in world.failed()


def test_the_disk_guard_ends_the_run_before_the_save(world):
    world.settings(OWN_PEAK_GB=10, OTHER_RESERVE_GB=0, CKPT_GB=100)
    (world.root / "free").write_text("405000000000\n")
    p = world.popen()
    until = time.time() + 30
    while not world.calls() and time.time() < until:
        time.sleep(0.05)
    (world.root / "free").write_text("390000000000\n")
    assert p.wait(60) == 1 and "would leave less than 300" in world.failed() and "DROPPED" not in world.failed() and snaps(world.run) == []


def test_not_all_steps_in_time_is_dropped(world):
    world.settings(DROP_AT=time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(time.time() + 7)))
    world.extra = {"STUB": "slow"}
    assert world.drive() == 1 and "DROPPED: not all steps by" in world.failed() and "at step 20/40" in world.failed() and len(world.calls()) == 1
    assert subprocess.run(["pgrep", "-f", str(world.root / "trainer.py")]).returncode == 1


@pytest.mark.parametrize("how", ["mark", "process"])
def test_it_waits_for_the_end_of_n2_on_its_gpus(world, how):
    world.settings(GPUS=OUR_GPUS)
    (world.n2state / "n2run.exported").unlink()
    other = None
    if how == "process":
        (world.n2state / "N2_TRAIN_ENDED").write_text("")
        other = subprocess.Popen(["bash", "-c", f'exec -a "sft.py --output_dir {world.root}/ckpt/n2run --end" sleep 60'])
    p = world.popen()
    time.sleep(2.5)
    assert p.poll() is None and world.calls() == [] and ("has not ended" if how == "mark" else "are alive") in world.log()
    if other:
        other.kill(), other.wait()
    else:
        (world.n2state / "N2_TRAIN_ENDED").write_text("")
    assert p.wait(90) == 0 and len(world.calls()) == 1


def holder(world, mark="--mmbu-27b-reservation"):
    """A process like our placeholder on lent GPUs, listed on GPUs 3 to 6 with its memory."""
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", mark])
    (world.root / "res.pid").write_text(f"{p.pid}\n")
    for g in GPUS.split(","):
        (world.root / f"mem_{g}").write_text("1553\n")
        (world.root / f"apps_{g}").write_text(f"{p.pid}\n")
    return p


def test_lent_gpus_with_our_placeholder_are_free_and_n2_does_not_matter(world):
    (world.n2state / "n2run.exported").unlink()                       # N2 trains on 1, 2 and 7
    world.settings(RES_PID_FILE=world.root / "res.pid")
    h = holder(world)
    try:
        assert "free for us" in world.cmd("check").stdout and world.drive() == 0, world.log()
        assert len(world.calls()) == 1 and world.calls()[0]["args"][1] == GPUS and (world.chain / "DONE").exists()
    finally:
        h.kill(), h.wait()


@pytest.mark.parametrize("case,why", [("foreign", "GPU 5 holds more than our placeholder"), ("mark", "holds 1553 MiB"), ("memory", "GPU 4 holds 3000 MiB"), ("dead", "holds 1553 MiB"), ("unnamed", "holds 1553 MiB")])
def test_lent_gpus_with_anything_else_are_not_free(world, case, why):
    soon = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(time.time() + 4))
    world.settings(LATEST_START=soon, **({} if case == "unnamed" else {"RES_PID_FILE": world.root / "res.pid"}))
    h = holder(world, "--something-else" if case == "mark" else "--mmbu-27b-reservation")
    if case == "foreign":
        (world.root / "apps_5").write_text(f"{h.pid}\n{os.getpid()}\n")
    elif case == "memory":
        (world.root / "mem_4").write_text("3000\n")
    elif case == "dead":
        h.kill(), h.wait()
    try:
        assert world.drive() == 1 and why in world.failed() and world.calls() == [], world.failed()
    finally:
        h.kill(), h.wait()


@pytest.mark.parametrize("case,why", [("late", "not launched by"), ("n2", "last reason: N2's training has not ended"), ("gpu", "GPU 7 holds 500 MiB"), ("lock", "eval_v95/locks/gpu0.lock is held"),
                                      ("lock7", "gpu7.lock is held"), ("moe", "MOE_TRAINING.lock is held"), ("disk", "own peak"), ("env", "differs from PINS.env"), ("power", "differs from PINS.env"),
                                      ("code", "differs from PINS.code"), ("model", "a pinned file differs"), ("record", "is the start model"), ("stop", "STOP"), ("exists", "exists already"), ("dropped", "DROPPED")])
def test_the_guards_refuse_without_training(world, case, why):
    soon = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(time.time() + 4))
    world.settings(LATEST_START="2020-01-01T00:00:00+01:00" if case == "late" else soon, GPUS=OUR_GPUS, **({"DROP_AT": "2020-01-01T00:00:00+01:00"} if case == "dropped" else {}))
    lock = {"lock": "eval_v95/locks/gpu0.lock", "lock7": "scratch/larger_models/locks/gpu7.lock", "moe": "scratch/coordinator/moe/MOE_TRAINING.lock"}.get(case)
    holder = subprocess.Popen(["flock", str(world.root / lock), "sleep", "30"]) if lock else None
    if case == "n2":
        (world.n2state / "n2run.exported").unlink()
    elif case == "gpu":
        (world.root / "mem_7").write_text("500\n")
    elif case == "disk":
        (world.root / "free").write_text("700000000000\n")
    elif case == "env":
        (world.chain / "x3.env").open("a").write("LATEST_START=2099-01-01\n")
    elif case == "power":
        (world.chain / "power/x3_power.sh").open("a").write("#\n")
    elif case == "code":
        (world.chain / "code/train/sft.sh").open("a").write("#\n")
    elif case == "model":
        (world.start / "config.json").open("a").write(" ")
    elif case == "record":
        f = Path(f"{world.start}_verify.json")
        f.write_text(f.read_text().replace('"form": "factor"', '"form": "plain"'))
    elif case == "stop":
        (world.chain / "STOP").write_text("")
    elif case == "exists":
        world.run.mkdir()
    time.sleep(0.3)
    assert world.drive() == 1 and why in world.failed() and world.calls() == []
    if holder:
        holder.kill()


def test_go_and_the_committed_line(world):
    """With GO required: the whole chain runs on the committed line; without GO, or with any wrong field or time, nothing starts."""
    reg = world.root / "reg"
    (reg / "docs").mkdir(parents=True)
    doc = reg / "docs/overhaul_addendum_x3_2026-12-23.md"
    s = settings(world.root, world.start)

    def git(*a):
        return subprocess.run(["git", "-C", str(reg), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True, text=True).stdout.strip()

    def commit(text):
        doc.write_text(text)
        git("add", "."), git("commit", "-m", "x")
        return git("rev-parse", "HEAD")
    git("init", "-b", "registry-v1")
    line, yes = "X3-RECIPE: " + json.dumps(s) + "\n", "## Approval\n- The user, 2026-12-23: yes.\n"
    none, wrong = commit(yes), commit(yes + "X3-RECIPE: " + json.dumps({**s, "seed": 43}) + "\n")
    still_open, new = commit(line + "## Approval\n- **Open.** Asked on 2026-12-23.\n"), commit(line + yes)
    world.settings(LATEST_START="2099-01-01T00:00:00+01:00")
    world.extra = {"X3_TEST_GO": "1"}
    go = world.chain / "GO"
    ok = f"RECIPE_COMMIT={new}\nAPPROVED=the user, 2026-12-23 12:00 CET\nLATEST_START=2099-01-01T00:00:00+01:00\n"
    r = world.cmd("start")
    assert r.returncode == 1 and "no " in r.stdout and "GO" in r.stdout
    assert world.drive() == 1 and "GO" in world.failed() and world.calls() == []
    (world.chain / "FAILED").unlink()
    for text, why in ((ok.replace(new, none), "0 X3-RECIPE lines"), (ok.replace(new, wrong), "seed is 44, not 43"), (ok.replace(new, still_open), "still says that the approval is open"), (ok.replace(new, "f" * 40), "not a commit"),
                      (ok.replace("APPROVED", "ASKED"), "no APPROVED"), (ok.rsplit("LATEST", 1)[0], "no LATEST_START"), (ok.replace("2099-01-01", "2099-01-05"), "after 2099-01-02")):
        go.write_text(text)
        r = world.cmd("start")
        assert r.returncode == 1 and why in r.stdout, r.stdout
    go.write_text(ok.replace("2099-01-01T00", "2099-01-01T12"))
    assert "(the second window)" in world.cmd("check").stdout
    go.write_text(ok)
    os.utime(go, (1, 1))
    assert "older than the recipe" in world.cmd("start").stdout
    os.utime(go)
    assert "check: passed" in world.cmd("check").stdout and world.calls() == []
    assert world.drive() == 0 and "against" not in world.failed() and f"GO: recipe {new}" in world.log()


def test_outside_a_test_only_the_recipe_passes(world):
    """recipe_ok with TEST=0 on the example settings: any other value is refused."""
    fn = subprocess.run(["bash", "-c", f"sed -n '/^AVERAGE=/p;/^sec()/p;/^settings_json()/,/^}}/p;/^recipe_ok()/,/^}}/p' {REPO}/train/chain_x3.sh"], capture_output=True, text=True).stdout
    base = (REPO / "train/x3.env.example").read_text().replace("\nK=\n", "\nK=5\n").replace("\nFORM=\n", "\nFORM=factor\n")
    kc, sv = world.root / "K_CHOSEN", world.root / "sv.json"
    kc.write_text("K=5\nFORM=factor\nRULE_OUTPUT_SHA256=0\n")
    sv.write_text(json.dumps({"ok": True, "k": 5, "form": "factor", "export_final": "/home/prachh/work/mmbu/ckpt/x3_start_k5"}))
    stub = f'avg() {{ ( cd {REPO} && {sys.executable} -m "${{@/#*_verify.json/{sv}}}" ); }}'

    def call(**kw):
        extra = "\n".join(f"{k}='{v}'" for k, v in {"K_CHOSEN": kc, **kw}.items())
        return subprocess.run(["bash", "-c", f"{base}\n{extra}\nTEST=0; W=/home/prachh/work/mmbu\n{fn}\n{stub}\nrecipe_ok"], capture_output=True, text=True)
    r = call()
    assert r.returncode == 0, r.stdout + r.stderr
    procs = {}
    for kw in ({"LR": "1.1e-5"}, {"SEED": "42"}, {"EPOCHS": "3"}, {"GPUS": "1,2,7"}, {"SAVE_STEPS": "1000"}, {"SNAP_STEPS": "10256"}, {"MAX_STEPS": "-1"}, {"START_MODEL": "/x"}, {"DATA": "/x"}, {"RUN": "smoke_x3_t"},
               {"K": "4"}, {"FORM": "plain"}, {"DEEPSPEED": "zero2"}, {"EXPECT_ACTIVE": "1"}, {"DROP_AT": "2026-12-26T12:00:00+01:00"}, {"HARD_LATEST": "2026-12-25T12:00:00+01:00"}, {"EXPECT_TOPK": "8"},
               {"LR_KWARGS": "{}"}, {"N2_RUN": "x"}, {"WARMUP": "0.0"}, {"DATA_SHA": "0"}):
        procs[str(kw)] = call(**kw).returncode
    assert all(v == 1 for v in procs.values()), procs
