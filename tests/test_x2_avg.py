"""X2's chain without a teacher (train/chain_x2.sh, train/x2_avg.py): completeness, snapshots, resume, average, guards and end
states. The trainer, uv and nvidia-smi are stubs; export, average and verification are the real code on toy models."""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_export_moe import _base, _bf16, _config, _sibling, _st, _toy_tensors  # noqa: E402

from package.export import export  # noqa: E402
from package.soup import soup  # noqa: E402
from train import x2_avg as x2  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
WORLD, STEPS = 3, [20, 40]


def toy(shift):
    """The toy MoE with only moe_heal's tensors moved by shift."""
    t = _toy_tensors(np.random.default_rng(0))
    return {n: (d, a + shift if x2.TRAINED.match(n) else a) for n, (d, a) in t.items()}


def z(f):
    with zipfile.ZipFile(f, "w") as q:
        q.writestr("data", "x")


def save(ck: Path, shift=0.1, upto=99, lr=4.33e-6, total=40):
    """A checkpoint as the trainer writes it, in its order; upto cuts the save short (the crash)."""
    n = x2.step_of(ck)
    ck.mkdir(parents=True)
    z0 = [lambda: _st(ck / "model.safetensors", toy(shift)),
          lambda: ((ck / "config.json").write_text(json.dumps(_config())), (ck / "args.json").write_text("{}")),
          lambda: ((ck / f"global_step{n}").mkdir(), [z(ck / f"global_step{n}" / f"{p}zero_pp_rank_{r}_mp_rank_00_{k}_states.pt")
                                                      for r in range(WORLD) for p, k in (("", "model"), ("bf16_", "optim"))]),
          lambda: (ck / "latest").write_text(f"global_step{n}"),
          lambda: [z(ck / f"rng_state_{r}.pth") for r in range(WORLD)],
          lambda: (ck / "trainer_state.json").write_text(json.dumps({"global_step": n, "max_steps": total, "log_history": [
              {"step": s, "loss": 0.07, "grad_norm": 0.5, "learning_rate": lr * min(1, s / 2)} for s in [1, *range(10, n + 1, 10)]]}))]
    for f in z0[:upto]:
        f()
    return ck


@pytest.fixture
def run(tmp_path):
    return tmp_path / "ckpt" / "smoke_x2avg_t"


def snaps(run):
    return sorted(p.name for p in (run / "snapshots").glob("[!.]*")) if (run / "snapshots").exists() else []


# ---- completeness and links -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("upto", range(6))
def test_a_half_written_save_never_counts(run, upto):
    ck = save(run / "v0-a" / "checkpoint-20", upto=upto)
    assert x2.problem(ck, WORLD) and x2.link(run, STEPS, WORLD) == [] and x2.resume(run, STEPS, WORLD) == ""


@pytest.mark.parametrize("what", ["weights", "optimizer", "rng", "rank", "latest", "state", "index"])
def test_a_cut_or_foreign_file_is_seen(run, what):
    ck = save(run / "v0-a" / "checkpoint-20")
    assert x2.problem(ck, WORLD) is None
    cut = {"weights": ck / "model.safetensors", "optimizer": ck / "global_step20/bf16_zero_pp_rank_2_mp_rank_00_optim_states.pt", "rng": ck / "rng_state_1.pth"}
    if what in cut:
        cut[what].write_bytes(cut[what].read_bytes()[:-9])
    elif what == "rank":
        (ck / "global_step20/bf16_zero_pp_rank_1_mp_rank_00_optim_states.pt").unlink()
    elif what == "latest":
        (ck / "latest").write_text("global_step10")
    elif what == "state":
        (ck / "trainer_state.json").write_text('{"global_step": 2')
    else:
        (ck / x2.INDEX).write_text('{"weight_map": {}}')
    assert x2.problem(ck, WORLD)
    assert x2.link(run, STEPS, WORLD) == []


def test_a_snapshot_survives_the_rotation_and_is_made_once(run):
    ck = save(run / "v0-a" / "checkpoint-20")
    (ck / "fp32_overrides.safetensors").write_bytes(b"x")
    want = (ck / "model.safetensors").read_bytes()
    save(run / "v0-a" / "checkpoint-30")                                      # not a snapshot step
    assert x2.link(run, STEPS, WORLD) == ["checkpoint-20"] and x2.link(run, STEPS, WORLD) == []
    assert (ck / "model.safetensors").stat().st_nlink == 2
    shutil.rmtree(ck)
    d = run / "snapshots" / "checkpoint-20"
    assert (d / "model.safetensors").read_bytes() == want and x2.snapshot_problem(d) is None
    assert sorted(p.name for p in d.iterdir()) == ["SNAPSHOT.json", "args.json", "config.json", "latest", "model.safetensors", "trainer_state.json"]
    assert x2.link(run, STEPS, WORLD) == []


@pytest.mark.parametrize("where", ["link", "write"])
def test_disk_full_while_linking_leaves_nothing_and_is_repeated(run, monkeypatch, capsys, where):
    save(run / "v0-a" / "checkpoint-20")
    real, wt = os.link, Path.write_text

    def no_link(a, b, **k):
        if str(a).endswith("config.json"):
            raise OSError(28, "No space left on device")
        real(a, b, **k)

    def no_write(self, *a, **k):
        if self.name == "SNAPSHOT.json":
            wt(self, "{")
            raise OSError(28, "No space left on device")
        return wt(self, *a, **k)
    with monkeypatch.context() as m:
        m.setattr(os, "link", no_link) if where == "link" else m.setattr(Path, "write_text", no_write)
        assert x2.link(run, STEPS, WORLD) == [] and "No space" in capsys.readouterr().err
    assert snaps(run) == []
    assert x2.link(run, STEPS, WORLD) == ["checkpoint-20"]


def test_a_leftover_partial_folder_does_not_count(run):
    save(run / "v0-a" / "checkpoint-20")
    p = run / "snapshots" / ".partial" / "checkpoint-20"
    p.mkdir(parents=True)
    (p / "config.json").write_text("{}")
    assert snaps(run) == []
    assert x2.link(run, STEPS, WORLD) == ["checkpoint-20"] and x2.snapshot_problem(run / "snapshots" / "checkpoint-20") is None


# ---- resume -----------------------------------------------------------------------------------------------------------
def test_resume_after_a_crash_in_the_second_save(run):
    a = save(run / "v0-a" / "checkpoint-20")
    x2.link(run, STEPS, WORLD)
    save(run / "v0-a" / "checkpoint-40", upto=5)
    assert x2.link(run, STEPS, WORLD) == [] and x2.resume(run, STEPS, WORLD) == str(a)
    b = save(run / "v1-b" / "checkpoint-40", 0.3)
    assert x2.link(run, STEPS, WORLD) == ["checkpoint-40"]
    assert json.loads((run / "snapshots/checkpoint-40/SNAPSHOT.json").read_text())["source"] == str(b)
    bad, info = x2.trained(run, STEPS, WORLD, 40, 4.33e-6, 0.03)
    assert bad == [] and info["attempts"] == 2


def test_resume_refuses_a_lost_or_a_doubled_snapshot(run):
    ck = save(run / "v0-a" / "checkpoint-20")
    with pytest.raises(x2.SnapshotError, match="missing"):
        x2.resume(run, STEPS, WORLD)
    x2.link(run, STEPS, WORLD)
    shutil.rmtree(ck)
    with pytest.raises(x2.SnapshotError, match="lie after"):
        x2.resume(run, STEPS, WORLD)
    save(run / "v1-b" / "checkpoint-20", 0.3)
    with pytest.raises(x2.SnapshotError, match="second complete save"):
        x2.link(run, STEPS, WORLD)


@pytest.mark.parametrize("change,why", [("cosine", "schedule"), ("nan", "non-finite"), ("short", "max_steps"), ("lost", "snapshot 20")])
def test_trained_refuses(run, change, why):
    save(run / "v0-a" / "checkpoint-20")
    ck = save(run / "v0-a" / "checkpoint-40")
    x2.link(run, STEPS, WORLD)
    assert x2.trained(run, STEPS, WORLD, 40, 4.33e-6, 0.03)[0] == []
    f = ck / "trainer_state.json"
    s = json.loads(f.read_text())
    if change == "cosine":
        s["log_history"][-1]["learning_rate"] *= 0.9
    elif change == "nan":
        s["log_history"][2]["loss"] = float("nan")
    elif change == "short":
        s["max_steps"] = 41
    else:
        shutil.rmtree(run / "snapshots/checkpoint-20")
    f.write_text(json.dumps(s))
    assert why in " ".join(x2.trained(run, STEPS, WORLD, 40, 4.33e-6, 0.03)[0])


# ---- a toy X and the average ------------------------------------------------------------------------------------------
def make_x(root: Path):
    """The pruned base, its sibling, and X's verified export under root/ckpt."""
    from tools.moe.verify_export import verify_export
    base, sib = _base(root / "ckpt/pruned"), _sibling(root / "sib")
    ck = root / "x_ck"
    ck.mkdir()
    _st(ck / "model.safetensors", toy(0.0))
    (ck / "config.json").write_text(json.dumps(_config()))
    x = root / "ckpt/x/export"
    assert export(ck, x, str(sib), None, base)["ok"]
    v = verify_export(ck, x, sib, base, {})
    (root / "ckpt/x/export_verify.json").write_text(json.dumps(v, indent=2))
    assert v["ok"], v["problems"]
    c = v["census"]["census"]
    n = sum(a.size for k, (_, a) in toy(0).items() if x2.TRAINED.match(k))
    return base, sib, x, {"total": c["total"], "active": c["active"], "experts": 4, "top_k": 2, "trained": n}


def flags(e):
    return [f"--{k.replace('_', '-')}={v}" for k, v in e.items()]


def test_export_average_and_verification(tmp_path, run):
    base, sib, x, e = make_x(tmp_path)
    parts = []
    for i, s in enumerate(STEPS):
        save(run / "v0-a" / f"checkpoint-{s}", 0.1 * (i + 1))
        x2.link(run, STEPS, WORLD)
        parts.append(run / "snapshot_exports" / f"checkpoint-{s}")
        parts[-1].parent.mkdir(exist_ok=True)
        cmd = ["export", "--x", str(x), "--base", str(base), *flags(e), "--snapshot", str(run / "snapshots" / f"checkpoint-{s}"), "--out", str(parts[-1]), "--sibling", str(sib)]
        assert x2.main(cmd) == 0 and x2.main(cmd) == 0
    tmp = run / "export.unverified"
    assert soup([x, *parts], tmp)["ok"]

    def verify(avg, name):
        return x2.main(["verify", "--x", str(x), "--base", str(base), *flags(e), "--avg", str(avg), "--final", str(run / name), "--x-verify", str(x.parent / "export_verify.json"),
                        "--checkpoint", str(run / "v0-a/checkpoint-40"), "--json", str(run / f"{name}_verify.json"), "--every", "1", *map(str, parts)])

    def broken(name, tensor, fn):
        d = run / name
        shutil.copytree(tmp, d)
        f = d / "model.safetensors"
        t = next(q for q in x2.tensors_of(d).items() if q[0].endswith(tensor))[1]
        raw = bytearray(f.read_bytes())
        raw[t[3]:t[4]] = fn(bytes(raw[t[3]:t[4]]))
        f.write_bytes(raw)
        assert verify(d, name + "_final") == 1 and not (run / (name + "_final")).exists()
        return " ".join(json.loads((run / f"{name}_final_verify.json").read_text())["problems"])
    assert "untrained tensors differ" in broken("b1", "experts.down_proj", lambda b: b[:-2] + b"\x01\x02")
    assert "NaN or Inf" in broken("b2", "mlp.gate.weight", lambda b: _bf16(np.array([np.inf])) + b[2:])
    assert "not the mean" in broken("b3", "gate_up_proj", lambda b: bytes([b[0] ^ 1]) + b[1:])
    q = x2.tensors_of(x)["model.language_model.layers.0.mlp.gate.weight"]
    assert "trained groups" in broken("b4", "layers.0.mlp.gate.weight", lambda b: x2._bytes(q))
    assert verify(tmp, "export") == 0 and (run / "export").is_dir() and not tmp.exists()
    v = json.loads((run / "export_verify.json").read_text())
    assert v["ok"] and v["export_final"] == str(run / "export") and v["against_x"]["trained_params"] == e["trained"]
    a, xs = x2.tensors_of(run / "export"), x2.tensors_of(x)
    n = "model.language_model.layers.1.mlp.gate.weight"
    assert np.allclose(x2.bf16(x2._bytes(a[n])) - x2.bf16(x2._bytes(xs[n])), 0.1, atol=0.02)                    # (0 + 0.1 + 0.2) / 3


# ---- the chain with stubs ---------------------------------------------------------------------------------------------
STUB_SFT = r'''#!/bin/bash
# stub of train/sft.sh: runs a fake trainer whose command line carries --output_dir, as ms-swift's does
exec "$PY" "$X2_TEST_ROOT/trainer.py" "$PWD" "$@" --output_dir "$X2_TEST_ROOT/ckpt/$4" --end 1
'''
TRAINER = r'''
import json, os, shutil, sys, time
from pathlib import Path
code, args = sys.argv[1], sys.argv[2:]
sys.path[:0] = [os.environ["X2_REPO"], os.environ["X2_REPO"] + "/tests"]
import test_x2_avg as t
root = Path(os.environ["X2_TEST_ROOT"]); out = Path(args[args.index("--output_dir") + 1]); mode = os.environ.get("STUB", "")
(root / "calls").open("a").write(json.dumps({"args": args, "env": {k: os.environ.get(k) for k in ("SEED", "DATA_SEED", "TRAINABLE", "SAVE_STEPS", "MODEL_TYPE")}}) + "\n")
back = args[args.index("--resume_from_checkpoint") + 1] if "--resume_from_checkpoint" in args else None
k = len(list(out.glob("v*"))) if out.exists() else 0
v = out / f"v{k}-x"; v.mkdir(parents=True)
log = root / "logs" / f"sft_{args[3]}.log"; log.write_text("x\n")
total = 39 if mode == "steps" else 40
def line(s): (v / "logging.jsonl").open("a").write(json.dumps({"loss": 0.07, "global_step/max_steps": f"{s}/{total}"}) + "\n"); log.open("a").write("s\n")
at = int(back.rsplit("-", 1)[1]) if back else 0
line(at + 1); time.sleep(1.5)
for s in range(at + 10, 41, 10):
    line(s); time.sleep(0.3)
    if s % 20 == 0:
        crash = mode == "crash" and k == 0 and s == 40 or mode == "crash2" and s == 40
        t.save(v / f"checkpoint-{s}", s / 100, upto=5 if crash else 99, lr=4.33e-6)
        if crash: os._exit(9)
        for o in v.glob("checkpoint-*"):
            if o.name != f"checkpoint-{s}": shutil.rmtree(o)
        time.sleep(4)
    if mode == "orphan" and s == 30: os.kill(int((root / "driver_pid").read_text()), 9); time.sleep(1)
'''


@pytest.fixture
def world(tmp_path):
    base, sib, x, e = make_x(tmp_path)
    s, b = tmp_path / "chain", tmp_path / "bin"
    for d in (s / "code/train", s / "state", b, tmp_path / "logs", tmp_path / "data", tmp_path / "eval_v96/locks",
              tmp_path / "scratch/larger_models/locks", tmp_path / "scratch/coordinator/moe"):
        d.mkdir(parents=True)
    data = tmp_path / "data/full.jsonl"
    data.write_text("{}\n")
    (tmp_path / "trainer.py").write_text(TRAINER)
    for d in ("package", "tools", "data_engine", "configs"):
        shutil.copytree(REPO / d, s / "code" / d, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(REPO / "train/x2_avg.py", s / "code/train/x2_avg.py")
    for f, text in ((s / "code/train/sft.sh", STUB_SFT), (b / "uv", '#!/bin/bash\nshift 3; shift; exec "$PY" "$@"\n'),
                    (b / "nvidia-smi", '#!/bin/bash\ncat "$X2_TEST_ROOT/mem_$2" 2>/dev/null || echo 0\n'),
                    (b / "df", '#!/bin/bash\necho Avail; cat "$X2_TEST_ROOT/free" 2>/dev/null || echo 2000000000000\n')):
        f.write_text(text)
        f.chmod(0o755)
    (s / "CODE_COMMIT").write_text("0" * 40 + "\n")
    shutil.copy(REPO / "train/chain_x2.sh", s / "chain_x2.sh")
    env = {"TEST": 1, "RUN": "smoke_x2avg_t", "START_MODEL": x, "START_VERIFY": x.parent / "export_verify.json", "PRUNED_BASE": base, "SIBLING": sib,
           "DATA": data, "MAX_STEPS": 40, "TOTAL_STEPS": 40, "SAVE_STEPS": 20, "SNAP_STEPS": "20,40", "EXPECT_EXPERTS": 4, "EXPECT_TOPK": 2,
           "EXPECT_TOTAL": e["total"], "EXPECT_ACTIVE": e["active"], "EXPECT_TRAINED": e["trained"], "LATEST_START": "2099-01-01T00:00:00+01:00"}

    model = x

    class World:
        root, chain, run, x, extra = tmp_path, s, tmp_path / "ckpt/smoke_x2avg_t", model, {}

        def settings(self, **kw):
            env.update(kw)
            lines = (REPO / "train/x2.env.example").read_text().splitlines()
            (s / "x2.env").write_text("\n".join([ln for ln in lines if ln.split("=")[0] not in env] + [f"{k}={v}" for k, v in env.items()]) + "\n")
            for cmd in (f"cd {s}/code && find . -type f | sort | xargs sha256sum > ../PINS.code", f"sha256sum {model}/* {data} > {s}/PINS.files", f"cd {s} && sha256sum x2.env chain_x2.sh > PINS.env"):
                subprocess.run(cmd, shell=True, check=True)

        def env(self):
            return {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "PY": sys.executable, "X2_TEST_ROOT": str(tmp_path), "X2_REPO": str(REPO), "PYTHONDONTWRITEBYTECODE": "1",
                    "CONFIRM_S": "0", "POLL_S": "0.2", "WATCH_S": "0.3", "KEEP_S": "0.3", "GRACE_STEPS": "10", "GUARD_STEPS": "10", "X2_TEST_REG": str(tmp_path / "reg"), **self.extra}

        def drive(self, timeout=120):
            p = subprocess.Popen([str(s / "chain_x2.sh"), "_drive", str(s)], env=self.env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            (tmp_path / "driver_pid").write_text(str(p.pid))
            return p.wait(timeout)

        def cmd(self, *a):
            return subprocess.run([str(s / "chain_x2.sh"), *a, str(s)], env=self.env(), capture_output=True, text=True, timeout=60)

        def failed(self):
            return (s / "FAILED").read_text() if (s / "FAILED").exists() else ""

        def calls(self):
            return [json.loads(q) for q in (tmp_path / "calls").read_text().splitlines()] if (tmp_path / "calls").exists() else []
    w = World()
    w.settings()
    yield w
    subprocess.run(["pkill", "-f", str(tmp_path / "trainer.py")])


def test_the_chain_trains_averages_and_ends_done(world):
    assert world.drive() == 0, (world.chain / "chain.log").read_text()
    assert (world.chain / "DONE").exists() and (world.run / "export/soup_report.json").exists()
    c, = world.calls()
    a = c["args"]
    assert a[1:9] == ["1,2,7", str(world.root / "data/full.jsonl"), "smoke_x2avg_t", "1", "4.33e-6", "zero3", "40", "--router_aux_loss_coef"]
    assert a[0] == str(world.x) and a[a.index("--lr_scheduler_type") + 1] == "constant_with_warmup" and "--resume_from_checkpoint" not in a
    assert c["env"] == {"SEED": "43", "DATA_SEED": "43", "TRAINABLE": "moe_heal", "SAVE_STEPS": "20", "MODEL_TYPE": "qwen3_5_moe"}
    assert snaps(world.run) == ["checkpoint-20", "checkpoint-40"] and json.loads((world.run / "export_verify.json").read_text())["ok"]
    log = (world.chain / "chain.log").read_text()
    held = [k for k in (world.root / "scratch/larger_models/locks").glob("*.lock") if subprocess.run(["flock", "-n", str(k), "true"]).returncode]
    assert held == []
    assert log.index("released") < log.index("exporting") < log.index("averaging")


def test_a_crash_in_a_save_is_resumed_once(world):
    world.extra = {"STUB": "crash"}
    assert world.drive() == 0, world.failed()
    a, b = world.calls()
    assert b["args"][b["args"].index("--resume_from_checkpoint") + 1] == str(world.run / "v0-x/checkpoint-20")
    src = [json.loads((world.run / f"snapshots/checkpoint-{s}/SNAPSHOT.json").read_text())["source"] for s in STEPS]
    assert src == [str(world.run / "v0-x/checkpoint-20"), str(world.run / "v1-x/checkpoint-40")]


def test_two_crashes_drop_x2(world):
    world.extra = {"STUB": "crash2"}
    assert world.drive() == 1 and "DROPPED" in world.failed() and len(world.calls()) == 2 and not (world.run / "export").exists()
    (world.chain / "FAILED").unlink()
    assert world.drive() == 1 and "both attempts" in world.failed() and len(world.calls()) == 2


def test_the_driver_dies_and_no_snapshot_is_lost(world):
    world.extra = {"STUB": "orphan"}
    assert world.drive() == -9
    r = world.cmd("start")
    assert r.returncode == 1 and "still runs" in r.stdout
    until = time.time() + 40
    while subprocess.run(["pgrep", "-f", str(world.root / "trainer.py")], capture_output=True).stdout and time.time() < until:
        time.sleep(0.3)
    assert {"checkpoint-20", "checkpoint-40"} <= set(snaps(world.run))
    assert world.drive() == 0 and len(world.calls()) == 1 and (world.chain / "DONE").exists()


def test_the_disk_guard_ends_the_run_before_the_save(world):
    world.settings(SAVE_STEPS=20, OWN_PEAK_GB=10, OTHER_RESERVE_GB=0, CKPT_GB=100)
    (world.root / "free").write_text("350000000000\n")
    assert world.drive() == 1
    assert "would leave less than 300" in world.failed() and "DROPPED" not in world.failed()
    assert "checkpoint-40" not in snaps(world.run) and len(world.calls()) == 1


def test_another_step_count_than_the_recipes_ends_the_run(world):
    world.extra = {"STUB": "steps"}
    assert world.drive() == 1 and "plans 39 steps" in world.failed()


@pytest.mark.parametrize("case,why", [("late", "not launched by"), ("gpu", "GPU 7 holds 500 MiB"), ("lock", "gpu2.lock is held"), ("moe", "MOE_TRAINING.lock is held"), ("disk", "own peak"),
                                      ("env", "differs from PINS.env"), ("code", "differs from PINS.code"), ("model", "a pinned file differs"), ("stop", "STOP"), ("exists", "exists already")])
def test_the_guards_refuse_without_training(world, case, why):
    soon = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(time.time() + 4))
    world.settings(LATEST_START="2020-01-01T00:00:00+01:00" if case == "late" else soon)
    lock = {"lock": "scratch/larger_models/locks/gpu2.lock", "moe": "scratch/coordinator/moe/MOE_TRAINING.lock"}.get(case)
    holder = subprocess.Popen(["flock", str(world.root / lock), "sleep", "30"]) if lock else None
    if case == "gpu":
        (world.root / "mem_7").write_text("500\n")
    elif case == "disk":
        (world.root / "free").write_text("900000000000\n")
    elif case == "env":
        (world.chain / "x2.env").open("a").write("LATEST_START=2099-01-01\n")
    elif case == "code":
        (world.chain / "code/train/sft.sh").open("a").write("#\n")
    elif case == "model":
        (world.x / "config.json").open("a").write(" ")
    elif case == "stop":
        (world.chain / "STOP").write_text("")
    elif case == "exists":
        world.run.mkdir()
    time.sleep(0.3)
    assert world.drive() == 1 and why in world.failed() and world.calls() == []
    if holder:
        holder.kill()


def test_only_the_recipe_and_only_with_go(world):
    reg = world.root / "reg"
    (reg / "docs").mkdir(parents=True)
    doc = reg / "docs/overhaul_addendum_larger_2026-12-22.md"

    def git(*a):
        return subprocess.run(["git", "-C", str(reg), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-b", "registry-v1")
    doc.write_text("nothing\n")
    git("add", "."), git("commit", "-m", "a")
    old = git("rev-parse", "HEAD")
    doc.write_text("rate 4.33e-6, 6,750 steps\n")
    git("commit", "-am", "b")
    new, go = git("rev-parse", "HEAD"), world.chain / "GO"
    fn = subprocess.run(["bash", "-c", f"sed -n '/^latest_start()/p;/^recipe_ok()/,/^}}/p;/^go_ok()/,/^}}/p' {REPO}/train/chain_x2.sh"], capture_output=True, text=True).stdout

    def call(f, **kw):
        ex = dict(ln.split("#")[0].strip().split("=", 1) for ln in (REPO / "train/x2.env.example").read_text().splitlines() if ln and ln[0] != "#")
        ex.update(TEST="0", S=str(world.chain), REG=str(reg), W="/home/prachh/work/mmbu", C="/home/prachh/work/mmbu/ckpt", **kw)
        return subprocess.run(["bash", "-c", "\n".join(f"{k}='{v}'" for k, v in ex.items()) + "\n" + fn + f"\n{f}"], capture_output=True, text=True)
    assert call("recipe_ok").returncode == 0
    for kw in ({"LR": "1e-5"}, {"SEED": "42"}, {"EPOCHS": "2"}, {"GPUS": "1,2,3"}, {"GPUS": "1,2"}, {"SAVE_STEPS": "1000"}, {"SNAP_STEPS": "6750"}, {"MAX_STEPS": "40"},
               {"START_MODEL": "/x"}, {"DATA": "/x"}, {"RUN": "smoke_x2avg_t"}):
        assert call("recipe_ok", **kw).returncode == 1, kw
    ok = f"RECIPE_COMMIT={new}\nAPPROVED=the user, 2026-12-22 15:50 CET\n"
    assert "no " in call("go_ok").stdout
    for text, why in ((ok.replace(new, old), "does not state"), (ok.replace(new, "f" * 40), "not a commit"), (f"RECIPE_COMMIT={new}\n", "APPROVED"),
                      (ok + "LATEST_START=2026-12-24T00:00:00+01:00\n", "after 2026-12-23T20:00")):
        go.write_text(text)
        r = call("go_ok")
        assert r.returncode == 1 and why in r.stdout
    go.write_text(ok + "LATEST_START=2026-12-23T19:00:00+01:00\n")
    r = call("go_ok")
    assert r.returncode == 0 and "2026-12-23T19:00" in r.stdout
