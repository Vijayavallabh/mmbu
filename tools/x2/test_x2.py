"""Tests of x2_gate.py and score_x2.sh on fakes only: no model, no GPU, no dev file, no real prediction. The gate runs its real
code on a fake tree (header-only weights, fake per-item vectors, fake dev aggregates, a fake recipe commit); real are git (the
rule text, the training chain's files at CHAIN_COMMIT of x2-distil), RULE_STATUS.txt and the MoE and V95 gates' functions. The job is a copy whose roots point into the
test's folder, with stubs for uv (every model and gate call), nvidia-smi and sleep, on a copy of the pinned score_moe.sh.

  cd <this checkout> && env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \\
      uv run --project /home/prachh/v/mmbu-moe --no-sync python -m pytest -q -p no:cacheprovider tools/x2/test_x2.py
"""
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import struct
import subprocess
import time
from fractions import Fraction as F
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("x2_gate_under_test", HERE / "x2_gate.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
mg, v = g.mg, g.v
RUN = "sft_t3_q36moe72_v94_heal_kd"
ROWS = [b'{"messages": [%d], "images": []}\n' % i for i in range(3)]
CHAIN_COMMIT = "0f74acc2c5b28c552612ad288714a26902b2f8f4"                      # x2-distil: chain_x2.sh, the plugin and x2.env.example as built
RECIPE_COMMIT = "e" * 40                                                       # a fake commit on registry-v1 that adds the recipe
V0 = "v0-20261223-080000"


def run_sh(w, run, data, n, lr, extra=""):
    """The first line of an ms-swift log, in the form and with the arguments of X's."""
    return (f"run sh: `{w}/venv/bin/python -m torch.distributed.run --nproc_per_node {n} --master_port 29668 {w}/venv/lib/swift/cli/sft.py "
            f"--model {w}/base --model_type qwen3_5_moe --dataset {data} --freeze_vit true --learning_rate {lr} --num_train_epochs 2 "
            f"--max_steps -1 --save_steps 1000 --seed 42 --data_seed 42 --output_dir {w}/ckpt/{run} --router_aux_loss_coef 0.001{extra}`\n")


def git_file(rel):
    return subprocess.run(["git", "-C", str(g.REPO), "show", f"{CHAIN_COMMIT}:{rel}"], capture_output=True, check=True).stdout


def T(s):
    return dt.datetime.fromisoformat(s).replace(tzinfo=g.CET)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def put(p, text, at=None):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text if isinstance(text, str) else json.dumps(text))
    if at:
        os.utime(p, (at.timestamp(), at.timestamp()))
    return p


# --- fakes ---------------------------------------------------------------------------------------------------------------
def vec(n, k):
    return {(f"i{j:04d}", 0): int(j < k) for j in range(n)}


def side(run, name, k1, k2=None, trunc=0, ok1=1000, ok2=100, gg=0, gc=0):
    return {"run": run, "set": name, "p1": vec(100, k1), "p2": {k: F(x) for k, x in vec(100, k2 if k2 is not None else k1).items()},
            "ok1": ok1, "n1": 1000, "ok2": ok2, "n2": 100, "truncated": trunc, "grader_guard": gg, "grader_compliance": gc,
            "judged_null": [], "files": {}}


def weights(path, vocab, experts=72, tag="x", at=None):
    """A safetensors header with the MoE model's real shapes and no data (the census reads headers only)."""
    T_, off = {}, 0
    shapes = {"model.language_model.embed_tokens.weight": [vocab, 2048], "lm_head.weight": [vocab, 2048]}
    for i in range(40):
        p = f"model.language_model.layers.{i}.mlp."
        shapes |= {p + "experts.gate_up_proj": [experts, 1024, 2048], p + "experts.down_proj": [experts, 2048, 512],
                   p + "gate.weight": [experts, 2048]}
    rest = 11_939_550_576 - 2 * 248_320 * 2048 - 40 * 72 * (3 * 1024 * 1024 + 2048)
    shapes["model.visual.rest"] = [rest]
    for n, s in shapes.items():
        T_[n] = {"dtype": "BF16", "shape": s, "data_offsets": [off, off]}
    h = json.dumps({"__metadata__": {"tag": tag}, **T_}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(h)) + h)
    c = put(path.parent / "config.json", {"text_config": {"num_experts": experts, "num_experts_per_tok": 8}})
    if at:
        for f in (path, c):
            os.utime(f, (at.timestamp(), at.timestamp()))


def agg(run, base="0.4500", other=1500, mal=4):
    count = 60
    return {"run": run + v.DEV_TAG, "model": str(Path("/home/prachh/work/mmbu/ckpt") / run / "export"),
            "dev_snapshot": v.og().DEV_SNAPSHOT, "field_judge_version": v.og().FACT_JUDGE_VERSION,
            "base_score_C_source": "pass2.judge.field_credit_strict", "base_score_0.8T_0.2C": float(base), "n_items": 3107,
            "pass1": {"n": 3107, "unjudged": 0, "accuracy_strict": round((other + count) / 3107, 6), "status_counts": {"ok": 3107 - mal},
                      "by_task": {"counting": {"n": 207, "acc": count / 207}, "other": {"n": 2900, "acc": other / 2900}}},
            "pass2": {"judge": {"field_credit_strict": 0.8, "missing_verdicts": 0, "hedged_scored_0": 0}},
            "scored_at": "2026-12-26T10:00:00+01:00"}


class World:
    """A finished X2 run, scored and packaged, with X's records; every place of the gate points into tmp."""

    def __init__(self, mp, w):
        self.mp, self.w = mp, w
        self.t = T("2026-12-26T09:00")
        self.committed = {}
        gate = w / "eval_x2" / "gate"
        for m, kv in ((g, dict(CKPT=w / "ckpt", LOGS=w / "logs", ROOT=w / "eval_x2", GATE_DIR=gate, JUDGE_DIR=w / "eval_x2/judge",
                               REC_DIR=gate / "X2", X_ROOT=w / "eval_moe", X_GATE=w / "eval_moe/gate", PINS_FILE=w / "PINS.txt",
                               now=lambda: self.t)),
                      (mg, dict(CKPT=w / "ckpt", LOGS=w / "logs", MOE=w / "eval_x2", GATE_DIR=gate, JUDGE_DIR=w / "eval_x2/judge",
                                now=lambda: self.t)),
                      (v, dict(LOGS=w / "logs", DEV_SCORES=w / "logs/dev_scores", DEV_ACCESS_LOG=w / "logs/dev_access.log", BOOT=40))):
            for k, x in kv.items():
                mp.setattr(m, k, x)
        real_show = mg.git_show
        self.recipe = self.main_recipe = None                                 # section 6's line at RECIPE_COMMIT, and now
        self.recipe_time = "2026-12-22T19:00:00+01:00"

        def show(rev, rel):
            if rev == g.X2_REF:
                return self.committed.get(rel, (g.REPO / rel).read_bytes() if (g.REPO / rel).is_file() else None)
            line = {RECIPE_COMMIT: self.recipe, g.MAIN_REF: self.main_recipe or self.recipe}.get(rev)
            return real_show(g.RULES_COMMIT, rel) + f"\n{line}\n".encode() if rel == g.RULES_DOC and line else real_show(rev, rel)
        mp.setattr(mg, "git_show", show)
        real_git = mg.git
        mp.setattr(mg, "git", lambda *a, **k: (0, self.recipe_time if a[0] == "log" else "") if RECIPE_COMMIT in a else real_git(*a, **k))
        mp.setattr(mg, "require_pins", lambda *a, **k: {"M1_SET": "m1"})
        mp.setattr(mg, "same_weights", lambda *a, **k: {"ok": True})
        mp.setattr(v, "msv_keep", lambda ref: {"p1": sorted(ref["p1"]), "p2": sorted(ref["p2"]), "excluded": {"a": 0}})
        mp.setattr(v, "proxy_ids", lambda *a: ([f"i{j:04d}" for j in range(100)], [], {}))
        mp.setattr(v, "fixed_file_pins", lambda: {"V94_FREEZE_MANIFEST": None})
        mp.setattr(v, "m3_report", lambda *a: {})
        real_og = v.og_call
        mp.setattr(v, "og_call", lambda n, *a, **k: {} if n == "dev_code_check" else real_og(n, *a, **k))
        # the sides
        self.sides = {}
        for run, trunc in ((g.X, 1), (RUN, 1)):
            root = w / ("eval_moe" if run == g.X else "eval_x2") / run
            for s in ("msv_id", "new_v9_ext5", "new_v9_ext6", "unseen_v92"):
                f = put(root / s / "preds.jsonl", f"{run} {s}\n", T("2026-12-25T12:00"))
                self.sides[run, s] = side(run, s, 50, trunc=trunc if s == "unseen_v92" else 0) | {"files": {str(f): sha(f)}}
            f = put(root / "m1" / "preds.jsonl", f"{run} m1\n", T("2026-12-25T12:00"))
            self.sides[run, "m1"] = {"run": run, "set": "m1", "c": vec(100, 50), "truncated": 0, "grader_guard": 0,
                                     "grader_compliance": 0, "file": str(f), "sha256": sha(f)}
        S = self.sides
        mp.setattr(g.Sides, "msv", lambda s, r: S[r, "msv_id"])
        mp.setattr(g.Sides, "proxy", lambda s, r: S[r, "unseen_v92"])
        mp.setattr(g.Sides, "m1", lambda s, r: S[r, "m1"])
        mp.setattr(g.Sides, "new", lambda s, r: {"p1": {(n, *k): x for n in ("new_v9_ext5", "new_v9_ext6")
                                                     for k, x in S[r, n]["p1"].items()}, "sides": [S[r, "new_v9_ext5"], S[r, "new_v9_ext6"]]})
        mp.setattr(mg, "moe_runs", lambda pins: {g.X})
        # X's records
        q, a = put(w / "xj/pending.jsonl", '{"id": "1", "prompt": "p"}\n'), put(w / "xj/verdicts.jsonl", '{"id": "1", "verdict": 1}\n')
        xs = [S[g.X, s] for s in ("msv_id", "new_v9_ext5", "new_v9_ext6", "unseen_v92")]
        rec = {"X": g.X, "verdict_files": v.Cache([(q, a)]).files, "inputs": {f"{g.X} {s['set']}": s["files"] for s in xs},
               "m1_files": {g.X: {"sha256": S[g.X, "m1"]["sha256"]}}, "bars": {"X5": v.b5(xs[0], xs, (S[g.X, "m1"],))},
               "msv_id_ruling3": {"a": 0}, "proxy_rows": {"pass1": 100}, "cache_conflicts": 0, "judged_null_scored_0": {}}
        xg = w / "eval_moe/gate"
        self.x_agg = put(w / "logs/dev_scores" / f"{g.X}{v.DEV_TAG}.json", agg(g.X))
        n = v.dev_numbers(self.x_agg)
        P = 3_393_496_432
        fin = {"status": "PASSED", "X": g.X, "dev": {g.X: {"file": str(self.x_agg), "sha256": sha(self.x_agg)}},
               "bars": {"X8": {"active": {"P_X": P, "S_X": float(mg.dec60(n["base"]) * mg.mult(P))}, "c": {"X": 4}}}}
        mp.setattr(g, "FIXED_FILES", {
            "X_GATE_RECORD": put(xg / "X/prelook.json", rec), "X_FINAL_RECORD": put(xg / "X_exception/X/final.json", fin),
            "X_AUTH_RECORD": put(xg / "X_exception/X/prelook.json", {"exception": {"relied_on": {"export": {"m.safetensors": "0" * 64}}}})})
        # the run
        c = w / "ckpt" / RUN
        self.logging(V0)
        weights(c / "export/model.safetensors", 248_320, at=T("2026-12-24T20:00"))
        ev = put(c / "export_verify.json", {"ok": True, "export_final": str(c / "export"), "checkpoint": str(c / V0 / "checkpoint-100")})
        put(w / "logs" / f"export_{RUN}.log", f"2026-12-24T20:01:00+01:00 EXPORT-VERIFIED: {c}/export\n")
        mp.setattr(mg, "V94_DATA_SHA256", hashlib.sha256(b"".join(ROWS)).hexdigest())
        (w / "full.jsonl").write_bytes(b"".join(ROWS))
        (w / "ids.jsonl").write_bytes(b"".join(b'{"channel": "v94:%07d", ' % i + x[1:] for i, x in enumerate(ROWS)))
        put(w / "logs" / f"sft_{g.X}.log", run_sh(w, g.X, w / "full.jsonl", 4, "1e-5"))
        # the chain: the real files of x2-distil, its example settings with this tree's paths
        d = self.chain = w / "chain"
        for rel, f in {"train/chain_x2.sh": d / "chain_x2.sh", **{x: d / "code" / x for x in g.CHAIN_CODE}}.items():
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(git_file(rel))
        put(d / "CODE_COMMIT", CHAIN_COMMIT + "\n")
        self.t1 = w / "ckpt" / mg.RUN1 / "export.set_aside_xu_out"
        env = git_file("train/x2.env.example").decode()
        for k, x in dict(RUN=RUN, START_MODEL=w / "base", TEACHER=self.t1, DATA=w / "ids.jsonl", STORE=w / "store").items():
            env, n = re.subn(rf"(?m)^{k}=\S+", f"{k}={x}", env)
            assert n == 1
        put(d / "x2.env", env)
        run1 = {"model-1.safetensors": "1" * 64, "model.safetensors.index.json": "2" * 64}
        f = put(w / "ckpt" / mg.RUN1 / "export_verify.json", {"tensors": {"sha256": {**run1, "LICENSE": "3" * 64}}})
        mp.setattr(g, "RUN1_VERIFY_SHA256", sha(f))
        put(d / "PINS.files", "".join(f"{h}  {x}\n" for x, h in {w / "base/m.safetensors": "4" * 64, w / "ids.jsonl": sha(w / "ids.jsonl"),
                                                                **{self.t1 / n: h for n, h in run1.items()}}.items()))
        for n in g.CHAIN.values():
            os.utime(d / n, (T("2026-12-22T20:00").timestamp(),) * 2)
        self.plug = d / "code" / g.PLUGIN
        kd = f"[stored_kd] store {w}/store: k 64, rows 3; alpha 1.0, beta 1.0, T 1.0\n"
        done = "\n{'train_runtime': '1', 'global_step/max_steps': '100/100'}\n"
        log = put(w / "logs" / f"sft_{RUN}.log", run_sh(w, RUN, w / "ids.jsonl", 3, "8.66e-6", f" --external_plugins {self.plug}") + kd * 3 + done)
        cov = put(w / "store/coverage.json", {"ok": True, "partial": False, "rows": 3, "rows_with_values": 3})
        meta = put(w / "store/meta.json", {"teacher": str(self.t1), "teacher_index_sha256": "2" * 64, "data_sha256": sha(w / "ids.jsonl"),
                                           "source_sha256": mg.V94_DATA_SHA256, "k": 64, "temps": [1.0, 2.0], "rows": 3, "packs": 152})
        self.args = {"--dataset": f"{w}/ids.jsonl", "--external_plugins": str(self.plug), "--learning_rate": "8.66e-6", "--nproc_per_node": "3"}
        self.set_recipe()
        tc = put(w / "score.json", self.teacher())
        # the pins of the chain's files
        chain = {k: d / n for k, n in g.CHAIN.items()}
        # the package and its dry runs
        self.pkg = w / "release/x2"
        weights(self.pkg / "model.safetensors", 127_961)
        put(w / "eval_x2" / RUN / "package.txt", f"{self.pkg}\n")
        for u in ("0.92", "0.90"):
            self.dry(u)
        # the pins
        fp = lambda f: f"{sha(f)}  {f}"  # noqa: E731
        self.pins = {**g.fixed_values(), "RULES_TEXT_SHA256": v.sha256_text(g.rules_text(g.RULES_COMMIT)),
                     "GATE_SHA256": sha(g.REPO / g.GATE_REL), "SCORE_JOB_SHA256": sha(g.REPO / g.JOB_REL),
                     **{k: fp(f) for k, f in g.FIXED_FILES.items()}, "INDEPENDENT_CHECK": f"fake, of {sha(g.REPO / g.GATE_REL)} and {sha(g.REPO / g.JOB_REL)}", "X2_RUN": RUN,
                     "X2_RECIPE_COMMIT": RECIPE_COMMIT, "X2_RECIPE_CHANGES": json.dumps(self.args), "X2_STEPS": "100",
                     "X2_TEACHER_CHECK": fp(tc), "X2_TEACHER_VALUES": fp(cov), "X2_TEACHER_META": fp(meta), "X2_TRAIN_LOG": fp(log),
                     **{k: fp(f) for k, f in chain.items()},
                     "X2_EXPORT_VERIFY": fp(ev), "X2_EXPORT_DIGEST": g.dir_digest(c / "export")[0], "X2_PACKAGE_DIR": str(self.pkg)}
        self.commit()
        put(w / "logs/dev_access.log", "2026-12-22T12:49:00\ttools/moe/score_moe.sh\tMOE-DEV-LOOK-START cand=X run=" + g.X + " x\n")

    def logging(self, folder, steps=100, kd=True, end=True):
        rows = [{"loss": 0.2, **({"kd_kl": 0.05} if kd else {}), "global_step/max_steps": f"{i}/100"} for i in range(10, steps + 1, 10)]
        rows += [{"train_runtime": 1.0, "global_step/max_steps": "100/100"}, {"log_history": [{"loss": 1}]}] if end else []
        put(self.w / "ckpt" / RUN / folder / "logging.jsonl", "".join(json.dumps(x) + "\n" for x in rows))

    def set_recipe(self, now=False, **kw):
        r = {"run": RUN, "start_model": f"{self.w}/base", "teacher": str(self.t1), "steps": 100, "epochs": 2, "learning_rate": 8.66e-6,
             "seed": 42, "data_seed": 42, "args": self.args, "KD_ALPHA": 1.0, "KD_BETA": 1, "KD_TEMP": 1.0, "k": 64, **kw}
        line = "X2-RECIPE: " + json.dumps({k: x for k, x in r.items() if x != "DROP"})
        if now:
            self.main_recipe = line
        else:
            self.recipe = line

    def teacher(self, msv=3, proxy=-1, **kw):
        """A teacher check: run 1 ahead of X by so many of 100 items on each set."""
        sets = {n: {"rows": 100, "run1_only_correct": 10 + k, "X_only_correct": 10, "X_files": self.sides[g.X, n]["files"]}
                for n, k in (("msv_id", msv), ("unseen_v92", proxy))}
        return {"rule_result": "DISTIL", "lead_points": {"msv_id": float(msv), "unseen_v92": float(proxy)}, "sets": sets, **kw}

    def slog(self, fn):
        f = self.w / "logs" / f"sft_{RUN}.log"
        self.repin("X2_TRAIN_LOG", put(f, fn(f.read_text())))

    def chain_file(self, name, fn, at="2026-12-22T20:00"):
        f = self.chain / name
        self.repin({n: k for k, n in g.CHAIN.items()}[name], put(f, fn(f.read_text()), T(at)))

    def dry(self, u, spq=0.03, **kw):
        d = self.w / "eval_x2" / RUN / f"dry_run_{u}"
        put(d / "dry_run.json", {"versions": {"vllm": "0.32.0"}, "engine_args": {"tensor_parallel_size": 1, "trust_remote_code": False},
                                 "resources": {"gpu_memory_utilization": float(u), "gpu_memory_utilization_set_by": "--gpu-mem",
                                               "peak_gib": 77.0, "s_per_q_batched": spq}, "gpu": "NVIDIA H100 80GB HBM3",
                                 "n_pass1": 5, "n_pass2": 5, "repo": str(self.pkg), **kw})
        put(d / "moe_kernel.txt", "Using TRITON Unquantized MoE backend\n")

    def commit(self, **kw):
        self.pins.update(kw)
        text = "".join(f"{k}={x}\n" for k, x in self.pins.items())
        put(self.w / "PINS.txt", text)
        self.committed[g.PINS_REL] = text.encode()

    def repin(self, key, f):
        self.commit(**{key: f"{sha(f)}  {f}"})

    def cmd(self, *a):
        return g.main(list(a))

    def rec(self, phase):
        f = self.w / "eval_x2/gate/X2" / f"{phase}.json"
        return json.loads(f.read_text()) if f.is_file() else None

    def refused(self):
        fs = sorted((self.w / "eval_x2/gate/X2").glob("refused_*"), key=lambda f: f.stat().st_mtime_ns)
        return json.loads(fs[-1].read_text())["refused"] if fs else ""

    def prelook(self):
        assert self.cmd("begin") == 0
        return self.cmd("decide", "--phase", "prelook")

    def look(self, a=None, at="2026-12-26T10:00:00", rc=0):
        """What the job's look leaves behind."""
        t = T(at)
        f = put(self.w / "logs/dev_scores" / f"{RUN}{v.DEV_TAG}.json", a or agg(RUN), t + dt.timedelta(seconds=30))
        pre = sha(self.w / "eval_x2/gate/X2/prelook.json")
        with open(self.w / "logs/dev_access.log", "a") as h:
            for s, x in ((0, f"START cand=X2 run={RUN} prelook_sha256={pre}"), (60, f"END cand=X2 run={RUN} rc={rc} aggregate_sha256={sha(f)}")):
                h.write(f"{(t + dt.timedelta(seconds=s)).strftime('%Y-%m-%dT%H:%M:%S')}\t{g.JOB_CALLER}\tMOE-DEV-LOOK-{x}\n")
        self.t = t + dt.timedelta(minutes=5)

    def final(self):
        return self.cmd("decide", "--phase", "final")


@pytest.fixture
def world(monkeypatch, tmp_path):
    cwd = os.getcwd()
    yield World(monkeypatch, tmp_path)
    os.chdir(cwd)


# --- the bars, both sides of each margin -----------------------------------------------------------------------------------
def set_side(w, name, **kw):
    s = w.sides[RUN, name]
    w.sides[RUN, name] = {**side(RUN, name, kw.pop("k1", 50), **kw), "files": s["files"]}


OWN_SET_CASES = [
    ("MSV_ID", "msv_id", dict(k1=49, k2=50), True), ("MSV_ID", "msv_id", dict(k1=48, k2=50), False),
    ("MSV_ID", "msv_id", dict(k1=50, k2=49), True), ("MSV_ID", "msv_id", dict(k1=50, k2=48), False),
    ("MSV_NEW", "new_v9_ext5", dict(k1=46), True), ("MSV_NEW", "new_v9_ext5", dict(k1=45), False),     # 200 pooled items
    ("PROXY", "unseen_v92", dict(k1=49, trunc=1), True), ("PROXY", "unseen_v92", dict(k1=48, trunc=1), False),
    ("FORMAT", "msv_id", dict(ok1=997), True), ("FORMAT", "msv_id", dict(ok1=996), False),
    ("FORMAT", "msv_id", dict(ok2=99), False), ("FORMAT", "new_v9_ext6", dict(gg=1), False), ("FORMAT", "new_v9_ext6", dict(gc=1), False),
    ("FORMAT", "unseen_v92", dict(trunc=1), True), ("FORMAT", "unseen_v92", dict(trunc=2), False)]


@pytest.mark.parametrize("bar,name,kw,ok", OWN_SET_CASES)
def test_own_set_bar(world, bar, name, kw, ok):
    set_side(world, name, **kw)
    assert world.prelook() == (0 if ok else 10), world.refused()
    r = world.rec("prelook")
    assert r["status"] == ("LOOK_AUTHORIZED" if ok else "NOT_PASSED")
    assert [k for k, b in r["bars"].items() if not b["passed"]] == ([] if ok else [bar])


@pytest.mark.parametrize("k,trunc,failed", [(47, 0, []), (46, 0, ["COUNTING"]), (50, 1, ["FORMAT"])])
def test_counting_bar_and_its_truncated_replies(world, k, trunc, failed):
    world.sides[RUN, "m1"].update(c=vec(100, k), truncated=trunc)             # with the proxy's one: trunc = 1 makes two
    assert world.prelook() == (10 if failed else 0)
    assert [n for n, b in world.rec("prelook")["bars"].items() if not b["passed"]] == failed


@pytest.mark.parametrize("spq,ok", [(10, True), (10.001, False)])
def test_dry_run_speed(world, spq, ok):
    world.dry("0.90", spq=spq)
    assert world.prelook() == (0 if ok else 10)
    assert world.rec("prelook")["bars"]["DRY_RUNS"]["passed"] is ok


def test_dry_run_failed_twice_fails_and_a_wrong_dry_run_refuses(world):
    world.dry("0.92", versions={"vllm": "0.31.0"})
    assert world.prelook() == 2 and "vLLM 0.31.0" in world.refused() and world.rec("prelook") is None
    d = world.w / "eval_x2" / RUN / "dry_run_0.92"
    (d / "dry_run.json").unlink()
    put(d / "FAILED", "exit 1 after two attempts")
    assert world.cmd("decide", "--phase", "prelook") == 10 and world.rec("prelook")["status"] == "NOT_PASSED"


@pytest.mark.parametrize("kw,part,ok", [
    (dict(base="0.4500"), "a", True), (dict(base="0.4499"), "a", False),
    # (b): 0.0157 / m / 0.8 x 2,900 = 55.1 non-counting items
    (dict(base="0.4600", other=1500 - 55), "b", True), (dict(base="0.4600", other=1500 - 56), "b", False),
    # (c): 4 + max(5, isqrt(88 x 4 / 5) = 8) = 12
    (dict(mal=12), "c", True), (dict(mal=13), "c", False)])
def test_dev_bar(world, kw, part, ok):
    assert world.prelook() == 0
    world.look(agg(RUN, **kw))
    assert world.final() == (0 if ok else 10), world.refused()
    r = world.rec("final")
    assert r["status"] == ("PASSED" if ok else "NOT_PASSED")
    assert {k: r["bars"]["DEV"][k]["passed"] for k in "abc"} == {**dict(a=True, b=True, c=True), part: ok}


def test_dev_bar_agrees_with_the_moe_gates_x8(monkeypatch):
    P = mg.EXPECTED["XP"]["active"]
    monkeypatch.setattr(mg, "P_R", P)                                         # x8 with X's size as the reference's
    for b2, nc2, mal in ((F("0.45"), F("0.5"), 9), (F("0.4499"), F("0.5"), 10), (F("0.46"), F("0.4847"), 5), (F("0.46"), F("0.4849"), 5)):
        a, r = dict(base=b2, base_nc=nc2, malformed=mal), dict(base=F("0.45"), base_nc=F("0.5"), malformed=4)
        x8, d = mg.x8(a, r, {"active": P, "total": P}, "active", False), g.bar_dev(a, r, P, P)
        assert (x8["passed"], x8["active"]["a"]["passed"], x8["active"]["b"]["passed"], x8["c"]["passed"]) == \
            (d["passed"], d["a"]["passed"], d["b"]["passed"], d["c"]["passed"])


def test_margins_are_section_6s():
    t = g.rules_text(g.RULES_COMMIT)
    for words in ("each at least X - 1.0 (paired); MSV-new Pass 1 at least X - 2.0", "Proxy at least X - 1.0", "M1 at least X - 3.0",
                  "at most X's own number (1 of 14,204)", "at least X's - 0.0157", "X's + 2 sqrt(4.4 x X's), minimum 5",
                  "exported by Sat Dec 26 00:00, uploaded by Sun Dec 27 12:00", "4B active and 12B total"):
        assert words in t, words
    assert (g.BAR_MSV_ID, g.BAR_MSV_NEW, g.BAR_PROXY, g.BAR_COUNTING) == (F(-1, 100), F(-2, 100), F(-1, 100), F(-3, 100))
    assert str(mg.X8B_MARGIN) == "0.0157" and (mg.MOE_CAP_ACTIVE, mg.MOE_CAP_TOTAL) == (4_000_000_000, 12_000_000_000)
    assert g.EXPORT_BY.isoformat() == "2026-12-26T00:00:00+01:00" and g.UPLOAD_BY.isoformat() == "2026-12-27T12:00:00+01:00"
    assert v.b6c_bound(1) == 6                                                     # X's one malformed reply: at most 6


# --- the decision's guards ---------------------------------------------------------------------------------------------------
def test_no_dev_number_is_printed_and_records_are_read_only(world, capsys):
    assert world.prelook() == 0
    world.look(agg(RUN, base="0.4711"))
    assert world.final() == 0 and world.cmd("status") == 0
    out = "".join(capsys.readouterr())
    assert "PASSED" in out and not re.search(r"0\.4[0-9]{2}|S_X", out)
    d = world.w / "eval_x2/gate/X2"
    assert sorted(f.name for f in d.iterdir()) == ["final.json", "final.txt", "prelook.json", "prelook.txt", "scoring.json"]
    assert all(oct(f.stat().st_mode)[-3:] == "400" for f in d.iterdir())


def test_decided_once_and_never_a_second_look(world):
    assert world.final() == 2 and "no authorized look" in world.refused()
    assert world.prelook() == 0
    assert world.cmd("decide", "--phase", "prelook") == 2 and "decided once" in world.refused()
    assert world.final() == 2 and "no dev aggregate" in world.refused()
    assert world.cmd("verify") == 0
    world.look()
    assert world.cmd("verify") == 2 and "never a second look" in world.refused()
    log = world.w / "logs/dev_access.log"
    first = log.read_text()
    log.write_text(first + first.splitlines()[-2] + "\n")                          # a second START line
    assert world.final() == 2 and "2 START" in world.refused() and world.rec("final") is None
    log.write_text(first + first.splitlines()[-1].replace("MOE-DEV-LOOK-END", "MOE-DEV-OTHER") + "\n")   # any other access as X2
    assert world.final() == 2 and world.rec("final") is None
    log.write_text(first)
    assert world.final() == 0 and world.final() == 2 and "decided once" in world.refused()
    assert world.cmd("verify") == 2


@pytest.mark.parametrize("trace", ["line", "score", "log"])
def test_an_earlier_look_refuses_the_prelook(world, trace):
    if trace == "line":
        with open(world.w / "logs/dev_access.log", "a") as f:
            f.write(f"2026-12-26T08:00:00\t{g.JOB_CALLER}\tMOE-DEV-LOOK-START cand=X2 run=other prelook_sha256=x\n")
    elif trace == "score":
        put(world.w / "logs/dev_scores" / f"{RUN}{v.DEV_TAG}.json", "{}")
    else:
        put(world.w / "logs" / f"eval_dev_{RUN}@cf3445ebef35.log", "")
    assert world.prelook() == 2 and "never a second look" in world.refused() and world.rec("prelook") is None


@pytest.mark.parametrize("how", ["rc", "aggregate", "before", "other_x"])
def test_a_look_that_is_not_the_authorized_one_refuses(world, how):
    assert world.prelook() == 0
    world.look(rc=1 if how == "rc" else 0, at="2026-12-26T08:00:00" if how == "before" else "2026-12-26T10:00:00")
    if how == "aggregate":
        put(world.w / "logs/dev_scores" / f"{RUN}{v.DEV_TAG}.json", agg(RUN, base="0.5000"))
    if how == "other_x":
        put(world.x_agg, agg(g.X, base="0.3000"))                                    # X's aggregate is not the pinned one
    assert world.final() == 2 and world.rec("final") is None


def test_changed_pins_refuse(world):
    text = (world.w / "PINS.txt").read_text()
    (world.w / "PINS.txt").write_text(text + "\n# local edit\n")
    assert world.cmd("check-pins", "--for", "decide") == 2                             # not the committed file
    world.commit()
    assert world.prelook() == 0 and world.cmd("verify") == 0
    world.commit(INDEPENDENT_CHECK=world.pins["INDEPENDENT_CHECK"] + " again")                                            # committed, but after the records
    assert world.cmd("verify") == 2 and "a filled pin never changes" in world.refused()
    world.look()
    assert world.final() == 2 and world.rec("final") is None
    world.commit(INDEPENDENT_CHECK=world.pins["INDEPENDENT_CHECK"].removesuffix(" again"))
    f = world.w / "score.json"
    old = f.read_text()
    f.write_text(old + " ")                                                             # a pinned file changed
    assert world.final() == 2 and "X2_TEACHER_CHECK" in world.refused()
    f.write_text(old)
    assert world.final() == 0


@pytest.mark.parametrize("key,val", [("X2_RUN", "TO_FILL"), ("X2_RUN", g.X), ("X2_EXPORT_DIGEST", "abc"), ("X2_STEPS", "0"),
                                     ("X2_RECIPE_CHANGES", "[]"), ("GATE_SHA256", "0" * 64), ("EXPORT_BY", "2026-12-27T00:00:00+01:00"),
                                     ("RULES_TEXT_SHA256", "0" * 64), ("SURPRISE", "x")])
def test_bad_pins_refuse(world, key, val):
    world.commit(**{key: val})
    assert world.cmd("check-pins", "--for", "decide") == 2 and world.cmd("begin") == 2
    assert world.rec("scoring") is None


def test_a_changed_rule_refuses(world, monkeypatch):
    real = mg.git_show
    monkeypatch.setattr(mg, "git_show", lambda rev, rel: real(rev, rel).replace(b"Proxy at least X - 1.0", b"Proxy at least X - 3.0")
                        if (rev, rel) == (g.MAIN_REF, g.RULES_DOC) else real(rev, rel))
    assert world.cmd("check-pins") == 2
    # the recipe that section 6 announces may be added without that
    monkeypatch.setattr(mg, "git_show", lambda rev, rel: real(rev, rel).replace(b"- **GPUs.**", b"- **GPUs.** x\n- **Recipe, final.** y\n- z")
                        if (rev, rel) == (g.MAIN_REF, g.RULES_DOC) else real(rev, rel))
    assert world.cmd("check-pins") == 0


DATA_FAULTS = {"changed row": lambda b: b.replace(b"[1]", b"[7]"), "row more": lambda b: b + b'{"channel": "v94:0000003", "messages": []}\n',
               "row less": lambda b: b"".join(b.splitlines(True)[:-1]), "rows swapped": lambda b: b"".join(b.splitlines(True)[::-1]),
               "one id missing": lambda b: b.replace(b'"channel": "v94:0000002", ', b"")}


def break_run(w, how):
    c, logs = w.w / "ckpt" / RUN, w.w / "logs"
    if how == "wrong count":
        weights(c / "export/model.safetensors", 248_320, experts=76)
        w.commit(X2_EXPORT_DIGEST=g.dir_digest(c / "export")[0])
    elif how == "changed weights":
        weights(c / "export/model.safetensors", 248_320, tag="y")
    elif how == "X's weights":
        f = g.FIXED_FILES["X_AUTH_RECORD"]
        put(f, {"exception": {"relied_on": {"export": {"m.safetensors": sha(c / "export/model.safetensors")}}}})
        w.repin("X_AUTH_RECORD", f)
    elif how == "earlier checkpoint":
        ev = json.loads((c / "export_verify.json").read_text())
        w.repin("X2_EXPORT_VERIFY", put(c / "export_verify.json", {**ev, "checkpoint": str(c / V0 / "checkpoint-90")}))
    elif how == "no export line":
        (logs / f"export_{RUN}.log").write_text("2026-12-24T20:01:00+01:00 export_run start\n")
    elif how == "not trained to the end":
        w.slog(lambda t: t.replace("100/100", "90/100"))
    elif how == "undeclared change":
        w.slog(lambda t: t.replace("--freeze_vit true", "--freeze_vit false"))
    elif how in DATA_FAULTS:
        f = w.w / "ids.jsonl"
        f.write_bytes(DATA_FAULTS[how](f.read_bytes()))
    elif how == "third attempt":
        for d in ("v1-20261223-120000", "v2-20261223-140000"):
            (c / d).mkdir()
    elif how == "recipe after launch":
        w.recipe_time = "2026-12-23T08:00:01+01:00"
    elif how == "no teacher lead":
        w.repin("X2_TEACHER_CHECK", put(w.w / "score.json", w.teacher(rule_result="NO_LOSS_TO_RECOVER")))


RUN_FAULTS = {"wrong count": "wrong export", "changed weights": "wrong export", "X's weights": "these are X's weights",
              "earlier checkpoint": "last step", "no export line": "not finished", "not trained to the end": "no complete training",
              "undeclared change": "not in the committed recipe's args", "changed row": "X's training rows", "row more": "X's training rows", "row less": "X's training rows",
              "rows swapped": "differ in their row ids", "one id missing": "differ in their row ids", "third attempt": "3 training attempts",
              "recipe after launch": "after the launch", "no teacher lead": "allows no X2"}


@pytest.mark.parametrize("how,why", RUN_FAULTS.items())
def test_unfinished_run_wrong_export_or_other_recipe_refuses(world, how, why):
    world.t = T("2026-12-25T23:00")                                                      # before the export cutoff
    break_run(world, how)
    assert world.cmd("begin") == 2 and why in world.refused(), world.refused()
    assert world.cmd("decide", "--phase", "prelook") == 2 and world.rec("prelook") is None


# --- the recipe, the chain, the distillation and the attempts (reading 8) ------------------------------------------------------
def begins(world, why):
    """begin refuses with this reason, and records nothing."""
    assert world.cmd("begin") == 2 and why in world.refused(), world.refused()
    assert world.rec("scoring") is None


def test_v94_without_row_ids_is_not_the_stores_file(world):
    (world.w / "ids.jsonl").write_bytes(b"".join(ROWS))                                    # X's rows, but the teacher's values need ids
    assert g.v94_rows(world.w / "ids.jsonl")["rows_with_ids"] is False
    begins(world, "PINS.files does not hold the training file")


@pytest.mark.parametrize("rev", ["90e5385", "0d8f9d7"])                                   # section 6 without a recipe; no section 6
def test_a_real_commit_without_a_recipe_refuses(world, rev):
    world.commit(X2_RECIPE_COMMIT=mg.git("rev-parse", rev)[1].strip())
    begins(world, "holds no recipe")


RECIPE_FAULTS = {
    "no seed": (dict(seed="DROP"), "exactly the keys"), "extra key": (dict(note="x"), "exactly the keys"), "text for a number": (dict(steps="100"), "wrong type"),
    "beta 0": (dict(KD_BETA=0), "not X2"), "other run": (dict(run=RUN + "2"), "X2_RUN"), "other steps": (dict(steps=101), "X2_STEPS"),
    "other args": (dict(args={"--nproc_per_node": "3"}), "X2_RECIPE_CHANGES"), "other start": (dict(start_model="/x"), "START_MODEL"),
    "other teacher": (dict(teacher="/x"), "TEACHER"), "other rate": (dict(learning_rate=1e-5), "LR"), "other epochs": (dict(epochs=1), "EPOCHS"),
    "other seed": (dict(seed=2), "SEED"), "other data seed": (dict(data_seed=2), "DATA_SEED"), "other alpha": (dict(KD_ALPHA=0.5), "KD_ALPHA"),
    "other beta": (dict(KD_BETA=0.5), "KD_BETA"), "other T": (dict(KD_TEMP=2), "KD_TEMP"), "other k": (dict(k=32), "not of this teacher")}


@pytest.mark.parametrize("kw,why", RECIPE_FAULTS.values(), ids=RECIPE_FAULTS)
def test_a_recipe_that_the_run_did_not_follow_refuses(world, kw, why):
    world.set_recipe(**kw)
    begins(world, why)


def test_a_recipe_changed_later_or_given_twice_refuses(world):
    world.set_recipe(now=True, learning_rate=1e-5)
    begins(world, "the recipe changed on registry-v1")
    world.main_recipe = None
    one, world.recipe = world.recipe, f"## 7. Another section\n{world.recipe}"
    begins(world, "holds no recipe")
    world.recipe = one
    world.recipe = f"{world.recipe}\n{world.recipe}"
    begins(world, "holds no recipe")


CHAIN_FAULTS = {
    "beta 0": ("x2.env", lambda t: t.replace("KD_BETA=1 ", "KD_BETA=0 "), "KD_BETA=0"), "a second value": ("x2.env", lambda t: t + "KD_BETA=0\n", "a second one"),
    "shell code": ("x2.env", lambda t: t + "X=$(date)\n", "plain KEY=value"), "other data": ("x2.env", lambda t: re.sub("(?m)^DATA=.*", "DATA=/x", t), "--dataset"),
    "four GPUs": ("x2.env", lambda t: t.replace("GPUS=1,2,7", "GPUS=0,1,2,7"), "--nproc_per_node"), "other store": ("x2.env", lambda t: re.sub("(?m)^STORE=.*", "STORE=/x", t), "of the chain's STORE"),
    "edited script": ("chain_x2.sh", lambda t: t + "#\n", "is not train/chain_x2.sh of its commit"), "other commit": ("CODE_COMMIT", lambda t: "0" * 40, "of its commit"),
    "teacher weights": ("PINS.files", lambda t: t.replace("1" * 64, "5" * 64), "run 1's weights"), "no start model": ("PINS.files", lambda t: t.replace("/base/", "/other/"), "start model"),
    "data hash": ("PINS.files", lambda t: re.sub(r"\w{64}(  \S+ids.jsonl)", "6" * 64 + r"\1", t), "with its sha256")}


@pytest.mark.parametrize("name,fn,why", CHAIN_FAULTS.values(), ids=CHAIN_FAULTS)
def test_a_chain_that_is_not_the_recipes_refuses(world, name, fn, why):
    world.chain_file(name, fn)
    begins(world, why)


@pytest.mark.parametrize("name", g.CHAIN.values())
def test_a_chain_file_written_after_the_launch_or_elsewhere_refuses(world, name):
    world.chain_file(name, lambda t: t, at="2026-12-23T08:00:01")
    begins(world, "was written after the launch")
    world.repin({n: k for k, n in g.CHAIN.items()}[name], put(world.w / "elsewhere" / name, (world.chain / name).read_text()))
    begins(world, "must be")


def test_changed_plugin_refuses(world):
    world.plug.write_text(world.plug.read_text() + "BETA = 0\n")
    begins(world, "is not train/stored_kd_plugin.py of its commit")


def test_no_distillation_at_all_refuses(world):
    """X's command with another learning rate, declared everywhere: no plugin."""
    world.slog(lambda t: re.sub(r" --external_plugins [^ `]+", "", t))
    begins(world, "not in the committed recipe's args")
    del world.args["--external_plugins"]
    world.set_recipe()
    world.commit(X2_RECIPE_CHANGES=json.dumps(world.args))
    begins(world, "--external_plugins None")


LOG_FAULTS = {"beta 0": lambda t: t.replace("beta 1.0", "beta 0.0"), "one line beta 0": lambda t: t.replace("beta 1.0", "beta 0.0", 1), "no line": lambda t: t.replace("[stored_kd]", "[kd]"),
              "other store": lambda t: t.replace("/store:", "/store2:"), "other k": lambda t: t.replace("k 64", "k 32"), "other T": lambda t: t.replace("T 1.0", "T 2.0"),
              "fewer rows": lambda t: t.replace("rows 3;", "rows 2;"), "alpha": lambda t: t.replace("alpha 1.0", "alpha 0.0")}


@pytest.mark.parametrize("fn", LOG_FAULTS.values(), ids=LOG_FAULTS)
def test_a_log_without_the_committed_distillation_refuses(world, fn):
    world.slog(fn)
    begins(world, "does not show the committed distillation")


def test_the_kl_must_be_in_every_logged_step(world):
    f = world.w / "ckpt" / RUN / V0 / "logging.jsonl"
    text = f.read_text()
    for bad in (text.replace('"kd_kl": 0.05, ', "", 1), text.replace("0.05", "NaN", 1), text.replace("0.05", "0.0"), ""):
        f.write_text(bad)
        begins(world, "kd_kl")
    f.write_text(text + '{"loss": 0.')
    begins(world, "is not JSON")


STORE_FAULTS = {"partial": ("coverage", dict(partial=True)), "not ok": ("coverage", dict(ok=False)), "rows missing": ("coverage", dict(rows_with_values=2)),
                "other teacher": ("meta", dict(teacher="/x")), "other index": ("meta", dict(teacher_index_sha256="7" * 64)), "other data": ("meta", dict(data_sha256="7" * 64)),
                "other source": ("meta", dict(source_sha256="7" * 64)), "other k": ("meta", dict(k=32)), "no T 1": ("meta", dict(temps=[2.0])), "empty": ("coverage", None)}


@pytest.mark.parametrize("name,kw", STORE_FAULTS.values(), ids=STORE_FAULTS)
def test_an_incomplete_or_other_store_refuses(world, name, kw):
    f = world.w / f"store/{name}.json"
    world.repin({"coverage": "X2_TEACHER_VALUES", "meta": "X2_TEACHER_META"}[name], put(f, {} if kw is None else {**json.loads(f.read_text()), **kw}))
    begins(world, "store/")


ARG_FAULTS = {"bare flag": lambda t: t.replace("--save_steps 1000", "--save_steps 1000 --some_flag"), "second plugin": lambda t: t.replace("plugin.py`", "plugin.py EVIL.py`"),
              "seed": lambda t: t.replace("--seed 42", "--seed 7"), "launcher": lambda t: t.replace("-m torch.distributed.run", "-m other.run"), "program": lambda t: t.replace("/venv/lib", "/venv2/lib"),
              "argument dropped": lambda t: t.replace(" --router_aux_loss_coef 0.001", ""), "value dropped": lambda t: t.replace("--freeze_vit true", "--freeze_vit")}


@pytest.mark.parametrize("fn", ARG_FAULTS.values(), ids=ARG_FAULTS)
def test_every_token_of_the_command_is_compared(world, fn):
    world.slog(fn)
    begins(world, "not in the committed recipe's args")


def test_an_argument_given_twice_refuses_and_neutral_ones_may_differ(world):
    world.slog(lambda t: t.replace("--seed 42", "--seed 42 --seed 42"))
    begins(world, "gives --seed twice")
    world.slog(lambda t: t.replace("--seed 42 --seed 42", "--seed 42").replace("--save_steps 1000", "--save_steps 500").replace("29668", "1"))
    assert world.cmd("begin") == 0, world.refused()


def second(world, crashed=True, ckpt=None, resume=None):
    """A second attempt after V0; ckpt: the first left a complete checkpoint; resume: the second started from it."""
    c = world.w / "ckpt" / RUN
    world.logging(V0, steps=60, end=not crashed)
    if ckpt:
        for n in ("latest", "trainer_state.json", "config.json"):
            put(c / V0 / ckpt / n, "x")
    world.logging("v1-20261223-120000")
    ev = json.loads((c / "export_verify.json").read_text())
    world.repin("X2_EXPORT_VERIFY", put(c / "export_verify.json", {**ev, "checkpoint": str(c / "v1-20261223-120000/checkpoint-100")}))
    first = (world.w / "logs" / f"sft_{RUN}.log").read_text().split("\n{'train_runtime'")[0]
    put(world.w / "logs" / f"sft_{RUN}.before_1223120000.log", first)
    if resume:
        world.slog(lambda t: t.replace("plugin.py`", f"plugin.py --resume_from_checkpoint {resume}`"))


def test_one_resume_after_a_crash_is_allowed(world):
    f = world.w / "ckpt" / RUN / V0
    second(world, ckpt="checkpoint-50", resume=f / "checkpoint-50")
    with open(f / "logging.jsonl", "a") as h:
        h.write('{"loss": 0.1')                                                                 # cut by the crash
    assert world.cmd("begin") == 0, world.refused()
    assert world.rec("scoring")["run"]["last_attempt"] == "v1-20261223-120000"


def test_a_restart_is_allowed_only_without_a_checkpoint(world):
    second(world)
    assert world.cmd("begin") == 0, world.refused()
    second(world, ckpt="checkpoint-50")
    assert world.cmd("check-pins", "--for", "decide") == 2
    assert world.cmd("decide", "--phase", "prelook") == 2 and "a second training, not a resume" in world.refused()


SECOND_FAULTS = {"both complete": (dict(crashed=False), "finished and another training followed"), "resumed from elsewhere": (dict(resume="/other/v0-1/checkpoint-50"), "not from its own first attempt")}


@pytest.mark.parametrize("kw,why", SECOND_FAULTS.values(), ids=SECOND_FAULTS)
def test_a_second_training_refuses(world, kw, why):
    second(world, **kw)
    begins(world, why)


def test_other_arguments_in_the_first_attempt_or_a_third_log_refuse(world):
    second(world)
    f = world.w / "logs" / f"sft_{RUN}.before_1223120000.log"
    f.write_text(f.read_text().replace("--seed 42", "--seed 7"))
    begins(world, "not in the committed recipe's args")
    f.write_text(f.read_text().replace("--seed 7", "--seed 42"))
    put(world.w / "logs" / f"sft_{RUN}.before_1223130000.log", "")
    begins(world, "2 earlier logs")


TEACHER_FAULTS = {"both below 1.0": (dict(msv=0, proxy=-1), "below 1.0 point"), "counts disagree": (dict(lead_points={"msv_id": 5.0, "unseen_v92": -1.0}), "not that of its counts"),
                  "no counts": (dict(sets={}), "lacks its counts"), "no leads": (dict(lead_points={}), "lacks its counts")}


@pytest.mark.parametrize("kw,why", TEACHER_FAULTS.values(), ids=TEACHER_FAULTS)
def test_a_teacher_check_that_contradicts_itself_refuses(world, kw, why):
    world.repin("X2_TEACHER_CHECK", put(world.w / "score.json", world.teacher(**kw)))
    begins(world, why)


@pytest.mark.parametrize("msv,proxy", [(1, -5), (-5, 1)])
def test_a_lead_of_exactly_one_point_on_either_set_is_enough(world, msv, proxy):
    world.repin("X2_TEACHER_CHECK", put(world.w / "score.json", world.teacher(msv, proxy)))
    assert world.cmd("begin") == 0, world.refused()


def test_a_teacher_check_against_other_predictions_of_x_refuses(world):
    tc = world.teacher()
    tc["sets"]["msv_id"]["X_files"] = {"x": "0" * 64}
    world.repin("X2_TEACHER_CHECK", put(world.w / "score.json", tc))
    begins(world, "other predictions of X on msv_id")


def test_the_independent_check_must_name_this_gate_and_job(world):
    good = world.pins["INDEPENDENT_CHECK"]
    for k in ("GATE_SHA256", "SCORE_JOB_SHA256"):
        world.commit(INDEPENDENT_CHECK=good.replace(world.pins[k], "0" * 64))
        begins(world, "the check was of other code")


def test_the_plugins_log_line_is_what_the_gate_reads(world, monkeypatch, capsys):
    src = git_file(g.PLUGIN).decode()
    line = eval("(" + re.search(r"print\((f\"\[stored_kd\].*?), flush=True\)", src, re.S).group(1) + ")", {  # the real print, on fakes
        "STORE": type("S", (), {"path": "/s", "k": 64, "n": type("N", (), {"__gt__": lambda a, b: type("M", (), {"sum": lambda s: 950900})()})()}),
        "ALPHA": 1.0, "BETA": 0.5, "TEMP": 1.0})
    assert g.KD_LINE.fullmatch(line).groups() == ("/s", "64", "950900", "1.0", "0.5", "1.0") and all(x in src for x in g.KD_PRINT)
    monkeypatch.setattr(g, "KD_PRINT", ("another line",))
    assert world.cmd("prelaunch", str(world.chain)) == 2 and "fix this before the training" in capsys.readouterr().err


def test_recipe_line_and_prelaunch(world, capsys):
    """What the coordinator runs before the training: the line to commit, and scoring's checks of the chain."""
    assert world.cmd("recipe-line", str(world.chain)) == 0
    line = capsys.readouterr().out.strip()
    assert json.loads(line.removeprefix("X2-RECIPE:")) == json.loads(world.recipe.removeprefix("X2-RECIPE:"))
    world.recipe = line
    assert world.cmd("prelaunch", str(world.chain)) == 2                                             # it is trained already
    (world.w / "ckpt" / RUN).rename(world.w / "ckpt/away"), (world.w / "logs" / f"sft_{RUN}.log").unlink()
    assert world.cmd("prelaunch", str(world.chain), "--teacher-check", str(world.w / "score.json")) == 0
    assert capsys.readouterr().out.strip() == "X2 prelaunch: OK"
    (world.w / "store/coverage.json").unlink()
    assert world.cmd("prelaunch", str(world.chain)) == 0 and capsys.readouterr().out.count("not checked") == 2
    world.set_recipe(steps=101)
    assert world.cmd("prelaunch", str(world.chain)) == 2 and "give 100" in capsys.readouterr().err
    world.recipe = "nothing"
    assert world.cmd("prelaunch", str(world.chain)) == 2 and "holds no recipe" in capsys.readouterr().err


# --- other accesses, and what is checked before the look (reading 9) -----------------------------------------------------------
def access(world, at, caller="someone", what=f"dev_score infer run={RUN}"):
    with open(world.w / "logs/dev_access.log", "a") as f:
        f.write(f"{at}\t{caller}\t{what}\n")


@pytest.mark.parametrize("trace", ["line", "score", "log"])
def test_another_access_after_the_authorization_refuses_the_look(world, trace):
    assert world.prelook() == 0 and world.cmd("verify") == 0
    if trace == "line":
        access(world, "2026-12-26T09:30:00", g.DEV_SCORER, f"/q/runs/{RUN}@cf3445ebef35/meta.json")
    else:
        put(world.w / "logs" / {"score": f"dev_scores/{RUN}{v.DEV_TAG}.json", "log": f"eval_dev_{RUN}@cf3445ebef35.log"}[trace], "{}")
    assert world.cmd("verify") == 2 and "never a second look" in world.refused()


@pytest.mark.parametrize("at,caller,ok", [
    ("2026-12-26T10:00:00", g.DEV_SCORER, True), ("2026-12-26T10:01:00", g.DEV_SCORER, True), ("2026-12-26T09:59:59", g.DEV_SCORER, False),
    ("2026-12-26T10:01:01", g.DEV_SCORER, False), ("2026-12-26T10:00:30", "someone", False), ("no time", g.DEV_SCORER, False)])
def test_every_access_of_the_run_must_be_the_looks_own(world, at, caller, ok):
    assert world.prelook() == 0
    world.look()                                                                                     # 10:00:00 to 10:01:00
    access(world, "2026-12-26T10:03:00", g.DEV_SCORER, f"/q/runs/{RUN}_other@cf3445ebef35/meta.json")     # another run's
    access(world, at, caller, f"/q/runs/{RUN}@cf3445ebef35/meta.json")
    assert world.final() == (0 if ok else 2), world.refused()
    assert ok or ("outside its one look" in world.refused() and world.rec("final") is None)


def test_xs_aggregate_and_the_organizers_answers_are_checked_before_the_look(world, monkeypatch):
    good = world.x_agg.read_text()
    put(world.x_agg, good + " ")
    assert world.prelook() == 2 and "not the aggregate X's final record pins" in world.refused()
    put(world.x_agg, good)
    f = g.FIXED_FILES["X_FINAL_RECORD"]
    rec = json.loads(f.read_text())
    rec["bars"]["X8"]["c"]["X"] = 5
    old = f.read_text()
    put(f, rec), world.repin("X_FINAL_RECORD", f)
    assert world.cmd("decide", "--phase", "prelook") == 2 and world.rec("prelook") is None
    put(f, old), world.repin("X_FINAL_RECORD", f)
    monkeypatch.setattr(mg, "designation", lambda *a: "OUT")
    assert world.cmd("decide", "--phase", "prelook") == 2 and "no longer allow" in world.refused() and world.rec("prelook") is None


def test_a_judge_pair_of_x2_that_touches_xs_side_refuses(world):
    assert world.cmd("begin") == 0
    q, a = world.w / "eval_x2/judge/S_1/pending.jsonl", world.w / "eval_x2/judge/S_1/verdicts.jsonl"
    put(q, '{"id": "9", "prompt": "p"}\n'), put(a, '{"id": "9", "verdict": 0}\n')                        # X's prompt, the other verdict
    assert world.cmd("decide", "--phase", "prelook") == 2 and "touches X's side" in world.refused()
    put(q, '{"id": "9", "prompt": "new"}\n')
    world.sides[g.X, "msv_id"]["judged_null"] = ["i0001"]                                             # not so in X's record
    assert world.cmd("decide", "--phase", "prelook") == 2 and "touches X's side" in world.refused()
    world.sides[g.X, "msv_id"]["judged_null"] = []
    assert world.cmd("decide", "--phase", "prelook") == 0


def test_weights_swapped_after_the_authorization_refuse(world):
    assert world.prelook() == 0
    break_run(world, "changed weights")
    assert world.cmd("verify") == 2 and "wrong export" in world.refused()
    world.look()
    assert world.final() == 2 and world.rec("final") is None


def test_a_wrong_package_refuses(world):
    weights(world.pkg / "model.safetensors", 248_320)                                     # not trimmed: other counts
    assert world.prelook() == 2 and "not X's pre-registered package" in world.refused()
    weights(world.pkg / "model.safetensors", 127_961)
    put(world.w / "eval_x2" / RUN / "package.txt", "/elsewhere\n")
    assert world.cmd("decide", "--phase", "prelook") == 2 and "pinned package" in world.refused()


def test_x_side_must_be_its_record(world):
    assert world.cmd("begin") == 0
    put(world.w / "xj/verdicts.jsonl", '{"id": "1", "verdict": 0}\n')
    assert world.cmd("decide", "--phase", "prelook") == 2 and "judge pair" in world.refused()
    put(world.w / "xj/verdicts.jsonl", '{"id": "1", "verdict": 1}\n')
    world.sides[g.X, "msv_id"]["files"] = {"x": "0" * 64}
    assert world.cmd("decide", "--phase", "prelook") == 2 and "not those of its record" in world.refused()


def test_x2s_judge_pairs_come_after_exactly_xs(world):
    put(world.w / "eval_moe/judge/S_x/pending.jsonl", ""), put(world.w / "eval_moe/judge/S_x/verdicts.jsonl", "")     # not in X's record
    a, b = put(world.w / "eval_x2/judge/S_1/pending.jsonl", ""), put(world.w / "eval_x2/judge/S_1/verdicts.jsonl", "")
    assert g.all_pairs() == [(world.w / "xj/pending.jsonl", world.w / "xj/verdicts.jsonl"), (a, b)] and mg.all_pairs is g.all_pairs


def test_predictions_older_than_the_export_refuse(world):
    f = next(iter(world.sides[RUN, "msv_id"]["files"]))
    os.utime(f, (T("2026-12-24T19:00").timestamp(),) * 2)
    assert world.prelook() == 2 and "older than X2's export" in world.refused()


def test_cutoffs(world):
    world.t = T("2026-12-27T12:00")
    assert world.prelook() == 0                                                        # exactly at the cutoff: still in time
    world.look(at="2026-12-27T12:00:00")
    assert world.final() == 10                                                           # five minutes after it
    r = world.rec("final")
    assert r["status"] == "ABANDONED" and "dev" not in r and "bars" not in r


@pytest.mark.parametrize("how", ["late decision", "late export", "never trained"])
def test_abandoned_without_a_look(world, how):
    if how == "late decision":
        world.t = T("2026-12-27T12:01")
    elif how == "late export":
        put(world.w / "logs" / f"export_{RUN}.log", "2026-12-26T00:00:01+01:00 EXPORT-VERIFIED: x\n")
    else:
        world.commit(**{k: "TO_FILL" for k in world.pins if k.startswith("X2_")})
    assert world.cmd("decide", "--phase", "prelook") == 10 and world.rec("prelook")["status"] == "ABANDONED"
    assert world.final() == 2


def test_crash_while_recording_leaves_no_decision_and_can_be_repeated(world, monkeypatch):
    assert world.cmd("begin") == 0
    real = g.write_once

    def crash(p, text):
        if p.name == "prelook.json":
            raise OSError("disk")
        real(p, text)
    monkeypatch.setattr(g, "write_once", crash)
    assert world.cmd("decide", "--phase", "prelook") == 1 and world.rec("prelook") is None
    monkeypatch.setattr(g, "write_once", real)
    assert world.cmd("decide", "--phase", "prelook") == 0


# --- the job -----------------------------------------------------------------------------------------------------------------
REAL_W, REAL_MOE, REAL_MAIN = "/home/prachh/work/mmbu", "/home/prachh/v/mmbu-moe", "/home/prachh/v/mmbu"
UV = r'''#!/bin/bash
W=@W@; a="$*"; mode=$(cat $W/mode 2>/dev/null); D=$W/eval_x2/gate/X2
name=other
case "$a" in
  *x2_gate.py*) name=${a##*x2_gate.py }; name=gate:${name// /_}; name=${name/_--runs*/} ;;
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
  gate:plan) echo '{"ingredients_final": true, "XP": {"exists": true, "candidate": "@RUN@"}}' ;;
  gate:decide_--phase_prelook) mkdir -p $D; echo "{\"status\": \"$(cat $W/pre)\", \"X\": \"@RUN@\", \"plan\": {\"k4_latest\": \"$(cat $W/k4)\"}}" > $D/prelook.json ;;
  gate:decide_--phase_final) echo '{"status": "PASSED"}' > $D/final.json ;;
  dev:score) echo '{"n": 1}' > $W/logs/dev_scores/@RUN@@cf3445ebef35.json; echo DEVNUMBER ;;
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
        for d in ("logs/dev_scores", "eval_moe/locks", "eval_v96/locks", "scratch/larger_models/locks", f"ckpt/{RUN}/export", "judge_model", "bin"):
            (w / d).mkdir(parents=True)
        for f in (moe / "envs/train/env.sh", main / "envs/compat-vllm032/env.sh", w / f"ckpt/{RUN}/export/config.json",
                  w / "judge_model/config.json", w / "pkg/config.json", w / "pkg/mmbu_eval.yaml", w / "logs/dev_access.log"):
            put(f, "")
        n = 0
        for d, a, b in (("v1cu", "items_f", "items_f_f2"), *((s, "items", "items_f2") for s in ("new_v9_ext5", "new_v9_ext6", "unseen_v92"))):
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
        self.job = put(w / "x2/tools/x2/score_x2.sh", sub((HERE / "score_x2.sh").read_text()).replace(sha(real), sha(old)))
        put(w / "x2/tools/x2/PINS.txt", f"SCORE_JOB_SHA256={sha(self.job)}\nX2_RUN={RUN}\nX2_PACKAGE_DIR={w}/pkg\n")
        for name, t in (("uv", UV), ("nvidia-smi", SMI), ("sleep", "#!/bin/bash\nexit 0\n")):
            put(w / "bin" / name, t.replace("@W@", str(w)).replace("@RUN@", RUN)).chmod(0o755)
        put(w / "pre", "LOOK_AUTHORIZED"), put(w / "k4", "2099-01-01T00:00:00+01:00")

    def run(self, mode, gpus="0", left="20000", env=None):
        e = {**os.environ, "PATH": f"{self.w}/bin:{os.environ['PATH']}", "GPUS": gpus, "DEADLINE": f"@{int(time.time()) + int(left)}", **(env or {})}
        return subprocess.run(["bash", str(self.job), mode], capture_output=True, text=True, timeout=120, env=e, start_new_session=True)

    def calls(self, models_only=True):
        f = self.w / "calls"
        xs = [x.split()[0] for x in f.read_text().splitlines()] if f.exists() else []
        return [x for x in xs if not models_only or not x.startswith("gate:")]

    def log(self, mode):
        f = self.w / f"logs/score_x2_{mode}.log"
        return f.read_text() if f.exists() else ""

    def look(self, what):
        return (self.w / "logs/dev_access.log").read_text().count(f"\ttools/x2/score_x2.sh\tMOE-DEV-LOOK-{what} cand=X2 run={RUN} ")


@pytest.fixture
def job(tmp_path):
    return Job(tmp_path)


LOOK = ["dev:infer", "dev:judge", "dev:judge-meta", "dev:score"]


def test_job_scores_every_set_once_into_eval_x2_and_resumes_after_a_crash(job):
    put(job.w / "mode", "crash preds")
    assert job.run("sets").returncode != 0 and job.calls() == ["preds"]
    r = job.run("sets")
    assert r.returncode == 0, job.log("sets")
    assert job.calls() == ["preds"] * 6 + ["judge"]                                       # the crashed one again, then the rest
    c = (job.w / "calls").read_text()
    assert "--gpu-mem 0.92" in c and f"--model {job.w}/ckpt/{RUN}/export" in c
    assert c.index("gate:check-pins_--for_score") < c.index("gate:begin") < c.index("preds")
    assert not any((job.w / "eval_moe").glob("sft*")) and len(list((job.w / "eval_x2" / RUN).glob("official_*/preds.jsonl"))) == 9
    assert job.run("sets").returncode == 0 and job.calls().count("preds") == 6              # nothing repeated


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
    assert r.returncode == 2 and "not the job that scored X" in r.stdout


def test_job_dry_runs_at_both_utilizations(job):
    assert job.run("dryrun").returncode == 0, job.log("dryrun")
    c = [x for x in (job.w / "calls").read_text().splitlines() if x.startswith("dry ")]
    assert [re.search(r"--gpu-mem (\S+)", x).group(1) for x in c] == ["0.92", "0.90"]
    d = job.w / "eval_x2" / RUN
    assert (d / "package.txt").read_text().strip() == f"{job.w}/pkg" and (d / "dry_run_0.90/moe_kernel.txt").read_text().strip()


def test_job_takes_one_look_only_after_the_authorization(job):
    r = job.run("decide")
    assert r.returncode == 0, job.log("decide")
    assert job.calls() == LOOK and job.look("START") == job.look("END") == 1
    assert job.calls(False) == ["gate:check-pins_--for_decide", "gate:decide_--phase_prelook", "gate:verify", *LOOK, "gate:decide_--phase_final"]
    assert "X2 DECIDED: PASSED" in job.log("decide") and "DEVNUMBER" not in job.log("decide") + r.stdout + r.stderr
    assert job.run("decide").returncode == 0 and job.calls() == LOOK                             # decided: nothing again


@pytest.mark.parametrize("status", ["NOT_PASSED", "ABANDONED"])
def test_job_takes_no_look_without_authorization(job, status):
    put(job.w / "pre", status)
    assert job.run("decide").returncode == 0 and job.calls() == [] and f"X2 DECIDED: {status}" in job.log("decide")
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
        assert "ABORT: X2: a dev look started and did not finish" in job.log("decide")
        assert not (job.w / "eval_x2/gate/X2/final.json").exists()


@pytest.mark.parametrize("mode", ["crash gate:verify", "crash gate:decide_--phase_final"])
def test_job_resumes_between_the_steps_of_the_decision(job, mode):
    put(job.w / "mode", mode)
    assert job.run("decide").returncode != 0
    assert job.run("decide").returncode == 0 and job.calls() == LOOK and job.look("START") == job.look("END") == 1
    assert "X2 DECIDED: PASSED" in job.log("decide")
    assert job.calls(False).count("gate:verify") == (2 if "verify" in mode else 1)                # never after the look: it would refuse


def test_job_takes_no_look_after_the_cutoff_or_without_time(job):
    put(job.w / "k4", "2026-01-01T00:00:00+01:00")
    assert job.run("decide").returncode == 0 and job.calls() == []                              # the gate then records ABANDONED
    for f in (job.w / "eval_x2/gate/X2").iterdir():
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
    sh = (f'SCORE_X2_TEST=1 source {job.job}; GPUS="{gpus}"; DEADLINE=$(date -Is -d "+20 minutes"); x2_load sets; deadlines_ok >/dev/null; '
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
    new = f"SCORE_X2_TEST=1 source {job.job}; GPUS=0; DEADLINE=x; x2_load sets; "
    show = "declare -f predict preds_complete set_files predict_sets judge_stage judge mode_dryrun dev_look look_lines dev_line gpu_run code_ok"
    a, b = (subprocess.run(["bash", "-c", s + show], capture_output=True, text=True, check=True).stdout for s in (src, new))
    for x, y in ((f"{job.w}/eval_moe)", f"{job.w}/eval_x2)"), ("tools/moe/score_moe.sh", "tools/x2/score_x2.sh"), ("$GD/X/", "$GD/X2/"),
                 ("cand=X ", "cand=X2 "), ('"X: ', '"X2: '), ("ABORT: X: ", "ABORT: X2: ")):
        a = a.replace(x, y)
    assert a == b and len(a) > 5000


def test_the_jobs_look_lines_are_what_the_gate_reads(world, tmp_path_factory):
    j = Job(tmp_path_factory.mktemp("job"))
    assert j.run("decide").returncode == 0
    world.mp.setattr(v, "DEV_ACCESS_LOG", j.w / "logs/dev_access.log")
    lines = [x for _, x in g.look_lines()]
    assert [x.split()[0] for x in lines] == ["MOE-DEV-LOOK-START", "MOE-DEV-LOOK-END"]
    assert lines[0].endswith(f" run={RUN} prelook_sha256={sha(j.w / 'eval_x2/gate/X2/prelook.json')}")
    assert lines[1].endswith(f" run={RUN} rc=0 aggregate_sha256={sha(j.w / 'logs/dev_scores' / (RUN + v.DEV_TAG + '.json'))}")
