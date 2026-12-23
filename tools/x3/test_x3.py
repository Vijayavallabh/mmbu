"""Tests of x3_gate.py on fakes only: no model, no GPU, no dev file, no real prediction. The gate runs its real code on a fake tree
(header-only weights, fake per-item vectors, fake dev aggregates, fake commits of the approval, the recipe and the chain); real are git
(the rule text, the averaging and export code), RULE_STATUS.txt and the functions of the X2, MoE and V95 gates. The scoring job's tests:
test_score_x3.py.

  cd <this checkout> && env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \\
      uv run --project /home/prachh/v/mmbu-moe --no-sync python -m pytest -q -p no:cacheprovider tools/x3/test_x3.py
"""
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import re
import struct
import subprocess
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("x3_gate_under_test", HERE / "x3_gate.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
mg, v = g.mg, g.v
X2, U, STEPS, K = g.X2, g.U_RUN, g.STEPS, g.K
CHAIN_COMMIT, RECIPE_COMMIT, APPROVAL_COMMIT = "c" * 40, "e" * 40, "a" * 40        # fake commits
REAL_CHAIN = "1ba9c4d0015fd2dace4ffff119c777b56229c288"                                      # branch x3-chain36: the chain itself
V = ["v0-20261223-190000", "v1-20261224-030000", "v2-20261224-110000", "v3-20261224-180000"]
W0 = "model.safetensors"
ROWS = b'{"messages": [1], "images": []}\n' * 3
APPROVED = {"approved": ["X3-1", "X3-2", "X3-3", "X3-4", "X3-5"], "at": "2026-12-23T11:38:10+01:00", "words": "yes, do X3"}
KW = '{"num_stable_steps": 0, "num_decay_steps": 4820, "min_lr_ratio": 0.5}'
real_fixed, MOE_COMMIT = g.fixed_values, g.x2.MOE_CODE_COMMIT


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


def git_file(rel):
    """The chain's files at the fake commit: the averaging and export code is real, the rest stands in."""
    if rel not in g.x2.MOE_CODE:
        return f"# {rel}\n".encode()
    return subprocess.run(["git", "-C", str(g.REPO), "show", f"{MOE_COMMIT}:{rel}"], capture_output=True, check=True).stdout


def run_sh(w, run, model, data, n, sched, steps, save, seed, extra=""):
    """The first line of an ms-swift log, in the form of X2's."""
    return (f"run sh: `{w}/venv/bin/python -m torch.distributed.run --nproc_per_node {n} --master_port 29668 {w}/venv/lib/swift/cli/sft.py "
            f"--model {model} --model_type qwen3_5_moe --dataset {data} --freeze_vit true --learning_rate {'1e-5' if n == 4 else '4.33e-6'} "
            f"--lr_scheduler_type cosine --warmup_ratio 0.03 --num_train_epochs {2 if n == 4 else 1} --max_steps {steps} --save_steps {save} --seed {seed} "
            f"--data_seed {seed} --output_dir {w}/ckpt/{run} --router_aux_loss_coef 0.001 --lr_scheduler_type {sched}{extra}`\n")


def vec(n, k):
    return {(f"i{j:04d}", 0): int(j < k) for j in range(n)}


def side(run, name, k1=50, k2=50, trunc=0, ok1=1000, ok2=100, gg=0, gc=0, cut2=(0, 0), n=None):
    return {"run": run, "set": name, "p1": vec(n or (120 if name == "unseen_v92" else 100), k1), "p2": {k: F(x) for k, x in vec(100, k2).items()},
            "ok1": ok1, "n1": 1000, "ok2": ok2, "n2": 100, "truncated": trunc, "grader_guard": gg, "grader_compliance": gc, "judged_null": [],
            "files": {}, "cut2": {"cut": cut2[0], "cut_unparsed": cut2[1]}}


def weights(path, vocab, k, experts=72, tag="x", at=None, more=()):
    """A safetensors header with the MoE model's real shapes and no data (the census reads headers only), and its config."""
    T_ = {}
    shapes = {"model.language_model.embed_tokens.weight": [vocab, 2048], "lm_head.weight": [vocab, 2048]}
    for i in range(40):
        p = f"model.language_model.layers.{i}.mlp."
        shapes |= {p + "experts.gate_up_proj": [experts, 1024, 2048], p + "experts.down_proj": [experts, 2048, 512], p + "gate.weight": [experts, 2048]}
    shapes["model.visual.rest"] = [11_939_550_576 - 2 * 248_320 * 2048 - 40 * 72 * (3 * 1024 * 1024 + 2048)]
    for n, s in [*shapes.items(), *((n, [0]) for n in more)]:
        T_[n] = {"dtype": "BF16", "shape": s, "data_offsets": [0, 0]}
    h = json.dumps({"__metadata__": {"tag": tag}, **T_}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(h)) + h)
    c = put(path.parent / "config.json", {"text_config": {"num_experts": experts, "num_experts_per_tok": k}})
    if at:
        for f in (path, c):
            os.utime(f, (at.timestamp(), at.timestamp()))


def agg(run, base="0.4500", other=1500, mal=0):
    count = 60
    return {"run": run + v.DEV_TAG, "model": str(Path("/home/prachh/work/mmbu/ckpt") / run / "export"), "dev_snapshot": v.og().DEV_SNAPSHOT,
            "field_judge_version": v.og().FACT_JUDGE_VERSION, "base_score_C_source": "pass2.judge.field_credit_strict", "base_score_0.8T_0.2C": float(base),
            "n_items": 3107, "pass1": {"n": 3107, "unjudged": 0, "accuracy_strict": round((other + count) / 3107, 6), "status_counts": {"ok": 3107 - mal},
                                       "by_task": {"counting": {"n": 207, "acc": count / 207}, "other": {"n": 2900, "acc": other / 2900}}},
            "pass2": {"judge": {"field_credit_strict": 0.8, "missing_verdicts": 0, "hedged_scored_0": 0}}, "scored_at": "2026-12-26T10:00:00+01:00"}


class World:
    """A finished X3 run and a finished U, both scored and packaged, with X2's records; every place of the gate points into tmp."""

    def __init__(self, mp, w):
        k = g.K
        self.mp, self.w, self.k, self.form, self.t, self.committed = mp, w, k, g.FORM, T("2026-12-26T09:00"), {}
        self.run, C, gate = g.x3_run(k), w / "ckpt", w / "eval_x3" / "gate"
        self.RUN = C / self.run
        common = dict(CKPT=C, LOGS=w / "logs", GATE_DIR=gate, JUDGE_DIR=w / "eval_x3/judge", now=lambda: self.t)
        for m, kv in ((g, dict(common, ROOT=w / "eval_x3", X2_ROOT=w / "eval_x2", PINS_FILE=w / "PINS.txt", K_CHOSEN=w / "x3/K_CHOSEN", DATA=w / "full.jsonl",
                               DATA_SHA256=hashlib.sha256(ROWS).hexdigest(), N_PROXY=120, N_PROXY7=100, N_REPLIES=4500,
                               KNOWN_TRAININGS={n: m.replace(str(g.CKPT), str(C)) for n, m in g.KNOWN_TRAININGS.items()})),
                      (mg, dict(common, MOE=w / "eval_x3")),
                      (v, dict(LOGS=w / "logs", DEV_SCORES=w / "logs/dev_scores", DEV_ACCESS_LOG=w / "logs/dev_access.log", BOOT=40))):
            for n, x in kv.items():
                mp.setattr(m, n, x)
        self.git()
        mp.setattr(mg, "require_pins", lambda *a, **q: {"M1_SET": "m1"})
        mp.setattr(mg, "same_weights", lambda *a, **q: {"ok": True})
        mp.setattr(v, "msv_keep", lambda ref: {"p1": sorted(ref["p1"]), "p2": sorted(ref["p2"]), "excluded": {"a": 0}})
        mp.setattr(v, "proxy_ids", lambda *a: ([f"i{j:04d}" for j in range(120)], [], {}))
        mp.setattr(v, "fixed_file_pins", lambda: {"V94_FREEZE_MANIFEST": None})
        mp.setattr(v, "m3_report", lambda *a: {})
        real_items = v.items
        self.rows = [{"id": f"i{j:04d}", "dataset_id": "other" if j < 100 else g.CHANCE[j % 2]} for j in range(120)]
        mp.setattr(v, "items", lambda s: (self.rows, []) if s == "unseen_v92" else real_items(s))
        real_og = v.og_call
        mp.setattr(v, "og_call", lambda n, *a, **q: {} if n == "dev_code_check" else real_og(n, *a, **q))
        self.sides = {}
        for run in (X2, self.run, U):
            root = w / ("eval_x2" if run == X2 else "eval_x3") / run
            for s in ("msv_id", "new_v9_ext5", "new_v9_ext6", "unseen_v92"):
                f = put(root / s / "preds.jsonl", f"{run} {s}\n", T("2026-12-25T18:00"))
                self.sides[run, s] = side(run, s) | {"files": {str(f): sha(f)}}
            f = put(root / "m1" / "preds.jsonl", f"{run} m1\n", T("2026-12-25T18:00"))
            self.sides[run, "m1"] = {"run": run, "set": "m1", "c": vec(100, 50), "truncated": 0, "grader_guard": 0, "grader_compliance": 0, "file": str(f),
                                     "sha256": sha(f), "ok": 100}
        S = self.sides
        mp.setattr(g.Sides, "msv", lambda s, r: S[r, "msv_id"])
        mp.setattr(g.Sides, "proxy", lambda s, r: S[r, "unseen_v92"])
        mp.setattr(g.Sides, "m1", lambda s, r: S[r, "m1"])
        mp.setattr(g.Sides, "pass2_cut", lambda s, r, x: x["cut2"])
        mp.setattr(g.Sides, "m1_parsed", lambda s, x: x["ok"])
        mp.setattr(g.Sides, "new", lambda s, r: {"p1": {(n, *q): x for n in ("new_v9_ext5", "new_v9_ext6") for q, x in S[r, n]["p1"].items()},
                                                 "sides": [S[r, "new_v9_ext5"], S[r, "new_v9_ext6"]]})
        self.x2_records()
        put(w / "logs/dev_access.log", f"2026-12-23T08:10:00\ttools/x2/score_x2.sh\tMOE-DEV-LOOK-START cand=X2 run={X2} x\n")
        # X2's export, X3's start folder, the training, the snapshots, the average
        self.xe, self.start = C / X2 / "export", C / f"x3_start_k{k}"
        for d, q, tag in ((self.xe, 8, "x"), (self.start, k, "scaled")):                  # other weights, as the factors make them
            weights(d / W0, 248_320, q, tag=tag)
            put(d / "LICENSE", "text"), put(d / "export_report.json", {"k": q})
        put(self.xe / "soup_report.json", {})
        self.start_verify()
        digest = g.digest_of(g.file_hashes(self.xe))
        mp.setattr(g, "fixed_values", lambda: {**real_fixed(), "X2_EXPORT_DIGEST": digest, "DATA_SHA256": g.DATA_SHA256})
        (w / "full.jsonl").write_bytes(ROWS)
        put(g.K_CHOSEN, f"K={k}\nFORM={g.FORM}\nRULE_OUTPUT_SHA256={'b' * 64}\n", T("2026-12-23T10:40"))
        self.log = put(w / "logs" / f"sft_{self.run}.log", self.run_sh())
        self.attempt(V[0])
        for n in g.SNAPSHOTS:
            self.snap(n)
        self.state()
        self.average()
        self.make_chain()
        self.t, now = T("2026-12-25T17:00"), self.t                                 # U's folder
        self.pins = {}
        assert g.main(["make-u"]) == 0
        os.utime(C / U / "export/config.json", (self.t.timestamp(),) * 2)
        self.t = now
        self.pkg = {}
        for c, run in (("X3", self.run), ("U", U)):
            self.pkg[c] = w / "release" / c
            weights(self.pkg[c] / W0, 127_961, k)
            put(w / "eval_x3" / run / "package.txt", f"{self.pkg[c]}\n")
            for u in ("0.92", "0.90"):
                self.dry(u, c)
        self.fill()

    # --- commits
    def git(self):
        real_show, real_git = mg.git_show, mg.git
        self.recipe, self.main_recipe = g.recipe_line(self.k, self.form), None                       # at RECIPE_COMMIT, and now if other
        self.approval, self.main_approval = "- X3-GATE: " + json.dumps(APPROVED), None                 # at APPROVAL_COMMIT, and now if other
        self.times = {RECIPE_COMMIT: "2026-12-23T11:50:00+01:00", APPROVAL_COMMIT: "2026-12-23T11:40:00+01:00"}
        doc = "\n".join(x for x in real_show(g.RULES_COMMIT, g.RULES_DOC).decode().split("\n") if not re.search("X3-(GATE|RECIPE):", x))     # the real lines: below

        def show(rev, rel):
            if rev == CHAIN_COMMIT:
                return git_file(rel)
            if rev == g.X3_REF:
                return self.committed.get(rel, (g.REPO / rel).read_bytes() if (g.REPO / rel).is_file() else None)
            if rel == g.RULES_DOC and rev in (g.MAIN_REF, RECIPE_COMMIT, APPROVAL_COMMIT):
                main = rev == g.MAIN_REF
                rec = "" if rev == APPROVAL_COMMIT else (main and self.main_recipe) or self.recipe
                app = (main and self.main_approval) or self.approval
                return (doc + f"\n{app}\n\n{rec}\n").encode()
            return real_show(rev, rel)

        def git(*a, **q):
            c = next((x for x in a if x in self.times), None)
            return (0, self.times[c] if a[0] == "log" else "") if c else real_git(*a, **q)
        self.mp.setattr(mg, "git_show", show)
        self.mp.setattr(mg, "git", git)

    # --- X2's records
    def x2_records(self):
        w, S = self.w, self.sides
        q, a = put(w / "xj/pending.jsonl", '{"id": "1", "prompt": "p"}\n'), put(w / "xj/verdicts.jsonl", '{"id": "1", "verdict": 1}\n')
        xs = [S[X2, s] for s in ("msv_id", "new_v9_ext5", "new_v9_ext6", "unseen_v92")]
        rec = {"X": X2, "status": "LOOK_AUTHORIZED", "verdict_files": v.Cache([(q, a)]).files, "inputs": {f"{X2} {s['set']}": s["files"] for s in xs},
               "m1_files": {X2: {"sha256": S[X2, "m1"]["sha256"]}}, "bars": {"FORMAT": v.b5(xs[0], xs, (S[X2, "m1"],))}, "proxy_rows": {},
               "cache_conflicts": 0, "judged_null_scored_0": {f"{X2} msv_id": 0}}
        self.x_agg = put(w / "logs/dev_scores" / f"{X2}{v.DEV_TAG}.json", agg(X2))
        s = float(mg.dec60(v.dev_numbers(self.x_agg)["base"]) * mg.mult(g.P_X2))
        fin = {"status": "PASSED", "X": X2, "dev": {X2: {"file": str(self.x_agg), "sha256": sha(self.x_agg)}},
               "bars": {"DEV": {"P_X2": g.P_X2, "a": {"S_X2": s}, "c": {"X2": 0}}}}
        gate = w / "eval_x2/gate/X2"
        self.args = {"model": "/x", "model_dir": "/x", "dataset": ["/v94"], "learning_rate": 4.33e-6, "lr_scheduler_type": "constant_with_warmup",
                     "lr_scheduler_kwargs": None, "warmup_ratio": 0.03, "max_steps": -1, "save_steps": 1125.0, "seed": 43, "data_seed": 43, "num_train_epochs": 1.0,
                     "global_world_size": 3, "local_world_size": 3, "external_plugins": [], "freeze_vit": True, "weight_decay": 0.0, "output_dir": "/o",
                     "resume_from_checkpoint": None, "training_args": "text", "trainable_parameters_regex": "heal"}
        log = run_sh(w, X2, g.KNOWN_TRAININGS[X2], "/v94", 3, "constant_with_warmup", -1, 1125, 43)
        self.mp.setattr(g, "FIXED_FILES", {
            "X2_GATE_RECORD": put(gate / "prelook.json", rec), "X2_FINAL_RECORD": put(gate / "final.json", fin), "X2_TRAIN_LOG": put(w / "logs" / f"sft_{X2}.log", log),
            "X2_ARGS": put(w / "ckpt" / X2 / "v0-1/args.json", self.args), "ALPHA": put(w / "x3/alpha.json", {str(k): [0.9] * 40 for k in g.KS}),
            "START_VERIFY": w / "ckpt" / f"x3_start_k{K}_verify.json",
            "NEW7_P1": put(w / "new7/1", "a"), "NEW7_P2": put(w / "new7/2", "b")})

    def start_verify(self, **kw):
        """The start folder's own verification, as train/x3_start.py writes it (kw changes it), and its pin if there are pins."""
        f = put(g.FIXED_FILES["START_VERIFY"], {"ok": True, "problems": [], "k": K, "form": g.FORM, "export_final": str(self.start), "x2": str(self.xe),
                                                "factors": [0.9] * 40, "alpha_sha256": sha(g.FIXED_FILES["ALPHA"]), "tensors": {"sha256": g.file_hashes(self.start)},
                                                "against_x2": {"identical": 6706, "scaled": 2880, "tensors": 9586, "problems": []}, **kw})
        if hasattr(self, "pins"):
            self.repin("START_VERIFY", f)

    # --- the training
    def run_sh(self, extra=""):
        return run_sh(self.w, self.run, self.w / "ckpt" / f"x3_start_k{self.k}", g.DATA, 4, g.SCHEDULER, STEPS, 1282, 44, f" --lr_scheduler_kwargs {KW}{extra}")

    def attempt(self, name, start=0, stop=STEPS, end=True, src=None, saves=(), **kw):
        """An attempt's args.json and logging.jsonl as ms-swift writes them: every 10 steps, the rate with 8 decimals."""
        d = self.RUN / name
        rows = [{"loss": 0.08, "learning_rate": round(g.rate(i), 8), "global_step/max_steps": f"{i}/{STEPS}"} for i in range(start + 10, stop + 1, 10)]
        rows += [{"train_runtime": 1.0, "global_step/max_steps": f"{STEPS}/{STEPS}"}, {"log_history": [{"loss": 1}]}] if end else []
        put(d / "logging.jsonl", "".join(json.dumps(x) + "\n" for x in rows))
        put(d / "args.json", {**self.args, "model": str(self.w / "ckpt" / f"x3_start_k{self.k}"), "model_dir": str(self.w / "ckpt" / f"x3_start_k{self.k}"),
                              "dataset": [str(g.DATA)], "learning_rate": 1e-5, "lr_scheduler_type": g.SCHEDULER, "lr_scheduler_kwargs": g.SCHEDULER_KW, "max_steps": STEPS,
                              "save_steps": 1282.0, "seed": 44, "data_seed": 44, "num_train_epochs": 2.0, "global_world_size": 4, "local_world_size": 4,
                              "output_dir": str(d), "resume_from_checkpoint": src and str(self.RUN / src), "training_args": "other", **kw})
        for n in saves:
            for x in ("latest", "trainer_state.json", "config.json"):
                put(d / f"checkpoint-{n}" / x, "x")

    def snap(self, n, attempt=V[0], link=None, **kw):
        c = self.RUN
        put(c / f"snapshots/checkpoint-{n}/SNAPSHOT.json", {"step": n, "source": f"{c}/{attempt}/checkpoint-{n}", **(link or {})})
        put(c / f"snapshot_exports/checkpoint-{n}_verify.json", {"ok": True, "checkpoint": f"{c}/snapshots/checkpoint-{n}",
                                                                 "tensors": {"sha256": {W0: f"{n:064d}", "LICENSE": "3" * 64}}, **kw})

    def state(self, fn=lambda s: s, at="2026-12-25T09:00"):
        s = {"global_step": STEPS, "max_steps": STEPS, "log_history": [{"step": i, "learning_rate": g.rate(i), "loss": 0.08, "grad_norm": 0.3}
                                                                    for i in [1, *range(10, STEPS + 1, 10)]]}
        return put(self.RUN / f"snapshots/checkpoint-{STEPS}/trainer_state.json", fn(s), T(at))

    def average(self, fn=lambda r: r, ver=None, **kw):
        """The averaged export with its report (fn edits it) and its verification (ver changes it), and their pins if there are pins."""
        c, d = self.RUN, self.RUN / "export"
        weights(d / W0, 248_320, **{"k": self.k, "at": T("2026-12-25T13:00"), **kw})
        parts = [(c / f"snapshot_exports/checkpoint-{n}", f"{n:064d}") for n in g.SNAPSHOTS]
        put(d / "soup_report.json", fn({"kind": "uniform weight average", "verify_ok": True, "soup_safetensors_sha256": {W0: sha(d / W0)},
                                        "ingredients": [{"export": str(p), "safetensors_sha256": {W0: h}} for p, h in parts]}))
        ev = put(c / "export_verify.json", {"ok": True, "problems": [], "export_final": str(d), "x": str(self.start), "snapshots": [str(p) for p, _ in parts],
                                            "against_x": {"problems": [], "trained_params": g.TRAINED}, "mean": {"tensors": 90, "problems": []},
                                            "tensors": {"sha256": g.file_hashes(d)}, **(ver or {})}, T("2026-12-25T13:01"))
        if hasattr(self, "pins"):
            self.commit(X3_EXPORT_DIGEST=g.digest_of(g.file_hashes(d)), X3_EXPORT_VERIFY=f"{sha(ev)}  {ev}")

    def make_chain(self):
        d = self.chain = self.w / "chain"
        for rel, f in {g.CHAIN_REL: d / "chain_x3.sh", **{x: d / "code" / x for x in g.CHAIN_CODE}}.items():
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(git_file(rel))
        put(d / "CODE_COMMIT", CHAIN_COMMIT + "\n")
        put(d / "x3.env", f"# settings\nK={self.k}\nFORM={self.form}\nRUN=sft_t3_q36moe72_v96a_k${{K}}_x3\nSTART_MODEL={self.w}/ckpt/x3_start_k${{K}}\nDATA={g.DATA}\nDATA_SHA={g.DATA_SHA256}\n"
                          f"GPUS={g.GPUS}   # all\nEPOCHS=2\nLR=1e-5\nLR_SCHED=warmup_stable_decay\nLR_KWARGS='{KW}'\nWARMUP=0.03\nSEED=44\nDATA_SEED=44\nDEEPSPEED=zero3\nSAVE_STEPS=1282\n"
                          "SNAP_STEPS=5128,6410,7692,8974,10256\nMAX_STEPS=10256\nEXPECT_EXPERTS=72\nEXPECT_TOPK=$K\nEXPECT_TOTAL=11939550576\n"
                          "EXPECT_ACTIVE=$(( 2879853936 + K * 125829120 ))\nEXPECT_TRAINED=6129582080\n")
        put(d / "GO", f"RECIPE_COMMIT={RECIPE_COMMIT}\nAPPROVED=the user, 2026-12-23 11:38 CET\nLATEST_START=2026-12-23T20:00:00+01:00\n")
        put(d / "PINS.files", f"{sha(self.start / W0)}  {self.start}/{W0}\n{g.DATA_SHA256}  {g.DATA}\n{'4' * 64}  {self.start}/config.json\n")
        for n in (*g.CHAIN.values(), "GO"):
            os.utime(d / n, (T("2026-12-23T12:00").timestamp(),) * 2)

    # --- the packages and the pins
    def dry(self, u, c="X3", spq=0.03, **kw):
        d = self.w / "eval_x3" / (self.run if c == "X3" else U) / f"dry_run_{u}"
        put(d / "dry_run.json", {"versions": {"vllm": "0.32.0"}, "engine_args": {"tensor_parallel_size": 1, "trust_remote_code": False},
                                 "resources": {"gpu_memory_utilization": float(u), "gpu_memory_utilization_set_by": "--gpu-mem", "peak_gib": 77.0,
                                               "s_per_q_batched": spq}, "gpu": "NVIDIA H100 80GB HBM3", "n_pass1": 5, "n_pass2": 5, "repo": str(self.pkg[c]), **kw})
        put(d / "moe_kernel.txt", "Using TRITON Unquantized MoE backend\n")

    def fill(self):
        fp = lambda f: f"{sha(f)}  {f}"  # noqa: E731
        gs, js = sha(g.REPO / g.GATE_REL), sha(g.REPO / g.JOB_REL)
        self.commit(**{**g.fixed_values(), "RULES_TEXT_SHA256": v.sha256_text(g.rules_text(g.RULES_COMMIT)), "GATE_SHA256": gs, "SCORE_JOB_SHA256": js,
                       **{k: fp(f) for k, f in g.FIXED_FILES.items()}, "INDEPENDENT_CHECK": f"fake, of {gs} and {js}", "APPROVAL_COMMIT": APPROVAL_COMMIT,
                       "K_CHOSEN": fp(g.K_CHOSEN), "X3_RECIPE_COMMIT": RECIPE_COMMIT, "X3_TRAIN_LOG": fp(self.log), **{k: fp(self.chain / n) for k, n in g.CHAIN.items()},
                       "X3_EXPORT_VERIFY": fp(self.RUN / "export_verify.json"), "X3_EXPORT_DIGEST": g.digest_of(g.file_hashes(self.RUN / "export")),
                       "X3_PACKAGE_DIR": str(self.pkg["X3"]), "U_EXPORT_DIGEST": g.digest_of(g.file_hashes(self.w / "ckpt" / U / "export")),
                       "U_PACKAGE_DIR": str(self.pkg["U"])})

    def commit(self, **kw):
        self.pins.update(kw)
        text = "".join(f"{k}={x}\n" for k, x in self.pins.items())
        put(self.w / "PINS.txt", text)
        self.committed[g.PINS_REL] = text.encode()

    def repin(self, key, f):
        self.commit(**{key: f"{sha(f)}  {f}"})

    def slog(self, fn):
        self.repin("X3_TRAIN_LOG", put(self.log, fn(self.log.read_text())))

    def chain_file(self, name, fn, at="2026-12-23T12:00"):
        f = self.chain / name
        self.repin({n: k for k, n in g.CHAIN.items()}[name], put(f, fn(f.read_text()), T(at)))

    # --- the commands
    def cmd(self, *a, cand="X3"):
        return g.main(["--cand", cand, *a])

    def rec(self, phase, cand="X3"):
        f = self.w / "eval_x3/gate" / cand / f"{phase}.json"
        return json.loads(f.read_text()) if f.is_file() else None

    def refused(self, cand="X3"):
        fs = sorted((self.w / "eval_x3/gate" / cand).glob("refused_*"), key=lambda f: f.stat().st_mtime_ns)
        return json.loads(fs[-1].read_text())["refused"] if fs else ""

    def prelook(self, cand="X3"):
        assert self.cmd("begin", cand=cand) == 0, self.refused(cand)
        return self.cmd("decide", "--phase", "prelook", cand=cand)

    def look(self, a=None, at="2026-12-26T10:00:00", rc=0, cand="X3"):
        """What the job's look leaves behind."""
        t, run = T(at), self.run if cand == "X3" else U
        f = put(self.w / "logs/dev_scores" / f"{run}{v.DEV_TAG}.json", a or agg(run), t + dt.timedelta(seconds=30))
        pre = sha(self.w / "eval_x3/gate" / cand / "prelook.json")
        with open(self.w / "logs/dev_access.log", "a") as h:
            for s, x in ((0, f"START cand={cand} run={run} prelook_sha256={pre}"), (60, f"END cand={cand} run={run} rc={rc} aggregate_sha256={sha(f)}")):
                h.write(f"{(t + dt.timedelta(seconds=s)).strftime('%Y-%m-%dT%H:%M:%S')}\t{g.JOB_CALLER}\tMOE-DEV-LOOK-{x}\n")
        self.t = t + dt.timedelta(minutes=5)

    def final(self, cand="X3"):
        return self.cmd("decide", "--phase", "final", cand=cand)

    def set_side(self, name, cand="X3", **kw):
        run = self.run if cand == "X3" else U
        self.sides[run, name] = {**side(run, name, **kw), "files": self.sides[run, name]["files"]}


@pytest.fixture
def world(monkeypatch, tmp_path):
    cwd = os.getcwd()
    yield World(monkeypatch, tmp_path)
    os.chdir(cwd)


def begins(world, why, cand="X3"):
    """begin refuses with this reason, and records nothing."""
    assert world.cmd("begin", cand=cand) == 2 and why in world.refused(cand), world.refused(cand)
    assert world.rec("scoring", cand) is None


def failed(world, cand="X3"):
    return [k for k, b in world.rec("prelook", cand)["bars"].items() if not b["passed"]]


# --- the bars, both sides of each margin --------------------------------------------------------------------------------------
OWN_SET_CASES = [
    ("MSV_ID", "msv_id", dict(k1=49), True), ("MSV_ID", "msv_id", dict(k1=48), False), ("MSV_ID", "msv_id", dict(k2=49), True), ("MSV_ID", "msv_id", dict(k2=48), False),
    ("MSV_NEW", "new_v9_ext5", dict(k1=46), True), ("MSV_NEW", "new_v9_ext5", dict(k1=45), False),                     # 200 pooled items
    ("PROXY", "unseen_v92", dict(k1=49), True), ("PROXY", "unseen_v92", dict(k1=48), False),
    ("FORMAT", "msv_id", dict(ok1=997), True), ("FORMAT", "msv_id", dict(ok1=996), False), ("FORMAT", "new_v9_ext6", dict(ok1=980), False),
    ("FORMAT", "msv_id", dict(ok2=99), False), ("FORMAT", "unseen_v92", dict(ok2=99), False),
    ("FORMAT", "new_v9_ext6", dict(gg=1), False), ("FORMAT", "new_v9_ext6", dict(gc=1), False),
    ("FORMAT", "unseen_v92", dict(trunc=2), True), ("FORMAT", "unseen_v92", dict(trunc=3), False),
    # a cut-off Pass-2 reply that does not parse counts within the 2 and does not fail the parse bar; a whole one that does not parse does
    ("FORMAT", "msv_id", dict(trunc=2, ok2=98, cut2=(2, 2)), True), ("FORMAT", "msv_id", dict(trunc=2, ok2=98, cut2=(2, 1)), False),
    ("FORMAT", "new_v9_ext5", dict(trunc=3, ok2=97, cut2=(3, 3)), False)]


@pytest.mark.parametrize("bar,name,kw,ok", OWN_SET_CASES)
def test_own_set_bar(world, bar, name, kw, ok):
    world.set_side(name, **kw)
    assert world.prelook() == (0 if ok else 10), world.refused()
    assert world.rec("prelook")["status"] == ("LOOK_AUTHORIZED" if ok else "NOT_PASSED") and failed(world) == ([] if ok else [bar])


@pytest.mark.parametrize("k,trunc,ok,bad", [(47, 0, 100, []), (46, 0, 100, ["COUNTING"]), (50, 2, 100, []), (50, 3, 100, ["FORMAT"]), (50, 0, 87, ["FORMAT"])])
def test_counting_bar_and_its_replies(world, k, trunc, ok, bad):
    world.sides[world.run, "m1"].update(c=vec(100, k), truncated=trunc, ok=ok)                                    # 87 of 100: 4,087 of 4,100 < 0.997
    assert world.prelook() == (10 if bad else 0) and failed(world) == bad


def test_cut_off_replies_are_counted_over_all_sets_together(world):
    world.set_side("msv_id", trunc=1), world.set_side("unseen_v92", trunc=1)
    world.sides[world.run, "m1"]["truncated"] = 1
    assert world.prelook() == 10 and failed(world) == ["FORMAT"]
    b = world.rec("prelook")["bars"]["FORMAT"]
    assert (b["cut_off"]["total"], b["cut_off"]["max"], b["parts"]) == (3, 2, {"pass1": True, "pass2": True, "cut_off": False, "grader_text": True})


def test_a_swing_on_the_two_chance_level_sets_does_not_decide(world):
    """As the 27B's: it lost many points on firat and garden, where every model guesses."""
    x2, x3 = world.sides[X2, "unseen_v92"]["p1"], world.sides[world.run, "unseen_v92"]["p1"]
    for j in range(100, 120):
        x2[f"i{j:04d}", 0], x3[f"i{j:04d}", 0] = 1, 0
    assert world.prelook() == 0
    b = world.rec("prelook")["bars"]["PROXY"]
    assert (b["cell"]["n"], b["cell"]["diff_points"]) == (100, 0)
    r = b["reported_only"]
    assert r["full_proxy"]["n"] == 120 and r["full_proxy"]["diff_points"] < -16 and all(r[d]["diff_points"] == -100 for d in g.CHANCE)
    assert "reported only: full_proxy -16.67" in (g.rec_dir("X3") / "prelook.txt").read_text()


@pytest.mark.parametrize("how", ["renamed", "one more", "one gone"])
def test_the_proxy_items_of_bar_3_are_fixed(world, how):
    world.rows[100 if how != "one more" else 5]["dataset_id"] = {"renamed": "firat_other", "one more": g.CHANCE[0], "one gone": "other"}[how]
    assert world.prelook() == 2 and "not 120 and 100" in world.refused() and world.rec("prelook") is None


def test_a_wrong_number_of_replies_refuses(world):
    world.sides[world.run, "m1"]["c"] = vec(99, 50)
    world.sides[X2, "m1"]["c"] = vec(99, 50)
    assert world.prelook() == 2 and "4499 replies on our own sets, not 4500" in world.refused()


@pytest.mark.parametrize("spq,ok", [(10, True), (10.001, False)])
def test_dry_run_speed(world, spq, ok):
    world.dry("0.90", spq=spq)
    assert world.prelook() == (0 if ok else 10) and failed(world) == ([] if ok else ["DRY_RUNS"])


def test_dry_run_failed_twice_fails_and_a_wrong_dry_run_refuses(world):
    world.dry("0.92", versions={"vllm": "0.31.0"})
    assert world.prelook() == 2 and "vLLM 0.31.0" in world.refused() and world.rec("prelook") is None
    d = world.w / "eval_x3" / world.run / "dry_run_0.92"
    (d / "dry_run.json").unlink()
    put(d / "FAILED", "exit 1 after two attempts")
    assert world.cmd("decide", "--phase", "prelook") == 10 and world.rec("prelook")["status"] == "NOT_PASSED"


# (b): the fewest correct answers without counting that keep S without counting within 0.0157 of X2's (C = 0.8 in both)
_m = [(4.66e9 / p) ** 0.1 for p in (2_890_179_952, 3_393_496_432)]
NC = next(o for o in range(1500) if _m[0] * (0.8 * o / 2900 + 0.16) - _m[1] * (0.8 * 1500 / 2900 + 0.16) >= -0.0157)


# at K = 4 the size factor is 1.0162 of X2's: S is equal at base 0.45 / 1.0162
@pytest.mark.parametrize("kw,part,ok", [
    (dict(base="0.4429"), "a", True), (dict(base="0.4428"), "a", False),
    (dict(base="0.4600", other=NC), "b", True), (dict(base="0.4600", other=NC - 1), "b", False), (dict(mal=5), "c", True), (dict(mal=6), "c", False)])
def test_dev_bar(world, kw, part, ok):
    assert world.prelook() == 0
    world.look(agg(world.run, **kw))
    assert world.final() == (0 if ok else 10), world.refused()
    r = world.rec("final")
    assert r["status"] == ("PASSED" if ok else "NOT_PASSED") and r["look_taken"] is True
    assert {k: r["bars"]["DEV"][k]["passed"] for k in "abc"} == {**dict(a=True, b=True, c=True), part: ok}, r["bars"]["DEV"]


@pytest.mark.parametrize("k,packed,raw,gain", [(6, 3_141_838_192, 3_634_828_656, 0.0077), (5, 3_016_009_072, 3_508_999_536, 0.0119), (4, 2_890_179_952, 3_383_170_416, 0.0162)])
def test_k_in_the_counts_and_in_the_size_factor(k, packed, raw, gain):
    """The numbers of the addendum's draft for K = 6, 5, 4; the size factor against X2's."""
    assert g.active(k) == packed
    with g.shape(k):
        assert (mg.TOP_K, mg.EXPECTED["XP"]["active"], mg.XP_UNTRIMMED["active"]) == (k, packed, raw)
        assert (mg.EXPECTED["XP"]["total"], mg.XP_UNTRIMMED["total"]) == (11_446_560_112, 11_939_550_576)
    assert (mg.TOP_K, mg.EXPECTED["XP"]["active"], mg.XP_UNTRIMMED["active"]) == (8, 3_393_496_432, 3_886_486_896)
    n = dict(base=F("0.45"), base_nc=F("0.5"), malformed=0)
    d = g.bar_dev(n, n, packed, g.P_X2)
    assert float(d["a"]["S"] / d["a"]["S_X2"]) - 1 == pytest.approx(gain, abs=6e-5) and d["passed"]
    assert float(d["a"]["S"]) == pytest.approx(0.45 * (4.66e9 / packed) ** 0.1, rel=1e-12)


def test_a_whole_decision_at_the_fixed_k(world):
    assert world.prelook() == 0, world.refused()
    r = world.rec("prelook")
    assert (r["P"], r["run"]["k"], r["run"]["form"], r["X"]) == ({"active": 2_890_179_952, "total": 11_446_560_112}, 4, "factor", "sft_t3_q36moe72_v96a_k4_x3")
    world.look()
    assert world.final() == 0 and world.rec("final")["bars"]["DEV"]["P"] == 2_890_179_952


def test_margins_and_times_are_the_addendums():
    t = " ".join(g.rules_text(g.RULES_COMMIT).split())
    for words in ("1.0", "2.0", "3.0", "0.0157", "0.997", "0.73 base points at K = 4", "2,890,179,952", "K = 4 with the factor", "1,232", "firat_lumbar_mri_stenosis_grade", "garden_femoral_neck_ct", "14,204"):
        assert words in t, words
    assert (g.BAR_MSV_ID, g.BAR_MSV_NEW, g.BAR_PROXY, g.BAR_COUNTING, g.BAR_U_BASE) == (F(-1, 100), F(-2, 100), F(-1, 100), F(-3, 100), F(-73, 10000))
    assert (str(g.S_NC_MARGIN), g.MAX_CUT, g.MAX_MALFORMED, mg.MOE_CAP_ACTIVE, mg.MOE_CAP_TOTAL) == ("0.0157", 2, 5, 4_000_000_000, 12_000_000_000)
    assert [x.isoformat()[:16] for x in (g.START_FIRST, g.START_BY, g.TRAINED_BY, g.EXPORT_BY, g.LOOK_BY, g.UPLOAD_BY)] == [
        "2026-12-23T20:00", "2026-12-24T20:00", "2026-12-25T12:00", "2026-12-26T00:00", "2026-12-26T12:00", "2026-12-27T12:00"]


def test_the_new_datasets_are_reported_and_never_decide(world, monkeypatch):
    assert world.prelook() == 0 and "no predictions" in world.rec("prelook")["new_datasets_reported"]["error"]
    real = v.items
    monkeypatch.setattr(v, "items", lambda s: ([{"id": f"i{j:04d}", "dataset_id": f"d{j % 2}"} for j in range(100)], []) if s == g.EXT7 else real(s))
    monkeypatch.setattr(v, "side_from_preds", lambda root, run, s, c: side(run, s, 10 if run != X2 else 50) | {"n1": 100})
    put(g.ROOT / X2 / f"official_{g.EXT7}/preds.jsonl", "")
    r = g.ext7_report(type("S", (), {"G": None})(), world.run)
    assert float(r["pass1"]) == 0.1 and float(r["pass1_minus_X2"]["diff"]) == -0.4 and set(r["per_dataset"]) == {"d0", "d1"}


# --- one look for both ----------------------------------------------------------------------------------------------------------
def test_u_may_take_the_look_after_x3_misses_a_bar(world):
    world.set_side("msv_id", k1=48)
    assert world.prelook() == 10
    assert world.prelook("U") == 0, world.refused("U")
    assert world.cmd("verify", cand="U") == 0
    world.look(agg(U), cand="U")
    assert world.final("U") == 0, world.refused("U")
    r = world.rec("final", "U")
    assert (r["status"], r["X"], r["bars"]["DEV"]["P"]) == ("PASSED", U, 2_890_179_952) and "U replaces X2" in r["why"]
    assert world.cmd("verify") == 2 and world.final() == 2                                                   # X3 stays out


def test_u_is_refused_while_x3_is_open_authorized_or_has_looked(world):
    assert world.prelook("U") == 2 and "X3 is not decided yet" in world.refused("U")
    assert world.prelook() == 0
    assert world.cmd("decide", "--phase", "prelook", cand="U") == 2 and "authorized for X3" in world.refused("U")
    world.look(agg(world.run, base="0.3000"))
    assert world.cmd("decide", "--phase", "prelook", cand="U") == 2 and "authorized for X3" in world.refused("U")
    assert world.final() == 10                                                                                 # X3 lost at the look
    assert world.cmd("decide", "--phase", "prelook", cand="U") == 2 and "X3 took the one dev look (NOT_PASSED)" in world.refused("U")
    assert world.rec("prelook", "U") is None


def test_u_is_refused_after_a_broken_look_of_x3(world):
    """X3's look began, broke, and its time ran out: ABANDONED, but the look is spent."""
    assert world.prelook() == 0
    with open(world.w / "logs/dev_access.log", "a") as f:
        f.write(f"2026-12-26T10:00:00\t{g.JOB_CALLER}\tMOE-DEV-LOOK-START cand=X3 run={world.run} prelook_sha256=x\n")
    world.t = T("2026-12-27T12:01")
    assert world.final() == 10 and world.rec("final")["status"] == "ABANDONED" and world.rec("final")["look_taken"] is True
    world.t = T("2026-12-26T11:00")
    assert world.prelook("U") == 2 and "X3 took the one dev look" in world.refused("U")


@pytest.mark.parametrize("who", ["u", "another K", "a line of the job"])
def test_any_trace_of_a_look_of_either_refuses_both(world, who):
    if who == "a line of the job":
        with open(world.w / "logs/dev_access.log", "a") as f:
            f.write(f"2026-12-26T08:00:00\t{g.JOB_CALLER}\tMOE-DEV-LOOK-START cand=U run=other prelook_sha256=x\n")
    else:
        put(world.w / "logs/dev_scores" / f"{U if who == 'u' else g.x3_run(5)}{v.DEV_TAG}.json", "{}")
    assert world.prelook() == 2 and "one look for both and never a second" in world.refused() and world.rec("prelook") is None


@pytest.mark.parametrize("d1,d2,ok", [(-73, -73, True), (-74, -73, False), (-73, -74, False), (-91, 0, True), (-92, 0, False), (-92, 3, True), (-35, -35, True),
                                      (0, -100, True), (-100, 35, True), (-100, 34, False)])
def test_us_extra_bar(d1, d2, ok):
    """0.8 x Pass 1 + 0.2 x Pass 2 in hundredths of a point, exactly: -0.73 points pass."""
    assert g.bar_u_base({"pass1": {"diff": F(d1, 10000)}, "pass2": {"diff": F(d2, 10000)}})["passed"] is ok


@pytest.mark.parametrize("k1,k2,bad", [(49, 52, []), (49, 51, []), (49, 50, ["U_BASE"]), (49, 49, ["U_BASE"])])
def test_u_is_dropped_by_its_extra_bar_alone(world, k1, k2, bad):
    """-1.0 on Pass 1 is inside bar 1; the base is then -0.4, -0.6, -0.8 and -1.0 points."""
    world.set_side("msv_id", k1=48)
    assert world.prelook() == 10
    world.set_side("msv_id", cand="U", k1=k1, k2=k2)
    assert world.prelook("U") == (10 if bad else 0) and failed(world, "U") == bad and world.rec("prelook", "U")["status"] == ("NOT_PASSED" if bad else "LOOK_AUTHORIZED")


def test_x3_has_no_such_bar(world):
    world.set_side("msv_id", k1=49, k2=49)
    assert world.prelook() == 0 and "U_BASE" not in world.rec("prelook")["bars"]


def replace(f, data):
    """The file anew: the other name of a hard link keeps its content."""
    f.unlink()
    put(f, data)


UFAULTS = {"other k": lambda d: put(d / "config.json", (d / "config.json").read_text().replace('"num_experts_per_tok": 4', '"num_experts_per_tok": 6')),
           "another setting": lambda d: put(d / "config.json", (d / "config.json").read_text().replace('"num_experts": 72', '"num_experts": 72, "x": 1')),
           "another file": lambda d: replace(d / "LICENSE", "other"), "one more file": lambda d: put(d / "more.json", "{}"), "a file gone": lambda d: (d / "LICENSE").unlink(),
           "other weights": lambda d: replace(d / W0, "x")}


@pytest.mark.parametrize("fn", UFAULTS.values(), ids=UFAULTS)
def test_u_is_the_start_model_and_nothing_else(world, fn):
    d = world.w / "ckpt" / U / "export"
    fn(d)
    begins(world, "its digest is", "U")
    world.commit(U_EXPORT_DIGEST=g.digest_of(g.file_hashes(d)))
    begins(world, "is not X3's start model as it is", "U")


def test_u_cannot_be_x2s_own_weights(world):
    """X2 with 4 experts and no factor is not U."""
    d = world.w / "ckpt" / U / "export"
    (d / W0).unlink(), os.link(world.xe / W0, d / W0)
    world.commit(U_EXPORT_DIGEST=g.digest_of(g.file_hashes(d)))
    begins(world, f"is not X3's start model as it is: ['{W0}']", "U")


def test_us_record_says_what_it_is(world):
    assert world.cmd("begin", cand="U") == 0, world.refused("U")
    r = world.rec("scoring", "U")["run"]
    assert (r["run"], r["k"], r["form"], r["census"]["active"]) == ("u_t3_q36moe72_x2_k4s", 4, "factor", 3_383_170_416)
    assert r["what"].startswith("X3's start model as it is, nothing trained") and r["start"]["files"] == g.file_hashes(world.start) and r["start"]["factors"] == [0.9] * 40


def test_us_start_folder_is_checked_like_x3s_and_read_once(world, monkeypatch):
    good = world.start / "LICENSE"
    put(good, "y")                                                               # also U's: a hard link
    world.commit(U_EXPORT_DIGEST=g.digest_of(g.file_hashes(world.w / "ckpt" / U / "export")))
    begins(world, "not X2's", "U")
    put(good, "text")
    world.commit(U_EXPORT_DIGEST=g.digest_of(g.file_hashes(world.w / "ckpt" / U / "export")))
    assert world.cmd("begin", cand="U") == 0, world.refused("U")
    monkeypatch.setattr(g, "start_check", lambda: pytest.fail("read again"))
    assert world.cmd("check-pins", "--for", "decide", cand="U") == 0


def test_make_u_links_and_never_overwrites(world, capsys):
    d = world.w / "ckpt" / U / "export"
    assert sorted(f.name for f in d.iterdir()) == sorted(f.name for f in world.start.iterdir()) and g.file_hashes(d) == g.file_hashes(world.start)
    assert (d / W0).stat().st_ino == (world.start / W0).stat().st_ino and (d / "config.json").stat().st_ino != (world.start / "config.json").stat().st_ino
    assert g.main(["make-u"]) == 2 and "exists" in capsys.readouterr().err


# --- dropped and abandoned by the clock -------------------------------------------------------------------------------------------
def no_run(world):
    world.RUN.rename(world.w / "away")
    world.commit(**{k: "TO_FILL" for k in world.pins if k.startswith("X3_")})


@pytest.mark.parametrize("how", ["not launched", "launched late", "steps late", "steps missing"])
def test_x3_is_dropped_by_rule_and_u_may_then_look(world, how):
    if how == "not launched":
        no_run(world)
    elif how == "launched late":
        (world.RUN / V[0]).rename(world.RUN / "v0-20261224-201501")
    elif how == "steps late":
        world.state(at="2026-12-25T12:00:01")
    else:
        world.state(lambda s: {**s, "global_step": 10255})
    assert world.cmd("decide", "--phase", "prelook") == 10, world.refused()
    r = world.rec("prelook")
    assert r["status"] == "DROPPED" and {"not launched": "not launched by", "launched late": "not launched by"}.get(how, "not all 10256 steps by") in r["why"]
    assert world.final() == 2 and world.prelook("U") == 0, world.refused("U")


def test_x3_is_not_dropped_before_its_time(world):
    no_run(world)
    for at in ("2026-12-24T20:15:00", "2026-12-24T19:00:00"):
        world.t = T(at)
        assert world.cmd("decide", "--phase", "prelook") == 2 and world.rec("prelook") is None                      # still open


@pytest.mark.parametrize("how", ["late export", "no look in time"])
def test_x3_is_abandoned_without_a_look(world, how):
    if how == "late export":
        os.utime(world.RUN / "export_verify.json", (T("2026-12-26T00:00:01").timestamp(),) * 2)
    else:
        world.t = T("2026-12-26T12:01")
    assert world.cmd("decide", "--phase", "prelook") == 10 and world.rec("prelook")["status"] == "ABANDONED" and world.final() == 2
    if how == "late export":
        assert world.prelook("U") == 0, world.refused("U")
    else:
        assert world.cmd("decide", "--phase", "prelook", cand="U") == 10 and world.rec("prelook", "U")["status"] == "ABANDONED"


def test_an_authorized_look_that_never_began_is_abandoned_without_a_number(world):
    assert world.prelook() == 0
    world.t = T("2026-12-26T12:01")
    assert world.final() == 10
    r = world.rec("final")
    assert (r["status"], r["look_taken"]) == ("ABANDONED", False) and "dev" not in r and "bars" not in r


def test_a_look_after_noon_refuses_and_a_late_final_abandons(world):
    assert world.prelook() == 0
    world.look(at="2026-12-26T12:00:01")
    assert world.final() == 2 and "not written during the logged look" in world.refused()
    world.t = T("2026-12-27T12:01")
    assert world.final() == 10 and world.rec("final")["status"] == "ABANDONED" and "dev" not in world.rec("final")


# --- the approval ----------------------------------------------------------------------------------------------------------------
APPROVAL_FAULTS = {
    "no line": ("- **Open.** Asked.", "not recorded"), "two lines": ("- X3-GATE: " + json.dumps(APPROVED) + "\n- X3-GATE: " + json.dumps(APPROVED), "exactly one line"),
    "no words": ({**APPROVED, "words": " "}, "needs exactly approved"), "another key": ({**APPROVED, "by": "x"}, "needs exactly approved"),
    "unknown item": ({**APPROVED, "approved": ["X3-1", "X3-9"]}, "needs exactly approved"), "no zone": ({**APPROVED, "at": "2026-12-23T11:38:10"}, "needs exactly approved"),
    "not json": ("- X3-GATE: yes", "needs exactly approved"), "before the last change of the rules": ({**APPROVED, "at": "2026-12-23T10:22:15+01:00"}, "not between the proposal"),
    "after its commit": ({**APPROVED, "at": "2026-12-23T11:45:01+01:00"}, "not between the proposal")}


@pytest.mark.parametrize("line,why", APPROVAL_FAULTS.values(), ids=APPROVAL_FAULTS)
@pytest.mark.parametrize("cand", g.CANDS)
def test_nothing_runs_without_the_users_approval(world, line, why, cand):
    world.approval = line if isinstance(line, str) else "- X3-GATE: " + json.dumps(line)
    begins(world, why, cand)
    assert world.cmd("decide", "--phase", "prelook", cand=cand) == 2 and world.rec("prelook", cand) is None


def test_the_approval_must_be_pinned_unchanged_and_cover_the_candidate(world):
    world.commit(APPROVAL_COMMIT="TO_FILL")
    begins(world, "APPROVAL_COMMIT is TO_FILL")
    world.commit(APPROVAL_COMMIT=APPROVAL_COMMIT)
    world.main_approval = "- X3-GATE: " + json.dumps({**APPROVED, "words": "no"})
    begins(world, "the approval changed")
    world.main_approval = None
    world.approval = "- X3-GATE: " + json.dumps({**APPROVED, "approved": ["X3-1", "X3-4"]})
    begins(world, "does not cover X3-2, X3-3")
    begins(world, "does not cover X3-2", "U")
    world.approval = "- X3-GATE: " + json.dumps({**APPROVED, "approved": ["X3-1", "X3-2", "X3-4"]})
    begins(world, "does not cover X3-3")
    assert world.cmd("begin", cand="U") == 0, world.refused("U")
    world.approval = "- X3-GATE: " + json.dumps({**APPROVED, "approved": ["X3-2", "X3-3", "X3-4"]})
    assert world.cmd("verify", cand="U") == 2 and world.cmd("check-pins", "--for", "score", cand="U") == 2


def test_an_approval_after_the_launch_refuses(world):
    world.times[APPROVAL_COMMIT] = "2026-12-23T19:00:01+01:00"
    begins(world, "the approval was committed at")


def test_the_real_rules_approval_and_recipe():
    """The committed document itself: the approved text is that of e836d6e, unchanged on registry-v1; its two lines are accepted."""
    c = "7076587708e6027029e77e0aeb957545d3095fd7"
    pins, bad = v.parse_pins((HERE / "PINS.txt").read_text())
    assert not bad and [pins[k] for k in ("RULES_COMMIT", "APPROVAL_COMMIT", "X3_RECIPE_COMMIT")] == [c, c, "09cc1cf5ac3ddd173cce12745f10a9e6ecf6e9a3"] and g.RULES_COMMIT == c
    t = g.rules_text(c)
    assert t in g.doc_at(c) and t.startswith("**What changes") and "## X3-4." in t and "## X3-5" not in t and t == g.rules_text("e836d6e") == g.rules_text(g.MAIN_REF)
    assert pins["RULES_TEXT_SHA256"] == v.sha256_text(t) and t != g.rules_text("2a52fe1")
    for cand in g.CANDS:
        assert g.approval(c, g.NEED_ITEMS[cand])["words"] == "yes to both, upload the improved MoE model and train tonight"
    r = pins["X3_RECIPE_COMMIT"]
    assert g.recipe(r, g.K, g.FORM) == g.recipe_line(g.K, g.FORM) == g.recipe(g.MAIN_REF, g.K, g.FORM) and t == g.rules_text(r)
    with pytest.raises(g.Refused, match="form factor: gpus$"):                                   # the first version differs in the GPUs and in nothing else
        g.recipe(c, g.K, g.FORM)
    with pytest.raises(g.Refused, match="not recorded"):
        g.approval_line("e836d6e")


def test_the_approval_template_has_the_accepted_form(capsys, monkeypatch):
    assert g.main(["approval-line"]) == 0
    line = capsys.readouterr().out.strip().replace("<ISO time with zone, e.g. 2026-12-23T11:38:10+01:00>", "2026-12-23T11:38:10+01:00")
    monkeypatch.setattr(g, "doc_at", lambda rev: f"# x\n\n## Approval\n\n- **Open.**\n{line}\n")
    assert g.approval_line("x" * 40)["approved"] == list(g.ITEMS)


# --- the decision's guards ---------------------------------------------------------------------------------------------------------
def test_no_dev_number_is_printed_and_records_are_read_only(world, capsys):
    assert world.prelook() == 0
    world.look(agg(world.run, base="0.4711"))
    assert world.final() == 0 and world.cmd("status") == 0
    out = "".join(capsys.readouterr())
    assert "PASSED" in out and not re.search(r"0\.4[0-9]{2}|S_X", out)
    d = world.w / "eval_x3/gate/X3"
    assert sorted(f.name for f in d.iterdir()) == ["final.json", "final.txt", "prelook.json", "prelook.txt", "scoring.json"]
    assert all(oct(f.stat().st_mode)[-3:] == "400" for f in d.iterdir())
    r = world.rec("final")
    assert r["approval"]["words"] == "yes, do X3" and r["rules"]["commit"] == g.RULES_COMMIT and json.loads(world.recipe[11:])["k"] == 4


def test_decided_once_and_never_a_second_look(world):
    assert world.final() == 2 and "no authorized look" in world.refused()
    assert world.prelook() == 0
    assert world.cmd("decide", "--phase", "prelook") == 2 and "decided once" in world.refused()
    assert world.final() == 2 and "no dev aggregate" in world.refused()
    assert world.cmd("verify") == 0
    world.look()
    assert world.cmd("verify") == 2 and "never a second" in world.refused()
    log = world.w / "logs/dev_access.log"
    first = log.read_text()
    log.write_text(first + first.splitlines()[-2] + "\n")                                            # a second START line
    assert world.final() == 2 and "2 START" in world.refused() and world.rec("final") is None
    log.write_text(first + first.splitlines()[-1].replace("MOE-DEV-LOOK-END", "MOE-DEV-OTHER") + "\n")       # any other line of the job
    assert world.final() == 2 and world.rec("final") is None
    log.write_text(first)
    assert world.final() == 0 and world.final() == 2 and "decided once" in world.refused()
    assert world.cmd("verify") == 2


@pytest.mark.parametrize("how", ["rc", "aggregate", "before", "x2's"])
def test_a_look_that_is_not_the_authorized_one_refuses(world, how):
    assert world.prelook() == 0
    world.look(rc=1 if how == "rc" else 0, at="2026-12-26T08:00:00" if how == "before" else "2026-12-26T10:00:00")
    if how == "aggregate":
        put(world.w / "logs/dev_scores" / f"{world.run}{v.DEV_TAG}.json", agg(world.run, base="0.5000"))
    if how == "x2's":
        put(world.x_agg, agg(X2, base="0.3000"))                                                       # not the pinned aggregate
    assert world.final() == 2 and world.rec("final") is None


def access(world, at, caller="someone", what=None):
    with open(world.w / "logs/dev_access.log", "a") as f:
        f.write(f"{at}\t{caller}\t{what or f'dev_score infer run={world.run}'}\n")


@pytest.mark.parametrize("at,caller,who,ok", [
    ("2026-12-26T10:00:00", g.DEV_SCORER, None, True), ("2026-12-26T10:01:00", g.DEV_SCORER, None, True), ("2026-12-26T09:59:59", g.DEV_SCORER, None, False),
    ("2026-12-26T10:01:01", g.DEV_SCORER, None, False), ("2026-12-26T10:00:30", "someone", None, False), ("no time", g.DEV_SCORER, None, False),
    ("2026-12-26T10:00:30", g.DEV_SCORER, U, False)])
def test_every_access_must_be_the_looks_own(world, at, caller, who, ok):
    assert world.prelook() == 0
    world.look()                                                                                        # 10:00:00 to 10:01:00
    access(world, "2026-12-26T10:03:00", g.DEV_SCORER, f"/q/runs/other_{world.run}@cf3445ebef35/meta.json")      # another run's
    access(world, at, caller, f"/q/runs/{who or world.run}@cf3445ebef35/meta.json")
    assert world.final() == (0 if ok else 2), world.refused()
    assert ok or ("outside the one look" in world.refused() and world.rec("final") is None)


def test_x2s_aggregate_and_the_organizers_answers_are_checked_before_the_look(world, monkeypatch):
    good = world.x_agg.read_text()
    put(world.x_agg, good + " ")
    assert world.prelook() == 2 and "not the aggregate X2's final record pins" in world.refused()
    put(world.x_agg, good)
    f = g.FIXED_FILES["X2_FINAL_RECORD"]
    old = f.read_text()
    put(f, old.replace('"c": {"X2": 0}', '"c": {"X2": 1}')), world.commit(X2_FINAL_RECORD=f"{sha(f)}  {f}")
    monkeypatch.setattr(g, "check_pins", lambda *a: (world.pins, []))
    assert world.cmd("decide", "--phase", "prelook") == 2 and "does not reproduce" in world.refused() and world.rec("prelook") is None
    put(f, old), world.repin("X2_FINAL_RECORD", f)
    monkeypatch.setattr(mg, "designation", lambda *a: "OUT")
    assert world.cmd("decide", "--phase", "prelook") == 2 and "no longer allow" in world.refused() and world.rec("prelook") is None


def test_x2s_side_must_be_its_record_and_new_pairs_must_not_touch_it(world):
    assert world.cmd("begin") == 0
    dec = lambda: world.cmd("decide", "--phase", "prelook")  # noqa: E731
    put(world.w / "xj/verdicts.jsonl", '{"id": "1", "verdict": 0}\n')
    assert dec() == 2 and "judge pair" in world.refused()
    put(world.w / "xj/verdicts.jsonl", '{"id": "1", "verdict": 1}\n')
    s = world.sides[X2, "msv_id"]
    good = s["files"]
    s["files"] = {"x": "0" * 64}
    assert dec() == 2 and "not those of its record" in world.refused()
    s["files"], s["truncated"] = good, 1
    assert dec() == 2 and "cut-off" in world.refused()
    s["truncated"] = 0
    q, a = world.w / "eval_x3/judge/S_1/pending.jsonl", world.w / "eval_x3/judge/S_1/verdicts.jsonl"
    put(q, '{"id": "9", "prompt": "p"}\n'), put(a, '{"id": "9", "verdict": 0}\n')                                # X2's prompt, the other verdict
    assert dec() == 2 and "touches X2's side" in world.refused()
    put(q, '{"id": "9", "prompt": "new"}\n')
    assert g.all_pairs() == [(world.w / "xj/pending.jsonl", world.w / "xj/verdicts.jsonl"), (q, a)] and mg.all_pairs is g.all_pairs
    assert dec() == 0


def test_weights_or_a_package_that_changed_refuse(world):
    weights(world.pkg["X3"] / W0, 248_320, K)                                                        # not trimmed: other counts
    assert world.prelook() == 2 and "pre-registered package" in world.refused()
    weights(world.pkg["X3"] / W0, 127_961, 6)                                                           # another K than the export
    assert world.cmd("decide", "--phase", "prelook") == 2 and "pre-registered package" in world.refused()
    weights(world.pkg["X3"] / W0, 127_961, K)
    put(world.w / "eval_x3" / world.run / "package.txt", "/elsewhere\n")
    assert world.cmd("decide", "--phase", "prelook") == 2 and "pinned package" in world.refused()
    put(world.w / "eval_x3" / world.run / "package.txt", f"{world.pkg['X3']}\n")
    assert world.cmd("decide", "--phase", "prelook") == 0
    weights(world.RUN / "export" / W0, 248_320, K, tag="y")
    assert world.cmd("verify") == 2 and "wrong export" in world.refused()
    world.look()
    assert world.final() == 2 and world.rec("final") is None


def test_predictions_older_than_the_export_refuse(world):
    f = next(iter(world.sides[world.run, "msv_id"]["files"]))
    os.utime(f, (T("2026-12-25T12:00").timestamp(),) * 2)
    assert world.prelook() == 2 and "older than the export" in world.refused()


def test_a_crash_while_recording_leaves_no_decision(world, monkeypatch):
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


# --- pins and rules ------------------------------------------------------------------------------------------------------------------
def test_changed_pins_refuse(world):
    (world.w / "PINS.txt").write_text((world.w / "PINS.txt").read_text() + "\n# local edit\n")
    assert world.cmd("check-pins", "--for", "decide") == 2                                              # not the committed file
    world.commit()
    assert world.prelook() == 0 and world.cmd("verify") == 0
    world.commit(INDEPENDENT_CHECK=world.pins["INDEPENDENT_CHECK"] + " again")                            # committed, but after the records
    assert world.cmd("verify") == 2 and "a filled pin never changes" in world.refused()
    world.commit(INDEPENDENT_CHECK=world.pins["INDEPENDENT_CHECK"].removesuffix(" again"))
    f = world.chain / "x3.env"
    old = f.read_text()
    f.write_text(old + " ")
    assert world.cmd("verify") == 2 and "X3_CHAIN_ENV" in world.refused()
    put(f, old, T("2026-12-23T12:00"))
    world.look()
    assert world.final() == 0


@pytest.mark.parametrize("key,val", [("X2_RUN", "TO_FILL"), ("U_RUN", "x"), ("X3_EXPORT_DIGEST", "abc"), ("X3_TRAIN_LOG", "TO_FILL"), ("X3_RECIPE_COMMIT", "e5"),
                                     ("GATE_SHA256", "0" * 64), ("LOOK_BY", "2026-12-27T00:00:00+01:00"), ("RULES_TEXT_SHA256", "0" * 64), ("SURPRISE", "x"),
                                     ("K_CHOSEN", f"{'0' * 64}  /elsewhere/K_CHOSEN"), ("K_CHOSEN", "TO_FILL")])
def test_bad_pins_refuse(world, key, val):
    world.commit(**{key: val})
    assert world.cmd("check-pins", "--for", "decide") == 2 and world.cmd("begin") == 2 and world.rec("scoring") is None


def test_us_stage_does_not_need_x3s_pins(world):
    world.commit(**{k: "TO_FILL" for k in world.pins if k.startswith("X3_")})
    assert world.cmd("begin", cand="U") == 0, world.refused("U")
    world.commit(K_CHOSEN="TO_FILL")
    assert world.cmd("check-pins", "--for", "score", cand="U") == 2


def test_the_independent_check_must_name_this_gate_and_job(world):
    good = world.pins["INDEPENDENT_CHECK"]
    for k in ("GATE_SHA256", "SCORE_JOB_SHA256"):
        world.commit(INDEPENDENT_CHECK=good.replace(world.pins[k], "0" * 64))
        begins(world, "the check was of other code")


def test_a_changed_rule_refuses(world, monkeypatch):
    real = mg.git_show
    monkeypatch.setattr(mg, "git_show", lambda rev, rel: real(rev, rel).replace(b"0.0157", b"0.0300") if (rev, rel) == (g.MAIN_REF, g.RULES_DOC) else real(rev, rel))
    assert world.cmd("check-pins") == 2
    for a, b in ((b"\n## X3-4.", b"\n\n## X3-4."), (b"One automatic resume", b"One  automatic resume")):                # byte for byte: blanks too
        monkeypatch.setattr(mg, "git_show", lambda rev, rel: real(rev, rel).replace(a, b) if (rev, rel) == (g.MAIN_REF, g.RULES_DOC) else real(rev, rel))
        assert world.cmd("check-pins") == 2
    monkeypatch.setattr(mg, "git_show", real)                                                      # what follows X3-4 is not the rule text
    world.main_recipe = "another line"
    assert world.cmd("check-pins") == 0 and g.rules_text(g.MAIN_REF) == g.rules_text(g.RULES_COMMIT)


# --- X3 is the committed recipe's average and nothing else (reading 10) -----------------------------------------------------------------
RECIPE_FAULTS = {"no seed": dict(seed="DROP"), "extra key": dict(note="x"), "text for a number": dict(steps="10256"), "other run": dict(run="x"), "other start": dict(start_model="/x"),
                 "other k": dict(k=5), "other form": dict(form="plain"), "a teacher": dict(teacher="/x"), "other data": dict(data="/x"), "other data hash": dict(data_sha256="0" * 64),
                 "other rate": dict(learning_rate=2e-5), "cosine": dict(lr_scheduler="cosine"), "other floor": dict(lr_scheduler_kwargs={**g.SCHEDULER_KW, "min_lr_ratio": 0}),
                 "other warm-up": dict(warmup_ratio=0.05), "other seed": dict(seed=43), "other data seed": dict(data_seed=43), "other GPUs": dict(gpus="0,1,2,7"),
                 "other saves": dict(save_steps=1000), "four snapshots": dict(snapshots=[6410, 7692, 8974, 10256]), "with the start": dict(average="with the start model"),
                 "no teacher field": dict(teacher="DROP")}


@pytest.mark.parametrize("kw", RECIPE_FAULTS.values(), ids=RECIPE_FAULTS)
def test_another_committed_recipe_refuses(world, kw):
    r = {**json.loads(g.recipe_line(4, "factor").removeprefix("X3-RECIPE:")), **kw}
    line = "X3-RECIPE: " + json.dumps({k: x for k, x in r.items() if x != "DROP"})
    world.recipe = line
    begins(world, f"is not the one this gate accepts for K = 4, form factor: {next(iter(kw))}")
    world.recipe, world.main_recipe = g.recipe_line(4, "factor"), line
    begins(world, "at registry-v1: the recipe is not the one")


def test_no_recipe_or_two_or_one_of_after_the_launch_refuses(world, monkeypatch):
    good = world.recipe
    for bad, why in (("", "holds 0 lines"), (f"{good}\n{good}", "holds 2 lines"), ("X3-RECIPE: yes", "not JSON")):
        world.recipe = bad
        begins(world, why)
    world.recipe = f"- `{good}`"                                                                                 # as a list item in code marks
    world.times[RECIPE_COMMIT] = "2026-12-23T19:00:01+01:00"
    begins(world, "the recipe was committed at")
    world.times[RECIPE_COMMIT] = "2026-12-23T11:50:00+01:00"
    assert world.cmd("begin") == 0, world.refused()
    real = mg.git
    monkeypatch.setattr(mg, "git", lambda *a, **k: (1, "") if a[0] == "merge-base" else real(*a, **k))
    assert world.cmd("check-pins", "--for", "score") == 2


def test_the_recipe_is_the_tasks_contract():
    """The machine-readable line that the chain and this gate were given, for a K and a form."""
    line = ('X3-RECIPE: {"run": "sft_t3_q36moe72_v96a_k<K>_x3", "start_model": "/home/prachh/work/mmbu/ckpt/x3_start_k<K>", "k": <K>, "form": "plain", "teacher": null, '
            '"data": "/home/prachh/work/mmbu/sft/v96a/full.jsonl", "data_sha256": "7f1cf26e417b09760a20fa0b322ace4f789d43a2da992f796d6ac3edb3fa4473", "steps": 10256, '
            '"gpus": "3,4,5,6", "learning_rate": 1e-05, "lr_scheduler": "warmup_stable_decay", "lr_scheduler_kwargs": {"num_stable_steps": 0, "num_decay_steps": 4820, '
            '"min_lr_ratio": 0.5}, "warmup_ratio": 0.03, "seed": 44, "data_seed": 44, "save_steps": 1282, "snapshots": [5128, 6410, 7692, 8974, 10256], '
            '"average": "uniform, of the five snapshots: weight 1/5 each; the start model is not in it"}')
    for k in g.KS:
        assert g.recipe_line(k, "plain") == line.replace("<K>", str(k))


B = "\nRULE_OUTPUT_SHA256=" + "b" * 64


@pytest.mark.parametrize("text,ok", [("K=4\nFORM=factor" + B, True), ("K=4\nFORM=plain" + B, False), ("K=5\nFORM=factor" + B, False), ("K=6\nFORM=plain" + B, False),
                                     ("K=4\nFORM=factor", False), ("K=none\nFORM=none" + B, False), ("K=4\nFORM=factor" + B + "\nK=4", False)])
def test_k_chosen_must_be_the_approved_result(tmp_path, text, ok):
    f = put(tmp_path / "K", text + "\n")
    if ok:
        assert g.k_chosen(f) == {"k": 4, "form": "factor", "rule_output_sha256": "b" * 64}
    else:
        with pytest.raises(g.Refused, match="the approved text fixes this K and form"):
            g.k_chosen(f)


def test_the_real_k_chosen_is_the_rules_output():
    if not g.K_CHOSEN.is_file():
        pytest.skip("not on this machine")
    out = g.DESIGN / "rule_output.txt"
    assert g.k_chosen(g.K_CHOSEN)["rule_output_sha256"] == sha(out) and out.read_text().rstrip().endswith("RULE: K=4, form factor")


@pytest.mark.parametrize("cand", g.CANDS)
def test_another_k_or_form_in_k_chosen_refuses(world, cand):
    good = g.K_CHOSEN.read_text()
    for a, b in (("K=4", "K=5"), ("factor", "plain")):
        world.repin("K_CHOSEN", put(g.K_CHOSEN, good.replace(a, b), T("2026-12-23T10:40")))
        begins(world, "the approved text fixes this K and form", cand)
    if cand == "X3":
        world.repin("K_CHOSEN", put(g.K_CHOSEN, good, T("2026-12-23T19:00:01")))
        begins(world, "after the launch")


# --- the start folder
def bf16(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")


def st(path, tensors):
    h, blob = {}, b""
    for n, x in tensors.items():
        h[n] = {"dtype": "BF16", "shape": list(x.shape), "data_offsets": [len(blob), len(blob) + 2 * x.size]}
        blob += x.tobytes()
    j = json.dumps(h).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(j)) + j + blob)


@pytest.mark.parametrize("layout", ["per expert", "fused"])
def test_the_factor_is_checked_in_every_tensor(tmp_path, layout):
    rng, al = np.random.default_rng(0), [0.9 + i / 1000 for i in range(40)]
    P = "model.language_model.layers."
    a = {f"{P}{i}.mlp.shared_expert.down_proj.weight": bf16(rng.normal(size=8)) for i in range(40)}
    for i in range(40):
        if layout == "fused":
            a[f"{P}{i}.mlp.experts.down_proj"] = bf16(rng.normal(size=(72, 8)))
        else:
            a |= {f"{P}{i}.mlp.experts.{e}.down_proj.weight": bf16(rng.normal(size=8)) for e in range(72)}
    up = lambda x: (x.astype(np.uint32) << 16).view(np.float32)  # noqa: E731
    b = {n: bf16(up(x) * np.float32(al[int(n.split(".")[3])])) if ".experts." in n else x for n, x in a.items()}
    st(tmp_path / "a/m.safetensors", a)

    def check(t):
        st(tmp_path / "b/m.safetensors", t)
        return g.scaled_problem(mg.tensors(tmp_path / "a"), mg.tensors(tmp_path / "b"), al)
    assert check(b) is None
    one = next(n for n in b if ".experts." in n)
    x = b[one].copy()
    x.flat[3] += 2                                                                                            # two BF16 steps in one value
    assert "is not X2's times 0.9" in check({**b, one: x})
    shared = f"{P}7.mlp.shared_expert.down_proj.weight"
    assert "shared_expert" in check({**b, shared: bf16(up(a[shared]) * np.float32(0.9))}) and "is not X2's times" in check(a)
    assert "names differ" in check({n: x for n, x in b.items() if n != one})


START_FAULTS = {"k": (lambda w: weights(w.start / W0, 248_320, 5), "num_experts_per_tok 5, not 4"), "weights": (lambda w: weights(w.start / W0, 248_320, K, more=["x"]), "tensor names differ"),
                "a setting": (lambda w: put(w.start / "config.json", {"text_config": {"num_experts": 72, "num_experts_per_tok": K, "x": 1}}), "in more than num_experts_per_tok"),
                "a file": (lambda w: put(w.start / "LICENSE", "y"), "not X2's"), "more code": (lambda w: put(w.start / "x.py", "y"), "not X2's"),
                "x2 changed": (lambda w: put(w.xe / "LICENSE", "y"), "is not X2's export"),
                # every tensor is right, but the folder's own verification is not of it
                "not verified": (lambda w: w.start_verify(ok=False), "as it is: ok"), "a problem": (lambda w: w.start_verify(problems=["x"]), "as it is: problems"),
                "verified at another k": (lambda w: w.start_verify(k=5), "as it is: k"), "verified plain": (lambda w: w.start_verify(form="plain"), "as it is: form"),
                "other factors": (lambda w: w.start_verify(factors=[0.8] * 40), "as it is: factors"), "verified elsewhere": (lambda w: w.start_verify(export_final="/x"), "as it is: export_final"),
                "not from x2": (lambda w: w.start_verify(x2="/x"), "as it is: x2"), "fewer scaled": (lambda w: w.start_verify(against_x2={"problems": [], "scaled": 2879}), "as it is: against_x2"),
                "changed since": (lambda w: weights(w.start / W0, 248_320, K, tag="y"), "as it is: the files' sha256")}


@pytest.mark.parametrize("cand", g.CANDS)
@pytest.mark.parametrize("fn,why", START_FAULTS.values(), ids=START_FAULTS)
def test_the_start_folder_is_x2_with_this_k_and_the_factors(world, fn, why, cand):
    fn(world)
    world.commit(U_EXPORT_DIGEST=g.digest_of(g.file_hashes(world.w / "ckpt" / U / "export")))       # hard links: U's files change with the start's
    begins(world, why, cand)


# --- the chain, the command, the arguments
CHAIN_FAULTS = {
    "a second value": ("x3.env", lambda t: t + "LR=2e-5\n", "a second one"), "shell code": ("x3.env", lambda t: t + "X=$(date)\n", "plain KEY=value"),
    "other data": ("x3.env", lambda t: re.sub("(?m)^DATA=.*", "DATA=/x", t), "DATA=/x"), "other GPUs": ("x3.env", lambda t: t.replace("GPUS=3,4,5,6", "GPUS=0,1,2,7"), "GPUS=0,1,2,7, not 3,4,5,6"),
    "other k": ("x3.env", lambda t: t.replace("K=4", "K=5"), "K=5"), "other form": ("x3.env", lambda t: t.replace("FORM=factor", "FORM=plain"), "FORM="),
    "other rate": ("x3.env", lambda t: t.replace("LR=1e-5", "LR=2e-5"), "LR=2e-5"), "other curve": ("x3.env", lambda t: t.replace("0.5}", "0.0}"), "LR_KWARGS"),
    "other seed": ("x3.env", lambda t: t.replace("\nSEED=44", "\nSEED=42"), "SEED"), "other data seed": ("x3.env", lambda t: t.replace("DATA_SEED=44", "DATA_SEED=42"), "DATA_SEED"),
    "a test": ("x3.env", lambda t: t + "TEST=1\n", "TEST=1"), "other list": ("x3.env", lambda t: t.replace("8974,10256", "10256"), "SNAP_STEPS"), "other length": ("x3.env", lambda t: t.replace("MAX_STEPS=10256", "MAX_STEPS=40"), "MAX_STEPS"),
    "other active": ("x3.env", lambda t: t.replace("2879853936", "2879853937"), "EXPECT_ACTIVE"), "edited script": ("chain_x3.sh", lambda t: t + "#\n", "is not train/chain_x3.sh of its commit"),
    "other commit": ("CODE_COMMIT", lambda t: "0" * 40, "of its commit"), "other start weights": ("PINS.files", lambda t: re.sub(r"\w{64}(  \S+model.safetensors)", "5" * 64 + r"\1", t), "start folder's weights"),
    "data hash": ("PINS.files", lambda t: re.sub(r"\w{64}(  \S+full.jsonl)", "6" * 64 + r"\1", t), "recipe's data")}


@pytest.mark.parametrize("name,fn,why", CHAIN_FAULTS.values(), ids=CHAIN_FAULTS)
def test_a_chain_that_is_not_the_recipes_refuses(world, name, fn, why):
    world.chain_file(name, fn)
    begins(world, why)


@pytest.mark.parametrize("name", g.CHAIN.values())
def test_a_chain_file_written_after_the_launch_or_elsewhere_refuses(world, name):
    world.chain_file(name, lambda t: t, at="2026-12-23T19:00:01")
    begins(world, "after the launch")
    world.repin({n: k for k, n in g.CHAIN.items()}[name], put(world.w / "elsewhere" / name, (world.chain / name).read_text()))
    begins(world, "must be")


def test_changed_averaging_or_export_code_refuses(world, monkeypatch):
    f = world.chain / "code/package/soup.py"
    good = f.read_text()
    f.write_text(good + "WEIGHTS = None\n")
    begins(world, "is not package/soup.py of its commit")
    f.write_text(good)
    monkeypatch.setattr(g.x2, "MOE_CODE_COMMIT", "0" * 40)
    begins(world, "that made X's and X2's exports")


def test_the_chain_as_its_builder_committed_it_is_accepted(world, monkeypatch):
    """The real files of REAL_CHAIN with its x3.env.example (this tree's paths): the gate's names, values and recipe are the chain's."""
    k, form = g.K, g.FORM
    show = lambda rel: subprocess.run(["git", "-C", str(g.REPO), "show", f"{REAL_CHAIN}:{rel}"], capture_output=True, check=True).stdout  # noqa: E731
    for rel, f in {g.CHAIN_REL: world.chain / "chain_x3.sh", **{x: world.chain / "code" / x for x in g.CHAIN_CODE}}.items():
        f.write_bytes(show(rel))
    world.chain_file("chain_x3.sh", lambda t: t)
    world.chain_file("CODE_COMMIT", lambda t: REAL_CHAIN + "\n")
    env = show("train/x3.env.example").decode().replace("\nK=\n", f"\nK={k}\n").replace("\nFORM=\n", f"\nFORM={form}\n")
    world.chain_file("x3.env", lambda t: env.replace(f"{g.W}/sft/v96a/full.jsonl", str(g.DATA)).replace(str(g.W), str(world.w)).replace(
        "7f1cf26e417b09760a20fa0b322ace4f789d43a2da992f796d6ac3edb3fa4473", g.DATA_SHA256))
    assert world.cmd("begin") == 0, world.refused()
    ns: dict = {}
    src = show("train/x3_avg.py").decode()
    body = src[src.index("def recipe("):]
    exec("CKPT = '/home/prachh/work/mmbu/ckpt'\n" + body[:body.index("\n\n\n")], ns)                              # the chain's own recipe
    monkeypatch.undo()
    assert ns["recipe"](k, form) == g.recipe_wanted(k, form)


ARG_FAULTS = {"bare flag": lambda t: t.replace("--save_steps 1282", "--save_steps 1282 --some_flag"), "a plugin": lambda t: t.replace("}`", "} --external_plugins kd.py`"),
              "seed": lambda t: t.replace("--seed 44", "--seed 7"), "launcher": lambda t: t.replace("-m torch.distributed.run", "-m other.run"), "program": lambda t: t.replace("/venv/lib", "/venv2/lib"),
              "argument dropped": lambda t: t.replace(" --router_aux_loss_coef 0.001", ""), "unfrozen": lambda t: t.replace("--freeze_vit true", "--freeze_vit false"),
              "from x2": lambda t: t.replace("x3_start_k4", f"{X2}/export"), "no curve": lambda t: t.replace(f" --lr_scheduler_kwargs {KW}", ""), "other curve": lambda t: t.replace("4820", "9948"),
              "cosine last": lambda t: t.replace("warmup_stable_decay", "warmup_stable_decay --lr_scheduler_type cosine"), "x2's rate": lambda t: t.replace("--learning_rate 1e-5", "--learning_rate 4.33e-6"),
              "three GPUs": lambda t: t.replace("--nproc_per_node 4", "--nproc_per_node 3"), "other steps": lambda t: t.replace("--max_steps 10256", "--max_steps -1"),
              "other folder": lambda t: t.replace(f"/ckpt/{g.x3_run(4)}", "/ckpt/x"), "other data": lambda t: t.replace("full.jsonl", "v94.jsonl"), "other saves": lambda t: t.replace("--save_steps 1282", "--save_steps 1000")}


@pytest.mark.parametrize("fn", ARG_FAULTS.values(), ids=ARG_FAULTS)
def test_every_token_of_the_command_is_compared(world, fn):
    world.slog(fn)
    begins(world, "command is not the recipe")


def test_neutral_arguments_may_differ(world):
    world.slog(lambda t: t.replace("29668", "1").replace("--num_train_epochs 2", "--num_train_epochs 3").replace("1e-5", "1e-05").replace(KW, KW.replace(" ", "")))
    assert world.cmd("begin") == 0, world.refused()


ARGS_JSON = {"a teacher plugin": dict(external_plugins=["kd.py"]), "trainable": dict(trainable_parameters_regex="all"), "weight decay": dict(weight_decay=0.1), "seed": dict(seed=43), "a new key": dict(rlhf_type="gkd"),
             "steps": dict(max_steps=5000), "curve": dict(lr_scheduler_kwargs={"num_decay_steps": 9948}), "start": dict(model="/x"), "data": dict(dataset=["/x"]), "elsewhere": dict(output_dir="/x")}


@pytest.mark.parametrize("kw", ARGS_JSON.values(), ids=ARGS_JSON)
def test_every_argument_of_args_json_is_compared_with_x2s(world, kw):
    world.attempt(V[0], **kw)
    begins(world, f"args.json is not the recipe: {next(iter(kw))}")


# --- the steps
def test_the_rate_curve():
    assert g.WARMUP == -(-STEPS * 3 // 100) and g.WARMUP + g.DECAY == g.SNAPSHOTS[0] == STEPS // 2
    assert [g.rate(s) for s in (0, 154, 308, 5128, 7000, STEPS)] == pytest.approx([5e-6, 7.5e-6, 1e-5, 5e-6, 5e-6, 5e-6], rel=1e-12)
    assert g.rate(308 + 2410) == pytest.approx(7.5e-6, rel=1e-12)
    # the training environment's own function (text only: it imports torch)
    src = next(Path("/home/prachh/v/mmbu/envs/train/.venv/lib").glob("python3*/site-packages/transformers/optimization.py")).read_text()
    ns: dict = {"math": math}
    exec(src[src.index("def _get_wsd_scheduler_lambda("):src.index("def get_wsd_schedule(")], ns)
    kw = dict(num_warmup_steps=g.WARMUP, warmup_type="linear", decay_type="cosine", num_cycles=0.5, **g.SCHEDULER_KW)
    assert max(abs(1e-5 * ns["_get_wsd_scheduler_lambda"](s, **kw) / g.rate(s) - 1) for s in range(STEPS + 1)) < 1e-12


def line(step):
    return f'"learning_rate": {json.dumps(round(g.rate(step), 8))}, "global_step/max_steps": "{step}/'


STEP_FAULTS = {"cosine to zero": (lambda t: t.replace(line(9000), line(9000).replace("5e-06", "2e-07")), "at step 9000"), "constant": (lambda t: t.replace(line(3000), line(3000).replace(str(round(g.rate(3000), 8)), "1e-05")), "at step 3000"),
               "loss NaN": (lambda t: t.replace('"loss": 0.08', '"loss": NaN', 1), "loss nan at step 10"), "no steps": (lambda t: "", "no logged step"),
               "other length": (lambda t: t.replace("/10256", "/20250"), "not of 10256"), "cut in the middle": (lambda t: t.replace("}", "", 1), "line 1 is not JSON")}


@pytest.mark.parametrize("fn,why", STEP_FAULTS.values(), ids=STEP_FAULTS)
def test_every_logged_step_has_a_finite_loss_and_the_recipes_rate(world, fn, why):
    f = world.RUN / V[0] / "logging.jsonl"
    old = f.read_text()
    f.write_text(fn(old))
    assert f.read_text() != old
    begins(world, why)


STATE_FAULTS = {"one step short": (lambda s: {**s, "global_step": 10255}, "trained 10255/10256"), "two epochs": (lambda s: {**s, "max_steps": 20250}, "trained 10256/20250"),
                "a small other rate": (lambda s: {**s, "log_history": [{**h, "learning_rate": h["learning_rate"] * (1 + 1e-5 * (h["step"] == 7000))} for h in s["log_history"]]}, "at step 7000"),
                "gradient": (lambda s: {**s, "log_history": [{**h, "grad_norm": float("nan") if h["step"] == 20 else 1} for h in s["log_history"]]}, "not finite at step 20"),
                "half": (lambda s: {**s, "log_history": s["log_history"][500:]}, "does not cover"), "no end": (lambda s: {**s, "log_history": s["log_history"][:-5]}, "does not cover")}


@pytest.mark.parametrize("fn,why", STATE_FAULTS.values(), ids=STATE_FAULTS)
def test_the_last_saves_own_record_is_checked(world, fn, why):
    world.state(fn)
    begins(world, why)


def test_other_training_data_refuses_and_a_crash_after_the_last_save_does_not(world):
    f = world.RUN / V[0] / "logging.jsonl"
    world.attempt(V[0], end=False)
    f.write_text(f.read_text() + '{"loss": 0.')
    g.DATA.write_bytes(ROWS + b" ")
    begins(world, "is not the recipe's data")
    g.DATA.write_bytes(ROWS)
    assert world.cmd("begin") == 0, world.refused()


# --- the attempts
def resumed(world, *steps, move=True):
    """After V0 crashed: one more attempt per given step, each resumed there from the attempt before it."""
    ends = [*(x + 300 for x in steps), STEPS]
    world.attempt(V[0], stop=ends[0] // 10 * 10, end=False, saves=[steps[0]])
    log = world.log.read_text()
    for i, x in enumerate(steps, 1):
        world.attempt(V[i], start=x // 10 * 10, stop=ends[i] // 10 * 10, end=i == len(steps), src=f"{V[i - 1]}/checkpoint-{x}", saves=steps[i:i + 1])
        put(world.w / "logs" / f"sft_{world.run}.before_122400000{i}.log", log if i == 1 else log.replace("}`", f"}} --resume_from_checkpoint {world.RUN}/{V[i - 2]}/checkpoint-{steps[i - 2]}`"))
        for n in g.SNAPSHOTS:
            if move and n > x:
                world.snap(n, V[i])
    world.slog(lambda t: t.replace("}`", f"}} --resume_from_checkpoint {world.RUN}/{V[len(steps) - 1]}/checkpoint-{steps[-1]}`"))


@pytest.mark.parametrize("steps", [(3846,), (6410,), (3846, 7692)])
def test_a_resume_and_one_more_by_hand_are_allowed(world, steps):
    resumed(world, *steps)
    assert world.cmd("begin") == 0, world.refused()
    r = world.rec("scoring")["run"]
    assert r["attempts"] == V[:len(steps) + 1]
    assert r["snapshot_from"] == {str(n): V[sum(n > x for x in steps)] for n in g.SNAPSHOTS}


def test_after_a_resume_each_snapshot_is_of_the_attempt_that_made_it(world):
    resumed(world, 6410, move=False)
    begins(world, "snapshot 7692: source")


def test_a_restart_is_allowed_only_without_a_checkpoint(world):
    world.attempt(V[0], stop=600, end=False)
    world.attempt(V[1])
    put(world.w / "logs" / f"sft_{world.run}.before_1224000000.log", world.log.read_text())
    for n in g.SNAPSHOTS:
        world.snap(n, V[1])
    assert world.cmd("check-pins", "--for", "score") == 0
    world.attempt(V[0], stop=1400, end=False, saves=[1282])
    begins(world, "a second training, not a resume")


@pytest.mark.parametrize("where", ["elsewhere", "fourth", "both complete", "four logs", "other arguments"])
def test_another_training_of_the_run_refuses(world, where):
    resumed(world, 3846, 7692)
    old = world.w / "logs" / f"sft_{world.run}.before_1224000001.log"
    if where == "elsewhere":
        world.attempt(V[1], start=3840, stop=7990, end=False, resume_from_checkpoint="/other/v0/checkpoint-3846")
    elif where == "fourth":
        world.attempt(V[3])
    elif where == "both complete":
        world.attempt(V[0], saves=[3846])
    elif where == "four logs":
        put(old.with_name(f"sft_{world.run}.before_1224000009.log"), "")
    else:
        old.write_text(old.read_text().replace("--seed 44", "--seed 7"))
    begins(world, {"elsewhere": "not from its own earlier attempt", "fourth": "4 training attempts", "both complete": "finished and another training followed",
                   "four logs": "3 earlier logs", "other arguments": "--seed 7"}[where])


X2_FOLDERS = ["ckpt/" + X2 + "/export", "ckpt/x3_start_k4", "scratch/xp_t3/x3/design/models/x2_k5s", "scratch/xp_t3/topk/models/x2k5", f"ckpt/{U}/export",
              "scratch/xp_t3/x3/chain_dev/start_k5f", "scratch/xp_t3/x3/a_new_folder", "release/xp2_t3_q36moe72_x2_ascii", "anywhere/else"]


def other(world, model, n, name="smoke", swap=()):
    """The log of a training other than X3's; swap replaces text of its command."""
    t = run_sh(world.w, name, model, "/d", 1, "cosine", n, 10, 44)
    for a, b in swap:
        assert a in t
        t = t.replace(a, b)
    return put(world.w / f"logs/sft_{name}.log", "text\n" + t)


@pytest.mark.parametrize("folder", X2_FOLDERS)
def test_another_training_from_x2s_weights_refuses_and_a_technical_test_does_not(world, folder):
    m = world.w / folder
    for n in (1, 40, 200):
        other(world, m, n)
        assert world.cmd("check-pins", "--for", "score") == 0
    for n in (-1, 0, 201, 5000):
        other(world, m, n)
        begins(world, "sft_smoke.log is another training of more than 200 steps of X2's kind of model")


def test_another_training_is_known_by_its_command_or_its_start_folder(world):
    kind = (" --model_type qwen3_5_moe", "")
    why = "sft_smoke.log is another training of more than 200 steps"
    m = world.w / "somewhere/start"
    other(world, m, 5000, swap=[kind])
    begins(world, why + " and nothing tells what model it starts from")          # the folder is gone
    for c in ({"model_type": "qwen3_5_moe"}, {"text_config": {"num_experts": 72}}):
        put(m / "config.json", c)
        begins(world, why + " of X2's kind")
    other(world, m, 5000, swap=[("qwen3_5_moe", "qwen3_5")])
    begins(world, why + " of X2's kind")                                           # the folder counts, whatever the command says
    other(world, "Qwen/Qwen3.6-35B-A3B", 5000, swap=[kind])
    begins(world, why + " of X2's kind")
    other(world, m, 5000, swap=[kind, (" --max_steps 5000", "")])
    begins(world, why)
    other(world, m, 40, swap=[("--seed 44", "--seed 44 --max_steps 5000")])         # given twice: the last one counts
    begins(world, why)
    f = other(world, m, 40)
    put(f, f.read_text() + run_sh(world.w, "smoke", m, "/d", 1, "cosine", 5000, 10, 44))      # a second command in one log
    begins(world, why)


def test_trainings_of_other_models_are_allowed(world):
    kind = " --model_type qwen3_5_moe"
    other(world, "Qwen/Qwen3.5-9B", -1, "a", swap=[(kind, "")])
    other(world, "/gone/folder", -1, "b", swap=[(kind, " --model_type qwen3_5")])
    put(world.w / "nine/config.json", {"model_type": "qwen3_5", "text_config": {"hidden_size": 1}})
    other(world, world.w / "nine", -1, "c", swap=[(kind, "")])
    put(world.w / "logs/sft_d.log", "no command\n")
    assert world.cmd("check-pins", "--for", "score") == 0


def test_the_finished_trainings_are_allowed_only_as_they_were(world):
    C = world.w / "ckpt"
    heal, base = "sft_t3_q36moe72_v94_heal", C / "q36moe72_v94_xp_base"
    ok = [other(world, "Qwen/Qwen3.6-35B-A3B", -1, "sft_t3_q36moe_v94_nr"), other(world, base, -1, heal)]
    put(world.w / f"logs/sft_{heal}.outer.log", ok[1].read_text())
    assert world.cmd("check-pins", "--for", "score") == 0
    for model, swap in ((C / X2 / "export", ()), (base, [("--seed 44", "--seed 44 --resume_from_checkpoint /k/checkpoint-9")])):
        other(world, model, -1, heal, swap=swap)
        begins(world, f"sft_{heal}.log is another training")
    other(world, base, -1, heal)
    put(world.w / "logs/sft_copy.log", ok[1].read_text())                            # another log of the same name's folder
    begins(world, "sft_copy.log is another training")


def test_a_log_that_only_carries_x3s_name_is_not_x3s_own(world):
    put(world.w / f"logs/sft_{world.run}.more.log", run_sh(world.w, "elsewhere", world.start, "/d", 4, "cosine", 5000, 10, 44))
    begins(world, f"sft_{world.run}.more.log is another training")


def test_the_real_logs_hold_no_other_training():
    if not g.LOGS.is_dir():
        pytest.skip("no logs here")
    g.other_trainings(g.x3_run(g.K))


@pytest.mark.parametrize("at,ok,first", [("20261223-201500", True, True), ("20261223-201501", True, False), ("20261224-201500", True, False)])
def test_launch_windows(world, at, ok, first):
    (world.RUN / V[0]).rename(world.RUN / f"v0-{at}")
    world.attempt(f"v0-{at}")
    for n in g.SNAPSHOTS:
        world.snap(n, f"v0-{at}")
    assert world.cmd("begin") == 0, world.refused()
    assert world.rec("scoring")["run"]["by_the_first_deadline"] is first


# --- the snapshots and the average
SNAP_FAULTS = {"not verified": (dict(ok=False), "ok False"), "another checkpoint": (dict(checkpoint="/k/checkpoint-7692"), "checkpoint /k"), "an earlier step": (dict(link=dict(step=7690)), "step 7690"), "another run's": (dict(link=dict(source="/x/checkpoint-7692")), "source /x"),
               "no weights": (dict(tensors={"sha256": {}}), "no weights in its"), "other weights": (dict(tensors={"sha256": {W0: "9" * 64}}), "other weights than the verified ones")}


@pytest.mark.parametrize("kw,why", SNAP_FAULTS.values(), ids=SNAP_FAULTS)
def test_each_snapshot_is_the_verified_export_of_its_step(world, kw, why):
    world.snap(7692, **kw)
    begins(world, why)


def edit(**kw):
    return lambda r: {**r, **kw}


def with_start(r):
    return {**r, "ingredients": [{"export": "/home/start", "safetensors_sha256": {W0: "0" * 64}}, *r["ingredients"]]}


AVERAGE_FAULTS = {
    "with the start model": (with_start, "not from the five snapshots"), "without the last": (lambda r: edit(ingredients=r["ingredients"][:-1])(r), "not from the five"), "other order": (lambda r: edit(ingredients=r["ingredients"][::-1])(r), "not from the five"),
    "the last weights alone": (lambda r: edit(ingredients=r["ingredients"][-1:])(r), "not from the five"), "not uniform": (edit(kind="weighted average"), "not the verified uniform average"), "not verified": (edit(verify_ok=False), "not the verified uniform average"),
    "other result": (edit(soup_safetensors_sha256={W0: "7" * 64}), "not the verified uniform average")}


@pytest.mark.parametrize("fn,why", AVERAGE_FAULTS.values(), ids=AVERAGE_FAULTS)
def test_only_the_uniform_average_of_the_five_snapshots_is_x3(world, fn, why):
    world.average(fn)
    begins(world, why)


VERIFY_FAULTS = {"not ok": dict(ok=False), "a problem": dict(problems=["x"]), "mean not checked": dict(mean={}), "mean of nothing": dict(mean={"tensors": 0, "problems": []}), "not the mean": dict(mean={"tensors": 90, "problems": ["x"]}),
                 "other snapshots": dict(snapshots=["/x"]), "elsewhere": dict(export_final="/x"), "other files": dict(tensors={"sha256": {W0: "9" * 64}}), "other start": dict(x="/x"), "untrained changed": dict(against_x={"problems": ["x"], "trained_params": g.TRAINED}),
                 "other trained count": dict(against_x={"problems": [], "trained_params": 1})}


@pytest.mark.parametrize("ver", VERIFY_FAULTS.values(), ids=VERIFY_FAULTS)
def test_the_chains_verification_must_be_of_this_average(world, ver):
    world.average(ver=ver)
    begins(world, "export_verify.json does not")


def test_a_wrong_or_unfinished_average_refuses(world):
    d = world.RUN / "export"
    world.average(k=6)
    begins(world, "wrong export")
    world.average(experts=76)
    begins(world, "wrong export")
    world.average()
    d.rename(world.w / "away")
    begins(world, "no verified average")


def test_the_go_names_the_approval_and_the_commit_before_the_launch(world):
    f = world.chain / "GO"
    good = f.read_text()
    for bad, at, why in ((good.replace(RECIPE_COMMIT, "f" * 40), "2026-12-23T12:00", "does not name"), (good.replace("APPROVED=the", "x"), "2026-12-23T12:00", "does not name"), (good, "2026-12-23T19:00:01", "written after the launch")):
        put(f, bad, T(at))
        begins(world, why)


@pytest.mark.parametrize("trace", ["predictions", "line", "path", "score", "log"])
def test_a_scored_snapshot_refuses(world, trace):
    if trace == "predictions":
        put(world.w / "eval_x3" / f"{world.run}_snap5128/msv_id/preds.jsonl", "")
    elif trace in ("line", "path"):
        access(world, "2026-12-25T09:00:00", what=f"dev_score infer run={world.run}_snap" if trace == "line" else f"/w/ckpt/{world.run}/snapshot_exports/checkpoint-5128")
    else:
        put(world.w / "logs" / {"score": f"dev_scores/{world.run}_snap{v.DEV_TAG}.json", "log": f"eval_dev_{world.run}-5128@cf3445ebef35.log"}[trace], "{}")
    begins(world, "a snapshot or checkpoint of the training was scored")


def test_prelaunch_recipe_line_and_check_command(world, capsys):
    """What the coordinator runs before the training."""
    pre = lambda: g.main(["prelaunch", str(world.chain)])  # noqa: E731
    assert g.main(["recipe-line"]) == 0 and capsys.readouterr().out.strip() == world.recipe
    world.t = T("2026-12-23T18:00")
    assert pre() == 2 and "already" in capsys.readouterr().err
    world.RUN.rename(world.w / "away")
    log = world.log.rename(world.w / "smoke.log")
    assert pre() == 0 and capsys.readouterr().out.strip() == "X3 prelaunch: OK (K = 4, form factor)"
    go = (world.chain / "GO").read_text()
    (world.chain / "GO").unlink()
    assert pre() == 0 and "GO is not written yet" in capsys.readouterr().out
    put(world.chain / "GO", go)
    world.approval, good = "- **Open.**", world.approval
    assert pre() == 2 and "not recorded" in capsys.readouterr().err
    world.approval = good
    world.recipe, good = "nothing", world.recipe
    assert pre() == 2 and "holds 0 lines" in capsys.readouterr().err
    world.recipe = good
    weights(world.start / W0, 248_320, K, tag="y")
    assert pre() == 2 and "is not the verification of" in capsys.readouterr().err
    weights(world.start / W0, 248_320, K, tag="scaled")
    world.t = T("2026-12-23T20:01")
    assert pre() == 0 and "Thursday's start" in capsys.readouterr().out
    world.t = T("2026-12-24T20:01")
    assert pre() == 2 and "X3 is dropped" in capsys.readouterr().err
    cc = lambda: g.main(["check-command", str(log)])  # noqa: E731
    assert cc() == 0 and capsys.readouterr().out.strip() == "X3 command: as the recipe"
    text = log.read_text()
    log.write_text(text.replace("--max_steps 10256", "--max_steps 40").replace(world.run, "smoke"))
    assert cc() == 0 and "--max_steps 40, not 10256" in capsys.readouterr().out
    log.write_text(text.replace("--learning_rate 1e-5", "--learning_rate 2e-5"))
    assert cc() == 2 and "--learning_rate" in capsys.readouterr().err


# --- the real args.json of technical test B (40 steps on one GPU, another DeepSpeed file), X's (four GPUs) and X2's
REAL = Path("/home/prachh/work/mmbu")
TEST_B, X_ARGS = REAL / "scratch/xp_t3/x3/chain_dev/test_b.args.json", REAL / "ckpt/sft_t3_q36moe72_v94_heal/v0-20261220-165741/args.json"
TEST_ONLY = {"dataset", "deepspeed", "global_world_size", "local_world_size", "lr_scheduler_kwargs", "max_steps", "save_steps"}
needs_real = pytest.mark.skipif(not (TEST_B.is_file() and X_ARGS.is_file() and g.X2_ARGS.is_file()), reason="not on this machine")


@pytest.fixture
def real_args(tmp_path):
    """Test B's args.json as the real run's would be: the recipe's values where the test had its own, X's DeepSpeed settings on four GPUs."""
    d = tmp_path / "v0-20261223-170000"
    a = {**json.loads(TEST_B.read_text()), "dataset": [str(g.DATA)], "deepspeed": json.loads(X_ARGS.read_text())["deepspeed"], "global_world_size": 4, "local_world_size": 4,
         "lr_scheduler_kwargs": KW, "max_steps": STEPS, "save_steps": 1282.0, "eval_steps": 1282.0, "num_train_epochs": 2.0, "output_dir": str(d), "logging_dir": f"{d}/runs", "run_name": str(d)}
    return put(d / "args.json", a), a


@needs_real
def test_test_bs_arguments_differ_from_the_recipe_only_where_a_test_must(capsys):
    a, r = json.loads(TEST_B.read_text()), json.loads(g.X2_ARGS.read_text())
    assert set(a) == set(r) and set(g.args_diff(a, g.K)) == TEST_ONLY
    assert {k for k in a if a[k] != r[k]} - g.ARGS_FREE == TEST_ONLY | {"model", "model_dir", "learning_rate", "lr_scheduler_type", "seed", "data_seed"}
    assert g.main(["check-command", str(TEST_B)]) == 0
    out = capsys.readouterr().out
    assert all(f"allowed in a smoke test only: {k} " in out for k in TEST_ONLY) and "as the recipe, apart from these" in out


@needs_real
def test_a_real_runs_arguments_are_accepted_and_every_other_difference_is_refused(real_args, capsys):
    f, a = real_args
    assert g.args_problems(f, g.K) == []
    put(f, {**a, "resume_from_checkpoint": "/x/checkpoint-1282", "num_train_epochs": 3.0})
    assert g.args_problems(f, g.K) == []
    for k in a:                                                                   # each key alone: another value, and missing
        for b in ({**a, k: "another value"}, {x: y for x, y in a.items() if x != k}):
            assert (k in g.args_diff(b, g.K)) == (k not in g.ARGS_FREE), k
    assert "a_new_key" in g.args_diff({**a, "a_new_key": None}, g.K)
    assert set(g.args_diff({**a, "deepspeed": json.loads(TEST_B.read_text())["deepspeed"]}, g.K)) == {"deepspeed"}       # the test's DeepSpeed file in a real run
    put(f, {**a, "output_dir": "/x"})
    assert g.args_problems(f, g.K) == [f"output_dir /x, not {f.parent}"]
    for k, x in (("weight_decay", 0.1), ("trainable_parameters_regex", "all"), ("seed", 43), ("learning_rate", 2e-5)):       # not even in a test
        put(f, {**a, k: x})
        assert g.main(["check-command", str(f)]) == 2 and f"not the recipe's settings: {k} " in capsys.readouterr().err


def test_what_is_free_in_args_json_does_not_change_the_model():
    """The free keys are the folder's names, logging, saving, workers, and text copies of other keys; none of them is a setting of the training."""
    assert g.ARGS_FREE == {"training_args", "model_info", "model_meta", "model_suffix", "num_train_epochs", "eval_steps", "dataloader_num_workers", "dataset_num_proc", "report_to",
                           "logging_steps", "save_total_limit", "logging_dir", "run_name", "output_dir", "resume_from_checkpoint"}
