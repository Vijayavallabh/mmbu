"""Tests of tools/moe/x_t2_gate.py and tools/moe/x_t2_chain.py (Track-2 candidate X, bases addendum section 3.4 with
E9). Synthetic inputs only: no model, no GPU, no MSV item, prediction or dev file is read; the generated chain is only
syntax-checked and run as a review copy (it stops before any action)."""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import os
import subprocess
from fractions import Fraction as F
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


g = _load("x_t2_gate_under_test", "tools/moe/x_t2_gate.py")
ch = _load("x_t2_chain_under_test", "tools/moe/x_t2_chain.py")


# --- the S2 rule and B6 (c) ---------------------------------------------------------------------------------------------
def test_s2_rule_margin_is_exact_and_needs_both_arms():
    R = {"T": F(3939, 10000), "C": F(7723, 10000)}
    tb_r = {"d": F(15, 100), "n": F(18, 100)}
    tb_x = {"d": F(17, 100), "n": F(20, 100)}
    sr = {a: g.s2(R["T"], R["C"], tb_r[a]) for a in "dn"}
    # choose X's C so that arm d sits exactly at the margin; arm n is then checked as computed
    TX = F(42, 100)
    CX = ((sr["d"] + g.S2_MARGIN) / (TX - tb_x["d"]) - F(4, 5) * TX) * 5
    X = {"T": TX, "C": CX}
    res = g.s2_rule(X, R, tb_x, tb_r)
    assert res["arms"]["d"]["diff"] == g.S2_MARGIN and res["arms"]["d"]["passed"]
    assert res["passed"] == res["arms"]["n"]["passed"]
    X2 = {"T": TX, "C": CX - F(1, 10**9)}
    assert not g.s2_rule(X2, R, tb_x, tb_r)["arms"]["d"]["passed"]
    assert not g.s2_rule(X2, R, tb_x, tb_r)["passed"]


def test_b6c_against_rc5_and_g1():
    assert g.b6c({"malformed": 5}, {"malformed": 0}, True)["passed"]
    assert not g.b6c({"malformed": 6}, {"malformed": 0}, True)["passed"]
    with pytest.raises(g.Refused):
        g.b6c({"malformed": 0}, {"malformed": 3}, True)        # rc5's bound must be the plan's 5 for Track 2
    r = g.b6c({"malformed": 13}, {"malformed": 3}, False)       # R = G1 with 3: bound 3 + max(5, isqrt(52)) = 10
    assert r["bound"] == 10 and not r["passed"]


def test_px_bar_boundary():
    keys = [(f"i{j}", 0) for j in range(100)]
    R = {k: 1 for k in keys[:30]}
    R.update({k: 0 for k in keys[30:]})
    X = {k: 1 for k in keys[:29]}
    X.update({k: 0 for k in keys[29:]})                          # X - R = -1 / 100: exactly at the bar
    assert g.px_bar(X, R, keys)["passed"]
    X[keys[28]] = 0
    assert not g.px_bar(X, R, keys)["passed"]


# --- order and R ----------------------------------------------------------------------------------------------------------
def _rec(d: Path, cand: str, phase: str, status: str, **kw):
    (d / cand).mkdir(parents=True, exist_ok=True)
    (d / cand / f"{phase}.json").write_text(json.dumps({"status": status, **kw}))


def test_order_and_R(tmp_path):
    gate, e5 = tmp_path / "gate", tmp_path / "e5.json"
    e5.write_text(json.dumps({"status": "NO-GO"}))
    with pytest.raises(g.Refused, match="GO"):
        g.order_and_R(gate, e5)
    e5.write_text(json.dumps({"status": "GO"}))
    with pytest.raises(g.Refused, match="G1 is not decided"):
        g.order_and_R(gate, e5)
    _rec(gate, "G1", "prelook", "LOOK_AUTHORIZED")
    with pytest.raises(g.Refused, match="G1 is not decided"):
        g.order_and_R(gate, e5)
    _rec(gate, "G1", "final", "NOT_ADOPTED")
    assert g.order_and_R(gate, e5)["R"] == g.RC5
    _rec(gate, "G1", "final", "ADOPTED", dev={g.G1: {"file": "/x/g1.json", "sha256": "a" * 64}})
    o = g.order_and_R(gate, e5)
    assert o["R"] == g.G1 and o["aggregate_sha256"] == "a" * 64
    _rec(gate, "G5", "prelook", "NOT_BUILT")
    assert g.order_and_R(gate, e5)["G5_status"] == "NOT_BUILT"
    _rec(gate, "G5", "prelook", "LOOK_AUTHORIZED")
    with pytest.raises(g.Refused, match="G5 or X"):
        g.order_and_R(gate, e5)
    _rec(gate, "G5", "final", "ABANDONED")
    _rec(gate, "V", "prelook", "NOT_BUILT")
    with pytest.raises(g.Refused, match="X precedes V"):
        g.order_and_R(gate, e5)


# --- the look ------------------------------------------------------------------------------------------------------------
def test_look_lines_and_fields(tmp_path):
    log = tmp_path / "dev_access.log"
    log.write_text("2026-12-22T10:00:00\teval/harness_replica/sanity/dev_score.py\t/some/image.png\n"
                   f"2026-12-22T10:00:01\t{g.LOOK_CALLER}\tXT2-DEV-LOOK-START cand=X run={g.X_RUN} prelook_sha256=ab "
                   f"eval_tree={g.EVAL_TREE}\n"
                   f"2026-12-22T13:00:00\t{g.LOOK_CALLER}\tXT2-DEV-LOOK-END cand=X run={g.X_RUN} rc=0 "
                   "sha256[e9_stock_qwen35_9b_think]=cd\n"
                   "2026-12-22T13:00:00\tother\tXT2-DEV-LOOK-END cand=X rc=1\n")
    lines = g.look_lines(log)
    assert [x.split()[0] for _, x in lines] == ["XT2-DEV-LOOK-START", "XT2-DEV-LOOK-END"]
    assert g.field(lines[0][1], "eval_tree") == g.EVAL_TREE and g.field(lines[0][1], "prelook_sha256") == "ab"
    assert g.field(lines[1][1], "sha256[e9_stock_qwen35_9b_think]") == "cd" and g.field(lines[1][1], "rc") == "0"


def _dev_agg(path: Path, run: str, model_dir: str, og, over: dict | None = None):
    a = {"run": run + g.DEV_TAG, "model": model_dir, "dev_snapshot": og.DEV_SNAPSHOT, "field_judge_version":
         og.FACT_JUDGE_VERSION, "base_score_C_source": og.DEV_C_SOURCE, "n_items": 3107,
         "pass1": {"n": 3107, "accuracy_strict": 0.41, "unjudged": 0, "status_counts": {"ok": 3100}},
         "pass2": {"judge": {"field_credit_strict": 0.77}}}
    a.update(over or {})
    path.write_text(json.dumps(a))
    return path


def test_dev_check(tmp_path):
    og = SimpleNamespace(DUMMY="DRY_RUN_DUMMY", DEV_SNAPSHOT="snap@x", FACT_JUDGE_VERSION={"v": 1},
                         DEV_C_SOURCE="pass2.judge.field_credit_strict")
    f = _dev_agg(tmp_path / "a.json", "e9_x", "/m", og)
    n = g.dev_check(f, "e9_x", "/m", og)
    assert n["T"] == F(41, 100) and n["C"] == F(77, 100) and n["malformed"] == 7
    for over in ({"model": "/other"}, {"dev_snapshot": "live"}, {"n_items": 3000}, {"DRY_RUN_DUMMY": True},
                 {"pass1": {"n": 3107, "accuracy_strict": 0.4, "unjudged": 2}}):
        with pytest.raises(g.Refused):
            g.dev_check(_dev_agg(tmp_path / "b.json", "e9_x", "/m", og, over), "e9_x", "/m", og)


def test_e9_runs_cover_both_models_in_both_arms():
    P = g.probe()
    r = g.e9_runs()
    assert sorted(r) == [("q36", "d"), ("q36", "n"), ("q9", "d"), ("q9", "n")]
    assert r[("q36", "d")] == ("e9_stock_qwen36_35b_a3b_think", str(P.Q36_SNAP))
    assert r[("q9", "n")] == ("e9_stock_qwen35_9b_nothink", str(P.model_dir("q9", "n")))
    assert all(name.startswith("e9_") for name, _ in r.values())


# --- the chain generator ---------------------------------------------------------------------------------------------
INFO = {"code": "/snap/code", "commit": "c" * 40, "eval_tree": g.EVAL_TREE, "files_checked": 1}


def _render(tmp_path, monkeypatch, review=True):
    monkeypatch.setattr(ch, "check_code", lambda code, commit: dict(INFO))
    out = tmp_path / "chain_x_t2" / "chain_x_t2.sh"
    res = ch.render(Path("/snap/code"), "c" * 40, out, review=review)
    return out, res


def test_rendered_chain_holds_the_recipe(tmp_path, monkeypatch):
    out, res = _render(tmp_path, monkeypatch)
    txt = out.read_text()
    assert "@@" not in txt and subprocess.run(["bash", "-n", str(out)]).returncode == 0
    for want in ("R=sft_t2_q36moe_v94_nr", "SEED=7", "GPUS=1,2,7", "MIN_FREE_GIB=710",
                 "train/sft.sh Qwen/Qwen3.6-35B-A3B \"$GPUS\" \"$D\" \"$R\" 2 2e-5 zero3 -1",
                 r"--freeze_parameters_regex '\.mlp\.experts\.' --router_aux_loss_coef 0.001",
                 "TRAINABLE=all", "--sibling Qwen/Qwen3.6-35B-A3B --track 2", "--gpu-mem 0.92",
                 "D_SHA=" + ch.DATA_SHA, "D_ROWS=950900", "eval_tree=$EVAL_TREE", "XT2-DEV-LOOK-START cand=X",
                 "XT2-DEV-LOOK-END cand=X", f'CALLER="{g.LOOK_CALLER}"', "e5_check.py moe-jobs",
                 f"MOE_LOCK={ch.MOE_LOCK}", 'exec 8>>"$MOE_LOCK"', "flock -n 8", "flock -u 8"):
        assert want in txt, want
    for run, _ in g.e9_runs().values():
        assert run in txt
    assert "rm -rf" not in txt and "global_step*" in txt                       # nothing deleted, only logged
    for bad in ("3,4,5,6", "GPUS=0", "dev_snapshot_eval.sh"):
        assert bad not in txt


def test_review_copy_refuses_to_run(tmp_path, monkeypatch):
    out, _ = _render(tmp_path, monkeypatch)
    env = {k: v for k, v in os.environ.items() if k != "CHAIN_X_T2_TEST"}
    r = subprocess.run(["bash", str(out)], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "review copy" in r.stdout
    assert not (tmp_path / "chain_x_t2" / "state").exists()


def test_write_needs_e5_go(tmp_path, monkeypatch):
    monkeypatch.setattr(ch, "E5_RECORD", tmp_path / "decision.json")
    (tmp_path / "decision.json").write_text(json.dumps({"status": "NO-GO"}))
    with pytest.raises(ch.Refused, match="only on GO"):
        _render(tmp_path, monkeypatch, review=False)
    (tmp_path / "decision.json").write_text(json.dumps({"status": "GO"}))
    monkeypatch.setattr(ch, "W", tmp_path)                                       # no ckpt/<run> here
    out, res = _render(tmp_path, monkeypatch, review=False)
    assert res["e5"] == "GO" and ch.sha256_file(tmp_path / "decision.json") in out.read_text()
    with pytest.raises(ch.Refused, match="exists"):
        _render(tmp_path, monkeypatch, review=False)


def test_check_code_refuses_a_foreign_snapshot(tmp_path):
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with pytest.raises(ch.Refused):
        ch.check_code(tmp_path, head)
    with pytest.raises(ch.Refused):
        ch.check_code(tmp_path, "abc")


# --- mutation gaps found by the independent check (V1): pinned numbers and R = G1 ----------------------------------------
def test_pinned_margins_are_the_addendums_literals():
    assert g.S2_MARGIN == F(1, 100)                               # 'S2_X - S2_R >= 0.010 in every required arm'
    assert g.BAR_PX == -F(1, 100)                                 # 'proxy T >= R's - 1.0 point'


def _xside(run: str, msv_p1: int, sha: str = "a") -> dict:
    m = {"run": run, "set": "msv_id", "p1": {(f"i{j:05d}", 0): int(j < msv_p1) for j in range(100)},
         "p2": {(f"m{j:05d}", 0): F(int(j < 50)) for j in range(100)}, "ok1": 100, "n1": 100, "ok2": 100, "n2": 100,
         "truncated": 0, "grader_guard": 0, "grader_compliance": 0, "files": {f"/{run}/msv_p1.jsonl": sha}}
    s5 = {"run": run, "set": "new_v9_ext5", "truncated": 0, "grader_guard": 0, "grader_compliance": 0,
          "files": {f"/{run}/ext5.jsonl": "b"}}
    new = {"run": run, "p1": {("new_v9_ext5", f"n{j:05d}", 0): int(j < 60) for j in range(100)}, "sides": [s5]}
    px = {"run": run, "set": "unseen_v92", "p1": {(f"x{j:05d}", 0): int(j < 500) for j in range(2000)},
          "truncated": 0, "grader_guard": 0, "grader_compliance": 0, "files": {f"/{run}/proxy.jsonl": "c"}}
    return {"msv": m, "new": new, "proxy": px}


def _x_world(monkeypatch, tmp_path, R_name, sides, g1_inputs=None):
    V = g.v95()
    monkeypatch.setattr(V, "BOOT", 400)
    monkeypatch.setattr(V, "dev_traces", lambda run: [])
    monkeypatch.setattr(V, "fixed_file_pins", lambda: {"V94_FREEZE_MANIFEST": "x"})
    monkeypatch.setattr(V, "proxy_ids", lambda m, p: ([f"x{j:05d}" for j in range(2000)], [], {}))
    monkeypatch.setattr(V, "msv_keep", lambda ref: {"p1": sorted(ref["p1"]), "p2": sorted(ref["p2"]), "excluded": {}})
    monkeypatch.setattr(g, "order_and_R", lambda gate_dir: {"R": R_name})
    monkeypatch.setattr(g, "e9_runs", lambda: {})
    monkeypatch.setattr(g, "x_cache", lambda: SimpleNamespace(conflicts=0, files=[]))
    monkeypatch.setattr(g, "x_sides", lambda C: sides[g.X_RUN])
    monkeypatch.setattr(g, "r_sides", lambda run: sides[run])
    monkeypatch.setattr(g, "CKPT", tmp_path / "ckpt")
    monkeypatch.setattr(g, "LOGS", tmp_path / "logs")
    (tmp_path / "ckpt" / g.X_RUN / "export").mkdir(parents=True)
    (tmp_path / "ckpt" / g.X_RUN / "export" / "config.json").write_text("{}")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / f"export_{g.X_RUN}.log").write_text('{"ok": true}\n')
    gate = tmp_path / "gate"
    (gate / "G1").mkdir(parents=True)
    if g1_inputs is None:
        g1 = sides.get(g.G1)
        g1_inputs = {} if g1 is None else {s["run"] + " " + s["set"]: s["files"]
                                           for s in [g1["msv"], g1["proxy"], *g1["new"]["sides"]]}
    (gate / "G1" / "prelook.json").write_text(json.dumps({"status": "LOOK_AUTHORIZED", "inputs": g1_inputs}))
    return gate


def test_x_with_r_g1_is_also_held_against_rc5(tmp_path, monkeypatch):
    """R = G1: B1 and B2 against R AND against rc5 (section 3.4 'Plan bars: B1, B2 and B5 against R and against rc5').
    X ties G1 but sits 2 points below rc5 on MSV-ID Pass 1: the prelook fails on B1_vs_rc5 only."""
    sides = {g.X_RUN: _xside(g.X_RUN, 50), g.G1: _xside(g.G1, 50), g.RC5: _xside(g.RC5, 52)}
    gate = _x_world(monkeypatch, tmp_path, g.G1, sides)
    rec, rc = g.prelook(gate)
    failed = [k for k, b in rec["bars"].items() if not b["passed"]]
    assert rc == 10 and failed == ["B1_vs_rc5"], failed
    assert rec["R_records"]["files_checked"] == 3
    sides[g.RC5] = _xside(g.RC5, 50)
    rec, rc = g.prelook(gate)
    assert rc == 0 and {"B1_vs_rc5", "B2_vs_rc5"} <= set(rec["bars"])


def test_x_with_r_rc5_has_no_second_comparison(tmp_path, monkeypatch):
    sides = {g.X_RUN: _xside(g.X_RUN, 50), g.RC5: _xside(g.RC5, 50)}
    gate = _x_world(monkeypatch, tmp_path, g.RC5, sides)
    rec, rc = g.prelook(gate)
    assert rc == 0 and "B1_vs_rc5" not in rec["bars"] and rec["R_records"]["checked"].startswith("rc5")


def test_x_refuses_g1_predictions_changed_since_its_v95_decision(tmp_path, monkeypatch):
    sides = {g.X_RUN: _xside(g.X_RUN, 50), g.G1: _xside(g.G1, 50), g.RC5: _xside(g.RC5, 50)}
    changed = {f"{g.G1} msv_id": {f"/{g.G1}/msv_p1.jsonl": "other"}}
    gate = _x_world(monkeypatch, tmp_path, g.G1, sides, g1_inputs=changed)
    with pytest.raises(g.Refused, match="changed since G1"):
        g.prelook(gate)
    (gate / "G1" / "prelook.json").write_text(json.dumps({"status": "LOOK_AUTHORIZED", "inputs": {}}))
    with pytest.raises(g.Refused, match="none of its prediction files"):
        g.prelook(gate)
