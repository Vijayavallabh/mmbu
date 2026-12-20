"""Tests of tools/v95/v95_gate.py and tools/v95/chain_v95_eval.sh (the V95 pre-registration code; plan
docs/overhaul_plan_2026-12-19.md section 5). Synthetic inputs only: no model, no GPU, no MSV item, prediction or dev
reply of a real run is read; the only real reads are git (the plan text at the approved commit) and the repo's eval/
modules (imported, unchanged). Every bar has a boundary test (exactly at the bar passes) and a mutation test (one item
or one unit past the bar fails it). Every time is a fixed fake time (no test depends on the wall clock or the date)."""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import os
import random
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GATE_FILE = REPO / "tools" / "v95" / "v95_gate.py"
JOB_FILE = REPO / "tools" / "v95" / "chain_v95_eval.sh"


def _load():
    spec = importlib.util.spec_from_file_location("v95_gate_under_test", GATE_FILE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


g = _load()
CET = g.CET


# --- synthetic vectors ------------------------------------------------------------------------------------------------
def vec(n: int, ones, prefix="i") -> dict:
    """{(id, 0): 0/1}: item j is 1 if j in ones (a set) or j < ones (an int)."""
    on = set(range(ones)) if isinstance(ones, int) else set(ones)
    return {(f"{prefix}{j:05d}", 0): int(j in on) for j in range(n)}


def msv(run, p1, p2) -> dict:
    return {"run": run, "set": "msv_id", "p1": p1, "p2": p2, "ok1": len(p1), "n1": len(p1), "ok2": len(p2),
            "n2": len(p2), "truncated": 0, "grader_guard": 0, "grader_compliance": 0}


def keep_all(m) -> dict:
    return {"p1": sorted(m["p1"]), "p2": sorted(m["p2"])}


def creds(n: int, k: int, prefix="m") -> dict:
    """Pass-2 credits: k items at 1, the rest at 0 (exact fractions)."""
    return {(f"{prefix}{j:05d}", 0): Fraction(int(j < k)) for j in range(n)}


# --- arithmetic --------------------------------------------------------------------------------------------------------
def test_constants_transcribe_the_plan():
    assert g.BAR_B1 == Fraction(-1, 100) and g.BAR_B2 == Fraction(-2, 100)
    assert g.BAR_B3_C1 == Fraction(-13, 1000) and g.BAR_B3_F1 == Fraction(-1, 100)
    assert g.BAR_B4 == Fraction(-1, 100) and g.BAR_DEV == Fraction(-152, 10000)
    assert g.B7_GAIN == Fraction(5, 100) and g.B8_GAIN == Fraction(1, 100) and g.B8_MSV == Fraction(-5, 1000)
    assert g.D6_GAIN == Fraction(1, 100) and g.PARSE_P1 == (997, 1000) and g.BOOT == 4000
    assert g.E_DELTA[3] == 0 and g.E_DELTA[4] == Fraction(18, 100)
    assert g.E_DELTA[2] == Fraction(-29, 100) and g.E_DELTA[5] == Fraction(31, 100)
    assert {"train/prepare_data.py", "data_engine/registry/ledger.py", "envs/train/env.sh",
            "envs/train/uv.lock"} <= set(g.CODE_PINS.values())
    assert set(g.NONE_OK) == {"V95_FREEZE_MANIFEST", "G5_CHAIN_SCRIPT"} and g.M1_ACCEPTED_ITEMS == 347
    assert g.V95_DA_FREEZE == ("ea9403a45c96bc5e1680f06e526fc95bbbf118d92513a488943c23dd6834544f",
                               "cc43f5a1bd3ab8fa9e854ad2bfad66c8b23aa6d52b359c427c78014f5c5b80f2")
    assert (g.DEV_N, g.DEV_N_COUNTING, g.DEV_N_OTHER) == (3107, 207, 2900)
    assert g.B6C_PLAN_BOUND == {3: 55, 2: 5} and g.PROXY_ROWS == (1930, 224)
    c = g.CUTOFFS
    assert c["CUTOFF_V95_FREEZE"].isoformat() == "2026-12-22T12:00:00+01:00"
    assert c["CUTOFF_G1"].isoformat() == "2026-12-23T18:00:00+01:00"
    assert c["CUTOFF_C1"].isoformat() == "2026-12-24T18:00:00+01:00"
    assert c["CUTOFF_G5_D5"].isoformat() == "2026-12-25T12:00:00+01:00"
    assert c["CUTOFF_V"].isoformat() == "2026-12-25T18:00:00+01:00"
    assert g.PLAN_COMMIT.startswith("6924996") and g.V_ALPHA == 0.85
    assert g.RC5_T3 == "soup_t3_08b_v94" and g.RC5_T2 == "sft_t2_9b_v94_mlp"
    assert g.C1_RUNS == ("sft_t3_08b_v95", "sft_t3_08b_v95_d2", "sft_t3_08b_v95_d3", "sft_t3_08b_v95_d4")


def test_e_delta_is_e_n_minus_e_3_rounded_down_to_two_decimals():
    """e_N, the expected maximum of N standard normals, by numerical integration; each E_DELTA is e_N - e_3 rounded
    down to two decimals (the stricter margin), as the plan's 0.18 for N=4 is."""
    import math

    def e(n, lo=-12.0, hi=12.0, steps=48000):
        h = (hi - lo) / steps
        tot = 0.0
        for i in range(steps + 1):
            x = lo + i * h
            pdf = math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
            cdf = 0.5 * (1 + math.erf(x / math.sqrt(2)))
            w = 1 if i in (0, steps) else (4 if i % 2 else 2)
            tot += w * x * n * pdf * cdf ** (n - 1)
        return tot * h / 3
    e3 = e(3)
    assert abs(e(2) - 1 / math.sqrt(math.pi)) < 1e-9 and abs(e3 - 1.5 / math.sqrt(math.pi)) < 1e-9
    for n in (2, 3, 4, 5):
        d = e(n) - e3
        assert float(g.E_DELTA[n]) <= d + 1e-12 < float(g.E_DELTA[n]) + 0.01, (n, d)


def test_paired_exact_and_bootstrap_matches_option_s_gate():
    c = g.paired([Fraction(0)] * 50, random.Random(0), "t", 100)
    assert c["diff"] == 0 and c["ci95"] == (0, 0)
    c = g.paired([Fraction(-1)] + [Fraction(0)] * 99, random.Random(0), "t", 100)
    assert c["diff"] == Fraction(-1, 100)
    with pytest.raises(g.Refused):
        g.paired([], random.Random(0), "t")
    og_file = g.OG_FILE
    if not og_file.is_file():
        pytest.skip("option_s_gate.py not on this machine")
    og = g.og()
    rng = random.Random(5)
    d = [Fraction(rng.choice([-3, -1, 0, 0, 1, 2]), 3) for _ in range(200)]
    a = g.paired(d, random.Random(2), "t", 500)
    b = og.paired(d, 500, random.Random(2), "t")
    assert a["diff"] == b["diff"] and a["ci95"] == b["ci95"]


def test_exact_and_dec():
    assert g.exact(2 / 3) == Fraction(2, 3)
    assert g.dec(0.3782) == Fraction(3782, 10000)
    assert g.dec(0.3635) - g.dec(0.3787) == g.BAR_DEV


# --- B1 ----------------------------------------------------------------------------------------------------------------
def test_b1_boundary_and_mutations():
    R = msv("R", vec(100, 50), creds(100, 50))
    X = msv("X", vec(100, set(range(1, 50))), creds(100, 50))              # one Pass-1 item fewer: -1.0 point
    r = g.b1(X, R, keep_all(R))
    assert r["pass1"]["diff"] == Fraction(-1, 100) and r["passed"]
    X2 = msv("X", vec(100, set(range(2, 50))), creds(100, 50))             # two fewer: -2.0
    assert not g.b1(X2, R, keep_all(R))["passed"]
    X3 = msv("X", vec(100, 50), creds(100, 48))                            # Pass 2 two items fewer: -2.0
    assert not g.b1(X3, R, keep_all(R))["passed"]
    X4 = msv("X", vec(100, 50), creds(100, 49))                            # Pass 2 exactly -1.0
    assert g.b1(X4, R, keep_all(R))["passed"]


def test_b1_refuses_different_items():
    R = msv("R", vec(100, 50), creds(100, 50))
    X = msv("X", vec(99, 50), creds(100, 50))
    with pytest.raises(g.Refused):
        g.b1(X, R, keep_all(R))


# --- B2 ----------------------------------------------------------------------------------------------------------------
def test_b2_boundary_and_mutation():
    R = {("new_v9_ext5", *k): v for k, v in vec(100, 60).items()}
    X = {("new_v9_ext5", *k): v for k, v in vec(100, set(range(2, 60))).items()}     # -2.0 points
    assert g.b2(X, R)["passed"]
    X2 = {("new_v9_ext5", *k): v for k, v in vec(100, set(range(3, 60))).items()}    # -3.0
    assert not g.b2(X2, R)["passed"]


# --- B3 ----------------------------------------------------------------------------------------------------------------
def test_b3_c1_point_boundary():
    R = vec(1000, 500)
    ids = sorted(R)
    X = vec(1000, set(range(13, 500)))                                     # -13/1000 = -1.3 points
    assert g.b3("C1", X, R, ids)["passed"]
    X2 = vec(1000, set(range(14, 500)))                                    # -1.4
    assert not g.b3("C1", X2, R, ids)["passed"]


def test_b3_f1_ci_and_track2_reported():
    R = vec(1000, 500)
    ids = sorted(R)
    assert g.b3("F1", dict(R), R, ids)["passed"]                           # identical: CI (0, 0)
    X = {**R, **{k: 1 - v for k, v in list(R.items())[450:550]}}           # mean 0 but a wide CI (-2.0..+2.0)
    r = g.b3("F1", X, R, ids)
    assert r["cell"]["diff"] == 0 and not r["passed"]                      # F1 needs the CI lower bound >= -1.0
    assert g.b3("C1", X, R, ids)["passed"]                                 # C1 reads the point estimate only
    bad = vec(1000, set(range(100, 500)))
    t2 = g.b3("G1", bad, R, ids)
    assert t2["passed"] and t2["gates"] is False                           # Track 2: reported only
    assert g.bar_line("B3", t2) == "B3: REPORTED"


# --- B4 ----------------------------------------------------------------------------------------------------------------
@pytest.fixture
def fast_boot(monkeypatch):
    """400 draws: these B4 cases are decided by point estimates and margins, far from any CI bound."""
    monkeypatch.setattr(g, "BOOT", 400)


def _b4(track, kx, ks, n=2000, msv_x=None):
    runs = [vec(n, k) for k in ks]
    X = vec(n, kx)
    ids = sorted(X)
    Rm = [msv(f"r{j}", vec(100, 50), creds(100, 50)) for j in range(len(ks))]
    Xm = msv_x or msv("X", vec(100, 50), creds(100, 50))
    return g.b4(track, X, runs, ids, Xm, Rm, keep_all(Rm[0]), [f"r{j}" for j in range(len(ks))])


def test_b4_three_runs_margin_is_one_point(fast_boot):
    r = _b4(3, 1040, [1000, 1000, 1060])                                   # soup - best = -20/2000 = -1.0 exactly
    assert r["mean_clause"] and r["best_clause"] and r["passed"] and r["best"] == "r2"
    r2 = _b4(3, 1039, [1000, 1000, 1060])                                  # -1.05: only the best clause fails
    assert r2["mean_clause"] and not r2["best_clause"] and not r2["passed"]


def test_b4_four_runs_margin_scales_with_sigma(fast_boot):
    # runs' T 0.50, 0.50, 0.50, 0.53: sample SD 0.015 (1.5 points), margin 1.0 + 0.18 * 1.5 = 1.27 points
    r = _b4(3, 1035, [1000, 1000, 1000, 1060])                             # soup - best = -1.25 points
    assert r["sigma_hat"] == pytest.approx(0.015) and r["best_clause"] and r["passed"]
    r2 = _b4(3, 1034, [1000, 1000, 1000, 1060])                            # -1.30 points
    assert not r2["best_clause"] and not r2["passed"]


def test_b4_margin_exact_boundary():
    var = Fraction(225, 1000000)                                           # sigma 0.015
    assert g.margin_ok(Fraction(-127, 10000), var, Fraction(18, 100))      # -(0.01 + 0.18 * 0.015) exactly
    assert not g.margin_ok(Fraction(-1271, 100000), var, Fraction(18, 100))
    assert g.margin_ok(Fraction(-1, 100), var, Fraction(0)) and not g.margin_ok(Fraction(-101, 10000), var, Fraction(0))
    de2 = g.E_DELTA[2]                                                     # N=2: margin 1.0 - 0.29 sigma (smaller)
    assert g.margin_ok(Fraction(-1, 100) - de2 * Fraction(15, 1000), var, de2)
    assert not g.margin_ok(Fraction(-1, 100) - de2 * Fraction(15, 1000) - Fraction(1, 10**7), var, de2)


def test_b4_mean_clause_point_and_ci(fast_boot):
    r = _b4(3, 1005, [1000, 1010, 1020])                                   # soup below the runs' mean: point < 0
    assert not r["mean_clause"] and not r["passed"]
    r2 = _b4(3, 1020, [1000, 1010, 1020])
    assert r2["mean_clause"] and r2["passed"]


def test_b4_msv_clause_and_track2_reported(fast_boot):
    low = msv("X", vec(100, 48), creds(100, 50))                           # MSV-ID Pass 1 -2.0 vs the runs' mean
    r = _b4(3, 1020, [1000, 1010, 1020], msv_x=low)
    assert not r["msv_clause"] and not r["passed"]
    r2 = _b4(2, 1020, [1000, 1010, 1020], msv_x=low)
    assert r2["passed"] and r2["gates"] is False and not r2["passed_if_gating"]
    assert g.bar_line("B4", r2) == "B4: REPORTED (would fail)"


def test_b4_refuses_unknown_n():
    with pytest.raises(g.Refused):
        _b4(3, 10, [10] * 6, n=20)


# --- B5 ----------------------------------------------------------------------------------------------------------------
def _b5(ok1=1000, n1=1000, ok2=100, n2=100, trunc=0, gg=0, gc=0, m1=None):
    Xm = msv("X", vec(n1, 1), creds(n2, 1))
    Xm.update(ok1=ok1, n1=n1, ok2=ok2, n2=n2)
    side = {"run": "X", "set": "unseen_v92", "truncated": trunc, "grader_guard": gg, "grader_compliance": gc}
    return g.b5(Xm, [Xm, side], (m1,) if m1 else ())


def test_b5_parse_boundaries_and_mutations():
    assert _b5(ok1=997)["passed"]                                          # 0.997 exactly
    assert not _b5(ok1=996)["passed"]
    assert not _b5(ok2=99)["passed"]                                       # Pass 2 must be 1.000
    assert not _b5(trunc=1)["passed"]                                      # zero truncated replies
    assert not _b5(gg=1)["passed"]                                         # grader_directed_outputs = 0
    assert not _b5(gc=1)["passed"]                                         # compliance section 7 list too
    assert _b5()["passed"]


def test_b5_pass2_parse_is_exact_at_msv_id_size():
    # MSV-ID holds 2,586 Pass-2 items: one parse failure must fail B5 (a '>= 0.997' Pass-2 bar would pass up to 7)
    assert _b5(ok2=2586, n2=2586)["passed"]
    assert not _b5(ok2=2585, n2=2586)["passed"]
    assert not _b5(ok2=2579, n2=2586)["passed"]


def test_b5_counts_m1_truncations_and_reports_its_grader_strings():
    m1 = {"run": "X", "set": "m1", "truncated": 1, "grader_guard": 0, "grader_compliance": 0}
    r = _b5(m1=m1)
    assert not r["passed"] and r["truncated"] == 1 and r["truncated_also_over"] == ["X m1"]
    m1 = {"run": "X", "set": "m1", "truncated": 0, "grader_guard": 2, "grader_compliance": 1}
    r = _b5(m1=m1)
    assert r["passed"] and r["reported_only"]["X m1"] == {"grader_directed_outputs": 2, "grader_compliance_s7": 1}


# --- B6 ----------------------------------------------------------------------------------------------------------------
def dev(base, base_nc, mal):
    return {"base": Fraction(base), "base_nc": Fraction(base_nc), "malformed": mal}


def test_b6_boundaries_and_mutations():
    R = dev("0.3841", "0.3851", 32)
    assert g.b6(dev("0.3689", "0.3699", 55), R, 3, True)["passed"]         # -1.52 exactly on (a) and (b); 55 on (c)
    assert not g.b6(dev("0.3688", "0.3699", 55), R, 3, True)["passed"]     # (a) -1.53
    assert not g.b6(dev("0.3689", "0.3698", 55), R, 3, True)["passed"]     # (b) -1.53
    assert not g.b6(dev("0.3689", "0.3699", 56), R, 3, True)["passed"]     # (c) 56 > 55
    R2 = dev("0.4", "0.4", 0)
    assert g.b6(dev("0.4", "0.4", 5), R2, 2, True)["passed"]               # minimum allowance 5
    assert not g.b6(dev("0.4", "0.4", 6), R2, 2, True)["passed"]


def test_b6c_bound_matches_the_plan_and_the_formula():
    assert g.b6c_bound(32) == 55 and g.b6c_bound(0) == 5
    with pytest.raises(g.Refused):                                         # with rc5 as R the plan's bound must hold
        g.b6(dev("0.4", "0.4", 0), dev("0.4", "0.4", 33), 3, True)
    g.b6(dev("0.4", "0.4", 0), dev("0.4", "0.4", 33), 3, False)            # another R (G1, a parent): the formula
    import math
    for r in range(0, 400):
        for x in range(max(0, r - 3), r + 120):
            allowance = max(5.0, 2 * math.sqrt(4.4 * r))
            if abs(x - (r + allowance)) < 1e-6:
                continue
            assert g.b6c_ok(x, r) == (x <= r + allowance), (x, r)
        assert g.b6c_ok(g.b6c_bound(r), r) and not g.b6c_ok(g.b6c_bound(r) + 1, r)


def _agg(tmp_path, name, acc_by_task, n_by_task, C, status_ok, base):
    n = sum(n_by_task.values())
    correct = sum(round(n_by_task[t] * acc_by_task[t]) for t in n_by_task)
    a = {"n_items": n, "base_score_0.8T_0.2C": base,
         "pass1": {"n": n, "accuracy_strict": round(correct / n, 4), "status_counts": {"ok": status_ok},
                   "by_task": {t: {"n": n_by_task[t], "acc": acc_by_task[t]} for t in n_by_task}},
         "pass2": {"judge": {"field_credit_strict": C}}}
    p = tmp_path / name
    p.write_text(json.dumps(a))
    return p


def test_dev_numbers_non_counting_base(tmp_path):
    nb = {"classification": 2000, "counting": 207, "object detection": 900}
    acc = {"classification": 0.3, "counting": 0.2657, "object detection": 0.1}
    p = _agg(tmp_path, "a.json", acc, nb, 0.7, 3075, 0.3)
    d = g.dev_numbers(p)
    assert d["T_nc"] == Fraction(600 + 90, 2900)
    assert d["base_nc"] == Fraction(4, 5) * Fraction(690, 2900) + Fraction(1, 5) * Fraction(7, 10)
    assert d["malformed"] == 32
    nb2 = {"classification": 2001, "counting": 206, "object detection": 900}
    with pytest.raises(g.Refused):                                         # the counting group must hold 207 items
        g.dev_numbers(_agg(tmp_path, "b.json", acc, nb2, 0.7, 3075, 0.3))


# --- B7, M1 validity -----------------------------------------------------------------------------------------------------
def test_b7_boundary_ci_and_validity():
    R = vec(200, 50, "c")
    X = vec(200, set(range(50)) | set(range(100, 110)), "c")              # +10 items: +5.0 points
    r = g.b7(X, R, True)
    assert r["cell"]["diff"] == Fraction(5, 100) and r["cell"]["ci95"][0] > 0 and r["passed"]
    X2 = vec(200, set(range(50)) | set(range(100, 109)), "c")             # +4.5
    assert not g.b7(X2, R, True)["passed"]
    X3 = vec(200, set(range(20, 50)) | set(range(100, 130)), "c")         # +5.0 points but a CI that crosses 0
    r3 = g.b7(X3, R, True)
    assert r3["cell"]["diff"] == Fraction(5, 100) and not r3["passed"]
    r4 = g.b7(X2, R, False)                                                # M1 not valid: reported only
    assert r4["passed"] and r4["gates"] is False and not r4["passed_if_gating"]


def test_b7_ci_lower_bound_exactly_zero_fails():
    # +5.0 points from 3 of 60 items: the 2.5% bootstrap quantile is a draw without any of them, i.e. exactly 0;
    # '> 0' is strict, so B7 fails (a '>= 0' bar would pass it)
    R = vec(60, 0, "c")
    X = vec(60, 3, "c")
    r = g.b7(X, R, True)
    assert r["cell"]["diff"] == Fraction(5, 100) and r["cell"]["ci95"][0] == 0
    assert not r["passed"] and not r["passed_if_gating"]


def _m1_rows_and_constants(tmp_path, n=40):
    """M1 rows of two entries with their pinned constant_baseline.json (e1's training mode 3, e2 without training
    records), as build_counting installs them."""
    rows, items = [], {}
    for j in range(n):
        ds = "e1" if j < n // 2 else "e2"
        ans = str(3 if j % 4 else 5) if ds == "e1" else str(2 + j % 3)
        ca = "3" if ds == "e1" else None
        rows.append({"id": f"c{j:05d}", "dataset_id": ds, "answer": ans, "task": f"counting | {ds}",
                     "constant_answer": ca, "constant_correct": ca is not None and ca == ans})
        items[rows[-1]["id"]] = {"dataset_id": ds, "answer": ans, "constant_answer": ca,
                                 "constant_correct": ca is not None and ca == ans}
    cb = {"rule": "per entry the modal count of its counting training records", "accuracy": 0.0,
          "per_entry": {"e1": {"answer": "3", "train_records": 9}, "e2": None}, "items": items}
    f = tmp_path / "m1set" / "constant_baseline.json"
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(cb))
    return rows, cb, f, {"M1_SET": "m1set", "M1_CONSTANT": f"{'0' * 64}  {f}"}


def test_m1_constants_come_from_the_pinned_training_record_baseline(tmp_path):
    rows, cb, f, pins = _m1_rows_and_constants(tmp_path)
    const = g.m1_constants(pins, rows)
    # e1: 3 of every 4 answers are 3 (the training mode), e2 has no constant: 0 (an in-sample mode would score e2 too)
    assert sum(const.values()) == 15 and all(const[r["id"]] == 0 for r in rows if r["dataset_id"] == "e2")
    good = {r["id"]: 1 for r in rows}
    assert g.m1_validity(good, const)["valid"]                             # rc5 right everywhere: valid
    assert not g.m1_validity(dict(const), const)["valid"]                  # rc5 = the constant: not valid
    for mutate in (lambda c: c["items"].pop(rows[0]["id"]),               # not the M1 items
                   lambda c: c["items"][rows[1]["id"]].update(constant_answer="4"),    # not its entry's constant
                   lambda c: c["items"][rows[1]["id"]].update(constant_correct=False),  # does not follow
                   lambda c: c["per_entry"].update(e2={"answer": "2"}),    # an entry constant the items do not use
                   lambda c: c["items"][rows[2]["id"]].update(answer="9")):            # not the M1 answer
        bad = json.loads(json.dumps(cb))
        mutate(bad)
        f.write_text(json.dumps(bad))
        with pytest.raises(g.Refused):
            g.m1_constants(pins, rows)
    f.write_text(json.dumps(cb))
    rows[3]["constant_answer"] = "5"                                       # the items file disagrees with the baseline
    with pytest.raises(g.Refused):
        g.m1_constants(pins, rows)


# --- B8, D6 ----------------------------------------------------------------------------------------------------------------
def test_b8_boundaries():
    P = vec(1000, 400, "p")
    ids = sorted(P)
    Pm = msv("P", vec(200, 100), creds(200, 100))
    V = vec(1000, set(range(400)) | set(range(500, 510)), "p")            # +1.0 T, CI lower > 0
    Vm = msv("V", vec(200, set(range(1, 100))), creds(200, 99))           # MSV-ID -0.5 on both passes
    r = g.b8(V, P, ids, Vm, Pm, keep_all(Pm))
    assert r["proxy_clause"] and r["msv_clause"] and r["passed"]
    V2 = vec(1000, set(range(400)) | set(range(500, 509)), "p")           # +0.9
    assert not g.b8(V2, P, ids, Vm, Pm, keep_all(Pm))["passed"]
    Vm2 = msv("V", vec(200, set(range(2, 100))), creds(200, 100))         # MSV-ID Pass 1 -1.0 < -0.5
    assert not g.b8(V, P, ids, Vm2, Pm, keep_all(Pm))["passed"]


def test_d6_trigger_boundary():
    R = vec(1930, 200, "x")
    ids = sorted(R)
    S = vec(1930, set(range(200)) | set(range(1000, 1019)), "x")          # +19/1930 < 1.0 point
    assert not g.d6_trigger(S, R, ids)["trigger"]
    S2 = vec(1930, set(range(200)) | set(range(1000, 1020)), "x")         # +20/1930 >= 1.0 point
    assert g.d6_trigger(S2, R, ids)["trigger"]


# --- the judge cache and the standing ruling ------------------------------------------------------------------------------
def _pair(tmp_path, name, rows):
    req, ver = tmp_path / f"req_{name}.jsonl", tmp_path / f"ver_{name}.jsonl"
    req.write_text("".join(json.dumps({"id": i, "prompt": p}) + "\n" for i, p, _ in rows))
    ver.write_text("".join(json.dumps({"id": i, "verdict": v}) + "\n" for i, _, v in rows))
    return req, ver


def test_cache_matches_eval_verdictcache_and_tracks_nulls(tmp_path):
    from eval.harness_replica.official_score import VerdictCache
    a = _pair(tmp_path, "a", [("1", "PA", 1), ("2", "PB", None), ("3", "PC", 0)])
    b = _pair(tmp_path, "b", [("1", "PA", 0), ("2", "PD", None)])
    c = g.Cache([a, b])
    vc = VerdictCache()
    for req, ver in (a, b):
        vc.add_files(req, ver)
    assert c.by_prompt == vc.by_prompt                                     # eval's semantics for judged prompts
    assert c.conflicts == 1
    assert c.judged_null("PB") and c.judged_null("PD") and not c.judged_null("PA") and not c.judged_null("PX")
    d = _pair(tmp_path, "d", [("9", "PB", 1)])
    assert not g.Cache([a, d]).judged_null("PB")                           # judged in another pair: not null
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "1", "verdict": 1}\n{"id": "2", "verd')
    with pytest.raises(g.Refused):
        g.Cache([(a[0], bad)])


# --- per-item scoring with the repo's own eval modules ----------------------------------------------------------------------
def _p1(ans):
    return json.dumps({"final_answer": ans, "rationale": "r"})


def test_score_pass1_judge_null_missing_and_grader(tmp_path):
    M = g.mods()
    rows = [{"id": f"q{j}", "task": "classification", "answer": "cat", "options": ["cat", "dog"],
             "question": "which?"} for j in range(4)]
    preds = [{"id": "q0", "raw": _p1("cat")}, {"id": "q1", "raw": _p1("dog")}, {"id": "q2", "raw": _p1("dog cat")},
             {"id": "q3", "raw": "[RESULT] " + _p1("cat"), "truncated": True}]
    x1 = M["parse_pass1"](preds[1]["raw"], M["key"], False)
    x2 = M["parse_pass1"](preds[2]["raw"], M["key"], False)
    p1, p2 = M["judge_prompt"](rows[1], x1), M["judge_prompt"](rows[2], x2)
    c = g.Cache([_pair(tmp_path, "s", [("a", p1, 1), ("b", p2, None)])])
    s = g.score_pass1(rows, preds, c, "t")
    assert s["c"] == {("q0", 0): 1, ("q1", 0): 1, ("q2", 0): 0, ("q3", 0): 1}
    assert s["judged_null"] == [("q2", 0)]                                 # unparsable after the retry: 0, listed
    assert s["truncated"] == 1 and s["grader_guard"] == 1 and s["grader_compliance"] == 1
    with pytest.raises(g.Refused):                                         # a prompt never judged refuses
        g.score_pass1(rows, preds, g.Cache([]), "t")
    with pytest.raises(g.Refused):                                         # every item row exactly once
        g.score_pass1(rows, preds[:3], c, "t")


def test_score_pass2_exact_credit():
    rows = [{"id": "m0", "metadata_gt": {"modality": "computed tomography"}},
            {"id": "m1", "metadata_gt": {"modality": "computed tomography"}}]
    preds = [{"id": "m0", "raw": json.dumps({"predicted_metadata": {"modality": "computed tomography"}})},
             {"id": "m1", "raw": json.dumps({"predicted_metadata": {"modality": "x-ray"}})}]
    s = g.score_pass2(rows, preds, "t")
    assert s["c"] == {("m0", 0): 1, ("m1", 0): 0} and s["ok"] == 2


def test_m1_side_exact_integer_rule(tmp_path, monkeypatch):
    rows = [{"id": f"c{j}", "task": "counting (cells)", "answer": j % 3, "dataset_id": "e1"} for j in range(6)]
    items = tmp_path / "m1set" / "items_f2.jsonl"
    items.parent.mkdir()
    items.write_text("".join(json.dumps(r) + "\n" for r in rows))
    root = tmp_path / "v95"
    pf = root / "runA" / "official_m1set" / "preds.jsonl"
    pf.parent.mkdir(parents=True)
    raws = [json.dumps({"final_answer": str(j % 3), "rationale": "x"}) if j < 4 else "no json" for j in range(6)]
    pf.write_text("".join(json.dumps({"id": f"c{j}", "raw": raws[j], "container": "json:final_answer_rationale"})
                          + "\n" for j in range(6)))
    M = dict(g.mods())
    M["read_items"] = lambda p: [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
    M["resolve"] = lambda p: Path(p)
    monkeypatch.setattr(g, "_MODS", M)
    pins = {"M1_SET": "m1set", "M1_ITEMS": f"{'0' * 64}  {items}"}
    s = g.m1_side(root, "runA", pins)
    assert s["c"] == {"c0": 1, "c1": 1, "c2": 1, "c3": 1, "c4": 0, "c5": 0}


# --- pins ----------------------------------------------------------------------------------------------------------------
def test_parse_pins_and_value_forms():
    pins, probs = g.parse_pins("# c\nA=1\nB=x y\nA=2\n bad line\n")
    assert pins == {"A": "2", "B": "x y"} and len(probs) == 2
    assert g.pin_value_problem("PLAN_COMMIT", "fixed", g.PLAN_COMMIT) is None
    assert g.pin_value_problem("PLAN_COMMIT", "fixed", "6924996") is not None
    assert g.pin_value_problem("CUTOFF_C1", "time", "2026-12-24T18:00:00+01:00") is None
    assert g.pin_value_problem("CUTOFF_C1", "time", "2026-12-24T19:00:00+01:00") is not None
    assert g.pin_value_problem("CUTOFF_C1", "time", "2026-12-24T18:00:00") is not None      # no offset
    ok = '2026-12-19 23:38 CET: "approve all your recommendations and start the runs asap"'
    assert g.pin_value_problem("APPROVAL", "text", ok) is None
    assert g.pin_value_problem("APPROVAL", "text", "approved") is not None
    f = g.fixed_file_pins()["R_T3_DEV_AGG"]
    assert g.pin_value_problem("R_T3_DEV_AGG", "file", f"{'a' * 64}  {f}") is None
    assert g.pin_value_problem("R_T3_DEV_AGG", "file", f"{'a' * 64}  /tmp/other.json") is not None
    assert g.pin_value_problem("M1_SET", "m1set", "none") is None


def _pin_world(tmp_path, monkeypatch):
    """Every pinned file as a small tmp file, git answered from a dict ('committed' files), the rule text fixed; returns
    write(values) that writes PINS.txt (TO_FILL unless given) and commits it, and the full set of valid values."""
    committed = {g.GATE_REL: Path(g.__file__).read_bytes(), g.JOB_REL: b"job\n"}
    pf = tmp_path / "PINS.txt"
    monkeypatch.setattr(g, "PINS_FILE", pf)
    monkeypatch.setattr(g, "JOB_COPY", tmp_path / "jobs" / "chain_v95_eval.sh")
    monkeypatch.setattr(g, "REPO", tmp_path)
    (tmp_path / "tools" / "v95").mkdir(parents=True)
    (tmp_path / "tools" / "v95" / "chain_v95_eval.sh").write_text("job\n")
    monkeypatch.setattr(g, "git_show", lambda rev, rel: committed.get(rel))

    def fake_git(*args, binary=False):
        return (0, g.EVAL_TREE + "\n") if args[0] == "rev-parse" else (0, "")
    monkeypatch.setattr(g, "_git", fake_git)
    monkeypatch.setattr(g, "plan_rules_text", lambda rev: "RULES\n")
    monkeypatch.setattr(g, "OG_FILE", Path(g.__file__))
    monkeypatch.setattr(g, "OG_SHA256", g.sha256_file(Path(g.__file__)))
    files = {}
    for k in g.fixed_file_pins():
        f = tmp_path / "files" / f"{k}.txt"
        f.parent.mkdir(exist_ok=True)
        f.write_text(k)
        files[k] = f
    monkeypatch.setattr(g, "fixed_file_pins", lambda: dict(files))
    chain_log = tmp_path / "files" / "chain_v95a.log"
    chain_log.write_text("log\n")
    judge = tmp_path / "hub" / "judge_snapshot"
    judge.mkdir(parents=True)
    (judge / "config.json").write_text("{}")
    vals = {"PINS_FORMAT": "v95-pins-1", "PLAN_DOC": g.PLAN_DOC, "PLAN_COMMIT": g.PLAN_COMMIT,
            "APPROVAL": '2026-12-19 23:38 CET: "approve all your recommendations and start the runs asap"',
            "RULES_TEXT_SHA256": g.sha256_text("RULES\n"), "GATE_SHA256": g.sha256_file(Path(g.__file__)),
            "EVAL_JOB_SHA256": g.sha256_text("job\n"), "OPTION_S_GATE_SHA256": g.OG_SHA256, "EVAL_TREE": g.EVAL_TREE,
            "TRANSCRIPTION_CHECK": "wf_test", "V94_DATA_SHA256": "1" * 64, "PROXY_IDS1_SHA256": "2" * 64,
            "PROXY_IDS2_SHA256": "3" * 64, "V95A_CHAIN_LOG": str(chain_log), "JUDGE_SNAPSHOT": str(judge)}
    for k, tm in g.CUTOFFS.items():
        vals[k] = tm.isoformat()
    for k, f in files.items():
        vals[k] = f"{g.sha256_file(f)}  {f}"
    for k, rel in g.CODE_PINS.items():                                    # fake git answers EVAL_TREE to rev-parse
        vals[k] = f"{g.EVAL_TREE}  {rel}"

    def write(values):
        pf.write_text("\n".join(f"{k}={values.get(k, g.TO_FILL)}" for k, _, _ in g.pin_specs()) + "\n")
        committed[g.PINS_REL] = pf.read_bytes()
    return write, vals, files, committed


def test_check_pins_refuses_unless_everything_matches(tmp_path, monkeypatch):
    write, vals, files, committed = _pin_world(tmp_path, monkeypatch)
    write(vals)
    assert g.check_pins(g.contexts_for("T3"))[1] == []
    assert g.check_pins(g.contexts_for("T2"))[1] == []
    # the candidate's own pins (C1: the v9.5 data and M1) are refused while TO_FILL
    probs = g.check_pins(g.contexts_for("C1"))[1]
    assert any("V95_DATA_SHA256" in p for p in probs) and any("M1_SET" in p for p in probs)
    # M1_SET=none: M1's file pins are not needed
    write({**vals, "M1_SET": "none"})
    probs = g.check_pins(g.contexts_for("C1"))[1]
    assert not any(k in p for p in probs for k in ("M1_ITEMS", "M1_CONSTANT", "M1_IMAGES_SHA256"))
    # V95_FREEZE_MANIFEST=none (v9.5 not frozen by the cutoff): the v9.5 data and chain pins are not needed
    write({**vals, "M1_SET": "none", "V95_FREEZE_MANIFEST": "none"})
    assert g.check_pins(g.contexts_for("C1"))[1] == []
    write({**vals, "V95_DATA_SHA256": "none"})                                # only the manifest pin may say none
    assert any("V95_DATA_SHA256" in p for p in g.check_pins(g.contexts_for("T3"))[1])
    write(vals)
    # the code the decisions read: a blob that differs, or an uncommitted change, refuses
    write({**vals, "CODE_TRAIN_REWARDS": f"{'f' * 40}  train/rewards.py"})
    assert any("CODE_TRAIN_REWARDS" in p and "stop and ask" in p for p in g.check_pins(g.contexts_for("T2"))[1])
    write({**vals, "CODE_GUARD": f"{g.EVAL_TREE}  data_engine/other.py"})     # the path is fixed by the gate
    assert any("CODE_GUARD" in p and "path must be" in p for p in g.check_pins(g.contexts_for("T2"))[1])
    write({k: v for k, v in vals.items() if k != "CODE_SOUP"})                # TO_FILL: needed everywhere
    assert any("CODE_SOUP" in p for p in g.check_pins(g.contexts_for("T2"))[1])
    write(vals)
    real_git = g._git

    def dirty_git(*a, binary=False):
        if a[0] == "status" and "package/wise.py" in a:
            return 0, " M package/wise.py\n"
        return real_git(*a, binary=binary)
    monkeypatch.setattr(g, "_git", dirty_git)
    assert any("package/wise.py has uncommitted changes" in p for p in g.check_pins(g.contexts_for("T3"))[1])
    monkeypatch.setattr(g, "_git", real_git)
    # dev_snapshot_eval.sh is pinned like every input file
    files["DEV_SNAPSHOT_EVAL"].write_text("edited")
    assert any("DEV_SNAPSHOT_EVAL" in p for p in g.check_pins(g.contexts_for("T3"))[1])
    files["DEV_SNAPSHOT_EVAL"].write_text("DEV_SNAPSHOT_EVAL")
    # a pinned file that changed
    files["R_T3_DEV_AGG"].write_text("changed")
    assert any("R_T3_DEV_AGG" in p and "sha256" in p for p in g.check_pins(g.contexts_for("T3"))[1])
    files["R_T3_DEV_AGG"].write_text("R_T3_DEV_AGG")
    # PINS.txt not as committed
    committed[g.PINS_REL] = b"other"
    assert any("committed" in p for p in g.check_pins(g.contexts_for("T3"))[1])
    write(vals)
    # the gate or the eval job is not the pinned one
    write({**vals, "GATE_SHA256": "f" * 64})
    assert any("GATE_SHA256" in p for p in g.check_pins(g.contexts_for("T3"))[1])
    write({**vals, "EVAL_JOB_SHA256": "f" * 64})
    assert any("eval job" in p for p in g.check_pins(g.contexts_for("T3"))[1])
    write(vals)
    (tmp_path / "jobs").mkdir()
    (tmp_path / "jobs" / "chain_v95_eval.sh").write_text("edited\n")             # the running copy differs
    assert any("eval job" in p for p in g.check_pins(g.contexts_for("T3"))[1])
    (tmp_path / "jobs" / "chain_v95_eval.sh").write_text("job\n")
    assert g.check_pins(g.contexts_for("T3"), require_job_copy=True)[1] == []
    # a cutoff or a fixed value that differs from the plan
    write({**vals, "CUTOFF_C1": "2026-12-25T18:00:00+01:00"})
    assert any("CUTOFF_C1" in p for p in g.check_pins(g.contexts_for("T3"))[1])
    write({**vals, "PLAN_COMMIT": "b19d7551971fc0f4ff70a618b2ca5e6e31903a81"})
    assert any("PLAN_COMMIT" in p for p in g.check_pins(g.contexts_for("T3"))[1])
    write({**vals, "UNKNOWN_KEY": "x"})
    write(vals)
    # a filled pin changed after a decision used it
    recs = {"G1": {"prelook": {"pins": {"TRANSCRIPTION_CHECK": "wf_other"}}}}
    assert any("never changes" in p for p in g.check_pins(g.contexts_for("T3"), recs)[1])
    recs = {"G1": {"prelook": {"pins": {"V95_DATA_SHA256": g.TO_FILL}}}}         # filling a TO_FILL pin is fine
    assert g.check_pins(g.contexts_for("T3"), recs)[1] == []
    # the rules changed on registry-v1 after the approval
    monkeypatch.setattr(g, "plan_rules_text", lambda rev: "RULES\n" if rev == g.PLAN_COMMIT else "CHANGED\n")
    assert any("rule changed" in p for p in g.check_pins(g.contexts_for("T3"))[1])
    # eval/ changed
    monkeypatch.setattr(g, "plan_rules_text", lambda rev: "RULES\n")
    monkeypatch.setattr(g, "_git", lambda *a, binary=False: (0, "f" * 40 + "\n") if a[0] == "rev-parse" else (0, ""))
    assert any("eval/" in p for p in g.check_pins(g.contexts_for("T3"))[1])


def test_check_pins_m1_files_and_images_digest(tmp_path, monkeypatch):
    write, vals, files, committed = _pin_world(tmp_path, monkeypatch)
    d = tmp_path / "msv" / "m1set"
    (d / "images" / "e1").mkdir(parents=True)
    rows = []
    for j in range(3):
        img = d / "images" / "e1" / f"{j}.jpg"
        img.write_bytes(bytes([j]) * 10)
        rows.append({"id": f"c{j}", "dataset_id": "e1", "answer": "1", "task": "counting | e1", "image": str(img)})
    items = d / "items_f2.jsonl"
    items.write_text("".join(json.dumps(r) + "\n" for r in rows))
    const = d / "constant_baseline.json"
    const.write_text("{}")
    digest = g.m1_images_digest(items)
    want = g.sha256_text("".join(sorted(f"images/e1/{j}.jpg\t{g.sha256_text(chr(j) * 10)}\n" for j in range(3))))
    assert digest == want
    m1 = {"M1_SET": "m1set", "M1_ITEMS": f"{g.sha256_file(items)}  {items}",
          "M1_CONSTANT": f"{g.sha256_file(const)}  {const}", "M1_IMAGES_SHA256": digest}
    write({**vals, **m1, "V95_FREEZE_MANIFEST": "none"})
    assert g.check_pins(g.contexts_for("C1"))[1] == []
    (d / "images" / "e1" / "1.jpg").write_bytes(b"changed")                   # an image changed after the pins
    assert any("M1_IMAGES_SHA256" in p for p in g.check_pins(g.contexts_for("M1"))[1])
    (d / "images" / "e1" / "1.jpg").write_bytes(bytes([1]) * 10)
    const.write_text('{"x": 1}')                                              # the constants changed
    assert any("M1_CONSTANT" in p for p in g.check_pins(g.contexts_for("M1"))[1])
    const.write_text("{}")
    outside = tmp_path / "elsewhere.jpg"
    outside.write_bytes(b"x")
    items.write_text(json.dumps({**rows[0], "image": str(outside)}) + "\n")
    with pytest.raises(g.Refused):
        g.m1_images_digest(items)


def test_unknown_pin_key_refused(tmp_path, monkeypatch):
    write, vals, files, committed = _pin_world(tmp_path, monkeypatch)
    write(vals)
    g.PINS_FILE.write_text(g.PINS_FILE.read_text() + "EXTRA_KEY=1\n")
    committed[g.PINS_REL] = g.PINS_FILE.read_bytes()
    assert any("unknown key EXTRA_KEY" in p for p in g.check_pins(g.contexts_for("T3"))[1])


def test_plan_rules_text_at_the_approved_commit_is_unchanged_on_the_branch():
    rc, _ = g._git("cat-file", "-e", f"{g.PLAN_COMMIT}^{{commit}}")
    if rc != 0:
        pytest.skip("the approved plan commit is not in this checkout")
    t = g.plan_rules_text(g.PLAN_COMMIT)
    assert "## 5. Decision rules" in t and "| B6 |" in t and "| B8 |" in t and "Decision times and cutoffs" in t
    assert "### 7.2 The v9.5 mix" in t and "## 8. Decisions for you" in t
    if g._git("rev-parse", "--verify", g.REF)[0] == 0:
        assert g.plan_rules_text(g.REF) == t


# --- order and timing ----------------------------------------------------------------------------------------------------
def T(s):
    return dt.datetime.fromisoformat(s).replace(tzinfo=CET)


def _exports(monkeypatch, times: dict):
    monkeypatch.setattr(g, "export_time", lambda run: times.get(run))


def test_c1_timing(monkeypatch):
    monkeypatch.setattr(g, "v95_freeze", lambda pins: ("frozen", T("2026-12-21T09:00"), "test"))
    runs = g.C1_RUNS
    _exports(monkeypatch, {r: T("2026-12-21T20:00") for r in runs})
    p = g.plan_candidate("C1", {}, {}, T("2026-12-21T21:00"))
    assert p["status"] == "GO" and p["ingredients"] == list(runs)
    _exports(monkeypatch, {r: T("2026-12-21T20:00") for r in runs[:3]})
    with pytest.raises(g.NotYet):                                          # three runs before the cutoff: wait
        g.plan_candidate("C1", {}, {}, T("2026-12-23T21:00"))
    p = g.plan_candidate("C1", {}, {}, T("2026-12-24T18:00"))
    assert p["status"] == "GO" and p["ingredients"] == list(runs[:3])
    _exports(monkeypatch, {**{r: T("2026-12-21T20:00") for r in runs[:3]}, runs[3]: T("2026-12-24T18:30")})
    p = g.plan_candidate("C1", {}, {}, T("2026-12-24T19:00"))             # the 4th export came after the cutoff
    assert p["ingredients"] == list(runs[:3])
    _exports(monkeypatch, {r: T("2026-12-21T20:00") for r in runs[:2]})
    assert g.plan_candidate("C1", {}, {}, T("2026-12-24T18:01"))["status"] == "ABANDONED"
    monkeypatch.setattr(g, "v95_freeze", lambda pins: ("frozen", T("2026-12-22T12:01"), "test"))
    _exports(monkeypatch, {r: T("2026-12-23T20:00") for r in runs})
    assert g.plan_candidate("C1", {}, {}, T("2026-12-24T00:00"))["status"] == "ABANDONED"   # frozen too late
    monkeypatch.setattr(g, "v95_freeze", lambda pins: ("frozen", T("2026-12-22T12:00"), "test"))
    assert g.plan_candidate("C1", {}, {}, T("2026-12-24T00:00"))["status"] == "GO"         # frozen at the cutoff
    # a freeze not pinned yet never abandons C1, whatever the time: it waits for the pins
    monkeypatch.setattr(g, "v95_freeze", lambda pins: ("unpinned", None, "not pinned"))
    for t in ("2026-12-22T11:59", "2026-12-22T12:00", "2026-12-24T19:00"):
        with pytest.raises(g.NotYet):
            g.plan_candidate("C1", {}, {}, T(t))
    # V95_FREEZE_MANIFEST=none: v9.5 was not frozen by the cutoff: ABANDONED from Tue 12:00 (F1 is decided then)
    monkeypatch.setattr(g, "v95_freeze", lambda pins: ("none", None, "none"))
    with pytest.raises(g.NotYet):
        g.plan_candidate("C1", {}, {}, T("2026-12-22T11:59"))
    assert g.plan_candidate("C1", {}, {}, T("2026-12-22T12:00"))["status"] == "ABANDONED"


def test_v95_freeze_states(tmp_path):
    assert g.v95_freeze({})[0] == "unpinned"
    assert g.v95_freeze({"V95_FREEZE_MANIFEST": f"{'0' * 64}  /x/F.json", "V95_DATA_SHA256": g.TO_FILL})[0] == "unpinned"
    assert g.v95_freeze({"V95_FREEZE_MANIFEST": "none"})[:2] == ("none", None)
    assert g.pin_value_problem("V95_FREEZE_MANIFEST", "vfile", "none") is None
    assert g.pin_value_problem("V95_CHAIN_SCRIPT", "vfile", "none") is not None


def rec(prelook_status, final_status=None, ingredients=None, at="2026-12-23T10:00"):
    """A candidate's records as the gate writes them (written_at ISO with offset); the final 30 min after the prelook."""
    t = T(at)
    r = {"prelook": {"status": prelook_status, "plan": {"ingredients": ingredients or []}, "written_at": g.iso(t)}}
    if final_status:
        r["final"] = {"status": final_status, "written_at": g.iso(t + dt.timedelta(minutes=30))}
    return r


def m8rec(trigger, at="2026-12-20T14:00"):
    return {"d6": {"trigger": trigger}, "written_at": g.iso(T(at))}


def test_f1_order(monkeypatch):
    _exports(monkeypatch, {g.F1_NEW: T("2026-12-20T08:15")})
    with pytest.raises(g.NotYet):
        g.plan_candidate("F1", {}, {}, T("2026-12-21T00:00"))              # before C1's decision
    with pytest.raises(g.NotYet):
        g.plan_candidate("F1", {"C1": rec("LOOK_AUTHORIZED")}, {}, T("2026-12-21T00:00"))
    with pytest.raises(g.NotYet):
        g.plan_candidate("F1", {"C1": rec("LOOK_AUTHORIZED", "ADOPTED")}, {}, T("2026-12-21T00:00"))
    for c1 in (rec("NOT_ADOPTED"), rec("ABANDONED"), rec("LOOK_AUTHORIZED", "NOT_ADOPTED")):
        p = g.plan_candidate("F1", {"C1": c1}, {}, T("2026-12-21T00:00"))
        assert p["status"] == "GO" and p["ingredients"] == [*g.RC5_T3_RUNS, g.F1_NEW]
    _exports(monkeypatch, {})
    assert g.plan_candidate("F1", {"C1": rec("ABANDONED")}, {}, T("2026-12-21T00:00"))["status"] == "ABANDONED"


def test_g1_timing(monkeypatch):
    d2, d3 = g.G1_NEW
    _exports(monkeypatch, {d2: T("2026-12-20T09:00"), d3: T("2026-12-20T19:45")})
    p = g.plan_candidate("G1", {}, {}, T("2026-12-20T21:00"))
    assert p["status"] == "GO" and p["ingredients"] == [g.RC5_T2, d2, d3]
    _exports(monkeypatch, {d2: T("2026-12-20T09:00")})
    with pytest.raises(g.NotYet):
        g.plan_candidate("G1", {}, {}, T("2026-12-23T17:59"))
    p = g.plan_candidate("G1", {}, {}, T("2026-12-23T18:00"))
    assert p["status"] == "GO" and p["ingredients"] == [g.RC5_T2, d2]
    _exports(monkeypatch, {})
    assert g.plan_candidate("G1", {}, {}, T("2026-12-23T18:00"))["status"] == "ABANDONED"


def test_g5_timing_and_comparator(monkeypatch):
    d4, d5 = g.G5_NEW
    g1_ings = [g.RC5_T2, *g.G1_NEW]
    with pytest.raises(g.NotYet):
        g.plan_candidate("G5", {}, {}, T("2026-12-24T00:00"))
    _exports(monkeypatch, {d4: T("2026-12-24T10:00"), d5: T("2026-12-24T20:00")})
    p = g.plan_candidate("G5", {"G1": rec("LOOK_AUTHORIZED", "ADOPTED", g1_ings)}, {}, T("2026-12-24T21:00"))
    assert p["status"] == "GO" and p["ingredients"] == [*g1_ings, d4, d5] and p["R"] == g.G1_SOUP
    p = g.plan_candidate("G5", {"G1": rec("NOT_ADOPTED", None, g1_ings)}, {}, T("2026-12-24T21:00"))
    assert p["R"] == g.RC5_T2
    assert g.plan_candidate("G5", {"G1": rec("ABANDONED")}, {}, T("2026-12-24T21:00"))["status"] == "ABANDONED"
    _exports(monkeypatch, {d4: T("2026-12-24T10:00"), d5: T("2026-12-25T12:00")})
    assert g.plan_candidate("G5", {"G1": rec("NOT_ADOPTED", None, g1_ings)}, {},
                            T("2026-12-25T12:30"))["status"] == "ABANDONED"   # _d5 not before Fri 12:00
    _exports(monkeypatch, {d5: T("2026-12-24T20:00")})
    assert g.plan_candidate("G5", {"G1": rec("NOT_ADOPTED", None, g1_ings)}, {},
                            T("2026-12-24T21:00"))["status"] == "ABANDONED"   # _d4 missing


def test_v_order_parent_and_deadline():
    g1a, g1n = rec("LOOK_AUTHORIZED", "ADOPTED", at="2026-12-21T10:00"), rec("NOT_ADOPTED", at="2026-12-21T10:00")
    g5a, g5n = rec("LOOK_AUTHORIZED", "ADOPTED", at="2026-12-23T10:00"), rec("ABANDONED", at="2026-12-23T10:00")
    yes, no = m8rec(True), m8rec(False)
    t = T("2026-12-25T13:00")
    with pytest.raises(g.NotYet):
        g.plan_candidate("V", {"G1": g1a}, {}, t)                          # G5 not decided yet
    with pytest.raises(g.NotYet):
        g.plan_candidate("V", {"G1": g1a, "G5": g5n}, {}, t)               # no M8 record
    assert g.plan_candidate("V", {"G1": g1a, "G5": g5n, "M8": no}, {}, t)["status"] == "NOT_BUILT"
    assert g.plan_candidate("V", {"G1": g1n, "G5": g5n, "M8": yes}, {}, t)["status"] == "NOT_BUILT"
    p = g.plan_candidate("V", {"G1": g1a, "G5": g5n, "M8": yes}, {}, t)
    assert p["status"] == "GO" and p["parent"] == g.G1_SOUP and p["decision_time"] == T("2026-12-23T10:00")
    p = g.plan_candidate("V", {"G1": g1n, "G5": g5a, "M8": yes}, {}, t)
    assert p["parent"] == g.G5_SOUP and p["decision_time"] == T("2026-12-23T10:30")    # G5's final record
    p = g.plan_candidate("V", {"G1": g1a, "G5": g5n, "M8": m8rec(True, "2026-12-24T09:00")}, {}, t)
    assert p["status"] == "GO" and p["decision_time"] == T("2026-12-24T09:00")         # M8's record came last
    late = T("2026-12-25T18:01")
    # V is decided by Fri Dec 25 18:00 at the latest (plan 4.2, 4.3): its prelook must start by then. Every record early
    # and a GO at 13:00 do not help a prelook that starts after 18:00: ABANDONED (recorded by that prelook)
    p = g.plan_candidate("V", {"G1": g1a, "G5": g5n, "M8": yes}, {}, T("2026-12-25T18:00"))
    assert p["status"] == "GO" and p["decision_time"] == T("2026-12-23T10:00")         # at 18:00 exactly: still GO
    p = g.plan_candidate("V", {"G1": g1a, "G5": g5n, "M8": yes}, {}, late)
    assert p["status"] == "ABANDONED" and "prelook" in p["why"] and p["decision_time"] == T("2026-12-23T10:00")
    p = g.plan_candidate("V", {"G1": g1n, "G5": g5a, "M8": yes}, {}, T("2026-12-26T09:00"))
    assert p["status"] == "ABANDONED"
    # NOT BUILT holds at any time (the records say V is never built: M8 did not trigger, or no soup was adopted)
    assert g.plan_candidate("V", {"G1": g1a, "G5": g5n, "M8": no}, {}, late)["status"] == "NOT_BUILT"
    assert g.plan_candidate("V", {"G1": g1n, "G5": g5n, "M8": yes}, {}, late)["status"] == "NOT_BUILT"
    # a record stamped after the deadline (clock skew) abandons V even if the prelook's clock is still before it
    skew = rec("ABANDONED", at="2026-12-25T18:02")
    assert g.plan_candidate("V", {"G1": g1a, "G5": skew, "M8": yes}, {}, T("2026-12-25T17:59"))["status"] == "ABANDONED"
    # a prerequisite recorded after the deadline, or still missing after it: ABANDONED (V never waits for ever)
    g5_late = rec("ABANDONED", at="2026-12-25T18:05")
    assert g.plan_candidate("V", {"G1": g1a, "G5": g5_late, "M8": yes}, {}, late)["status"] == "ABANDONED"
    assert g.plan_candidate("V", {"G1": g1a, "G5": g5n, "M8": m8rec(True, "2026-12-25T18:30")}, {},
                            T("2026-12-25T19:00"))["status"] == "ABANDONED"
    assert g.plan_candidate("V", {"G1": g1a, "G5": g5n}, {}, late)["status"] == "ABANDONED"
    assert g.plan_candidate("V", {"G1": g1a, "M8": yes}, {}, late)["status"] == "ABANDONED"       # no G5 record
    g5_noon = rec("ABANDONED", at="2026-12-25T12:10")          # D7 runs never exported: G5 recorded at its cutoff
    p = g.plan_candidate("V", {"G1": g1a, "G5": g5_noon, "M8": yes}, {}, T("2026-12-25T12:20"))
    assert p["status"] == "GO" and p["decision_time"] == T("2026-12-25T12:10")
    with pytest.raises(g.Refused):                                         # a record without its time
        g.plan_candidate("V", {"G1": g1a, "G5": g5n, "M8": {"d6": {"trigger": True}}}, {}, t)


# --- whole decisions on a synthetic world (prelook, the logged look, final) --------------------------------------------------
class World:
    """Synthetic sides for every run; every bar passes unless a test mutates a side."""

    def __init__(self):
        self.msv, self.proxy, self.new, self.m1 = {}, {}, {}, {}
        self.ids = [f"x{j:05d}" for j in range(2000)]

    def put(self, run, msv_k=(50, 50), proxy_k=1000, new_k=60, m1_k=None):
        self.msv[run] = msv(run, vec(100, msv_k[0]), creds(100, msv_k[1]))
        self.proxy[run] = {"run": run, "set": "unseen_v92", "p1": vec(2000, proxy_k, "x"), "truncated": 0,
                           "grader_guard": 0, "grader_compliance": 0}
        s5 = {"run": run, "set": "new_v9_ext5", "truncated": 0, "grader_guard": 0, "grader_compliance": 0}
        p1 = {("new_v9_ext5", *k): v for k, v in vec(100, new_k).items()}
        self.new[run] = {"run": run, "p1": p1, "sides": [s5]}
        if m1_k is not None:
            self.m1[run] = {"run": run, "set": "m1", "c": {k[0]: v for k, v in vec(200, m1_k, "c").items()},
                            "rows": [{"id": f"c{j:05d}", "dataset_id": "e", "answer": 1} for j in range(200)],
                            "truncated": 0, "grader_guard": 0, "grader_compliance": 0}


def _world(monkeypatch, tmp_path, w: World, now_t, exports, pins_extra=None):
    monkeypatch.setattr(g, "BOOT", 400)          # decision flow, not CI precision (the bar tests use 4,000 draws)
    monkeypatch.setattr(g, "GATE_DIR", tmp_path / "gate")
    monkeypatch.setattr(g, "DEV_SCORES", tmp_path / "dev_scores")
    monkeypatch.setattr(g, "DEV_ACCESS_LOG", tmp_path / "dev_access.log")
    monkeypatch.setattr(g, "LOGS", tmp_path / "logs")
    (tmp_path / "dev_scores").mkdir(exist_ok=True)
    (tmp_path / "logs").mkdir(exist_ok=True)
    pins = {"M1_SET": "m1set", "V95_FREEZE_MANIFEST": f"{'0' * 64}  /x/FREEZE_MANIFEST.json",
            "STOCK_9B_SNAPSHOT": "/x/stock", **(pins_extra or {})}
    monkeypatch.setattr(g, "require_pins", lambda *a, **k: pins)
    monkeypatch.setattr(g, "plan_rules_text", lambda rev: "RULES\n")
    monkeypatch.setattr(g, "gate_id", lambda pins: {"sha256": "0" * 64, "pins_commit": "c" * 40})
    monkeypatch.setattr(g, "soup_check", lambda soup, ings: {"soup": soup, "ingredients": ings})
    monkeypatch.setattr(g, "wise_check", lambda parent, stock: {"parent": parent})
    monkeypatch.setattr(g, "chain_ok", lambda *a, **k: {})
    monkeypatch.setattr(g, "added_datasets", lambda *a: [])
    monkeypatch.setattr(g, "v95_freeze", lambda pins: ("frozen", T("2026-12-21T09:00"), "test"))
    monkeypatch.setattr(g, "m1_constants", lambda pins, rows: {r["id"]: 0 for r in rows})
    monkeypatch.setattr(g, "m1_timing", lambda pins: {"m1_installed_at": T("2026-12-20T01:02"),
                                                      "first_v95_launch": T("2026-12-20T12:00")})
    monkeypatch.setattr(g, "proxy_ids", lambda manifests, pins: (w.ids, [], {}))
    monkeypatch.setattr(g, "msv_keep", lambda ref: {"p1": sorted(ref["p1"]), "p2": sorted(ref["p2"]), "excluded": {}})
    monkeypatch.setattr(g, "now", lambda: now_t[0])
    monkeypatch.setattr(g, "slice_info", lambda set_name: {f"{p}{j:05d}": {"modality": "ct", "task": "classification",
                                                                          "pathology": j % 2 == 0, "spider": j % 3 == 0}
                                                           for p in ("i", "x", "m") for j in range(2000)})
    _exports(monkeypatch, exports)

    class FakeSides:
        def __init__(self, pins):
            self.G = type("C", (), {"conflicts": 0, "files": []})()

        def msv(self, run):
            return w.msv[run]

        def proxy(self, run):
            return w.proxy[run]

        def new(self, run):
            return w.new[run]

        def m1(self, run):
            return w.m1[run]
    monkeypatch.setattr(g, "Sides", FakeSides)


def _decide(cand, phase):
    a = g.build_parser().parse_args(["decide", "--candidate", cand, "--phase", phase])
    return g.cmd_decide(a)


def _look(tmp_path, cand, run, at: dt.datetime, rc=0, write=True):
    """What the eval job does for an authorized look, at the fake time `at`: START line, dev_snapshot_eval.sh's
    aggregate (mtime `at` + 5 min), END line (`at` + 10 min); the job writes CET wall-clock times without an offset."""
    pre = tmp_path / "gate" / cand / "prelook.json"
    log = tmp_path / "dev_access.log"
    ts = [(at + dt.timedelta(minutes=m)).astimezone(CET).strftime("%Y-%m-%dT%H:%M:%S") for m in (0, 10)]
    with open(log, "a") as f:
        f.write(f"{ts[0]}\ttools/v95/chain_v95_eval.sh\tV95-DEV-LOOK-START cand={cand} run={run} "
                f"prelook_sha256={g.sha256_file(pre)}\n")
    agg = tmp_path / "dev_scores" / f"{run}{g.DEV_TAG}.json"
    if write:
        agg.write_text(json.dumps({"run": run + g.DEV_TAG}))
        mt = (at + dt.timedelta(minutes=5)).timestamp()
        os.utime(agg, (mt, mt))
    with open(log, "a") as f:
        f.write(f"{ts[1]}\ttools/v95/chain_v95_eval.sh\tV95-DEV-LOOK-END cand={cand} run={run} rc={rc} "
                f"aggregate_sha256={g.sha256_file(agg) if agg.exists() else ''}\n")
    return agg


def _dev(monkeypatch, tmp_path, nums: dict):
    """option_s_gate's dev checks stubbed; B6's numbers per run from nums; rc5's aggregates as small tmp files."""
    def og_call(name, *args, **kw):
        if name == "dev_side":
            return {"run": args[0], "file": str(args[1]), "scored_at": None, "carried_code": {}}
        if name == "same_dev_basis":
            return None
        if name == "dev_code_check":
            return {"comparisons": {k: {"runs": v} for k, v in args[0].items()}}
        raise AssertionError(name)
    monkeypatch.setattr(g, "og_call", og_call)
    monkeypatch.setattr(g, "og", lambda: type("OG", (), {"FACT_JUDGE_VERSION": {}})())
    monkeypatch.setattr(g, "dev_numbers", lambda p: {**nums[Path(p).name.split("@")[0]], "file": str(p),
                                                    "sha256": g.sha256_file(Path(p))})
    f = g.fixed_file_pins()
    rd = tmp_path / "rc5_dev"
    rd.mkdir(exist_ok=True)
    for r in (g.RC5_T3, g.RC5_T2):
        (rd / f"{r}{g.DEV_TAG}.json").write_text(r)
    monkeypatch.setattr(g, "fixed_file_pins", lambda: {**f, "R_T3_DEV_AGG": rd / f"{g.RC5_T3}{g.DEV_TAG}.json",
                                                       "R_T2_DEV_AGG": rd / f"{g.RC5_T2}{g.DEV_TAG}.json"})


def _t3_world(m1_k=60):
    w = World()
    for r in (g.RC5_T3, *g.RC5_T3_RUNS, g.F1_NEW, *g.C1_RUNS):
        w.put(r, m1_k=50 if r == g.RC5_T3 else None)
    w.put(g.RC5_T3, m1_k=50)
    w.put(g.C1_SOUP, proxy_k=1000, m1_k=m1_k)
    w.put(g.F1_SOUP, proxy_k=1000)
    return w


def test_c1_full_decision_and_each_candidate_once(tmp_path, monkeypatch):
    w = _t3_world()
    w.m1[g.RC5_T3]["c"] = {k[0]: v for k, v in vec(200, set(range(20)) | set(range(100, 150)), "c").items()}
    w.m1[g.C1_SOUP]["c"] = {k[0]: v for k, v in vec(200, set(range(20)) | set(range(100, 170)), "c").items()}
    now_t = [T("2026-12-21T21:00")]
    _world(monkeypatch, tmp_path, w, now_t, {r: T("2026-12-21T20:00") for r in g.C1_RUNS})
    monkeypatch.setattr(g, "m1_validity", lambda c, const: {"valid": True, "cell": None})
    assert _decide("C1", "prelook") == 0
    pre = json.loads((tmp_path / "gate" / "C1" / "prelook.json").read_text())
    assert pre["status"] == "LOOK_AUTHORIZED" and set(pre["bars"]) == {"B1", "B2", "B3", "B4", "B5", "B7"}
    assert pre["plan"]["ingredients"] == list(g.C1_RUNS) and pre["bars"]["B5"]["truncated_also_over"]
    assert pre["bars"]["B7"]["m1_timing"]["first_v95_launch"] == g.iso(T("2026-12-20T12:00"))
    assert "STATUS: LOOK_AUTHORIZED" in (tmp_path / "gate" / "C1" / "prelook.txt").read_text()
    assert _decide("C1", "prelook") == 2                                   # decided once
    assert _decide("C1", "final") == 2                                     # no look taken yet: refused
    _look(tmp_path, "C1", g.C1_SOUP, T("2026-12-21T21:10"))
    _dev(monkeypatch, tmp_path, {g.C1_SOUP: dev("0.40", "0.39", 40), g.RC5_T3: dev("0.3841", "0.3851", 32)})
    now_t[0] = T("2026-12-21T21:30")
    assert _decide("C1", "final") == 0
    fin = json.loads((tmp_path / "gate" / "C1" / "final.json").read_text())
    assert fin["status"] == "ADOPTED" and fin["bars"]["B6"]["c"]["bound"] == 55
    assert _decide("C1", "final") == 2
    assert _decide("F1", "prelook") == 2                                   # C1 adopted: F1 is never decided


def test_c1_final_fails_at_the_dev_look(tmp_path, monkeypatch):
    w = _t3_world()
    w.m1[g.RC5_T3]["c"] = {k[0]: v for k, v in vec(200, 50, "c").items()}
    w.m1[g.C1_SOUP]["c"] = {k[0]: v for k, v in vec(200, 80, "c").items()}
    now_t = [T("2026-12-24T18:30")]                                        # decided at the cutoff (4 runs by then)
    _world(monkeypatch, tmp_path, w, now_t, {r: T("2026-12-24T17:00") for r in g.C1_RUNS})
    monkeypatch.setattr(g, "m1_validity", lambda c, const: {"valid": True, "cell": None})
    assert _decide("C1", "prelook") == 0
    _look(tmp_path, "C1", g.C1_SOUP, T("2026-12-24T18:40"))
    _dev(monkeypatch, tmp_path, {g.C1_SOUP: dev("0.3600", "0.3851", 32), g.RC5_T3: dev("0.3841", "0.3851", 32)})
    now_t[0] = T("2026-12-24T19:00")
    assert _decide("C1", "final") == 10
    assert json.loads((tmp_path / "gate" / "C1" / "final.json").read_text())["status"] == "NOT_ADOPTED"


@pytest.mark.parametrize("bar,mutate", [
    ("B1", lambda w: w.msv.__setitem__(g.C1_SOUP, msv(g.C1_SOUP, vec(100, 48), creds(100, 50)))),
    ("B2", lambda w: w.put(g.C1_SOUP, new_k=57, m1_k=80) or None),
    ("B3", lambda w: w.proxy[g.C1_SOUP].__setitem__("p1", vec(2000, 973, "x"))),
    ("B5", lambda w: w.proxy[g.C1_SOUP].__setitem__("truncated", 1)),
    ("B7", lambda w: w.m1[g.C1_SOUP].__setitem__("c", {k[0]: v for k, v in vec(200, 55, "c").items()})),
])
def test_c1_each_bar_can_fail_before_the_look(tmp_path, monkeypatch, bar, mutate):
    w = _t3_world(m1_k=80)
    w.m1[g.RC5_T3]["c"] = {k[0]: v for k, v in vec(200, 50, "c").items()}
    w.m1[g.C1_SOUP]["c"] = {k[0]: v for k, v in vec(200, 80, "c").items()}
    mutate(w)
    _world(monkeypatch, tmp_path, w, [T("2026-12-22T09:00")], {r: T("2026-12-22T08:00") for r in g.C1_RUNS})
    monkeypatch.setattr(g, "m1_validity", lambda c, const: {"valid": True, "cell": None})
    assert _decide("C1", "prelook") == 10
    pre = json.loads((tmp_path / "gate" / "C1" / "prelook.json").read_text())
    assert pre["status"] == "NOT_ADOPTED" and not pre["bars"][bar]["passed"]
    assert not (tmp_path / "gate" / "C1" / "final.json").exists()


def test_c1_b4_fails_when_the_soup_is_below_its_best_run(tmp_path, monkeypatch):
    w = _t3_world(m1_k=80)
    w.m1[g.RC5_T3]["c"] = {k[0]: v for k, v in vec(200, 50, "c").items()}
    w.m1[g.C1_SOUP]["c"] = {k[0]: v for k, v in vec(200, 80, "c").items()}
    w.proxy[g.C1_RUNS[3]]["p1"] = vec(2000, 1060, "x")                     # one run far above the soup
    _world(monkeypatch, tmp_path, w, [T("2026-12-22T09:00")], {r: T("2026-12-22T08:00") for r in g.C1_RUNS})
    monkeypatch.setattr(g, "m1_validity", lambda c, const: {"valid": True, "cell": None})
    assert _decide("C1", "prelook") == 10
    pre = json.loads((tmp_path / "gate" / "C1" / "prelook.json").read_text())
    assert not pre["bars"]["B4"]["passed"]


def test_c1_m1_invalid_makes_b7_reported(tmp_path, monkeypatch):
    w = _t3_world(m1_k=50)
    _world(monkeypatch, tmp_path, w, [T("2026-12-22T09:00")], {r: T("2026-12-22T08:00") for r in g.C1_RUNS})
    monkeypatch.setattr(g, "m1_validity", lambda c, const: {"valid": False, "cell": None})
    assert _decide("C1", "prelook") == 0                                   # B7 would fail, but only reported
    pre = json.loads((tmp_path / "gate" / "C1" / "prelook.json").read_text())
    assert pre["bars"]["B7"]["gates"] is False and pre["bars"]["B7"]["passed_if_gating"] is False


def test_f1_after_c1_abandoned_and_b3_ci(tmp_path, monkeypatch):
    w = _t3_world()
    _world(monkeypatch, tmp_path, w, [T("2026-12-24T18:30")], {g.F1_NEW: T("2026-12-20T08:15")})
    assert _decide("C1", "prelook") == 10                                  # no v9.5 export by the cutoff: ABANDONED
    assert json.loads((tmp_path / "gate" / "C1" / "prelook.json").read_text())["status"] == "ABANDONED"
    X = dict(w.proxy[g.RC5_T3]["p1"])                                      # mean 0, wide CI: F1's B3 fails
    keys = list(X)
    for k in keys[800:1200]:
        X[k] = 1 - X[k]
    w.proxy[g.F1_SOUP]["p1"] = X
    assert _decide("F1", "prelook") == 10
    pre = json.loads((tmp_path / "gate" / "F1" / "prelook.json").read_text())
    assert not pre["bars"]["B3"]["passed"] and pre["plan"]["ingredients"] == [*g.RC5_T3_RUNS, g.F1_NEW]


def test_g1_g5_v_order_with_rc5_bars(tmp_path, monkeypatch):
    w = World()
    for r in (g.RC5_T2, *g.G1_NEW, *g.G5_NEW, g.G1_SOUP, g.G5_SOUP):
        w.put(r)
    w.put(g.V_RUN, proxy_k=1040)
    now_t = [T("2026-12-20T21:00")]
    ex = {g.G1_NEW[0]: T("2026-12-20T09:00"), g.G1_NEW[1]: T("2026-12-20T19:45")}
    _world(monkeypatch, tmp_path, w, now_t, ex)
    assert _decide("G1", "prelook") == 0
    pre = json.loads((tmp_path / "gate" / "G1" / "prelook.json").read_text())
    assert pre["bars"]["B3"]["gates"] is False and pre["bars"]["B4"]["gates"] is False
    assert pre["plan"]["ingredients"] == [g.RC5_T2, *g.G1_NEW]
    _look(tmp_path, "G1", g.G1_SOUP, T("2026-12-20T21:10"))
    nums = {g.G1_SOUP: dev("0.40", "0.40", 2), g.RC5_T2: dev("0.39", "0.39", 0), g.V_RUN: dev("0.40", "0.40", 2)}
    _dev(monkeypatch, tmp_path, nums)
    now_t[0] = T("2026-12-20T21:30")
    assert _decide("G1", "final") == 0                                     # ADOPTED
    # G5: R = G1 (adopted); B1, B2 also against rc5
    _exports(monkeypatch, {**ex, g.G5_NEW[0]: T("2026-12-22T01:00"), g.G5_NEW[1]: T("2026-12-22T04:00")})
    now_t[0] = T("2026-12-22T06:00")
    w.msv[g.G5_SOUP] = msv(g.G5_SOUP, vec(100, 48), creds(100, 50))        # 2 points below G1 and rc5 on MSV-ID
    assert _decide("G5", "prelook") == 10
    pre = json.loads((tmp_path / "gate" / "G5" / "prelook.json").read_text())
    assert pre["R"] == g.G1_SOUP and {"B1_vs_rc5", "B2_vs_rc5"} <= set(pre["bars"])
    assert not pre["bars"]["B1"]["passed"] and not pre["bars"]["B1_vs_rc5"]["passed"]
    assert pre["plan"]["ingredients"] == [g.RC5_T2, *g.G1_NEW, *g.G5_NEW]
    # V: parent G1 (G5 not adopted); it needs M8's record
    now_t[0] = T("2026-12-22T06:30")
    assert _decide("V", "prelook") == 2                                    # no M8 record yet: refused (not yet)
    m8 = tmp_path / "gate" / f"M8_{g.M8_LABEL}" / "m8.json"
    m8.parent.mkdir(parents=True)
    m8.write_text(json.dumps(m8rec(True)))
    assert _decide("V", "prelook") == 0
    pre = json.loads((tmp_path / "gate" / "V" / "prelook.json").read_text())
    assert pre["R"] == g.G1_SOUP and pre["bars"]["B8"]["passed"] and "B4" not in pre["bars"]
    assert {"B1", "B1_vs_rc5", "B2", "B2_vs_rc5", "B3", "B5", "B8"} == set(pre["bars"])
    assert pre["plan"]["decision_time"] == g.iso(T("2026-12-22T06:00"))    # right after G5's record
    _look(tmp_path, "V", g.V_RUN, T("2026-12-22T06:40"))
    now_t[0] = T("2026-12-22T07:00")
    assert _decide("V", "final") == 0
    fin = json.loads((tmp_path / "gate" / "V" / "final.json").read_text())
    assert fin["status"] == "ADOPTED" and set(fin["bars"]) == {"B6", "B6_vs_rc5"}
    assert fin["bars"]["B6"]["c"]["bound"] == g.b6c_bound(2) and fin["bars"]["B6_vs_rc5"]["c"]["bound"] == 5


def test_v_final_refuses_when_its_parent_look_changed(tmp_path, monkeypatch):
    w = World()
    for r in (g.RC5_T2, *g.G1_NEW, g.G1_SOUP):
        w.put(r)
    w.put(g.V_RUN, proxy_k=1040)
    now_t = [T("2026-12-20T21:00")]
    _world(monkeypatch, tmp_path, w, now_t, {g.G1_NEW[0]: T("2026-12-20T09:00"), g.G1_NEW[1]: T("2026-12-20T19:45")})
    assert _decide("G1", "prelook") == 0
    agg = _look(tmp_path, "G1", g.G1_SOUP, T("2026-12-20T21:10"))
    _dev(monkeypatch, tmp_path, {g.G1_SOUP: dev("0.40", "0.40", 2), g.RC5_T2: dev("0.39", "0.39", 0),
                                 g.V_RUN: dev("0.40", "0.40", 2)})
    now_t[0] = T("2026-12-20T21:30")
    assert _decide("G1", "final") == 0
    d = tmp_path / "gate"
    (d / "G5").mkdir()
    (d / "G5" / "prelook.json").write_text(json.dumps({"status": "ABANDONED", "plan": {},
                                                       "written_at": g.iso(T("2026-12-25T12:10"))}))
    (d / f"M8_{g.M8_LABEL}").mkdir()
    (d / f"M8_{g.M8_LABEL}" / "m8.json").write_text(json.dumps(m8rec(True)))
    now_t[0] = T("2026-12-25T12:20")
    assert _decide("V", "prelook") == 0
    _look(tmp_path, "V", g.V_RUN, T("2026-12-25T12:30"))
    agg.write_text("rewritten")                                            # G1's dev aggregate is not what G1 read
    now_t[0] = T("2026-12-25T13:00")
    assert _decide("V", "final") == 2


def test_b8_fails_without_a_proxy_gain(tmp_path, monkeypatch):
    w = World()
    for r in (g.RC5_T2, *g.G1_NEW, g.G1_SOUP, g.V_RUN):
        w.put(r)
    _world(monkeypatch, tmp_path, w, [T("2026-12-25T13:00")], {})
    d = tmp_path / "gate"
    for c, body in (("G1", {"status": "LOOK_AUTHORIZED", "plan": {"ingredients": [g.RC5_T2, *g.G1_NEW]},
                            "written_at": g.iso(T("2026-12-21T10:00"))}),
                    ("G5", {"status": "ABANDONED", "plan": {}, "written_at": g.iso(T("2026-12-25T12:10"))})):
        (d / c).mkdir(parents=True)
        (d / c / "prelook.json").write_text(json.dumps(body))
    (d / "G1" / "final.json").write_text(json.dumps({"status": "ADOPTED", "written_at": g.iso(T("2026-12-21T10:30"))}))
    (d / f"M8_{g.M8_LABEL}").mkdir()
    (d / f"M8_{g.M8_LABEL}" / "m8.json").write_text(json.dumps(m8rec(True)))
    assert _decide("V", "prelook") == 10
    assert not json.loads((d / "V" / "prelook.json").read_text())["bars"]["B8"]["passed"]


@pytest.mark.parametrize("problem", ["ok", "no_end", "two_starts", "bad_rc", "wrong_sha", "look_before_prelook"])
def test_final_refuses_a_look_not_logged_as_authorized(tmp_path, monkeypatch, problem):
    w = World()
    for r in (g.RC5_T2, *g.G1_NEW, g.G1_SOUP):
        w.put(r)
    now_t = [T("2026-12-20T21:40") if problem == "look_before_prelook" else T("2026-12-20T21:00")]
    _world(monkeypatch, tmp_path, w, now_t, {g.G1_NEW[0]: T("2026-12-20T09:00"), g.G1_NEW[1]: T("2026-12-20T19:45")})
    assert _decide("G1", "prelook") == 0
    _dev(monkeypatch, tmp_path, {g.G1_SOUP: dev("0.40", "0.40", 2), g.RC5_T2: dev("0.39", "0.39", 0)})
    agg = _look(tmp_path, "G1", g.G1_SOUP, T("2026-12-20T21:10"), rc=1 if problem == "bad_rc" else 0)
    log = tmp_path / "dev_access.log"
    lines = log.read_text().splitlines()
    if problem == "no_end":
        log.write_text(lines[0] + "\n")
    elif problem == "two_starts":
        log.write_text("\n".join([lines[0], lines[0], lines[1]]) + "\n")
    elif problem == "wrong_sha":
        agg.write_text(json.dumps({"run": "changed"}))
    now_t[0] = T("2026-12-20T21:50")
    rc = _decide("G1", "final")
    if problem == "ok":
        assert rc == 0
    else:
        assert rc == 2 and not (tmp_path / "gate" / "G1" / "final.json").exists()


@pytest.mark.parametrize("trace", ["snapshot_agg", "live_agg", "judgev2", "eval_dev_log", "access_line", "none",
                                   "other_run_line"])
def test_prelook_refuses_any_trace_of_an_earlier_dev_look(tmp_path, monkeypatch, trace):
    w = World()
    for r in (g.RC5_T2, *g.G1_NEW, g.G1_SOUP):
        w.put(r)
    _world(monkeypatch, tmp_path, w, [T("2026-12-20T21:00")],
           {g.G1_NEW[0]: T("2026-12-20T09:00"), g.G1_NEW[1]: T("2026-12-20T19:45")})
    run = g.G1_SOUP
    if trace == "snapshot_agg":
        (tmp_path / "dev_scores" / f"{run}{g.DEV_TAG}.json").write_text("{}")
    elif trace == "live_agg":
        (tmp_path / "dev_scores" / f"{run}.json").write_text("{}")
    elif trace == "judgev2":
        (tmp_path / "dev_scores" / f"{run}{g.DEV_TAG}.judgev2.json").write_text("{}")
    elif trace == "eval_dev_log":
        (tmp_path / "logs" / f"eval_dev_{run}{g.DEV_TAG}.log").write_text("x\n")
    elif trace == "access_line":
        (tmp_path / "dev_access.log").write_text(f"2026-12-20T10:00:00\tclaude-code-session\tdev_score infer --run {run}\n")
    elif trace == "other_run_line":                                       # another run whose name starts with it
        (tmp_path / "dev_access.log").write_text(f"2026-12-20T10:00:00\tx\tdev_score infer --run {run}x\n")
        (tmp_path / "dev_scores" / f"{run}x.json").write_text("{}")
    rc = _decide("G1", "prelook")
    if trace in ("none", "other_run_line"):
        assert rc == 0
    else:
        assert rc == 2 and not (tmp_path / "gate" / "G1" / "prelook.json").exists()


# --- the eval job ------------------------------------------------------------------------------------------------------------
def _bash(script: str, env_extra=None, path_dir=None, mode="t3"):
    env = {**os.environ, "CHAIN_V95_EVAL_TEST": "1", **(env_extra or {})}
    if path_dir:
        env["PATH"] = f"{path_dir}:{env['PATH']}"
    return subprocess.run(["bash", "-c", f"source {JOB_FILE} {mode}; {script}", str(JOB_FILE)], capture_output=True,
                          text=True, env=env)


def test_job_syntax_and_guards():
    assert subprocess.run(["bash", "-n", str(JOB_FILE)]).returncode == 0
    txt = JOB_FILE.read_text()
    assert "/home/prachh/work/mmbu/eval/" not in txt.replace("/home/prachh/work/mmbu/eval_v95", "")
    for forbidden in ("gate_v94_job.sh", "msv_only_eval.sh", "proxy_eval.sh", "dev_only_eval.sh", "resume_stage_v94",
                      "chain_v94_eval", "moonshot_gate_v94.py", "--snapshot"):
        assert forbidden not in txt, forbidden
    assert txt.count("dev_snapshot_eval.sh\" \"$SNAP\"") == 1                # the one dev path, in dev_look only
    r = subprocess.run(["bash", str(JOB_FILE), "bogus"], capture_output=True, text=True,
                       env={**os.environ, "GPUS": "0"})
    assert r.returncode == 2
    r = subprocess.run(["bash", str(JOB_FILE), "t3"], capture_output=True, text=True, env={**os.environ, "GPUS": "0 4"})
    assert r.returncode == 2 and "3-6" in r.stdout


def test_job_gpu_list_and_empty_checks(tmp_path):
    r = _bash("GPUS='0 1 2 7' gpus_ok && echo ok1; GPUS='0 3' gpus_ok || echo bad3; GPUS='' gpus_ok || echo empty")
    assert "ok1" in r.stdout and "bad3" in r.stdout and "empty" in r.stdout
    fake = tmp_path / "bin"
    fake.mkdir()
    smi = fake / "nvidia-smi"
    smi.write_text("#!/bin/bash\n[ \"$2\" = 0 ] && echo 500 || echo 30000\n")
    smi.chmod(0o755)
    r = _bash("sleep() { :; }; empty3 0 && echo empty0; empty3 1 || echo busy1", path_dir=fake)
    assert "empty0" in r.stdout and "busy1" in r.stdout


def test_job_set_files_and_pins(tmp_path):
    pins = tmp_path / "PINS.txt"
    pins.write_text(f"M1_SET=counting_v1\nM1_ITEMS={'a' * 64}  /home/prachh/work/mmbu/msv/counting_v1/items_f2.jsonl\n"
                    "EVAL_TREE=abc\n")
    r = _bash(f"PINS={pins}; set_files msv_id; set_files unseen_v92; set_files m1; pin EVAL_TREE; set_files nope || "
              "echo refused")
    out = r.stdout.splitlines()
    assert out[0].split()[4:] == ["official_v1cu_f", "official_v1cu_meta"]
    assert out[1].split()[1].endswith("unseen_v92/items_f2.jsonl")
    assert out[2].split() == ["/home/prachh/work/mmbu/msv/counting_v1/items_f2.jsonl"] * 2 + ["-", "-",
                                                                                            "official_counting_v1", "-"]
    assert out[3] == "abc" and out[4] == "refused"
    pins.write_text("M1_SET=none\n")
    assert "no" in _bash(f"PINS={pins}; m1_pinned || echo no").stdout


def test_job_dev_lines_and_outcome(tmp_path):
    L = tmp_path / "logs"
    L.mkdir()
    gd = tmp_path / "gate"
    (gd / "G1").mkdir(parents=True)
    (gd / "G1" / "prelook.json").write_text(json.dumps({"status": "LOOK_AUTHORIZED"}))
    r = _bash(f"L={L}; GD={gd}; dev_line 'V95-DEV-LOOK-START cand=G1 run=x prelook_sha256=y'; outcome G1; "
              f"echo '{{\"status\": \"ADOPTED\"}}' > {gd}/G1/final.json; outcome G1; outcome C1; look_lines G1 | wc -l")
    assert r.stdout.split() == ["PENDING", "ADOPTED", "none", "1"]
    line = (L / "dev_access.log").read_text().splitlines()[0].split("\t")
    assert line[1] == "tools/v95/chain_v95_eval.sh" and line[2].startswith("V95-DEV-LOOK-START cand=G1 ")
    dt.datetime.fromisoformat(line[0])


def test_job_predictions_complete_and_skip(tmp_path):
    msvd = tmp_path / "msv" / "unseen_v92"
    msvd.mkdir(parents=True)
    (msvd / "items_f2.jsonl").write_text('{"id": "a"}\n{"id": "b"}\n')
    (msvd / "metadata_items_f2.jsonl").write_text('{"id": "a"}\n')
    v95 = tmp_path / "eval_v95"
    (v95 / "R" / "official_unseen_v92").mkdir(parents=True)
    (v95 / "R" / "official_unseen_v92_meta").mkdir(parents=True)
    (v95 / "R" / "official_unseen_v92" / "preds.jsonl").write_text('{"id": "a"}\n{"id": "b"}\n')
    (v95 / "R" / "official_unseen_v92_meta" / "preds.jsonl").write_text("")
    pre = f"MSV={tmp_path / 'msv'}; V95={v95}; CL={tmp_path / 'log'}; "
    r = _bash(pre + "preds_complete R unseen_v92 && echo complete || echo incomplete")
    assert r.stdout.strip() == "incomplete"                                # Pass 2 missing
    (v95 / "R" / "official_unseen_v92_meta" / "preds.jsonl").write_text('{"id": "a"}\n')
    r = _bash(pre + "preds_complete R unseen_v92 && echo complete")
    assert r.stdout.strip() == "complete"
    # predict refuses any output root but eval_v95, and never runs a model when the predictions are complete
    r = _bash(pre + "gpu_acquire() { echo GPU-TAKEN; }; predict R /nonexistent unseen_v92; echo rc=$?")
    assert "GPU-TAKEN" not in r.stdout and "rc=1" in r.stdout and "is not eval_v95" in (tmp_path / "log").read_text()


def test_job_soup_matches(tmp_path):
    C = tmp_path / "ckpt"
    for r in ("a", "b"):
        (C / r / "export").mkdir(parents=True)
        (C / r / "export" / "model.safetensors").write_bytes(r.encode())
    import hashlib
    rep = {"ingredients": [{"export": str(C / r / "export"),
                            "safetensors_sha256": {"model.safetensors": hashlib.sha256(r.encode()).hexdigest()}}
                           for r in ("a", "b")]}
    (C / "S" / "export").mkdir(parents=True)
    (C / "S" / "export" / "soup_report.json").write_text(json.dumps(rep))
    r = _bash(f"C={C}; soup_matches S a b && echo match; soup_matches S b a || echo order; soup_matches S a || echo n")
    assert r.stdout.split() == ["match", "order", "n"]
    (C / "b" / "export" / "model.safetensors").write_bytes(b"changed")
    assert _bash(f"C={C}; soup_matches S a b || echo stale").stdout.strip() == "stale"


def test_job_judge_stage_nothing_pending_and_failure(tmp_path):
    jd = tmp_path / "judge"
    jd.mkdir()
    pre = f"JD={jd}; CL={tmp_path / 'log'}; eval_frozen() {{ :; }}; "
    r = _bash(pre + "gate() { echo '{\"pending\": 0, \"out\": \"x\"}'; }; judge_stage t r1; echo rc=$?; ls " + str(jd))
    assert "rc=0" in r.stdout and r.stdout.strip().endswith("rc=0")        # no stage folder left
    r = _bash(pre + "gate() { echo 'REFUSED' >&2; return 2; }; judge_stage t r1; echo rc=$?; ls " + str(jd))
    assert "rc=1" in r.stdout and "X_" in r.stdout                         # a failed stage is renamed X_, kept


def test_job_dev_look_never_twice(tmp_path):
    L = tmp_path / "logs"
    (L / "dev_scores").mkdir(parents=True)
    gd = tmp_path / "gate"
    (gd / "G1").mkdir(parents=True)
    (gd / "G1" / "prelook.json").write_text(json.dumps({"status": "LOOK_AUTHORIZED"}))
    pre = f"L={L}; GD={gd}; CL={tmp_path / 'log'}; J=/nonexistent; "
    stub = "gpu_acquire() { GPU=0; }; eval_frozen() { :; }; "
    # a START line without END (an interrupted look): stop and ask, never a second look
    r = _bash(pre + stub + "dev_line 'V95-DEV-LOOK-START cand=G1 run=soup_t2_9b_g1 prelook_sha256=x'; "
              "dev_look G1 soup_t2_9b_g1; echo rc=$?")
    assert "rc=1" in r.stdout and "did not finish" in (tmp_path / "log").read_text()
    # eval/ not the pinned tree: no look, no START line
    (L / "dev_access.log").unlink()
    r = _bash(pre + "gpu_acquire() { GPU=0; }; eval_frozen() { echo 'eval/ moved'; }; dev_look G1 soup_t2_9b_g1; "
              "echo rc=$?")
    assert "rc=1" in r.stdout and not (L / "dev_access.log").exists()
    # an unauthorized look is refused
    (gd / "G1" / "prelook.json").write_text(json.dumps({"status": "NOT_ADOPTED"}))
    r = _bash(pre + stub + "dev_look G1 soup_t2_9b_g1; echo rc=$?")
    assert "rc=1" in r.stdout and not (L / "dev_access.log").exists()


def test_gate_lock_waits_then_refuses(tmp_path, monkeypatch):
    import fcntl
    monkeypatch.setattr(g, "GATE_DIR", tmp_path / "gate")
    with g.GateLock():
        pass                                                               # free: taken at once
    (tmp_path / "gate").mkdir(exist_ok=True)
    holder = open(tmp_path / "gate" / ".gate.lock", "w")
    fcntl.flock(holder, fcntl.LOCK_EX)
    monkeypatch.setattr(g.GateLock, "WAIT_S", 0)
    monkeypatch.setattr("time.sleep", lambda s: None)
    with pytest.raises(g.Refused):
        with g.GateLock():
            pass
    holder.close()


def test_plan_command_prints_the_plan_without_recording(tmp_path, monkeypatch, capsys):
    w = World()
    _world(monkeypatch, tmp_path, w, [T("2026-12-20T21:00")], {g.G1_NEW[0]: T("2026-12-20T09:00"),
                                                               g.G1_NEW[1]: T("2026-12-20T19:45")})
    assert g.cmd_plan(g.build_parser().parse_args(["plan", "--candidate", "G1"])) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["status"] == "GO" and out["ingredients"] == [g.RC5_T2, *g.G1_NEW]
    assert not (tmp_path / "gate" / "G1").exists()                        # nothing recorded
    _exports(monkeypatch, {})
    assert g.cmd_plan(g.build_parser().parse_args(["plan", "--candidate", "C1"])) == 3      # not yet


def test_m3_slices_reported():
    X, R = vec(6, {0, 1, 2}), vec(6, {0, 3})
    info = {f"i{j:05d}": {"modality": "ct" if j < 3 else "mri", "task": "classification" if j % 2 else "counting",
                          "pathology": j < 2, "spider": j == 5} for j in range(6)}
    s = g.m3_slices(X, R, info, sorted(X), "msv_id")
    assert s["modality=ct"]["n"] == 3 and s["modality=ct"]["diff"] == Fraction(2, 3)
    assert s["histopathology (pathology-domain datasets)"]["n"] == 2 and "SPIDER" not in s
    Xn = {("new_v9_ext5", *k): v for k, v in X.items()}
    Rn = {("new_v9_ext5", *k): v for k, v in R.items()}
    s2 = g.m3_slices(Xn, Rn, info, sorted(Xn), "msv_new")
    assert s2["SPIDER"]["n"] == 1 and "histopathology (pathology-domain datasets)" not in s2
    assert g.m3_report({"p1": {}}, {"p1": {}}, {"p1": [("zz", 0)]}, {}, {}, [], {}, {}).get("error")


def test_task_groups_match_dev_score():
    from eval.harness_replica.sanity.dev_score import task_group as dev_task_group
    for task in ("counting (cells)", "object detection | amos22_ct", "classification | hyperkvasir",
                 "fine-grained classification (from detection)", "fine-grained classification (from segmentation)"):
        assert g.task_group(task) == dev_task_group(task)


def test_v95_freeze_reads_verified_at(tmp_path):
    mf = tmp_path / "FREEZE_MANIFEST.json"
    mf.write_text(json.dumps({"verify": {"frozen_full.jsonl_sha256": "a" * 64, "verified_at": "2026-12-20T00:52:01+0100"}}))
    pins = {"V95_FREEZE_MANIFEST": f"{'0' * 64}  {mf}", "V95_DATA_SHA256": "a" * 64}
    state, t, how = g.v95_freeze(pins)
    assert state == "frozen" and t == T("2026-12-20T00:52:01") and t <= g.CUTOFFS["CUTOFF_V95_FREEZE"]
    assert how == "verify.verified_at"
    with pytest.raises(g.Refused):                                         # the manifest froze other data
        g.v95_freeze({**pins, "V95_DATA_SHA256": "b" * 64})
    assert g.v95_freeze({**pins, "V95_DATA_SHA256": g.TO_FILL})[:2] == ("unpinned", None)


def test_export_time_is_recorded_when_first_seen(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "CKPT", tmp_path / "ckpt")
    monkeypatch.setattr(g, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(g, "GATE_DIR", tmp_path / "gate")
    monkeypatch.setattr(g, "now", lambda: T("2026-12-21T09:05"))
    (tmp_path / "logs").mkdir()
    run = "sft_t3_08b_v95_d2"
    (tmp_path / "ckpt" / run / "export").mkdir(parents=True)
    log = tmp_path / "logs" / f"export_{run}.log"
    log.write_text("exporting\n")
    assert g.export_time(run) is None                                      # no config.json yet
    (tmp_path / "ckpt" / run / "export" / "config.json").write_text("{}")
    assert g.export_time(run) is None                                      # the log does not say ok yet
    log.write_text('{\n "ok": true\n}\n')
    t1 = T("2026-12-21T09:00").timestamp()
    os.utime(log, (t1, t1))
    assert g.export_time(run) == T("2026-12-21T09:00")
    with open(log, "a") as f:                                              # a later append or touch moves nothing
        f.write("re-run\n")
    t2 = T("2026-12-24T19:00").timestamp()
    os.utime(log, (t2, t2))
    assert g.export_time(run) == T("2026-12-21T09:00")
    rec = json.loads((tmp_path / "gate" / "export_times.json").read_text())
    assert rec[run]["time"] == g.iso(T("2026-12-21T09:00")) and rec[run]["first_seen_at"] == g.iso(T("2026-12-21T09:05"))
    assert g.record_export(run, T("2026-12-25T00:00"), log) == T("2026-12-21T09:00")   # the first record holds
    (tmp_path / "gate" / "export_times.json").write_text("{broken")
    with pytest.raises(g.Refused):
        g.export_time(run)


def _chain_log(tmp_path, lines):
    f = tmp_path / "chain_v95b.log"
    f.write_text("".join(x + "\n" for x in lines))
    return f


def test_m1_timing_needs_m1_before_the_first_v95_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "MSV_ROOT", tmp_path / "msv")
    d = tmp_path / "msv" / "m1set"
    d.mkdir(parents=True)
    pins = {"M1_SET": "m1set", "M1_ITEMS": f"{'a' * 64}  {d / 'items_f2.jsonl'}",
            "M1_CONSTANT": f"{'b' * 64}  {d / 'constant_baseline.json'}"}
    man = {"installed": {"at": "2026-12-20T01:02:02+0100",
                         "files_sha256": {"items_f2.jsonl": "a" * 64, "constant_baseline.json": "b" * 64}}}
    (d / "manifest.json").write_text(json.dumps(man))
    log = _chain_log(tmp_path, [
        "2026-12-20T08:00:00+01:00 chain v95b started (plan ...)",
        "2026-12-20T08:00:01+01:00 v95 data ok: 960675 rows, sha256 x",
        "2026-12-20T08:30:00+01:00 SMOKE: waiting for one of GPUs 0 (0:30000MiB )",
        "2026-12-20T08:40:00+01:00 FAIL: R1: sft_t3_08b_v95 on GPUs 0 never",
        "2026-12-20T09:00:00+01:00 SMOKE: sft_t3_08b_v95_smoke on GPU 2, max_steps 200 (nvidia-smi ...)",
        "2026-12-20T09:20:00+01:00 R1: sft_t3_08b_v95 on GPUs 0 (nvidia-smi just before launch: 0:3MiB )"])
    pins["V95_CHAIN_LOG"] = str(log)
    assert g.first_v95_launch(log)[0] == T("2026-12-20T09:00")
    r = g.m1_timing(pins)
    assert r["m1_installed_at"] == T("2026-12-20T01:02:02") and r["first_v95_launch"] == T("2026-12-20T09:00")
    log2 = _chain_log(tmp_path, ["2026-12-20T00:59:00+01:00 R2: sft_t3_08b_v95_d2 on GPUs 2 (nvidia-smi ...)"])
    with pytest.raises(g.Refused, match="not before the first v9.5 training launch"):
        g.m1_timing({**pins, "V95_CHAIN_LOG": str(log2)})
    log3 = _chain_log(tmp_path, ["2026-12-20T08:00:00+01:00 chain v95b started"])
    with pytest.raises(g.Refused, match="no v9.5 training launch"):
        g.m1_timing({**pins, "V95_CHAIN_LOG": str(log3)})
    log4 = _chain_log(tmp_path, ["2026-12-20T09:00:00+01:00 SMOKE: sft_t3_08b_v95_smoke on GPU 2, max_steps 200"])
    man["installed"]["files_sha256"]["constant_baseline.json"] = "c" * 64        # another M1 than the pinned one
    (d / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(g.Refused, match="not the pinned M1_CONSTANT"):
        g.m1_timing({**pins, "V95_CHAIN_LOG": str(log4)})


def test_msv_side_report_reproduces_rc5s_report_or_refuses(tmp_path, monkeypatch):
    run = "rc5x"
    ev = tmp_path / "eval"
    monkeypatch.setattr(g, "EVAL", ev)
    p1f, p2f = tmp_path / "items_f_f2.jsonl", tmp_path / "metadata_items_f2.jsonl"
    monkeypatch.setattr(g, "FILTERED", {**g.FILTERED, "MSVID_P1": p1f, "MSVID_P2": p2f})
    r1 = [{"id": f"q{j}", "task": "classification", "answer": "cat", "options": ["cat", "dog"], "question": "which?"}
          for j in range(4)]
    r2 = [{"id": f"m{j}", "metadata_gt": {"modality": "computed tomography"}} for j in range(2)]
    monkeypatch.setattr(g, "items", lambda set_name: (r1, r2))
    (ev / run / g.P1_LABEL).mkdir(parents=True)
    (ev / run / g.P2_LABEL).mkdir(parents=True)
    f1, f2 = ev / run / g.P1_LABEL / "preds.jsonl", ev / run / g.P2_LABEL / "preds.jsonl"
    f1.write_text("".join(json.dumps({"id": r["id"], "raw": _p1("cat")}) + "\n" for r in r1))
    meta = [json.dumps({"predicted_metadata": {"modality": "computed tomography"}}), "not json"]
    f2.write_text("".join(json.dumps({"id": r["id"], "raw": m}) + "\n" for r, m in zip(r2, meta)))
    for f in (f1, f2):
        early = T("2026-12-17T09:00").timestamp()
        os.utime(f, (early, early))
    (ev / run / "strict_1205").mkdir()
    report = ev / run / "strict_1205" / "report.json"

    def write(strict1=1.0, ok1=4, strict2=0.5, ok2=1):
        rep = {"items_files": {g.P1_LABEL: str(p1f), g.P2_LABEL: str(p2f)},
               "models": {run: {g.P1_LABEL: {"pass": 1, "items": str(p1f), "n": 4, "strict": strict1,
                                             "status": {"ok": ok1}, "strict_needs_judge_pending": 0},
                                g.P2_LABEL: {"pass": 2, "items": str(p2f), "n": 2, "strict": strict2,
                                             "status": {"ok": ok2}}}}}
        report.write_text(json.dumps(rep))
        later = T("2026-12-17T10:00").timestamp()                          # the report is newer than its predictions
        os.utime(report, (later, later))
    write()
    side = g.msv_side_report(run)
    assert side["n1"] == 4 and side["ok1"] == 4 and side["ok2"] == 1 and sum(side["p2"].values()) == 1
    for bad in ({"strict1": 0.75}, {"ok1": 3}, {"strict2": 1.0}, {"ok2": 2}):
        write(**bad)
        with pytest.raises(g.Refused):
            g.msv_side_report(run)


def test_proxy_ids_must_be_the_pinned_rows(monkeypatch):
    ids = {"m94": (["p1", "p2", "p3", "p9"], ["q1"]), "m95": (["p1", "p2", "p3"], ["q1", "q2"])}

    def og_call(name, *args, **kw):
        if name == "load_xcheck":
            return None
        if name == "rows_per_dataset":
            return {"manifest": args[0]}
        if name == "proxy_rows":
            i1, i2 = ids[args[1]["manifest"]]
            return {"ids1": i1, "ids2": i2, "unseen_pass1": len(i1), "unseen_pass2": len(i2), "excluded": 0}
        raise AssertionError(name)
    monkeypatch.setattr(g, "og_call", og_call)
    monkeypatch.setattr(g, "fixed_file_pins", lambda: {"XCHECK": "x"})
    monkeypatch.setattr(g, "PROXY_ROWS", (3, 1))
    pins = {"PROXY_IDS1_SHA256": g.sha256_text("p1\np2\np3\n"), "PROXY_IDS2_SHA256": g.sha256_text("q1\n")}
    i1, i2, _ = g.proxy_ids(["m95", "m94"], pins)                          # rows unseen by both manifests
    assert i1 == ["p1", "p2", "p3"] and i2 == ["q1"]
    with pytest.raises(g.Refused, match="not the pinned"):
        g.proxy_ids(["m94"], pins)                                         # 4 rows: not the pinned rows
    with pytest.raises(g.Refused, match="not the pinned"):
        g.proxy_ids(["m95", "m94"], {**pins, "PROXY_IDS1_SHA256": g.sha256_text("p1\np2\np4\n")})


def test_job_gpu_defaults_follow_plan_4_3():
    env = {k: v for k, v in os.environ.items() if k != "GPUS"}
    out = {}
    for mode in ("t3", "m8", "v", "t2", "g5"):
        r = subprocess.run(["bash", "-c", f"source {JOB_FILE} {mode}; echo \"G=$GPUS\""], capture_output=True, text=True,
                           env={**env, "CHAIN_V95_EVAL_TEST": "1"})
        out[mode] = r.stdout.strip()
    assert out == {"t3": "G=0", "m8": "G=0", "v": "G=0", "t2": "G=1", "g5": "G=1"}
    r = subprocess.run(["bash", "-c", f"source {JOB_FILE} t2; echo \"G=$GPUS\""], capture_output=True, text=True,
                       env={**env, "CHAIN_V95_EVAL_TEST": "1", "GPUS": "1 2 7"})
    assert r.stdout.strip() == "G=1 2 7"


def _git_repo(root: Path) -> Path:
    repo = root / "repo"
    (repo / "train").mkdir(parents=True)
    (repo / "train" / "rewards.py").write_text("x = 1\n")
    (repo / "eval").mkdir()
    (repo / "eval" / "a.py").write_text("a = 1\n")
    for a in (["init", "-q", "-b", "registry-v1"], ["add", "-A"], ["commit", "-q", "-m", "c"]):
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                        "-c", "commit.gpgsign=false", *a], check=True, capture_output=True, text=True)
    return repo


def test_job_code_frozen_checks_the_code_pins_and_the_dev_script(tmp_path):
    repo = _git_repo(tmp_path)

    def rev(spec):
        return subprocess.run(["git", "-C", str(repo), "rev-parse", spec], capture_output=True, text=True).stdout.strip()
    J = tmp_path / "coord"
    J.mkdir()
    (J / "dev_snapshot_eval.sh").write_text("#!/bin/bash\n")
    pins = tmp_path / "PINS.txt"

    def run(lines):
        pins.write_text("".join(x + "\n" for x in lines))
        return _bash(f"REPO={repo}; J={J}; PINS={pins}; eval_frozen; echo END").stdout
    good = [f"EVAL_TREE={rev('registry-v1:eval')}", f"CODE_TRAIN_REWARDS={rev('registry-v1:train/rewards.py')}  "
            "train/rewards.py", f"DEV_SNAPSHOT_EVAL={g.sha256_file(J / 'dev_snapshot_eval.sh')}  {J}/dev_snapshot_eval.sh"]
    assert run(good).strip() == "END"
    assert "(not filled)" in run([good[0], "CODE_TRAIN_REWARDS=TO_FILL", good[2]])
    assert "(no CODE_* pins)" in run([good[0], good[2]])
    (J / "dev_snapshot_eval.sh").write_text("#!/bin/bash\n# edited\n")
    assert "dev_snapshot_eval.sh" in run(good)
    (J / "dev_snapshot_eval.sh").write_text("#!/bin/bash\n")
    (repo / "train" / "rewards.py").write_text("x = 2\n")                  # an uncommitted change of a pinned file
    assert "code not as pinned: train/rewards.py" in run(good)
    (repo / "train" / "rewards.py").write_text("x = 1\n")
    assert run(good).strip() == "END"
    (repo / "eval" / "a.py").write_text("a = 2\n")                          # eval/ is checked as before
    assert "eval/ is registry-v1" in run(good)


def test_job_refuses_to_run_unless_it_is_the_pinned_job(tmp_path):
    pins = tmp_path / "PINS.txt"
    log = tmp_path / "log"
    pins.write_text(f"EVAL_JOB_SHA256={g.sha256_file(JOB_FILE)}\n")
    assert "ok" in _bash(f"PINS={pins}; CL={log}; self_pinned && echo ok").stdout
    pins.write_text(f"EVAL_JOB_SHA256={'0' * 64}\n")
    r = _bash(f"PINS={pins}; CL={log}; self_pinned || echo refused")
    assert "refused" in r.stdout and "is not the pinned eval job" in log.read_text()


# --- gate-fix round (2026-12-20): V's deadline, the pins of the M1 and M8 records, 'D7 not run', minors ------------------
@pytest.mark.parametrize("when", ["in_time", "start_late", "end_late"])
def test_v_final_after_the_deadline_never_adopts(tmp_path, monkeypatch, when):
    """V is decided by Fri Dec 25 18:00 at the latest (plan 4.2, 4.3): a final that starts after it records ABANDONED
    without reading the look; a final written after it records ABANDONED with B6 reported only; in time: ADOPTED."""
    w = World()
    for r in (g.RC5_T2, *g.G1_NEW, g.G1_SOUP):
        w.put(r)
    w.put(g.V_RUN, proxy_k=1040)
    now_t = [T("2026-12-20T21:00")]
    _world(monkeypatch, tmp_path, w, now_t, {g.G1_NEW[0]: T("2026-12-20T09:00"), g.G1_NEW[1]: T("2026-12-20T19:45")})
    assert _decide("G1", "prelook") == 0
    _look(tmp_path, "G1", g.G1_SOUP, T("2026-12-20T21:10"))
    _dev(monkeypatch, tmp_path, {g.G1_SOUP: dev("0.40", "0.40", 2), g.RC5_T2: dev("0.39", "0.39", 0),
                                 g.V_RUN: dev("0.40", "0.40", 2)})
    now_t[0] = T("2026-12-20T21:30")
    assert _decide("G1", "final") == 0
    d = tmp_path / "gate"
    (d / "G5").mkdir()
    (d / "G5" / "prelook.json").write_text(json.dumps({"status": "ABANDONED", "plan": {},
                                                       "written_at": g.iso(T("2026-12-25T12:10"))}))
    (d / f"M8_{g.M8_LABEL}").mkdir()
    (d / f"M8_{g.M8_LABEL}" / "m8.json").write_text(json.dumps(m8rec(True)))
    now_t[0] = T("2026-12-25T17:00")
    assert _decide("V", "prelook") == 0                                    # in time: the look is authorized
    _look(tmp_path, "V", g.V_RUN, T("2026-12-25T17:10"))
    seq = {"in_time": [T("2026-12-25T17:59:30")], "start_late": [T("2026-12-25T18:00:01")],
           "end_late": [T("2026-12-25T17:59:30"), T("2026-12-25T18:00:30")]}[when]
    calls = []

    def fake_now():                                                       # successive calls: the start, then the end
        calls.append(1)
        return seq[min(len(calls), len(seq)) - 1]
    monkeypatch.setattr(g, "now", fake_now)
    rc = _decide("V", "final")
    fin = json.loads((d / "V" / "final.json").read_text())
    if when == "in_time":
        assert rc == 0 and fin["status"] == "ADOPTED"
    else:
        assert rc == 10 and fin["status"] == "ABANDONED" and "2026-12-25T18:00:00+01:00" in fin["why"]
    if when == "start_late":
        assert "dev" not in fin and "bars" not in fin and fin["dev_look_lines"] == {"start": 1, "end": 1}
    if when == "end_late":
        assert fin["bars"]["B6"]["gates"] is False and fin["bars"]["B6"]["passed_if_gating"] is True
        assert "B6: REPORTED (would pass)" in (d / "V" / "decision.txt").read_text()
    assert _decide("V", "final") == 2                                      # decided once


def test_v_prelook_after_the_deadline_is_recorded_abandoned(tmp_path, monkeypatch):
    w = World()
    for r in (g.RC5_T2, *g.G1_NEW, g.G1_SOUP, g.V_RUN):
        w.put(r)
    _world(monkeypatch, tmp_path, w, [T("2026-12-25T18:00:01")], {})
    d = tmp_path / "gate"
    for c, body in (("G1", {"status": "LOOK_AUTHORIZED", "plan": {"ingredients": [g.RC5_T2, *g.G1_NEW]},
                            "written_at": g.iso(T("2026-12-21T10:00"))}),
                    ("G5", {"status": "ABANDONED", "plan": {}, "written_at": g.iso(T("2026-12-25T12:10"))})):
        (d / c).mkdir(parents=True)
        (d / c / "prelook.json").write_text(json.dumps(body))
    (d / "G1" / "final.json").write_text(json.dumps({"status": "ADOPTED", "written_at": g.iso(T("2026-12-21T10:30"))}))
    (d / f"M8_{g.M8_LABEL}").mkdir()
    (d / f"M8_{g.M8_LABEL}" / "m8.json").write_text(json.dumps(m8rec(True)))
    assert _decide("V", "prelook") == 10
    pre = json.loads((d / "V" / "prelook.json").read_text())
    assert pre["status"] == "ABANDONED" and "bars" not in pre and "prelook at 2026-12-25T18:00:01" in pre["why"]


def test_g5_d7_not_run_is_not_built_at_once_and_v_follows_g1(tmp_path, monkeypatch):
    none = {"G5_CHAIN_SCRIPT": "none"}
    assert g.pin_value_problem("G5_CHAIN_SCRIPT", "vfile", "none") is None
    _exports(monkeypatch, {})
    for t in ("2026-12-20T21:00", "2026-12-25T12:30"):                    # no G1 record needed, nor Fri 12:00
        p = g.plan_candidate("G5", {}, none, T(t))
        assert p["status"] == "NOT_BUILT" and "G5_CHAIN_SCRIPT=none" in p["why"]
    with pytest.raises(g.NotYet):                                          # the default (D7 approved): G5 runs
        g.plan_candidate("G5", {}, {"G5_CHAIN_SCRIPT": g.TO_FILL}, T("2026-12-20T21:00"))
    _exports(monkeypatch, {g.G5_NEW[0]: T("2026-12-24T10:00")})
    with pytest.raises(g.Refused, match="D7 runs are not run"):            # a D7 run is exported: stop and ask
        g.plan_candidate("G5", {}, none, T("2026-12-24T11:00"))
    # V follows G1's decision: G5 NOT BUILT counts as decided; the parent is G1; the decision time is G1's record
    g1a = rec("LOOK_AUTHORIZED", "ADOPTED", at="2026-12-21T10:00")
    g5nb = rec("NOT_BUILT", at="2026-12-20T21:05")
    p = g.plan_candidate("V", {"G1": g1a, "G5": g5nb, "M8": m8rec(True)}, none, T("2026-12-21T10:40"))
    assert p["status"] == "GO" and p["parent"] == g.G1_SOUP and p["decision_time"] == T("2026-12-21T10:30")
    g1n = rec("NOT_ADOPTED", at="2026-12-21T10:00")
    assert g.plan_candidate("V", {"G1": g1n, "G5": g5nb, "M8": m8rec(True)}, none,
                            T("2026-12-21T10:40"))["status"] == "NOT_BUILT"
    # the G5 prelook records NOT_BUILT (exit 10) with the track's pins only
    _world(monkeypatch, tmp_path, World(), [T("2026-12-20T21:00")], {}, pins_extra=none)
    assert _decide("G5", "prelook") == 10
    pre = json.loads((tmp_path / "gate" / "G5" / "prelook.json").read_text())
    assert pre["status"] == "NOT_BUILT" and g.outcome({"prelook": pre}) == "NOT_BUILT"


def test_check_pins_g5_none_judge_snapshot_and_the_v95_pair(tmp_path, monkeypatch):
    write, vals, files, committed = _pin_world(tmp_path, monkeypatch)
    write(vals)
    probs = g.check_pins(g.contexts_for("G5"))[1]
    assert any("G5_CHAIN_SCRIPT is TO_FILL" in p for p in probs) and any("G5_CHAIN_LOG is TO_FILL" in p for p in probs)
    write({**vals, "G5_CHAIN_SCRIPT": "none"})                             # the D7 runs are not run: no chain needed
    assert g.check_pins(g.contexts_for("G5"))[1] == []
    write({**vals, "V95_CHAIN_SCRIPT": "none"})                            # only the NONE_OK pins may say none
    assert any("V95_CHAIN_SCRIPT" in p for p in g.check_pins(g.contexts_for("T3"))[1])
    (Path(vals["JUDGE_SNAPSHOT"]) / "config.json").unlink()                # the judge snapshot must be a snapshot
    write(vals)
    assert any("JUDGE_SNAPSHOT" in p and "not a model snapshot" in p for p in g.check_pins(g.contexts_for("T2"))[1])
    (Path(vals["JUDGE_SNAPSHOT"]) / "config.json").write_text("{}")
    mf = tmp_path / "v95" / "FREEZE_MANIFEST.json"                          # the two v9.5 pins name one freeze
    mf.parent.mkdir()
    mf.write_text(json.dumps({"verify": {"frozen_full.jsonl_sha256": "a" * 64, "verified_at": "2026-12-20T06:51:18+0100"}}))
    v95 = {"V95_FREEZE_MANIFEST": f"{g.sha256_file(mf)}  {mf}"}
    write({**vals, **v95, "V95_DATA_SHA256": "b" * 64})
    assert any("V95_DATA_SHA256" in p and "frozen_full" in p for p in g.check_pins(g.contexts_for("T2"))[1])
    write({**vals, **v95, "V95_DATA_SHA256": "a" * 64})
    assert g.check_pins(g.contexts_for("T2"))[1] == []


def test_m1_and_m8_records_join_the_never_changes_check(tmp_path, monkeypatch):
    write, vals, files, committed = _pin_world(tmp_path, monkeypatch)
    write({**vals, "M1_SET": "m1set"})
    m1 = {"m1_set": "m1set", "pins": {"M1_SET": "m1set", "TRANSCRIPTION_CHECK": "wf_test", "M1_ITEMS": g.TO_FILL}}
    assert g.check_pins(g.contexts_for("T3"), {"M1": m1, "M8": {"pins": {"TRANSCRIPTION_CHECK": "wf_test"}}})[1] == []
    probs = g.check_pins(g.contexts_for("T3"), {"M8": {"pins": {"TRANSCRIPTION_CHECK": "wf_other"}}})[1]
    assert any("M8's record" in p and "never changes" in p for p in probs)
    write({**vals, "M1_SET": "none"})                                       # B7 switched off after M1's record
    probs = g.check_pins(g.contexts_for("T3"), {"M1": m1})[1]
    assert any("M1's record" in p and "never changes" in p for p in probs)
    assert any("M1_SET is none, but M1's validity was recorded for m1set" in p for p in probs)
    probs = g.check_pins(g.contexts_for("T3"), {"M1": {"m1_set": "m1set"}})[1]    # a record without pins too
    assert len(probs) == 1 and "M1_SET is none" in probs[0]
    assert set(g.pin_records({"G1": {}, "M1": m1, "M8": {}, "other": {}})) == {"G1", "M1", "M8"}


def test_c1_prelook_and_check_pins_refuse_an_m1_set_other_than_m1s_record(tmp_path, monkeypatch):
    write, vals, files, committed = _pin_world(tmp_path, monkeypatch)
    monkeypatch.setattr(g, "GATE_DIR", tmp_path / "gate")
    (tmp_path / "jobs").mkdir()
    (tmp_path / "jobs" / "chain_v95_eval.sh").write_text("job\n")           # the running copy is the pinned job
    v = tmp_path / "gate" / "M1" / "validity.json"
    v.parent.mkdir(parents=True)
    v.write_text(json.dumps({"m1_set": "m1set", "valid": True, "pins": {"M1_SET": "m1set"}}))
    args = g.build_parser().parse_args(["check-pins", "--for", "T3"])
    write({**vals, "M1_SET": "m1set"})
    assert g.cmd_check_pins(args) == 0
    write({**vals, "M1_SET": "none"})
    assert g.cmd_check_pins(args) == 2
    assert _decide("C1", "prelook") == 2
    refused = list((tmp_path / "gate" / "C1").glob("refused_prelook_*.json"))
    assert len(refused) == 1 and "M1_SET is none" in json.loads(refused[0].read_text())["refused"]
    assert not (tmp_path / "gate" / "C1" / "prelook.json").exists()


def test_m1_validity_and_m8_records_hold_the_pins(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "GATE_DIR", tmp_path / "gate")
    monkeypatch.setattr(g, "BOOT", 400)
    monkeypatch.setattr(g, "gate_id", lambda pins: {"sha256": "0" * 64})
    monkeypatch.setattr(g, "now", lambda: T("2026-12-20T12:00"))
    pins = {"M1_SET": "m1set", "M1_ITEMS": f"{'0' * 64}  /x/m1set/items_f2.jsonl",
            "M1_CONSTANT": f"{'0' * 64}  /x/m1set/constant_baseline.json", "TRANSCRIPTION_CHECK": "wf"}
    seen = []

    def fake_require(what, records=None, job_copy=False):
        seen.append((what, sorted(records or {})))
        return pins
    monkeypatch.setattr(g, "require_pins", fake_require)
    (tmp_path / "gate" / "G1").mkdir(parents=True)
    (tmp_path / "gate" / "G1" / "prelook.json").write_text(json.dumps({"status": "ABANDONED", "pins": {}}))
    rows = [{"id": f"c{j}"} for j in range(40)]
    monkeypatch.setattr(g, "m1_side", lambda root, run, p: {"c": {r["id"]: 1 for r in rows}, "rows": rows, "file": "f",
                                                            "sha256": "s", "truncated": 0})
    monkeypatch.setattr(g, "m1_constants", lambda p, rws: {r["id"]: 0 for r in rws})
    assert g.cmd_m1(g.build_parser().parse_args(["m1-validity"])) == 0
    m1 = json.loads((tmp_path / "gate" / "M1" / "validity.json").read_text())
    assert m1["pins"] == pins and m1["m1_set"] == "m1set"
    assert seen[-1][0] == "M1" and "G1" in seen[-1][1]                     # checked against the earlier records

    class FakeSides:
        def __init__(self, p):
            self.G = None

        def proxy(self, run):
            return {"p1": {(f"x{j:05d}", 0): int(j < 10) for j in range(100)}}
    monkeypatch.setattr(g, "Sides", FakeSides)
    monkeypatch.setattr(g, "proxy_ids", lambda manifests, p: ([f"x{j:05d}" for j in range(100)], [], {}))
    monkeypatch.setattr(g, "fixed_file_pins", lambda: {"V94_FREEZE_MANIFEST": Path("/x/m.json")})
    monkeypatch.setattr(g, "side_from_preds", lambda root, run, s, cache: {
        "p1": {(f"x{j:05d}", 0): int(j < 12) for j in range(100)}, "truncated": 0, "judged_null": [], "files": {}})
    assert g.cmd_m8(g.build_parser().parse_args(["m8"])) == 0
    m8 = json.loads((tmp_path / "gate" / f"M8_{g.M8_LABEL}" / "m8.json").read_text())
    assert m8["pins"] == pins and seen[-1][0] == "M8" and {"G1", "M1"} <= set(seen[-1][1])


def test_m1_side_refusal_prints_no_count(tmp_path, monkeypatch):
    import re
    rows = [{"id": f"c{j}", "task": "counting (cells)", "answer": j % 3, "dataset_id": "e1"} for j in range(6)]
    items = tmp_path / "m1set" / "items_f2.jsonl"
    items.parent.mkdir()
    items.write_text("".join(json.dumps(r) + "\n" for r in rows))
    root = tmp_path / "v95"
    pf = root / "runA" / "official_m1set" / "preds.jsonl"
    pf.parent.mkdir(parents=True)
    pf.write_text("".join(json.dumps({"id": f"c{j}", "raw": json.dumps({"final_answer": str(j % 3), "rationale": "x"}),
                                      "container": "json:final_answer_rationale"}) + "\n" for j in range(6)))
    M = dict(g.mods())
    M["read_items"] = lambda p: [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
    M["resolve"] = lambda p: Path(p)
    M["msv_score"] = lambda it, preds: ({"per_task": {"counting": {"correct": 5}}}, None)    # disagrees (6 right)
    monkeypatch.setattr(g, "_MODS", M)
    with pytest.raises(g.Refused) as e:
        g.m1_side(root, "runA", {"M1_SET": "m1set", "M1_ITEMS": f"{'0' * 64}  {items}"})
    assert "does not reproduce" in str(e.value) and not re.search(r"\d", str(e.value).replace("M1", ""))


def test_print_pins_suggests_only_the_decided_v95_freeze_and_m1(tmp_path, monkeypatch):
    mf = tmp_path / "sft" / "v95" / "FREEZE_MANIFEST.json"
    mf.parent.mkdir(parents=True)
    mf.write_text(json.dumps({"verify": {"frozen_full.jsonl_sha256": "c" * 64, "verified_at": "2026-12-20T06:51:18+0100"}}))
    monkeypatch.setattr(g, "V95_FREEZE_NOW", mf)
    monkeypatch.setattr(g, "MSV_ROOT", tmp_path / "msv")
    d = tmp_path / "msv" / g.M1_SET_NOW
    (d / "images").mkdir(parents=True)
    rows = []
    for j in range(3):
        img = d / "images" / f"{j}.jpg"
        img.write_bytes(bytes([j]) * 4)
        rows.append({"id": f"c{j}", "image": str(img)})
    (d / "items_f2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "constant_baseline.json").write_text("{}")
    out = g.suggested_pins()                                               # not the D-a freeze, not D-b's 347 items
    assert any("WARNING" in x and "not the D-a re-freeze" in x for x in out)
    assert any("WARNING" in x and "347" in x for x in out)
    assert not any(k in x for x in out for k in ("V95_FREEZE_MANIFEST=", "V95_DATA_SHA256=", "M1_SET=", "M1_ITEMS="))
    monkeypatch.setattr(g, "V95_DA_FREEZE", (g.sha256_file(mf), "c" * 64))
    monkeypatch.setattr(g, "M1_ACCEPTED_ITEMS", 3)
    out = g.suggested_pins()
    assert not any("WARNING" in x for x in out)
    assert f"#   V95_FREEZE_MANIFEST={g.sha256_file(mf)}  {mf}" in out and f"#   V95_DATA_SHA256={'c' * 64}" in out
    assert f"#   M1_SET={g.M1_SET_NOW}" in out and f"#   M1_IMAGES_SHA256={g.m1_images_digest(d / 'items_f2.jsonl')}" in out


def test_job_code_pins_are_checked_before_soups_wise_predictions_and_judging(tmp_path):
    log = tmp_path / "log"
    stock = tmp_path / "stock"
    stock.mkdir()
    (stock / "config.json").write_text("{}")
    pins = tmp_path / "PINS.txt"
    pins.write_text(f"STOCK_9B_SNAPSHOT={stock}\n")
    msvd = tmp_path / "msv" / "unseen_v92"
    msvd.mkdir(parents=True)
    for f in ("items.jsonl", "items_f2.jsonl", "metadata_items.jsonl", "metadata_items_f2.jsonl"):
        (msvd / f).write_text('{"id": "a"}\n')
    md = tmp_path / "model"
    md.mkdir()
    (md / "config.json").write_text("{}")
    (tmp_path / "judge").mkdir()
    (tmp_path / "logs").mkdir()
    # stubs: nothing can run or be written even if a check were missing (mkdir and mv only echo and stop the shell, a
    # GPU stops it, the gate and uv only echo); predict keeps the real eval_v95 root (its guard), under a run name no
    # job uses, and stops before writing anything
    pre = (f"C={tmp_path / 'ckpt'}; L={tmp_path / 'logs'}; CL={log}; PINS={pins}; MSV={tmp_path / 'msv'}; "
           f"JD={tmp_path / 'judge'}; eval_frozen() {{ echo 'code not as pinned: train/rewards.py'; }}; "
           "export_ok() { return 0; }; mkdir() { echo \"MKDIR $*\"; exit 5; }; mv() { echo \"MV $*\"; exit 5; }; "
           "gpu_acquire() { echo GPU-TAKEN; exit 3; }; gate() { echo GATE-CALLED; return 2; }; uv() { echo UV-RUN; "
           "exit 4; }; ")
    for call, what in (("soup_build 3 S a b", "soup S"), ("wise_build P", "WiSE wise_t2_9b_v085"),
                       (f"predict zz_gatefix_test_run {md} unseen_v92", "zz_gatefix_test_run predictions on unseen_v92"),
                       ("judge_stage t r1", "judge t")):
        log.unlink(missing_ok=True)
        r = _bash(pre + f"{call}; echo rc=$?")
        assert r.stdout.strip().splitlines()[-1:] == ["rc=1"], (call, r.stdout)
        assert not any(x in r.stdout for x in ("MKDIR", "MV", "GPU-TAKEN", "GATE-CALLED", "UV-RUN")), (call, r.stdout)
        assert f"ABORT: {what} not started: code not as pinned: train/rewards.py (stop and ask)" in log.read_text()
    for call in ("soup_build 3 S a b", "wise_build P", "judge_stage t r1"):  # as pinned: they go on (to the stubs)
        r = _bash(pre + f"eval_frozen() {{ :; }}; {call}; echo rc=$?")
        assert "MKDIR" in r.stdout, (call, r.stdout)


def test_job_takes_no_dev_look_of_v_after_cutoff_v(tmp_path):
    pins = tmp_path / "PINS.txt"
    gd = tmp_path / "gate"
    log = tmp_path / "log"
    fake_now = int(T("2026-12-25T18:00:00").timestamp())                   # 'date +%s' answers Fri 18:00:00 CET

    def run(cutoff, cand="V"):
        pins.write_text(f"CUTOFF_V={cutoff}\n" if cutoff is not None else "")
        for c in ("V", "G1"):
            (gd / c).mkdir(parents=True, exist_ok=True)
            (gd / c / "prelook.json").write_text(json.dumps({"status": "LOOK_AUTHORIZED"}))
            (gd / c / "final.json").unlink(missing_ok=True)
        log.write_text("")
        stub = (f"PINS={pins}; GD={gd}; CL={log}; dev_look() {{ echo LOOK-TAKEN >> {log}; }}; "
                f"date() {{ if [ $# = 1 ] && [ \"$1\" = +%s ]; then echo {fake_now}; else command date \"$@\"; fi; }}; "
                f"gate() {{ echo \"GATE $*\" >> {log}; echo '{{\"status\": \"ABANDONED\"}}' > {gd}/$3/final.json; "
                "return 10; }; ")
        r = _bash(stub + f"past_v_cutoff && echo PAST || echo NOT-PAST; decide {cand}; echo rc=$?")
        return r.stdout, log.read_text()
    out, lg = run("2026-12-25T17:59:59+01:00")                             # one second past the cutoff: no look
    assert "PAST" in out.split() and "rc=0" in out and "LOOK-TAKEN" not in lg and "no dev look" in lg
    assert "GATE decide --candidate V --phase final" in lg and "V DECIDED: ABANDONED" in lg
    out, lg = run("2026-12-25T18:00:00+01:00")                             # at the cutoff exactly: still in time
    assert "NOT-PAST" in out and "LOOK-TAKEN" in lg
    for bad in (None, "TO_FILL", "not a time"):                            # no readable pin: fails closed, no look
        out, lg = run(bad)
        assert "PAST" in out.split() and "LOOK-TAKEN" not in lg and "no dev look" in lg
        assert "GATE decide --candidate V --phase final" in lg
    out, lg = run("2026-12-25T17:59:59+01:00", cand="G1")                   # only V has this deadline
    assert "LOOK-TAKEN" in lg



def test_job_dev_look_of_v_rechecks_the_cutoff_after_the_gpu_wait(tmp_path):
    L = tmp_path / "logs"
    (L / "dev_scores").mkdir(parents=True)
    gd = tmp_path / "gate"
    for c in ("V", "G1"):
        (gd / c).mkdir(parents=True)
        (gd / c / "prelook.json").write_text(json.dumps({"status": "LOOK_AUTHORIZED"}))
    pins = tmp_path / "PINS.txt"
    pins.write_text("CUTOFF_V=2026-12-25T18:00:00+01:00\n")
    clock = tmp_path / "clock"
    before = int(T("2026-12-25T17:59:30").timestamp())
    after = int(T("2026-12-25T18:02:30").timestamp())                       # the GPU wait ends past the cutoff
    snapdir = tmp_path / "j"
    snapdir.mkdir()
    fake = snapdir / "dev_snapshot_eval.sh"
    fake.write_text("#!/bin/bash\necho LOOK-RAN >> \"$LOOKS\"\n")
    fake.chmod(0o755)
    looks = tmp_path / "looks"

    def run(cand, run_name):
        clock.write_text(str(before))
        (tmp_path / "log").write_text("")
        stub = (f"L={L}; GD={gd}; CL={tmp_path / 'log'}; J={snapdir}; PINS={pins}; eval_frozen() {{ :; }}; "
                f"gpu_acquire() {{ GPU=0; echo {after} > {clock}; }}; gpu_release() {{ :; }}; "
                f"date() {{ if [ $# = 1 ] && [ \"$1\" = +%s ]; then cat {clock}; else command date \"$@\"; fi; }}; ")
        r = _bash(stub + f"dev_look {cand} {run_name}; echo rc=$?", env_extra={"LOOKS": str(looks)})
        return r.stdout, (tmp_path / "log").read_text()
    out, lg = run("V", "wise_t2_9b_v")
    assert "rc=0" in out and "after the GPU wait" in lg and not looks.exists()
    assert not (L / "dev_access.log").exists() or "cand=V" not in (L / "dev_access.log").read_text()
    out, lg = run("G1", "soup_t2_9b_g1")                                    # only V has this deadline
    assert "after the GPU wait" not in lg and looks.exists() and "cand=G1" in (L / "dev_access.log").read_text()

def test_job_judge_runs_the_pinned_snapshot(tmp_path):
    repo = tmp_path / "repo"
    (repo / "envs" / "train").mkdir(parents=True)
    (repo / "envs" / "train" / "env.sh").write_text("")
    snap = tmp_path / "judge_snap"
    snap.mkdir()
    (snap / "config.json").write_text("{}")
    fake = tmp_path / "bin"
    fake.mkdir()
    uv = fake / "uv"
    uv.write_text('#!/bin/bash\necho "$@" > "$UV_ARGS"\n'
                  'while [ $# -gt 0 ]; do [ "$1" = --out ] && echo \'{"id": "a", "verdict": 1}\' > "$2"; shift; done\n')
    uv.chmod(0o755)
    pins = tmp_path / "PINS.txt"
    pins.write_text(f"JUDGE_SNAPSHOT={snap}\n")
    jd = tmp_path / "judge"
    jd.mkdir()
    args = tmp_path / "uv_args"
    pre = (f"REPO={repo}; PINS={pins}; JD={jd}; CL={tmp_path / 'log'}; eval_frozen() {{ :; }}; "
           "gpu_acquire() { GPU=0; }; gate() { echo '{\"pending\": 1, \"out\": \"x\"}'; }; ")
    env = {"UV_ARGS": str(args)}
    r = _bash(pre + "judge_stage t r1; echo rc=$?", env_extra=env, path_dir=fake)
    assert "rc=0" in r.stdout and f"--model {snap} " in args.read_text()
    args.unlink()
    (snap / "config.json").unlink()                                         # the pin is not a snapshot: no judge run
    r = _bash(pre + f"judge_stage t r1; echo rc=$?; ls {jd}", env_extra=env, path_dir=fake)
    assert "rc=1" in r.stdout and "X_" in r.stdout and not args.exists()


def test_job_m8_uses_the_pinned_stock_snapshot(tmp_path):
    stock = tmp_path / "stock"
    stock.mkdir()
    for f, t in (("config.json", "{}"), ("chat_template.jinja", "stock"), ("tokenizer_config.json", "{}")):
        (stock / f).write_text(t)
    hub = tmp_path / "hub"
    other = hub / "models--Qwen--Qwen3.5-9B" / "snapshots" / "aaa_other"
    other.mkdir(parents=True)
    (other / "config.json").write_text("{}")
    org = hub / "models--Org--M" / "snapshots" / "s1"
    org.mkdir(parents=True)
    (org / "config.json").write_text("{}")
    tmpl = tmp_path / "nothink.jinja"
    tmpl.write_text("nothink")
    pins = tmp_path / "PINS.txt"
    pins.write_text(f"STOCK_9B_SNAPSHOT={stock}\nNONTHINK_TEMPLATE={g.sha256_file(tmpl)}  {tmpl}\n")
    pre = f"PINS={pins}; HF_HUB={hub}; V95={tmp_path / 'v95'}; CL={tmp_path / 'log'}; "
    r = _bash(pre + "m8_folder Qwen/Qwen3.5-9B lbl && echo \"SNAP=$M8_SNAP\"")
    assert f"SNAP={stock}" in r.stdout.split()
    assert (tmp_path / "v95" / "m8_models" / "lbl_nothink" / "chat_template.jinja").read_text() == "nothink"
    r = _bash(pre + "m8_folder Org/M lbl2 && echo \"SNAP=$M8_SNAP\"")      # other stock models: information only
    assert f"SNAP={org}" in r.stdout.split()


def test_pins_template_lists_every_pin_once_in_its_form():
    tpl = (REPO / "tools" / "v95" / "PINS_TEMPLATE.txt").read_text()
    pins, probs = g.parse_pins(tpl)
    assert probs == [] and set(pins) == {k for k, _, _ in g.pin_specs()}
    for key, kind, _ in g.pin_specs():
        if pins[key] != g.TO_FILL:
            assert g.pin_value_problem(key, kind, pins[key]) is None, key
    assert pins["V95_FREEZE_MANIFEST"].startswith(g.V95_DA_FREEZE[0]) and pins["V95_DATA_SHA256"] == g.V95_DA_FREEZE[1]
    assert pins["G5_CHAIN_SCRIPT"] == g.TO_FILL and pins["GATE_SHA256"] == g.TO_FILL     # the defaults: G5 runs (D7)
