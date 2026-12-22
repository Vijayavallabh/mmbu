"""Tests of tools/v96/n_gate.py, the V96 gate of N2 and N3 (addendum sections 5.2 to 5.6, NA-3 to NA-15). Fake data only:
no real item, prediction, verdict, checkpoint, dev file or record of X is opened. Every bar is tested exactly at its margin
(passes) and one item or unit past it (fails). Whole decisions run in the gate's TEST mode on a fake world of files
under /home/prachh/work/tmp, with a fixed fake clock."""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import math
import os
import random
import re
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GATE_FILE = REPO / "tools" / "v96" / "n_gate.py"
AREA = Path("/home/prachh/work/tmp")
OG_FILE = Path("/home/prachh/work/mmbu/scratch/coordinator/option_s_gate.py")
pytestmark = pytest.mark.skipif(not (AREA.is_dir() and OG_FILE.is_file()), reason="not on the project's machine")


def load():
    spec = importlib.util.spec_from_file_location("n_gate_under_test", GATE_FILE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


N = load() if OG_FILE.is_file() else None                  # outside TEST mode: the pure functions only
F = Fraction


def vec(n: int, wrong, prefix="i") -> dict:
    """{(id, 0): 0/1}: item j is wrong if j < wrong (an int) or j in wrong."""
    bad = set(range(wrong)) if isinstance(wrong, int) else set(wrong)
    return {(f"{prefix}{j:05d}", 0): int(j not in bad) for j in range(n)}


def msv(run: str, w1, w2, n=100) -> dict:
    p2 = {k: F(v) for k, v in vec(n, w2).items()}
    return {"run": run, "set": "msv_id", "p1": vec(n, w1), "p2": p2, "ok1": n, "n1": n, "ok2": n, "n2": n, "truncated": 0,
            "grader_guard": 0, "grader_compliance": 0}


KEEP = {"p1": sorted(vec(100, 0)), "p2": sorted(vec(100, 0))}


@pytest.fixture
def few_draws(monkeypatch):
    monkeypatch.setattr(N.g, "BOOT", 60)


# --- the numbers of the rules ------------------------------------------------------------------------------------------
def test_the_margins_are_the_addendums():
    t = (REPO / "docs/overhaul_addendum_newdata_2026-12-21.md").read_text()
    for phrase in ("Pass 1 and Pass 2 each ≥ F1 − 1.0 and ≥ rc5 − 1.0", "≥ F1 − 2.0 and ≥ rc5 − 2.0",
                   "Point estimate ≥ F1 − 1.3", "point estimate ≥ R2 − 1.5 T and ≥ rc5 − 1.5 T", "Each ≥ F1 − 3.0",
                   "(optical 943, endoscopy 833, light microscopy 1,217 items", "N3 − F1 ≥ +10.0 pts", "N3 − F1 ≥ −5.0 pts",
                   "F1's accuracy on that set is ≥ 0.05", "N3 ≥ F1 − 5.0 pts", "(a) base ≥ F1 − 0.5 and ≥ rc5 − 1.52",
                   "e_N − e_3 = 0, 0.18, 0.31, 0.42 and 0.50 for N = 3 to 7", "(c) malformed ≤ 5", "≥ the runs' mean − 1.0"):
        assert phrase in t, phrase
    assert (N.NB1_NEED, N.NB2_NEED, N.NB3_NEED["N3"], N.NB3_NEED["N2"]) == (F(-1, 100), F(-2, 100), F(-13, 1000), F(-15, 1000))
    assert (N.NS_NEED, N.NP_NEED, N.NI_NEED, N.NM1_NEED, N.NI_FLOOR) == (F(-3, 100), F(1, 10), F(-5, 100), F(-5, 100), F(5, 100))
    assert (N.DEV_NEED, N.DEV_NEED_BLIND, N.DEV_NEED_RC5) == (F(-5, 1000), 0, F(-152, 10000))
    assert N.NS_SLICES == {"optical imaging": 943, "endoscopy": 833, "light microscopy": 1217} and N.g.BOOT == 4000
    assert [N.E_DELTA[n] for n in range(3, 8)] == [0, F(18, 100), F(31, 100), F(42, 100), F(50, 100)]


def test_e_delta_is_the_expected_maximum_rounded_down():
    def e(n, lo=-10.0, hi=10.0, steps=8000):
        h, tot = (hi - lo) / steps, 0.0
        for i in range(steps + 1):
            x = lo + i * h
            cdf = 0.5 * (1 + math.erf(x / math.sqrt(2)))
            tot += (1 if i in (0, steps) else 4 if i % 2 else 2) * x * n * math.exp(-x * x / 2) * cdf ** (n - 1)
        return tot * h / 3 / math.sqrt(2 * math.pi)
    for n, de in N.E_DELTA.items():
        assert float(de) <= e(n) - e(3) + 1e-9 < float(de) + 0.01, n
        assert n > 5 or de == N.g.E_DELTA[n]


# --- NB1 to NS -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("w1,w2,ok", [(51, 50, True), (52, 50, False), (50, 51, True), (50, 52, False), (40, 40, True)])
def test_nb1_each_pass_within_one_point(few_draws, w1, w2, ok):
    b = N.nb1(msv("X", w1, w2), [msv("F1", 50, 50)], KEEP, "sub")
    assert b["pass"] is ok and [r["pass_no"] for r in b["rows"]] == [1, 2] and b["side"] == "sub"


def test_nb1_and_nb2_need_every_comparator(few_draws):
    X, F1, rc5 = msv("X", 51, 50), msv("F1", 50, 50), msv("rc5", 49, 50)
    b = N.nb1(X, [F1, rc5], KEEP, "sub")
    assert [r["pass"] for r in b["rows"]] == [True, True, False, True] and not b["pass"]
    new = {n: {("new_v9_ext5", *k): v for k, v in vec(100, w).items()} for n, w in (("X", 52), ("F1", 50), ("rc5", 49))}
    b = N.nb2(new["X"], {"F1": new["F1"]}, "sub")
    assert b["pass"] and b["rows"][0]["diff_points"] == -2.0                   # exactly at -2.0
    assert not N.nb2(new["X"], {"F1": new["F1"], "rc5": new["rc5"]}, "sub")["pass"]        # -3.0 against rc5


@pytest.mark.parametrize("cand,lost,ok", [("N3", 13, True), ("N3", 14, False), ("N2", 15, True), ("N2", 16, False)])
def test_nb3_point_estimate(few_draws, cand, lost, ok):
    R = vec(1000, 500)
    b = N.nb3(cand, vec(1000, 500 + lost), {"R": R}, sorted(R), "sub")
    assert b["pass"] is ok and b["applies"]


def test_nb3_for_n2_also_holds_against_rc5_and_uses_only_the_kept_rows(few_draws):
    R = vec(1000, 500)
    X = vec(1000, 515)
    assert not N.nb3("N2", X, {"R2": R, "rc5": vec(1000, 499)}, sorted(R), "run")["pass"]
    kept = [k for k in sorted(R) if not 500 <= int(k[0][1:]) < 515]            # the lost items leave both sides
    b = N.nb3("N3", X, {"R": R}, kept, "sub")
    assert b["pass"] and b["rows"][0]["n"] == 985 and b["rows"][0]["diff_points"] == 0


@pytest.mark.parametrize("cell", ["optical imaging", "endoscopy", "light microscopy"])
def test_ns_each_slice_within_three_points(few_draws, cell):
    mods = ["optical imaging", "endoscopy", "light microscopy", "ct"]
    info = {f"i{j:05d}": {"modality": mods[j // 100]} for j in range(400)}
    R, at = msv("R", 0, 0, 400), 100 * mods.index(cell)
    keys = sorted(R["p1"])

    def b(lost, gates=True, sizes=None):
        return N.ns(msv("X", range(at, at + lost), 0, 400), R, keys, info, "sub", gates, sizes)
    assert b(3)["pass"] and not b(4)["pass"]                                   # -4 on one slice is -1.0 overall
    off = b(50, gates=False)                                                   # N2 when NS_N2_GATES is no
    assert off["applies"] is False and off["pass"] is None and "reported only" in off["why"]
    with pytest.raises(N.Refused):                                             # not the slice that section 5.2 names
        b(0, sizes={**N.NS_SLICES, cell: 100})
    assert b(0, sizes=N.NS_SLICES)["pass"]


# --- NB4 -----------------------------------------------------------------------------------------------------------------
def nb4(kx, wrong_runs, n=1000, X=None, lib=None):
    runs = [{"run": f"r{j}", "p1": vec(n, w)} for j, w in enumerate(wrong_runs)]
    Xp, Xm, Rm = vec(n, kx), X or msv("X", 50, 50), [msv(r["run"], 50, 50) for r in runs]
    if lib:
        return lib.b4(3, Xp, [r["p1"] for r in runs], sorted(Xp), Xm, Rm, KEEP, [r["run"] for r in runs])
    return N.nb4(Xp, runs, sorted(Xp), Xm, Rm, KEEP)


@pytest.mark.parametrize("n_runs", [3, 4, 5, 6, 7])
def test_nb4_best_run_margin_on_both_sides(few_draws, n_runs):
    """n - 1 runs with 5,000 of 10,000 wrong and one better run: the soup may lose floor(margin) items to it."""
    better = 200                                                               # 2.0 points above the others
    T = [0.5] * (n_runs - 1) + [0.52]
    mu = sum(T) / n_runs
    sigma = math.sqrt(sum((t - mu) ** 2 for t in T) / (n_runs - 1))
    lose = math.floor(10000 * (0.01 + [0, 0.18, 0.31, 0.42, 0.50][n_runs - 3] * sigma))
    runs = [5000] * (n_runs - 1) + [5000 - better]
    # the runs' mean is 5000 - better / N wrong; at the margin the soup must not fall below it: the clause is read alone
    at, past = (nb4(5000 - better + x, runs, 10000)["rows"][1] for x in (lose, lose + 1))
    assert at["pass"] and not past["pass"] and "best run (r" in at["against"]


@pytest.mark.parametrize("n_runs", [4, 6, 7])
def test_nb4_passes_as_a_whole_and_each_clause_can_fail_alone(few_draws, n_runs):
    runs = [500 + 2 * j for j in range(n_runs)]                                # the mean: 500 + (N - 1)
    b = nb4(500 + n_runs - 1, runs)
    assert b["pass"] and b["N"] == n_runs and b["rows"][0]["diff_points"] == 0 and b["side"] == "ship"
    below = nb4(500 + n_runs, runs)                                            # one item under the runs' mean
    assert [r["pass"] for r in below["rows"]] == [False, True, True, True] and not below["pass"]
    for X, want in ((msv("X", 51, 51), [True] * 4), (msv("X", 52, 50), [True, True, False, True]),
                    (msv("X", 50, 52), [True, True, True, False])):
        got = nb4(500, runs, X=X)
        assert [r["pass"] for r in got["rows"]] == want and got["pass"] is all(want)


def test_nb4_mean_clause_reads_the_ci_bound_too(few_draws):
    n = 400                                                                    # mean difference 0, but a wide CI
    a, b = range(0, 200), range(100, 300)
    runs = [{"run": f"r{j}", "p1": vec(n, a)} for j in range(6)]
    X = vec(n, b)
    r = N.nb4(X, runs, sorted(X), msv("X", 50, 50), [msv(x["run"], 50, 50) for x in runs], KEEP)["rows"][0]
    assert r["diff_points"] == 0 and r["ci95_points"][0] < -1 and r["pass"] is False


def test_nb4_is_v95s_b4_at_four_and_five_runs_and_refuses_other_sizes(few_draws):
    rng = random.Random(3)
    for k in range(12):
        runs = [500 + rng.randrange(-20, 21) for _ in range(4 + k % 2)]
        x = 500 + rng.randrange(-20, 21)
        mine, theirs = nb4(x, runs), nb4(x, runs, lib=N.g)
        assert mine["pass"] == theirs["passed"] and mine["rows"][0]["pass"] == theirs["mean_clause"]
        assert mine["rows"][1]["pass"] == theirs["best_clause"]
        assert mine["rows"][1]["need_points"] == pytest.approx(-theirs["best_margin_points"], abs=1e-4)
    for n_runs in (2, 8):
        with pytest.raises(N.Refused):
            nb4(500, [500] * n_runs)
    with pytest.raises(N.g.Refused):                                           # the library itself knows N = 2 to 5 only
        nb4(500, [500] * 6, lib=N.g)


# --- NB5 -----------------------------------------------------------------------------------------------------------------
def counts(trunc=0, guard=0, comp=0):
    return {"pass1": {"truncated": trunc, "grader_guard": guard, "grader_compliance": comp},
            "pass2": {"truncated": 0, "grader_guard": 0, "grader_compliance": 0}}


@pytest.mark.parametrize("change,ok", [
    ({}, True), ({"ok1": 997}, True), ({"ok1": 996}, False), ({"ok2": 999}, False), ({"truncated": 1}, False),
    ({"grader_guard": 1}, False), ({"grader_compliance": 1}, False)])
def test_nb5_established_sets(change, ok):
    X = {**msv("X", 0, 0), "n1": 1000, "ok1": 1000, "n2": 1000, "ok2": 1000, **change}
    assert N.nb5([X], {}, "X", "ship")["pass"] is ok


@pytest.mark.parametrize("what", ["trunc", "guard", "comp"])
def test_nb5_on_the_new_sets_no_more_than_every_comparator(what):
    def b(x, f1, rc5):
        runs = {"X": counts(**{what: x}), "F1": counts(**{what: f1}), "rc5": counts(**{what: rc5})}
        return N.nb5([msv("X", 0, 0)], {"new_v9_ext7": runs, "ood_v3": {r: counts() for r in runs}}, "X", "ship")["pass"]
    assert b(2, 2, 2) and b(0, 0, 0)
    assert not b(3, 2, 3) and not b(3, 3, 2) and not b(1, 0, 0)


def own_counts(lost=None, whole=None, **trunc) -> dict:
    """World.counts of N2 on LA-2's sets; trunc: set -> truncated Pass-1 replies, or (Pass 1, Pass 2). lost: set -> how many of
    its truncated Pass-2 replies do not parse; whole: set -> how many Pass-2 replies that were not truncated do not parse."""
    out = {}
    for s in N.LA2_SETS:
        t = trunc.get(s, 0)
        t1, t2 = t if isinstance(t, tuple) else (t, 0)
        out[s] = {"pass1": {"n": 100, "truncated": t1, "grader_guard": 0, "grader_compliance": 0, "parse_ok": 100}}
        if s != "m1":
            no = (lost or {}).get(s, 0)
            out[s]["pass2"] = {"n": 100, "truncated": t2, "grader_guard": 0, "grader_compliance": 0,
                               "parse_ok": 100 - no - (whole or {}).get(s, 0), "truncated_unparsed": no}
    return out


def nb5_n2(monkeypatch, lost=None, new=None, change=None, whole=None, **trunc) -> dict:
    monkeypatch.setattr(N, "N2_REPLIES", 900)
    own = own_counts(lost, whole, **trunc)
    sides = [{**msv("X", 0, 0), "set": s, "ok2": own[s]["pass2"]["parse_ok"],
              "truncated": sum(c["truncated"] for c in own[s].values())} for s in N.OLD_SETS]
    sides[0].update(change or {})
    return N.nb5(sides, new or {}, "X", "run", N.la2(own))


@pytest.mark.parametrize("where", ["msv_id", "new_v9_ext5", "new_v9_ext6", "unseen_v92", "m1"])
def test_nb5_n2_five_truncated_replies_pass_and_six_fail_on_every_set(monkeypatch, where):
    for k, ok in ((0, True), (1, True), (5, True), (6, False)):
        for t in ([k] if where == "m1" else [k, (0, k), (k // 2, k - k // 2)]):          # either pass, or both
            b = nb5_n2(monkeypatch, **{where: t})
            assert b["pass"] is ok, (where, t)
            assert b["truncated_limit"]["per_set"][where] == b["truncated_limit"]["total"] == k
            assert {r["what"] for r in b["rows"] if not r["pass"]} == (set() if ok else {"truncated"})


def test_nb5_n2_the_limit_is_one_total_over_all_five_sets(monkeypatch):
    one = {s: 1 for s in N.LA2_SETS}
    assert nb5_n2(monkeypatch, **one)["pass"]
    assert not nb5_n2(monkeypatch, **{**one, "m1": 2})["pass"] and not nb5_n2(monkeypatch, **{**one, "new_v9_ext6": (1, 1)})["pass"]


def test_nb5_n2_the_limit_changes_nothing_else(monkeypatch):
    for change in ({"ok1": 99}, {"grader_guard": 1}, {"grader_compliance": 1}):
        assert not nb5_n2(monkeypatch, change=change)["pass"], change
    assert not nb5_n2(monkeypatch, msv_id=1, change={"ok1": 99})["pass"]       # a truncated Pass-1 reply: 0.997 as before

    def ext7(x, ref):
        return {"new_v9_ext7": {"X": counts(trunc=x), "rc5": counts(trunc=ref)}}
    assert nb5_n2(monkeypatch, new=ext7(2, 2), msv_id=5)["pass"]               # ext7's own rule, outside the five
    assert not nb5_n2(monkeypatch, new=ext7(1, 0))["pass"] and nb5_n2(monkeypatch, new=ext7(7, 7))["pass"]


def test_nb5_n2_a_truncated_pass_2_reply_counts_within_the_five_only(monkeypatch):
    """The user's decision of 2026-12-22 19:59:07 (AMENDMENTS.md A9), on both sides and on every set alike."""
    for s in N.OLD_SETS:
        for k, no, ok in ((1, 1, True), (5, 5, True), (5, 2, True), (6, 6, False), (6, 0, False)):
            b = nb5_n2(monkeypatch, lost={s: no}, **{s: (0, k)})
            assert b["pass"] is ok, (s, k, no)
            assert {r["what"] for r in b["rows"] if not r["pass"]} == (set() if ok else {"truncated"})    # never the parse bar
            assert (b["truncated_limit"]["pass2_truncated"][s], b["truncated_limit"]["pass2_truncated_unparsed"][s]) == (k, no)
    assert nb5_n2(monkeypatch, lost={"msv_id": 2, "unseen_v92": 1}, msv_id=(1, 2), unseen_v92=(0, 1), m1=1)["pass"]         # 5 in all
    assert not nb5_n2(monkeypatch, lost={"msv_id": 2, "unseen_v92": 1}, msv_id=(1, 2), unseen_v92=(0, 1), m1=2)["pass"]     # 6


def test_nb5_n2_a_whole_pass_2_reply_that_does_not_parse_fails_msv_id(monkeypatch):
    for cut, no in ((0, 0), (1, 0), (4, 4)):                                   # truncated ones excuse no other reply
        b = nb5_n2(monkeypatch, lost={"msv_id": no}, whole={"msv_id": 1}, msv_id=(0, cut))
        bad, = (r for r in b["rows"] if not r["pass"])
        assert (bad["what"], bad["value"], bad["need"]) == ("parsed, of those not truncated", 99 - cut, f"all {100 - cut}")
    b = nb5_n2(monkeypatch, whole={"unseen_v92": 1})                           # NB5's parse bars are MSV-ID's (A6): reported here
    assert b["pass"] and b["truncated_limit"]["pass2_not_truncated_parsed"]["unseen_v92"] == [99, 100]


def test_nb5_n3_keeps_the_whole_pass_2_bar():
    X = {**msv("X", 0, 0), "truncated": 1, "ok2": 99}
    b = N.nb5([X], {}, "X", "ship")
    assert not b["pass"] and {r["what"] for r in b["rows"] if not r["pass"]} == {"parsed", "truncated"}


def test_nb5_n2_refuses_other_sets_or_another_number_of_replies(monkeypatch):
    own = own_counts()
    with pytest.raises(N.Refused, match="900 replies"):
        N.la2(own)                                                             # not the 14,204 of the real sets
    monkeypatch.setattr(N, "N2_REPLIES", 900)
    with pytest.raises(N.Refused, match="sets"):
        N.la2({s: c for s, c in own.items() if s != "m1"})
    for change in ({"truncated": 1}, {"ok2": 99}):                             # the sides and the counts name other replies
        with pytest.raises(N.Refused, match="two counts"):
            N.nb5([{**msv("X", 0, 0), **change}], {}, "X", "run", N.la2(own))


def test_nb5_n2_the_rule_is_the_approved_one():
    text = N.g.git_show(N.LA2["commit"], N.LA2["doc"])
    if text is None:
        pytest.skip("the commit on registry-v1 is not in this clone")
    text = text.decode()
    block = text.split("**LA-2. ")[1].split("**LA-3. ")[0]
    assert N.LA2["rule"] in block and "at most 5 truncated replies in all" in block
    assert N.LA2["words"] in text and N.LA2["approved_at"] in text and N.N2_TRUNCATED_MAX == 5 and N.N2_REPLIES == 14204
    a6 = (REPO / "tools/v96/AMENDMENTS.md").read_text().split("## A6.")[1]
    assert N.LA2["rule"] in a6 and N.LA2["words"] in a6 and "15:45:08" in a6


def test_nb5_n2_the_pass_2_decision_is_the_recorded_one():
    d = N.PASS2_DECISION
    a9 = " ".join((REPO / "tools/v96/AMENDMENTS.md").read_text().split("## A9.")[1].replace("\n  > ", " ").split())
    assert d["user_words"] in a9 and "19:59:07" in a9 and d["recorded_as"] in a9
    text = N.g.git_show(d["commit"], d["doc"])
    if text is None:
        pytest.skip("the commit on registry-v1 is not in this clone")
    approval = " ".join(text.decode().split("## Approval")[1].split())
    assert d["recorded_as"] in approval and "2026-12-22 19:59:07 CET" in approval and "N2 is read the same way" in approval


# --- NP, NI, NM1 ---------------------------------------------------------------------------------------------------------
def test_np_ten_points_and_a_ci_above_zero(few_draws):
    R = {"run": "F1", "p1": vec(1000, 500)}
    ks, entry = sorted(R["p1"]), {f"i{j:05d}": f"e{j % 2}" for j in range(1000)}

    def b(gain):
        return N.np_bar({"p1": vec(1000, 500 - gain)}, R, ks, entry, "ship")
    assert b(100)["pass"] and not b(99)["pass"] and set(b(100)["per_entry"]) == {"e0", "e1"}
    small = {"run": "F1", "p1": vec(10, {0, 1})}                               # +10 points on ten items: 0 is in the CI
    r = N.np_bar({"p1": vec(10, {0})}, small, sorted(small["p1"]), {f"i{j:05d}": "e" for j in range(10)}, "ship")
    assert r["rows"][0]["diff_points"] == 10 and r["rows"][0]["ci95_points"][0] == 0 and not r["pass"]


def ood(run, gied, asoct=None):
    p = vec(100, gied, "g")
    return {"run": run, "p1": {**p, **(vec(100, asoct, "a") if asoct is not None else {})}}


ENTRY = {**{f"g{j:05d}": "gied_gi_endoscopy" for j in range(100)}, **{f"a{j:05d}": "asoct_msdc" for j in range(100)}}


def test_ni_five_points_per_set(few_draws):
    def b(x, r):
        return N.ni(x, r, sorted(x["p1"]), ENTRY, "sub")
    bar, probe = b(ood("X", 55), ood("F1", 50))
    assert bar["pass"] and probe["blind"] is False and probe["blind_cells"] == ["anterior-segment OCT"]
    assert not b(ood("X", 56), ood("F1", 50))[0]["pass"]
    bar, probe = b(ood("X", 40, 56), ood("F1", 50, 50))                        # one set gains, the other fails its own bar
    assert not bar["pass"] and probe["blind_cells"] == [] and [r["pass"] for r in bar["rows"]] == [False, True]


def test_ni_applies_only_from_five_percent_and_is_blind_otherwise(few_draws):
    def b(r, a=None, xa=None):
        return N.ni(ood("X", 100, xa), ood("F1", r, a), sorted(ood("F1", r, a)["p1"]), ENTRY, "sub")
    bar, _ = b(95)                                                             # 0.05 exactly: it applies; -5.0 passes
    assert bar["applies"] and bar["pass"] and bar["rows"][0]["diff_points"] == -5
    bar, probe = b(96)                                                         # 0.04: reported only
    assert not bar["applies"] and bar["pass"] is None and probe["blind"] and len(probe["blind_cells"]) == 2
    bar, probe = b(96, 50, 50)                                                 # one set below the floor, the other applies
    assert bar["applies"] and bar["pass"] and not probe["blind"] and probe["blind_cells"] == ["endoscopy"]
    bar, probe = N.ni(None, None, [], {}, "sub")
    assert not bar["applies"] and "ABSENT" in bar["why"] and probe["blind"] and len(probe["blind_cells"]) == 2
    with pytest.raises(N.Refused):
        N.ni(ood("X", 1), ood("F1", 1), sorted(ood("X", 1)["p1"]), {k: "other" for k in ENTRY}, "sub")


def test_nm1_five_points_and_its_conditions(few_draws):
    def c(run, wrong):
        return {"run": run, "c": {k[0]: v for k, v in vec(100, wrong).items()}}
    ok, R = {"valid": True, "removed": []}, c("F1", 40)
    assert N.nm1(c("X", 45), R, ok, "ship", True)["pass"] and not N.nm1(c("X", 46), R, ok, "ship", True)["pass"]
    gone = N.nm1(c("X", 46), R, {"valid": True, "removed": ["i00044", "i00045", "other"]}, "ship", True)
    assert gone["pass"] and gone["rows"][0]["n"] == 98 and gone["removed_items"] == 2        # -4 of 98
    for off in (N.nm1(c("X", 99), R, {"valid": False, "removed": []}, "ship", True), N.nm1(c("X", 99), R, ok, "run", False),
                N.nm1(c("X", 99), R, {"valid": True, "removed": [k for k in R["c"]]}, "ship", True)):
        assert off["applies"] is False and off["pass"] is None and "reported only" in off["why"]


# --- NB6 -----------------------------------------------------------------------------------------------------------------
def dev(base, nc, mal=0):
    return {"base": F(base), "base_nc": F(nc), "malformed": mal}


NAMES = {"R": "F1", "rc5": "rc5"}


@pytest.mark.parametrize("cand", ["N3", "N2"])
@pytest.mark.parametrize("blind,x,nc,ok", [
    (False, "0.3950", "0.3850", True), (False, "0.3949", "0.3850", False), (False, "0.3950", "0.3849", False),
    (True, "0.4000", "0.3900", True), (True, "0.3999", "0.3900", False), (True, "0.4000", "0.3899", False)])
def test_nb6_margins_half_a_point_or_zero_when_blind(cand, blind, x, nc, ok):
    assert N.nb6(cand, dev(x, nc), dev("0.4", "0.39"), dev("0.38", "0.1"), NAMES, blind)["pass"] is ok


def test_nb6_rc5_floor_stays_1_52_also_when_blind():
    for blind in (False, True):
        for rc5, ok in (("0.4152", True), ("0.4153", False)):
            b = N.nb6("N3", dev("0.4", "0.4"), dev("0.4", "0.4"), dev(rc5, "0.9"), NAMES, blind)
            assert b["pass"] is ok and [r["what"] for r in b["rows"]] == ["base", "base", "base_nc", "malformed"]


def test_nb6_malformed():
    def b(cand, x, r):
        return N.nb6(cand, dev("0.4", "0.4", x), dev("0.4", "0.4", r), dev("0.4", "0.4", r), NAMES, False)["pass"]
    assert b("N3", 5, 0) and not b("N3", 6, 0)                                 # at least 5
    assert b("N3", 55, 32) and not b("N3", 56, 32)                             # 32 + 2 sqrt(4.4 x 32) = 55.7
    assert b("N2", 5, 0) and not b("N2", 6, 0) and not b("N2", 6, 32)          # N2: at most 5, whatever R2 has


# --- the fake world ------------------------------------------------------------------------------------------------------
SIZES = {"MSVID_P1": 300, "MSVID_P2": 90, "NEW5_P1": 50, "NEW5_P2": 10, "NEW6_P1": 50, "NEW6_P2": 10, "PROXY_P1": 200,
         "PROXY_P2": 20, "NEW7_P1": 100, "NEW7_P2": 20}
CELLS = ("optical imaging", "endoscopy", "light microscopy")
F1, T3, T2 = "soup_t3_08b_f1", "soup_t3_08b_v94", "sft_t2_9b_v94_mlp"
RUNS = ["sft_t3_08b_v96a"] + [f"sft_t3_08b_v96a_d{j}" for j in range(2, 8)]
SHIP, SUB, N2 = "soup_t3_08b_n3", "soup_t3_08b_n3s4", "sft_t2_9b_v96a_mlp"
WED, THU = "2026-12-23T", "2026-12-24T"


def jl(p: Path, rows) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def js(p: Path, x) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x))
    return p


def when(s: str) -> float:
    return dt.datetime.fromisoformat(s + "+01:00").timestamp()


class Fake:
    """A whole fake round, its comparators and candidates; every bar passes unless a test changes a file or a score."""

    def __init__(self, root: Path, monkeypatch, probe=False):
        self.root, self.mp, self.pins_file = root, monkeypatch, root / "nd/tools/v96/PINS.txt"
        monkeypatch.setenv("V96_TEST", "1")
        monkeypatch.setenv("V96_TEST_ROOT", str(root))
        self.at(THU + "12:00:00")
        self.n = load()
        self.n.g.BOOT = 200
        self.n.environment()
        self.M = self.n.g.mods()
        self.round = root / "scratch/v96_prep/round"
        self.items, self.pins = {}, {}
        for j, (k, v) in enumerate(self.n.P.KIND[1].items()):                  # the real stage-1 texts and times
            self.pins[k] = REAL[k]
            if v in ("file", "file_or_absent"):
                self.pin(k, js(root / "dummy" / k, k))
        for k, kind in self.n.P.KIND[2].items():
            self.pins[k] = {"path": str(root / "dummy" / k), "blob": f"{'0' * 40}  x", "int": "1100",
                            "hex64": "0" * 64}.get(kind) or self.pin(k, js(root / "dummy" / k, k))
        self.make_items(probe)
        self.make_round()
        self.make_comparators()
        self.pins.update(X_FINAL=str(root / "x/final.json"), X_PRELOOK=str(root / "x/prelook.json"))
        js(root / "x/final.json", {"status": "NOT_PASSED", "bars": "never read"})
        self.pin("N_GATE", GATE_FILE)
        self.write_pins()

    # files
    def at(self, t: str) -> None:
        self.mp.setenv("V96_TEST_NOW", t + "+01:00")

    def pin(self, key: str, f: Path) -> str:
        self.pins[key] = f"{N.g.sha256_file(f)}  {f}"
        return self.pins[key]

    def write_pins(self, checked=True) -> None:
        out = ["# === STAGE 1 (fake)"] + [f"{k}={self.pins[k]}" for k in self.n.P.KIND[1]]
        out += ["# === STAGE 2 (fake)"] + [f"{k}={self.pins[k]}" for k in self.n.P.KIND[2]]
        self.pins_file.parent.mkdir(parents=True, exist_ok=True)
        self.pins_file.write_text("\n".join(out) + "\n")
        if checked:
            self.round.mkdir(parents=True, exist_ok=True)
            with open(self.round / "V96_PINS_CHECKED.txt", "a") as f:
                f.write(f"{N.g.sha256_file(self.pins_file)}  PASS  /report.md\n")

    def make_items(self, probe: bool) -> None:
        def p1(key, ds):
            return [{"id": f"{key}-{j:04d}", "dataset_id": ds(j), "task": "classification | x", "answer": "cat",
                     "synonyms": [], "options": ["A) cat", "B) dog"], "question": f"What is this ({key})?"}
                    for j in range(SIZES.get(key, 100))]

        def p2(key, ds):
            return [{"id": f"{key}-{j:04d}", "dataset_id": ds(j), "metadata_gt": {"modality": CELLS[j % 3]}}
                    for j in range(SIZES[key])]
        for key in SIZES:
            cell = (lambda j: f"d{j // 100}") if key == "MSVID_P1" else (lambda j: f"d{j % 3}")
            self.items[key] = (p1 if key.endswith("1") else p2)(key, cell)
        self.items["M1_ITEMS"] = [{"id": f"c{j:03d}", "dataset_id": "e", "task": "counting | e", "answer": "5",
                                   "question": "How many?", "image": "x"} for j in range(100)]
        if probe:
            self.items["OOD_V3"] = p1("OOD_V3", lambda j: "gied_gi_endoscopy")
        for key, rows in self.items.items():
            self.pin(key, jl(self.root / "msv" / key / "items_f2.jsonl", rows))
        if not probe:
            self.pins["OOD_V3"] = "ABSENT"

    def file(self, key: str) -> str:
        return self.pins[key].split("  ")[1]

    def make_round(self) -> None:
        old, new = {"d0": 600, "d1": 400}, {"d0": 600, "d1": 400, "new_a": 100}
        sft = self.root / "sft"
        self.pin("V94_FREEZE_MANIFEST", js(sft / "v94/FREEZE_MANIFEST.json",
                                           {"rows": 1000, "data": {"rows_per_dataset": old}}))
        self.manifest = js(sft / "v96a/FREEZE_MANIFEST.json", {"rows": 1100, "data": {"rows_per_dataset": new},
                                                               "verify": {"frozen_full.jsonl_sha256": "a" * 64}})
        self.pin("V96A_FREEZE_MANIFEST", self.manifest)
        self.xc = {"datasets": ["new_a"], "plan": "v96a"}
        for key in ("MSVID_P1", "MSVID_P2", "NEW5_P1", "NEW6_P1"):
            self.xc[self.file(key)] = {"items": len(self.items[key]), "items_matching_training": 0, "by_msv_dataset": {}}
        self.pin("XCHECK_EXT7", js(self.root / "v9/xc7.json", self.xc))
        self.pin("XCHECK_DETAIL_V96A", js(self.round / "detail.json", {}))
        for n in ("1", "2"):
            f = self.round / f"proxy96_ids{n}.txt"
            f.write_text("".join(r["id"] + "\n" for r in self.items[f"PROXY_P{n}"]))
            self.pins[f"PROXY96_IDS{n}_SHA256"] = N.g.sha256_file(f)
        self.pin("M1_VALIDITY_V96A", js(self.round / "m1.json", {
            "unreadable": 0, "reference_hits": 0, "training_hit_items": [], "training_indexes": {"v94_training": {},
                                                                                                 "frozen_v96a": {}}}))
        self.verified(WED + "10:00:00")
        for c, runs in (("N2", [N2]), ("N3", RUNS)):
            s = self.root / f"chain/{c}.sh"
            s.parent.mkdir(exist_ok=True)
            s.write_text(f"D={sft}/v96a/full.jsonl\nD_SHA={'a' * 64}\nD_ROWS=1100\nfor r in {' '.join(runs)}; do :; done\n")
            self.pin(f"{c}_TRAIN_CHAIN", s)
            log = self.root / f"logs/chain_{c}.log"
            log.parent.mkdir(exist_ok=True)
            log.write_text(f"{WED}11:00:00+01:00 v96a data ok: 1100 rows, sha256 {'a' * 64}\n")
            self.pins[f"{c}_TRAIN_LOG"] = str(log)

    def verified(self, t: str, **more) -> None:
        self.pin("V96A_VERIFIED", js(self.round / "V96A_VERIFIED.json", {
            "verdict": "PASS", "verified_at": t + "+01:00", "manifest_sha256": N.g.sha256_file(self.manifest),
            "rows": 1100, "d_sha": "a" * 64, "ready_ids": ["new_a"], "minimum_wave_ok": True, **more}))

    # predictions: the first w rows of a set are wrong
    def raw(self, key: str, j: int, w) -> str:
        bad = j < w if isinstance(w, int) else j in w
        if key == "M1_ITEMS":
            return f"<answer>{4 if bad else 5}</answer>"
        if key.endswith("P2"):
            return json.dumps({"predicted_metadata": {"modality": "ct" if bad else CELLS[j % 3]}})
        return json.dumps({"final_answer": "dog" if bad else "cat", "rationale": "x"})

    def preds(self, f: Path, key: str, w=0) -> Path:
        return jl(f, [{"id": r["id"], "raw": self.raw(key, j, w), "container": "tags", "truncated": False}
                      for j, r in enumerate(self.items[key])])

    def predict(self, run: str, set_name: str, w=0, w2=0) -> None:
        d1, d2, k1, k2 = self.n.SETS[set_name] if set_name != "m1" else ("official_counting_m1_v1", None, "M1_ITEMS", None)
        self.preds(self.root / "eval_v96" / run / d1 / "preds.jsonl", k1, w)
        if d2:
            self.preds(self.root / "eval_v96" / run / d2 / "preds.jsonl", k2, w2)

    def pair(self, d: Path, keys, verdict=0) -> dict:
        """One judge pair that calls 'dog' wrong on the items of keys."""
        reqs = {}
        for k in keys:
            r = self.items[k][0]
            pr = self.M["judge_prompt"](r, self.M["parse_pass1"](self.raw(k, 0, 1), self.M["key"]))
            reqs[pr] = {"id": f"{r['id']}#0", "prompt": pr}
        a, b = jl(d / "pending.jsonl", reqs.values()), jl(d / "verdicts.jsonl", [{"id": r["id"], "verdict": verdict}
                                                                                for r in reqs.values()])
        return {"requests": str(a), "requests_sha256": N.g.sha256_file(a), "verdicts": str(b),
                "verdicts_sha256": N.g.sha256_file(b)}

    def make_comparators(self) -> None:
        """Every comparator: 30 of 300 MSV-ID items wrong, 10 of 50 on ext5 and ext6, 100 of 200 on the proxy."""
        old = self.root / "old"
        wrong = {"msv_id": 30, "new_v9_ext5": 10, "new_v9_ext6": 10, "unseen_v92": 100}
        short = {"msv_id": "MSVID", "new_v9_ext5": "NEW5", "new_v9_ext6": "NEW6", "unseen_v92": "PROXY"}
        inputs = {}
        for run, pre in ((F1, None), (T3, "RC5T3"), (T2, "RC5T2")):
            for s, w in wrong.items():
                d1, d2, k1, k2 = self.n.SETS[s]
                f1, f2 = (self.preds(old / run / d / "preds.jsonl", k, x) for d, k, x in ((d1, k1, w), (d2, k2, 0)))
                if pre:
                    self.pin(f"{pre}_{short[s]}_P1_PREDS", f1)
                    self.pin(f"{pre}_{short[s]}_P2_PREDS", f2)
                else:
                    inputs[f"{run} {s}"] = {str(f): N.g.sha256_file(f) for f in (f1, f2)}
            if pre:
                p = self.pair(old / run / "strict", ["MSVID_P1"])
                self.pin(f"{pre}_MSVID_PENDING", Path(p["requests"]))
                self.pin(f"{pre}_MSVID_VERDICTS", Path(p["verdicts"]))
                self.pin(f"{pre}_MSVID_REPORT", js(old / run / "report.json", {"models": {run: {
                    "official_v1cu_f": {"n": 300, "strict": 0.9, "status": {"ok": 300}},
                    "official_v1cu_meta": {"n": 90, "strict": 1.0, "status": {"ok": 90}}}}}))
        pairs = [self.pair(old / "proxy_unseen_v92", ["PROXY_P1"]), self.pair(old / "S_1", ["MSVID_P1", "NEW5_P1", "NEW6_P1"])]
        dev_f1 = self.aggregate(F1)
        self.pin("F1_PRELOOK", js(old / "f1_pre.json", {"status": "LOOK_AUTHORIZED", "inputs": inputs, "verdict_files": pairs}))
        self.pin("F1_FINAL", js(old / "f1_fin.json", {"status": "ADOPTED", "dev": {F1: {"sha256": N.g.sha256_file(dev_f1)}}}))
        self.pin("G5_PRELOOK", js(old / "g5.json", {"status": "NOT_ADOPTED", "verdict_files": pairs, "inputs": {},
                                                    "bars": {"B4": {"N": 5, "sigma_hat_points": 1.2}}}))
        self.pin("V_PRELOOK", js(old / "v.json", {"status": "NOT_BUILT"}))
        for run, pre in ((T3, "RC5T3"), (T2, "RC5T2")):
            f = self.aggregate(run)
            self.pins.update({f"{pre}_DEV_AGG": str(f), f"{pre}_DEV_AGG_SHA256": N.g.sha256_file(f)})
        for run in (F1, T3, T2):
            self.predict(run, "new_v9_ext7", 80)
            if run != T3:
                self.predict(run, "m1", 40)
            if "OOD_V3" in self.items:
                self.predict(run, "ood_v3", 50)

    def aggregate(self, run: str, correct=1000, mal=0, C=0.5) -> Path:
        """A fake dev aggregate with `correct` right answers of the 2,900 items that are not counting."""
        t = correct / 3107
        return js(self.root / "logs/dev_scores" / f"{run}@cf3445ebef35.json", {
            "run": f"{run}@cf3445ebef35", "model": str(self.root / "ckpt" / run / "export"), "n_items": 3107,
            "dev_snapshot": "mmbu-public@cf3445ebef35", "base_score_C_source": "pass2.judge.field_credit_strict",
            "field_judge_version": {"prompt_template_sha1": "181d6187468b", "hedge_prefilter_sha1": "4682e74ec0e5"},
            "base_score_0.8T_0.2C": round(0.8 * t + 0.2 * C, 4),
            "pass1": {"n": 3107, "accuracy_strict": round(t, 4), "status_counts": {"ok": 3107 - mal}, "by_task": {
                "classification": {"n": 2900, "acc": round(correct / 2900, 4)}, "counting": {"n": 207, "acc": 0.0}}},
            "pass2": {"judge": {"field_credit_strict": C}}})

    # candidates
    def export(self, run: str, t: str, ings=None) -> None:
        d = self.root / "ckpt" / run / "export"
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text("{}")
        (d / "model.safetensors").write_text(run)
        log = self.root / f"logs/export_{run}.log"
        log.write_text('{"ok": true}\n')
        os.utime(log, (when(t), when(t)))
        if ings:
            js(d / "soup_report.json", {"ingredients": [
                {"export": str(self.root / "ckpt" / r / "export"),
                 "safetensors_sha256": N.g.safetensors_sha(self.root / "ckpt" / r / "export")} for r in ings],
                "soup_safetensors_sha256": N.g.safetensors_sha(d), "verify_ok": True})

    def judge(self) -> None:
        keys = [k for k in self.items if k.endswith("P1") or k == "OOD_V3"]
        self.pair(self.root / "eval_v96/judge/S_20261224T000000_all", keys)

    def scored_n2(self) -> None:
        self.export(N2, THU + "02:00:00")
        for s in ("msv_id", "new_v9_ext5", "new_v9_ext6", "unseen_v92", "new_v9_ext7", "m1", *(["ood_v3"] if "OOD_V3" in
                                                                                              self.items else [])):
            self.predict(N2, s, BASE[s])
        self.judge()

    def scored_n3(self, n: int) -> list[str]:
        runs = RUNS[:n]
        for j, r in enumerate(runs):
            self.export(r, f"{THU}{2 + j:02d}:00:00")
            self.predict(r, "msv_id", 30)
            self.predict(r, "unseen_v92", 101)
        self.export(SHIP, THU + "11:00:00", runs)
        ood_too = ["ood_v3"] if "OOD_V3" in self.items else []
        for s in ("msv_id", "new_v9_ext5", "new_v9_ext6", "unseen_v92", "new_v9_ext7", "m1", *ood_too):
            self.predict(SHIP, s, BASE[s])
        if n > 4:
            self.export(SUB, THU + "11:00:00", runs[:4])
            for s in ("msv_id", "new_v9_ext5", "new_v9_ext6", "unseen_v92", *ood_too):
                self.predict(SUB, s, BASE[s])
        self.judge()
        return runs

    def look(self, cand: str, run: str, t: str, end=True, rc=0, sha=None, **agg) -> None:
        f = self.aggregate(run, **agg)
        os.utime(f, (when(t) + 300, when(t) + 300))
        pre = N.g.sha256_file(self.root / f"eval_v96/gate/{cand}/prelook.json")
        t1 = dt.datetime.fromtimestamp(when(t) + 600, N.g.CET).strftime("%Y-%m-%dT%H:%M:%S")
        with open(self.root / "logs/dev_access.log", "a") as log:
            log.write(f"{t}\ttools/v96/chain_v96_eval.sh\tV96-DEV-LOOK-START cand={cand} run={run} prelook_sha256={pre}\n")
            if end:
                log.write(f"{t1}\ttools/v96/chain_v96_eval.sh\tV96-DEV-LOOK-END cand={cand} run={run} rc={rc} "
                          f"aggregate_sha256={sha or N.g.sha256_file(f)}\n")

    def run(self, *argv: str) -> int:
        return self.n.main(list(argv))

    def decide(self, cand: str, phase: str) -> int:
        return self.run("decide", "--candidate", cand, "--phase", phase)

    def rec(self, cand: str, phase: str = "prelook") -> dict:
        return json.loads((self.root / f"eval_v96/gate/{cand}/{phase}.json").read_text())

    def refused(self, cand: str) -> str:
        fs = sorted((self.root / f"eval_v96/gate/{cand}").glob("refused_*.json"), key=lambda p: p.stat().st_mtime)
        return json.loads(fs[-1].read_text())["refused"]


BASE = {"msv_id": 30, "new_v9_ext5": 10, "new_v9_ext6": 10, "unseen_v92": 100, "new_v9_ext7": 20, "m1": 40, "ood_v3": 50}
REAL = N.P.parse((REPO / "tools/v96/PINS.txt").read_text())[0] if N else {}


@pytest.fixture
def root():
    AREA.joinpath("claude-1004/v96_stage2").mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="gate_", dir=AREA / "claude-1004/v96_stage2"))
    yield d
    shutil.rmtree(d)


@pytest.fixture
def fake(root, monkeypatch):
    return Fake(root, monkeypatch)


@pytest.fixture
def probed(root, monkeypatch):
    return Fake(root, monkeypatch, probe=True)


# --- the plan: X, freeze, exports, cutoffs ---------------------------------------------------------------------------------
def plan(w: Fake, cand: str, t: str | None = None) -> dict:
    if t:
        w.at(t)
    pins = w.n.load_pins("stage1", {})
    return w.n.make_plan(cand, pins, w.n.now())


def names(p: dict) -> list[str]:
    return [r["name"] for r in p["runs"]]


def test_n3_plan_seven_runs_at_the_seventh_export(fake):
    for j, r in enumerate(RUNS):
        assert plan(fake, "N3", THU + "09:00:00")["status"] == "NOT_YET"
        fake.export(r, f"{THU}0{j}:30:00")
    p = plan(fake, "N3")
    assert p["status"] == "GO" and names(p) == RUNS and p["decision_time"].hour == 6
    assert (p["ship"], p["sub"], p["sub_ingredients"]) == (SHIP, SUB, RUNS[:4]) and p["R"] == {"primary": F1, "rc5": T3}


def test_n3_plan_at_the_cutoff_and_the_sub_soup_rule(fake):
    for r, t in ((RUNS[0], "01"), (RUNS[2], "02"), (RUNS[3], "03"), (RUNS[4], "04")):     # seed 2 has no export
        fake.export(r, f"{THU}{t}:00:00")
    assert plan(fake, "N3", THU + "11:59:59")["status"] == "NOT_YET"
    p = plan(fake, "N3", THU + "12:00:00")
    four = [RUNS[0], RUNS[2], RUNS[3], RUNS[4]]
    assert p["status"] == "GO" and names(p) == four and p["sub"] == p["ship"] == SHIP and p["sub_ingredients"] == four
    fake.export(RUNS[5], THU + "12:00:00")                                     # exactly at the cutoff: counted
    fake.export(RUNS[1], THU + "12:00:01")                                     # after it: ignored
    p = plan(fake, "N3", THU + "15:00:00")
    assert names(p) == [*four, RUNS[5]] and p["sub"] == SUB and p["sub_ingredients"] == four


def test_a_seventh_export_after_the_cutoff_does_not_count(fake):
    for r, t in zip(RUNS, [THU + "05:00:00"] * 6 + [THU + "13:00:00"]):
        fake.export(r, t)
    p = plan(fake, "N3", THU + "14:00:00")
    assert names(p) == RUNS[:6] and p["decision_time"].hour == 12 and p["sub"] == SUB


def test_n3_plan_with_three_runs_waits_for_the_fourth_until_friday_eight(fake):
    for r in RUNS[:3]:
        fake.export(r, THU + "05:00:00")
    assert plan(fake, "N3", THU + "12:00:00")["status"] == "NOT_YET"
    assert plan(fake, "N3", "2026-12-25T08:00:00")["status"] == "NOT_YET"
    late = plan(fake, "N3", "2026-12-25T08:00:01")
    assert late["status"] == "ABANDONED" and "fewer than 4" in late["why"]
    fake.export(RUNS[5], "2026-12-25T08:00:00")
    fake.export(RUNS[6], "2026-12-25T08:00:01")
    p = plan(fake, "N3", "2026-12-25T09:00:00")
    assert p["status"] == "GO" and names(p) == [*RUNS[:3], RUNS[5]] and p["ship"] == p["sub"]


def test_a_fourth_export_after_friday_eight_is_too_late(fake):
    for r, t in zip(RUNS, [THU + "05:00:00"] * 3 + ["2026-12-25T08:00:01"]):
        fake.export(r, t)
    assert plan(fake, "N3", "2026-12-25T08:30:00")["status"] == "ABANDONED"


def test_an_export_time_is_recorded_once(fake):
    fake.export(N2, THU + "02:00:00")
    first = plan(fake, "N2")["decision_time"]
    os.utime(fake.root / f"logs/export_{N2}.log", (when(THU + "11:00:00"),) * 2)
    assert plan(fake, "N2")["decision_time"] == first
    assert json.loads((fake.root / "eval_v96/gate/export_times.json").read_text())[N2]["time"] == THU + "02:00:00+01:00"
    (fake.root / f"logs/export_{RUNS[0]}.log").write_text('{"ok": false}')     # a failed export is none
    assert names(plan(fake, "N3")) == []


@pytest.mark.parametrize("v,n2,n3", [
    (WED + "18:00:00", "GO", "GO"), (WED + "18:00:01", "GO", "ABANDONED"), (THU + "06:00:00", "GO", "ABANDONED"),
    (THU + "06:00:01", "ABANDONED", "ABANDONED")])
def test_the_freeze_cutoffs(fake, v, n2, n3):
    for r in [*RUNS, N2]:
        fake.export(r, THU + "09:00:00")
    fake.verified(v)
    fake.write_pins()
    assert (plan(fake, "N2")["status"], plan(fake, "N3")["status"]) == (n2, n3)


def test_an_unverified_freeze_waits_until_its_cutoff(fake):
    fake.verified(WED + "10:00:00", verdict="FAIL")
    fake.write_pins()
    got = [plan(fake, c, t)["status"] for c, t in (("N3", WED + "18:00:00"), ("N3", WED + "18:00:01"),
                                                   ("N2", THU + "06:00:00"), ("N2", THU + "06:00:01"))]
    assert got == ["NOT_YET", "ABANDONED", "NOT_YET", "ABANDONED"]
    fake.verified(WED + "10:00:00", minimum_wave_ok=False)
    with pytest.raises(fake.n.Refused):
        fake.n.verified_at()


def test_a_cancelled_wave_abandons_both(fake):
    (fake.round / "WAVE_CANCELLED").write_text("below the minimum\n")
    assert [fake.decide(c, "prelook") for c in ("N2", "N3")] == [10, 10]
    assert fake.rec("N2")["status"] == fake.rec("N3")["status"] == "ABANDONED"


def test_n2_is_decided_by_friday_twenty(fake):
    assert plan(fake, "N2", "2026-12-25T20:00:00")["status"] == "NOT_YET"
    fake.export(N2, "2026-12-25T19:00:00")
    p = plan(fake, "N2", "2026-12-25T20:00:00")
    assert p["status"] == "GO" and p["ship"] == N2 and p["sub"] is None and p["R"] == {"primary": T2, "rc5": T2}
    assert plan(fake, "N2", "2026-12-25T20:00:01")["status"] == "ABANDONED"


def test_n2s_comparator_is_settled_by_the_records_of_g5_and_v(fake):
    fake.pin("G5_PRELOOK", js(fake.root / "old/g5.json", {"status": "LOOK_AUTHORIZED"}))
    fake.write_pins()
    with pytest.raises(fake.n.Refused, match="G5_PRELOOK"):
        plan(fake, "N2")


@pytest.mark.parametrize("final,pre,state", [
    ("PASSED", None, "PASSED"), ("PASSED", "NOT_PASSED", "PASSED"), ("NOT_PASSED", None, "DECIDED"),
    ("DROPPED", None, "DECIDED"), ("NO_MOE", None, "DECIDED"), ("ABANDONED", None, "DECIDED"),
    (None, "NOT_PASSED", "DECIDED"), (None, "NO_MOE", "DECIDED"), (None, "LOOK_AUTHORIZED", "DUE"), (None, "PASSED", "DUE"),
    (None, None, "DUE"), ("ADOPTED", None, "DUE"), ("garbage", "NOT_PASSED", "DUE")])
def test_x_state(fake, final, pre, state):
    for name, st in (("final", final), ("prelook", pre)):
        f = fake.root / f"x/{name}.json"
        f.unlink(missing_ok=True)
        if st:
            f.write_text("{not json" if st == "garbage" else json.dumps({"status": st}))
    assert fake.n.x_state(fake.pins) == state


def test_n3_waits_for_x_and_n2_does_not(fake, capsys):
    (fake.root / "x/final.json").unlink()
    js(fake.root / "x/prelook.json", {"status": "LOOK_AUTHORIZED"})
    for r in [*RUNS, N2]:
        fake.export(r, THU + "02:00:00")
    assert fake.run("plan", "--candidate", "N2") == 0
    capsys.readouterr()
    assert fake.run("plan", "--candidate", "N3") == 3
    p = json.loads(capsys.readouterr().out)
    assert p["status"] == "NOT_YET" and p["x_state"] == "DUE" and names(p) == RUNS and p["test"] is True
    assert fake.decide("N3", "prelook") == 2 and "X has no record" in fake.refused("N3")
    assert not (fake.root / "eval_v96/gate/N3/prelook.json").exists()


def test_x_passed_abandons_n3_from_the_status_alone(fake, monkeypatch, capsys):
    """No stage-2 pin and no file of N3 is needed or opened, nothing more is read, and N2 goes on."""
    runs = fake.scored_n3(4)
    js(fake.root / "x/final.json", {"status": "PASSED"})
    for k in fake.n.P.KIND[2]:
        fake.pins[k] = "TO_FILL"
    fake.write_pins(checked=False)
    for bad in ("own_set_bars", "weights"):
        monkeypatch.setattr(fake.n, bad, lambda *a: pytest.fail("a statistic was read"))
    assert fake.run("plan", "--candidate", "N3") == 10
    assert fake.decide("N3", "prelook") == 10
    r = fake.rec("N3")
    assert r["status"] == "ABANDONED" and "X passed" in r["why"] and "bars" not in r and "inputs" not in r
    assert set(r["pins"]) == set(fake.n.P.KIND[1]) and names(r["plan"]) == runs
    capsys.readouterr()
    assert fake.run("plan", "--candidate", "N2") == 3 and "sft_t2" in capsys.readouterr().out


def test_after_x_passed_no_n3_prediction_is_read(fake):
    fake.scored_n3(4)
    assert fake.run("format", "--run", RUNS[0]) == 0
    js(fake.root / "x/final.json", {"status": "PASSED"})
    for run in (RUNS[0], SHIP, SUB):
        assert fake.run("format", "--run", run) == 2
    assert fake.run("format", "--run", F1) == 0 and fake.run("format", "--run", "sft_other") == 2


# --- whole decisions -------------------------------------------------------------------------------------------------------
def test_n2_with_an_absent_probe_adopted(fake):
    fake.scored_n2()
    assert fake.decide("N2", "prelook") == 0, fake.refused("N2")
    r = fake.rec("N2")
    assert r["status"] == "LOOK_AUTHORIZED" and r["test"] is True and r["R"] == {"primary": T2, "rc5": T2}
    applies = {k: b["applies"] for k, b in r["bars"].items()}
    assert applies == {"NB1": True, "NB2": True, "NB3": True, "NS": True, "NB4": False, "NB5": True, "NP": True, "NI": False,
                       "NM1": False}
    assert r["bars"]["NM1"]["rows"][0]["diff_points"] == 0 and {b["side"] for b in r["bars"].values()} == {"run"}
    assert r["probe"]["blind"] and r["probe"]["blind_cells"] == ["endoscopy", "anterior-segment OCT"]
    assert r["reported"]["run_sd_proxy_points_of_g5s_runs"] == {"N": 5, "sd": 1.2} and "error" not in r["reported"]
    assert r["stage1_block"].startswith("# === STAGE 1") and "STAGE 2" not in r["stage1_block"]
    assert (fake.root / "eval_v96/gate/N2/prelook.json").stat().st_mode & 0o777 == 0o444
    assert fake.decide("N2", "prelook") == 2 and "decided once" in fake.refused("N2")
    assert fake.decide("N2", "final") == 2                                     # no look yet
    fake.look("N2", N2, THU + "13:00:00", correct=1000)
    fake.at(THU + "13:30:00")
    assert fake.decide("N2", "final") == 0, fake.refused("N2")
    f = fake.rec("N2", "final")
    assert f["status"] == "ADOPTED" and f["margins"] == {"against_comparator": 0.0, "against_rc5": -1.52}
    assert f["dev"][N2]["malformed"] == 0 and set(f["dev"]) == {N2, T2} and f["prelook_sha256"]
    assert fake.run("plan", "--candidate", "N2") == 10


@pytest.mark.parametrize("n_runs", [4, 7])
def test_n3_with_a_filled_probe_adopted(probed, n_runs):
    runs = probed.scored_n3(n_runs)
    assert probed.decide("N3", "prelook") == 0, probed.refused("N3")
    r = probed.rec("N3")
    assert all(b["applies"] and b["pass"] for b in r["bars"].values()) and names(r["plan"]) == runs
    sides = {k: b["side"] for k, b in r["bars"].items()}
    assert {k for k, s in sides.items() if s == "sub"} == {"NB1", "NB2", "NB3", "NS", "NI"}
    assert {x["against"] for x in r["bars"]["NB1"]["rows"]} == {x["against"] for x in r["bars"]["NB2"]["rows"]} == {F1, T3}
    assert {x["against"] for x in r["bars"]["NB3"]["rows"]} == {F1} and r["bars"]["NB4"]["N"] == n_runs
    assert {x["against"] for x in r["bars"]["NB5"]["rows"]} == {"fixed", F1, T3}
    assert set(r["weights"]["soups"]) == ({SHIP} if n_runs == 4 else {SHIP, SUB})
    assert ("NB1_ship" in r["reported"]) is (n_runs == 7) and "error" not in r["reported"]
    assert r["probe"]["blind"] is False and r["probe"]["blind_cells"] == ["anterior-segment OCT"]
    probed.look("N3", SHIP, THU + "13:00:00", correct=985)                     # -0.39 base: inside -0.5, not inside 0
    probed.at(THU + "13:30:00")
    assert probed.decide("N3", "final") == 0, probed.refused("N3")
    assert probed.rec("N3", "final")["margins"]["against_comparator"] == -0.5


def test_the_same_dev_loss_fails_when_the_probe_is_blind(fake):
    fake.scored_n3(4)
    assert fake.decide("N3", "prelook") == 0, fake.refused("N3")
    fake.look("N3", SHIP, THU + "13:00:00", correct=985)
    fake.at(THU + "13:30:00")
    assert fake.decide("N3", "final") == 10
    f = fake.rec("N3", "final")
    assert f["status"] == "NOT_ADOPTED" and "NB6" in f["why"] and f["probe"]["blind"]


def test_the_data_harm_bars_read_the_sub_soup_and_the_others_the_shipped_soup(probed):
    probed.scored_n3(5)
    for s in ("msv_id", "new_v9_ext5", "unseen_v92", "ood_v3"):                # the sub-soup is much worse ...
        probed.predict(SUB, s, 100 if s != "new_v9_ext5" else 40)
    probed.predict(SHIP, "new_v9_ext7", 75)                                    # ... and the shipped soup learned nothing
    probed.predict(SHIP, "m1", 50)
    assert probed.decide("N3", "prelook") == 10
    r = probed.rec("N3")
    failed = {k for k, b in r["bars"].items() if b["pass"] is False}
    assert failed == {"NB1", "NB2", "NS", "NI", "NP", "NM1"}                   # the proxy did not change
    assert r["status"] == "NOT_ADOPTED" and all(k in r["why"] for k in failed)
    assert r["reported"]["NB1_ship"]["pass"] is True
    assert probed.decide("N3", "final") == 2                                   # no look was authorized


@pytest.mark.parametrize("cand,change,bar", [
    ("N3", lambda w: w.predict(SHIP, "unseen_v92", 102), "NB4"),               # 0.5 points under the runs' mean
    ("N3", lambda w: w.predict(SHIP, "msv_id", 30, 1), "NB4"),                 # Pass 2: -1.11 under the runs' mean
    ("N2", lambda w: w.predict(N2, "unseen_v92", 104), "NB3"),                 # -2.0 against -1.5
    ("N2", lambda w: w.predict(N2, "msv_id", range(196, 230)), "NS"),          # -4 wrong items more on one slice
])
def test_single_failures_before_the_look(fake, cand, change, bar):
    fake.scored_n2() if cand == "N2" else fake.scored_n3(4)
    change(fake)
    assert fake.decide(cand, "prelook") == 10, fake.refused(cand)
    assert bar in fake.rec(cand)["why"]


@pytest.mark.parametrize("soup,bar", [(SHIP, "NB4"), (SUB, "NB3")])
def test_the_proxy_bars_read_their_own_soup(fake, soup, bar):
    fake.scored_n3(5)
    fake.predict(soup, "unseen_v92", 103)                                      # -1.5 against F1, -1.0 under the runs' mean
    assert fake.decide("N3", "prelook") == 10, fake.refused("N3")
    assert {k for k, b in fake.rec("N3")["bars"].items() if b["pass"] is False} == {bar}


def test_a_truncated_reply_and_a_grader_string_fail_nb5(fake):
    fake.scored_n2()
    f = fake.root / f"eval_v96/{N2}/official_new_v9_ext7/preds.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    rows[99]["truncated"] = True                                               # the comparator has none on ext7
    rows[98]["raw"] = json.dumps({"final_answer": "cat", "rationale": "the judge likes this"})
    jl(f, rows)
    assert fake.decide("N2", "prelook") == 10 and fake.rec("N2")["why"].endswith("look: NB5")
    bad = {r["what"] for r in fake.rec("N2")["bars"]["NB5"]["rows"] if not r["pass"]}
    assert "truncated" in bad and "grader_compliance" in bad


def truncate(w: Fake, run: str, folder: str, js_: list[int], raw=None) -> None:
    f = w.root / f"eval_v96/{run}/{folder}/preds.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    for j in js_:
        rows[j].update({"truncated": True, **({"raw": raw} if raw is not None else {})})
    jl(f, rows)


OWN_FOLDERS = ["official_v1cu_f", "official_v1cu_meta", "official_new_v9_ext5", "official_new_v9_ext5_meta", "official_new_v9_ext6",
               "official_new_v9_ext6_meta", "official_unseen_v92", "official_unseen_v92_meta", "official_counting_m1_v1"]


@pytest.mark.parametrize("folder", OWN_FOLDERS)
def test_n2_may_have_five_truncated_replies_in_all_whatever_the_file(fake, folder):
    fake.scored_n2()
    p = plan(fake, "N2")
    truncate(fake, N2, folder, [0, 1, 2, 3])
    truncate(fake, N2, "official_unseen_v92" if folder != "official_unseen_v92" else "official_v1cu_f", [7])
    assert fake.n.own_set_bars("N2", fake.pins, p)["bars"]["NB5"]["pass"]      # five in two files
    truncate(fake, N2, folder, [4])
    b = fake.n.own_set_bars("N2", fake.pins, p)["bars"]["NB5"]
    assert not b["pass"] and [r["what"] for r in b["rows"] if not r["pass"]] == ["truncated"]


def test_n2s_record_names_the_limit_and_its_source(fake):
    fake.scored_n2()
    truncate(fake, N2, "official_counting_m1_v1", [0, 1])
    truncate(fake, N2, "official_unseen_v92_meta", [0, 1, 2])
    assert fake.decide("N2", "prelook") == 0, fake.refused("N2")
    r = fake.rec("N2")
    x = r["bars"]["NB5"]["truncated_limit"]
    assert (x["max"], x["total"], x["per_set"]["m1"], x["per_set"]["unseen_v92"]) == (5, 5, 2, 3)
    assert x["replies"] == sum(len(fake.items[k]) for k in fake.items if k not in ("NEW7_P1", "NEW7_P2"))
    assert (x["item"], x["doc"], x["approved_at"]) == ("LA-2", "docs/overhaul_addendum_t2_27b_2026-12-22.md",
                                                       "2026-12-22T15:45:08+01:00") and "A6" in x["amendment"]
    text = (fake.root / "eval_v96/gate/N2/prelook.txt").read_text()
    assert x["rule"] in text and "LA-2, approved 2026-12-22 15:45:08" in r["reading"]


@pytest.mark.parametrize("folder", ["official_v1cu_meta", "official_unseen_v92_meta", "official_new_v9_ext5_meta",
                                    "official_new_v9_ext6_meta"])
def test_five_truncated_pass_2_replies_that_do_not_parse_pass_n2_and_six_fail(fake, folder):
    """From the stored replies through the real parser to the bar (AMENDMENTS.md A9)."""
    fake.scored_n2()
    p, cut = plan(fake, "N2"), '{"predicted_metadata": {"modality": "endo'
    name = next(s for s, x in fake.n.SETS.items() if x[1] == folder)
    truncate(fake, N2, folder, [0, 1, 2, 3, 4], raw=cut)
    b = fake.n.own_set_bars("N2", fake.pins, p)["bars"]["NB5"]
    x = b["truncated_limit"]
    assert b["pass"] and x["pass2_truncated"][name] == x["pass2_truncated_unparsed"][name] == x["total"] == 5
    assert x["pass2_decision"] == fake.n.PASS2_DECISION and "A9" in x["amendment"]
    truncate(fake, N2, folder, [5], raw=cut)
    b = fake.n.own_set_bars("N2", fake.pins, p)["bars"]["NB5"]
    assert not b["pass"] and [r["what"] for r in b["rows"] if not r["pass"]] == ["truncated"]


def test_a_whole_pass_2_reply_that_does_not_parse_fails_n2(fake):
    fake.scored_n2()
    f = fake.root / f"eval_v96/{N2}/official_v1cu_meta/preds.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    rows[0]["raw"] = '{"predicted_metadata": {"modality": "endo'
    jl(f, rows)
    truncate(fake, N2, "official_v1cu_meta", [1], raw=rows[0]["raw"])
    b = fake.n.own_set_bars("N2", fake.pins, plan(fake, "N2"))["bars"]["NB5"]
    assert not b["pass"] and [r["what"] for r in b["rows"] if not r["pass"]] == ["parsed, of those not truncated"]


def test_n2s_nb5_needs_every_reply_of_the_counting_slice(fake):
    fake.scored_n2()
    f = fake.root / f"eval_v96/{N2}/official_counting_m1_v1/preds.jsonl"
    f.write_text("".join(f.read_text().splitlines(keepends=True)[:-1]))
    assert fake.decide("N2", "prelook") == 2 and "m1" in fake.refused("N2")


@pytest.mark.parametrize("folder", OWN_FOLDERS)
def test_n3s_limit_stays_zero_and_m1_stays_outside_it(fake, folder):
    fake.scored_n3(4)
    truncate(fake, SHIP, folder, [0])
    b = fake.n.own_set_bars("N3", fake.pins, plan(fake, "N3"))["bars"]["NB5"]
    assert b["pass"] is (folder == "official_counting_m1_v1") and "truncated_limit" not in b
    assert {r["set"] for r in b["rows"] if r["what"] == "truncated" and r["against"] == "fixed"} == {"msv_id + msv_new + unseen_v92"}


def test_ns_gates_n2_only_if_the_pin_says_so(fake):
    fake.scored_n2()
    fake.predict(N2, "msv_id", {*range(30), 200, 201, 202})                    # one slice exactly -3.0: passes
    assert fake.n.own_set_bars("N2", fake.pins, plan(fake, "N2"))["bars"]["NS"]["pass"]
    fake.predict(N2, "msv_id", {*range(26), *range(200, 204), *range(210, 210)})
    assert fake.n.own_set_bars("N2", fake.pins, plan(fake, "N2"))["bars"]["NS"]["pass"] is False      # one slice -4.0
    got = fake.n.own_set_bars("N2", {**fake.pins, "NS_N2_GATES": "no"}, plan(fake, "N2"))["bars"]["NS"]
    assert got["applies"] is False and got["pass"] is None


# --- cross-check, proxy ids, M1, records of the comparators ------------------------------------------------------------------
def world(w: Fake):
    return w.n.World(w.pins)


IDS = "items_matching_training_ids"


def test_items_in_v96as_training_leave_both_sides(fake):
    key, f = "MSVID_P1", fake.file("MSVID_P1")
    fake.xc[f] = {**fake.xc[f], "items_matching_training": 2, "by_msv_dataset": {"d1": 2}}
    fake.pin("XCHECK_EXT7", js(fake.root / "v9/xc7.json", fake.xc))
    assert len(world(fake).excluded(key)) == 100                               # no ids: every item of the hit dataset
    ids = ["MSVID_P1-0100", "MSVID_P1-0101"]
    fake.pin("XCHECK_DETAIL_V96A", js(fake.round / "detail.json", {f: {"items": 300, IDS: ids}}))
    w = world(fake)
    assert w.excluded(key) == set(ids) and len(w.keep("msv_id", w.side(T3, "msv_id"))) == 298
    # not the count, not an id of the file, a record without ids, not a record of proxy96_detail.py
    for bad in ({IDS: ids[:1]}, {IDS: [*ids[:1], "unknown"]}, {"items": 300}, ids):
        fake.pin("XCHECK_DETAIL_V96A", js(fake.round / "detail.json", {f: bad}))
        with pytest.raises(fake.n.Refused):
            world(fake).excluded(key)
    del fake.xc[f]
    fake.pin("XCHECK_EXT7", js(fake.root / "v9/xc7.json", fake.xc))
    fake.pin("XCHECK_DETAIL_V96A", js(fake.round / "detail.json", {}))
    with pytest.raises(fake.n.Refused, match="covers"):
        world(fake).excluded(key)
    assert world(fake).excluded("NEW7_P1") == set()


def test_the_proxy_ids_must_be_the_pinned_lists(fake):
    f = fake.round / "proxy96_ids1.txt"
    ids = f.read_text().splitlines()
    assert world(fake).proxy_ids() == ids
    for bad in (ids[1:], [*ids, "zz-not-an-item"], ids[::-1]):
        f.write_text("\n".join(bad) + "\n")
        with pytest.raises(fake.n.Refused, match="pinned"):
            world(fake).proxy_ids()
        if bad != ids[1:]:                                                     # pinned, but not sorted proxy ids
            with pytest.raises(fake.n.Refused, match="sorted"):
                fake.n.World({**fake.pins, "PROXY96_IDS1_SHA256": N.g.sha256_file(f)}).proxy_ids()


def test_m1_validity_against_v96a(fake):
    def m1(**change):
        rep = {"unreadable": 0, "reference_hits": 0, "training_hit_items": ["c001"],
               "training_indexes": {"v94_training": {}, "frozen_v96a": {}}, **change}
        fake.pin("M1_VALIDITY_V96A", js(fake.round / "m1.json", rep))
        return world(fake).m1()
    assert m1() == {"valid": True, "removed": ["c001"]}
    assert not m1(unreadable=1)["valid"] and not m1(reference_hits=1)["valid"]
    with pytest.raises(fake.n.Refused):                                        # not checked against v9.6a
        m1(training_indexes={"v94_training": {}})


@pytest.mark.parametrize("change", ["rows", "old_count", "not_ready", "d_sha"])
def test_the_freeze_its_marker_and_v94s_rows_must_agree(fake, change):
    world(fake).check_data()
    man = json.loads(fake.manifest.read_text())
    if change == "old_count":
        man["data"]["rows_per_dataset"].update(d0=599, new_a=101)
    js(fake.manifest, man)
    fake.pin("V96A_FREEZE_MANIFEST", fake.manifest)
    fake.verified(WED + "10:00:00", **{"rows": {"rows": 1099}, "not_ready": {"ready_ids": []},
                                       "d_sha": {"d_sha": "b" * 64}}.get(change, {}))
    with pytest.raises(fake.n.Refused):
        world(fake).check_data()


def test_comparators_sides_come_from_their_own_pinned_records(fake):
    assert fake.run("check-pins", "--for", "N3", "--loaders") == 0 and fake.run("check-pins", "--for", "N2", "--loaders") == 0
    f = fake.root / "old" / F1 / "official_v1cu_f/preds.jsonl"
    f.write_text(f.read_text() + "\n")                                         # not the file F1's record used
    with pytest.raises(fake.n.Refused, match="F1's record"):
        world(fake).side(F1, "msv_id")
    fake.pin("RC5T3_MSVID_REPORT", js(fake.root / "old/r.json", {"models": {T3: {
        "official_v1cu_f": {"n": 300, "strict": 0.91, "status": {"ok": 300}},
        "official_v1cu_meta": {"n": 90, "strict": 1.0, "status": {"ok": 90}}}}}))
    with pytest.raises(fake.n.Refused, match="does not reproduce"):
        world(fake).side(T3, "msv_id")
    (fake.root / "old/S_1/verdicts.jsonl").write_text("")
    with pytest.raises(fake.n.Refused, match="judge file"):
        world(fake).side(T3, "new_v9_ext5")


def test_judge_stages_a_later_one_wins_and_null_counts_as_wrong(fake):
    fake.predict(N2, "msv_id", 30)
    fake.judge()                                                               # verdict 0 on 'dog'
    assert sum(world(fake).side(N2, "msv_id")["p1"].values()) == 270
    fake.pair(fake.root / "eval_v96/judge/S_20261224T010000_n2", ["MSVID_P1"], 1)
    w = world(fake)
    assert sum(w.side(N2, "msv_id")["p1"].values()) == 300 and w.cache("new").conflicts == 1
    fake.pair(fake.root / "eval_v96/judge/X_20261224T020000_n2", ["MSVID_P1"], 0)          # a failed stage is not read
    assert sum(world(fake).side(N2, "msv_id")["p1"].values()) == 300
    shutil.rmtree(fake.root / "eval_v96/judge")
    with pytest.raises(fake.n.Refused, match="need a judge verdict"):
        world(fake).side(N2, "msv_id")
    fake.pair(fake.root / "eval_v96/judge/S_20261224T030000_n2", ["MSVID_P1"], None)       # unparsable after the retry
    s = world(fake).side(N2, "msv_id")
    assert sum(s["p1"].values()) == 270 and s["judged_null"] == 30


def test_format_prints_no_accuracy(fake, capsys):
    fake.scored_n2()
    capsys.readouterr()
    assert fake.run("format", "--run", N2) == 0
    text = capsys.readouterr().out
    got = json.loads(text)
    assert set(got["sets"]) == {"msv_id", "new_v9_ext5", "new_v9_ext6", "unseen_v92", "new_v9_ext7", "m1"}
    assert set(re.findall(r'"([a-z_]+)":', text)) <= {"test", "run", "sets", "msv_id", "unseen_v92", "n", "truncated",
                                                      "grader_guard", "grader_compliance", "parse_ok", "truncated_unparsed"}
    assert got["sets"]["msv_id"]["pass1"]["parse_ok"] == 300
    f = fake.root / f"eval_v96/{N2}/official_v1cu_f/preds.jsonl"
    f.write_text("".join(f.read_text().splitlines(keepends=True)[:-1]))        # incomplete
    assert fake.run("format", "--run", N2) == 2


# --- weights and the training chain --------------------------------------------------------------------------------------------
def test_the_soups_must_be_made_from_the_plans_runs(fake):
    runs = fake.scored_n3(5)
    p = plan(fake, "N3")
    assert set(fake.n.weights(p)["soups"]) == {SHIP, SUB}
    fake.export(SUB, THU + "11:00:00", [runs[0], runs[1], runs[2], runs[4]])   # not the first four
    with pytest.raises(fake.n.Refused, match="in this order"):
        fake.n.weights(p)
    fake.export(SUB, THU + "11:00:00", runs[:4])
    (fake.root / "ckpt" / runs[1] / "export/model.safetensors").write_text("other weights")
    with pytest.raises(fake.n.Refused, match="changed since"):
        fake.n.weights(p)


@pytest.mark.parametrize("bad", ["D_SHA", "log", "name"])
def test_the_chain_must_have_trained_the_runs_on_v96a(fake, bad):
    s, log = Path(fake.file("N3_TRAIN_CHAIN")), Path(fake.pins["N3_TRAIN_LOG"])
    assert fake.n.training_chain("N3", fake.pins, RUNS)["D_ROWS"] == 1100
    if bad == "log":
        log.write_text(log.read_text().replace("a" * 64, "b" * 64))
    else:
        s.write_text(s.read_text().replace(*{"D_SHA": ("a" * 64, "b" * 64), "name": (RUNS[1] + " ", "")}[bad]))
    with pytest.raises(fake.n.Refused):
        fake.n.training_chain("N3", fake.pins, RUNS)


# --- the dev look and the final phase ---------------------------------------------------------------------------------------------
@pytest.fixture
def looked(fake):
    fake.scored_n2()
    assert fake.decide("N2", "prelook") == 0, fake.refused("N2")
    fake.at(THU + "13:30:00")
    return fake


@pytest.mark.parametrize("problem,say", [
    ("no_end", "1 START and 0 END"), ("two_looks", "2 START"), ("rc", "rc=0"), ("sha", "aggregate's sha256"),
    ("before", "not written during"), ("rc5_t2", f"aggregate of {T2}"), ("rc5_t3", f"aggregate of {T3}"),
    ("prelook", "this prelook record"), ("order", "in order")])
def test_the_final_phase_refuses(looked, problem, say):
    t = THU + ("11:00:00" if problem == "before" else "13:00:00")
    looked.look("N2", N2, t, end=problem != "no_end", rc=1 if problem == "rc" else 0,
                sha="0" * 64 if problem == "sha" else None)
    if problem == "two_looks":
        looked.look("N2", N2, THU + "13:15:00")
    if problem.startswith("rc5"):                                              # rc5's aggregates are re-hashed here
        looked.aggregate(T2 if problem == "rc5_t2" else T3, correct=1)
    if problem == "order":                                                     # the END line is older than the START
        log = looked.root / "logs/dev_access.log"
        log.write_text(log.read_text().replace(THU + "13:10:00", THU + "12:59:30"))
        os.utime(looked.root / f"logs/dev_scores/{N2}@cf3445ebef35.json", (when(THU + "13:00:00"),) * 2)
    if problem == "prelook":
        log = looked.root / "logs/dev_access.log"
        log.write_text(re.sub(r"prelook_sha256=\w+", f"prelook_sha256={'0' * 64}", log.read_text()))
    assert looked.decide("N2", "final") == 2 and say in looked.refused("N2")
    assert not (looked.root / "eval_v96/gate/N2/final.json").exists()


def test_rc5s_aggregates_are_not_opened_before_the_final_phase(fake):
    for run in (T3, T2, F1):
        (fake.root / f"logs/dev_scores/{run}@cf3445ebef35.json").unlink()
    fake.scored_n2()
    assert fake.decide("N2", "prelook") == 0, fake.refused("N2")


@pytest.mark.parametrize("trace", [f"logs/dev_scores/{N2}@cf3445ebef35.json", f"logs/eval_dev_{N2}.log", "line"])
def test_a_trace_of_an_earlier_look_refuses_the_prelook(fake, trace):
    fake.scored_n2()
    if trace == "line":
        (fake.root / "logs/dev_access.log").write_text(f"t\tx\tsnapshot {N2} \n")
    else:
        (fake.root / trace).write_text("{}")
    assert fake.decide("N2", "prelook") == 2 and "trace of a dev look" in fake.refused("N2")


def test_n2s_final_after_its_cutoff_is_abandoned_unread(looked, monkeypatch):
    looked.look("N2", N2, THU + "13:00:00")
    looked.at("2026-12-25T20:00:01")
    monkeypatch.setattr(looked.n, "final", lambda *a: pytest.fail("the look was read"))
    assert looked.decide("N2", "final") == 10
    r = looked.rec("N2", "final")
    assert r["status"] == "ABANDONED" and "dev" not in r and set(r["pins"]) == set(looked.n.P.KIND[1])


def test_n2s_final_written_after_its_cutoff_never_adopts(looked, monkeypatch):
    looked.look("N2", N2, "2026-12-25T19:00:00")
    looked.at("2026-12-25T19:59:00")
    real = looked.n.final

    def slow(*a):
        body = real(*a)
        assert body["status"] == "ADOPTED"
        looked.at("2026-12-25T20:00:01")
        return body
    monkeypatch.setattr(looked.n, "final", slow)
    assert looked.decide("N2", "final") == 10
    r = looked.rec("N2", "final")
    assert r["status"] == "ABANDONED" and "bars" not in r and "dev" not in r


@pytest.mark.parametrize("state,rc,status", [("PASSED", 10, "ABANDONED"), (None, 2, None)])
def test_x_at_n3s_final(fake, monkeypatch, state, rc, status):
    fake.scored_n3(4)
    assert fake.decide("N3", "prelook") == 0, fake.refused("N3")
    f = fake.root / "x/final.json"
    js(f, {"status": state}) if state else f.unlink()
    monkeypatch.setattr(fake.n, "final", lambda *a: pytest.fail("the look was read"))
    assert fake.decide("N3", "final") == rc
    if status:
        assert fake.rec("N3", "final")["status"] == status


def test_x_passing_while_the_bars_are_computed_keeps_nothing(fake, monkeypatch):
    fake.scored_n3(4)
    real = fake.n.prelook

    def during(*a):
        js(fake.root / "x/final.json", {"status": "PASSED"})
        return real(*a)
    monkeypatch.setattr(fake.n, "prelook", during)
    assert fake.decide("N3", "prelook") == 10
    r = fake.rec("N3")
    assert r["status"] == "ABANDONED" and "bars" not in r and "reported" not in r


# --- pins --------------------------------------------------------------------------------------------------------------------------
def test_to_fill_refuses_and_only_ood_v3_may_be_open_for_the_comparators(fake):
    assert fake.run("check-pins", "--for", "comparators") == 0
    fake.scored_n2()
    fake.pins["OOD_V3"] = "TO_FILL"
    fake.write_pins()
    assert fake.run("check-pins", "--for", "comparators") == 0 and fake.run("format", "--run", N2) == 0
    assert fake.run("check-pins", "--for", "N2") == 2 and fake.run("check-pins", "--for", "N3") == 2
    assert fake.decide("N2", "prelook") == 2 and "OOD_V3 is TO_FILL" in fake.refused("N2")
    fake.pins["NEW7_P2"] = "TO_FILL"
    fake.write_pins()
    assert fake.run("check-pins", "--for", "comparators") == 2


@pytest.mark.parametrize("change,say", [
    ("unchecked", "no PASS in"), ("failed_check", "no PASS in"), ("file", "NEW7_P1"), ("gate", "not the pinned N_GATE"),
    ("form", "does not have the form")])
def test_pin_refusals(fake, change, say):
    fake.scored_n2()
    if change == "unchecked":
        fake.pins["EVAL_JOB_LOG"] = "/other.log"
        fake.write_pins(checked=False)
    elif change == "failed_check":
        with open(fake.round / "V96_PINS_CHECKED.txt", "a") as f:
            f.write(f"{N.g.sha256_file(fake.pins_file)}  FAIL  /later_report.md\n")
    elif change == "file":
        with open(fake.file("NEW7_P1"), "a") as f:
            f.write("\n")
    else:
        fake.pins["N_GATE"] = f"{N.g.sha256_file(js(fake.root / 'g.py', 1))}  {fake.root / 'g.py'}" if change == "gate" else "x"
        fake.write_pins()
    assert fake.decide("N2", "prelook") == 2 and say in fake.refused("N2")


@pytest.mark.parametrize("key,value", [("NS_N2_GATES", "no"), ("EVAL_JOB_LOG", "/other.log")])
def test_a_filled_pin_never_changes_once_a_record_holds_it(looked, key, value):
    looked.look("N2", N2, THU + "13:00:00")
    looked.pins[key] = value
    looked.write_pins()
    for cand, phase in (("N2", "final"), ("N3", "prelook")):                   # N3's calls see N2's record too
        assert looked.decide(cand, phase) == 2 and "a filled pin never changes" in looked.refused(cand)
    assert looked.run("plan", "--candidate", "N3") == 2


def test_an_abandoned_record_binds_only_the_stage_1_pins(fake):
    fake.at("2026-12-25T20:00:01")
    fake.pins["OOD_V3"] = "TO_FILL"
    fake.write_pins(checked=False)
    assert fake.decide("N2", "prelook") == 10
    fake.pins["OOD_V3"] = "ABSENT"
    fake.write_pins()
    assert fake.run("check-pins", "--for", "N3") == 0


def test_the_stage_1_block_must_be_the_checked_commits(monkeypatch):
    text = (REPO / "tools/v96/PINS.txt").read_text()
    block = N.stage1_block(text)
    assert block.startswith("# === STAGE 1") and "UPLOAD_LATEST=" in block and "N_GATE=" not in block
    old = N.g.git_show(N.STAGE1_COMMIT, "tools/v96/PINS.txt")
    if old is None:
        pytest.skip("the stage-1 commit is not in this checkout")
    assert N.stage1_block(old.decode()) == block
    pins = N.P.parse(text)[0]
    monkeypatch.setattr(N.P, "check", lambda *a: (pins, []))
    monkeypatch.setattr(N.P, "git", lambda repo, *a: (0, pins["EVAL_TREE"].encode() if a[0] == "rev-parse" else b""))
    assert N.load_pins("stage1", {}) == pins
    monkeypatch.setattr(N.g, "git_show", lambda *a: text.replace("NS_N2_GATES=yes", "NS_N2_GATES=no").encode())
    with pytest.raises(N.Refused, match="stage-1 block differs"):
        N.load_pins("stage1", {})
    monkeypatch.setattr(N.g, "git_show", lambda *a: text.encode())
    monkeypatch.setattr(N.P, "git", lambda repo, *a: (0, b"other"))
    with pytest.raises(N.Refused, match="eval/ in /home/prachh/v/mmbu"):
        N.load_pins("stage1", {})
    for bad in ("KEY=1\n", block):
        with pytest.raises(N.Refused):
            N.stage1_block(bad)


# --- TEST mode and records --------------------------------------------------------------------------------------------------------
def test_test_mode_is_closed_on_both_sides(root, monkeypatch, capsys):
    for k, v in (("V96_TEST_NOW", THU + "12:00:00+01:00"), ("V96_TEST_ROOT", str(root)), ("V96_TEST", "yes")):
        monkeypatch.setenv(k, v)
        assert load().main(["plan", "--candidate", "N2"]) == 2 and "V96_TEST=1" in capsys.readouterr().err
        monkeypatch.delenv(k)
    monkeypatch.setenv("V96_TEST", "1")
    for bad in ("/home/prachh/work/mmbu", "/tmp/x", str(AREA)):
        monkeypatch.setenv("V96_TEST_ROOT", bad)
        assert load().main(["plan", "--candidate", "N2"]) == 2
    monkeypatch.setenv("V96_TEST_ROOT", str(root))
    (root / "eval_v96").symlink_to("/home/prachh/work/tmp")
    assert load().main(["plan", "--candidate", "N2"]) == 2 and "leaves the test root" in capsys.readouterr().err


def test_a_record_of_the_other_mode_refuses(fake):
    js(fake.root / "eval_v96/gate/N3/prelook.json", {"status": "ABANDONED"})
    assert fake.run("plan", "--candidate", "N2") == 2
    monkey = fake.n
    monkey.TEST = False                                                        # the real gate and a test record
    js(fake.root / "eval_v96/gate/N3/prelook.json", {"status": "ABANDONED", "test": True})
    with pytest.raises(monkey.Refused, match="test record"):
        monkey.read_records()


def test_a_record_is_written_once(root):
    f = root / "r.json"
    N.write_once(f, "one")
    with pytest.raises(N.Refused):
        N.write_once(f, "two")
    assert f.read_text() == "one" and [p.name for p in root.iterdir()] == ["r.json"]


def test_the_library_is_only_used_as_one():
    text = GATE_FILE.read_text()
    for name in ("check_pins", "items", "SETS", "proxy_ids", "export_time", "GateLock", "record_out", "prelook", "final",
                 "require_pins", "parse_pins", "PINS_FILE"):
        assert not re.search(rf"\bg\.{name}\b", text), name
    assert "eval_v95" not in text.replace("tools/v95", "")
