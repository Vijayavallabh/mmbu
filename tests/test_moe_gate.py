"""Tests of tools/moe/moe_gate.py, tools/moe/e5_read_proxy_t.py and tools/moe/score_moe.sh (the MoE pre-registration
code; docs/overhaul_addendum_moe_2026-12-20.md section 4, approved 2026-12-20 09:35 CET). Synthetic inputs only: no
model, no GPU, no MSV item, prediction or dev reply of a real run is read; the only real reads are git (the addenda at
the approved commit), tools/moe/RULE_STATUS.txt (as first committed and as filed now) and the repo's eval/ modules
(imported through tools/v95/v95_gate.py, unchanged). Every bar has a boundary test (exactly at the bar passes) and a
mutation test (one item or one unit past the bar fails). Every time is a fixed fake time. MOE_GATE_UNDER_TEST=<file>
runs these tests against another copy of the gate (mutation checks)."""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import os
import struct
import subprocess
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GATE_FILE = Path(os.environ.get("MOE_GATE_UNDER_TEST") or REPO / "tools" / "moe" / "moe_gate.py")
E5_FILE = REPO / "tools" / "moe" / "e5_read_proxy_t.py"
JOB_FILE = REPO / "tools" / "moe" / "score_moe.sh"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


g = _load(GATE_FILE, "moe_gate_under_test")
v = g.v
CET = g.CET


def T(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s).replace(tzinfo=CET)


def vec(n: int, ones, prefix="i") -> dict:
    on = set(range(ones)) if isinstance(ones, int) else set(ones)
    return {(f"{prefix}{j:05d}", 0): int(j in on) for j in range(n)}


def creds(n: int, k: int, prefix="m") -> dict:
    return {(f"{prefix}{j:05d}", 0): Fraction(int(j < k)) for j in range(n)}


def msv(run, p1, p2, ok1=None) -> dict:
    return {"run": run, "set": "msv_id", "p1": p1, "p2": p2, "ok1": len(p1) if ok1 is None else ok1, "n1": len(p1),
            "ok2": len(p2), "n2": len(p2), "truncated": 0, "grader_guard": 0, "grader_compliance": 0}


def keep_all(m) -> dict:
    return {"p1": sorted(m["p1"]), "p2": sorted(m["p2"])}


@pytest.fixture
def fast_boot(monkeypatch):
    monkeypatch.setattr(v, "BOOT", 400)


# --- the transcription ----------------------------------------------------------------------------------------------
def test_constants_transcribe_the_addendum():
    assert g.BAR_X1 == Fraction(-1, 100) and g.BAR_X2 == Fraction(-2, 100) and g.X3_GAIN == Fraction(2, 100)
    assert g.BAR_X4 == Fraction(-3, 100) and g.BAR_X6 == Fraction(-1, 100) and g.PARSE_P1 == (997, 1000)
    assert g.X7_UTILS == ("0.92", "0.90") and g.X7_VLLM == "0.32.0" and g.X7_MAX_S_PER_Q == 10
    assert g.X8B_MARGIN == Decimal("0.0157") and g.B6C_RC5_BOUND == 55 and v.BOOT == 4000
    assert g.SEEDS == {"x3": 2, "x4": 4, "x6": 0} and v.SEED["msv"] == 0 and v.SEED["b2"] == 3
    assert g.PMAX == 4_660_000_000 and g.P_R == 729_738_304
    assert g.EXPECTED["XU"] == {"total": 34_614_191_472, "active": 3_408_569_712, "num_experts": 256}
    assert g.EXPECTED["XP"] == {"total": 11_446_560_112, "active": 3_393_496_432, "num_experts": 72}
    assert g.XP_UNTRIMMED == {"total": 11_939_550_576, "active": 3_886_486_896, "num_experts": 72}
    assert (g.MOE_CAP_TOTAL, g.MOE_CAP_ACTIVE) == (12_000_000_000, 4_000_000_000)
    assert (g.TOP_K, g.BASE_EXPERTS, g.XP_EXPERTS, g.LAYERS, g.HIDDEN) == (8, 256, 72, 40, 2048)
    assert (g.VOCAB_FULL, g.VOCAB_TRIMMED) == (248_320, 127_961) and g.E5_T_BAR == Fraction(93, 1000)
    c = g.CUTOFFS
    assert c["K1"].isoformat() == "2026-12-21T06:00:00+01:00" and c["K2"].isoformat() == "2026-12-21T12:00:00+01:00"
    assert c["K3"].isoformat() == "2026-12-22T12:00:00+01:00"
    assert c["K4_FLOOR"].isoformat() == "2026-12-23T18:00:00+01:00" and c["K4_CAP"].isoformat() == "2026-12-25T00:00:00+01:00"
    assert c["UPLOAD_CUTOFF"].isoformat() == "2026-12-28T12:00:00+01:00"
    assert c["GPU_RELEASE_LATEST"].isoformat() == "2026-12-23T18:00:00+01:00"
    assert g.K4_AFTER_R == dt.timedelta(hours=6) and g.K5_AFTER_K4 == dt.timedelta(hours=24)
    assert g.FLOOR_GB == 300 and g.SAVE_PEAK_GB == {"heal": 218, "xu_seed": 339} and g.E10_ROUTE_MIN_GIB == 640
    assert [gb for _, gb in g.PLAN_RESERVE_GB] == [450, 380, 280, 185, 95, 40]
    assert g.RUN1 == "sft_t3_q36moe_v94_nr" and g.RUN1_STEPS == 10124 and g.SEED_ORDER == (42, 2, 3)
    assert g.BASE_REVISION.startswith("345d467b") and g.V94_DATA_SHA256.startswith("1245c328")
    assert g.ADDENDUM_COMMIT.startswith("464afbb") and g.APPROVAL_COMMIT.startswith("16e93b6")
    assert g.XU_RECIPE["--freeze_parameters_regex"] == r"\.mlp\.experts\." and g.XU_RECIPE["--learning_rate"] == "2e-5"
    assert g.XU_RECIPE["--router_aux_loss_coef"] == "0.001" and g.XP_RECIPE["--learning_rate"] == "1e-5"
    assert g.XP_RECIPE["--trainable_parameters_regex"] == (
        r"^model\.language_model\.layers\.[0-9]+\.mlp\.(experts\.gate_up_proj|gate\.weight|"
        r"shared_expert\.(gate_proj|up_proj)\.weight)$")
    assert g.XP_RECIPE["--freeze_parameters_ratio"] == "1" and g.XP_RECIPE["--freeze_vit"] == "true"


def test_multipliers_round_to_the_addendums_values():
    m = lambda p: float(g.mult(p))
    assert round(m(3_408_569_712), 4) == float(g.MULT_STATED["XU"]) == 1.0318
    assert round(m(3_393_496_432), 4) == float(g.MULT_STATED["XP"]) == 1.0322
    assert round(m(11_446_560_112), 3) == float(g.MULT_STATED["XP_total"]) == 0.914
    assert round(m(34_614_191_472), 3) == float(g.MULT_STATED["XU_total"]) == 0.818
    assert round(m(729_738_304), 4) == float(g.MULT_STATED["R"]) == 1.2037
    # the counts: one expert index is 125,829,120 parameters over 40 layers plus 81,920 router weights
    per = 125_829_120 + 81_920
    assert 35_107_181_936 - 184 * per == g.XP_UNTRIMMED["total"]
    assert g.XP_UNTRIMMED["total"] - 72 * 125_829_120 * 64 // 72 == g.XP_UNTRIMMED["active"]
    trim = 2 * (248_320 - 127_961) * 2048
    assert g.XP_UNTRIMMED["total"] - trim == g.EXPECTED["XP"]["total"]
    assert g.XP_UNTRIMMED["active"] - trim == g.EXPECTED["XP"]["active"]
    assert 35_107_181_936 - trim == g.EXPECTED["XU"]["total"]
    assert 35_107_181_936 - 256 * 125_829_120 * 248 // 256 - trim == g.EXPECTED["XU"]["active"]


def test_s_ge_is_exact_and_matches_the_decimal_s():
    assert g.s_ge(Fraction("0.4000"), 729_738_304, Fraction("0.4000"), 729_738_304)            # a tie passes
    assert not g.s_ge(Fraction("0.3999"), 729_738_304, Fraction("0.4000"), 729_738_304)
    # X_U against rc5's dev base 0.3841: the break-even base (addendum 1.4: 0.448) by the 4-decimal grid
    br = Fraction("0.3841")
    sr = Decimal("0.3841") * g.mult(g.P_R)
    grid = [Fraction(k, 10000) for k in range(4470, 4500)]
    first = next(x for x in grid if g.s_ge(x, g.EXPECTED["XU"]["active"], br, g.P_R))
    assert Decimal(first.numerator) / first.denominator * g.mult(g.EXPECTED["XU"]["active"]) >= sr
    below = first - Fraction(1, 10000)
    assert Decimal(below.numerator) / below.denominator * g.mult(g.EXPECTED["XU"]["active"]) < sr
    assert Fraction("0.4475") <= first <= Fraction("0.4485")
    with pytest.raises(g.Refused):
        g.s_ge(Fraction(-1), 1, Fraction(0), 1)


def test_rules_text_at_the_approved_commit_is_unchanged_on_both_branches():
    t0 = g.rules_text(g.ADDENDUM_COMMIT)
    for rev in ("HEAD", g.MOE_REF, g.V95_REF):
        assert g.rules_text(rev) == t0
    for needle in ("**Bars on X.**", "| X3 | **Purpose bar:**", "**K4:** X decided", "**D-2:** before each MoE launch",
                   "**2.2 X_U = run 1, exactly as launched**", "| U4 |", "| E5 |", "| E2 (U4, extended) |",
                   "**Gate (E2): the MoE section's §4"):
        assert needle in t0, needle
    assert t0.count("[docs/overhaul_addendum_moe_2026-12-20.md]") == 4


# --- the written answers ------------------------------------------------------------------------------------------------
RULES_OK = """RULE_STATUS_FORMAT=moe-rules-1
Q1={a1}
Q1_VERBATIM={w1}
Q1_SOURCE={s1}
Q2=unanswered
Q2_VERBATIM=
Q2_SOURCE=
Q3=unanswered
Q3_VERBATIM=
Q3_SOURCE=
"""


RULE_STATUS_TEMPLATE_COMMIT = "27852b7715e5b67a1cf02e0eddf1aa91959a7ae6"   # feat-031: RULE_STATUS.txt first committed


def rule_status_template() -> str:
    """tools/moe/RULE_STATUS.txt as first committed (the template: every question unanswered). The file itself now
    holds the written answers filed on 2026-12-20 (f18d332, 42e5598)."""
    return subprocess.run(["git", "-C", str(REPO), "show", f"{RULE_STATUS_TEMPLATE_COMMIT}:{g.RULES_REL}"], check=True,
                          capture_output=True, text=True).stdout


def test_rule_status_template_parses_as_all_unanswered():
    st = g.parse_rule_status(rule_status_template())
    assert {q: a["answer"] for q, a in st.items()} == {"Q1": "unanswered", "Q2": "unanswered", "Q3": "unanswered"}


def test_rule_status_as_filed_parses_with_the_written_answers():
    """The file as filled on 2026-12-20: Q2 = no and Q3 = yes (f18d332), Q1 = yes (42e5598). A later answer changes
    this test deliberately."""
    st = g.parse_rule_status((REPO / "tools" / "moe" / "RULE_STATUS.txt").read_text())
    assert {q: a["answer"] for q, a in st.items()} == {"Q1": "yes", "Q2": "no", "Q3": "yes"}
    assert all(a["verbatim"] and a["source"] for a in st.values())


def test_parse_rule_status_refuses_bad_forms():
    ok = RULES_OK.format(a1="yes", w1="You may use Qwen3.6-35B-A3B as your Track 3 base.", s1="2026-12-21 e-mail")
    assert g.parse_rule_status(ok)["Q1"]["answer"] == "yes"
    for bad in (RULES_OK.format(a1="maybe", w1="", s1=""),                           # not yes / no / unanswered
                RULES_OK.format(a1="yes", w1="", s1="2026-12-21 e-mail"),          # no words
                RULES_OK.format(a1="no", w1="No.", s1=""),                         # no source
                RULES_OK.format(a1="unanswered", w1="words", s1=""),               # unanswered with words
                RULES_OK.format(a1="yes", w1="Organizers have no issues with the changes and you have my full approval",
                                s1="relay"),                                        # the user's relay (U2)
                RULES_OK.format(a1="yes", w1="ok fine", s1="x").replace("RULE_STATUS_FORMAT=moe-rules-1",
                                                                          "RULE_STATUS_FORMAT=2"),
                RULES_OK.format(a1="yes", w1="ok fine", s1="x") + "Q4=yes\n"):
        with pytest.raises(g.Refused):
            g.parse_rule_status(bad)


OHL = """| Date | Channel | Question / topic | Answer / ruling | Confirmed in writing? | Plan impact |
|---|---|---|---|---|---|
| 2026-12-21 | e-mail | MoE base | "You may use   Qwen3.6-35B-A3B as your Track 3 base." | Yes (e-mail) | MoE |
| 2026-12-21 | relay | P basis | "P is the active count." | No (relayed) | - |
"""


def _rule_world(monkeypatch, tmp_path, text, ohl=OHL):
    f = tmp_path / "RULE_STATUS.txt"
    f.write_text(text)
    monkeypatch.setattr(g, "RULES_FILE", f)

    def show(rev, rel):
        if rel == g.RULES_REL:
            return f.read_bytes()
        if rel == g.OHL_REL:
            return ohl.encode()
        return None
    monkeypatch.setattr(g, "git_show", show)
    monkeypatch.setattr(g, "git", lambda *a, **k: (0, "c" * 40 + " 2026-12-21T10:00:00+01:00\n"))


def test_rule_status_needs_the_words_on_a_written_row(monkeypatch, tmp_path):
    good = RULES_OK.format(a1="yes", w1="You may use Qwen3.6-35B-A3B as your Track 3 base.", s1="2026-12-21 e-mail")
    _rule_world(monkeypatch, tmp_path, good)
    assert g.rule_status()["answers"]["Q1"] == "yes"
    _rule_world(monkeypatch, tmp_path, RULES_OK.format(a1="yes", w1="P is the active count.", s1="relay"))
    with pytest.raises(g.Refused, match="Confirmed in writing"):                # filed, but on a 'No' row
        g.rule_status()
    _rule_world(monkeypatch, tmp_path, RULES_OK.format(a1="no", w1="Not filed anywhere.", s1="x"))
    with pytest.raises(g.Refused):
        g.rule_status()
    _rule_world(monkeypatch, tmp_path, good)                                     # not committed as it is now
    monkeypatch.setattr(g, "git_show", lambda rev, rel: b"other" if rel == g.RULES_REL else OHL.encode())
    with pytest.raises(g.Refused, match="committed"):
        g.rule_status()


@pytest.mark.parametrize("ohl,words", [
    (OHL, "Yes (e-mail)"),                                                    # only in the 'Confirmed' cell
    (OHL, "MoE base | \"You may use"),                                        # across two cells
    (OHL.replace("| 2026-12-21 | e-mail |", "| 2026-12-19 | e-mail |"),
     "You may use Qwen3.6-35B-A3B as your Track 3 base."),                    # a row older than the e-mail
    (OHL.replace("| 2026-12-21 | e-mail |", "| 2026-12 | e-mail |"),
     "You may use Qwen3.6-35B-A3B as your Track 3 base."),                    # no full date
    (OHL.replace("Track 3 base.\" |", "Track 3 | base.\" |"),
     "You may use Qwen3.6-35B-A3B as your Track 3"),                          # a stray '|': the row does not count
])
def test_rule_status_words_must_be_in_the_answer_cell_of_a_dated_written_row(monkeypatch, tmp_path, ohl, words):
    _rule_world(monkeypatch, tmp_path, RULES_OK.format(a1="yes", w1=words, s1="2026-12-21 e-mail"), ohl=ohl)
    with pytest.raises(g.Refused):
        g.rule_status()
    _rule_world(monkeypatch, tmp_path, RULES_OK.format(a1="yes", w1="Qwen3.6-35B-A3B as your", s1="e-mail"))
    assert g.rule_status()["answers"]["Q1"] == "yes"                         # a part of the answer cell is enough
    with pytest.raises(g.Refused, match="at least 12"):                       # too short to be unambiguous
        g.parse_rule_status(RULES_OK.format(a1="yes", w1="You may", s1="2026-12-21 e-mail"))
    assert g.MIN_VERBATIM == 12 and g.OHL_ANSWERS_FROM == "2026-12-20"


def Q(a1="unanswered", a2="unanswered", a3="unanswered") -> dict:
    return {"Q1": a1, "Q2": a2, "Q3": a3}


def test_choose_variant_follows_the_written_answers_and_what_exists():
    c = g.choose_variant
    assert c(Q("no", "yes", "yes"), True, True)["variant"] is None                      # base not allowed: no MoE
    r = c(Q("yes", "yes", "yes"), True, True)
    assert (r["variant"], r["designation"], r["basis"]) == ("XU", "CANDIDATE", "active")
    r = c(Q("yes", "yes"), True, True)
    assert (r["variant"], r["designation"]) == ("XU", "STANDBY")                        # Q3 still needed for X_U
    for q in (Q("yes", "yes", "no"), Q("yes", "no", "no"), Q(a3="no"), Q("yes", a3="no")):
        for xu_ok, xp_ok in ((True, True), (True, False), (False, True)):             # P = total in writing:
            r = c(q, xu_ok, xp_ok)                                                     # X_U out, X_P cannot ship:
            assert r["variant"] is None and "Q3 = no" in r["why"], (q, xu_ok, xp_ok)   # no MoE, no dev look
    r = c(Q("yes", "no", "yes"), True, True)                                           # the 12B cap applies
    assert (r["variant"], r["designation"]) == ("XP", "CANDIDATE")
    assert c(Q("yes", "no", "yes"), True, False)["variant"] is None
    r = c(Q(), True, True)                                                              # nothing written
    assert (r["variant"], r["designation"]) == ("XP", "STANDBY")
    r = c(Q(), True, False)                                                             # the default: X_U standby
    assert (r["variant"], r["designation"]) == ("XU", "STANDBY")
    assert c(Q(), False, False)["variant"] is None
    r = c(Q("yes", "yes", "yes"), False, True)                                         # run 1 not exported by K3
    assert r["variant"] == "XP"
    r = c(Q("yes", a3="yes"), True, True)
    assert (r["variant"], r["designation"]) == ("XP", "CANDIDATE")                       # X_P needs Q1 and Q3
    r = c(Q("yes"), True, True)
    assert (r["variant"], r["designation"]) == ("XP", "STANDBY")
    for q in (Q("yes", "yes", "yes"), Q("yes", "no", "yes"), Q(), Q("yes")):
        for ok in ((True, True), (True, False), (False, True)):
            r = c(q, *ok)
            assert r["variant"] is None or r["basis"] == "active", (q, ok)             # never the total basis


def test_designation_after_the_final():
    d = g.designation
    assert d("XU", Q("yes", "yes", "yes")) == "CANDIDATE" and d("XU", Q("yes", "yes")) == "STANDBY"
    assert d("XU", Q("yes", "no", "yes")) == "OUT" and d("XU", Q("yes", "yes", "no")) == "OUT"
    assert d("XU", Q("no")) == "OUT"
    assert d("XP", Q("yes", a3="yes"), {"active": True, "total": False}) == "CANDIDATE"
    assert d("XP", Q("yes", a3="no"), {"active": True, "total": False}) == "OUT"          # P = total: X_P cannot ship
    assert d("XP", Q("yes", a3="no"), {"active": True, "total": True}) == "OUT"           # (U2: Q3 = active needed)
    assert d("XP", Q("yes", a3="no")) == "OUT" and d("XP", Q(a3="no")) == "OUT"
    assert d("XP", Q("yes", a3="yes"), {"active": False, "total": False}) == "OUT"
    assert d("XP", Q("yes", a3="yes"), {"active": False, "total": True}) == "OUT"         # only the active basis
    assert d("XP", Q(a3="yes"), {"active": True, "total": True}) == "STANDBY"
    assert d("XP", Q("yes"), {"active": True, "total": True}) == "STANDBY"                # Q3 still needed for X_P
    assert d("XP", Q("no", a3="yes"), {"active": True, "total": True}) == "OUT"
    assert d("XP", Q("yes", "no", "yes"), {"active": True, "total": False}) == "CANDIDATE"  # the cap binds: X_P meets it
    assert d("XP", Q("yes", "yes", "yes")) == "CANDIDATE"


# --- the bars --------------------------------------------------------------------------------------------------------
def test_x1_boundary_mutation_and_rc5(fast_boot):
    R = msv("R", vec(100, 50), creds(100, 50))
    X = msv("X", vec(100, 49), creds(100, 49))
    assert g.x1(X, R, None, keep_all(R))["passed"]                                       # exactly -1.0: passes
    assert not g.x1(msv("X", vec(100, 48), creds(100, 49)), R, None, keep_all(R))["passed"]
    assert not g.x1(msv("X", vec(100, 49), creds(100, 48)), R, None, keep_all(R))["passed"]
    rc5 = msv("rc5", vec(100, 51), creds(100, 50))
    r = g.x1(X, R, rc5, keep_all(R))
    assert r["vs_R"]["passed"] and not r["vs_rc5"]["passed"] and not r["passed"]        # >= rc5 - 1.0 too


def test_x2_boundary_mutation_and_rc5(fast_boot):
    Rn = {("new_v9_ext5", *k): x for k, x in vec(100, 60).items()}
    mk = lambda k: {("new_v9_ext5", *kk): x for kk, x in vec(100, k).items()}
    assert g.x2(mk(58), Rn, None)["passed"] and not g.x2(mk(57), Rn, None)["passed"]
    assert not g.x2(mk(58), Rn, mk(61))["passed"] and g.x2(mk(58), Rn, mk(60))["passed"]


def test_x3_needs_two_points_and_a_positive_ci_lower_bound(fast_boot):
    keys = [(f"x{j:05d}", 0) for j in range(2000)]
    R = vec(2000, 1000, "x")
    assert g.x3(vec(2000, 1040, "x"), R, keys)["passed"]                                  # exactly +2.0
    assert not g.x3(vec(2000, 1039, "x"), R, keys)["passed"]
    noisy = vec(2000, set(range(500, 1540)), "x")                                       # +540 / -500: +2.0, CI below 0
    r = g.x3(noisy, R, keys)
    assert r["cell"]["diff"] == Fraction(2, 100) and r["cell"]["ci95"][0] <= 0 and not r["passed"]


def test_x3_ci_lower_bound_exactly_zero_fails(monkeypatch):
    """X3's '> 0' is strict: a paired CI lower bound of exactly 0 fails, the smallest positive one passes (V1 mutant)."""
    keys = [(f"x{j:05d}", 0) for j in range(10)]
    for lo, ok in ((Fraction(0), False), (Fraction(1, 10**9), True), (Fraction(-1, 10**9), False)):
        monkeypatch.setattr(v, "diff_cell", lambda X, Rs, k, rng, how, lo=lo: {"diff": Fraction(2, 100),
                                                                                 "ci95": (lo, Fraction(5, 100))})
        assert g.x3({}, {}, keys)["passed"] is ok, lo
    monkeypatch.setattr(v, "diff_cell", lambda X, Rs, k, rng, how: {"diff": Fraction(199, 10000),
                                                                     "ci95": (Fraction(1, 100), Fraction(3, 100))})
    assert g.x3({}, {}, keys)["passed"] is False                                         # +1.99 T: below +2.0


def test_x4_against_r_or_rc5_and_validity(fast_boot):
    mk = lambda k: {f"c{j:05d}": int(j < k) for j in range(200)}
    r = g.x4(mk(44), {"R": mk(50), "rc5": mk(10)}, v.F1_SOUP, True)                       # R = F1: -3.0 passes
    assert r["passed"] and r["against"] == "R"
    assert not g.x4(mk(43), {"R": mk(50), "rc5": mk(10)}, v.F1_SOUP, True)["passed"]
    r = g.x4(mk(40), {"R": mk(90), "rc5": mk(46)}, v.C1_SOUP, True)                       # R = C1: against rc5
    assert r["passed"] and r["against"] == "rc5" and r["vs_R"]["diff"] < 0
    assert not g.x4(mk(39), {"R": mk(90), "rc5": mk(46)}, v.C1_SOUP, True)["passed"]
    r = g.x4(mk(0), {"R": mk(50)}, v.RC5_T3, False)                                      # M1 not valid: reported
    assert r["passed"] and not r["passed_if_gating"] and r["gates"] is False
    assert g.x4(mk(44), {"R": mk(50)}, v.RC5_T3, True)["passed"]                          # exactly -3.0 (6 of 200)
    assert not g.x4(mk(43), {"R": mk(50)}, v.RC5_T3, True)["passed"]


def test_x5_parse_truncation_and_grader_strings():
    Xm = msv("X", vec(1000, 500), creds(100, 50), ok1=997)
    side = lambda **k: {"run": "X", "set": "s", "truncated": 0, "grader_guard": 0, "grader_compliance": 0, **k}
    assert g.x5(Xm, [Xm, side()], (side(),))["passed"]
    assert not g.x5(msv("X", vec(1000, 500), creds(100, 50), ok1=996), [side()], ())["passed"]
    bad2 = dict(Xm, ok2=99)
    assert not g.x5(bad2, [side()], ())["passed"]
    assert not g.x5(Xm, [side(truncated=1)], ())["passed"]
    assert not g.x5(Xm, [side()], (side(truncated=1),))["passed"]                        # M1's truncations count
    assert not g.x5(Xm, [side(grader_guard=1)], ())["passed"]
    assert not g.x5(Xm, [side(grader_compliance=1)], ())["passed"]
    assert g.x5(Xm, [side()], (side(grader_guard=3),))["passed"]                         # M1's strings: reported only


def test_x6_soup_validity(fast_boot):
    keys = [(f"x{j:05d}", 0) for j in range(2000)]
    runs_p = [vec(2000, 1000, "x"), vec(2000, 1020, "x")]
    m1, m2 = msv("a", vec(100, 50), creds(100, 50)), msv("b", vec(100, 52), creds(100, 52))
    X = msv("S", vec(100, 50), creds(100, 50))
    assert g.x6(vec(2000, 1010, "x"), runs_p, keys, X, [m1, m2], keep_all(X), ["a", "b"])["passed"]
    assert not g.x6(vec(2000, 1009, "x"), runs_p, keys, X, [m1, m2], keep_all(X), ["a", "b"])["passed"]   # below mean
    lowm = msv("S", vec(100, 49), creds(100, 50))                                       # MSV-ID mean 51 - 2
    assert not g.x6(vec(2000, 1010, "x"), runs_p, keys, lowm, [m1, m2], keep_all(X), ["a", "b"])["passed"]
    ok = msv("S", vec(100, 50), creds(100, 50))                                          # mean 51 - 1.0: passes
    assert g.x6(vec(2000, 1010, "x"), runs_p, keys, ok, [m1, m2], keep_all(X), ["a", "b"])["msv_clause"]


def dev(base, base_nc, mal):
    return {"base": Fraction(base), "base_nc": Fraction(base_nc), "malformed": mal}


def test_x8_boundaries_bases_and_mutations():
    P = {"active": g.P_R, "total": g.P_R}                       # P_X = P_R: S compares bases exactly
    R = dev("0.3841", "0.3851", 32)
    r = g.x8(dev("0.3841", "0.3851", 55), R, P, "active", True)
    assert r["passed"] and r["c"]["bound"] == 55 and r["active"]["a"]["passed"]          # tie and 55 malformed pass
    assert not g.x8(dev("0.3840", "0.3851", 32), R, P, "active", True)["passed"]          # S one unit below
    assert not g.x8(dev("0.3841", "0.3851", 56), R, P, "active", True)["passed"]          # 56 malformed
    # (b) S without counting >= R's - 0.0157 (P_X = P_R: m equal, so base_nc - 0.0157 / m_R is the boundary)
    mr = g.mult(g.P_R)
    lim = Decimal("0.3851") - Decimal("0.0157") / mr                                     # 0.372057..
    assert g.x8(dev("0.40", "0.3721", 32), R, P, "active", True)["active"]["b"]["passed"]
    assert not g.x8(dev("0.40", "0.3720", 32), R, P, "active", True)["active"]["b"]["passed"]
    assert Decimal("0.3720") < lim < Decimal("0.3721")
    # X_P: active passes, total (x0.914) fails the same dev numbers
    PX = {"active": g.EXPECTED["XP"]["active"], "total": g.EXPECTED["XP"]["total"]}
    r = g.x8(dev("0.4600", "0.4600", 32), R, PX, "active", True)
    assert r["passed"] and r["passed_by_basis"] == {"active": True, "total": False}
    assert not g.x8(dev("0.4600", "0.4600", 32), R, PX, "total", True)["passed"]
    with pytest.raises(g.Refused):                                                       # rc5 as R: the plan's 55
        g.x8(dev("0.4", "0.4", 1), dev("0.3841", "0.3851", 40), P, "active", True)
    assert g.x8(dev("0.4", "0.4", 50), dev("0.38", "0.38", 40), P, "active", False)["c"]["bound"] == 40 + 26


# --- safetensors: census, package, MS1 ---------------------------------------------------------------------------------
def write_st(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]):
    header, off, blobs = {}, 0, []
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
        blobs.append(data)
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def tiny_model(d: Path, E=4, k=2, L=2, H=8, I=4, vocab=10, layout="fused", mtp=False, seed=0, router_e=None):
    import random
    rnd = random.Random(seed)
    b = lambda n: bytes(rnd.randrange(256) for _ in range(2 * n))
    t = {"model.language_model.embed_tokens.weight": ("BF16", [vocab, H], b(vocab * H)),
         "lm_head.weight": ("BF16", [vocab, H], b(vocab * H))}
    for li in range(L):
        p = f"model.language_model.layers.{li}.mlp."
        t[p + "gate.weight"] = ("BF16", [router_e or E, H], b((router_e or E) * H))
        t[p + "shared_expert.up_proj.weight"] = ("BF16", [I, H], b(I * H))
        if layout == "fused":
            t[p + "experts.gate_up_proj"] = ("BF16", [E, 2 * I, H], b(E * 2 * I * H))
            t[p + "experts.down_proj"] = ("BF16", [E, H, I], b(E * H * I))
        else:
            for e in range(E):
                for n, sh in (("gate_proj", [I, H]), ("up_proj", [I, H]), ("down_proj", [H, I])):
                    t[f"{p}experts.{e}.{n}.weight"] = ("BF16", sh, b(sh[0] * sh[1]))
    if mtp:
        t["mtp.fc.weight"] = ("BF16", [H, H], b(H * H))
    d.mkdir(parents=True, exist_ok=True)
    write_st(d / "model.safetensors", t)
    (d / "config.json").write_text(json.dumps({"text_config": {"num_experts": E, "num_experts_per_tok": k}}))
    return t


def test_census_both_layouts_and_the_active_count(tmp_path):
    for layout in ("fused", "per_expert"):
        d = tmp_path / layout
        tiny_model(d, layout=layout, mtp=True)
        c = g.census(d)
        routed = 2 * (4 * 2 * 4 * 8 + 4 * 8 * 4)                      # 2 layers x E (gate_up + down)
        total = 2 * 10 * 8 + 2 * (4 * 8 + 4 * 8) + routed
        assert (c["total"], c["routed"], c["mtp_tensors"]) == (total, routed, 1)
        assert c["active"] == total - routed * (4 - 2) // 4 and c["layers_not_E"] == []
        assert c["expert_layouts"] == {layout: 2} and c["routed_layers"] == 2
        assert c["vocab_rows"] == {"model.language_model.embed_tokens.weight": 10, "lm_head.weight": 10}
    bad = tmp_path / "bad"
    tiny_model(bad, layout="per_expert")
    cfg = json.loads((bad / "config.json").read_text())
    cfg["text_config"]["num_experts"] = 2                             # the config disagrees with the stored experts
    (bad / "config.json").write_text(json.dumps(cfg))
    assert g.census(bad)["layers_not_E"]


def test_same_weights_and_package_check(tmp_path, monkeypatch):
    exp, pkg = tmp_path / "export", tmp_path / "package"
    t = tiny_model(exp, vocab=10)
    small = dict(t)
    for n in g.VOCAB_TENSORS:
        small[n] = ("BF16", [6, 8], t[n][2][:6 * 8 * 2])
    pkg.mkdir()
    write_st(pkg / "model.safetensors", small)
    (pkg / "config.json").write_text((exp / "config.json").read_text())
    assert g.same_weights(pkg, exp)["ok"]
    c = g.census(pkg)
    monkeypatch.setattr(g, "EXPECTED", {"XU": {"total": c["total"], "active": c["active"], "num_experts": 4}})
    monkeypatch.setattr(g, "VOCAB_TRIMMED", 6)
    monkeypatch.setattr(g, "LAYERS", 2)
    monkeypatch.setattr(g, "TOP_K", 2)
    assert g.package_check("XU", pkg, exp)["passed"]
    changed = dict(small)
    name = "model.language_model.layers.1.mlp.experts.down_proj"
    data = bytearray(small[name][2])
    data[3] ^= 1
    changed[name] = (small[name][0], small[name][1], bytes(data))
    write_st(pkg / "model.safetensors", changed)
    r = g.package_check("XU", pkg, exp)
    assert not r["passed"] and "bytes differ" in r["same_weights"]["why"]
    write_st(pkg / "model.safetensors", {**small, "mtp.fc.weight": ("BF16", [8, 8], bytes(128))})
    assert any("mtp" in p for p in g.package_check("XU", pkg, exp)["problems"])
    monkeypatch.setattr(g, "VOCAB_TRIMMED", 7)                        # not the ASCII trim's rows
    write_st(pkg / "model.safetensors", small)
    assert any("vocabulary rows" in p for p in g.package_check("XU", pkg, exp)["problems"])


def dry_rec(d: Path, util="0.92", **over):
    d.mkdir(parents=True, exist_ok=True)
    rec = {"repo": "/pkg", "versions": {"vllm": "0.32.0"}, "gpu": "NVIDIA H100 80GB HBM3",
           "engine_args": {"tensor_parallel_size": 1, "trust_remote_code": False}, "n_pass1": 6702, "n_pass2": 2586,
           "truncated": 0, "resources": {"gpu_memory_utilization": float(util), "gpu_memory_utilization_set_by": "--gpu-mem",
                                         "s_per_q_batched": 1.5, "s_per_q_sequential": 4.0, "peak_gib": 72.1}}
    for k, x in over.items():
        if k in ("gpu_memory_utilization", "s_per_q_batched", "peak_gib", "gpu_memory_utilization_set_by"):
            rec["resources"][k] = x
        elif k == "vllm":
            rec["versions"]["vllm"] = x
        elif k == "tp":
            rec["engine_args"]["tensor_parallel_size"] = x
        else:
            rec[k] = x
    (d / "dry_run.json").write_text(json.dumps(rec))
    (d / "moe_kernel.txt").write_text("Using TRITON Unquantized MoE backend\n")
    return d


def test_x7_dry_run_records(tmp_path):
    ok = g.dry_run_check(dry_rec(tmp_path / "a"), "0.92")
    assert ok["passed"] and not ok["defects"] and ok["moe_kernel"] == ["TRITON"]
    assert g.dry_run_check(dry_rec(tmp_path / "b", s_per_q_batched=10.0), "0.92")["passed"]       # exactly 10 s
    assert not g.dry_run_check(dry_rec(tmp_path / "c", s_per_q_batched=10.01), "0.92")["passed"]
    for k, x in (("vllm", "0.30.0"), ("tp", 2), ("gpu_memory_utilization", 0.85), ("gpu", "NVIDIA A100"),
                 ("peak_gib", None), ("gpu_memory_utilization_set_by", "vLLM default")):
        assert g.dry_run_check(dry_rec(tmp_path / f"d_{k}", **{k: x}), "0.92")["defects"], k
    d = dry_rec(tmp_path / "e")
    (d / "moe_kernel.txt").write_text("")
    assert g.dry_run_check(d, "0.92")["defects"]
    d = dry_rec(tmp_path / "f")
    (d / "moe_kernel.txt").write_text("INFO Using FlashInfer TRTLLM Unquantized MoE backend out of potential backends\n")
    assert g.dry_run_check(d, "0.92")["moe_kernel"] == ["FlashInfer TRTLLM"]
    failed = tmp_path / "g"
    failed.mkdir()
    (failed / "FAILED").write_text("exit 1 after two attempts at gpu_memory_utilization 0.90\nCUDA out of memory")
    r = g.dry_run_check(failed, "0.90")
    assert not r["passed"] and not r["defects"]
    with pytest.raises(g.Refused):
        g.dry_run_check(tmp_path / "nothing", "0.92")


def test_x7_refuses_defects_and_another_package(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "MOE", tmp_path)
    for u in g.X7_UTILS:
        dry_rec(tmp_path / "X" / f"dry_run_{u}", util=u, repo=str(tmp_path / "pkg"))
    pc = {"problems": [], "passed": True, "census": {"total": 1, "active": 1}}
    monkeypatch.setattr(g, "package_check", lambda var, pkg, exp, compare=None: pc)
    assert g.x7("XU", "X", tmp_path / "pkg")["passed"]
    pc.update(problems=["P recount 1 / 1"], passed=False)
    with pytest.raises(g.Refused, match="not X's pre-registered package"):               # a defect: stop and ask
        g.x7("XU", "X", tmp_path / "pkg")
    pc.update(problems=[], passed=True)
    with pytest.raises(g.Refused, match="name packages"):
        g.x7("XU", "X", tmp_path / "other")
    dry_rec(tmp_path / "X" / "dry_run_0.90", util="0.92", repo=str(tmp_path / "pkg"))      # run at the wrong utilization
    with pytest.raises(g.Refused, match="pre-registered"):
        g.x7("XU", "X", tmp_path / "pkg")
    dry_rec(tmp_path / "X" / "dry_run_0.90", util="0.90", repo=str(tmp_path / "pkg"), s_per_q_batched=12)
    assert not g.x7("XU", "X", tmp_path / "pkg")["passed"]


def ms1_report(**over):
    rep = {"checks": {"static": True, "transformers_load": True, "vllm_load_and_replies_parse": True,
                      "moe_kernel_logged": True, "swift_smoke_finite_loss": True, "static.bytes": True},
           "ok": True, "kernel": {"ok": True, "backend": "TRITON"},
           "vllm": {"n": 20, "parsed": 20, "vllm": "0.32.0", "tensor_parallel_size": 1, "trust_remote_code": False},
           "hf": {"transformers": "5.16.1", "ok": True},
           "smoke": {"ok": True, "finite": True, "finished": True, "last_step": [20, 20]}}
    rep.update(over)
    return rep


@pytest.mark.parametrize("over", [
    {"hf": {"transformers": "5.19.0", "ok": True}},                       # another transformers (e.g. the vLLM env's)
    {"hf": {"ok": True}},                                                 # not recorded
    {"vllm": {"n": 20, "parsed": 20, "vllm": "0.19.1", "tensor_parallel_size": 1, "trust_remote_code": False}},
    {"vllm": {"n": 20, "parsed": 20, "tensor_parallel_size": 1, "trust_remote_code": False}},
    {"vllm": {"n": 20, "parsed": 20, "vllm": "0.32.0", "tensor_parallel_size": 2, "trust_remote_code": False}},
    {"vllm": {"n": 20, "parsed": 20, "vllm": "0.32.0", "tensor_parallel_size": 1, "trust_remote_code": True}},
])
def test_ms1_report_not_run_as_pre_registered_refuses(over):
    fail, bad = g.ms1_report_problems(ms1_report(**over))
    assert bad, over
    assert g.MS1_TRANSFORMERS == "5.16.1" and g.MS1_VLLM == "0.32.0"


def test_ms1_report_keep_set_and_census_rules():
    assert g.ms1_report_problems(ms1_report()) == ([], [])
    f, b = g.ms1_report_problems(ms1_report(checks={**ms1_report()["checks"], "static.bytes": False}, ok=False))
    assert f and not b
    f, b = g.ms1_report_problems(ms1_report(checks={"static": True}))
    assert b                                                                            # required checks missing
    assert g.ms1_report_problems(ms1_report(vllm={"n": 20, "parsed": 19}))[0]
    assert g.ms1_report_problems(ms1_report(vllm={"n": 10, "parsed": 10}))[0]            # 20 MS1 rows, not 10
    assert g.ms1_report_problems(ms1_report(kernel={"backend": ""}))[0]
    assert g.ms1_report_problems(ms1_report(smoke={"ok": True, "finite": True, "finished": True, "last_step": [10, 10]}))[0]
    keep = {"keep": [list(range(0, 144, 2)) for _ in range(40)]}
    assert g.keep_set_problems(keep) == []
    assert g.keep_set_problems({"keep": [list(range(72))] * 39})
    assert g.keep_set_problems({"keep": [list(range(71)) + [256]] * 40})
    assert g.keep_set_problems({"keep": [list(range(1, 73))[::-1]] * 40})
    good = {"total": 11_939_550_576, "active": 3_886_486_896, "num_experts": 72, "top_k": 8, "mtp_tensors": 0,
            "layers_not_E": [], "other_expert_tensors": [], "routed_layers": 40, "expert_layouts": {"per_expert": 40},
            "routers": 40, "router_shapes": [(72, 2048)]}
    assert g.ms1_census_problems(good) == []
    for k, x in (("total", 11_939_550_577), ("mtp_tensors", 1), ("routed_layers", 39), ("router_shapes", [(76, 2048)]),
                 ("expert_layouts", {"fused": 20, "per_expert": 20}), ("num_experts", 76)):
        assert g.ms1_census_problems({**good, k: x}), k


def test_ms1_record_by_k1_from_the_reports_time(tmp_path, monkeypatch):
    rep = tmp_path / "ms1_report.json"
    rep.write_text(json.dumps(ms1_report()))
    keep = tmp_path / "keep_experts.json"
    keep.write_text(json.dumps({"keep": [list(range(72)) for _ in range(40)]}))
    pins = {"XP_MS1_EVIDENCE": f"{'0' * 64}  {rep}", "XP_KEEP_SET": f"{'0' * 64}  {keep}", "XP_PRUNED_DIR": "/x"}
    good = {"total": 11_939_550_576, "active": 3_886_486_896, "num_experts": 72, "top_k": 8, "mtp_tensors": 0,
            "layers_not_E": [], "other_expert_tensors": [], "routed_layers": 40, "expert_layouts": {"fused": 40},
            "routers": 40, "router_shapes": [(72, 2048)]}
    monkeypatch.setattr(g, "census", lambda d: good)
    monkeypatch.setattr(g, "now", lambda: T("2026-12-21T09:00"))                 # the gate runs after K1 ...
    os.utime(rep, (T("2026-12-21T05:30").timestamp(),) * 2)                      # ... on a report written before it
    assert g.ms1(pins, {})["status"] == "PASSED"
    os.utime(rep, (T("2026-12-21T06:01").timestamp(),) * 2)
    assert g.ms1(pins, {})["status"] == "DROPPED"
    os.utime(rep, (T("2026-12-21T05:00").timestamp(),) * 2)
    monkeypatch.setattr(g, "census", lambda d: {**good, "total": 1})
    assert g.ms1(pins, {})["status"] == "FAILED"
    rep.write_text(json.dumps(ms1_report(checks={"static": True})))
    os.utime(rep, (T("2026-12-21T05:00").timestamp(),) * 2)
    with pytest.raises(g.Refused):
        g.ms1(pins, {})


# --- timing, R, exports, K2 ------------------------------------------------------------------------------------------------
def vrec(status, at, final=True):
    if status in ("ADOPTED",) or (final and status == "NOT_ADOPTED"):
        return {"prelook": {"status": "LOOK_AUTHORIZED", "written_at": at}, "final": {"status": status, "written_at": at}}
    return {"prelook": {"status": status, "written_at": at}}


def test_r_is_c1_else_f1_else_rc5_and_k4_latest():
    with pytest.raises(g.NotYet):
        g.r_status({})
    with pytest.raises(g.NotYet):
        g.r_status({"C1": {"prelook": {"status": "LOOK_AUTHORIZED", "written_at": "2026-12-21T09:00:00+01:00"}}})
    r = g.r_status({"C1": vrec("ADOPTED", "2026-12-21T10:00:00+01:00")})
    assert r["R"] == v.C1_SOUP and r["decided_at"] == T("2026-12-21T10:00")
    with pytest.raises(g.NotYet):                                                       # C1 failed, F1 not decided
        g.r_status({"C1": vrec("NOT_ADOPTED", "2026-12-21T10:00:00+01:00", final=False)})
    r = g.r_status({"C1": vrec("ABANDONED", "2026-12-22T12:00:00+01:00", False),
                    "F1": vrec("ADOPTED", "2026-12-22T13:00:00+01:00")})
    assert r["R"] == v.F1_SOUP and r["decided_at"] == T("2026-12-22T13:00")
    r = g.r_status({"C1": vrec("NOT_ADOPTED", "2026-12-21T10:00:00+01:00"),
                    "F1": vrec("NOT_ADOPTED", "2026-12-21T12:00:00+01:00", False)})
    assert r["R"] == v.RC5_T3 and r["decided_at"] == T("2026-12-21T12:00")
    assert g.k4_latest(T("2026-12-21T12:00")) == T("2026-12-23T18:00")
    assert g.k4_latest(T("2026-12-24T09:00")) == T("2026-12-24T15:00")
    assert g.k4_latest(T("2026-12-24T18:00")) == T("2026-12-25T00:00")
    assert g.k4_latest(T("2026-12-24T19:00")) == T("2026-12-25T00:00")                    # capped


def test_export_time_training_line_soup_mtime_and_first_seen(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "CKPT", tmp_path / "ckpt")
    monkeypatch.setattr(g, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(g, "GATE_DIR", tmp_path / "gate")
    monkeypatch.setattr(g, "now", lambda: T("2026-12-22T13:00"))
    (tmp_path / "logs").mkdir()
    for r in ("run", "soup"):
        (tmp_path / "ckpt" / r / "export").mkdir(parents=True)
    log = tmp_path / "logs" / "export_run.log"
    log.write_text('2026-12-22T11:00:00+01:00 package.export ok\n{"ok": true}\n')
    assert g.export_time("run") is None                                                 # '"ok": true' alone: not verified
    (tmp_path / "ckpt" / "run" / "export" / "config.json").write_text("{}")
    assert g.export_time("run") is None
    log.write_text(log.read_text() + "2026-12-22T11:59:00+01:00 EXPORT-VERIFIED: /x from /y\n")
    assert g.export_time("run") == T("2026-12-22T11:59")
    log.write_text(log.read_text().replace("11:59:00", "12:30:00"))                     # recorded once: it holds
    assert g.export_time("run") == T("2026-12-22T11:59")
    slog = tmp_path / "logs" / "export_soup.log"
    slog.write_text('{"ok": true}\n')
    (tmp_path / "ckpt" / "soup" / "export" / "config.json").write_text("{}")
    os.utime(slog, (T("2026-12-22T14:00").timestamp(),) * 2)
    assert g.export_time("soup", soup=True) == T("2026-12-22T14:00")


def test_k2_from_heal42s_chain_log(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "LOGS", tmp_path)
    monkeypatch.setattr(g, "GATE_DIR", tmp_path / "gate")
    pins = {"XP_KEEP_SET": f"{'0' * 64}  /k", "XP_HEAL_RUNS": g.NAME_DEFAULTS["XP_HEAL_RUNS"]}
    heal = pins["XP_HEAL_RUNS"].split()[0]
    assert g.k2_status(pins, {}, T("2026-12-21T11:00"))["met"] is None                  # before K2, not launched
    assert g.k2_status(pins, {}, T("2026-12-21T12:01"))["met"] is False                  # after K2: dropped (recorded)
    (tmp_path / "gate" / "K2" / "k2.json").unlink()
    (tmp_path / "chain_moe_heal42.log").write_text(
        f"2026-12-21T11:50:00+01:00 heal42: launching {heal} on GPUs 3,4,5,6 (nvidia-smi: ...)\n")
    with pytest.raises(g.Refused):                                                      # launched, no training log
        g.k2_status(pins, {}, T("2026-12-21T12:30"))
    (tmp_path / f"sft_{heal}.log").write_text("run sh: `x`\n")
    r = g.k2_status(pins, {}, T("2026-12-21T12:30"))
    assert r["met"] is True and (tmp_path / "gate" / "K2" / "k2.json").is_file()
    (tmp_path / "gate" / "K2" / "k2.json").unlink()
    (tmp_path / "chain_moe_heal42.log").write_text(
        f"2026-12-21T12:00:01+01:00 heal42: launching {heal} on GPUs 3,4,5,6\n")
    assert g.k2_status(pins, {}, T("2026-12-21T12:30"))["met"] is False                 # one second late
    assert g.k2_status({**pins, "XP_KEEP_SET": "none"}, {}, T("2026-12-21T10:00"))["met"] is False


HEAL42 = g.NAME_DEFAULTS["XP_HEAL_RUNS"].split()[0]
K2_LINES = {   # tools/moe/make_chain_moe.sh's chain lines for heal 42 (its log() and note_fail(), as written)
    "launch": f"heal42: launching {HEAL42} on GPUs 3,4,5,6 (nvidia-smi: 3:1MiB 4:1MiB 5:1MiB 6:1MiB ; /home free 8GiB)",
    "resume": f"heal42: launching {HEAL42} on GPUs 3,4,5,6 (nvidia-smi: 3:1MiB ; /home free 700 GiB) resuming from "
              f"/c/{HEAL42}/v0-x/checkpoint-2000",
    "started": "chain chain_moe_heal42 started (MoE addendum, approved 2026-12-20 09:35 CET; driver pid 1, code /c "
               f"at x); the one RESUME of the failed stage from /c/{HEAL42}/v0-x/checkpoint-2000",
    "exit": "heal42: train/sft.sh exit 1 (its fp32_from_zero epilogue may fail on Qwen3.6's BF16 GDN tensors; "
            "training is judged below)",
    "fail": f"FAIL: heal42: training of {HEAL42} did not complete: no final summary with global_step == max_steps",
    "failed": "CHAIN-MOE-heal42-FAILED",
    "signal": "CHAIN-MOE-heal42-FAILED (signal)",
    "trained": f"heal42: trained: steps 10124/10124, checkpoint /c/{HEAL42}/v0-x/checkpoint-10124",
}


def k2_log(*events: tuple[str, str]) -> str:
    """events: (CET time 'HH:MM:SS' on Mon 21, or a full ISO time without offset, K2_LINES key)."""
    return "".join(f"{t if 'T' in t else '2026-12-21T' + t}+01:00 {K2_LINES[k]}\n" for t, k in events)


FAILS = ("exit", "fail", "failed")


@pytest.mark.parametrize("events, t, met", [
    # the re-check's probe: launched 08:00, failed 10:30, resumed 15:05: heal 42 was NOT running at K2
    ([("08:00:00", "launch"), *[("10:30:00", k) for k in FAILS], ("15:00:00", "started"), ("15:05:00", "resume")],
     "2026-12-21T16:00", False),
    # its resume launched before K2 and runs at K2
    ([("08:00:00", "launch"), *[("10:30:00", k) for k in FAILS], ("10:50:00", "started"), ("11:00:00", "resume")],
     "2026-12-21T12:30", True),
    # the resume also failed before K2
    ([("08:00:00", "launch"), *[("10:30:00", k) for k in FAILS], ("11:00:00", "resume"),
      *[("11:59:59", k) for k in FAILS]], "2026-12-21T12:30", False),
    # the first attempt ran at K2 and failed after it (its resume after K2 is the chain's business)
    ([("08:00:00", "launch"), *[("13:00:00", k) for k in FAILS], ("15:05:00", "resume")], "2026-12-21T16:00", True),
    # boundaries: an end at 12:00:00 is not running at K2, 12:00:01 is
    ([("08:00:00", "launch"), *[("12:00:00", k) for k in FAILS]], "2026-12-21T12:30", False),
    ([("08:00:00", "launch"), *[("12:00:01", k) for k in FAILS]], "2026-12-21T12:30", True),
    # the driver stopped by a signal before K2
    ([("08:00:00", "launch"), ("10:00:00", "signal")], "2026-12-21T12:30", False),
    # trained (not failed) before K2: met, decided at once
    ([("01:00:00", "launch"), ("09:00:00", "exit"), ("09:00:01", "trained")], "2026-12-21T10:00", True),
    # not decided: running before K2; ended without its outcome line yet
    ([("08:00:00", "launch")], "2026-12-21T11:00", None),
    ([("08:00:00", "launch"), ("10:30:00", "exit")], "2026-12-21T12:30", None),
    ([("08:00:00", "launch"), *[("10:30:00", k) for k in FAILS]], "2026-12-21T11:00", None),   # a resume may come
])
def test_k2_needs_heal42_running_at_k2(tmp_path, monkeypatch, events, t, met):
    """Must-fix 1 of the re-check: K2 is 'heal seed 42 running' at Mon 21 12:00, not 'launched by K2'."""
    monkeypatch.setattr(g, "LOGS", tmp_path)
    monkeypatch.setattr(g, "GATE_DIR", tmp_path / "gate")
    pins = {"XP_KEEP_SET": f"{'0' * 64}  /k", "XP_HEAL_RUNS": g.NAME_DEFAULTS["XP_HEAL_RUNS"]}
    (tmp_path / f"sft_{HEAL42}.log").write_text("run sh: `x`\n")
    (tmp_path / "chain_moe_heal42.log").write_text(k2_log(*events))
    r = g.k2_status(pins, {}, T(t))
    assert r["met"] is met, r
    rec = tmp_path / "gate" / "K2" / "k2.json"
    assert rec.is_file() == (met is not None)                                         # recorded once decided
    if met is not None:
        assert g.k2_status(pins, {"K2": json.loads(rec.read_text())}, T("2026-12-22T09:00"))["met"] is met


def test_k2_refuses_a_second_launch_without_an_end_line(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "LOGS", tmp_path)
    monkeypatch.setattr(g, "GATE_DIR", tmp_path / "gate")
    pins = {"XP_KEEP_SET": f"{'0' * 64}  /k", "XP_HEAL_RUNS": g.NAME_DEFAULTS["XP_HEAL_RUNS"]}
    (tmp_path / f"sft_{HEAL42}.log").write_text("run sh: `x`\n")
    (tmp_path / "chain_moe_heal42.log").write_text(k2_log(("08:00:00", "launch"), ("11:00:00", "resume")))
    with pytest.raises(g.Refused, match="no end line"):
        g.k2_status(pins, {}, T("2026-12-21T12:30"))
    assert not (tmp_path / "gate" / "K2" / "k2.json").exists()


# --- training provenance -----------------------------------------------------------------------------------------------------
RUN1_SH = ("run sh: `/v/python -m torch.distributed.run --nproc_per_node 4 --master_port 30216 /v/sft.py --model "
           "Qwen/Qwen3.6-35B-A3B --use_hf true --template qwen3_5 --tuner_type full --torch_dtype bfloat16 --dataset "
           "/home/prachh/work/mmbu/sft/v94/full.jsonl --split_dataset_ratio 0 --packing true --padding_free true "
           "--max_length 16384 --attn_impl flash_attn --use_liger_kernel true --deepspeed zero3 --gradient_checkpointing "
           "true --freeze_vit false --freeze_aligner false --vit_lr 2e-6 --aligner_lr 1e-5 --learning_rate 2e-5 "
           "--lr_scheduler_type cosine --warmup_ratio 0.03 --weight_decay 0.0 --per_device_train_batch_size 1 "
           "--num_train_epochs 2 --save_steps 1000 --seed 42 --data_seed 42 --output_dir "
           "/home/prachh/work/mmbu/ckpt/sft_t3_q36moe_v94_nr --freeze_parameters_regex \\.mlp\\.experts\\. "
           "--router_aux_loss_coef 0.001`")


def heal_sh(run, seed, extra=""):
    return ("run sh: `/v/python -m torch.distributed.run --nproc_per_node 4 --master_port 1 /v/sft.py --model /pruned "
            "--model_type qwen3_5_moe --template qwen3_5 --tuner_type full --torch_dtype bfloat16 --dataset "
            "/home/prachh/work/mmbu/sft/v94/full.jsonl --split_dataset_ratio 0 --packing true --padding_free true "
            "--max_length 16384 --attn_impl flash_attn --use_liger_kernel true --deepspeed zero3 "
            "--gradient_checkpointing true --freeze_vit true --freeze_aligner true --freeze_parameters_ratio 1 "
            f"--trainable_parameters_regex {g.MOE_HEAL_REGEX} --learning_rate 1e-5 --lr_scheduler_type cosine "
            "--warmup_ratio 0.03 --weight_decay 0.0 --per_device_train_batch_size 1 --num_train_epochs 2 --save_steps 500 "
            f"--seed {seed} --data_seed {seed} --output_dir /home/prachh/work/mmbu/ckpt/{run} --router_aux_loss_coef "
            f"0.001{extra}`")


def test_run_sh_recipes(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "LOGS", tmp_path)
    (tmp_path / f"sft_{g.RUN1}.log").write_text(RUN1_SH + "\nTrain: ...\r\n")
    a1, n = g.run_sh_args(g.RUN1)
    assert n == 1 and a1["--freeze_parameters_regex"] == r"\.mlp\.experts\." and a1["--nproc_per_node"] == "4"
    assert g.recipe_problems(g.RUN1, a1, "XU", 42, {}, None) == []
    assert g.recipe_problems(g.RUN1, a1, "XU", 2, {}, None)                                # run 1 is seed 42
    seed2 = g.NAME_DEFAULTS["XU_SEED_RUNS"].split()[0]
    a2 = dict(a1, **{"--seed": "2", "--data_seed": "2", "--output_dir": f"/home/prachh/work/mmbu/ckpt/{seed2}",
                     "--master_port": "9"})
    assert g.recipe_problems(seed2, a2, "XU", 2, {}, a1) == []
    assert g.recipe_problems(seed2, dict(a2, **{"--seed": "3"}), "XU", 2, {}, a1)            # slot 2 is seed 2
    assert g.recipe_problems(seed2, dict(a2, **{"--max_length": "8192"}), "XU", 2, {}, a1)    # not run 1's recipe
    assert g.recipe_problems(seed2, dict(a2, **{"--learning_rate": "1e-5"}), "XU", 2, {}, a1)
    assert g.recipe_problems(seed2, dict(a2, **{"--use_liger_kernel": "false"}), "XU", 2, {}, a1)   # run 1's other args
    assert g.recipe_problems(seed2, dict(a2, **{"--save_steps": "500"}), "XU", 2, {}, a1) == []     # neutral
    heal = g.NAME_DEFAULTS["XP_HEAL_RUNS"].split()[0]
    (tmp_path / f"sft_{heal}.log").write_text(heal_sh(heal, 42) + "\n")
    ah, _ = g.run_sh_args(heal)
    pins = {"XP_PRUNED_DIR": "/pruned"}
    assert g.recipe_problems(heal, ah, "XP", 42, pins, a1) == []
    assert g.recipe_problems(heal, ah, "XP", 42, {"XP_PRUNED_DIR": "/other"}, a1)
    (tmp_path / f"sft_{heal}.log").write_text(heal_sh(heal, 42, " --freeze_parameters_regex \\.mlp\\.experts\\.") + "\n")
    assert g.recipe_problems(heal, g.run_sh_args(heal)[0], "XP", 42, pins, a1)             # a heal never freezes them
    (tmp_path / f"sft_{heal}.log").write_text(heal_sh(heal, 42).replace("--padding_free true", "--padding_free false"))
    assert g.recipe_problems(heal, g.run_sh_args(heal)[0], "XP", 42, pins, a1)
    (tmp_path / f"sft_{heal}.log").write_text(heal_sh(heal, 42) + "\n" + heal_sh(heal, 42).replace(
        "--save_steps 500", "--save_steps 500 --resume_from_checkpoint /c") + "\n")
    assert g.run_sh_args(heal)[1] == 2                                                   # a resume agrees
    (tmp_path / f"sft_{heal}.log").write_text(heal_sh(heal, 42) + "\n" + heal_sh(heal, 2) + "\n")
    with pytest.raises(g.Refused):
        g.run_sh_args(heal)


def test_training_complete_reads_the_train_runtime_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "LOGS", tmp_path)
    f = tmp_path / "sft_r.log"
    f.write_text("{'loss': '1', 'global_step/max_steps': '10/20'}\n")
    with pytest.raises(g.Refused):
        g.training_complete("r")
    f.write_text("x\r{'loss': '1', 'global_step/max_steps': '19/20'}\r{'train_runtime': '3', 'train_loss': '0.1', "
                 "'global_step/max_steps': '20/20', 'elapsed_time': '1s'}\n")
    assert g.training_complete("r") == (20, 20)
    f.write_text("{'train_runtime': '3', 'global_step/max_steps': '19/20'}\n")
    with pytest.raises(g.Refused):
        g.training_complete("r")


# --- disk ----------------------------------------------------------------------------------------------------------------
def test_disk_check_d1_d2_and_e10(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "CKPT", tmp_path)
    pins = {"XU_SEED_RUNS": g.NAME_DEFAULTS["XU_SEED_RUNS"], "XP_HEAL_RUNS": g.NAME_DEFAULTS["XP_HEAL_RUNS"]}
    assert g.plan_reserve(T("2026-12-20T13:59")) == 450 and g.plan_reserve(T("2026-12-20T14:00")) == 380
    assert g.plan_reserve(T("2026-12-21T00:00")) == 280 and g.plan_reserve(T("2026-12-21T12:00")) == 185
    assert g.plan_reserve(T("2026-12-22T00:00")) == 95 and g.plan_reserve(T("2026-12-22T08:00")) == 40
    t = T("2026-12-21T13:00")                                                            # reserve 185
    ok = int((300 + 218 + 185) * 1e9)
    assert g.disk_check("heal", pins, t, ok)["verdict"] == "GO"
    assert g.disk_check("heal", pins, t, ok - int(1e9))["verdict"] == "WAIT"
    assert g.disk_check("xu_seed", pins, t, ok)["verdict"] == "WAIT"                     # 339 save peak
    late = T("2026-12-22T09:00")                                                         # reserve 40: E10 binds
    r = g.disk_check("heal", pins, late, int(600e9))
    assert r["verdict"] == "WAIT" and any("E10" in p for p in r["problems"])
    assert g.disk_check("heal", pins, late, 640 * 2**30)["verdict"] == "GO"
    (tmp_path / g.RUN1 / "v0-x" / "checkpoint-10124").mkdir(parents=True)
    r = g.disk_check("heal", pins, late, int(2000e9))
    assert r["verdict"] == "WAIT" and r["d1_checkpoints"] == [g.RUN1]


# --- whole decisions on a synthetic world ---------------------------------------------------------------------------------
class World:
    def __init__(self):
        self.msv, self.proxy, self.new, self.m1 = {}, {}, {}, {}
        self.ids = [f"x{j:05d}" for j in range(2000)]

    def put(self, run, msv_k=(50, 50), proxy_k=1000, new_k=60, m1_k=50):
        self.msv[run] = msv(run, vec(100, msv_k[0]), creds(100, msv_k[1]))
        self.proxy[run] = {"run": run, "set": "unseen_v92", "p1": vec(2000, proxy_k, "x"), "truncated": 0,
                           "grader_guard": 0, "grader_compliance": 0, "files": {}}
        s5 = {"run": run, "set": "new_v9_ext5", "truncated": 0, "grader_guard": 0, "grader_compliance": 0, "files": {}}
        p1 = {("new_v9_ext5", *k): x for k, x in vec(100, new_k).items()}
        self.new[run] = {"run": run, "p1": p1, "sides": [s5]}
        self.m1[run] = {"run": run, "set": "m1", "c": {f"c{j:05d}": int(j < m1_k) for j in range(200)}, "truncated": 0,
                        "grader_guard": 0, "grader_compliance": 0, "file": f"/m1/{run}", "sha256": "0" * 64}


PINS = {"XU_SEED_RUNS": g.NAME_DEFAULTS["XU_SEED_RUNS"], "XU_SOUP": g.NAME_DEFAULTS["XU_SOUP"],
        "XP_HEAL_RUNS": g.NAME_DEFAULTS["XP_HEAL_RUNS"], "XP_SOUP": g.NAME_DEFAULTS["XP_SOUP"], "M1_SET": "m1set",
        "XP_KEEP_SET": "none", "R_T3_DEV_AGG": "", "V95_FREEZE_MANIFEST": f"{'0' * 64}  /v95/FREEZE_MANIFEST.json"}


def _world(monkeypatch, tmp_path, w: World, now_t, exports, answers=None, v95=None, pins_extra=None, recs_ms1=None):
    monkeypatch.setattr(v, "BOOT", 400)
    for name, val in (("GATE_DIR", tmp_path / "gate"), ("MOE", tmp_path / "moe"), ("JUDGE_DIR", tmp_path / "judge"),
                      ("E5_RECORD", tmp_path / "moe" / "e5" / "run1_proxy_t.json"), ("CKPT", tmp_path / "ckpt"),
                      ("LOGS", tmp_path / "logs")):
        monkeypatch.setattr(g, name, val)
    for name, val in (("DEV_SCORES", tmp_path / "dev_scores"), ("DEV_ACCESS_LOG", tmp_path / "dev_access.log"),
                      ("LOGS", tmp_path / "logs")):
        monkeypatch.setattr(v, name, val)
    (tmp_path / "dev_scores").mkdir(exist_ok=True)
    (tmp_path / "logs").mkdir(exist_ok=True)
    pins = {**PINS, **(pins_extra or {})}
    monkeypatch.setattr(g, "require_pins", lambda *a, **k: pins)
    monkeypatch.setattr(g, "rules_text", lambda rev: "RULES\n")
    monkeypatch.setattr(g, "gate_id", lambda pins: {"sha256": "0" * 64, "pins_commit": "c" * 40})
    ans = {"answers": answers or Q(), "commit": "c" * 40, "blob": "b" * 40, "committed_at": "2026-12-21T10:00:00+01:00",
           "detail": {}}
    holder = {"ans": ans}
    monkeypatch.setattr(g, "rule_status", lambda: holder["ans"])
    monkeypatch.setattr(g, "v95_records", lambda: v95 if v95 is not None else
                        {"C1": vrec("ADOPTED", "2026-12-21T10:00:00+01:00"),
                         "M1": {"m1_set": "m1set", "valid": True, "written_at": "2026-12-20T12:00:00+01:00"}})
    monkeypatch.setattr(g, "export_time", lambda run, soup=False: exports.get(run))
    monkeypatch.setattr(g, "provenance", lambda run, lineage, slot, pins: {"run": run, "slot": slot})
    monkeypatch.setattr(g, "v94_data_ok", lambda: {})
    monkeypatch.setattr(g, "soup_check", lambda soup, ings: {"soup": soup, "ingredients": ings})
    monkeypatch.setattr(g, "k2_status", lambda pins, recs, t: {"met": True, "launched_at": "x", "run": "h"})
    monkeypatch.setattr(v, "proxy_ids", lambda manifests, pins: (w.ids, [], {}))
    monkeypatch.setattr(v, "msv_keep", lambda ref: {"p1": sorted(ref["p1"]), "p2": sorted(ref["p2"]), "excluded": {}})
    monkeypatch.setattr(v, "m3_report", lambda *a: {"reported": True})
    monkeypatch.setattr(g, "r_inputs_check", lambda R, recs, sides: {"R": R})
    monkeypatch.setattr(g, "now", lambda: now_t[0])
    x7 = {"passed": True, "problems": [], "dry_runs": {}, "package": {"census": {"total": 34_614_191_472,
                                                                                 "active": 3_408_569_712}}}
    monkeypatch.setattr(g, "x7", lambda var, X, package, compare=None: x7)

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
    if recs_ms1 is not None:
        (tmp_path / "gate" / "MS1").mkdir(parents=True, exist_ok=True)
        (tmp_path / "gate" / "MS1" / "ms1.json").write_text(json.dumps(recs_ms1))
    return holder, x7


def _package(tmp_path, X):
    d = tmp_path / "moe" / X
    d.mkdir(parents=True, exist_ok=True)
    (d / "package.txt").write_text(str(tmp_path / "pkg") + "\n")


def _decide(phase):
    return g.cmd_decide(g.build_parser().parse_args(["decide", "--phase", phase]))


def _look(tmp_path, X, at: dt.datetime, rc=0, write=True):
    pre = tmp_path / "gate" / "X" / "prelook.json"
    log = tmp_path / "dev_access.log"
    ts = [(at + dt.timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%M:%S") for m in (0, 10)]
    with open(log, "a") as f:
        f.write(f"{ts[0]}\ttools/moe/score_moe.sh\tMOE-DEV-LOOK-START cand=X run={X} prelook_sha256={g.sha256_file(pre)}\n")
    agg = tmp_path / "dev_scores" / f"{X}{v.DEV_TAG}.json"
    if write:
        agg.write_text(json.dumps({"run": X + v.DEV_TAG}))
        mt = (at + dt.timedelta(minutes=5)).timestamp()
        os.utime(agg, (mt, mt))
    with open(log, "a") as f:
        f.write(f"{ts[1]}\ttools/moe/score_moe.sh\tMOE-DEV-LOOK-END cand=X run={X} rc={rc} "
                f"aggregate_sha256={g.sha256_file(agg) if agg.exists() else ''}\n")
    return agg


def _dev(monkeypatch, tmp_path, nums: dict):
    def og_call(name, *args, **kw):
        if name == "dev_side":
            return {"run": args[0], "file": str(args[1])}
        if name == "same_dev_basis":
            return None
        if name == "dev_code_check":
            return {"comparisons": {k: {"runs": x} for k, x in args[0].items()}}
        raise AssertionError(name)
    monkeypatch.setattr(v, "og_call", og_call)
    monkeypatch.setattr(v, "og", lambda: type("OG", (), {"FACT_JUDGE_VERSION": {}})())
    monkeypatch.setattr(v, "dev_numbers", lambda p: {**nums[Path(p).name.split("@")[0]], "file": str(p),
                                                    "sha256": g.sha256_file(Path(p))})


def _r_agg(tmp_path, R, final_rec):
    """R's dev aggregate as its adopted V95 final record pins it."""
    p = tmp_path / "dev_scores" / f"{R}{v.DEV_TAG}.json"
    p.write_text(R)
    final_rec["final"]["dev"] = {R: {"sha256": g.sha256_file(p)}}


def _xu_world(xu_kw=None, r_kw=None):
    w = World()
    w.put(v.C1_SOUP, **(r_kw or {}))
    w.put(v.RC5_T3, msv_k=(50, 50), proxy_k=1000, new_k=60, m1_k=50)
    w.put(g.RUN1, **({"proxy_k": 1060, "msv_k": (50, 50), "m1_k": 50} | (xu_kw or {})))
    return w


def test_full_decision_xu_standby_against_c1(tmp_path, monkeypatch):
    w = _xu_world()
    now_t = [T("2026-12-22T13:00")]
    c1 = vrec("ADOPTED", "2026-12-21T10:00:00+01:00")
    v95 = {"C1": c1, "M1": {"m1_set": "m1set", "valid": True}}
    _world(monkeypatch, tmp_path, w, now_t, {g.RUN1: T("2026-12-21T09:00")}, v95=v95)
    _package(tmp_path, g.RUN1)
    assert _decide("prelook") == 0
    pre = json.loads((tmp_path / "gate" / "X" / "prelook.json").read_text())
    assert pre["status"] == "LOOK_AUTHORIZED" and pre["variant"] == "XU" and pre["X"] == g.RUN1
    assert pre["R"] == v.C1_SOUP and set(pre["bars"]) == {"X1", "X2", "X3", "X4", "X5", "X6", "X7"}
    assert pre["bars"]["X4"]["against"] == "rc5" and pre["plan"]["designation"] == "STANDBY"
    assert pre["bars"]["X1"]["vs_rc5"] and pre["bars"]["X6"]["gates"] is False
    assert pre["P"] == {"active": 3_408_569_712, "total": 34_614_191_472}
    assert "STATUS: LOOK_AUTHORIZED" in (tmp_path / "gate" / "X" / "prelook.txt").read_text()
    assert _decide("prelook") == 2                                                        # decided once
    assert _decide("final") == 2                                                          # no look yet: refused
    _look(tmp_path, g.RUN1, T("2026-12-22T13:10"))
    _r_agg(tmp_path, v.C1_SOUP, c1)
    _dev(monkeypatch, tmp_path, {g.RUN1: dev("0.4700", "0.4700", 40), v.C1_SOUP: dev("0.3950", "0.3950", 40)})
    now_t[0] = T("2026-12-22T14:00")
    assert _decide("final") == 0
    fin = json.loads((tmp_path / "gate" / "X" / "final.json").read_text())
    assert fin["status"] == "PASSED" and fin["designation"] == "STANDBY"
    assert fin["bars"]["X8"]["basis"] == "active" and fin["bars"]["X8"]["passed_by_basis"]["total"] is False
    assert _decide("final") == 2


def test_x8_fails_when_s_is_below_r(tmp_path, monkeypatch):
    w = _xu_world()
    now_t = [T("2026-12-22T13:00")]
    c1 = vrec("ADOPTED", "2026-12-21T10:00:00+01:00")
    _world(monkeypatch, tmp_path, w, now_t, {g.RUN1: T("2026-12-21T09:00")}, v95={"C1": c1, "M1": {"m1_set": "m1set",
                                                                                                   "valid": True}})
    _package(tmp_path, g.RUN1)
    assert _decide("prelook") == 0
    _look(tmp_path, g.RUN1, T("2026-12-22T13:10"))
    _r_agg(tmp_path, v.C1_SOUP, c1)
    _dev(monkeypatch, tmp_path, {g.RUN1: dev("0.4500", "0.4500", 40), v.C1_SOUP: dev("0.3900", "0.3900", 40)})
    now_t[0] = T("2026-12-22T14:00")
    assert _decide("final") == 10                                     # 0.4500 x 1.0318 < 0.3900 x 1.2037
    assert json.loads((tmp_path / "gate" / "X" / "final.json").read_text())["status"] == "NOT_PASSED"


@pytest.mark.parametrize("bar,mutate", [
    ("X1", lambda w: w.msv.__setitem__(g.RUN1, msv(g.RUN1, vec(100, 48), creds(100, 50)))),
    ("X2", lambda w: w.new[g.RUN1].__setitem__("p1", {("new_v9_ext5", *k): x for k, x in vec(100, 57).items()})),
    ("X3", lambda w: w.proxy[g.RUN1].__setitem__("p1", vec(2000, 1039, "x"))),
    ("X4", lambda w: w.m1[g.RUN1].__setitem__("c", {f"c{j:05d}": int(j < 43) for j in range(200)})),
    ("X5", lambda w: w.proxy[g.RUN1].__setitem__("truncated", 1)),
])
def test_each_bar_can_fail_before_the_look(tmp_path, monkeypatch, bar, mutate):
    w = _xu_world()
    mutate(w)
    now_t = [T("2026-12-22T13:00")]
    _world(monkeypatch, tmp_path, w, now_t, {g.RUN1: T("2026-12-21T09:00")})
    _package(tmp_path, g.RUN1)
    assert _decide("prelook") == 10
    pre = json.loads((tmp_path / "gate" / "X" / "prelook.json").read_text())
    assert pre["status"] == "NOT_PASSED" and bar in pre["why"]


def test_x7_failure_fails_the_prelook(tmp_path, monkeypatch):
    w = _xu_world()
    now_t = [T("2026-12-22T13:00")]
    _h, x7 = _world(monkeypatch, tmp_path, w, now_t, {g.RUN1: T("2026-12-21T09:00")})
    _package(tmp_path, g.RUN1)
    x7.update(passed=False, problems=["0.90: the dry run at 0.90 failed twice"])
    assert _decide("prelook") == 10


def test_timing_not_yet_before_r_or_k3_and_abandoned_after_k4(tmp_path, monkeypatch):
    w = _xu_world()
    now_t = [T("2026-12-22T11:59")]
    _world(monkeypatch, tmp_path, w, now_t, {g.RUN1: T("2026-12-21T09:00")})
    _package(tmp_path, g.RUN1)
    assert _decide("prelook") == 3                                                        # before K3
    now_t[0] = T("2026-12-23T18:01")                                                      # R at Mon 10:00: latest Wed 18:00
    assert _decide("prelook") == 10
    assert json.loads((tmp_path / "gate" / "X" / "prelook.json").read_text())["status"] == "ABANDONED"
    w2 = _xu_world()
    tp = tmp_path / "w2"
    tp.mkdir()
    _world(monkeypatch, tp, w2, [T("2026-12-22T13:00")], {g.RUN1: T("2026-12-21T09:00")}, v95={})
    assert _decide("prelook") == 3                                                        # R not decided


def test_ingredients_exported_after_k3_do_not_count(tmp_path, monkeypatch):
    w = _xu_world()
    seed2 = PINS["XU_SEED_RUNS"].split()[0]
    w.put(seed2)
    now_t = [T("2026-12-22T13:00")]
    _world(monkeypatch, tmp_path, w, now_t, {g.RUN1: T("2026-12-21T09:00"), seed2: T("2026-12-22T12:00:01")})
    _package(tmp_path, g.RUN1)
    assert _decide("prelook") == 0
    pre = json.loads((tmp_path / "gate" / "X" / "prelook.json").read_text())
    assert pre["X"] == g.RUN1 and pre["plan"]["XU"]["exported_after_k3"] == [seed2]


def test_xu_soup_of_two_runs_has_x6(tmp_path, monkeypatch):
    w = _xu_world()
    seed2 = PINS["XU_SEED_RUNS"].split()[0]
    w.put(seed2, proxy_k=1060)
    w.put(PINS["XU_SOUP"], proxy_k=1070)
    now_t = [T("2026-12-22T13:00")]
    _world(monkeypatch, tmp_path, w, now_t, {g.RUN1: T("2026-12-21T09:00"), seed2: T("2026-12-22T11:00")})
    _package(tmp_path, PINS["XU_SOUP"])
    assert _decide("prelook") == 0
    pre = json.loads((tmp_path / "gate" / "X" / "prelook.json").read_text())
    assert pre["X"] == PINS["XU_SOUP"] and pre["bars"]["X6"]["passed"] and "soup_minus_mean" in pre["bars"]["X6"]
    assert [t["slot"] for t in pre["training"]] == [0, 1]


def test_xp_chosen_when_built_and_xu_is_out(tmp_path, monkeypatch):
    w = _xu_world()
    heal = PINS["XP_HEAL_RUNS"].split()[0]
    w.put(heal, proxy_k=1060)
    now_t = [T("2026-12-22T13:00")]
    _world(monkeypatch, tmp_path, w, now_t, {g.RUN1: T("2026-12-21T09:00"), heal: T("2026-12-22T09:00")},
           answers=Q("yes", "no", "yes"), pins_extra={"XP_KEEP_SET": f"{'0' * 64}  /k"},
           recs_ms1={"status": "PASSED", "pins": {}})
    _package(tmp_path, heal)
    assert _decide("prelook") == 0
    pre = json.loads((tmp_path / "gate" / "X" / "prelook.json").read_text())
    assert pre["variant"] == "XP" and pre["X"] == heal and pre["plan"]["designation"] == "CANDIDATE"


def test_ms1_failed_drops_xp_and_xu_stays_standby(tmp_path, monkeypatch):
    w = _xu_world()
    heal = PINS["XP_HEAL_RUNS"].split()[0]
    w.put(heal)
    _world(monkeypatch, tmp_path, w, [T("2026-12-22T13:00")], {g.RUN1: T("2026-12-21T09:00"),
                                                               heal: T("2026-12-22T09:00")},
           pins_extra={"XP_KEEP_SET": f"{'0' * 64}  /k"}, recs_ms1={"status": "FAILED", "pins": {}})
    _package(tmp_path, g.RUN1)
    assert _decide("prelook") == 0
    assert json.loads((tmp_path / "gate" / "X" / "prelook.json").read_text())["variant"] == "XU"


def test_no_moe_when_the_base_is_not_allowed(tmp_path, monkeypatch):
    w = _xu_world()
    _world(monkeypatch, tmp_path, w, [T("2026-12-22T13:00")], {g.RUN1: T("2026-12-21T09:00")}, answers=Q("no"))
    assert _decide("prelook") == 10
    pre = json.loads((tmp_path / "gate" / "X" / "prelook.json").read_text())
    assert pre["status"] == "NO_MOE" and "base is not allowed" in pre["why"]


def test_a_written_no_between_the_phases_drops_x(tmp_path, monkeypatch):
    w = _xu_world()
    now_t = [T("2026-12-22T13:00")]
    holder, _ = _world(monkeypatch, tmp_path, w, now_t, {g.RUN1: T("2026-12-21T09:00")}, answers=Q("yes", "yes"))
    _package(tmp_path, g.RUN1)
    assert _decide("prelook") == 0
    _look(tmp_path, g.RUN1, T("2026-12-22T13:10"))
    holder["ans"] = {**holder["ans"], "answers": Q("yes", "yes", "no")}                    # P = total arrives in writing
    now_t[0] = T("2026-12-22T14:00")
    assert _decide("final") == 10
    assert json.loads((tmp_path / "gate" / "X" / "final.json").read_text())["status"] == "DROPPED"


def test_final_after_k4_is_abandoned_without_reading_the_look(tmp_path, monkeypatch):
    w = _xu_world()
    now_t = [T("2026-12-23T17:00")]
    _world(monkeypatch, tmp_path, w, now_t, {g.RUN1: T("2026-12-21T09:00")})
    _package(tmp_path, g.RUN1)
    assert _decide("prelook") == 0
    now_t[0] = T("2026-12-23T18:01")
    assert _decide("final") == 10
    assert json.loads((tmp_path / "gate" / "X" / "final.json").read_text())["status"] == "ABANDONED"


@pytest.mark.parametrize("problem", ["two_starts", "rc1", "wrong_run", "no_agg", "before_prelook"])
def test_final_refuses_a_look_not_logged_as_authorized(tmp_path, monkeypatch, problem):
    w = _xu_world()
    now_t = [T("2026-12-22T13:00")]
    c1 = vrec("ADOPTED", "2026-12-21T10:00:00+01:00")
    _world(monkeypatch, tmp_path, w, now_t, {g.RUN1: T("2026-12-21T09:00")}, v95={"C1": c1, "M1": {"m1_set": "m1set",
                                                                                                   "valid": True}})
    _package(tmp_path, g.RUN1)
    assert _decide("prelook") == 0
    at = T("2026-12-22T12:50") if problem == "before_prelook" else T("2026-12-22T13:10")
    _look(tmp_path, g.RUN1 if problem != "wrong_run" else "other", at, rc=1 if problem == "rc1" else 0,
          write=problem != "no_agg")
    if problem == "two_starts":
        _look(tmp_path, g.RUN1, T("2026-12-22T13:30"))
    _r_agg(tmp_path, v.C1_SOUP, c1)
    _dev(monkeypatch, tmp_path, {g.RUN1: dev("0.47", "0.47", 40), v.C1_SOUP: dev("0.39", "0.39", 40)})
    now_t[0] = T("2026-12-22T14:00")
    assert _decide("final") == 2
    assert not (tmp_path / "gate" / "X" / "final.json").exists()


def test_prelook_refuses_an_earlier_dev_trace(tmp_path, monkeypatch):
    w = _xu_world()
    _world(monkeypatch, tmp_path, w, [T("2026-12-22T13:00")], {g.RUN1: T("2026-12-21T09:00")})
    _package(tmp_path, g.RUN1)
    (tmp_path / "dev_scores" / f"{g.RUN1}{v.DEV_TAG}.json").write_text("{}")
    assert _decide("prelook") == 2


def test_designation_command_and_the_upload_cutoff(tmp_path, monkeypatch, capsys):
    w = _xu_world()
    now_t = [T("2026-12-22T13:00")]
    c1 = vrec("ADOPTED", "2026-12-21T10:00:00+01:00")
    holder, _ = _world(monkeypatch, tmp_path, w, now_t, {g.RUN1: T("2026-12-21T09:00")},
                       v95={"C1": c1, "M1": {"m1_set": "m1set", "valid": True}})
    _package(tmp_path, g.RUN1)
    assert _decide("prelook") == 0
    _look(tmp_path, g.RUN1, T("2026-12-22T13:10"))
    _r_agg(tmp_path, v.C1_SOUP, c1)
    _dev(monkeypatch, tmp_path, {g.RUN1: dev("0.4700", "0.4700", 40), v.C1_SOUP: dev("0.3950", "0.3950", 40)})
    now_t[0] = T("2026-12-22T14:00")
    assert _decide("final") == 0
    capsys.readouterr()
    run = lambda: g.cmd_designation(g.build_parser().parse_args(["designation"]))
    assert run() == 0 and json.loads(capsys.readouterr().out)["designation"] == "STANDBY"
    holder["ans"] = {**holder["ans"], "answers": Q("yes", "yes", "yes"), "committed_at": "2026-12-27T10:00:00+01:00"}
    assert run() == 0 and json.loads(capsys.readouterr().out)["designation"] == "CANDIDATE"
    holder["ans"] = {**holder["ans"], "committed_at": "2026-12-28T12:00:01+01:00"}
    assert run() == 0 and json.loads(capsys.readouterr().out)["designation"] == "STANDBY_EXPIRED"
    lines = (tmp_path / "gate" / "X" / "designation.jsonl").read_text().splitlines()
    assert len(lines) == 3


# --- pins -----------------------------------------------------------------------------------------------------------------
def test_pin_value_forms():
    assert g.pin_value_problem("PINS_FORMAT", "fixed", "moe-pins-1") is None
    assert g.pin_value_problem("PINS_FORMAT", "fixed", "v95-pins-1")
    assert g.pin_value_problem("K3", "time", "2026-12-22T12:00:00+01:00") is None
    assert g.pin_value_problem("K3", "time", "2026-12-22T13:00:00+01:00")
    assert g.pin_value_problem("K3", "time", "2026-12-22T12:00:00")
    assert g.pin_value_problem("APPROVAL", "text", 'x 2026-12-20 09:35 "approve all the decisions in the addendum"') is None
    assert g.pin_value_problem("APPROVAL", "text", "approved")
    assert g.pin_value_problem("XP_KEEP_SET", "vfile", "none") is None
    assert g.pin_value_problem("XP_MS1_EVIDENCE", "vfile", "none")
    assert g.pin_value_problem("XU_SEED_RUNS", "names", "a_d2 a_d3") is None
    assert g.pin_value_problem("XU_SEED_RUNS", "names", "a_d2 a_d2")
    assert g.pin_value_problem("XP_HEAL_RUNS", "names", "a b")
    assert g.pin_value_problem("MOECODE_SOUP", "blob", f"{'a' * 40}  package/soup.py") is None
    assert g.pin_value_problem("MOECODE_SOUP", "blob", f"{'a' * 40}  package/wise.py")


def test_pins_template_lists_every_pin_once_in_its_form():
    text = (REPO / "tools" / "moe" / "PINS_TEMPLATE.txt").read_text()
    pins, probs = v.parse_pins(text)
    assert not probs
    specs = g.pin_specs()
    assert sorted(pins) == sorted(k for k, _, _ in specs)
    for key, kind, _ in specs:
        if pins[key] != g.TO_FILL:
            assert g.pin_value_problem(key, kind, pins[key]) is None, key
    for k in ("GATE_SHA256", "SCORE_JOB_SHA256", "E5_SCRIPT_SHA256", "TRANSCRIPTION_CHECK", "XP_KEEP_SET"):
        assert pins[k] == g.TO_FILL
    committed = v.parse_pins(g.git_show(g.V95_REF, v.PINS_REL).decode())[0]
    for k in (*g.V95_FILE_KEYS, *g.V95_VALUE_KEYS):
        assert pins[k] == committed[k], k                                               # copied from registry-v1


def test_check_pins_refuses_uncommitted_or_changed_pins(tmp_path, monkeypatch):
    text = (REPO / "tools" / "moe" / "PINS_TEMPLATE.txt").read_text()
    f = tmp_path / "PINS.txt"
    f.write_text(text)
    monkeypatch.setattr(g, "PINS_FILE", f)
    real_show = g.git_show
    monkeypatch.setattr(g, "git_show", lambda rev, rel: f.read_bytes() if rel == g.PINS_REL else real_show(rev, rel))
    _pins, probs = g.check_pins({"*"})
    assert not [p for p in probs if "TO_FILL but needed" in p and "XP_" in p]            # X_P pins not needed for '*'
    _pins, probs = g.check_pins({"*", "MS1"})
    assert [p for p in probs if "XP_MS1_EVIDENCE is TO_FILL" in p]
    _pins, probs = g.check_pins({"*", "XU"})
    assert [p for p in probs if "MOECODE_SOUP is TO_FILL" in p]
    monkeypatch.setattr(g, "git_show", real_show)                                       # not committed on moe-route
    _pins, probs = g.check_pins({"*"})
    assert [p for p in probs if "differs from moe-route's committed file" in p]
    monkeypatch.setattr(g, "git_show", lambda rev, rel: f.read_bytes() if rel == g.PINS_REL else real_show(rev, rel))
    f.write_text(text.replace("K3=2026-12-22T12:00:00+01:00", "K3=2026-12-22T18:00:00+01:00"))
    _pins, probs = g.check_pins({"*"})
    assert [p for p in probs if p.startswith("PINS: K3=")]
    f.write_text(text)
    _pins, probs = g.check_pins({"*"}, {"MS1": {"pins": {"K3": "2026-12-22T11:00:00+01:00"}}})
    assert [p for p in probs if "a filled pin never changes" in p]


# --- E5 -----------------------------------------------------------------------------------------------------------------
def _e5_world(tmp_path, monkeypatch, k_correct, trunc_ids=(), think=False):
    e5 = _load(E5_FILE, "e5_under_test")
    eg = e5.g
    monkeypatch.setattr(eg, "E5_RECORD", tmp_path / "e5" / "run1_proxy_t.json")
    monkeypatch.setattr(eg, "GATE_DIR", tmp_path / "gate")
    monkeypatch.setattr(eg, "MOE", tmp_path / "moe")
    monkeypatch.setattr(eg, "now", lambda: T("2026-12-21T07:00"))
    me = g.sha256_file(E5_FILE)
    monkeypatch.setattr(eg, "require_pins", lambda *a, **k: {"E5_SCRIPT_SHA256": me})
    monkeypatch.setattr(eg, "gate_id", lambda pins: {"sha256": "0" * 64})
    monkeypatch.setattr(eg, "export_time", lambda run, soup=False: T("2026-12-20T20:00"))
    ids = [f"x{j:05d}" for j in range(1930)] + [f"y{j:05d}" for j in range(123)]
    pf = tmp_path / "moe" / g.RUN1 / "official_unseen_v92" / "preds.jsonl"
    pf.parent.mkdir(parents=True)
    pf.write_text("".join(json.dumps({"id": i, "raw": "x", "truncated": i in trunc_ids, "opened_think": think}) + "\n"
                          for i in ids))
    os.utime(pf, (T("2026-12-21T05:00").timestamp(),) * 2)
    monkeypatch.setattr(eg.v, "items", lambda s: ([{"id": i} for i in ids], []))
    monkeypatch.setattr(eg.v, "proxy_ids", lambda m, p: (ids[:1930], [], {}))
    monkeypatch.setattr(eg.v, "Cache", lambda pairs: type("C", (), {"conflicts": 0, "files": []})())
    side = {"p1": {(i, 0): int(j < k_correct) for j, i in enumerate(ids)}, "judged_null": [],
            "truncated": len(trunc_ids)}
    monkeypatch.setattr(eg.v, "side_from_preds", lambda root, run, s, cache, p2=True: side)
    return e5


def test_e5_reads_once_and_the_093_boundary(tmp_path, monkeypatch, capsys):
    e5 = _e5_world(tmp_path, monkeypatch, 180)
    assert e5.main() == 0
    rec = json.loads((tmp_path / "e5" / "run1_proxy_t.json").read_text())
    assert rec["condition_b"] is True and rec["rows"] == 1930 and rec["truncated"] == 0 and rec["run"] == g.RUN1
    assert rec["detail"]["correct_items"] == 180 and abs(rec["T"] - 180 / 1930) < 1e-6
    out = capsys.readouterr().out
    assert "HOLDS" in out and "0.09" not in out                                          # T is not printed
    assert e5.main() == 2                                                                # never a second read
    assert not (tmp_path / "e5" / "run1_proxy_t.started").exists()


def test_e5_179_items_or_a_truncation_do_not_hold(tmp_path, monkeypatch):
    e5 = _e5_world(tmp_path, monkeypatch, 179)
    assert e5.main() == 0
    assert json.loads((tmp_path / "e5" / "run1_proxy_t.json").read_text())["condition_b"] is False
    t2 = tmp_path / "b"
    t2.mkdir()
    e5 = _e5_world(t2, monkeypatch, 1930, trunc_ids={"x00007"})
    assert e5.main() == 0
    rec = json.loads((t2 / "e5" / "run1_proxy_t.json").read_text())
    assert rec["condition_b"] is False and rec["truncated"] == 1
    t3 = tmp_path / "c"
    t3.mkdir()
    e5 = _e5_world(t3, monkeypatch, 1930, trunc_ids={"y00007"})                           # outside the 1,930 rows:
    assert e5.main() == 0                                                                 # the stricter reading counts
    rec = json.loads((t3 / "e5" / "run1_proxy_t.json").read_text())                      # every Pass-1 reply
    assert rec["condition_b"] is False and rec["truncated"] == 0 and rec["truncated_all_pass1"] == 1


def test_e5_refuses_thinking_replies_and_an_unfinished_read(tmp_path, monkeypatch):
    e5 = _e5_world(tmp_path, monkeypatch, 500, think=True)
    assert e5.main() == 2 and not (tmp_path / "e5" / "run1_proxy_t.json").exists()
    t2 = tmp_path / "b"
    t2.mkdir()
    e5 = _e5_world(t2, monkeypatch, 500)
    (t2 / "e5").mkdir(parents=True)
    (t2 / "e5" / "run1_proxy_t.started").write_text("{}")
    assert e5.main() == 2 and not (t2 / "e5" / "run1_proxy_t.json").exists()


def _e5_check():
    return _load(REPO / "tools" / "moe" / "e5_check.py", "e5_check_for_gate_tests")


def test_e5_record_reads_as_e5_check_expects(tmp_path, monkeypatch):
    e5 = _e5_world(tmp_path, monkeypatch, 200)
    assert e5.main() == 0
    rec = json.loads((tmp_path / "e5" / "run1_proxy_t.json").read_text())
    assert rec["T_exact"] == "20/193" and rec["truncated_all_pass1"] == 0                # 200/1930, exact
    for keys in (("rows", "n", "n1", "n_rows", "pass1_rows"), ("truncated", "truncated_replies", "n_truncated",
                                                                "truncated1"),
                 ("truncated_all_pass1", "truncated_all_pass1_rows")):
        assert sum(k in rec for k in keys) == 1                                          # exactly one of each, top level
    assert e5.started_marker() == tmp_path / "e5" / "run1_proxy_t.started"
    ec = _e5_check()
    b = ec.cond_b(tmp_path / "e5" / "run1_proxy_t.json")                                 # B5 reads B4's record:
    assert b["passed"] is True and b["keys_read"][0] == "T_exact"                         # the exact value first
    assert b["record_condition_b"] is True and "T" not in b and "20/193" not in json.dumps(ec.to_json(b))


@pytest.mark.parametrize("k,trunc,ok", [(180, (), True), (179, (), False), (1930, {"y00001"}, False)])
def test_e5_check_agrees_with_the_record_at_the_boundary(tmp_path, monkeypatch, k, trunc, ok):
    e5 = _e5_world(tmp_path, monkeypatch, k, trunc_ids=trunc)
    assert e5.main() == 0
    b = _e5_check().cond_b(tmp_path / "e5" / "run1_proxy_t.json")
    assert b["passed"] is ok and b["record_condition_b"] is ok


# --- score_moe.sh -----------------------------------------------------------------------------------------------------------
NO_LOCK = "/nonexistent/moe_gate_tests/MOE_TRAINING.lock"   # by default never the real MoE lock (a live chain holds it)


def sh(script: str, **env) -> subprocess.CompletedProcess:
    full = f"SCORE_MOE_TEST=1 source {JOB_FILE}\n{script}"
    return subprocess.run(["bash", "-c", full], capture_output=True, text=True, timeout=120,
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "MOE_LOCK": NO_LOCK, **env})


def test_job_syntax_modes_and_gpu_list():
    assert subprocess.run(["bash", "-n", str(JOB_FILE)]).returncode == 0
    assert sh("gpus_ok && echo ok").stdout.strip() == "ok"                                 # default 3 4 5 6
    assert sh("GPUS=0; gpus_ok && echo ok").stdout.strip() == "ok"
    for bad in ("1", "2", "7", "3 7", ""):
        assert sh(f"GPUS='{bad}'; gpus_ok && echo ok || echo no").stdout.strip() == "no", bad
    r = subprocess.run(["bash", str(JOB_FILE), "nonsense"], capture_output=True, text=True)
    assert r.returncode == 2 and "usage" in r.stdout
    r = subprocess.run(["bash", str(JOB_FILE), "e5"], capture_output=True, text=True,
                       env={**os.environ, "GPUS": "1"})
    assert r.returncode == 2 and "GPUS" in r.stdout


def test_job_gpu0_needs_a_deadline_and_refuses_before_anything_is_written(tmp_path):
    base = {k: v for k, v in os.environ.items() if k not in ("GPUS", "DEADLINE", "NOT_BEFORE", "SCORE_MOE_TEST")}
    for extra, msg in (({"GPUS": "0"}, "DEADLINE=<ISO> (the GPU-0 slot's hard stop) is required"),
                       ({"GPUS": "0 3"}, "is required"),
                       ({"GPUS": "0", "DEADLINE": "not a time"}, "is not a time"),
                       ({"GPUS": "0", "DEADLINE": "2020-01-01T00:00:00+01:00"}, "less than"),
                       ({"GPUS": "3", "DEADLINE": "2020-01-01T00:00:00+01:00"}, "less than"),
                       ({"GPUS": "3", "NOT_BEFORE": "bogus"}, "NOT_BEFORE")):
        r = subprocess.run(["bash", str(JOB_FILE), "e5"], env={**base, **extra}, capture_output=True, text=True,
                           timeout=60)
        assert r.returncode == 2 and msg in r.stdout, (extra, r.stdout, r.stderr)


def test_job_deadlines_per_gpu_and_the_timeout_wrapper():
    r = sh("now=$(date +%s); RELEASE_LATEST=$(date -d @$((now + 7200)) -Is)\n"
           "DL0=$((now + 3600)); echo $(( $(dl_of 0) - now )) $(( $(dl_of 3) - now ))\n"
           "DL0=$((now + 9000)); echo $(( $(dl_of 0) - now )) $(( $(dl_of 6) - now ))\n"
           "DL0=; echo $(dl_of 0) $(( $(dl_of 4) - now ))\n"
           "timeout() { echo \"timeout $*\"; }; MARGIN=120; GPU=0; DL0=$((now + 1000)); gpu_run env X=1 cmd a\n"
           "DL0=$((now + 150)); gpu_run cmd b; echo rc=$?")
    lines = r.stdout.strip().splitlines()
    assert lines[0].split() == ["3600", "3600"] and lines[1].split() == ["9000", "7200"]   # 3-6: never past the release
    assert lines[2].split() == ["0", "7200"]                                              # GPU 0 without a deadline: none
    t = lines[3].split()
    assert t[:3] == ["timeout", "-k", "60"] and 875 <= int(t[3]) <= 880 and t[4:] == ["env", "X=1", "cmd", "a"]
    assert lines[4] == "rc=124"                                                           # too little time: not run


def test_job_gpu_acquire_gives_up_without_enough_time(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    r = sh(f"CL={logs / 'job.log'}; LK={tmp_path / 'lk'}; V95={tmp_path / 'v95'}; GPUS=0; MIN_LEFT=900\n"
           "usable3() { return 0; }; sleep() { :; }\n"                                  # no GPU or plan file is read
           "DL0=$(( $(date +%s) + 600 )); gpu_acquire probe && echo HELD || echo NOT-STARTED\n"
           "DL0=$(( $(date +%s) + 20000 )); gpu_acquire look 14400 && echo LOOK-HELD-$GPU; gpu_release\n"
           "DL0=$(( $(date +%s) + 3000 )); gpu_acquire look 14400 && echo HELD || echo LOOK-NOT-STARTED\n"
           "DL0=$(( $(date +%s) + 3000 )); NB0=$(( $(date +%s) + 100000 ))\n"           # NOT_BEFORE in the future: waits
           "( gpu_acquire early; echo rc=$? ) & p=$!; command sleep 1; kill $p 2>/dev/null; wait $p 2>/dev/null\n"
           "echo done")
    assert r.stdout.split() == ["NOT-STARTED", "LOOK-HELD-0", "LOOK-NOT-STARTED", "done"], (r.stdout, r.stderr)
    assert "not started: no GPU of 0 has 900s" in (logs / "job.log").read_text()


def test_job_gpu0_opens_only_after_v95_run_1_or_in_the_sunday_gap(tmp_path):
    st, ck, v95, logs = tmp_path / "st", tmp_path / "ckpt", tmp_path / "v95", tmp_path / "logs"
    for d in (st, ck, v95, logs):
        d.mkdir()
    base = (f"V95B_ST={st}; C={ck}; V95={v95}; L={logs}; V95B_END=\"{ck}/v95b_chain.DONE {ck}/v95b_chain.FAILED "
            f"{ck}/v95b_chain.PARTIAL\"; now=$(date +%s)\n")
    gap = ("SUN_GAP_START=$(date -d @$((now - 60)) -Is); SUN_GAP_STOP=$(date -d @$((now + 3600)) -Is)\n")
    probe = "gpu0_open && echo open || echo closed"
    assert sh(base + "DL0=$((now + 1800)); " + probe).stdout.strip() == "closed"            # before v9.5 run 1
    assert sh(base + gap + "DL0=$((now + 1800)); " + probe).stdout.strip() == "closed"      # gap, eval job not done
    (v95 / "gate" / "M1").mkdir(parents=True)
    (v95 / "gate" / "M8_stock_qwen35_9b").mkdir(parents=True)
    (v95 / "gate" / "M1" / "validity.json").write_text("x")
    (v95 / "gate" / "M8_stock_qwen35_9b" / "m8.json").write_text("x")
    (logs / "chain_v95_eval_t3.log").write_text("... F1 scored ...\n")
    assert sh(base + gap + "DL0=$((now + 1800)); " + probe).stdout.strip() == "open"        # the gap, deadline in it
    assert sh(base + gap + "DL0=$((now + 3601)); " + probe).stdout.strip() == "closed"      # deadline after the gap
    assert sh(base + "DL0=$((now + 1800)); " + probe).stdout.strip() == "closed"            # not in the gap
    (st / "R1_ended").write_text("")
    assert sh(base + "DL0=$((now + 99999)); " + probe).stdout.strip() == "open"             # after v9.5 run 1
    (st / "R1_ended").unlink()
    (ck / "v95b_chain.FAILED").write_text("x")
    assert sh(base + "DL0=$((now + 99999)); " + probe).stdout.strip() == "open"             # chain_v95b ended


def test_job_usable3_uses_gpu0_only_when_it_is_open(tmp_path):
    """The wiring of gpu0_open into usable3 (a mutant that dropped it survived): an empty GPU 0 is still refused until
    v9.5 run 1 ended; then it is used."""
    st = tmp_path / "st"
    st.mkdir()
    base = (f"V95B_ST={st}; C={tmp_path}; V95={tmp_path}; L={tmp_path}; V95B_END=; DL0=$(( $(date +%s) + 3600 ))\n"
            "SUN_GAP_START=2099-01-01T00:00:00+01:00; used() { echo 0; }; sleep() { :; }\n")
    assert sh(base + "usable3 0 && echo used || echo refused").stdout.strip() == "refused"
    (st / "R1_ended").write_text("")
    assert sh(base + "usable3 0 && echo used || echo refused").stdout.strip() == "used"
    assert sh(base + "used() { echo 5000; }; usable3 0 && echo used || echo refused").stdout.strip() == "refused"


def test_job_gpu0_stays_closed_in_c1s_window(tmp_path):
    """Should-fix 2 of the re-check: after v9.5 run 1 ended, a GPU-0 block is refused while the V95 gate's C1 plan is GO
    and C1 is undecided (read only: the eval job's 'C1 plan:' line, eval_v95/gate/C1/), whatever DEADLINE says."""
    st, v95, logs = tmp_path / "st", tmp_path / "v95", tmp_path / "logs"
    for d in (st, v95, logs):
        d.mkdir()
    (st / "R1_ended").write_text("")                                                     # open by chain_v95b's rule
    c1, t3 = v95 / "gate" / "C1", logs / "chain_v95_eval_t3.log"
    base = (f"V95B_ST={st}; C={tmp_path}; V95={v95}; L={logs}; CL={logs / 'job.log'}; LK={tmp_path / 'lk'}; "
            "V95B_END=; DL0=$(( $(date +%s) + 99999 )); SUN_GAP_START=2099-01-01T00:00:00+01:00; GPUS=0\n"
            "used() { echo 0; }\n")
    probe = lambda: sh(base + "gpu0_open && echo open || echo closed").stdout.strip()   # noqa: E731
    assert probe() == "open"
    t3.write_text("2026-12-21T03:39:41+01:00 C1: C1 is decided at the fourth v9.5 export or at "
                  "2026-12-24T18:00:00+01:00: 3 exported now\n")
    assert probe() == "open"                                                             # C1's plan not GO yet
    with open(t3, "a") as f:
        f.write('2026-12-21T04:10:00+01:00 C1 plan: {"candidate": "C1", "status": "GO", "why": "the fourth v9.5 '
                'export", "ingredients": ["a", "b", "c", "d"], "parent": null, "R": null, "decision_time": "x"}\n')
    assert probe() == "closed"                                                           # GO, no C1 record yet
    r = sh(base + "sleep() { :; }; usable3 0 && echo used || echo refused")
    assert r.stdout.strip() == "refused"
    r = sh(base + "sleep() { echo WAITED; exit 3; }; gpu_acquire probe; echo rc=$?")     # it waits, never takes GPU 0
    assert r.stdout.split() == ["WAITED"] and "GPU 0 is closed: the V95 gate's C1 plan is GO" in (logs / "job.log").read_text()
    c1.mkdir(parents=True)
    (c1 / "prelook.json").write_text(json.dumps({"status": "LOOK_AUTHORIZED", "plan": {"status": "GO"}}))
    assert probe() == "closed"                                                           # C1's look: until its final
    (c1 / "final.json").write_text(json.dumps({"status": "ADOPTED"}))
    assert probe() == "open"                                                             # decided
    (c1 / "final.json").write_text("{not json")
    assert probe() == "closed"                                                           # unreadable: fails closed
    (c1 / "final.json").unlink()
    (c1 / "prelook.json").write_text(json.dumps({"status": "NOT_ADOPTED", "plan": {"status": "GO"}}))
    assert probe() == "open"                                                             # decided at the prelook
    (c1 / "prelook.json").write_text("")
    assert probe() == "closed"
    (c1 / "prelook.json").unlink()
    t3.write_text('2026-12-24T18:00:05+01:00 C1 plan: {"candidate": "C1", "status": "ABANDONED", "why": "2 exported"}\n')
    assert probe() == "open"                                                             # no C1 to score
    assert sorted(p.relative_to(v95).as_posix() for p in v95.rglob("*")) == ["gate", "gate/C1"]   # only read


def test_job_dev_look_needs_dev_min_left_before_its_gpus_deadline(tmp_path):
    """Minor 1 of the re-check (its mutant m3 survived): the dev look asks for DEV_MIN_LEFT (default 14,400 s) before
    its GPU's deadline, not MIN_LEFT. With 2 h left it is not started: nothing runs, no logs/dev_access.log line."""
    logs, c, jm, ran = tmp_path / "logs", tmp_path / "ckpt", tmp_path / "judge", tmp_path / "ran"
    for d in (logs, tmp_path / "gate" / "X", c / "sft_x" / "export", jm):
        d.mkdir(parents=True)
    (c / "sft_x" / "export" / "config.json").write_text("{}")
    (jm / "config.json").write_text("{}")
    (tmp_path / "PINS.txt").write_text(f"JUDGE_SNAPSHOT={jm}\n")
    (tmp_path / "gate" / "X" / "prelook.json").write_text(json.dumps(
        {"status": "LOOK_AUTHORIZED", "X": "sft_x", "plan": {"k4_latest": "2099-01-01T00:00:00+01:00"}}))
    base = (f"L={logs}; GD={tmp_path / 'gate'}; CL={logs / 'job.log'}; C={c}; PINS={tmp_path / 'PINS.txt'}; "
            f"REPO={tmp_path / 'no_repo'}; LK={tmp_path / 'lk'}; V95={tmp_path / 'v95'}; V95B_ST={tmp_path / 'st'}; "
            "V95B_END=; SUN_GAP_START=2099-01-01T00:00:00+01:00; GPUS=0; DL0=$(( $(date +%s) + 7200 ))\n"
            f"eval_frozen() {{ :; }}; used() {{ echo 0; }}; gpu_run() {{ echo gpu_run >> {ran}; return 99; }}\n"
            "sleep() { echo WAITED; exit 3; }\n")
    assert sh("echo $DEV_MIN_LEFT $MIN_LEFT").stdout.split() == ["14400", "900"]
    r = sh(base + "dev_look; echo rc=$?")
    assert r.stdout.split() == ["rc=1"], (r.stdout, r.stderr)
    log = (logs / "job.log").read_text()
    assert "not started: no GPU of 0 has 14400s before its deadline" in log and "no dev look now" in log
    assert not (logs / "dev_access.log").exists() and not ran.exists()
    r = sh(base + "DEV_MIN_LEFT=3600; dev_look; echo rc=$?")                             # 2 h > 1 h: it would wait
    assert r.stdout.split() == ["WAITED"] and not (logs / "dev_access.log").exists() and not ran.exists()


def test_job_never_uses_gpus_3_to_6_after_the_release_and_skips_late_exports(tmp_path):
    """Mutation gaps found by V1: GPUs 3-6 after Wed 23 18:00, and runs exported after K3."""
    r = sh("reserved_ok() { return 0; }; sleep() { :; }; RELEASE_LATEST=2026-01-01T00:00:00+01:00\n"
           "usable3 3 && echo used || echo refused\n"
           "RELEASE_LATEST=2099-01-01T00:00:00+01:00; usable3 3 && echo used || echo refused")
    assert r.stdout.split() == ["refused", "used"]
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "export_a.log").write_text("2026-12-22T11:59:59+01:00 EXPORT-VERIFIED: x\n")
    (logs / "export_b.log").write_text("2026-12-22T12:00:01+01:00 EXPORT-VERIFIED: x\n")
    r = sh(f"L={logs}; CL={logs / 'job.log'}; wait_pins() {{ :; }}; training_runs() {{ echo a; echo b; }}\n"
           "export_ok() { return 0; }; predict_sets() { echo \"predict $1\"; }; judge() { echo \"judge $2\"; }\n"
           "past() { return 0; }; mode_runs")
    assert r.stdout.split() == ["predict", "a", "judge", "a"], (r.stdout, r.stderr)
    assert "b: exported after K3" in (logs / "job.log").read_text()


def test_job_never_writes_the_protected_trees():
    text = JOB_FILE.read_text()
    assert "MOE=$W/eval_moe" in text and 'case $MOE in /home/prachh/work/mmbu/eval_moe)' in text
    for line in text.splitlines():
        s = line.split("#")[0]
        assert not (">" in s and ("$V95/" in s and "exec {vfd}<" not in s)), line            # eval_v95 only read
        assert "$W/eval/" not in s and "$W/eval " not in s, line
    assert 'exec {vfd}<"$V95/locks/gpu0.lock"' in text                                    # read-only open of V95's lock
    assert "--gpu-mem \"$MOE_GPU_MEM\"" in text and "MOE_GPU_MEM=0.92" in text
    assert "dev_snapshot_eval.sh" in text and "dev_score" in text


def test_job_set_files_preds_complete_and_k3(tmp_path):
    pins = tmp_path / "PINS.txt"
    pins.write_text(f"M1_SET=counting_m1_v1\nM1_ITEMS={'0' * 64}  /x/counting_m1_v1/items_f2.jsonl\n")
    r = sh("PINS=" + str(pins) + "; set_files m1; set_files msv_id; set_files unseen_v92")
    lines = r.stdout.strip().splitlines()
    assert lines[0] == "/x/counting_m1_v1/items_f2.jsonl /x/counting_m1_v1/items_f2.jsonl - - official_counting_m1_v1 -"
    assert lines[1].endswith("official_v1cu_f official_v1cu_meta") and "official_unseen_v92_meta" in lines[2]
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "export_a.log").write_text("2026-12-22T11:59:59+01:00 EXPORT-VERIFIED: x\n")
    (logs / "export_b.log").write_text("2026-12-22T12:00:01+01:00 EXPORT-VERIFIED: x\n")
    r = sh(f"L={logs}; exported_by_k3 a && echo a; exported_by_k3 b && echo b; exported_by_k3 c && echo c")
    assert r.stdout.split() == ["a"]
    r = sh("past 2026-12-01T00:00:00+01:00 && echo past; past 2099-01-01T00:00:00+01:00 && echo future; "
           "past not-a-time && echo unreadable")
    assert r.stdout.split() == ["past", "unreadable"]


def test_job_dev_look_never_twice_and_only_when_authorized(tmp_path):
    logs = tmp_path / "logs"
    gd = tmp_path / "gate" / "X"
    logs.mkdir()
    gd.mkdir(parents=True)
    base = f"L={logs}; GD={tmp_path / 'gate'}; CL={logs / 'job.log'}; "
    r = sh(base + "dev_look; echo rc=$?")
    assert "rc=1" in r.stdout and "no authorized look" in (logs / "job.log").read_text()
    (gd / "prelook.json").write_text(json.dumps({"status": "LOOK_AUTHORIZED", "X": "sft_x",
                                                 "plan": {"k4_latest": "2026-12-01T00:00:00+01:00"}}))
    r = sh(base + "dev_look; echo rc=$?")
    assert "rc=0" in r.stdout and "after K4's latest" in (logs / "job.log").read_text()
    (logs / "dev_access.log").write_text("2026-12-22T13:00:00\ttools/moe/score_moe.sh\tMOE-DEV-LOOK-START cand=X run=sft_x\n")
    r = sh(base + "dev_look; echo rc=$?")
    assert "rc=1" in r.stdout and "did not finish" in (logs / "job.log").read_text()
    with open(logs / "dev_access.log", "a") as f:
        f.write("2026-12-22T13:30:00\ttools/moe/score_moe.sh\tMOE-DEV-LOOK-END cand=X run=sft_x rc=0\n")
    r = sh(base + "dev_look; echo rc=$?")
    assert "rc=0" in r.stdout and "taken already" in (logs / "job.log").read_text()


def test_job_reservation_rule_for_gpus_3_to_6(tmp_path):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "nvidia-smi").write_text("#!/bin/bash\n"
                                     "case \"$*\" in\n"
                                     "  *query-gpu=uuid*) echo GPU-$2 ;;\n"
                                     "  *query-gpu=memory.used*) echo ${FAKE_USED:-1500} ;;\n"
                                     "  *query-compute-apps*) for p in $FAKE_PIDS; do echo \"GPU-3, $p\"; done ;;\n"
                                     "esac\n")
    (bin_ / "nvidia-smi").chmod(0o755)
    res = tmp_path / "res.pid"
    pid = os.getpid()
    res.write_text(str(pid))
    env = {"PATH": f"{bin_}:{os.environ['PATH']}", "RES_PID_FILE": str(res),
           "MOE_LOCK": str(tmp_path / "MOE_TRAINING.lock")}                              # never the real lock
    ok = lambda **e: sh("reserved_ok 3 && echo ok || echo no", **env, **e).stdout.strip()
    assert ok(FAKE_PIDS=str(pid)) == "ok"
    assert ok(FAKE_PIDS=f"{pid} 12345") == "no"                                            # another process on it
    assert ok(FAKE_PIDS="") == "no"                                                       # our reservation is not on it
    assert ok(FAKE_PIDS=str(pid), FAKE_USED="70000") == "no"
    res.write_text("999999")                                                              # the reservation is not alive
    assert ok(FAKE_PIDS="999999") == "no"


def test_a_written_p_total_means_no_moe_and_no_dev_look(tmp_path, monkeypatch):
    """U2 (approved): X_P only with Q3 = active. A written Q3 = no at the prelook: NO_MOE, no look authorized."""
    w = _xu_world()
    heal = PINS["XP_HEAL_RUNS"].split()[0]
    w.put(heal, proxy_k=1060)
    now_t = [T("2026-12-22T13:00")]
    c1 = vrec("ADOPTED", "2026-12-21T10:00:00+01:00")
    _h, x7 = _world(monkeypatch, tmp_path, w, now_t, {g.RUN1: T("2026-12-21T09:00"), heal: T("2026-12-22T09:00")},
                    answers=Q("yes", a3="no"), v95={"C1": c1, "M1": {"m1_set": "m1set", "valid": True}},
                    pins_extra={"XP_KEEP_SET": f"{'0' * 64}  /k"}, recs_ms1={"status": "PASSED", "pins": {}})
    x7["package"]["census"].update(total=g.EXPECTED["XP"]["total"], active=g.EXPECTED["XP"]["active"])
    _package(tmp_path, heal)
    assert _decide("prelook") == 10
    pre = json.loads((tmp_path / "gate" / "X" / "prelook.json").read_text())
    assert pre["status"] == "NO_MOE" and "Q3 = no" in pre["why"] and "bars" not in pre
    assert _decide("final") == 2                                                          # no look was authorized


def test_a_written_p_total_between_the_phases_drops_xp_unread(tmp_path, monkeypatch):
    w = _xu_world()
    heal = PINS["XP_HEAL_RUNS"].split()[0]
    w.put(heal, proxy_k=1060)
    now_t = [T("2026-12-22T13:00")]
    c1 = vrec("ADOPTED", "2026-12-21T10:00:00+01:00")
    holder, x7 = _world(monkeypatch, tmp_path, w, now_t, {g.RUN1: T("2026-12-21T09:00"), heal: T("2026-12-22T09:00")},
                        answers=Q("yes", "no", "yes"), v95={"C1": c1, "M1": {"m1_set": "m1set", "valid": True}},
                        pins_extra={"XP_KEEP_SET": f"{'0' * 64}  /k"}, recs_ms1={"status": "PASSED", "pins": {}})
    x7["package"]["census"].update(total=g.EXPECTED["XP"]["total"], active=g.EXPECTED["XP"]["active"])
    _package(tmp_path, heal)
    assert _decide("prelook") == 0
    pre = json.loads((tmp_path / "gate" / "X" / "prelook.json").read_text())
    assert pre["variant"] == "XP" and pre["plan"]["basis"] == "active" and pre["plan"]["designation"] == "CANDIDATE"
    _look(tmp_path, heal, T("2026-12-22T13:10"))
    holder["ans"] = {**holder["ans"], "answers": Q("yes", "no", "no")}                     # P = total arrives in writing
    monkeypatch.setattr(v, "dev_numbers", lambda p: (_ for _ in ()).throw(AssertionError("the look was read")))
    now_t[0] = T("2026-12-22T14:00")
    assert _decide("final") == 10
    fin = json.loads((tmp_path / "gate" / "X" / "final.json").read_text())
    assert fin["status"] == "DROPPED" and "dev" not in fin and "bars" not in fin


MS1_CHECKS = ("static", "transformers_load", "vllm_load_and_replies_parse", "moe_kernel_logged", "swift_smoke_finite_loss")


@pytest.mark.parametrize("key", MS1_CHECKS)
def test_ms1_report_without_a_required_check_refuses(key):
    rep = ms1_report()
    rep["checks"] = {k: x for k, x in rep["checks"].items() if k != key}
    fail, bad = g.ms1_report_problems(rep)
    assert bad and key in bad[0]


def test_k2_launch_exactly_at_k2_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "LOGS", tmp_path)
    monkeypatch.setattr(g, "GATE_DIR", tmp_path / "gate")
    pins = {"XP_KEEP_SET": f"{'0' * 64}  /k", "XP_HEAL_RUNS": g.NAME_DEFAULTS["XP_HEAL_RUNS"]}
    heal = pins["XP_HEAL_RUNS"].split()[0]
    (tmp_path / "chain_moe_heal42.log").write_text(f"2026-12-21T12:00:00+01:00 heal42: launching {heal} on GPUs 3,4,5,6\n")
    (tmp_path / f"sft_{heal}.log").write_text("run sh: `x`\n")
    assert g.k2_status(pins, {}, T("2026-12-21T12:05"))["met"] is True


def test_job_yields_gpus_3_to_6_to_a_queued_or_running_moe_stage(tmp_path):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "nvidia-smi").write_text("#!/bin/bash\n"
                                     "case \"$*\" in\n"
                                     "  *query-gpu=uuid*) echo GPU-$2 ;;\n"
                                     "  *query-gpu=memory.used*) echo 1500 ;;\n"
                                     "  *query-compute-apps*) echo \"GPU-3, $FAKE_PIDS\" ;;\n"
                                     "esac\n")
    (bin_ / "nvidia-smi").chmod(0o755)
    res = tmp_path / "res.pid"
    res.write_text(str(os.getpid()))
    lock = tmp_path / "MOE_TRAINING.lock"
    env = {"PATH": f"{bin_}:{os.environ['PATH']}", "RES_PID_FILE": str(res), "MOE_LOCK": str(lock),
           "FAKE_PIDS": str(os.getpid())}
    assert sh("reserved_ok 3 && echo ok || echo no", **env).stdout.strip() == "ok"
    held = sh(f'exec 8>>"{lock}"; flock -n 8; reserved_ok 3 && echo ok || echo no', **env)
    assert held.stdout.strip() == "no"                                                    # a chain holds the lock


def test_job_soup_keeps_the_disk_floor(tmp_path):
    """V3's finding: a soup (about 70 GB for X_U) is refused unless /home keeps >= 300 GB (+20) after it."""
    c, logs, bin_ = tmp_path / "ckpt", tmp_path / "logs", tmp_path / "bin"
    for d in (logs, bin_):
        d.mkdir()
    for r in ("a", "b"):
        (c / r / "export").mkdir(parents=True)
        (c / r / "export" / "config.json").write_text("{}")
        (c / r / "export" / "model.safetensors").write_bytes(b"\0" * 4096)
        (logs / f"export_{r}.log").write_text("2026-12-22T10:00:00+01:00 EXPORT-VERIFIED: x\n")
    (bin_ / "df").write_text("#!/bin/bash\nprintf '       Avail\\n%s\\n' \"$FAKE_DF_B1\"\n")
    (bin_ / "df").chmod(0o755)
    base = f"C={c}; L={logs}; CL={logs / 'job.log'}; code_ok() {{ return 0; }}; "
    env = {"PATH": f"{bin_}:{os.environ['PATH']}"}
    r = sh(base + "soup_build s a b; echo rc=$?", FAKE_DF_B1="319999999999", **env)
    assert "rc=1" in r.stdout and "must keep >= 300 GB" in (logs / "job.log").read_text()
    assert not (c / "s").exists()
