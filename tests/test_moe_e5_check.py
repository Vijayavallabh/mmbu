"""Tests of tools/moe/e5_check.py (E5 of docs/overhaul_addendum_bases_2026-12-20.md, checked mechanically). Synthetic
inputs only (temporary records, fake process lists, fixed times); the one real read is the approved addendum through
git (the rule text the record quotes)."""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
from fractions import Fraction as F
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("e5_check_under_test", REPO / "tools" / "moe" / "e5_check.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


e = _load()
T5, C = F(3939, 10000), F(7723, 10000)
AT = dt.datetime(2026, 12, 21, 8, 30, tzinfo=e.CET)


# --- (a) the screen ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("gain,d,n", [(F(0), 1.98, 1.88), (F(5, 1000), 1.33, 1.26), (F(10, 1000), 0.67, 0.64),
                                      (F(15, 1000), 0.00, 0.00)])
def test_screen_thresholds_are_section_3_3s_table(gain, d, n):
    sc = e.screen({"d": F(0), "n": F(0)}, T5, T5 + gain, C)
    assert round(sc["arms"]["d"]["threshold_points"], 2) == d
    assert round(sc["arms"]["n"]["threshold_points"], 2) == n


def test_screen_boundary_is_exact():
    TR = T5 + F(5, 1000)
    be = {a: min(e.break_even(T5, TR, C, tb) for tb in e.TB9[a]) for a in ("d", "n")}
    assert e.screen(be, T5, TR, C)["passed"]                                   # exactly at the break-even: passes
    assert not e.screen({"d": be["d"] + F(1, 10**9), "n": be["n"]}, T5, TR, C)["passed"]
    assert not e.screen({"d": be["d"], "n": be["n"] + F(1, 10**9)}, T5, TR, C)["passed"]
    assert not e.screen({"d": F(0)}, T5, TR, C)["passed"]                      # both arms are required


def _agg(path: Path, T: float, Cv: float = 0.7723) -> Path:
    path.write_text(json.dumps({"pass1": {"accuracy_strict": T}, "pass2": {"judge": {"field_credit_strict": Cv}}}))
    return path


BEFORE = "2026-12-21T07:00:00+01:00"                 # a record written before E5's 08:30


def _probe(path: Path, d: F, n: F, complete=True, at=BEFORE) -> Path:
    si = {a: {"n": 3553, "dTb_exact": f"{v.numerator}/{v.denominator}"} for a, v in (("d", d), ("n", n))}
    path.write_text(json.dumps({"complete": complete, "screen_input": si, "written_at": at}))
    return path


def _g1(gate: Path, phase: str, status: str, agg: Path | None = None, sha: str | None = None, at=BEFORE):
    d = gate / "G1"
    d.mkdir(parents=True, exist_ok=True)
    rec = {"status": status, "written_at": at}
    if agg is not None:
        rec["dev"] = {e.G1_SOUP: {"file": str(agg), "sha256": sha or e.sha256_file(agg)}}
    (d / f"{phase}.json").write_text(json.dumps(rec))


def test_comparator(tmp_path):
    gate = tmp_path / "gate"
    assert e.comparator(gate)["R"] is None                                    # G1 not decided
    _g1(gate, "prelook", "LOOK_AUTHORIZED")
    assert e.comparator(gate)["R"] is None                                    # look authorized, final not written
    _g1(gate, "prelook", "NOT_ADOPTED")
    assert e.comparator(gate)["R"] == e.RC5_T2
    agg = _agg(tmp_path / "g1.json", 0.4039)
    _g1(gate, "final", "ADOPTED", agg)
    r = e.comparator(gate)
    assert r["R"] == e.G1_SOUP and r["T_R"] == F(4039, 10000)
    _g1(gate, "final", "ADOPTED", agg, sha="0" * 64)
    with pytest.raises(e.Refused):
        e.comparator(gate)
    _g1(gate, "final", "NOT_ADOPTED")
    assert e.comparator(gate)["R"] == e.RC5_T2


def test_records_written_after_0830_do_not_count(tmp_path):
    gate = tmp_path / "gate"
    rc5 = _agg(tmp_path / "rc5.json", 0.3939)
    probe = _probe(tmp_path / "probe.json", F(19, 1000), F(18, 1000))
    _g1(gate, "prelook", "ABANDONED")
    assert e.cond_a(probe, gate, rc5, None)["passed"] is True
    _probe(probe, F(19, 1000), F(18, 1000), at="2026-12-21T08:30:01+01:00")             # the probe recorded too late
    a = e.cond_a(probe, gate, rc5, None)
    assert a["passed"] is False and "08:30" in a["why"]
    _probe(probe, F(19, 1000), F(18, 1000), at="x")
    assert e.cond_a(probe, gate, rc5, None)["passed"] is False
    _probe(probe, F(19, 1000), F(18, 1000))
    _g1(gate, "prelook", "ABANDONED", at="2026-12-21T08:31:00+01:00")                   # G1 decided after 08:30
    a = e.cond_a(probe, gate, rc5, None)
    assert a["passed"] is False and a["comparator"]["R"] is None
    _g1(gate, "prelook", "LOOK_AUTHORIZED")                                              # look before, final after
    _g1(gate, "final", "ADOPTED", _agg(tmp_path / "g1.json", 0.3939), at="2026-12-21T08:45:00+01:00")
    assert e.comparator(gate)["R"] is None
    assert e.comparator(gate, as_of=dt.datetime(2026, 12, 21, 9, 0, tzinfo=e.CET))["R"] == e.G1_SOUP
    assert e.AS_OF == AT and e.NOT_AFTER == dt.datetime(2026, 12, 21, 9, 0, tzinfo=e.CET)


def test_cond_a(tmp_path):
    gate = tmp_path / "gate"
    rc5 = _agg(tmp_path / "rc5.json", 0.3939)
    probe = _probe(tmp_path / "probe.json", F(19, 1000), F(18, 1000))
    a = e.cond_a(probe, gate, rc5, None)
    assert a["passed"] is False and "not decided" in a["why"]
    _g1(gate, "prelook", "ABANDONED")
    a = e.cond_a(probe, gate, rc5, None)
    assert a["passed"] is True and a["comparator"]["R"] == e.RC5_T2               # +1.9 / +1.8 under rc5's +1.98 / +1.88
    _probe(probe, F(20, 1000), F(18, 1000))
    assert e.cond_a(probe, gate, rc5, None)["passed"] is False                    # arm d over +1.98
    _g1(gate, "final", "ADOPTED", _agg(tmp_path / "g1.json", 0.4089))             # G1 at rc5 + 1.5 T: threshold 0
    _probe(probe, F(0), F(0))
    assert e.cond_a(probe, gate, rc5, None)["passed"] is True
    _probe(probe, F(0), F(1, 10**6))
    assert e.cond_a(probe, gate, rc5, None)["passed"] is False
    _probe(probe, F(0), F(0), complete=False)
    assert e.cond_a(probe, gate, rc5, None)["passed"] is False
    with pytest.raises(e.Refused):
        e.cond_a(_probe(probe, F(0), F(0)), gate, rc5, "0" * 64)                 # rc5's aggregate must be the pinned one


# --- (b) run 1's proxy T ---------------------------------------------------------------------------------------------------
def _b4(path: Path, **kw) -> Path:
    kw.setdefault("written_at", BEFORE)
    kw.setdefault("truncated_all_pass1", 0)
    path.write_text(json.dumps(kw))
    return path


@pytest.mark.parametrize("rec,ok", [
    ({"run": "sft_t3_q36moe_v94_nr", "T": 0.093, "rows": 1930, "truncated": 0}, True),
    ({"T_exact": "93/1000", "n": 1930, "truncated": 0}, True),
    ({"T_exact": "179/1930", "rows": 1930, "truncated": 0}, False),           # 0.09275 < 0.093 < 180/1930
    ({"T_exact": "180/1930", "rows": 1930, "truncated": 0, "condition_b": True}, True),
    ({"result": {"T": 0.1, "rows": 1930, "truncated": 0}}, True),
    ({"T": 0.0929, "rows": 1930, "truncated": 0}, False),
    ({"T": 0.2, "rows": 1930, "truncated": 1}, False),
    ({"T": 0.2, "rows": 1930, "truncated": 0, "truncated_all_pass1": 1}, False),   # every Pass-1 reply counts
    ({"T": 0.2, "rows": 1930, "truncated": 0, "truncated_all_pass1": None}, False),
    ({"T": 0.2, "rows": 2053, "truncated": 0}, False),
    ({"T": 0.2, "truncated": 0}, False),
    ({"T": 0.2, "rows": 1930}, False),
    ({"T": 0.2, "T_exact": "1/20", "rows": 1930, "truncated": 0}, False),     # the exact value has priority
    ({"T": 0.093, "T_exact": "9299/100000", "rows": 1930, "truncated": 0}, False),   # a rounded T cannot pass it
    ({"T": "n/a", "rows": 1930, "truncated": 0}, False),
    ({"run": "other", "T": 0.2, "rows": 1930, "truncated": 0}, False),
    ({"T": 0.2, "rows": 1930, "truncated": 0, "condition_b": False}, False),  # the record disagrees: stop and ask
    ({"T": 0.05, "rows": 1930, "truncated": 0, "condition_b": True}, False),
    ({"T": 0.2, "rows": 1930, "truncated": 0, "written_at": "2026-12-21T08:30:01+01:00"}, False),   # after 08:30
    ({"T": 0.2, "rows": 1930, "truncated": 0, "written_at": "2026-12-21T08:30:00+01:00"}, True),
    ({"T": 0.2, "rows": 1930, "truncated": 0, "written_at": None}, False),
    ({"T": 0.2, "rows": 1930, "truncated": 0, "written_at": "2026-12-21T08:00:00"}, False),        # no zone
])
def test_cond_b(tmp_path, rec, ok):
    b = e.cond_b(_b4(tmp_path / "b4.json", **rec))
    assert b["passed"] is ok, b
    assert "T" not in b and "T_exact" not in b                                    # T is never recorded here (E2)
    for t in (rec.get("T"), rec.get("T_exact"), (rec.get("result") or {}).get("T")):
        if isinstance(t, (int, float)) or (isinstance(t, str) and t.replace("/", "").isdigit()):
            assert str(t) not in b["why"], b["why"]                               # nor shown


def test_cond_b_check_mode_does_not_read_T(tmp_path):
    f = tmp_path / "b4.json"
    f.write_text("not json at all")
    assert e.cond_b(f, read=False)["passed"] is None
    assert e.cond_b(tmp_path / "missing.json", read=False)["passed"] is False


# --- (c), (d) ------------------------------------------------------------------------------------------------------------
def P(pid, *argv, cvd=None):
    return {"pid": pid, "argv": list(argv), "cuda_visible_devices": cvd}


PROCS = [
    P(10, "python", "/x/swift/cli/sft.py", "--model", "Qwen/Qwen3.6-35B-A3B", "--freeze_parameters_regex", r"\.mlp\.experts\."),
    P(11, "python", "-m", "eval.harness_replica.run_official", "--model", "/hub/models--Qwen--Qwen3.6-35B-A3B/x"),
    P(12, "bash", "/home/prachh/work/mmbu/scratch/coordinator/moe/chain_moe1/chain_moe1.sh"),
    P(13, "bash", "/home/prachh/work/mmbu/scratch/coordinator/moe/jobs/probe_t2.sh", "run"),
    P(14, "python", "/x/swift/cli/sft.py", "--model", "Qwen/Qwen3.5-9B", "--freeze_parameters_ratio", "1"),
    P(15, "bash", "train/sft.sh", "Qwen/Qwen3.6-35B-A3B", "1,2,7", "/d", "r"),
]


def test_classify():
    f = e.classify(PROCS, exclude=set())
    assert [p["pid"] for p in f["training"]] == [10, 15]
    assert [p["pid"] for p in f["chains"]] == [12]
    f = e.classify(PROCS, exclude={10, 12, 15})
    assert not f["training"] and not f["chains"]


def test_cond_c():
    none = {"training": [], "chains": []}
    assert e.cond_c(none, 710)["passed"] is True
    assert e.cond_c(none, 709)["passed"] is False
    assert e.cond_c(e.classify(PROCS, set()), 900)["passed"] is False
    assert e.cond_c(none, 900, True)["passed"] is False                          # the MoE training lock is held
    assert e.cond_c(none, 900, None)["passed"] is False                          # unreadable: fails closed


def test_lock_held(tmp_path):
    import fcntl
    f = tmp_path / "MOE_TRAINING.lock"
    assert e.lock_held(f) is False                                               # absent
    f.write_text("")
    assert e.lock_held(f) is False
    with open(f, "a") as h:
        fcntl.flock(h, fcntl.LOCK_EX)
        assert e.lock_held(f) is True
    assert e.lock_held(f) is False


def test_decide_with_the_lock_held(tmp_path):
    import fcntl
    w = _world(tmp_path)
    w["lock_file"].write_text("")
    with open(w["lock_file"], "a") as h:
        fcntl.flock(h, fcntl.LOCK_EX)
        rec, rc = e.decide(AT, tmp_path / "d.json", **w)
    assert rc == 10 and rec["conditions"]["c"]["moe_lock_held"] is True


def test_claims_and_cond_d(tmp_path):
    none = {"training": [], "chains": []}
    assert e.cond_d(none, e.claims(tmp_path / "absent"))["passed"] is True
    d = tmp_path / "claims"
    d.mkdir()
    (d / "route.json").write_text(json.dumps({"gpus": [3, 4, 5, 6]}))
    assert e.cond_d(none, e.claims(d))["passed"] is True
    (d / "old.json").write_text(json.dumps({"gpus": [1, 2, 7], "active": False}))
    assert e.cond_d(none, e.claims(d))["passed"] is True
    (d / "heal.json").write_text(json.dumps({"gpus": "1,2,7"}))
    assert e.cond_d(none, e.claims(d))["passed"] is False
    (d / "heal.json").unlink()
    (d / "bad.json").write_text("{")
    assert e.cond_d(none, e.claims(d))["passed"] is False                        # unreadable claims count (fail closed)
    (d / "bad.json").unlink()
    moe = {"training": [P(20, "torchrun", "q36moe", cvd="0,1")], "chains": []}
    assert e.cond_d(moe, e.claims(d))["passed"] is False
    moe = {"training": [P(21, "bash", "train/sft.sh", "Qwen/Qwen3.6-35B-A3B", "3,4,5,6")], "chains": []}
    assert e.cond_d(moe, e.claims(d))["passed"] is True


# --- the decision -----------------------------------------------------------------------------------------------------------
def _world(tmp_path, *, d=F(1, 100), n=F(1, 100), T=0.1, trunc=0, claim=None):
    gate = tmp_path / "gate"
    _g1(gate, "prelook", "NOT_ADOPTED")
    cl = tmp_path / "claims"
    cl.mkdir(exist_ok=True)
    if claim:
        (cl / "c.json").write_text(json.dumps({"gpus": claim}))
    return dict(probe_path=_probe(tmp_path / "probe.json", d, n), gate_dir=gate,
                rc5_agg=_agg(tmp_path / "rc5.json", 0.3939), rc5_sha=None,
                b4_path=_b4(tmp_path / "b4.json", T=T, rows=1930, truncated=trunc), procs=[], gib=800,
                claims_dir=cl, exclude=set(), lock_file=tmp_path / "MOE_TRAINING.lock")


def test_decide_go_and_once(tmp_path):
    out = tmp_path / "e5" / "decision.json"
    rec, rc = e.decide(AT, out, **_world(tmp_path, T=0.1234))
    assert rc == 0 and rec["status"] == "GO" and out.is_file()
    js = json.loads(out.read_text())
    assert js["status"] == "GO" and "| E5 |" in js["rules"]["text"] and js["conditions"]["b"]["sha256"]
    assert js["conditions"]["b"]["passed"] is True and "T" not in js["conditions"]["b"]
    txt = (tmp_path / "e5" / "decision.txt").read_text()
    assert txt.startswith("E5 GO") and "(b) PASS: holds" in txt
    assert "0.1234" not in out.read_text() and "0.1234" not in txt and "0.123" not in txt   # T never shown (E2)
    (tmp_path / "w2").mkdir()
    with pytest.raises(e.Refused):
        e.decide(AT, out, **_world(tmp_path / "w2"))


@pytest.mark.parametrize("kw,failing", [({"d": F(3, 100)}, "a"), ({"T": 0.05}, "b"), ({"trunc": 2}, "b"),
                                        ({"claim": [1]}, "d")])
def test_decide_no_go(tmp_path, kw, failing):
    rec, rc = e.decide(AT, tmp_path / "decision.json", **_world(tmp_path, **kw))
    assert rc == 10 and rec["status"] == "NO-GO" and rec["conditions"][failing]["passed"] is False


def test_decide_disk_and_jobs(tmp_path):
    w = _world(tmp_path)
    w["gib"] = 700
    rec, rc = e.decide(AT, tmp_path / "a.json", **w)
    assert rc == 10 and rec["conditions"]["c"]["passed"] is False
    (tmp_path / "x").mkdir()
    w = _world(tmp_path / "x")
    w["procs"] = PROCS
    rec, rc = e.decide(AT, tmp_path / "b.json", **w)
    assert rc == 10 and rec["conditions"]["c"]["passed"] is False and rec["conditions"]["d"]["passed"] is False


def test_decide_window(tmp_path):
    with pytest.raises(e.Refused):
        e.decide(dt.datetime(2026, 12, 21, 7, 59, tzinfo=e.CET), tmp_path / "early.json", **_world(tmp_path))
    assert not (tmp_path / "early.json").exists()
    rec, rc = e.decide(dt.datetime(2026, 12, 21, 9, 0, tzinfo=e.CET), tmp_path / "at9.json", **_world(tmp_path))
    assert rc == 0 and rec["status"] == "GO" and rec["late"] is False                   # 09:00 is the last minute
    for t in ((9, 0, 1), (12, 1, 0)):
        rec, rc = e.decide(dt.datetime(2026, 12, 21, *t, tzinfo=e.CET), tmp_path / f"late{t}.json", **_world(tmp_path))
        assert rc == 10 and rec["status"] == "NO-GO" and rec["late"] is True


def test_rules_text_quotes_the_approved_addendum():
    t = e.rules_text()
    assert t.startswith("| E5 |") and "Screen for a fine-tune (fixed now)" in t and "+1.98" in t
