"""Track-2 candidate X's gate (docs/overhaul_addendum_bases_2026-12-20.md section 3.4 with E9; order G1 -> G5 or X -> V).

Part of the Track-2 pre-registration of E2 (the probe screen, E5's conditions, X's bars with E9 and an S2 margin of
0.010), approved by the user on 2026-12-20 at 09:35 CET ("approve all the decisions in the addendum"); written before any
new-base statistic existed. CPU only: it never runs a model and never takes a dev look; it reads stored predictions and
judge verdicts of our own sets, the existing aggregates of R's dev look, and, in its final phase, the aggregates of the
ONE dev look that X's chain (tools/moe/x_t2_chain.py) took because this gate's prelook authorized it.

X: one run, sft_t2_q36moe_v94_nr: Qwen/Qwen3.6-35B-A3B fine-tuned with run 1's recipe (routed experts frozen) on v9.4,
its own seed, GPUs 1, 2 and 7, packaged untrimmed with enable_thinking false. It exists only if E5 was GO
(eval_moe/e5/decision.json); it takes G5's slot, so G5 is not built.
R: the model adopted at the G1 decision (the V95 gate's G1 record): G1 (soup_t2_9b_g1) if ADOPTED, else rc5
(sft_t2_9b_v94_mlp).

  prelook  (our own sets, before any dev look; exit 0 LOOK_AUTHORIZED, 10 NOT_ADOPTED)
    B1  MSV-ID Pass 1 and Pass 2 each >= R - 1.0 point (paired point estimates; v95_gate.b1)
    B2  MSV-new (ext5 + ext6) Pass 1 >= R - 2.0 (v95_gate.b2)
        B1 and B2 also against rc5 when R is G1 ("B1, B2 and B5 against R and against rc5, as plan section 5")
    B5  MSV-ID parse P1 >= 0.997 and P2 = 1.000; zero truncated replies; zero grader-directed outputs in X's MSV-ID,
        MSV-new and proxy predictions (v95_gate.b5; B5 bounds X alone, so it is the same against R and rc5)
    PX  new for X: proxy Pass-1 T >= R's - 1.0 point (point estimate of the paired difference on the 1,930 unseen_v92
        rows unseen by v9.4, X's data); B3 is reported only (Track 2)
    LOOK_AUTHORIZED authorizes X's ONE dev look, which also scores (E9) the stock Qwen/Qwen3.5-9B and the stock
    Qwen/Qwen3.6-35B-A3B on dev cf3445eb in both arms E4 requires (d: default thinking; n: non-thinking), aggregates
    only, logged in logs/dev_access.log.
  final    (after the look; exit 0 ADOPTED, 10 NOT_ADOPTED)
    B6(c)  malformed Pass-1 replies <= R's + max(5, 2 sqrt(4.4 R's)) (v95_gate.b6c_ok; also against rc5 when R is G1)
    S2     in every required arm a: S2_X(a) - S2_R(a) >= 0.010, S2 = (0.8 T + 0.2 C)(T - T_base); T and C of X from its
           dev look and of R from R's existing aggregate; T_base(a) from E9: the stock Qwen3.6 in arm a for X, the
           stock 9B in arm a for R. A value exactly at the margin passes.
  Exit 2: REFUSED (inputs or order that do not hold; nothing decided; <gate dir>/refused_<phase>_<time>.json says why).

READINGS (written before any X statistic existed)
  1. Bars and arithmetic are the V95 gate's functions (tools/v95/v95_gate.py, imported read-only): exact fractions,
     point estimates with the paired bootstrap CI reported, Ruling 3's MSV-ID exclusions, the judge-null standing rule.
  2. Order: X is decided after G1's decision and before V's; a G5 record other than NOT_BUILT / ABANDONED refuses
     ("G5 or X"); any V record refuses (X precedes V). V is not built if X is adopted (section 3.4): the V95 gate does
     not know X, so on an ADOPTED X the coordinator stops the V95 eval job's v mode before V is built.
  3. The look: exactly one START and one END line of X's look in logs/dev_access.log (caller LOOK_CALLER), in order,
     after this prelook; START names X's run, this prelook's sha256 and the eval/ tree that scored (it must be
     EVAL_TREE, the tree of every R aggregate); END names rc=0 and the sha256 of every aggregate of the look; each
     aggregate was written between them (60 s tolerance), is of cf3445eb (option_s_gate.DEV_SNAPSHOT), carries the
     current field-judge version and C source, has no unjudged Pass-1 item and n_items 3,107, and names the model the
     chain scored (X: ckpt/<X>/export; E9: the stock snapshot (arm d) or the probe's non-thinking folder (arm n)).
  4. R's aggregate: rc5's is the V95 pin R_T2_DEV_AGG (sha256 fixed here); G1's is the one its ADOPTED record pins.
  5. Each phase is written once; a refusal decides nothing.

  cd /home/prachh/v/mmbu-moe && env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \\
      uv run --no-sync python tools/moe/x_t2_gate.py <pending|prelook|final|status> ...
Tests: tests/test_moe_x_t2.py (synthetic inputs).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
W = Path("/home/prachh/work/mmbu")
EVAL_MOE = W / "eval_moe"
XROOT = EVAL_MOE / "x_t2"                         # X's predictions: <XROOT>/<run>/official_<set>{,_meta}/preds.jsonl
JUDGE_DIR = XROOT / "judge"                       # X's judged pairs: S_<time>_<tag>/{pending,verdicts}.jsonl
GATE_DIR = EVAL_MOE / "gate_x_t2"
E5_RECORD = EVAL_MOE / "e5" / "decision.json"
V95_GATE_DIR = W / "eval_v95" / "gate"
CKPT = W / "ckpt"
LOGS = W / "logs"
DEV_SCORES = LOGS / "dev_scores"
DEV_ACCESS_LOG = LOGS / "dev_access.log"
CET = dt.timezone(dt.timedelta(hours=1))

X_RUN = "sft_t2_q36moe_v94_nr"
RC5 = "sft_t2_9b_v94_mlp"
G1 = "soup_t2_9b_g1"
DEV_TAG = "@cf3445ebef35"
DEV_N = 3107
EVAL_TREE = "104662d780e684562f71444668b191c5e8f4dc17"      # V95 pin: eval/ of every R dev aggregate
RC5_AGG = DEV_SCORES / f"{RC5}{DEV_TAG}.json"
RC5_AGG_SHA256 = "dbc33da371ca8cda0797764eebccb1c439bfe6bc31c81b9724d1107f5db8e233"    # V95 pin R_T2_DEV_AGG
PROXY_IDS_PINS = {"PROXY_IDS1_SHA256": "50425161fc3dad7a856dc0c5d0eb9b4062bf93989a4cfe88eb4d8e32ddd2d019",
                  "PROXY_IDS2_SHA256": "aa9a3df15b226de96ee1700e485d4eb6697c3705afb6bd8b0c18d14eaf122f3f"}   # V95 pins
V94_DATA_SHA256 = "1245c3289643ff86b997c00487ad2d6b1559194afbc6139433d69a709840b2cd"
LOOK_CALLER = "tools/moe/x_t2_chain.py:chain_x_t2.sh"
APPROVAL = '2026-12-20 09:35 CET: "approve all the decisions in the addendum" (E2, E4 both readings, E5, E9)'

POINT = Fraction(1, 100)
BAR_PX = -POINT                                    # proxy T >= R's - 1.0 point
S2_MARGIN = Fraction(1, 100)                       # S2_X - S2_R >= 0.010 in every required arm
REQUIRED_ARMS = ("d", "n")                         # E4 as approved
SEED_PX = 9                                        # Random(9): the PX bootstrap (V95 uses 0-8)
SETS = ("msv_id", "new_v9_ext5", "new_v9_ext6", "unseen_v92")


class Refused(Exception):
    """Inputs or order that do not hold: exit 2, nothing decided."""


# --- small helpers -------------------------------------------------------------------------------------------------
def now() -> dt.datetime:
    return dt.datetime.now(CET)


def iso(t: dt.datetime) -> str:
    return t.astimezone(CET).isoformat(timespec="seconds")


def parse_time(s: str) -> dt.datetime:
    t = dt.datetime.fromisoformat(s)
    return t.replace(tzinfo=CET) if t.tzinfo is None else t.astimezone(CET)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_json(p: Path, what: str) -> dict:
    if not Path(p).is_file():
        raise Refused(f"{what}: {p} is missing")
    try:
        d = json.loads(Path(p).read_text())
    except (OSError, ValueError) as e:
        raise Refused(f"{what}: {p} is not readable JSON ({e})") from None
    if not isinstance(d, dict):
        raise Refused(f"{what}: {p} is not a JSON object")
    return d


def _load(name: str, f: Path):
    spec = importlib.util.spec_from_file_location(name, f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_M: dict = {}


def v95():
    if "v95" not in _M:
        _M["v95"] = _load("v95_gate_for_x_t2", REPO / "tools" / "v95" / "v95_gate.py")
    return _M["v95"]


def probe():
    if "probe" not in _M:
        _M["probe"] = _load("probe_t2_for_x_t2", HERE / "probe_t2.py")
    return _M["probe"]


def e9_runs() -> dict:
    """E9's four stock dev scorings: (model, arm) -> (run name, the model folder the chain scores)."""
    P = probe()
    return {(m, a): (f"e9_{P.run_name(m, a)}", str(P.model_dir(m, a))) for m in ("q36", "q9") for a in REQUIRED_ARMS}


def dec(x) -> Fraction:
    from decimal import Decimal
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise Refused(f"not a number: {x!r}")
    return Fraction(Decimal(repr(x))) if isinstance(x, float) else Fraction(x)


# --- order and R ----------------------------------------------------------------------------------------------------
def v95_status(cand: str, gate_dir: Path = V95_GATE_DIR) -> tuple[str | None, Path | None]:
    for ph in ("final", "prelook"):
        f = gate_dir / cand / f"{ph}.json"
        if f.is_file():
            return load_json(f, f"{cand}'s {ph} record").get("status"), f
    return None, None


def order_and_R(gate_dir: Path = V95_GATE_DIR, e5: Path = E5_RECORD) -> dict:
    """E5 GO, G1 decided (R), G5 not built or abandoned, V not yet decided (READING 2)."""
    rec = load_json(e5, "E5's decision record")
    if rec.get("status") != "GO":
        raise Refused(f"E5 is {rec.get('status')!r}: X runs only on GO (G5 keeps the slot)")
    st, f = v95_status("G1", gate_dir)
    if st == "ADOPTED" and f.name == "final.json":
        fr = load_json(f, "G1's final record")
        pin = ((fr.get("dev") or {}).get(G1) or {})
        if not pin.get("file") or not pin.get("sha256"):
            raise Refused(f"{f}: the adopted record pins no dev aggregate of {G1}")
        R = {"R": G1, "aggregate": pin["file"], "aggregate_sha256": pin["sha256"]}
    elif st in ("NOT_ADOPTED", "ABANDONED"):
        R = {"R": RC5, "aggregate": str(RC5_AGG), "aggregate_sha256": RC5_AGG_SHA256}
    else:
        raise Refused(f"G1 is not decided ({st or 'no record'}): X is decided after G1")
    g5, _ = v95_status("G5", gate_dir)
    if g5 not in (None, "NOT_BUILT", "ABANDONED"):
        raise Refused(f"G5 is {g5}: G5 or X, never both")
    v, _ = v95_status("V", gate_dir)
    if v is not None:
        raise Refused(f"V has a record ({v}) before X: X precedes V")
    return {**R, "G1_status": st, "G1_record": str(f), "G1_record_sha256": sha256_file(f),
            "G5_status": g5, "e5": {"file": str(e5), "sha256": sha256_file(e5), "status": "GO"}}


# --- our own sets -----------------------------------------------------------------------------------------------------
def x_pairs() -> list[tuple[Path, Path]]:
    out = []
    for d in sorted(JUDGE_DIR.glob("S_*")):
        if d.is_dir() and (d / "pending.jsonl").is_file() and (d / "verdicts.jsonl").is_file():
            out.append((d / "pending.jsonl", d / "verdicts.jsonl"))
    return out


def x_cache(tries: int = 4, wait_s: float = 30.0):
    """Every judged pair (v95_gate.global_pairs, then X's); a pair file being written right now is retried."""
    import time
    V = v95()
    for k in range(tries):
        try:
            return V.Cache(V.global_pairs() + x_pairs())
        except Exception as e:      # noqa: BLE001 -- v95_gate.Refused only; anything else raises at once
            if type(e).__name__ != "Refused" or "judge pair file" not in str(e) or k == tries - 1:
                raise
            time.sleep(wait_s)


def pending(out: Path) -> dict:
    """Pass-1 judge prompts of X's predictions that no judged pair holds (as v95_gate pending)."""
    V = v95()
    M = V.mods()
    C = x_cache()
    reqs: dict[str, str] = {}
    for set_name in SETS:
        f1, _ = V.pred_paths(XROOT, X_RUN, set_name)
        if not f1.is_file():
            continue
        it = {r["id"]: r for r in V.items(set_name)[0]}
        for p in V.jsonl(f1):
            row = it.get(p["id"])
            if row is None:
                continue
            x = M["parse_pass1"](p["raw"], M["key"], bool(p.get("opened_think")))
            if M["needs_judge"](row, x):
                pr = M["judge_prompt"](row, x)
                if C.get(pr) is None and not C.judged_null(pr):
                    reqs.setdefault(pr, p["id"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for i, (pr, item_id) in enumerate(reqs.items()):
            f.write(json.dumps({"id": f"{item_id}#{i}", "prompt": pr}) + "\n")
    return {"pending": len(reqs), "out": str(out), "pairs": len(C.files)}


def px_bar(Xp: dict, Rp: dict, keys: list) -> dict:
    """PX: proxy Pass-1 T, X - R >= -1.0 point (point estimate; paired bootstrap CI reported)."""
    V = v95()
    c = V.diff_cell(Xp, [Rp], keys, random.Random(SEED_PX), f"Random({SEED_PX})")
    return {"cell": c, "bar": "proxy T >= R's - 1.0 point (point estimate)", "passed": c["diff"] >= BAR_PX}


def x_sides(C) -> dict:
    V = v95()
    m = V.side_from_preds(XROOT, X_RUN, "msv_id", C)
    s5 = V.side_from_preds(XROOT, X_RUN, "new_v9_ext5", C)
    s6 = V.side_from_preds(XROOT, X_RUN, "new_v9_ext6", C)
    p1 = {("new_v9_ext5", *i): v for i, v in s5["p1"].items()}
    p1.update({("new_v9_ext6", *i): v for i, v in s6["p1"].items()})
    return {"msv": m, "new": {"run": X_RUN, "p1": p1, "sides": [s5, s6]},
            "proxy": V.side_from_preds(XROOT, X_RUN, "unseen_v92", C)}


def r_sides(run: str) -> dict:
    """R's (and rc5's) sides through the V95 gate's own loaders (rc5: its pinned v9.4 records; G1: eval_v95)."""
    V = v95()
    S = V.Sides({})
    return {"msv": S.msv(run), "new": S.new(run), "proxy": S.proxy(run)}


def r_inputs_check(R: dict, gate_dir: Path = V95_GATE_DIR) -> dict:
    """R = G1: its eval_v95 prediction files have the sha256 that G1's V95 prelook record lists (as the MoE gate's
    r_inputs_check does for C1 and F1); a listed file whose sha256 changed refuses. rc5: the V95 gate's pinned files."""
    if R["R"] != G1:
        return {"R": R["R"], "checked": "rc5: the V95 gate's pinned files"}
    pre = gate_dir / "G1" / "prelook.json"
    inputs = load_json(pre, "G1's V95 prelook record").get("inputs") or {}
    checked = 0
    for s in [R["msv"], R["proxy"], *R["new"]["sides"]]:
        rec = inputs.get(f"{s['run']} {s['set']}")
        for f, sha in (s.get("files") or {}).items():
            if rec and f in rec:
                if rec[f] != sha:
                    raise Refused(f"R {G1}: {f} changed since G1's V95 decision")
                checked += 1
    if not checked:
        raise Refused(f"R {G1}: none of its prediction files is listed in {pre}: stop and ask")
    return {"R": G1, "from": str(pre), "files_checked": checked}


def bars_prelook(X: dict, R: dict, rc5: dict | None, keep: dict, pkeys: list) -> dict:
    V = v95()
    b = {"B1": V.b1(X["msv"], R["msv"], keep), "B2": V.b2(X["new"]["p1"], R["new"]["p1"])}
    if rc5 is not None:
        b["B1_vs_rc5"] = V.b1(X["msv"], rc5["msv"], keep)
        b["B2_vs_rc5"] = V.b2(X["new"]["p1"], rc5["new"]["p1"])
    b["B3"] = V.b3("X", X["proxy"]["p1"], R["proxy"]["p1"], pkeys)
    b["PX"] = px_bar(X["proxy"]["p1"], R["proxy"]["p1"], pkeys)
    b["B5"] = V.b5(X["msv"], [X["msv"], *X["new"]["sides"], X["proxy"]])
    return b


def prelook(gate_dir: Path = V95_GATE_DIR) -> tuple[dict, int]:
    V = v95()
    t = now()
    order = order_and_R(gate_dir)
    for run in [X_RUN] + [r for r, _ in e9_runs().values()]:
        tr = V.dev_traces(run)
        if tr:
            raise Refused(f"{run}: a dev trace before X's bars passed? {tr[:5]}: stop and ask")
    exp, elog = CKPT / X_RUN / "export", LOGS / f"export_{X_RUN}.log"
    if not (exp / "config.json").is_file() or not elog.is_file() or '"ok": true' not in elog.read_text(errors="replace"):
        raise Refused(f"{X_RUN} has no verified export ({exp}, {elog})")
    f = V.fixed_file_pins()
    ids1, _ids2, prow = V.proxy_ids([f["V94_FREEZE_MANIFEST"]], PROXY_IDS_PINS)
    pkeys = [(i, 0) for i in ids1]
    C = x_cache()
    X = x_sides(C)
    R = r_sides(order["R"])
    rc5 = r_sides(RC5) if order["R"] != RC5 else None
    r_checked = r_inputs_check({"R": order["R"], **R}, gate_dir)
    keep = V.msv_keep(R["msv"])
    bars = bars_prelook(X, R, rc5, keep, pkeys)
    failed = [k for k, v in bars.items() if not v["passed"]]
    rec = {"candidate": "X", "phase": "prelook", "track": 2, "run": X_RUN, "written_at": t, "approval": APPROVAL,
           "order": order, "R": order["R"], "R_records": r_checked,
           "proxy_rows": {"pass1": len(ids1), "per_manifest": prow},
           "msv_id_ruling3": keep["excluded"], "bars": bars, "cache_conflicts": C.conflicts, "verdict_files": C.files,
           "judged_null_scored_0": {s["run"] + " " + s["set"]: len(s.get("judged_null") or [])
                                    for s in [X["msv"], X["proxy"], *X["new"]["sides"]] if s.get("judged_null")},
           "inputs": {s["run"] + " " + s["set"]: s.get("files") for s in
                      [X["msv"], X["proxy"], *X["new"]["sides"], R["msv"], R["proxy"], *R["new"]["sides"]]},
           "e9_runs": {f"{m}_{a}": {"run": r, "model": d} for (m, a), (r, d) in e9_runs().items()},
           "status": "NOT_ADOPTED" if failed else "LOOK_AUTHORIZED",
           "why": (f"failed before the dev look: {', '.join(failed)}" if failed else
                   "every bar before the dev look passed: X's one dev look (with E9's four stock scorings) is "
                   "authorized")}
    return rec, (10 if failed else 0)


# --- the look and the final phase -------------------------------------------------------------------------------------
def look_lines(log: Path = DEV_ACCESS_LOG) -> list[tuple[dt.datetime, str]]:
    out = []
    if not log.is_file():
        return out
    with open(log, errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 3 and parts[1] == LOOK_CALLER and " cand=X " in f" {parts[2]} ":
                out.append((parse_time(parts[0]), parts[2]))
    return out


def field(line: str, key: str) -> str | None:
    m = re.search(rf"(?:^|\s){re.escape(key)}=(\S+)", line)
    return m.group(1) if m else None


def dev_check(path: Path, run: str, model: str, og) -> dict:
    """READING 3's checks of one aggregate of the look (dev_side's checks with the model the chain scored)."""
    a = load_json(path, f"dev aggregate of {run}")
    probs = []
    if a.get(og.DUMMY):
        probs.append("a dry-run dummy")
    if a.get("run") != run + DEV_TAG:
        probs.append(f"run {a.get('run')!r}")
    if a.get("model") != model:
        probs.append(f"model {a.get('model')!r} (expected {model})")
    if a.get("dev_snapshot") != og.DEV_SNAPSHOT:
        probs.append(f"dev snapshot {a.get('dev_snapshot')!r}")
    if a.get("field_judge_version") != og.FACT_JUDGE_VERSION:
        probs.append("field_judge_version")
    if a.get("base_score_C_source") != og.DEV_C_SOURCE:
        probs.append(f"C source {a.get('base_score_C_source')!r}")
    p1 = a.get("pass1") or {}
    if p1.get("unjudged", 0):
        probs.append(f"{p1['unjudged']} unjudged Pass-1 items")
    if a.get("n_items") != DEV_N or p1.get("n") != DEV_N:
        probs.append(f"n_items {a.get('n_items')}")
    if probs:
        raise Refused(f"{path}: {'; '.join(probs)}")
    return dev_numbers(path)


def dev_numbers(path: Path) -> dict:
    a = load_json(path, "dev aggregate")
    p1 = a.get("pass1") or {}
    try:
        T = dec(p1["accuracy_strict"])
        C = dec(a["pass2"]["judge"]["field_credit_strict"])
        n = int(p1["n"])
        ok = int((p1.get("status_counts") or {}).get("ok", 0))
    except (KeyError, TypeError, ValueError):
        raise Refused(f"{path}: lacks pass1.accuracy_strict, pass1.n or pass2.judge.field_credit_strict") from None
    return {"file": str(path), "sha256": sha256_file(path), "T": T, "C": C, "n": n, "malformed": n - ok,
            "base": Fraction(4, 5) * T + Fraction(1, 5) * C}


def s2(T: Fraction, C: Fraction, tb: Fraction) -> Fraction:
    return (Fraction(4, 5) * T + Fraction(1, 5) * C) * (T - tb)


def s2_rule(X: dict, R: dict, tb_x: dict, tb_r: dict, arms=REQUIRED_ARMS) -> dict:
    """S2_X(a) - S2_R(a) >= 0.010 in every required arm (exactly)."""
    out = {}
    for a in arms:
        sx, sr = s2(X["T"], X["C"], tb_x[a]), s2(R["T"], R["C"], tb_r[a])
        out[a] = {"T_base_X": tb_x[a], "T_base_R": tb_r[a], "S2_X": sx, "S2_R": sr, "diff": sx - sr,
                  "passed": sx - sr >= S2_MARGIN}
    return {"arms": out, "margin": S2_MARGIN, "passed": all(out[a]["passed"] for a in arms),
            "bar": "S2_X - S2_R >= 0.010 in every required arm; S2 = (0.8 T + 0.2 C)(T - T_base)"}


def b6c(X: dict, R: dict, r_is_rc5: bool) -> dict:
    V = v95()
    bound = V.b6c_bound(R["malformed"])
    if r_is_rc5 and bound != V.B6C_PLAN_BOUND[2]:
        raise Refused(f"B6 (c) with rc5 as R computes {bound}, the plan states {V.B6C_PLAN_BOUND[2]}: stop and ask")
    return {"X": X["malformed"], "R": R["malformed"], "bound": bound, "passed": V.b6c_ok(X["malformed"], R["malformed"]),
            "bar": "malformed Pass-1 replies <= R's + max(5, 2 sqrt(4.4 R's))"}


def final(gate_dir: Path = V95_GATE_DIR) -> tuple[dict, int]:
    V = v95()
    og = V.og()
    pre_f = GATE_DIR / "prelook.json"
    pre = load_json(pre_f, "X's prelook record")
    if pre.get("status") != "LOOK_AUTHORIZED":
        raise Refused(f"X's prelook is {pre.get('status')!r}: no look was authorized")
    pre_sha = sha256_file(pre_f)
    order = order_and_R(gate_dir)
    if order["R"] != pre["R"]:
        raise Refused(f"R is {order['R']} now but {pre['R']} at the prelook")
    lines = look_lines()
    starts = [(t, x) for t, x in lines if x.startswith("XT2-DEV-LOOK-START ")]
    ends = [(t, x) for t, x in lines if x.startswith("XT2-DEV-LOOK-END ")]
    if len(starts) != 1 or len(ends) != 1 or not starts[0][0] <= ends[0][0]:
        raise Refused(f"logs/dev_access.log holds {len(starts)} START and {len(ends)} END lines of X's look, not one "
                      "each in order")
    st, en = starts[0], ends[0]
    if field(st[1], "run") != X_RUN or field(st[1], "prelook_sha256") != pre_sha:
        raise Refused("the look's START line does not name X's run and this prelook record")
    if field(st[1], "eval_tree") != EVAL_TREE:
        raise Refused(f"the look ran with eval/ tree {field(st[1], 'eval_tree')}, not {EVAL_TREE} (R's)")
    if field(en[1], "rc") != "0":
        raise Refused(f"the look's END line has rc={field(en[1], 'rc')}")
    if parse_time(pre["written_at"]) > st[0]:
        raise Refused("the look started before X's prelook was written")
    want = {X_RUN: str(CKPT / X_RUN / "export")}
    want.update({r: d for r, d in e9_runs().values()})
    nums = {}
    for run, model in want.items():
        p = DEV_SCORES / f"{run}{DEV_TAG}.json"
        sha = field(en[1], f"sha256[{run}]")
        if not p.is_file() or sha != sha256_file(p):
            raise Refused(f"{p}: missing, or its sha256 is not the one the look's END line names")
        mt = dt.datetime.fromtimestamp(p.stat().st_mtime, CET)
        if not st[0] - dt.timedelta(seconds=60) <= mt <= en[0] + dt.timedelta(seconds=60):
            raise Refused(f"{p} was not written during the logged look")
        nums[run] = dev_check(p, run, model, og)
    R = dev_numbers(Path(order["aggregate"]))
    if R["sha256"] != order["aggregate_sha256"]:
        raise Refused(f"R's aggregate {order['aggregate']} is not the pinned one")
    rc5 = dev_numbers(RC5_AGG) if order["R"] != RC5 else R
    if rc5["sha256"] != RC5_AGG_SHA256:
        raise Refused(f"{RC5_AGG} is not the V95-pinned rc5 aggregate")
    e9 = e9_runs()
    tb_x = {a: nums[e9[("q36", a)][0]]["T"] for a in REQUIRED_ARMS}
    tb_r = {a: nums[e9[("q9", a)][0]]["T"] for a in REQUIRED_ARMS}
    Xn = nums[X_RUN]
    bars = {"B6c": b6c(Xn, R, order["R"] == RC5), "S2": s2_rule(Xn, R, tb_x, tb_r)}
    if order["R"] != RC5:
        bars["B6c_vs_rc5"] = b6c(Xn, rc5, True)
    ok = all(v["passed"] for v in bars.values())
    rec = {"candidate": "X", "phase": "final", "track": 2, "run": X_RUN, "written_at": now(), "approval": APPROVAL,
           "R": order["R"], "prelook_sha256": pre_sha, "dev": {**nums, "R": R, "rc5": rc5},
           "dev_look": {"start": [iso(st[0]), st[1]], "end": [iso(en[0]), en[1]]}, "T_base": {"X": tb_x, "R": tb_r},
           "bars": bars, "status": "ADOPTED" if ok else "NOT_ADOPTED",
           "why": ("B6 (c) and the S2 rule passed after B1, B2, B5 and PX: X ships for Track 2; V is not built" if ok
                   else "failed at the dev look: " + ", ".join(k for k, v in bars.items() if not v["passed"]))}
    return rec, (0 if ok else 10)


# --- output -------------------------------------------------------------------------------------------------------------
def to_json(x):
    V = v95()
    return V.to_json(x)


def write_once(phase: str, rec: dict) -> Path:
    out = GATE_DIR / f"{phase}.json"
    rec["gate"] = {"file": "tools/moe/x_t2_gate.py", "sha256": sha256_file(Path(__file__)),
                   "v95_gate_sha256": sha256_file(REPO / "tools" / "v95" / "v95_gate.py")}
    rec["readings"] = __doc__.split("READINGS (written before any X statistic existed)")[1].split("  cd /home")[0].strip()
    js = json.dumps(to_json(rec), indent=1) + "\n"
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    tmp.write_text(js)
    os.link(tmp, out)                      # never replaces a record
    tmp.unlink()
    lines = [f"X GATE {phase}: {rec['status']} ({rec['why']}); R {rec.get('R')}"]
    for k, b in rec.get("bars", {}).items():
        lines.append(f"  {k}: {'PASS' if b['passed'] else 'FAIL'} [{b.get('bar', '')}]")
    (GATE_DIR / f"{phase}.txt").write_text("\n".join(lines) + "\n")
    return out


def refusal(phase: str, msg: str) -> None:
    try:
        GATE_DIR.mkdir(parents=True, exist_ok=True)
        (GATE_DIR / f"refused_{phase}_{now().strftime('%Y%m%dT%H%M%S')}_{os.getpid()}.json").write_text(
            json.dumps({"phase": phase, "refused": msg, "at": iso(now())}, indent=1) + "\n")
    except OSError:
        pass
    print(f"X GATE {phase}: REFUSED: {msg}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pending")
    p.add_argument("--out", required=True, type=Path)
    sub.add_parser("prelook")
    sub.add_parser("final")
    sub.add_parser("status")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "pending":
            print(json.dumps(pending(a.out)))
            return 0
        if a.cmd == "status":
            out = {ph: (load_json(GATE_DIR / f"{ph}.json", ph).get("status") if (GATE_DIR / f"{ph}.json").is_file()
                        else None) for ph in ("prelook", "final")}
            print(json.dumps(out))
            return 0
        if (GATE_DIR / f"{a.cmd}.json").exists():
            raise Refused(f"{GATE_DIR / (a.cmd + '.json')} exists: each phase is written once")
        rec, rc = prelook() if a.cmd == "prelook" else final()
        out = write_once(a.cmd, rec)
        print(f"X GATE {a.cmd}: STATUS {rec['status']} ({rec['why']}); record {out}")
        return rc
    except Exception as e:      # this file's and v95_gate's Refused; anything else raises (exit 1)
        if isinstance(e, Refused) or type(e).__name__ in ("Refused", "NotYet"):
            if a.cmd in ("prelook", "final"):
                refusal(a.cmd, str(e))
            else:
                print(f"x_t2_gate {a.cmd}: REFUSED: {e}", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
