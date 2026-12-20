"""E5, checked mechanically: fine-tune Qwen3.6-35B-A3B for Track 2 (X) on GPUs 1, 2 and 7 instead of G5 only if all
four conditions hold at Mon Dec 21 about 08:30 (docs/overhaul_addendum_bases_2026-12-20.md section 5, E5; approved by
the user on 2026-12-20 at 09:35 CET: "approve all the decisions in the addendum"). It writes a GO / NO-GO record and
never starts anything: on GO the coordinator launches X's chain (tools/moe/x_t2_chain.py), on NO-GO G5 runs as
approved. CPU only; no dev data; it never reads a candidate's dev numbers before that candidate's decision.

THE FOUR CONDITIONS (E5, as written)
  (a) the probe passed its screen in every arm that E4 requires (E4 as approved: both, arm d default thinking and arm
      n non-thinking). The screen, exactly as section 3.3 states it: dTb(a) is the stock Qwen3.6 score minus the stock
      9B score in T points, pooled over both sets, for each arm a (tools/moe/probe_t2.py's record); go only if, in every
      required arm, S2(T_rc5 + 0.015, Tb9 + dTb(a)) >= S2(T_R, Tb9) for both of the arm's Tb9 values, (d) 0.15 and
      0.20, (n) 0.18 and 0.24, with S2(T, Tb) = (0.8 T + 0.2 C)(T - Tb) and C held at rc5's. T_rc5 and C: rc5 Track 2's
      dev aggregate (pass1.accuracy_strict 0.3939, pass2.judge.field_credit_strict 0.7723; the V95 pin R_T2_DEV_AGG).
      R: the model adopted at the G1 decision (the V95 gate's G1 record): G1 if ADOPTED, with its measured dev T (its
      adopted record's aggregate, sha256 as that record pins it), else rc5. G1 not decided yet: (a) does not hold.
  (b) run 1's Pass-1 T on the 1,930 proxy rows >= 0.093 (0.9 x the 9B MLP-only's 0.1036) with zero truncated replies,
      read once through tools/moe/e5_read_proxy_t.py's record (E2's one exception to the route's no-read rule; that
      tool writes the record). `check` never reads its T; `decide` reads it once, exactly (T_exact 'p/q'), and records
      only whether (b) holds, the truncation counts and the record's sha256: T itself is never printed or recorded
      here (E2: "read once, for E5, and never for a Track-3 choice"). Zero truncated replies [J, the stricter
      reading]: none among the 1,930 scored rows and none among all of run 1's Pass-1 proxy replies (2,053 rows; X5 and
      the V95 gate's B5 count every reply); the record's own condition_b must agree with this recomputation.
  (c) no other MoE training job is running or queued, and /home has >= 710 GiB free (df -BG, as chain_v95a's guard).
      A training job: a process whose arguments name a trainer (swift sft, torchrun, deepspeed, train/sft.sh) and an
      MoE marker (q36moe, Qwen3.6-35B-A3B, qwen3_5_moe, 'experts' as in the frozen-expert and heal regexes). Queued: a
      live MoE chain script (a shell running scratch/coordinator/moe/**/chain*.sh, chain_moe1.sh's convention), or the
      MoE training lock scratch/coordinator/moe/MOE_TRAINING.lock held (tools/moe/make_chain_moe.sh's chains hold it
      while they wait to launch, train or export; X's chain takes it too).
  (d) the Track-3 route does not claim GPUs 1, 2 and 7 (E7). A claim: a JSON file in eval_moe/claims/ whose "gpus"
      list names 1, 2 or 7 (and whose "active" is not false), written by the coordinator or a route chain when the
      route asks for those GPUs; or an MoE process from (c)'s scan whose CUDA_VISIBLE_DEVICES or sft.sh device list
      names 1, 2 or 7.
  Time [J]: E5's conditions are "at Mon Dec 21 about 08:30" (AS_OF). `decide` refuses before Mon Dec 21 08:00 CET
  (nothing written); after Mon Dec 21 09:00 (NOT_AFTER) it records NO-GO (G5 keeps the slot). The records it reads must
  be written by AS_OF: the probe record (written_at), run 1's proxy-T record (written_at) and G1's deciding V95 record
  (written_at; a G1 decided after 08:30 counts as not decided). (c) and (d) are checked when `decide` runs, i.e.
  between 08:00 and 09:00; run it at 08:30 (a detached `sleep` until 08:30, then `decide`, is the intended launch).

COMMANDS (from the moe-route checkout; CUDA_VISIBLE_DEVICES empty)
  check     (a), (c), (d) and whether (b)'s record exists; prints JSON; writes nothing
  decide    all four, once: eval_moe/e5/decision.json and decision.txt; exit 0 GO, 10 NO-GO, 2 refused (nothing
            written), 1 an error outside the checks
  moe-jobs  the MoE training processes and chains now (JSON); X's chain uses it as its launch guard (E10 i)

  cd /home/prachh/v/mmbu-moe && env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \\
      uv run --no-sync python tools/moe/e5_check.py decide
Tests: tests/test_moe_e5_check.py (synthetic inputs).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import fcntl  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from decimal import Decimal  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
W = Path("/home/prachh/work/mmbu")
EVAL_MOE = W / "eval_moe"
OUT_DIR = EVAL_MOE / "e5"
DECISION = OUT_DIR / "decision.json"
PROBE_RECORD = EVAL_MOE / "probe_t2" / "probe.json"
RUN1_PROXY_T = OUT_DIR / "run1_proxy_t.json"           # tools/moe/e5_read_proxy_t.py's record (B4); --proxy-t-record
CLAIMS_DIR = EVAL_MOE / "claims"
MOE_LOCK = W / "scratch" / "coordinator" / "moe" / "MOE_TRAINING.lock"    # one MoE training job at a time (E10 i)
V95_GATE = W / "eval_v95" / "gate"
DEV_SCORES = W / "logs" / "dev_scores"
RC5_T2_AGG = DEV_SCORES / "sft_t2_9b_v94_mlp@cf3445ebef35.json"
RC5_T2_AGG_SHA256 = "dbc33da371ca8cda0797764eebccb1c439bfe6bc31c81b9724d1107f5db8e233"   # V95 pin R_T2_DEV_AGG
G1_SOUP = "soup_t2_9b_g1"
RC5_T2 = "sft_t2_9b_v94_mlp"
RUN1 = "sft_t3_q36moe_v94_nr"
CET = dt.timezone(dt.timedelta(hours=1))
NOT_BEFORE = dt.datetime(2026, 12, 21, 8, 0, tzinfo=CET)
AS_OF = dt.datetime(2026, 12, 21, 8, 30, tzinfo=CET)            # E5: "All four conditions must hold at ... about 08:30"
NOT_AFTER = dt.datetime(2026, 12, 21, 9, 0, tzinfo=CET)
APPROVAL = '2026-12-20 09:35 CET: "approve all the decisions in the addendum" (E4 both readings; E5 as recommended)'
ADDENDUM = "docs/overhaul_addendum_bases_2026-12-20.md"
ADDENDUM_COMMIT = "464afbb"

# the screen (section 3.3) and the other bars of E5
REQUIRED_ARMS = ("d", "n")                                       # E4 as approved: both readings
TB9 = {"d": (Fraction(15, 100), Fraction(20, 100)), "n": (Fraction(18, 100), Fraction(24, 100))}
PRIOR_GAIN = Fraction(15, 1000)                                  # a fine-tune 1.5 T above rc5 (the prior's top)
POOLED_N = 3553                                                  # 2,053 proxy + 1,500 MSV-ID subsample Pass-1 rows
RUN1_T_MIN = Fraction(93, 1000)                                  # 0.9 x 0.1036
RUN1_ROWS = 1930
MIN_FREE_GIB = 710                                               # E10 (ii): X's launch guard
CLAIM_GPUS = {1, 2, 7}
TRAIN_RX = re.compile(r"swift\s+sft|swift/cli/sft\.py|torchrun|torch\.distributed\.run|deepspeed|train/sft\.sh")
MOE_RX = re.compile(r"q36moe|Qwen3\.6-35B-A3B|Qwen--Qwen3\.6-35B-A3B|qwen3_5_moe|experts", re.I)
CHAIN_RX = re.compile(r"/scratch/coordinator/moe/(?:[^\s]*/)?chain[^/\s]*\.sh")
SHELL_RX = re.compile(r"^(?:\S*/)?(?:ba|da|z)?sh$")
SFT_DEV_RX = re.compile(r"train/sft\.sh\s+\S+\s+([0-9][0-9,]*)")


class Refused(Exception):
    """Inputs or timing that do not hold: nothing written (exit 2)."""


def now() -> dt.datetime:
    return dt.datetime.now(CET)


def iso(t: dt.datetime) -> str:
    return t.astimezone(CET).isoformat(timespec="seconds")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dec(x) -> Fraction:
    """A JSON number as written (a 4-decimal score), exactly."""
    if isinstance(x, bool) or not isinstance(x, (int, float, str)):
        raise Refused(f"not a number: {x!r}")
    if isinstance(x, str):
        if re.fullmatch(r"-?\d+/\d+", x):
            n, d = x.split("/")
            return Fraction(int(n), int(d))
        return Fraction(Decimal(x))
    return Fraction(Decimal(repr(x))) if isinstance(x, float) else Fraction(x)


def fl(x, nd: int = 6):
    return None if x is None else round(float(x), nd)


def written_at(rec: dict) -> dt.datetime | None:
    """A record's written_at (ISO time with its zone), or None if missing or unreadable (fails closed)."""
    w = rec.get("written_at") if isinstance(rec, dict) else None
    if not isinstance(w, str):
        return None
    try:
        t = dt.datetime.fromisoformat(w)
    except ValueError:
        return None
    return t if t.tzinfo is not None else None


def by_as_of(rec: dict, as_of: dt.datetime) -> bool:
    t = written_at(rec)
    return t is not None and t <= as_of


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


# --- (a) the screen -----------------------------------------------------------------------------------------------------
def s2(T: Fraction, tb: Fraction, C: Fraction) -> Fraction:
    return (Fraction(4, 5) * T + Fraction(1, 5) * C) * (T - tb)


def break_even(T5: Fraction, TR: Fraction, C: Fraction, tb9: Fraction) -> Fraction:
    """The dTb at which a fine-tune at T5 + 0.015 ties R: S2(TX, tb9 + dTb) = S2(TR, tb9)."""
    TX = T5 + PRIOR_GAIN
    return TX - s2(TR, tb9, C) / (Fraction(4, 5) * TX + Fraction(1, 5) * C) - tb9


def screen(dtb: dict, T5: Fraction, TR: Fraction, C: Fraction, arms=REQUIRED_ARMS) -> dict:
    """Section 3.3's test in every required arm, exactly: S2(T5 + 0.015, Tb9 + dTb) >= S2(TR, Tb9) for both Tb9."""
    out = {}
    for a in arms:
        if a not in dtb:
            out[a] = {"passed": False, "why": f"no dTb for arm {a}"}
            continue
        d = dtb[a]
        cells = []
        for tb in TB9[a]:
            lhs, rhs = s2(T5 + PRIOR_GAIN, tb + d, C), s2(TR, tb, C)
            cells.append({"Tb9": tb, "S2_X": lhs, "S2_R": rhs, "holds": lhs >= rhs,
                          "break_even_dTb": break_even(T5, TR, C, tb)})
        out[a] = {"dTb": d, "dTb_points": fl(d * 100, 4), "cells": cells,
                  "threshold_points": fl(min(c["break_even_dTb"] for c in cells) * 100, 4),
                  "passed": all(c["holds"] for c in cells)}
    return {"arms": out, "required": list(arms), "passed": all(out[a]["passed"] for a in arms)}


def probe_dtb(path: Path = PROBE_RECORD, as_of: dt.datetime = AS_OF) -> tuple[dict, dict]:
    rec = load_json(path, "the probe record (tools/moe/probe_t2.py record)")
    if rec.get("complete") is not True:
        raise Refused(f"{path}: the probe record is not complete")
    if not by_as_of(rec, as_of):
        raise Refused(f"{path}: written_at {rec.get('written_at')!r} is not at or before {iso(as_of)} (E5 holds at 08:30)")
    si = rec.get("screen_input") or {}
    out = {}
    for a in REQUIRED_ARMS:
        cell = si.get(a) or {}
        if cell.get("n") != POOLED_N or "dTb_exact" not in cell:
            raise Refused(f"{path}: arm {a}: pooled rows {cell.get('n')} (expected {POOLED_N}) or no dTb_exact")
        out[a] = dec(cell["dTb_exact"])
    return out, {"file": str(path), "sha256": sha256_file(path), "written_at": rec.get("written_at")}


def agg_T_C(p: Path, sha: str | None, what: str) -> dict:
    a = load_json(p, what)
    got = sha256_file(p)
    if sha is not None and got != sha:
        raise Refused(f"{what}: {p} has sha256 {got[:12]}.., pinned {sha[:12]}..")
    try:
        T = dec(a["pass1"]["accuracy_strict"])
        C = dec(a["pass2"]["judge"]["field_credit_strict"])
    except (KeyError, TypeError):
        raise Refused(f"{what}: {p} lacks pass1.accuracy_strict or pass2.judge.field_credit_strict") from None
    return {"file": str(p), "sha256": got, "T": T, "C": C}


def comparator(gate_dir: Path = V95_GATE, as_of: dt.datetime = AS_OF) -> dict:
    """R at the G1 decision: G1 if ADOPTED (its measured dev T from the aggregate its record pins), else rc5. Only
    records written by as_of count (E5 holds at 08:30): a G1 decided later counts as not decided."""
    fin, pre = gate_dir / "G1" / "final.json", gate_dir / "G1" / "prelook.json"
    if fin.is_file() and by_as_of(load_json(fin, "G1's final record"), as_of):
        rec = load_json(fin, "G1's final record")
        st = rec.get("status")
        if st == "ADOPTED":
            d = (rec.get("dev") or {}).get(G1_SOUP) or {}
            if not d.get("file") or not d.get("sha256"):
                raise Refused(f"{fin}: the adopted record pins no dev aggregate of {G1_SOUP}")
            g = agg_T_C(Path(d["file"]), d["sha256"], "G1's dev aggregate")
            return {"R": G1_SOUP, "G1_status": st, "G1_record": str(fin), "G1_record_sha256": sha256_file(fin),
                    "T_R": g["T"], "aggregate": {k: g[k] for k in ("file", "sha256")}}
        if st in ("NOT_ADOPTED", "ABANDONED"):
            return {"R": RC5_T2, "G1_status": st, "G1_record": str(fin), "G1_record_sha256": sha256_file(fin)}
        raise Refused(f"{fin}: status {st!r}")
    if pre.is_file() and by_as_of(load_json(pre, "G1's prelook record"), as_of):
        rec = load_json(pre, "G1's prelook record")
        st = rec.get("status")
        if st in ("NOT_ADOPTED", "ABANDONED"):
            return {"R": RC5_T2, "G1_status": st, "G1_record": str(pre), "G1_record_sha256": sha256_file(pre)}
        return {"R": None, "G1_status": st or "unknown",
                "why": f"G1's look was authorized but its final was not written by {iso(as_of)}"}
    return {"R": None, "G1_status": "none",
            "why": f"G1 was not decided by {iso(as_of)} (no record under eval_v95/gate/G1 written by then)"}


def cond_a(probe_path: Path = PROBE_RECORD, gate_dir: Path = V95_GATE, rc5_agg: Path = RC5_T2_AGG,
           rc5_sha: str | None = RC5_T2_AGG_SHA256, as_of: dt.datetime = AS_OF) -> dict:
    try:
        dtb, prec = probe_dtb(probe_path, as_of)
    except Refused as e:
        return {"passed": False, "why": f"no complete probe record by {iso(as_of)}: {e}"}
    r5 = agg_T_C(rc5_agg, rc5_sha, "rc5 Track 2's dev aggregate")
    R = comparator(gate_dir, as_of)
    if R["R"] is None:
        return {"passed": False, "why": R["why"], "probe": prec, "comparator": R}
    TR = r5["T"] if R["R"] == RC5_T2 else R["T_R"]
    sc = screen(dtb, r5["T"], TR, r5["C"])
    return {"passed": sc["passed"], "probe": prec, "comparator": {**R, "T_R": TR},
            "rc5": {"aggregate": {k: r5[k] for k in ("file", "sha256")}, "T": r5["T"], "C": r5["C"]},
            "screen": sc, "rule": "S2(T_rc5 + 0.015, Tb9 + dTb(a)) >= S2(T_R, Tb9) for Tb9 in (d) 0.15, 0.20 and "
                                  "(n) 0.18, 0.24; C held at rc5's; both arms required (E4)"}


# --- (b) run 1's proxy T, through B4's record ----------------------------------------------------------------------------
B4_T_KEYS = ("T_exact", "T", "pass1_T", "proxy_T", "t")
B4_N_KEYS = ("rows", "n", "n1", "n_rows", "pass1_rows")
B4_TRUNC_KEYS = ("truncated", "truncated_replies", "n_truncated", "truncated1")
B4_TRUNC_ALL_KEYS = ("truncated_all_pass1", "truncated_all_pass1_rows")      # every Pass-1 proxy reply of run 1


def _pick(d: dict, keys: tuple, what: str):
    """The value of the first of keys present (priority order: an exact 'p/q' before a rounded float), at the top level,
    else under 'result' / 'proxy' / 'read' / 'detail'; a value that is not a number refuses."""
    for scope in (d, *(d.get(k) for k in ("result", "proxy", "read", "detail") if isinstance(d.get(k), dict))):
        for k in keys:
            if k in scope:
                try:
                    return dec(scope[k]), k
                except (Refused, ValueError, ArithmeticError):
                    raise Refused(f"B4's record gives {what} as {scope[k]!r} ({k})") from None
    return None, None


def read_b4(path: Path) -> dict:
    rec = load_json(path, "tools/moe/e5_read_proxy_t.py's record")
    T, tk = _pick(rec, B4_T_KEYS, "T")
    n, nk = _pick(rec, B4_N_KEYS, "the row count")
    tr, trk = _pick(rec, B4_TRUNC_KEYS, "the truncated count")
    ta, tak = _pick(rec, B4_TRUNC_ALL_KEYS, "the truncated count over all Pass-1 rows")
    res = rec.get("result") if isinstance(rec.get("result"), dict) else {}
    run = rec.get("run") or res.get("run")
    own = rec.get("condition_b", res.get("condition_b"))
    return {"T": T, "n": n, "truncated": tr, "truncated_all": ta, "keys": [tk, nk, trk, tak], "run": run,
            "own": own if isinstance(own, bool) else None, "written_at": written_at(rec)}


def cond_b(path: Path = RUN1_PROXY_T, read: bool = True, as_of: dt.datetime = AS_OF) -> dict:
    """(b), read once in `decide`. T is compared with 0.093 here and never leaves this function: the result holds
    only whether (b) holds, the counts and the record's sha256 (E2)."""
    rule = ("run 1's Pass-1 T on the 1,930 proxy rows >= 0.093 with zero truncated replies (none on the 1,930 rows, "
            "none among all Pass-1 proxy replies); the record written by " + iso(as_of))
    if not Path(path).is_file():
        return {"passed": False, "why": f"no record {path} (tools/moe/e5_read_proxy_t.py writes it)", "file": str(path)}
    if not read:
        return {"passed": None, "why": "present; its T is read only by decide (E2: read once)", "file": str(path)}
    sha = sha256_file(path)
    try:
        b = read_b4(path)
    except Refused as e:
        return {"passed": False, "why": str(e), "file": str(path), "sha256": sha, "rule": rule}
    probs = []
    if b["T"] is None:
        probs.append("no T")
    if b["n"] is None or b["n"] != RUN1_ROWS:
        probs.append(f"rows {b['n']} (expected {RUN1_ROWS})")
    if b["truncated"] is None:
        probs.append("no truncated count")
    if b["truncated_all"] is None:
        probs.append("no truncated count over all Pass-1 rows")
    if b["run"] not in (None, RUN1):
        probs.append(f"run {b['run']!r} is not {RUN1}")
    if b["written_at"] is None or b["written_at"] > as_of:
        probs.append(f"the record was not written by {iso(as_of)} (written_at {iso(b['written_at']) if b['written_at'] else None})")
    holds = not probs and b["T"] >= RUN1_T_MIN and b["truncated"] == 0 and b["truncated_all"] == 0
    if not probs and b["own"] is not None and b["own"] != holds:
        probs.append("the record's own condition_b disagrees with its T and truncation counts: stop and ask")
        holds = False
    why = ("; ".join(probs) if probs else
           f"{'holds' if holds else 'does not hold'} (truncated replies: {b['truncated']} of the {RUN1_ROWS} rows, "
           f"{b['truncated_all']} among all Pass-1 proxy rows; T is not shown, E2)")
    return {"passed": holds, "why": why, "file": str(path), "sha256": sha, "rows": b["n"],
            "truncated": b["truncated"], "truncated_all_pass1": b["truncated_all"], "keys_read": b["keys"],
            "record_condition_b": b["own"], "record_written_at": b["written_at"], "rule": rule}


# --- (c), (d): processes, disk, claims ------------------------------------------------------------------------------------
def ancestors() -> set[int]:
    out, p = {os.getpid()}, os.getppid()
    while p > 1 and p not in out:
        out.add(p)
        try:
            with open(f"/proc/{p}/stat") as f:
                p = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return out


def processes() -> list[dict]:
    """Every process: pid, argv, CUDA_VISIBLE_DEVICES (readable for our own processes only)."""
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            argv = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        argv = [a.decode(errors="replace") for a in argv if a]
        if not argv:
            continue
        cvd = None
        try:
            for kv in (d / "environ").read_bytes().split(b"\0"):
                if kv.startswith(b"CUDA_VISIBLE_DEVICES="):
                    cvd = kv.split(b"=", 1)[1].decode(errors="replace")
        except OSError:
            pass
        out.append({"pid": int(d.name), "argv": argv, "cuda_visible_devices": cvd})
    return out


def classify(procs: list[dict], exclude: set[int]) -> dict:
    """MoE training processes and MoE chains (running or queued), per (c)'s definitions."""
    train, chains = [], []
    for p in procs:
        if p["pid"] in exclude:
            continue
        args = " ".join(p["argv"])
        if TRAIN_RX.search(args) and MOE_RX.search(args):
            train.append(p)
        elif SHELL_RX.match(p["argv"][0]) and CHAIN_RX.search(args):
            chains.append(p)
    return {"training": train, "chains": chains}


def gpus_named(p: dict) -> set[int]:
    g: set[int] = set()
    for src in [p.get("cuda_visible_devices") or ""] + SFT_DEV_RX.findall(" ".join(p["argv"])):
        g |= {int(x) for x in re.findall(r"\d+", src)}
    return g


def free_gib() -> int:
    r = subprocess.run(["df", "-BG", "--output=avail", "/home"], capture_output=True, text=True)
    digits = "".join(ch for ch in r.stdout.splitlines()[-1] if ch.isdigit()) if r.returncode == 0 and r.stdout else ""
    if not digits:
        raise Refused(f"df -BG /home failed: {r.stderr.strip()}")
    return int(digits)


def brief(p: dict) -> dict:
    return {"pid": p["pid"], "args": " ".join(p["argv"])[:300], "cuda_visible_devices": p.get("cuda_visible_devices")}


def lock_held(p: Path = MOE_LOCK) -> bool | None:
    """True if a process holds the MoE training lock (exclusive flock), False if not or if it does not exist; None if it
    cannot be opened (counted as held). The file is opened read-only: nothing is written."""
    if not p.exists():
        return False
    try:
        with open(p, "rb") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(f, fcntl.LOCK_UN)
            return False
    except OSError:
        return None


def cond_c(found: dict, gib: int, lock: bool | None = False) -> dict:
    jobs = found["training"] + found["chains"]
    ok = not jobs and lock is False and gib >= MIN_FREE_GIB
    why = []
    if jobs:
        why.append(f"{len(found['training'])} MoE training process(es) and {len(found['chains'])} MoE chain(s) running "
                   "or queued")
    if lock is not False:
        why.append(f"the MoE training lock {MOE_LOCK} is {'held' if lock else 'unreadable'} (an MoE stage waits, trains "
                   "or exports)")
    if gib < MIN_FREE_GIB:
        why.append(f"/home has {gib} GiB free (< {MIN_FREE_GIB})")
    return {"passed": ok, "why": "; ".join(why) or f"no MoE training job; /home {gib} GiB free",
            "training": [brief(p) for p in found["training"]], "chains": [brief(p) for p in found["chains"]],
            "moe_lock_held": lock, "home_free_gib": gib,
            "rule": f"no other MoE training job running or queued; /home >= {MIN_FREE_GIB} GiB"}


def claims(d: Path = CLAIMS_DIR) -> list[dict]:
    out = []
    if not d.is_dir():
        return out
    for f in sorted(d.glob("*.json")):
        try:
            c = json.loads(f.read_text())
        except (OSError, ValueError):
            out.append({"file": str(f), "gpus": "unreadable", "counts": True})   # fails closed
            continue
        if not isinstance(c, dict):
            out.append({"file": str(f), "gpus": "not an object", "counts": True})
            continue
        gpus = c.get("gpus")
        try:
            gs = {int(x) for x in (gpus if isinstance(gpus, list) else re.findall(r"\d+", str(gpus)))}
        except (TypeError, ValueError):
            gs = set(CLAIM_GPUS)                                                  # unreadable list: fails closed
        out.append({"file": str(f), "gpus": sorted(gs), "active": c.get("active", True),
                    "counts": c.get("active", True) is not False and bool(gs & CLAIM_GPUS)})
    return out


def cond_d(found: dict, cl: list[dict]) -> dict:
    procs = [brief(p) | {"gpus": sorted(gpus_named(p))} for p in found["training"] + found["chains"]
             if gpus_named(p) & CLAIM_GPUS]
    counted = [c for c in cl if c["counts"]]
    ok = not counted and not procs
    return {"passed": ok, "why": (f"{len(counted)} claim file(s), {len(procs)} MoE process(es) on GPUs 1, 2 or 7"
                                  if not ok else "no claim of GPUs 1, 2 or 7"),
            "claims": cl, "moe_processes_on_1_2_7": procs,
            "rule": "the Track-3 route does not claim GPUs 1, 2 and 7 (E7): no active claim in eval_moe/claims/ and "
                    "no MoE process on them"}


# --- the record ------------------------------------------------------------------------------------------------------------
def rules_text(rev: str = ADDENDUM_COMMIT) -> str:
    """E5's row and section 3.3's screen block, verbatim from the approved addendum at rev."""
    r = subprocess.run(["git", "-C", str(REPO), "show", f"{rev}:{ADDENDUM}"], capture_output=True, text=True,
                       env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    if r.returncode != 0:
        raise Refused(f"git show {rev}:{ADDENDUM} failed")
    lines = r.stdout.split("\n")
    row = [x for x in lines if x.startswith("| E5 |")]
    start = [i for i, x in enumerate(lines) if x.startswith("- **Screen for a fine-tune (fixed now):**")]
    stop = [i for i, x in enumerate(lines) if x.startswith("  - **Expected result: no-go.**")]
    if len(row) != 1 or len(start) != 1 or len(stop) != 1 or not start[0] < stop[0]:
        raise Refused(f"{ADDENDUM} at {rev}: E5's row or the screen block is not found exactly once")
    return row[0] + "\n\n" + "\n".join(lines[start[0]:stop[0]]) + "\n"


def to_json(x):
    if isinstance(x, Fraction):
        return fl(x)
    if isinstance(x, dt.datetime):
        return iso(x)
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, dict):
        return {str(k): to_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [to_json(v) for v in (sorted(x) if isinstance(x, set) else x)]
    return x


def evaluate(read_b: bool, t: dt.datetime, *, probe_path=PROBE_RECORD, gate_dir=V95_GATE, rc5_agg=RC5_T2_AGG,
             rc5_sha=RC5_T2_AGG_SHA256, b4_path=RUN1_PROXY_T, procs=None, gib=None, claims_dir=CLAIMS_DIR,
             exclude=None, lock_file=MOE_LOCK) -> dict:
    found = classify(processes() if procs is None else procs, ancestors() if exclude is None else exclude)
    conds = {"a": cond_a(probe_path, gate_dir, rc5_agg, rc5_sha, AS_OF), "b": cond_b(b4_path, read_b, AS_OF),
             "c": cond_c(found, free_gib() if gib is None else gib, lock_held(lock_file)),
             "d": cond_d(found, claims(claims_dir))}
    late = t > NOT_AFTER
    go = all(c["passed"] is True for c in conds.values()) and not late
    return {"conditions": conds, "late": late, "status": "GO" if go else "NO-GO",
            "why": (f"checked after {iso(NOT_AFTER)} (E5 holds at {iso(AS_OF)}): G5 keeps the slot" if late else
                    "all four conditions hold: X replaces G5 on GPUs 1, 2 and 7" if go else
                    "not all four hold (" + ", ".join(k for k, c in conds.items() if c["passed"] is not True) +
                    "): G5 runs as approved")}


def decide(t: dt.datetime | None = None, out: Path = DECISION, **kw) -> tuple[dict, int]:
    t = now() if t is None else t
    if out.exists():
        raise Refused(f"{out} exists: E5 is decided once")
    if t < NOT_BEFORE:
        raise Refused(f"E5 is checked at Mon Dec 21 about 08:30; not before {iso(NOT_BEFORE)} (now {iso(t)})")
    rules = rules_text()
    res = evaluate(True, t, **kw)
    rec = {"what": "E5 (bases addendum section 5): fine-tune Qwen3.6-35B-A3B for Track 2 (X) instead of G5?",
           "approval": APPROVAL, "written_at": t, "status": res["status"], "why": res["why"], "late": res["late"],
           "conditions": res["conditions"], "window": [NOT_BEFORE, NOT_AFTER], "as_of": AS_OF,
           "code": {"file": "tools/moe/e5_check.py", "sha256": sha256_file(Path(__file__))},
           "rules": {"addendum": ADDENDUM, "commit": ADDENDUM_COMMIT, "text": rules}}
    js = json.dumps(to_json(rec), indent=1) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    tmp.write_text(js)
    os.link(tmp, out)                       # never replaces an existing record (FileExistsError if one appeared)
    tmp.unlink()
    lines = [f"E5 {res['status']} at {iso(t)}: {res['why']}"]
    for k, c in res["conditions"].items():
        lines.append(f"  ({k}) {'PASS' if c['passed'] is True else 'FAIL'}: {c.get('why', '')}")
    (out.with_suffix(".txt")).write_text("\n".join(lines) + "\n")
    return rec, (0 if res["status"] == "GO" else 10)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "decide"):
        s = sub.add_parser(name)
        s.add_argument("--proxy-t-record", type=Path, default=RUN1_PROXY_T)
    m = sub.add_parser("moe-jobs")
    m.add_argument("--exclude-pid", type=int, action="append", default=[])
    a = ap.parse_args(argv)
    try:
        if a.cmd == "moe-jobs":
            f = classify(processes(), ancestors() | set(a.exclude_pid))
            print(json.dumps({"training": [brief(p) for p in f["training"]], "chains": [brief(p) for p in f["chains"]],
                              "moe_lock_held": lock_held(), "count": len(f["training"]) + len(f["chains"])}))
            return 0
        if a.cmd == "check":
            res = evaluate(False, now(), b4_path=a.proxy_t_record)
            res["status"] = "CHECK ONLY: nothing decided; (b) not read (decide reads it once)"
            print(json.dumps(to_json(res), indent=1))
            return 0
        rec, rc = decide(b4_path=a.proxy_t_record)
        print(f"E5 {rec['status']}: {rec['why']} ({DECISION})")
        return rc
    except Refused as e:
        print(f"e5_check {a.cmd}: REFUSED: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
