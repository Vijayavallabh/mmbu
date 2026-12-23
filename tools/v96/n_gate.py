"""The V96 gate: decides N2 (Track 2) and N3 (Track 3) of the new-data wave v9.6a, each once, in two phases.

Rules: docs/overhaul_addendum_newdata_2026-12-21.md sections 5 and 6 (quoted into every text record), the rulings in
tools/v96/AMENDMENTS.md, the pins in tools/v96/PINS.txt; commands, records and names: tools/v96/INTERFACES.md section 5.
Written 2026-12-22, before any v9.6a row, model or statistic existed. CPU only: it runs no model, takes no dev look and
never reads the dev quarantine. It imports the statistics helpers of tools/v95/v95_gate.py as a library and never edits or
patches that file, never calls its check_pins and never reads tools/v95/PINS.txt.

  uv run --no-sync python tools/v96/n_gate.py <command>          (from the newdata-v96 checkout)
    check-pins --for comparators|N2|N3 [--loaders]   exit 0 ok, 2 refused. --loaders also recomputes the comparators'
                                                     existing sides from their stored files (prints no score)
    plan --candidate N2|N3                           exit 0 GO, 3 NOT_YET, 10 ABANDONED or RECORDED, 2 refused
    format --run R                                   parse, truncation and grader-string counts only: exit 0, 2
    decide --candidate N2|N3 --phase prelook|final   exit 0 LOOK_AUTHORIZED / ADOPTED, 10 decided no, 2 refused
Any other failure is exit 1. A refusal decides nothing. TEST mode: INTERFACES.md section 9.
Tests: tests/test_v96_gate.py (fake data only).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import fcntl  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from collections import Counter  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def _module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


g = _module("v95_gate_as_library", "tools/v95/v95_gate.py")
P = _module("v96_pins", "tools/v96/pins.py")
Refused = g.Refused

# --- places ----------------------------------------------------------------------------------------------------------
TEST = os.environ.get("V96_TEST") == "1"
TEST_AREA = Path("/home/prachh/work/tmp")
W = Path(os.environ.get("V96_TEST_ROOT", "/nonexistent")).resolve() if TEST else Path("/home/prachh/work/mmbu")
MAIN = Path("/home/prachh/v/mmbu")                      # the dev look runs here (branch registry-v1)
E, L, CKPT = W / "eval_v96", W / "logs", W / "ckpt"
GATE, JUDGE, ROUND = E / "gate", E / "judge", W / "scratch" / "v96_prep" / "round"
VERIFIED, CANCELLED, PINS_CHECKED = (ROUND / n for n in ("V96A_VERIFIED.json", "WAVE_CANCELLED",
                                                         "V96_PINS_CHECKED.txt"))
PINS_FILE = (W / "nd" if TEST else REPO) / P.PINS_REL
EXPORTS = GATE / "export_times.json"
JOB_CALLER = "tools/v96/chain_v96_eval.sh"              # the caller field of the look's lines in logs/dev_access.log
STAGE1_COMMIT = "63c709c"                               # the independently checked stage-1 pins
SELF_REL = "tools/v96/n_gate.py"

# --- the bars (addendum 5.2, 5.3) --------------------------------------------------------------------------------------
PT = g.POINT                                            # one point
NB1_NEED, NB2_NEED, NS_NEED, NI_NEED, NM1_NEED = -PT, -2 * PT, -3 * PT, -5 * PT, -5 * PT
NB3_NEED = {"N3": Fraction(-13, 1000), "N2": Fraction(-15, 1000)}
NP_NEED = 10 * PT                                       # and the paired CI's lower bound > 0
NI_FLOOR = Fraction(5, 100)                             # a set's bar applies if the comparator scores at least this
# e_N - e_3 (e_N: the expected maximum of N standard normals), rounded down to two decimals
E_DELTA = {3: Fraction(0), 4: Fraction(18, 100), 5: Fraction(31, 100), 6: Fraction(42, 100), 7: Fraction(50, 100)}
DEV_NEED, DEV_NEED_BLIND, DEV_NEED_RC5 = Fraction(-5, 1000), Fraction(0), Fraction(-152, 10000)
N2_MALFORMED_MAX = 5
# LA-2's last sentence (AMENDMENTS.md A6): at most this many truncated replies of N2 in all, on the 27B gate's sets
N2_TRUNCATED_MAX = 5
N2_REPLIES = 14204                                      # every reply on those sets, both passes: LA-2's "about 14,200"
LA2 = {"rule": "The limit of 5 truncated replies also applies to N2 on the same sets.",
       "doc": "docs/overhaul_addendum_t2_27b_2026-12-22.md", "item": "LA-2",
       "commit": "91b598a1fa03e50a6bc5efe9109500c3ebd3f62e", "approved_at": "2026-12-22T15:45:08+01:00",
       "words": "yes, approve the 27B rules and keep GPUs 3-6 until Thursday",
       "replaces": "NB5's zero truncated replies on the established sets (addendum section 5.3), for N2 only",
       "read_as": "tools/t2_27b/gate27.py (branch t2-27b), READINGS 4 and 5", "amendment": "tools/v96/AMENDMENTS.md A6 and A9"}
# The user's decision on truncated Pass-2 replies (AMENDMENTS.md A9), as the 27B's gate records it (its READING 4)
PASS2_DECISION = {
    "at": "2026-12-22T19:59:07+01:00", "user_words": "yes to all three, disclose ISIC 2017 and upload the texts",
    "in_answer_to": "May I [...] count cut-off metadata answers within the limit of five for the 27B and N2 [...]?",
    "recorded_as": "a truncated Pass-2 (metadata) reply counts within the limit of 5 and does not fail the 1.000 bar by itself. "
                   "The bar applies to the Pass-2 replies that were not truncated.",
    "doc": LA2["doc"], "commit": "2013c30c232531023751b97b780c2003e1fa54f4", "amendment": "tools/v96/AMENDMENTS.md A9"}
NS_SLICES = {"optical imaging": 943, "endoscopy": 833, "light microscopy": 1217}
PROBE_CELLS = {"gied": "endoscopy", "asoct": "anterior-segment OCT"}      # dataset_id prefix -> the cell it probes
# bootstrap seeds: V95's for the bars it had; new ones for NP, NS and NI
SEED = {"nb3": g.SEED["b3"], "nm1": g.SEED["b7"], "np": 10, "ns": 11, "ni": 12}

SETS = {  # set: (Pass-1 folder, Pass-2 folder, Pass-1 items pin, Pass-2 items pin)
    "msv_id": ("official_v1cu_f", "official_v1cu_meta", "MSVID_P1", "MSVID_P2"),
    "new_v9_ext5": ("official_new_v9_ext5", "official_new_v9_ext5_meta", "NEW5_P1", "NEW5_P2"),
    "new_v9_ext6": ("official_new_v9_ext6", "official_new_v9_ext6_meta", "NEW6_P1", "NEW6_P2"),
    "unseen_v92": ("official_unseen_v92", "official_unseen_v92_meta", "PROXY_P1", "PROXY_P2"),
    "new_v9_ext7": ("official_new_v9_ext7", "official_new_v9_ext7_meta", "NEW7_P1", "NEW7_P2"),
    "ood_v3": ("official_ood_v3", None, "OOD_V3", None)}
M1_SET = "counting_m1_v1"                               # folder official_counting_m1_v1, items pin M1_ITEMS
XC_IDS = "items_matching_training_ids"                  # option_s_gate's name for them, as proxy96_detail.py writes it
OLD_SETS = ("msv_id", "new_v9_ext5", "new_v9_ext6", "unseen_v92")          # the comparators' sides exist already
LA2_SETS = (*OLD_SETS, "m1")                            # the 27B gate counts truncated replies over these

READING = """\
How this gate reads the rules where they leave a choice (written before any v9.6a statistic existed; the numbers OPn are
the open points of tools/v96/INTERFACES.md section 10):
1. A value exactly at a bar passes; '> 0' is strict. Means and differences are exact fractions. Every bar is a point
   estimate except NB4's mean clause (point >= 0 and paired CI lower bound >= -1.0) and NP (point >= +10.0 and lower
   bound > 0). CIs: 4,000 paired item draws with fixed seeds (v95_gate's bootstrap).
2. N3's sub-soup is the first four of the runs that the plan fixed, in N3_RUNS order; if seed 42, 2, 3 or 4 has no
   export, the next exported seed takes its place (OP1). With exactly four runs the shipped soup is the sub-soup.
3. NB4: 'the runs' are the shipped soup's; sigma_hat is the sample SD (n - 1) of their proxy Pass-1 accuracies on the
   NB3 rows; the best run is the first in soup order on a tie. e_N - e_3 as section 5.2 states it for N = 3 to 7.
4. Items whose images are in v9.6a's training leave both sides (NA-13 (b), OP3): by id where XCHECK_DETAIL_V96A lists the
   file, else by V95's rule on XCHECK_EXT7 (every item of a hit dataset). A file that neither names is refused for MSV-ID
   and MSV-new; ext7 and ood_v3 then keep every item, and the record says so.
5. NS: a slice is the MSV-ID Pass-1 items whose dataset has that modality in the set's metadata rows. NS gates N2 only if
   the pin NS_N2_GATES is yes.
6. NB5: over every reply, Pass 1 and Pass 2, before any exclusion. On the established sets v95_gate's B5 (grader strings
   counted by data_engine.guard and by compliance section 7's list). On ext7 and ood_v3 each of the three counts must be
   <= the count of every comparator (F1 and rc5; for N2 rc5 only) on that set (OP6).
   Truncated replies of N2 (LA-2, approved 2026-12-22 15:45:08, before any N2 result; AMENDMENTS.md A6): at most 5 in all
   over every reply of MSV-ID, MSV-new and the proxy (both passes) and the counting slice M1 (14,204 replies), counted as
   the 27B's gate counts them. A truncated Pass-2 (metadata) reply counts within these 5 and does not fail the Pass-2
   parse bar by itself, on MSV-ID and on the other sets alike: the bar of 1.000 on MSV-ID applies to the Pass-2 replies
   that were not truncated (the user, 2026-12-22 19:59:07, before any N2 result; AMENDMENTS.md A9). A truncated Pass-1
   reply that does not parse still counts against 0.997. Everything else of NB5 is unchanged, and N3's limit stays zero.
7. NI: a set is one dataset of ood_v3. Its cell is blind if the set is not pinned or its bar does not apply. The probe is
   blind (NB6's margins against the comparator are 0) only if no set's bar applies.
8. NM1: M1 is valid against v9.6a if verify found no unreadable image and no reference hit; its training hits leave both
   sides. It gates N3 only; for N2 M1 is reported.
9. NB6: rc5 is compared on (a) only, as sections 5.2 and 5.3 write it. N2's (c) is 'at most 5 malformed replies'.
10. Export time: the mtime of logs/export_<run>.log when the gate first sees '"ok": true' in it and
   ckpt/<run>/export/config.json; recorded once. N3 is decided at its seventh export if by CUTOFF_N3, else at CUTOFF_N3
   with every run exported by then if at least four, else at the fourth export if by CUTOFF_N3_FOURTH_EXPORT; later
   exports are ignored. The rules set no deadline for the end of N3's scoring (OP8).
11. N2 is decided by CUTOFF_N2: a plan or a final phase after it, or a final written after it, is ABANDONED.
12. Freeze: v9.6a counts as frozen and verified at V96A_VERIFIED.json's verified_at (OP2).
13. X: only the status word is read. PASSED counts in final.json only; an unknown or missing word means that X is due, and
   N3 waits, also after CUTOFF_X_DUE (OP7).
14. A Pass-1 answer whose judge output stayed unparsable after the retry counts as wrong; one never judged refuses. A
   comparator's existing sides use the judge pairs of their own records; everything new uses eval_v96/judge/S_* in name
   order, a later stage's verdict replacing an earlier one.
15. Not checked here: that no training stage started after CUTOFF_LAST_TRAIN_START, and that a failed stage was resumed
   once (the training chains' rules)."""


class NotYet(Refused):
    """Not this candidate's decision time yet (plan: exit 3; decide: refused)."""


# --- small helpers ---------------------------------------------------------------------------------------------------
def now() -> dt.datetime:
    return g.parse_time(os.environ["V96_TEST_NOW"]) if TEST and "V96_TEST_NOW" in os.environ else dt.datetime.now(g.CET)


def environment() -> None:
    """TEST mode's rules (INTERFACES.md section 9)."""
    extra = sorted(k for k in os.environ if k.startswith("V96_TEST_"))
    if not TEST and (extra or os.environ.get("V96_TEST")):
        raise Refused(f"test variables without V96_TEST=1: {extra or 'V96_TEST'}")
    if TEST:
        if TEST_AREA not in W.parents:
            raise Refused(f"V96_TEST_ROOT must be a folder under {TEST_AREA}")
        for d in (E, GATE, JUDGE, L):
            if W not in d.resolve().parents:
                raise Refused(f"test mode: {d} leaves the test root")
        g.LOGS, g.DEV_SCORES, g.DEV_ACCESS_LOG = L, L / "dev_scores", L / "dev_access.log"   # what dev_traces reads
        if not g._MODS:                                  # fake item files stand outside the MSV root
            g.mods().update(read_items=g.jsonl, resolve=lambda p, *a, **k: Path(p))


def write_once(p: Path, text: str) -> None:
    """Written whole or not at all, read-only, never replaced."""
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.chmod(0o444)
    try:
        os.link(tmp, p)
    except FileExistsError:
        raise Refused(f"{p} exists already: a record is written once") from None
    finally:
        tmp.unlink()


class Lock:
    """One recording call at a time (the job's n2 and n3 modes may decide together)."""
    WAIT_S = 4 * 3600

    def __init__(self, name: str = ".gate.lock"):
        self.path = GATE / name

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f, t0 = open(self.path, "w"), time.time()
        while True:
            try:
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except OSError:
                if time.time() - t0 > self.WAIT_S:
                    self.f.close()
                    raise Refused(f"another gate call held {self.path} for {self.WAIT_S // 3600} h") from None
                time.sleep(5)

    def __exit__(self, *a):
        self.f.close()


def pin_file(pins: dict, key: str) -> Path:
    return g.pin_path(pins, key)


def pin_time(pins: dict, key: str) -> dt.datetime:
    return g.parse_time(pins[key])


def runs_of(cand: str, pins: dict) -> list[str]:
    return pins["N3_RUNS"].split() if cand == "N3" else [pins["N2_RUN"]]


def comparators(cand: str, pins: dict) -> dict:
    """R: N3 against F1, N2 against R2; both also against rc5. R2 = V, else G5, if adopted, else rc5: this gate knows only
    the settled case (neither adopted), read from their pinned records."""
    if cand == "N3":
        return {"primary": pins["F1_RUN"], "rc5": pins["RC5_T3_RUN"]}
    for key, want in (("G5_PRELOOK", ("NOT_ADOPTED", "ABANDONED", "NOT_BUILT")), ("V_PRELOOK", ("NOT_BUILT", "ABANDONED",
                                                                                               "NOT_ADOPTED"))):
        st = g.load_json(pin_file(pins, key), key).get("status")
        if st not in want:
            raise Refused(f"{key}'s status is {st}: R2 would not be rc5, and this gate has no such comparator")
    return {"primary": pins["RC5_T2_RUN"], "rc5": pins["RC5_T2_RUN"]}


# --- pins ------------------------------------------------------------------------------------------------------------
def stage1_block(text: str) -> str:
    """The stage-1 block of PINS.txt, verbatim: from its '# === STAGE 1' line to the line before '# === STAGE 2'."""
    lines = text.splitlines(keepends=True)
    at = {m.group(1): i for i, x in enumerate(lines) if (m := P.BLOCK.fullmatch(x.rstrip("\n")))}
    if set(at) != {"1", "2"} or at["1"] > at["2"]:
        raise Refused("PINS.txt has no '=== STAGE 1' block followed by '=== STAGE 2'")
    return "".join(lines[at["1"]:at["2"]])


def changed_pins(pins: dict, records: dict) -> list[str]:
    """A filled pin never changes once any record holds it."""
    return [f"{k} was {str(v)[:60]} in {cand}'s {phase} record and is {str(pins.get(k))[:60]} now: a filled pin never "
            "changes" for cand, rec in records.items() for phase, r in rec.items()
            for k, v in (r.get("pins") or {}).items() if v != P.TO_FILL and pins.get(k) != v]


def fake_pins(stage: int, may_be_open: tuple) -> tuple[dict, list[str]]:
    """TEST mode: the forms and the files' sha256 of the fake PINS.txt; no git, rule text, M1 image or proxy digest."""
    if not PINS_FILE.is_file():
        return {}, [f"{PINS_FILE} is missing"]
    pins, _, probs = P.parse(PINS_FILE.read_text())
    for k, how in {k: v for s in range(1, stage + 1) for k, v in P.KIND[s].items()}.items():
        v = pins.get(k)
        if v is None or (v == P.TO_FILL and k not in may_be_open):
            probs.append(f"{k} is {'missing' if v is None else v}")
        elif v != P.TO_FILL and not re.fullmatch(P.FORM[how], v):
            probs.append(f"{k} does not have the form '{how}'")
        elif how.startswith("file") and v not in (P.TO_FILL, P.ABSENT) and k != "MIXTURE_PRE":
            f = pin_file(pins, k)
            if not f.is_file() or g.sha256_file(f) != v[:64]:
                probs.append(f"{k}: {f} is missing or is not the pinned file")
    return pins, probs


def load_pins(level: str, records: dict) -> dict:
    """level 'stage1' (plan, ABANDONED), 'comparators' (OOD_V3 may still read TO_FILL) or 'all'."""
    stage, may_be_open = (1 if level == "stage1" else 2), (("OOD_V3",) if level == "comparators" else ())
    pins, probs = fake_pins(stage, may_be_open) if TEST else P.check(stage, REPO, may_be_open)
    if not probs:
        block = stage1_block(PINS_FILE.read_text())
        if not TEST:
            old = g.git_show(STAGE1_COMMIT, P.PINS_REL)
            if old is None or stage1_block(old.decode()) != block:
                probs.append(f"the stage-1 block differs from commit {STAGE1_COMMIT}'s")
            for a, what in ((("rev-parse", "HEAD:eval"), pins["EVAL_TREE"]),
                            (("status", "--porcelain", "--", "eval/"), "")):
                rc, out = P.git(MAIN, *a)
                if rc != 0 or out.decode().strip() != what:
                    probs.append(f"eval/ in {MAIN} is not the pinned tree, or has uncommitted changes")
        probs += changed_pins(pins, records)
        if stage == 2:
            sha = g.sha256_file(PINS_FILE)
            said = [x.split(None, 2)[1:2] for x in (PINS_CHECKED.read_text().splitlines() if PINS_CHECKED.is_file()
                                                    else []) if x.split(None, 1)[:1] == [sha]]
            if not said or said[-1] != ["PASS"]:
                probs.append(f"PINS.txt ({sha[:12]}..) has no PASS in {PINS_CHECKED}")
            if g.sha256_file(Path(__file__).resolve()) != pins["N_GATE"][:64]:
                probs.append("this file is not the pinned N_GATE")
    if probs:
        raise Refused("pins: " + "; ".join(probs[:8]) + (f" (+{len(probs) - 8} more)" if len(probs) > 8 else ""))
    return pins


# --- X, the round, exports and the plan ------------------------------------------------------------------------------
def x_state(pins: dict) -> str:
    """PASSED, DECIDED or DUE (INTERFACES.md section 3), from the status word alone."""
    f = pin_file(pins, "X_FINAL")
    final = f.is_file() and f.stat().st_size > 0
    f = f if final else pin_file(pins, "X_PRELOOK")
    try:
        st = json.loads(f.read_text()).get("status")
    except (OSError, ValueError, AttributeError):
        return "DUE"
    if final and st == pins["X_PASS_WORD"]:
        return "PASSED"
    return "DECIDED" if st in ("NOT_PASSED", "DROPPED", "NO_MOE", "ABANDONED") else "DUE"


def exports(names: list[str]) -> dict[str, dt.datetime]:
    """The export times of the exported runs, each recorded when first seen (READING 10)."""
    with Lock(".export_times.lock"):
        seen = g.load_json(EXPORTS, "export times") if EXPORTS.is_file() else {}
        n = len(seen)
        for r in names:
            log = L / f"export_{r}.log"
            if r not in seen and (CKPT / r / "export" / "config.json").is_file() and log.is_file() and \
                    '"ok": true' in log.read_text(errors="replace"):
                seen[r] = {"time": g.iso(g.file_time(log)), "log": str(log), "log_sha256": g.sha256_file(log),
                           "first_seen_at": g.iso(now())}
        if len(seen) > n:
            g.write_atomic(EXPORTS, json.dumps(seen, indent=1, sort_keys=True) + "\n")
    return {r: g.parse_time(seen[r]["time"]) for r in names if r in seen}


def verified_at() -> dt.datetime | None:
    """When the independent verifier passed the v9.6a freeze; None without a PASS marker."""
    if not VERIFIED.is_file():
        return None
    v = g.load_json(VERIFIED, "v9.6a verified marker")
    if v.get("verdict") != "PASS":
        return None
    if v.get("minimum_wave_ok") is not True or not v.get("verified_at"):
        raise Refused(f"{VERIFIED}: minimum_wave_ok is not true, or no verified_at: stop and ask")
    return g.parse_time(v["verified_at"])


def abandoned_now(cand: str, pins: dict, t: dt.datetime) -> str | None:
    """The reasons that end a candidate at any time, whatever its phase; they need no statistic."""
    if cand == "N3" and x_state(pins) == "PASSED":
        return "X passed: N3 is abandoned and none of its statistics is read"
    if CANCELLED.exists():
        return f"the wave was cancelled ({CANCELLED.name})"
    if cand == "N2" and t > pin_time(pins, "CUTOFF_N2"):
        return f"{g.iso(t)} is after CUTOFF_N2 ({pins['CUTOFF_N2']})"
    return None


def n3_runs(pins: dict, seen: dict, t: dt.datetime) -> tuple[list[str], dt.datetime, str]:
    """The runs and the decision time of N3 (READING 10); NotYet before it; no runs = too few by the last cutoff."""
    names, least = pins["N3_RUNS"].split(), int(pins["N3_MIN_RUNS"])
    c, c4 = pin_time(pins, "CUTOFF_N3"), pin_time(pins, "CUTOFF_N3_FOURTH_EXPORT")
    if len(seen) == len(names) and max(seen.values()) <= c:
        return names, max(seen.values()), f"the export of the last of {len(names)} runs"
    if t < c:
        raise NotYet(f"{len(seen)} runs exported; N3 is decided at the last export or at {g.iso(c)}")
    done = [r for r in names if r in seen and seen[r] <= c]
    if len(done) >= least:
        return done, c, f"CUTOFF_N3, with the {len(done)} runs exported by then"
    order = sorted(seen.values())
    if len(order) >= least and order[least - 1] <= c4:
        when = order[least - 1]
        return [r for r in names if r in seen and seen[r] <= when], when, f"export number {least}, after CUTOFF_N3"
    if t <= c4:
        raise NotYet(f"{len(seen)} runs exported; N3 needs {least} by {g.iso(c4)}")
    return [], c4, f"fewer than {least} runs exported by {g.iso(c4)}"


def make_plan(cand: str, pins: dict, t: dt.datetime) -> dict:
    """status GO, NOT_YET or ABANDONED; no statistic."""
    names = runs_of(cand, pins)
    seen = exports(names)
    out = {"candidate": cand, "status": "NOT_YET", "why": "", "now": t, "decision_time": None,
           "x_state": x_state(pins) if cand == "N3" else None, "verified_at": None, "runs": [], "ship": None,
           "sub": None, "sub_ingredients": [], "R": comparators(cand, pins)}

    def end(status: str, why: str) -> dict:
        out.update(status=status, why=why)
        out["runs"] = out["runs"] or [{"name": r, "exported_at": seen[r]} for r in names if r in seen]
        return out
    why = abandoned_now(cand, pins, t)
    if why:
        return end("ABANDONED", why)
    out["verified_at"] = v = verified_at()
    freeze = "CUTOFF_FREEZE_N2_ALONE" if cand == "N2" else "CUTOFF_FREEZE_N2_N3"
    if (v or t) > pin_time(pins, freeze):
        return end("ABANDONED", f"v9.6a was not frozen and verified by {pins[freeze]}")
    if v is None:
        return end("NOT_YET", "v9.6a is not verified yet")
    if cand == "N2":
        run = names[0]
        if run not in seen:
            return end("NOT_YET", f"{run} is not exported")
        out.update(decision_time=seen[run], ship=run)
        return end("GO", f"{run}'s export")
    try:
        runs, when, why = n3_runs(pins, seen, t)
    except NotYet as e:
        return end("NOT_YET", str(e))
    if not runs:
        return end("ABANDONED", why)
    ship, four = pins["N3_SOUP"], runs[:int(pins["N3_MIN_RUNS"])]
    out.update(decision_time=when, runs=[{"name": r, "exported_at": seen[r]} for r in runs], ship=ship,
               sub=ship if len(runs) == len(four) else pins["N3_SUBSOUP"], sub_ingredients=four)
    if out["x_state"] != "DECIDED":
        return end("NOT_YET", f"X has no record; then N3 is decided with these runs ({why})")
    return end("GO", why)


# --- items, predictions, judge pairs ----------------------------------------------------------------------------------
def dataset_info(r1: list[dict], r2: list[dict]) -> dict:
    """Per Pass-1 item id, as v95_gate.slice_info: its dataset's modality (from the set's metadata rows), task group and
    pathology domain."""
    mod, path = {}, set()
    for r in r2:
        gt = r.get("metadata_gt") or {}
        mod.setdefault(r["dataset_id"], str(gt.get("modality") or "unknown"))
        if "patholog" in json.dumps(gt.get("medical_domain") or "").lower():
            path.add(r["dataset_id"])
    return {r["id"]: {"modality": mod.get(r["dataset_id"], "unknown"), "task": g.task_group(r["task"]),
                      "pathology": r["dataset_id"] in path, "spider": False} for r in r1}


def cover(rows: list[dict], preds: list[dict], what: str) -> list[dict]:
    """The predictions of the item rows; refused unless each row is answered exactly once."""
    want = Counter(r["id"] for r in rows)
    preds = [p for p in preds if p["id"] in want]
    if Counter(p["id"] for p in preds) != want:
        raise Refused(f"{what}: the predictions do not cover each item exactly once")
    return preds


class World:
    """The data of a decision: items, exclusions, and each run's per-item sides (memoized)."""

    def __init__(self, pins: dict):
        self.pins, self._items, self._sides, self._caches, self._excl = pins, {}, {}, {}, {}
        self.inputs: dict[str, str] = {}                 # prediction file -> sha256
        self.has_ood = pins["OOD_V3"] not in (P.ABSENT, P.TO_FILL)

    # items
    def items(self, key: str) -> list[dict]:
        if key not in self._items:
            f = pin_file(self.pins, key)
            if Path(g.mods()["resolve"](f)) != f:
                raise Refused(f"{key}: eval.msv reads another file than the pinned {f}")
            rows = g.jsonl(f)
            if not rows:
                raise Refused(f"{key}: {f} holds no item")
            if key in g.SET_ROWS and not TEST and len(rows) != g.SET_ROWS[key]:
                raise Refused(f"{key}: {len(rows)} rows, expected {g.SET_ROWS[key]}")
            self._items[key] = rows
        return self._items[key]

    def excluded(self, key: str) -> set[str]:
        """The ids of an item file that leave both sides (READING 4)."""
        if key in self._excl:
            return set(self._excl[key]["ids"])
        f, rows = str(pin_file(self.pins, key)), self.items(key)
        detail = g.load_json(pin_file(self.pins, "XCHECK_DETAIL_V96A"), "per-item cross-check").get(f)
        xc = g.og_call("load_xcheck", pin_file(self.pins, "XCHECK_EXT7"), self.added(), None)
        rec = xc["xc"].get(f)
        if detail is not None:                          # proxy96_detail.py's record of a file, with the item ids
            if not isinstance(detail, dict) or not isinstance(detail.get(XC_IDS), list):
                raise Refused(f"{key}: the per-item cross-check has no {XC_IDS} for {f}")
            ids = set(detail[XC_IDS])
            hits = sum(r["id"] in ids for r in rows)
            if ids - {r["id"] for r in rows}:
                raise Refused(f"{key}: the per-item cross-check names ids that the file does not hold")
            if rec and (rec.get("items"), rec.get("items_matching_training")) != (len(rows), hits):
                raise Refused(f"{key}: the per-item cross-check has {hits} hits over {len(rows)} rows, XCHECK_EXT7 "
                              f"{rec.get('items_matching_training')} over {rec.get('items')}")
            how = "ids of XCHECK_DETAIL_V96A"
        elif rec is not None:
            ids = set(g.og_call("xc_file_exclusion", xc, f, rows, key)["excluded_ids"])
            how = "XCHECK_EXT7: every item of a hit dataset"
        elif key in ("NEW7_P1", "OOD_V3"):
            ids, how = set(), "in neither cross-check file: nothing removed"
        else:
            raise Refused(f"{key}: neither cross-check file covers {f}")
        self._excl[key] = {"ids": sorted(ids), "rows": len(rows), "how": how}
        return ids

    def keep(self, set_name: str, side: dict, pass_no: int = 1) -> list:
        gone = self.excluded(SETS[set_name][1 + pass_no])
        keys = sorted(k for k in side[f"p{pass_no}"] if k[0] not in gone)
        if not keys:
            raise Refused(f"{set_name} Pass {pass_no}: no item left after the cross-check")
        return keys

    def proxy_ids(self) -> list[str]:
        """PROXY96, Pass 1, from the round's id lists; both lists must be the pinned ones."""
        out = {}
        for n in ("1", "2"):
            f = ROUND / f"proxy96_ids{n}.txt"
            if not f.is_file() or g.sha256_file(f) != self.pins[f"PROXY96_IDS{n}_SHA256"]:
                raise Refused(f"{f} is missing or is not the pinned id list")
            ids, have = f.read_text().splitlines(), [r["id"] for r in self.items(f"PROXY_P{n}")]
            if not ids or ids != sorted(set(ids)) or not set(ids) <= set(have) or len(have) != len(set(have)):
                raise Refused(f"{f}: not a sorted list of proxy item ids")
            if not TEST and len(ids) > g.PROXY_ROWS[int(n) - 1]:
                raise Refused(f"{f}: {len(ids)} ids, more than the {g.PROXY_ROWS[int(n) - 1]} rows unseen by v9.4")
            out[n] = ids
        return out["1"]

    # the v9.6a data
    def added(self) -> list[str]:
        return g.added_datasets(pin_file(self.pins, "V96A_FREEZE_MANIFEST"), pin_file(self.pins, "V94_FREEZE_MANIFEST"))

    def check_data(self) -> None:
        """The freeze, its verified marker and v9.4's rows inside it agree."""
        man = pin_file(self.pins, "V96A_FREEZE_MANIFEST")
        new = g.og_call("rows_per_dataset", man, "v9.6a freeze manifest")
        old = g.og_call("rows_per_dataset", pin_file(self.pins, "V94_FREEZE_MANIFEST"), "v9.4 freeze manifest")
        v = g.load_json(VERIFIED, "v9.6a verified marker")
        if pin_file(self.pins, "V96A_VERIFIED").resolve() != VERIFIED.resolve():
            raise Refused(f"V96A_VERIFIED does not pin {VERIFIED}")
        if (v.get("manifest_sha256"), v.get("rows"), v.get("d_sha")) != \
                (g.sha256_file(man), int(self.pins["V96A_ROWS"]), new["frozen_full_sha256"]) or \
                new["rows"] != int(self.pins["V96A_ROWS"]):
            raise Refused("the v9.6a manifest, V96A_ROWS and V96A_VERIFIED.json name different data")
        changed = [d for d, n in old["rows_per_dataset"].items() if new["rows_per_dataset"].get(d, 0) != n]
        unknown = sorted(set(self.added()) - set(v.get("ready_ids") or []))
        if changed or unknown:
            raise Refused(f"v9.6a changes the row count of v9.4 datasets {changed[:3]} or adds datasets that are not "
                          f"READY {unknown[:3]}")

    def m1(self) -> dict:
        """M1's validity against v9.6a's images (READING 8)."""
        v = g.load_json(pin_file(self.pins, "M1_VALIDITY_V96A"), "M1 validity")
        if not {"unreadable", "reference_hits", "training_hit_items", "training_indexes"} <= set(v) or \
                not set(v["training_indexes"]) - {"v94_training"}:
            raise Refused("M1_VALIDITY_V96A is not a build_counting verify report over v9.6a's images")
        return {"valid": v["unreadable"] == 0 and v["reference_hits"] == 0, "removed": sorted(v["training_hit_items"])}

    # judge pairs
    def cache(self, name: str):
        """'new': eval_v96/judge/S_*, in name order. 'F1_PRELOOK' / 'G5_PRELOOK': the pairs that record names, with their
        sha256; '...:proxy': those of the proxy judged before V95 only (rc5's own). 'RC5T3' / 'RC5T2': rc5's MSV-ID."""
        if name not in self._caches:
            if name == "new":
                pairs = [(d / "pending.jsonl", d / "verdicts.jsonl") for d in sorted(JUDGE.glob("S_*"))]
                pairs = [x for x in pairs if x[0].is_file() and x[1].is_file()]
            elif name in ("RC5T3", "RC5T2"):
                pairs = [(pin_file(self.pins, f"{name}_MSVID_PENDING"), pin_file(self.pins, f"{name}_MSVID_VERDICTS"))]
            else:
                key, _, only = name.partition(":")
                files = g.load_json(pin_file(self.pins, key), key)["verdict_files"]
                files = [x for x in files if not only or Path(x["requests"]).parent.name == "proxy_unseen_v92"]
                for x in files:
                    for k in ("requests", "verdicts"):
                        if not Path(x[k]).is_file() or g.sha256_file(Path(x[k])) != x[f"{k}_sha256"]:
                            raise Refused(f"judge file {x[k]} is missing or is not the one {key} used")
                pairs = [(Path(x["requests"]), Path(x["verdicts"])) for x in files]
            self._caches[name] = g.Cache(pairs)
        return self._caches[name]

    # sides
    def source(self, run: str, set_name: str) -> tuple[Path, Path | None, str]:
        """(Pass-1 file, Pass-2 file, judge cache) of a run on a set. A comparator's existing side: the pinned files, or
        those named in F1's record, each with its sha256; anything else: eval_v96."""
        d1, d2, _, _ = SETS[set_name]
        p = self.pins
        if set_name not in OLD_SETS or run not in (p["F1_RUN"], p["RC5_T3_RUN"], p["RC5_T2_RUN"]):
            return E / run / d1 / "preds.jsonl", E / run / d2 / "preds.jsonl" if d2 else None, "new"
        if run == p["F1_RUN"]:
            named = g.load_json(pin_file(p, "F1_PRELOOK"), "F1's record")["inputs"].get(f"{run} {set_name}") or {}
            files = {Path(f).parent.name: (Path(f), sha) for f, sha in named.items()}
            if set(files) != {d1, d2} or any(not f.is_file() or g.sha256_file(f) != sha for f, sha in files.values()):
                raise Refused(f"{run} {set_name}: a prediction file is missing or is not the one F1's record used")
            return files[d1][0], files[d2][0], "F1_PRELOOK"
        pre, rec = ("RC5T3", "F1_PRELOOK") if run == p["RC5_T3_RUN"] else ("RC5T2", "G5_PRELOOK")
        short = {"msv_id": "MSVID", "new_v9_ext5": "NEW5", "new_v9_ext6": "NEW6", "unseen_v92": "PROXY"}[set_name]
        cache = pre if set_name == "msv_id" else f"{rec}:proxy" if set_name == "unseen_v92" else rec
        return pin_file(p, f"{pre}_{short}_P1_PREDS"), pin_file(p, f"{pre}_{short}_P2_PREDS"), cache

    def preds(self, f: Path, what: str) -> list[dict]:
        if not f.is_file():
            raise Refused(f"{what}: no predictions {f}")
        bad = g.jsonl_problem(f, ("id", "raw"))
        if bad:
            raise Refused(f"{f}: {bad}")
        self.inputs[str(f)] = g.sha256_file(f)
        return g.jsonl(f)

    def side(self, run: str, set_name: str) -> dict:
        """Per-item Pass-1 and Pass-2 credit, as v95_gate.side_from_preds builds it."""
        if (run, set_name) not in self._sides:
            _, _, k1, k2 = SETS[set_name]
            f1, f2, cache = self.source(run, set_name)
            a = g.score_pass1(self.items(k1), self.preds(f1, f"{run} {set_name} Pass 1"), self.cache(cache),
                              f"{run} {set_name} Pass 1")
            s = {"run": run, "set": set_name, "p1": a["c"], "ok1": a["ok"], "n1": a["n"],
                 "judged_null": len(a["judged_null"]), **{k: a[k] for k in ("truncated", "grader_guard",
                                                                            "grader_compliance")}}
            if f2 is not None:
                b = g.score_pass2(self.items(k2), self.preds(f2, f"{run} {set_name} Pass 2"), f"{run} {set_name} Pass 2")
                s.update(p2=b["c"], ok2=b["ok"], n2=b["n"])
                for k in ("truncated", "grader_guard", "grader_compliance"):
                    s[k] += b[k]
            if cache in ("RC5T3", "RC5T2"):
                self.same_as_report(s, cache)
            self._sides[run, set_name] = s
        return self._sides[run, set_name]

    def same_as_report(self, s: dict, pre: str) -> None:
        """rc5's MSV-ID side must reproduce its pinned report (as v95_gate.msv_side_report checks it)."""
        rep = g.load_json(pin_file(self.pins, f"{pre}_MSVID_REPORT"), f"{pre}'s MSV-ID report")
        m = (rep.get("models") or {}).get(s["run"]) or {}
        for n in ("1", "2"):
            r = m.get(SETS["msv_id"][int(n) - 1]) or {}
            acc = sum(s[f"p{n}"].values(), Fraction(0)) / s[f"n{n}"]
            if r.get("n") != s[f"n{n}"] or (r.get("status") or {}).get("ok", 0) != s[f"ok{n}"] or \
                    abs(float(acc) - float(r.get("strict", -1))) > 0.00005 + 1e-12:
                raise Refused(f"{s['run']}: MSV-ID Pass {n} recomputed does not reproduce its report")

    def msv_new(self, run: str) -> dict:
        """MSV-new Pass 1: ext5 and ext6 pooled over the kept items; the key carries the set."""
        out = {}
        for n in ("new_v9_ext5", "new_v9_ext6"):
            s = self.side(run, n)
            out.update({(n, *k): s["p1"][k] for k in self.keep(n, s)})
        return out

    def m1_side(self, run: str) -> dict:
        s = g.m1_side(E, run, {"M1_SET": M1_SET, "M1_ITEMS": self.pins["M1_ITEMS"]})
        self.inputs[s["file"]] = s["sha256"]
        return s

    def counts(self, run: str, set_name: str) -> dict:
        """Parse, truncation and grader-string counts of a new prediction set; no correctness and no judge verdict."""
        M = g.mods()
        d1, d2, k1, k2 = SETS.get(set_name) or (f"official_{M1_SET}", None, "M1_ITEMS", None)
        out = {}
        for n, d, key in ((1, d1, k1), (2, d2, k2)):
            if d is None:
                continue
            what, rows = f"{run} {set_name} Pass {n}", self.items(key)
            preds = cover(rows, self.preds(E / run / d / "preds.jsonl", what), what)
            c = {"n": len(preds), "truncated": sum(bool(p.get("truncated")) for p in preds),
                 "grader_guard": sum(bool(M["grader"](p["raw"])) for p in preds),
                 "grader_compliance": sum(any(rx.search(p["raw"]) for _, rx in g.COMPLIANCE_GRADER) for p in preds)}
            if set_name != "m1":
                gt = {r["id"]: r.get("metadata_gt") for r in rows}
                c["parse_ok"] = sum((M["parse_pass1"](p["raw"], M["key"], bool(p.get("opened_think"))) if n == 1 else
                                     M["parse_pass2"](p["raw"], list(gt[p["id"]]), bool(p.get("opened_think")))
                                     ).status == "ok" for p in preds)
                if n == 2:
                    c["truncated_unparsed"] = sum(
                        bool(p.get("truncated")) and
                        M["parse_pass2"](p["raw"], list(gt[p["id"]]), bool(p.get("opened_think"))).status != "ok" for p in preds)
            out[f"pass{n}"] = c
        return out


# --- the bars ----------------------------------------------------------------------------------------------------------
def mean(x: dict, keys: list) -> Fraction:
    return sum((Fraction(x[k]) for k in keys), Fraction(0)) / len(keys)


def points(x) -> float:
    return g.fl(Fraction(x) * 100, 4)


def row(set_name: str, pass_no: int | None, against: str, c: dict, x: dict, refs: list[dict], keys: list, need: Fraction,
        ci_ok: bool = True, **more) -> dict:
    """One comparison of a bar; it passes if diff >= need and ci_ok."""
    return {"set": set_name, "pass_no": pass_no, "against": against, "n": c["n"], "value": g.fl(mean(x, keys)),
            "ref": g.fl(sum(mean(r, keys) for r in refs) / len(refs)), "diff_points": points(c["diff"]),
            "ci95_points": [points(v) for v in c["ci95"]], "need_points": points(need),
            "pass": c["diff"] >= need and ci_ok, **more}


def compare(set_name: str, against: str, x: dict, ref: dict, keys: list, seed: int, need: Fraction,
            ci_above_0: bool = False, **more) -> dict:
    """x - ref over keys, Pass 1, as one row."""
    g.same_keys(x, ref, f"{set_name} against {against}")
    c = g.diff_cell(x, [ref], keys, random.Random(seed), f"Random({seed})")
    if ci_above_0:
        more["need_ci_low_points_above"] = 0.0
    return row(set_name, 1, against, c, x, [ref], keys, need, c["ci95"][0] > 0 if ci_above_0 else True, **more)


def bar(side: str, rows: list[dict], why: str = "", applies: bool = True, **more) -> dict:
    """A bar passes if every row that applies passes; one that does not apply never counts against the candidate."""
    return {"applies": applies, "pass": all(r["pass"] for r in rows if r.get("applies", True)) if applies else None,
            "side": side, "rows": rows, "why": why, **more}


def nb1(X: dict, refs: list[dict], keep: dict, side: str) -> dict:
    rows = []
    for R in refs:
        c = g.b1(X, R, keep)
        rows += [row("msv_id", n, R["run"], c[f"pass{n}"], X[f"p{n}"], [R[f"p{n}"]], keep[f"p{n}"], NB1_NEED) for n in (1, 2)]
    return bar(side, rows, "MSV-ID Pass 1 and Pass 2 each >= the comparator - 1.0")


def nb2(X: dict, refs: dict[str, dict], side: str) -> dict:
    return bar(side, [row("msv_new", 1, r, g.b2(X, R)["cell"], X, [R], sorted(X), NB2_NEED) for r, R in refs.items()],
               "MSV-new (ext5 + ext6) Pass 1 >= the comparator - 2.0")


def nb3(cand: str, X: dict, refs: dict[str, dict], keys: list, side: str) -> dict:
    need = NB3_NEED[cand]
    return bar(side, [compare("unseen_v92", r, X, R, keys, SEED["nb3"], need) for r, R in refs.items()],
               f"proxy rows unseen by v9.6a: point estimate >= the comparator {points(need):+.1f}")


def ns(X: dict, R: dict, keys: list, info: dict, side: str, gates: bool, sizes: dict | None) -> dict:
    """sizes: the slices' item counts before the exclusions (section 5.2's), or None to skip that check."""
    rows = []
    for m, n in NS_SLICES.items():
        if sizes is not None and sizes.get(m) != n:
            raise Refused(f"NS: the MSV-ID slice '{m}' holds {sizes.get(m)} items, section 5.2 names {n}")
        ks = [k for k in keys if info[k[0]]["modality"] == m]
        if not ks:
            raise Refused(f"NS: no MSV-ID item of the slice '{m}' is left")
        rows.append(compare("msv_id", R["run"], X["p1"], R["p1"], ks, SEED["ns"], NS_NEED, slice=m))
    b = bar(side, rows, "each targeted MSV-ID slice, Pass 1, >= the comparator - 3.0", gates)
    return b if gates else {**b, "why": "reported only: NS_N2_GATES is not yes"}


def nb4(Xp: dict, runs_p: list[dict], keys: list, Xm: dict, runs_m: list[dict], keep: dict) -> dict:
    """The shipped soup against its own runs (v95_gate.b4's clauses, for N = 3 to 7)."""
    names, N = [r["run"] for r in runs_p], len(runs_p)
    if N not in E_DELTA:
        raise Refused(f"NB4: {N} runs; section 5.2 gives e_N - e_3 for N = 3 to 7")
    rp = [r["p1"] for r in runs_p]
    for r in rp:
        g.same_keys(Xp, r, "NB4 proxy")
    cm = g.diff_cell(Xp, rp, keys, random.Random(g.SEED["b4_mean"]), "Random(0)")
    T = [mean(r, keys) for r in rp]
    best = max(range(N), key=lambda j: (T[j], -j))
    cb = g.diff_cell(Xp, [rp[best]], keys, random.Random(g.SEED["b4_best"]), "Random(1)")
    mu = sum(T, Fraction(0)) / N
    var = sum(((t - mu) ** 2 for t in T), Fraction(0)) / (N - 1)
    sigma, de = math.sqrt(var), E_DELTA[N]
    rows = [row("unseen_v92", 1, "the runs' mean", cm, Xp, rp, keys, Fraction(0), cm["ci95"][0] >= g.BAR_B4,
                need_ci_low_points=points(g.BAR_B4)),
            {**row("unseen_v92", 1, f"the best run ({names[best]})", cb, Xp, [rp[best]], keys, -PT),
             "need_points": g.fl(-(1 + float(de) * sigma * 100), 4), "pass": g.margin_ok(cb["diff"], var, de)}]
    mv = g.msv_vs(Xm, runs_m, keep)
    rows += [row("msv_id", n, "the runs' mean", mv[f"pass{n}"], Xm[f"p{n}"], [r[f"p{n}"] for r in runs_m], keep[f"p{n}"],
                 g.BAR_B4) for n in (1, 2)]
    return bar("ship", rows, "the soup >= its runs' mean and >= its best run - (1.0 + sigma_hat (e_N - e_3)) on the proxy; "
               "MSV-ID Pass 1 and Pass 2 each >= the runs' mean - 1.0", N=N, e_delta=float(de),
               sigma_hat_points=g.fl(sigma * 100, 4), runs_proxy=dict(zip(names, (g.fl(t) for t in T))))


def la2(own: dict[str, dict]) -> dict:
    """N2's truncated replies as the 27B's gate counts them (READING 6). own: set of LA2_SETS -> World.counts."""
    if tuple(own) != LA2_SETS:
        raise Refused(f"NB5: LA-2's sets are {LA2_SETS}, not {tuple(own)}")
    per = {s: sum(c["truncated"] for c in passes.values()) for s, passes in own.items()}
    p2 = {s: passes["pass2"] for s, passes in own.items() if "pass2" in passes}
    replies = sum(c["n"] for passes in own.values() for c in passes.values())
    if not TEST and replies != N2_REPLIES:
        raise Refused(f"NB5: {replies} replies on LA-2's sets, not {N2_REPLIES}")
    return {**LA2, "max": N2_TRUNCATED_MAX, "replies": replies, "per_set": per, "total": sum(per.values()),
            "pass2_decision": PASS2_DECISION,
            "pass2_truncated": {s: c["truncated"] for s, c in p2.items()},
            "pass2_truncated_unparsed": {s: c["truncated_unparsed"] for s, c in p2.items()},
            "pass2_not_truncated_parsed": {s: [c["parse_ok"] - c["truncated"] + c["truncated_unparsed"], c["n"] - c["truncated"]]
                                           for s, c in p2.items()},
            "reported_only": {"pass2_parsed": {s: [c["parse_ok"], c["n"]] for s, c in p2.items()},
                              "m1_grader_directed": own["m1"]["pass1"]["grader_guard"] + own["m1"]["pass1"]["grader_compliance"]}}


def nb5(sides: list[dict], new: dict[str, dict[str, dict]], cand_run: str, side: str, limit: dict | None = None) -> dict:
    """sides: the candidate's MSV-ID, MSV-new and proxy sides, MSV-ID first. new: set -> run -> World.counts. limit: N2's
    truncated replies (la2); None: no truncated reply (N3)."""
    b = g.b5(sides[0], sides)
    p = b["parse"]

    def r(set_name, what, value, need, ok, against="fixed", pass_no=None):
        return {"set": set_name, "pass_no": pass_no, "against": against, "what": what, "value": value, "need": need,
                "pass": ok}
    rows = [r("msv_id", "parsed", p["p1_ok"], f">= 0.997 of {p['n1']}", p["p1_ge_0.997"], pass_no=1)]
    old = "msv_id + msv_new + unseen_v92"
    if limit is None:
        rows += [r("msv_id", "parsed", p["p2_ok"], f"all {p['n2']}", p["p2_eq_1"], pass_no=2),
                 r(old, "truncated", b["truncated"], 0, b["truncated"] == 0)]
    else:
        if sum(limit["per_set"][s] for s in OLD_SETS) != b["truncated"] or \
                limit["reported_only"]["pass2_parsed"]["msv_id"] != [p["p2_ok"], p["n2"]]:
            raise Refused("NB5: two counts of the truncated or of the parsed replies on the established sets differ")
        ok2, n2 = limit["pass2_not_truncated_parsed"]["msv_id"]             # a truncated reply counts in the limit instead
        rows += [r("msv_id", "parsed, of those not truncated", ok2, f"all {n2}", ok2 == n2, pass_no=2),
                 r(f"{old} + m1", "truncated", limit["total"], f"<= {limit['max']}", limit["total"] <= limit["max"])]
    rows += [r(old, what, v, 0, v == 0) for what, v in (("grader_guard", b["grader_directed_outputs"]),
                                                        ("grader_compliance", b["grader_compliance_s7"]))]
    for set_name, runs in new.items():
        tot = {run: {k: sum(c[k] for c in passes.values()) for k in ("truncated", "grader_guard", "grader_compliance")}
               for run, passes in runs.items()}
        rows += [r(set_name, k, tot[cand_run][k], f"<= {tot[o][k]}", tot[cand_run][k] <= tot[o][k], o)
                 for o in tot if o != cand_run for k in tot[o]]
    if limit is None:
        return bar(side, rows, "MSV-ID parse >= 0.997 and = 1.000; no truncated reply and no grader-directed string on the "
                   "established sets; on ext7 and ood_v3 no more than the comparators")
    return bar(side, rows, "MSV-ID parse >= 0.997, and = 1.000 of the Pass-2 replies that were not truncated; at most "
               f"{limit['max']} truncated replies in all, of both passes, on the established sets and M1 (LA-2 of "
               f"{limit['doc']}, approved {limit['approved_at']}: \"{limit['rule']}\"; Pass 2 as the user decided at "
               f"{PASS2_DECISION['at']}, AMENDMENTS.md A9); no grader-directed string on the "
               "established sets; on ext7 and ood_v3 no more than the comparators", truncated_limit=limit)


def np_bar(X: dict, R: dict, keys: list, entry: dict, side: str) -> dict:
    ref = R["run"]
    per = {}
    for d in sorted({entry[k[0]] for k in keys}):
        ks = [k for k in keys if entry[k[0]] == d]
        x, r = mean(X["p1"], ks), mean(R["p1"], ks)
        per[d] = {"n": len(ks), "value": g.fl(x), "ref": g.fl(r), "diff_points": points(x - r)}
    return bar(side, [compare("new_v9_ext7", ref, X["p1"], R["p1"], keys, SEED["np"], NP_NEED, True)],
               "ext7 Pass 1 >= the comparator + 10.0, paired CI lower bound > 0", per_entry=per)


def ni(X: dict | None, R: dict | None, keys: list, entry: dict, side: str) -> tuple[dict, dict]:
    """(the bar, the probe record); X None: OOD_V3 is ABSENT."""
    rows, seen = [], {}
    for d in sorted({entry[k[0]] for k in keys}) if X else ():
        cell = [c for pre, c in PROBE_CELLS.items() if d.startswith(pre)]
        if not cell:
            raise Refused(f"ood_v3 holds the dataset {d}, which is no set of section 3.5")
        ks = [k for k in keys if entry[k[0]] == d]
        on = mean(R["p1"], ks) >= NI_FLOOR
        rows.append(compare("ood_v3", R["run"], X["p1"], R["p1"], ks, SEED["ni"], NI_NEED, dataset=d, cell=cell[0],
                            applies=on))
        if on:
            seen[cell[0]] = d
    blind = [c for c in PROBE_CELLS.values() if c not in seen]
    applies = bool(seen)
    why = "each ood_v3 set >= the comparator - 5.0, if the comparator scores at least 0.05 on it" if applies else \
        ("OOD_V3 is ABSENT" if X is None else "the comparator scores below 0.05 on every set") + ": the probe is blind"
    probe = {"blind": not applies, "blind_cells": blind,
             "per_set": {r["dataset"]: {k: r[k] for k in ("cell", "applies", "n", "ref", "diff_points", "pass")} for r in rows}}
    return bar(side, rows, why, applies), probe


def nm1(X: dict, R: dict, m1: dict, side: str, gates: bool) -> dict:
    keys = sorted(set(X["c"]) - set(m1["removed"]))
    gates = gates and m1["valid"] and bool(keys)
    rows = [compare("m1", R["run"], X["c"], R["c"], keys, SEED["nm1"], NM1_NEED)] if keys else []
    why = "M1 >= the comparator - 5.0" if gates else "reported only" + ("" if m1["valid"] else
                                                                        ": M1 is not valid against v9.6a's images")
    return bar(side, rows, why, gates, removed_items=len(X["c"]) - len(keys))


def nb6(cand: str, X: dict, R: dict, rc5: dict, names: dict, blind: bool) -> dict:
    """X, R, rc5: v95_gate.dev_numbers. names: {'R': run, 'rc5': run}."""
    need = DEV_NEED_BLIND if blind else DEV_NEED

    def r(what, ref, against, nd):
        d = X[what] - ref[what]
        return {"set": "dev", "pass_no": None, "against": against, "what": what, "value": g.fl(X[what]),
                "ref": g.fl(ref[what]), "diff_points": points(d), "need_points": points(nd), "pass": d >= nd}
    rows = [r("base", R, names["R"], need), r("base", rc5, names["rc5"], DEV_NEED_RC5), r("base_nc", R, names["R"], need)]
    most = N2_MALFORMED_MAX if cand == "N2" else g.b6c_bound(R["malformed"])
    ok = X["malformed"] <= most if cand == "N2" else g.b6c_ok(X["malformed"], R["malformed"])
    rows.append({"set": "dev", "pass_no": 1, "against": "fixed" if cand == "N2" else names["R"], "what": "malformed",
                 "value": X["malformed"], "ref": R["malformed"], "need": f"<= {most}", "pass": ok})
    return bar("run" if cand == "N2" else "ship", rows, "(a) base >= the comparator's and >= rc5 - 1.52; (b) base without "
               "counting >= the comparator's; (c) malformed Pass-1 replies" + ("; the probe is blind: margin 0" if blind
                                                                               else ""))


# --- the decision ----------------------------------------------------------------------------------------------------
def weights(plan: dict) -> dict:
    """The safetensors of the runs, and that each soup was made from them, in this order, by package.soup."""
    out = {"runs": {}, "soups": {}}
    for r in plan["runs"]:
        out["runs"][r["name"]] = g.safetensors_sha(CKPT / r["name"] / "export")
        if not out["runs"][r["name"]]:
            raise Refused(f"{r['name']}: no safetensors in its export")
    if plan["candidate"] == "N2":
        return out
    for soup, ings in ((plan["ship"], [r["name"] for r in plan["runs"]]), (plan["sub"], plan["sub_ingredients"])):
        d, log = CKPT / soup / "export", L / f"export_{soup}.log"
        rep = g.load_json(d / "soup_report.json", f"soup {soup}")
        if [i.get("export") for i in rep.get("ingredients") or []] != [str(CKPT / r / "export") for r in ings]:
            raise Refused(f"soup {soup}: its report does not name {ings} in this order")
        if [i.get("safetensors_sha256") for i in rep["ingredients"]] != [out["runs"][r] for r in ings]:
            raise Refused(f"soup {soup}: a run's safetensors changed since the soup was made")
        if rep.get("soup_safetensors_sha256") != g.safetensors_sha(d) or rep.get("verify_ok") is not True or \
                not (d / "config.json").is_file() or not log.is_file() or '"ok": true' not in log.read_text(errors="replace"):
            raise Refused(f"soup {soup}: not verified ok, or its safetensors are not the soup tool's")
        out["soups"][soup] = {"ingredients": ings, "safetensors": rep["soup_safetensors_sha256"],
                              "report_sha256": g.sha256_file(d / "soup_report.json")}
    return out


def training_chain(cand: str, pins: dict, runs: list[str]) -> dict:
    """The chain trained these runs on the pinned v9.6a data (option_s_gate.chain_check)."""
    train = g.og_call("rows_per_dataset", pin_file(pins, "V96A_FREEZE_MANIFEST"), "v9.6a freeze manifest")
    script = pin_file(pins, f"{cand}_TRAIN_CHAIN")
    rec = g.og_call("chain_check", train, script, pin_file(pins, f"{cand}_TRAIN_LOG"), {r: "run" for r in runs})
    words = set(re.findall(r"[A-Za-z0-9_]+", script.read_text()))
    if set(runs) - words:
        raise Refused(f"{script} does not name {sorted(set(runs) - words)}")
    return {k: rec[k] for k in ("script", "script_sha256", "log", "D", "D_SHA", "D_ROWS", "data_ok_lines")}


def reported(cand: str, w: World, plan: dict, R: dict, keep: dict, pkeys: list, info: dict) -> dict:
    """Sections 5.2's and 5.3's 'reported only' rows; an error here is recorded and decides nothing."""
    try:
        ship, sub, ref = plan["ship"], plan["sub"] or plan["ship"], R["primary"]
        refs = list(dict.fromkeys(R.values()))
        out, pinfo = {}, dataset_info(w.items("PROXY_P1"), w.items("PROXY_P2"))
        if ship != sub:
            out["NB1_ship"] = nb1(w.side(ship, "msv_id"), [w.side(r, "msv_id") for r in refs], keep, "ship")
            out["NB2_ship"] = nb2(w.msv_new(ship), {r: w.msv_new(r) for r in refs}, "ship")
            out["NB3_ship"] = nb3(cand, w.side(ship, "unseen_v92")["p1"], {ref: w.side(ref, "unseen_v92")["p1"]}, pkeys,
                                  "ship")
        for run in dict.fromkeys((sub, ship)):
            out[f"slices {run}"] = {
                "msv_id": g.m3_slices(w.side(run, "msv_id")["p1"], w.side(ref, "msv_id")["p1"], info, keep["p1"], "msv_id"),
                "proxy": g.m3_slices(w.side(run, "unseen_v92")["p1"], w.side(ref, "unseen_v92")["p1"], pinfo, pkeys,
                                     "proxy")}
        if cand == "N2":
            b4 = g.load_json(pin_file(w.pins, "G5_PRELOOK"), "G5's record")["bars"]["B4"]
            out["run_sd_proxy_points_of_g5s_runs"] = {"N": b4["N"], "sd": b4["sigma_hat_points"]}
        return out
    except Exception as e:  # noqa: BLE001 -- reported only
        return {"error": f"{type(e).__name__}: {e}"}


def own_set_bars(cand: str, pins: dict, plan: dict) -> dict:
    """Every bar before the dev look, and what the prelook record says about the inputs."""
    w = World(pins)
    w.check_data()
    R, ship, sub = plan["R"], plan["ship"], plan["sub"] or plan["ship"]
    primary, refs = R["primary"], list(dict.fromkeys(R.values()))
    a, b = ("sub", "ship") if cand == "N3" else ("run", "run")       # the data-harm bars' side, the other bars' side
    Xm, Xp = w.side(sub, "msv_id"), w.side(sub, "unseen_v92")
    keep = {"p1": w.keep("msv_id", Xm, 1), "p2": w.keep("msv_id", Xm, 2)}
    ids = w.proxy_ids()
    pkeys = [(i, 0) for i in ids]
    info = dataset_info(w.items("MSVID_P1"), w.items("MSVID_P2"))
    sizes = None if TEST else Counter(info[r["id"]]["modality"] for r in w.items("MSVID_P1"))
    new_sets = ["new_v9_ext7"] + (["ood_v3"] if w.has_ood else [])
    bars = {"NB1": nb1(Xm, [w.side(r, "msv_id") for r in refs], keep, a),
            "NB2": nb2(w.msv_new(sub), {r: w.msv_new(r) for r in refs}, a),
            "NB3": nb3(cand, Xp["p1"], {r: w.side(r, "unseen_v92")["p1"] for r in (refs if cand == "N2" else [primary])},
                       pkeys, a),
            "NS": ns(Xm, w.side(primary, "msv_id"), keep["p1"], info, a, cand == "N3" or pins["NS_N2_GATES"] == "yes",
                     sizes)}
    if cand == "N3":
        runs = [r["name"] for r in plan["runs"]]
        bars["NB4"] = nb4(w.side(ship, "unseen_v92")["p1"], [w.side(r, "unseen_v92") for r in runs], pkeys,
                          w.side(ship, "msv_id"), [w.side(r, "msv_id") for r in runs], keep)
    else:
        bars["NB4"] = bar(b, [], "one run, no soup", False)
    bars["NB5"] = nb5([w.side(ship, s) for s in OLD_SETS],
                      {s: {r: w.counts(r, s) for r in (ship, *refs)} for s in new_sets}, ship, b,
                      la2({s: w.counts(ship, s) for s in LA2_SETS}) if cand == "N2" else None)
    X7, R7 = w.side(ship, "new_v9_ext7"), w.side(primary, "new_v9_ext7")
    bars["NP"] = np_bar(X7, R7, w.keep("new_v9_ext7", X7), {r["id"]: r["dataset_id"] for r in w.items("NEW7_P1")}, b)
    if w.has_ood:
        Xo = w.side(sub, "ood_v3")
        bars["NI"], probe = ni(Xo, w.side(primary, "ood_v3"), w.keep("ood_v3", Xo),
                               {r["id"]: r["dataset_id"] for r in w.items("OOD_V3")}, a)
    else:
        bars["NI"], probe = ni(None, None, [], {}, a)
    try:
        bars["NM1"] = nm1(w.m1_side(ship), w.m1_side(primary), w.m1(), b, cand == "N3")
    except Refused as e:
        if cand == "N3":
            raise
        bars["NM1"] = bar(b, [], f"reported only; not computed: {e}", False)
    rep = reported(cand, w, plan, R, keep, pkeys, info)
    return {"proxy_rows": {"pass1": len(ids), "unseen_by_v94": g.PROXY_ROWS[0]}, "bars": bars,
            "exclusions": w._excl, "probe": {"pin": pins["OOD_V3"], **probe},
            "judged_null_scored_0": {f"{r} {s}": x["judged_null"] for (r, s), x in w._sides.items() if x["judged_null"]},
            "cache_conflicts": {k: c.conflicts for k, c in w._caches.items()},
            "verdict_files": {k: c.files for k, c in w._caches.items()}, "inputs": w.inputs, "reported": rep}


def prelook(cand: str, plan: dict, pins: dict) -> dict:
    runs = [r["name"] for r in plan["runs"]]
    for r in dict.fromkeys((plan["ship"], plan["sub"] or plan["ship"], *runs)):
        if traces := g.dev_traces(r):
            raise Refused(f"{r}: a trace of a dev look before the bars passed ({traces[:3]}): stop and ask")
    rec = {"weights": weights(plan), "training_chain": training_chain(cand, pins, runs), **own_set_bars(cand, pins, plan)}
    failed = [k for k, v in rec["bars"].items() if v["applies"] and not v["pass"]]
    rec["status"] = "NOT_ADOPTED" if failed else "LOOK_AUTHORIZED"
    rec["why"] = f"failed before the dev look: {', '.join(failed)}" if failed else \
        f"every bar before the dev look passed: the one dev look of {plan['ship']} is authorized"
    return rec


def dev_look(cand: str, run: str, pre: dict, pre_sha: str, agg: Path) -> dict:
    """The one logged look of this candidate, which wrote agg because this prelook authorized it."""
    lines = []
    for line in (g.DEV_ACCESS_LOG.read_text(errors="replace").splitlines() if g.DEV_ACCESS_LOG.is_file() else []):
        x = line.split("\t")
        if len(x) == 3 and x[1] == JOB_CALLER and f" cand={cand} " in f"{x[2]} ":
            lines.append((g.parse_time(x[0]), x[2]))
    start, end = ([x for x in lines if x[1].startswith(f"V96-DEV-LOOK-{w} ")] for w in ("START", "END"))
    if len(start) != 1 or len(end) != 1 or len(lines) != 2 or start[0][0] > end[0][0]:
        raise Refused(f"{cand}: logs/dev_access.log holds {len(start)} START and {len(end)} END lines of its look, not one "
                      "each, in order")
    if not {f"run={run}", f"prelook_sha256={pre_sha}"} <= set(start[0][1].split()):
        raise Refused(f"{cand}: the look's START line does not name {run} and this prelook record")
    if not agg.is_file() or not {f"run={run}", "rc=0", f"aggregate_sha256={g.sha256_file(agg)}"} <= set(end[0][1].split()):
        raise Refused(f"{cand}: the look's END line does not name {run}, rc=0 and the aggregate's sha256")
    minute = dt.timedelta(seconds=60)
    if g.parse_time(pre["written_at"]) > start[0][0] or \
            not start[0][0] - minute <= g.file_time(agg) <= end[0][0] + minute:
        raise Refused(f"{cand}: the aggregate was not written during the logged look after the prelook")
    return {"start": start[0], "end": end[0], "aggregate": str(agg)}


def final(cand: str, pins: dict, pre: dict, pre_sha: str) -> dict:
    plan, R = pre["plan"], pre["R"]
    run, primary, rc5 = plan["ship"], R["primary"], R["rc5"]
    agg = {r: L / "dev_scores" / f"{r}{g.DEV_TAG}.json" for r in (run, primary, rc5)}
    look = dev_look(cand, run, pre, pre_sha, agg[run])
    want = {pins[f"{k}_RUN"]: (Path(pins[f"{p}_DEV_AGG"]), pins[f"{p}_DEV_AGG_SHA256"])
            for k, p in (("RC5_T3", "RC5T3"), ("RC5_T2", "RC5T2"))}            # rc5's two aggregates: both are re-hashed
    if cand == "N3":
        rec = g.load_json(pin_file(pins, "F1_FINAL"), "F1's final record")
        want[primary] = (agg[primary], ((rec.get("dev") or {}).get(primary) or {}).get("sha256"))
    for r, (f, sha) in want.items():
        if not f.is_file() or g.sha256_file(f) != sha:
            raise Refused(f"the dev aggregate of {r} is missing or is not the pinned one")
        if r in agg:
            agg[r] = f
    og = g.og()
    if TEST:
        og.CKPT = CKPT
    dev = {r: g.og_call("dev_side", r, f, og.FACT_JUDGE_VERSION) for r, f in agg.items()}
    for r in dev:
        g.og_call("same_dev_basis", dev[run], dev[r])
    code = {"test": "not checked"} if TEST else \
        g.og_call("dev_code_check", {f"{run} vs {r}": [run, r] for r in dict.fromkeys((primary, rc5))}, dev)
    nums = {r: g.dev_numbers(f) for r, f in agg.items()}
    blind = pre["probe"]["blind"]
    b = nb6(cand, nums[run], nums[primary], nums[rc5], {"R": primary, "rc5": rc5}, blind)
    margins = {"against_comparator": points(DEV_NEED_BLIND if blind else DEV_NEED), "against_rc5": points(DEV_NEED_RC5)}
    return {"dev": {r: {"base": g.fl(x["base"]), "base_without_counting": g.fl(x["base_nc"]), "malformed": x["malformed"],
                        "aggregate": x["file"], "sha256": x["sha256"]} for r, x in nums.items()},
            "dev_look": look, "dev_code": code, "probe": pre["probe"], "margins": margins, "bars": {"NB6": b},
            "status": "ADOPTED" if b["pass"] else "NOT_ADOPTED",
            "why": "every bar passed" if b["pass"] else "failed at the dev look: NB6"}


# --- records -----------------------------------------------------------------------------------------------------------
def read_records() -> dict:
    out = {}
    for cand in ("N2", "N3"):
        out[cand] = {}
        for phase in ("prelook", "final"):
            f = GATE / cand / f"{phase}.json"
            if f.is_file():
                r = g.load_json(f, f"{cand}'s {phase} record")
                if bool(r.get("test")) != TEST:
                    raise Refused(f"{f} is {'not ' if TEST else ''}a test record")
                out[cand][phase] = r
    return out


def render(rec: dict, rules: str) -> str:
    out = [f"V96 GATE {rec['candidate']} {rec['phase']}, {rec['written_at']}" + (" (TEST)" if TEST else ""),
           f"STATUS: {rec['status']} ({rec['why']})", f"comparators: {rec['R']}"]
    for k, b in (rec.get("bars") or {}).items():
        out.append(f"{k} [{b['side']}] {'PASS' if b['pass'] else 'FAIL' if b['applies'] else 'NOT GATING'}: {b['why']}")
        for r in b["rows"]:
            what = " ".join(str(r[x]) for x in ("set", "pass_no", "slice", "dataset", "what") if r.get(x) is not None)
            val = f"{r['diff_points']:+.2f}, needs {r['need_points']:+.2f}" if "diff_points" in r else \
                f"{r['value']}, needs {r['need']}"
            ci = f", CI {r['ci95_points']}" if "ci95_points" in r else ""
            state = "pass" if r["pass"] else "fail"
            out.append(f"    {what} against {r['against']}: {val}{ci}: {state if r.get('applies', True) else 'not applied'}")
    if rec.get("probe"):
        out.append(f"probe ood_v3: blind {rec['probe']['blind']}, blind cells: {rec['probe']['blind_cells']}")
    return "\n".join([*out, "", "READING", READING, "", "RULES (addendum sections 5 and 6, verbatim)", rules]) + "\n"


def record(cand: str, phase: str, body: dict, pins: dict, level: str) -> int:
    """Writes the phase's record once; ABANDONED holds the stage-1 pins alone."""
    if level == "stage1":
        pins = {k: v for k, v in pins.items() if k in P.KIND[1]}
    block = stage1_block(PINS_FILE.read_text())
    rules = "" if TEST else P.rule_sections(P.git(REPO, "show", f"{pins['RULES_COMMIT']}:{pins['RULES_DOC']}")[1].decode())
    rec = {**({"test": True} if TEST else {}), "candidate": cand, "phase": phase, "track": 3 if cand == "N3" else 2,
           "written_at": now(), **body,
           "gate": {"file": str(Path(__file__).resolve()), "sha256": g.sha256_file(Path(__file__).resolve()),
                    "commit": P.git(REPO, "rev-parse", "HEAD")[1].decode().strip()},
           "pins": pins, "stage1_block": block, "stage1_sha256": g.sha256_text(block),
           "rules": {"doc": pins["RULES_DOC"], "commit": pins["RULES_COMMIT"], "sha256": pins["RULES_TEXT_SHA256"]},
           "reading": READING}
    rec = g.to_json(rec)
    f = GATE / cand / f"{phase}.json"
    write_once(f, json.dumps(rec, indent=1) + "\n")
    write_once(GATE / cand / ("prelook.txt" if phase == "prelook" else "decision.txt"), render(rec, rules))
    print(f"V96 GATE {cand} {phase}: {rec['status']} ({f})")
    return 0 if rec["status"] in ("LOOK_AUTHORIZED", "ADOPTED") else 10


def decide(cand: str, phase: str) -> int:
    recs = read_records()
    pre = recs[cand].get("prelook")
    if phase in recs[cand]:
        raise Refused(f"{cand}'s {phase} is recorded already: each candidate is decided once")
    if phase == "final" and (pre or {}).get("status") != "LOOK_AUTHORIZED":
        raise Refused(f"{cand}: no prelook record that authorized a look")
    pins, t = load_pins("stage1", recs), now()
    if phase == "prelook":
        plan = make_plan(cand, pins, t)
        body = {"plan": plan, "R": plan["R"], "ship": plan["ship"], "sub": plan["sub"]}
        if plan["status"] == "NOT_YET":
            raise NotYet(f"{cand} is not decided yet: {plan['why']}")
        if plan["status"] == "ABANDONED":
            return record(cand, phase, {**body, "status": "ABANDONED", "why": plan["why"]}, pins, "stage1")
        pins = load_pins("all", recs)
        body.update(prelook(cand, plan, pins))
    else:
        pre_sha = g.sha256_file(GATE / cand / "prelook.json")
        body = {"R": pre["R"], "prelook_sha256": pre_sha}
        if why := abandoned_now(cand, pins, t):
            return record(cand, phase, {**body, "status": "ABANDONED", "why": why}, pins, "stage1")
        if cand == "N3" and x_state(pins) != "DECIDED":
            raise Refused("X has no record any more: stop and ask")
        pins = load_pins("all", recs)
        body.update(final(cand, pins, pre, pre_sha))
    # X may pass, the wave may end and N2's cutoff may go by while the bars are computed: then nothing computed is kept
    if why := abandoned_now(cand, pins, now()):
        body = {k: v for k, v in body.items() if k in ("plan", "R", "ship", "sub", "prelook_sha256", "dev_look")}
        return record(cand, phase, {**body, "status": "ABANDONED", "why": why}, pins, "stage1")
    return record(cand, phase, body, pins, "all")


# --- commands --------------------------------------------------------------------------------------------------------
def cmd_check_pins(a) -> int:
    pins = load_pins("comparators" if a.for_ == "comparators" else "all", read_records())
    w = World(pins)
    w.check_data()
    for key in [k for s in SETS for k in SETS[s][2:3] if s != "unseen_v92" and (s != "ood_v3" or w.has_ood)] + ["MSVID_P2"]:
        w.excluded(key)
    w.proxy_ids()
    w.m1()
    for cand in ("N2", "N3") if a.for_ == "comparators" else (a.for_,):
        R = comparators(cand, pins)
        w.cache("F1_PRELOOK" if cand == "N3" else "G5_PRELOOK")
        for r in dict.fromkeys(R.values()):
            for s in OLD_SETS if a.loaders else ():
                w.side(r, s)
    print(f"V96 PINS OK for {a.for_}: PINS.txt {g.sha256_file(PINS_FILE)[:12]}.., OOD_V3 "
          f"{pins['OOD_V3'] if pins['OOD_V3'] in (P.ABSENT, P.TO_FILL) else 'filled'}"
          + ("; the comparators' existing sides recompute" if a.loaders else ""))
    return 0


def cmd_plan(a) -> int:
    recs = read_records()
    mine = {k: v["status"] for k, v in recs[a.candidate].items()}
    pins = load_pins("stage1", recs)
    plan = make_plan(a.candidate, pins, now())
    if mine:
        plan.update({k: recs[a.candidate]["prelook"]["plan"][k] for k in ("decision_time", "runs", "ship", "sub",
                                                                         "sub_ingredients")},
                    status="RECORDED", why=f"recorded: {mine}")
    print(json.dumps({**({"test": True} if TEST else {}), **g.to_json(plan)}))
    return {"GO": 0, "NOT_YET": 3}.get(plan["status"], 10)


def readable_runs(names: list[str]) -> dict:
    """The pins for an early format call; no N3 file is opened once X has passed."""
    pins = load_pins("comparators", read_records())
    n3 = {*pins["N3_RUNS"].split(), pins["N3_SOUP"], pins["N3_SUBSOUP"]}
    known = n3 | {pins[k] for k in ("N2_RUN", "F1_RUN", "RC5_T3_RUN", "RC5_T2_RUN")}
    if set(names) - known:
        raise Refused(f"unknown runs {sorted(set(names) - known)}")
    if set(names) & n3 and x_state(pins) == "PASSED":
        raise Refused("X passed: nothing of N3 is read any more")
    return pins


def sets_there(w: World, run: str) -> list[str]:
    """The sets with new predictions of a run under eval_v96."""
    out = [s for s, (d, *_ ) in SETS.items() if (E / run / d / "preds.jsonl").is_file() and (s != "ood_v3" or w.has_ood)]
    return out + (["m1"] if (E / run / f"official_{M1_SET}" / "preds.jsonl").is_file() else [])


def cmd_format(a) -> int:
    w = World(readable_runs([a.run]))
    print(json.dumps({**({"test": True} if TEST else {}), "run": a.run,
                      "sets": {s: w.counts(a.run, s) for s in sets_there(w, a.run)}}))
    return 0


def cmd_decide(a) -> int:
    try:
        with Lock():
            return decide(a.candidate, a.phase)
    except Refused as e:
        d = GATE / a.candidate
        d.mkdir(parents=True, exist_ok=True)
        t = now()
        g.write_atomic(d / f"refused_{a.phase}_{t:%Y%m%dT%H%M%S}_{os.getpid()}.json", json.dumps(
            {**({"test": True} if TEST else {}), "candidate": a.candidate, "phase": a.phase, "at": g.iso(t),
             "refused": str(e)}, indent=1) + "\n")
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="The V96 decision gate (N2, N3); CPU only.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check-pins")
    c.add_argument("--for", dest="for_", required=True, choices=("comparators", "N2", "N3"))
    c.add_argument("--loaders", action="store_true")
    c = sub.add_parser("plan")
    c.add_argument("--candidate", required=True, choices=("N2", "N3"))
    c = sub.add_parser("format")
    c.add_argument("--run", required=True)
    c = sub.add_parser("decide")
    c.add_argument("--candidate", required=True, choices=("N2", "N3"))
    c.add_argument("--phase", required=True, choices=("prelook", "final"))
    a = ap.parse_args(argv)
    os.umask(0o027)
    os.chdir(REPO)                                       # option_s_gate and eval.* import from the working directory
    try:
        environment()
        return {"check-pins": cmd_check_pins, "plan": cmd_plan, "format": cmd_format,
                "decide": cmd_decide}[a.cmd](a)
    except Refused as e:
        print(f"V96 GATE {a.cmd}: REFUSED: {e}", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001 -- an error outside the checks decides nothing
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
