"""L24 gate: may a track's new model take its one dev look, and does it replace the uploaded model? (tools/l24/l24_gate.py)

Rules: docs/overhaul_addendum_lift24_2026-12-24.md, L-1 to L-4. The limits stand in TRACKS, unclear points in READING; both are quoted in every record.
  Track 3  against X3  = sft_t3_q36moe72_v96a_k4_x3, the uploaded MoE model
  Track 2  against rc5 = sft_t2_9b_v94_mlp, the uploaded 9B model
The candidate comes from one small JSON file per track (make-candidate writes it, PINS.txt names it by sha256). Everything is measured with the
PACKAGE that would be uploaded. The scoring functions are those of tools/x3, tools/x2, tools/moe and tools/v95 of this checkout (sha256 checked)
and of the pinned harness in eval/. CPU only: it runs no model and takes no dev look itself.

  --track 3|2               before the command; needed by every command marked *
  --before-approval         before the command, only with check-pins, begin, pending, plan and report: these steps never touch dev, so they may run
                            before the user has approved the rules. Everything else refuses until the rules file says APPROVED
  make-candidate* ...       writes the candidate file (hashes, layers, vocabulary rows, parameters) and prints its pin line; README.md has the call
  check-pins* [--for now|score|decide]   the pins as committed on l24-gate, every pinned file, the scoring code, the approval, the candidate
  print-pins                every pin that can be computed now (sha256 only)
  approval-line             the form of the line '- L24-GATE: {json}' for the section '## Approval' of the rules file
  begin*                    before the first prediction: checks the package and freezes the list of judge pairs (scoring.json, once)
  pending* --runs R --out F, plan*   what the pinned job's functions ask for
  report*                   the bars of L-3 on our own sets and the number E of L-2, printed and written to own_<time>.json; decides nothing
  decide* --phase prelook   every bar of L-3, with package and dry runs. Exit 0: LOOK_AUTHORIZED; 10: NOT_PASSED or ABANDONED
  verify*                   the authorization still stands and no dev access exists
  take-look* --run R        verify for the run R of the job, then create the lock file LOOK: it can be made once per track, so there can be no second look
  withdraw* --run R --why TEXT   takes a scored candidate out of the choice for a reason other than its numbers; recorded, never undone
  decide* --phase final     the bars of L-4 on the one look. Exit 0: PASSED; 10: NOT_PASSED or ABANDONED
  status                    what is recorded (no number)
Exit 2: REFUSED (nothing decided; eval_l24/gate/T<track>/<run>/refused_*.json says why). Exit 1: an error (nothing decided).
Records: eval_l24/gate/T<track>/<run>/{scoring,prelook,final}.json, written once, read-only; prelook and final with a one-page summary (.txt).
Numbers of the dev look stand only in final.json and final.txt; the screen shows PASS or FAIL.

  cd <this checkout> && env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \\
      uv run --project /home/prachh/v/mmbu-moe --no-sync python tools/l24/l24_gate.py --track 3|2 <command>
Tests: tools/l24/test_l24.py (made-up data), tools/l24/rehearse.py (stored data, no dev number). Steps and pins: tools/l24/README.md.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import collections  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import traceback  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from decimal import Decimal, localcontext  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
X3_FILE = REPO / "tools" / "x3" / "x3_gate.py"
X3_SHA256 = "c4fac9e8763e8bb443a8ca2f14741939aec0470a585c2d3e0a0ce2bbeb49e269"          # the gate that decided X3


def _load_x3():
    if hashlib.sha256(X3_FILE.read_bytes()).hexdigest() != X3_SHA256:
        raise SystemExit(f"l24_gate: REFUSED: {X3_FILE} is not the gate that decided X3 ({X3_SHA256[:12]}..)")
    spec = importlib.util.spec_from_file_location("x3_gate_for_l24", X3_FILE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


g3 = _load_x3()                          # a private instance (it checks and loads the X2, MoE and V95 gates): folders are set in use()
x2, mg, v = g3.x2, g3.mg, g3.v
Refused, CET = mg.Refused, mg.CET

W, LOGS = mg.W, mg.LOGS
LIFT = W / "scratch" / "lift24"
ROOT = W / "eval_l24"                    # predictions <run>/, judge/T<track>/S_*, gate/T<track>/<run>/
GATE_REF, MAIN_REF = "l24-gate", "registry-v1"
PINS_REL, GATE_REL, JOB_REL = "tools/l24/PINS.txt", "tools/l24/l24_gate.py", "tools/l24/score_l24.sh"
OLD_PINS_REL = "tools/moe/PINS.txt"      # the earlier gates' pins of the harness, the judge and the scoring code
OLD_PINS_SHA256 = "a6624793af7e2849c1e2f76ff30f06e02584964f5c14576809acd7de5c149b9b"
JOB_CALLER = JOB_REL                     # the caller field of the look's lines in logs/dev_access.log
DEV_SCORER = x2.DEV_SCORER
HUB = Path("/home/prachh/work/cache/huggingface/hub")

# --- the rules -----------------------------------------------------------------------------------------------------------
RULES_DOC = "docs/overhaul_addendum_lift24_2026-12-24.md"
RULE_START, RULE_END = "**What changes in our own rules**", "## Approval"
ITEMS = ("L-1", "L-2", "L-3", "L-4")
ROUND_START = dt.datetime(2026, 12, 24, 18, 10, tzinfo=CET)
TRAINED_BY = dt.datetime(2026, 12, 26, 12, 0, tzinfo=CET)
LOOK_BY = dt.datetime(2026, 12, 26, 20, 0, tzinfo=CET)
FROZEN_BY = dt.datetime(2026, 12, 27, 8, 0, tzinfo=CET)
UPLOAD_BY = dt.datetime(2026, 12, 27, 12, 0, tzinfo=CET)
CHANCE = ("firat_lumbar_mri_stenosis_grade", "garden_femoral_neck_ct")
MAX_CUT, MAX_MALFORMED, MAX_S_PER_Q = 5, 5, 10
S_NC_MARGIN = mg.X8B_MARGIN              # 0.0157
TIE = Fraction(3, 1000)                  # 0.3% of E
CLOSE = Fraction(15, 1000)               # 1.5 points of E: below that the mean of c over the proxy's datasets must point the same way as E
WEIGHTS = (Fraction(-1, 4), Fraction(5, 4))                 # of a model in a blend: a step goes at most to 125% from its start
VOCAB_LIMIT = Fraction(1, 100)           # L-4, Size: of the items (question or answer or both) that would be written with other word pieces
EIGHTHS = (4, 5, 6, 7, 8)                # of a training: the five snapshots whose plain average is the model

PCT = Fraction(1, 100)
LIMITS = {"MSV_ID_P1": -1, "MSV_ID_P2": -1, "EXT5": -2, "EXT6": -2, "COUNTING": -3, "BOXES": -2, "CELL": 20, "NEIGHBOUR": -5}      # points
LABEL = {"MSV_ID_P1": "MSV-ID, Pass 1", "MSV_ID_P2": "MSV-ID, Pass 2", "EXT5": "MSV-new ext5, Pass 1", "EXT6": "MSV-new ext6, Pass 1",
         "EXT7": "ext7, Pass 1", "PROXY": "proxy without 2 chance-level datasets", "COUNTING": "counting set M1", "BOXES": "boxes on MSV-ID",
         "CELL": "gap test, regions, role cell", "NEIGHBOUR": "gap test, regions, role neighbour"}


@dataclass(frozen=True)
class Track:
    no: int
    ref: str                             # the uploaded model's short name
    ref_run: str
    ref_package: Path
    limits: dict = field(hash=False)
    layers: tuple = ()                   # allowed numbers of text layers
    original: tuple = ()                 # the folders that hold the base model as its makers published it

    @property
    def name(self) -> str:
        return f"T{self.no}"

    @property
    def prefix(self) -> str:             # every candidate of this round has it, so any dev trace of one is recognized
        return f"l24_t{self.no}_"


TRACKS = {3: Track(3, "X3", "sft_t3_q36moe72_v96a_k4_x3", W / "release" / "x3_t3_q36moe72_k4_v96a_ascii",
                   {**LIMITS, "EXT7": -3, "PROXY": -1}, (40, 36, 32, 28), (HUB / "models--Qwen--Qwen3.6-35B-A3B/snapshots/345d467b117d1fd5eda9b879a5988de9ae5f47a7",)),
          2: Track(2, "rc5", "sft_t2_9b_v94_mlp", W / "release" / "rc5_t2_9b_v94_mlp", {**LIMITS, "PROXY": Fraction(-3, 2)}, (32,),
                   (HUB / "models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a", W / "eval_v95/m8_models/stock_qwen35_9b_nothink"))}

# --- the sets ------------------------------------------------------------------------------------------------------------
MSV = v.MSV_ROOT


@dataclass(frozen=True)
class OwnSet:
    raw: tuple                           # the item files as eval.msv is given them: Pass 1, Pass 2 or None
    filtered: tuple                      # the files it must resolve them to
    dirs: tuple                          # the prediction folders


def _set(s: str) -> OwnSet:
    return OwnSet((f"{s}/items.jsonl", f"{s}/metadata_items.jsonl"), (f"{s}/items_f2.jsonl", f"{s}/metadata_items_f2.jsonl"),
                  (f"official_{s}", f"official_{s}_meta"))


SETS = {"msv_id": OwnSet(("v1cu/items_f.jsonl", "v1cu/metadata_items.jsonl"), ("v1cu/items_f_f2.jsonl", "v1cu/metadata_items_f2.jsonl"),
                         ("official_v1cu_f", "official_v1cu_meta")),
        "new_v9_ext5": _set("new_v9_ext5"), "new_v9_ext6": _set("new_v9_ext6"), "new_v9_ext7": _set("new_v9_ext7"), "unseen_v92": _set("unseen_v92"),
        "covcheck_v1": OwnSet(("covcheck_v1/items.jsonl", None), ("covcheck_v1/items_f2.jsonl", None), ("official_covcheck_v1", None)),
        "m1": OwnSet(("counting_m1_v1/items_f2.jsonl", None), ("counting_m1_v1/items_f2.jsonl", None), ("official_counting_m1_v1", None))}
KNOWN = ("msv_id", "new_v9_ext5", "new_v9_ext6", "new_v9_ext7")            # the sets of the number a
# where the references' stored predictions are: set -> folder of the run
_X3, _RC5 = W / "eval_x3" / TRACKS[3].ref_run, TRACKS[2].ref_run
REF_ROOT = {3: {**{s: _X3 for s in SETS}, "covcheck_v1": LIFT / "eval" / "X3"},
            2: {"msv_id": W / "eval" / _RC5, "unseen_v92": W / "eval" / _RC5, "new_v9_ext5": W / "eval_v95" / _RC5, "new_v9_ext6": W / "eval_v95" / _RC5,
                "new_v9_ext7": W / "eval_v96" / _RC5, "covcheck_v1": LIFT / "eval" / "rc5", "m1": LIFT / "eval" / "rc5"}}
# the judge pairs of all earlier rounds, in the order in which they were made; a later verdict on the same prompt replaces an earlier one
PAIR_ROOTS = ("eval_v95/judge", "eval_v96/judge", "scratch/larger_models/judge27/judge", "eval_moe/judge", "eval_x2/judge", "eval_x3/judge",
              "scratch/larger_models/zero_shot/judge", "scratch/lift24/judge")

READING = """\
How this gate reads the rules where they leave a choice (written on 2026-12-25 for the rules of 03:01, changed after an independent check of the scripts for
the rules that PINS.txt names by sha256. The writer then knew the own-set numbers of x5, of its variants that the rules name, and of f9. The results that
the rules name since 05:36 (x6, mixes with x6, variants of f9) were read when these readings stood; only this paragraph and the sentence on the average
of three models in 11 are younger. The writer knows no number of f10, x5c, f9c or a mix with one of them, and no dev number of this round):
1. Package. Our own sets, the dry runs and the dev look all use the package folder that would be uploaded; X3's look used the export before its
   vocabulary was cut. With the smaller vocabulary x5 gives the same text for about three of four questions, as many as when x5 itself is run twice;
   its Pass 1 on MSV-ID changed by 0.2 points.
2. Point estimates decide, a value exactly on the limit passes. The 95% ranges come from 4,000 draws of the questions and are only reported.
3. MSV-new: ext5 and ext6 must each pass. Earlier gates put both into one number; that number is reported.
4. Pass 2 is the share of correct metadata fields over all fields. One metadata question of MSV-ID has two rows with the same id and is counted
   once. Earlier gates took the mean over questions; that number is reported.
5. Proxy: all 2,053 questions of unseen_v92 without the two datasets at chance level, 1,355 questions. Earlier gates also left out 123 questions
   of leon_ncct_stroke (1,232 left); that number is reported. On MSV-ID they left out what a cross-check with the training data named (their ruling
   3). This gate no longer asks for that check: it left out no question for X3, and it does not depend on the candidate.
6. Counting set M1: the official parser and an exact match with the right number, without a judge. Earlier gates read the number out of the reply
   with a more tolerant rule; that number is reported.
7. Boxes are the questions whose task begins with 'object', region questions are all others. The bar on neighbour labels is about region
   questions; the boxes of the gap test are reported.
8. Bar 5 counts all seven sets, both passes: Pass 1 parsed at 0.997 or more on MSV-ID alone and over all sets; every Pass-2 reply that was not
   cut off parses (as in X3's gate); at most 5 replies cut off; no text directed at a grader (both of our lists).
9. A question that needs a verdict and has none stops the gate. A verdict that the judge gave but that cannot be read counts as wrong.
10. E uses the parameters counted on the package, for an uploaded model its own. The candidate with the highest E goes to the look: the gate refuses a
   candidate if another one that it has scored passes every bar on our own sets and has a higher E, and as long as another one was begun and has
   neither a report nor a withdrawal. Two kinds of pairs are ties: within 0.3% of E; and less than 1.5 points of E apart if the mean of c over the
   proxy's eight datasets does not point the same way as E (no difference in it is a tie too). In a tie the smaller change from the uploaded model
   goes on. The gate cannot measure that: the candidate file's 'choice' names the other candidate and says why this one is the smaller change. It
   also names the candidates that only the helper scripts scored, which this gate does not know. A candidate can be withdrawn for a reason other
   than its numbers; the record names it and the reason.
11. A candidate is the plain average of the five snapshots of one training, a mix of two of our models, or a mix of one of them with the original model.
   The plain average of three models is made in two such mixes: two of them half and half, then the third with one third.
   A training may start from any model of ours, also from an average or a mix of this round. The start models, weights, data files and logs in the
   candidate file must be those of the records that the scripts of the round left beside the weights (args.json, env.first, log,
   average_report.json, MIX.txt), followed back to models from before this round or to the original. This gate believes these records: the packaging,
   not the gate, calculates the tensors again. The two weights of a mix add up to 1 and lie between -0.25 and 1.25 (a step of at most 125%). A mix of
   mixes is worked out to the trained models first; only a step from the start of a model's own training counts as it stands.
12. 'Training ends by Sat Dec 26 12:00' is read from the training's own log; the plain average of its snapshots may be written after that. Every mix
   is one of the 'further rounds' and must itself be written by then.
13. Size. Track 2 keeps the vocabulary rows of rc5. Track 3 may have fewer than X3's 127,961 if the candidate file names a calculation for them in which at
   most 1% of the items would be written with other word pieces, each source left out in turn. An item counts if its question, its answer or both
   would be. The shares of the questions alone and of the answers alone are reported. Every row of the calculation's list must be in the package.
14. One look per track, on the snapshot cf3445ebef35. The lock file and the line in logs/dev_access.log each forbid a second one, also after a
   look that broke off. A dev look of this round under any name that is not a candidate's stops both tracks. The look must begin by Sat Dec 26 20:00,
   and the gate gives it only until two minutes before; the final record is due by Sun Dec 27 08:00, when everything must be frozen.
15. References on dev come from the final records of the gates that decided X3 and rc5, never from the score files. Track 3: S = base x
   (4.66e9 / active parameters)^0.1, each model with its own count, compared exactly on the four-decimal base, as for X3. Track 2: no size
   factor; T is compared as a count of right answers.
16. The older gates' pin check is not called, because it reads an old dev score file. The pins that matter here (harness, scoring code, judge,
   question files) are read from the same file and checked here.
17. The user's yes is the line L24-GATE in the rules file. Predictions, verdicts, dry runs and the report may be made before it (they never touch
   dev, and the option --before-approval says so in the record); the authorization, the look and the final decision may not."""


def now() -> dt.datetime:
    return dt.datetime.now(CET)


def use(t: Track) -> None:
    """The lock and the judge folder of this track (the imported functions read them from mg)."""
    mg.MOE, mg.GATE_DIR, mg.JUDGE_DIR = ROOT, ROOT / "gate" / t.name, ROOT / "judge" / t.name


def rec_dir(t: Track, run: str) -> Path:
    return ROOT / "gate" / t.name / run


def pred_files(root: Path, s: str) -> tuple[Path, Path | None]:
    d1, d2 = SETS[s].dirs
    return root / d1 / "preds.jsonl", root / d2 / "preds.jsonl" if d2 else None


# --- pins ----------------------------------------------------------------------------------------------------------------
TO_FILL = v.TO_FILL
STAGES = ("now", "score", "decide")
SMALL_FILES = {"CONFIG": "config.json", "EVAL_YAML": "mmbu_eval.yaml"}                # of the uploaded packages, which the candidate is compared with
FIXED_FILES: dict[str, Path] = {}
for _s, _x in SETS.items():
    for _i, _f in enumerate(_x.filtered, 1):
        if _f:
            FIXED_FILES[f"ITEMS_{_s.upper()}_P{_i}"] = MSV / _f
for _n, _t in TRACKS.items():
    for _s in SETS:
        for _i, _f in enumerate(pred_files(REF_ROOT[_n][_s], _s), 1):
            if _f:
                FIXED_FILES[f"{_t.ref.upper()}_{_s.upper()}_P{_i}"] = _f
    for _k, _f in SMALL_FILES.items():
        FIXED_FILES[f"{_t.ref.upper()}_PACKAGE_{_k}"] = _t.ref_package / _f
FIXED_FILES |= {"X3_FINAL_RECORD": W / "eval_x3" / "gate" / "X3" / "final.json",
                "RC5_GATE_RECORD": W / "scratch" / "coordinator" / "moonshot_v94" / "gate_v94_t2" / "gate.json",
                "RC5_AGAIN_RECORD": W / "eval_v96" / "gate" / "N2" / "final.json"}


def _who(key: str) -> int | None:
    return 3 if key.startswith("X3_") else 2 if key.startswith("RC5_") else None


# key -> (kind, the first stage that needs it, the track that needs it or None = both)
SPECS = {**{k: ("fixed", "now", None) for k in ("PINS_FORMAT", "X3_GATE_SHA256", "OLD_PINS_SHA256", "TRAINED_BY", "LOOK_BY", "FROZEN_BY", "UPLOAD_BY")},
         **{k: ("hex64", "now", None) for k in ("GATE_SHA256", "SCORE_JOB_SHA256", "RULES_TEXT_SHA256")},
         "RULES_COMMIT": ("commit", "score", None), "INDEPENDENT_CHECK": ("text", "decide", None),
         **{k: ("file", "now", _who(k)) for k in FIXED_FILES},
         "T3_CANDIDATE": ("vfile", "score", 3), "T2_CANDIDATE": ("vfile", "score", 2)}


def fixed_values() -> dict[str, str]:
    return {"PINS_FORMAT": "l24-pins-1", "X3_GATE_SHA256": X3_SHA256, "OLD_PINS_SHA256": OLD_PINS_SHA256, "TRAINED_BY": mg.iso(TRAINED_BY),
            "LOOK_BY": mg.iso(LOOK_BY), "FROZEN_BY": mg.iso(FROZEN_BY), "UPLOAD_BY": mg.iso(UPLOAD_BY)}


def value_problem(key: str, kind: str, val: str) -> str | None:
    if kind == "fixed":
        want = fixed_values()[key]
        return None if val == want else f"must be {want}"
    want = FIXED_FILES.get(key)
    if want and (m := v.FILE_PIN.fullmatch(val)) and Path(m.group(2)) != want:
        return f"path must be {want}"
    return x2.value_problem(key, "vfile" if kind == "file" else kind, val)


pin_file, write_once, file_hashes, digest_of = x2.pin_file, x2.write_once, g3.file_hashes, g3.digest_of


def old_pins() -> dict[str, str]:
    """The earlier gates' pins, from the file of this checkout that they were read from."""
    f = REPO / OLD_PINS_REL
    if not f.is_file() or v.sha256_file(f) != OLD_PINS_SHA256:
        raise Refused(f"{f} is not the pin file of the earlier gates")
    return v.parse_pins(f.read_text())[0]


def code_problems() -> list[str]:
    """The harness and the scoring code are the ones that scored X3 and rc5, here, on registry-v1 and nothing uncommitted."""
    old, p = old_pins(), []
    for rev in (f"{MAIN_REF}:eval", "HEAD:eval"):
        rc, out = mg.git("rev-parse", rev)
        if rc != 0 or out.strip() != old["EVAL_TREE"]:
            p.append(f"{rev} is tree {out.strip()[:12] or '?'}, not the pinned {old['EVAL_TREE'][:12]} (eval/ must stay unchanged)")
    rc, out = mg.git("status", "--porcelain", "--untracked-files=no", "--", "eval/")
    if rc != 0 or out.strip():
        p.append(f"{REPO} has uncommitted changes in eval/")
    for key, val in old.items():
        if key.startswith("CODE_") or key == "V95_GATE_BLOB":
            p += mg.blob_problems(key, val, (MAIN_REF, "HEAD"))
    if not (Path(old["JUDGE_SNAPSHOT"]) / "config.json").is_file():
        p.append(f"the judge model {old['JUDGE_SNAPSHOT']} is not there")
    return p


def check_pins(stage: str, t: Track, early: bool = False) -> tuple[dict, list[str]]:
    """(pins, problems) for a stage of a track. early: --before-approval, so RULES_COMMIT may still be TO_FILL."""
    f = REPO / PINS_REL
    if not f.is_file():
        return {}, [f"{f} is missing"]
    data = f.read_bytes()
    pins, p = v.parse_pins(data.decode())
    if mg.git_show(GATE_REF, PINS_REL) != data:
        p.append(f"{PINS_REL} differs from the file committed on {GATE_REF} (pins count only as committed)")
    p += [f"PINS: unknown key {k}" for k in sorted(set(pins) - set(SPECS))]
    for key, (kind, first, who) in SPECS.items():
        if key not in pins:
            p.append(f"PINS: key {key} missing")
            continue
        val = pins[key]
        if val == TO_FILL:
            if STAGES.index(first) <= STAGES.index(stage) and who in (None, t.no) and not (early and key == "RULES_COMMIT"):
                p.append(f"PINS: {key} is TO_FILL but needed for this step")
            continue
        bad = value_problem(key, kind, val)
        if bad:
            p.append(f"PINS: {key}={val[:90]}: {bad}")
        elif kind in ("file", "vfile") and who in (None, t.no):
            g = pin_file(pins, key)
            guard_files([g])
            if not g.is_file() or v.sha256_file(g) != v.FILE_PIN.fullmatch(val).group(1):
                p.append(f"PINS: {key}: {g} is missing or not the pinned file")
    for key, rel in (("GATE_SHA256", GATE_REL), ("SCORE_JOB_SHA256", JOB_REL)):
        want, c, g = pins.get(key), mg.git_show(GATE_REF, rel), REPO / rel
        if want != TO_FILL and (not g.is_file() or v.sha256_file(g) != want or c is None or hashlib.sha256(c).hexdigest() != want):
            p.append(f"{rel} is not the pinned file, here and as committed on {GATE_REF}")
    seen = pins.get("INDEPENDENT_CHECK", TO_FILL)
    m = re.fullmatch(r"PASS; ([^;]+); GATE_SHA256=[0-9a-f]{64} SCORE_JOB_SHA256=[0-9a-f]{64} RULES_TEXT_SHA256=[0-9a-f]{64}", seen)
    if seen != TO_FILL and (not m or re.search(r"(?i)\b(pass|fail\w*|false|not|no|never|open|pending|without|withheld|problems?)\b", m[1])):
        p.append("INDEPENDENT_CHECK does not say PASS, or it says FAIL or no PASS: the check did not end well")
    if seen != TO_FILL and not all(str(pins.get(k)) in seen for k in ("GATE_SHA256", "SCORE_JOB_SHA256", "RULES_TEXT_SHA256")):
        p.append("INDEPENDENT_CHECK does not name the pinned GATE_SHA256, SCORE_JOB_SHA256 and RULES_TEXT_SHA256: the check was of something else")
    if v.sha256_text(rule_text(MAIN_REF)) != pins.get("RULES_TEXT_SHA256"):
        p.append(f"the rules L-1 to L-4 on {MAIN_REF} are not the text this gate was written for (RULES_TEXT_SHA256): stop and ask")
    return pins, p + code_problems()


def require(stage: str, t: Track, early: bool = False) -> tuple[dict, dict | None]:
    """(pins, the approval or None): everything a stage relies on, or Refused."""
    pins, p = check_pins(stage, t, early)
    if p:
        raise Refused("pins: " + "; ".join(p[:12]) + (f" (+{len(p) - 12} more)" if len(p) > 12 else ""))
    if stage == "now" or (early and pins["RULES_COMMIT"] == TO_FILL):
        return pins, None
    return pins, approval(pins["RULES_COMMIT"], pins["RULES_TEXT_SHA256"], t)


# --- the rules file and the user's approval ---------------------------------------------------------------------------------
def doc_at(rev: str) -> str:
    raw = mg.git_show(rev, RULES_DOC)
    if raw is None:
        raise Refused(f"git show {rev}:{RULES_DOC} failed")
    return raw.decode()


def rule_text(rev: str) -> str:
    """The table of changed rules and L-1 to L-4 at a commit: from its headline to '## Approval' or the end of the file."""
    lines = doc_at(rev).split("\n")
    at = [i for i, x in enumerate(lines) if x.startswith(RULE_START)]
    if len(at) != 1:
        raise Refused(f"{RULES_DOC} at {rev[:12]}: '{RULE_START}' is not there exactly once")
    end = next((i for i in range(at[0], len(lines)) if lines[i].startswith(RULE_END)), len(lines))
    text = "\n".join(lines[at[0]:end]).rstrip() + "\n"
    if any(f"\n## {x}. " not in text for x in ITEMS):
        raise Refused(f"{RULES_DOC} at {rev[:12]}: one of the parts {', '.join(ITEMS)} is missing")
    return text


def approval_line(rev: str) -> dict:
    """The user's yes at a commit: the file's status line begins '**Status: APPROVED', and '## Approval' holds exactly one line '- L24-GATE: {json}'."""
    text, where = doc_at(rev), f"{RULES_DOC} at {rev[:12]}"
    status = [x for x in text.split("\n") if x.startswith("**Status:")]
    if len(status) != 1 or not re.match(r"\*\*Status: APPROVED\b", status[0]) or "PROPOSED" in status[0]:
        raise Refused(f"the rules are not approved: the status line of {where} does not begin '**Status: APPROVED', or it still says PROPOSED")
    sec = [p for p in re.split(r"(?m)^## ", text) if p.startswith("Approval")]
    got = [g3.bare(x) for p in sec for x in p.split("\n") if g3.bare(x).startswith("L24-GATE:")]
    if len(sec) != 1 or len(got) != 1 or sum(g3.bare(x).startswith("L24-GATE:") for x in text.split("\n")) != 1:
        raise Refused(f"the user's approval is not recorded: {where} does not hold exactly one line '- L24-GATE: {{json}}', in '## Approval'")
    try:
        d = json.loads(got[0].removeprefix("L24-GATE:"))
        ok = isinstance(d, dict) and set(d) == {"approved", "tracks", "at", "words"} and isinstance(d["words"], str) and d["words"].strip() and \
            all(isinstance(d[k], list) and d[k] and len(d[k]) == len(set(d[k])) and set(d[k]) <= set(of) for k, of in (("approved", ITEMS), ("tracks", TRACKS)))
        at = dt.datetime.fromisoformat(d["at"]) if ok else None
    except (ValueError, TypeError, AttributeError):
        ok, at = False, None
    if not ok or at.tzinfo is None:
        raise Refused(f"{where}: the L24-GATE line needs exactly approved (a list out of {', '.join(ITEMS)}), tracks (a list out of 3, 2), at (a time with "
                      "its zone) and words (the user's own)")
    return d


def text_since(rev: str, text_sha: str) -> dt.datetime:
    """Since when the rules have the text they have at rev: the time of the commit that last changed it. An older yes was for another text."""
    rc, out = mg.git("log", "--format=%H %cI", rev, "--", RULES_DOC)
    since = None
    for line in out.split("\n") if rc == 0 else []:
        try:
            commit, when = line.split()
            if v.sha256_text(rule_text(commit)) != text_sha:
                break
        except (ValueError, Refused):
            break
        since = mg.parse_time(when)
    if since is None:
        raise Refused(f"the history of {RULES_DOC} at {rev[:12]} cannot be read")
    return since


def approval(rev: str, text_sha: str, t: Track) -> dict:
    if rev == TO_FILL:
        raise Refused("the user has not approved the rules (RULES_COMMIT is TO_FILL): this step waits for the yes")
    d, when = approval_line(rev), g3.on_main(rev, "RULES_COMMIT")
    if v.sha256_text(rule_text(rev)) != text_sha:
        raise Refused(f"the approved text at {rev[:12]} is not the text this gate was written for: stop and ask")
    if approval_line(MAIN_REF) != d:
        raise Refused(f"the L24-GATE line on {MAIN_REF} is not the one of RULES_COMMIT: the approval changed")
    since = text_since(rev, text_sha)
    if not since <= dt.datetime.fromisoformat(d["at"]) <= when + dt.timedelta(minutes=5):
        raise Refused(f"the approval's time {d['at']} is not between the last change of the rules ({mg.iso(since)}) and its commit ({mg.iso(when)})")
    miss = [x for x in ITEMS if x not in d["approved"]] + ([] if t.no in d["tracks"] else [f"Track {t.no}"])
    if miss:
        raise Refused(f"the user's approval does not cover {', '.join(miss)}, which this gate needs")
    return {**d, "commit": rev, "committed_at": when, "rules_last_changed_at": since}


# --- the candidate file ------------------------------------------------------------------------------------------------------
CAND_FORMAT = "l24-candidate-1"
CAND_KEYS = {"format", "track", "run", "what", "kind", "choice", "start", "data", "training", "export", "package", "layers", "vocab_rows", "vocab_check", "P", "written_at"}
SHARES = ("questions", "answers", "items")               # of a vocabulary check: shares from 0 to 1; the items decide
KINDS = ("training", "blend")
CAND_WORDS = ("what", "choice", "written_at")            # may still change until the authorization, for example to say why a tie went this way
READER_TEXTS = ("README.md", "MMBU_EVAL.md", "TRAINING_DATA.md", "LICENSE", "LICENSE.base-model")      # may still change after the scoring: no model reads them
TIME_RX = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\S*) ")
LAYER_RX = re.compile(r"model\.language_model\.layers\.(\d+)\.")
SHARD_RX = re.compile(r"model(-\d{5}-of-\d{5})?\.safetensors")


def cand_problems(t: Track, c) -> list[str]:
    """What is wrong in the form of a candidate file (no file is opened)."""
    if not isinstance(c, dict) or set(c) != CAND_KEYS:
        return [f"its keys are not {', '.join(sorted(CAND_KEYS))}"]

    def text(x):
        return isinstance(x, str) and bool(x.strip())

    def count(x):
        return isinstance(x, int) and not isinstance(x, bool) and x > 0

    def sha(x):
        return isinstance(x, str) and bool(v.HEX64.fullmatch(x))

    def table(x, keys, need):
        return isinstance(x, list) and len(x) >= need and all(isinstance(y, dict) and set(y) == keys for y in x)

    def folder(x):
        return isinstance(x, dict) and set(x) == {"dir", "files"} and text(x["dir"]) and x["dir"].startswith("/") and isinstance(x["files"], dict) and \
            all(sha(h) for h in x["files"].values()) and "config.json" in x["files"] and any(n.endswith(".safetensors") for n in x["files"])
    p = []
    if (c["format"], c["track"]) != (CAND_FORMAT, t.no):
        p.append(f"format {c['format']!r} and track {c['track']!r}, not {CAND_FORMAT!r} and {t.no}")
    if not isinstance(c["run"], str) or not re.fullmatch(rf"{t.prefix}[a-z0-9_]{{1,50}}", c["run"]):
        p.append(f"run {c['run']!r} is not {t.prefix}<small letters, digits, _>")
    p += [f"{k} is empty" for k in ("what", "choice") if not text(c[k])]
    if c["kind"] not in KINDS:
        p.append(f"kind {c['kind']!r} is not one of {', '.join(KINDS)}")
    one = c["kind"] == "training"
    if not table(c["start"], {"name", "dir", "digest"} | (set() if one else {"weight"}), 1) or len(c["start"]) != (1 if one else 2) or \
            not all(text(x["name"]) and text(x["dir"]) and sha(x["digest"]) for x in c["start"]):
        p.append("start needs name, dir and digest (kind training: of the one start model; blend: of the two models in it, each with its weight)")
    elif not one:
        w = [v.dec(x["weight"]) if isinstance(x["weight"], (int, float)) and not isinstance(x["weight"], bool) else None for x in c["start"]]
        if None in w or sum(w) != 1 or not all(WEIGHTS[0] <= x <= WEIGHTS[1] for x in w):
            p.append("the weights of a blend must add up to exactly 1 and lie between -0.25 and 1.25 (L-2: a step of at most 125%)")
    if not table(c["data"], {"file", "sha256", "rows"}, 1) or not all(text(x["file"]) and sha(x["sha256"]) and count(x["rows"]) for x in c["data"]):
        p.append("data needs file, sha256 and rows of every training file")
    if not table(c["training"], {"log", "sha256", "ended"}, 1 if one else 0) or \
            not all(text(x["log"]) and sha(x["sha256"]) and text(x["ended"]) and TIME_RX.match(x["ended"]) for x in c["training"]):
        p.append("training needs log, sha256 and ended (the log's line, with its time, that says the training is over)")
    p += [f"{k} needs dir and files, with config.json and safetensors" for k in ("export", "package") if not folder(c[k])]
    p += [f"{k} is not a count" for k in ("layers", "vocab_rows") if not count(c[k])]
    k = c["vocab_check"]
    if k is not None and not (isinstance(k, dict) and set(k) == {"file", "sha256", "rows", *SHARES} and text(k["file"]) and sha(k["sha256"]) and count(k["rows"]) and
                              all(isinstance(k[x], (int, float)) and not isinstance(k[x], bool) and 0 <= k[x] <= 1 for x in SHARES)):
        p.append("vocab_check needs file, sha256, rows and the shares questions, answers and items from 0 to 1, or null if the package keeps every row")
    if not isinstance(c["P"], dict) or set(c["P"]) != {"active", "total"} or not all(count(x) for x in c["P"].values()):
        p.append("P needs active and total")
    return p


def candidate(t: Track, pins: dict) -> tuple[dict, str]:
    """(the candidate file's content, its sha256), as pinned."""
    key = f"{t.name}_CANDIDATE"
    sha, f = v.FILE_PIN.fullmatch(pins[key]).groups()
    guard_files([f])
    if not Path(f).is_file() or v.sha256_file(Path(f)) != sha:
        raise Refused(f"{key}: {f} is missing or not the pinned file")
    c = v.load_json(Path(f), "the candidate file")
    p = cand_problems(t, c)
    if p:
        raise Refused(f"the candidate file {f}: " + "; ".join(p))
    guard_paths(c)
    return c, sha


def same_candidate(c: dict, rec: dict) -> bool:
    """The candidate of a record is this one, apart from the words about it."""
    return {k: x for k, x in c.items() if k not in CAND_WORDS} == {k: x for k, x in rec["candidate"].items() if k not in CAND_WORDS}


def model_time(d: Path) -> dt.datetime:
    """When the newest file that a model reads was written."""
    return max(v.file_time(f) for f in Path(d).iterdir() if f.is_file() and f.name not in READER_TEXTS)


def no_folders(pkg: Path) -> list[str]:
    """A package holds files only: code in a subfolder would be uploaded with it."""
    more = sorted(f.name for f in pkg.iterdir() if not f.is_file()) if pkg.is_dir() else []
    return [f"entries that are not files: {', '.join(more[:5])}"] if more else []


def folder_check(x: dict, what: str) -> dict[str, str]:
    """Every file of a folder has the sha256 of the candidate file; the texts for readers may differ. Returns those that do."""
    if what == "package" and (more := no_folders(Path(x["dir"]))):
        raise Refused(f"wrong {what} {x['dir']}: {more[0]}")
    have = file_hashes(Path(x["dir"]))
    diff = sorted(n for n in {*have, *x["files"]} if have.get(n) != x["files"].get(n))
    bad = [n for n in diff if n not in READER_TEXTS]
    if bad:
        raise Refused(f"wrong {what} {x['dir']}: not as the candidate file says: {', '.join(bad[:5])}" + (f" (+{len(bad) - 5} more)" if len(bad) > 5 else ""))
    return {n: have.get(n, "gone") for n in diff}


def guard_files(paths) -> None:
    """Refused, before anything is opened, if a path or an entry of a folder leads into a quarantined folder."""
    v.mods()                             # puts this checkout on sys.path
    from data_engine.guard import ComplianceError, assert_not_quarantined
    try:
        for p in map(Path, paths):
            assert_not_quarantined(p)
            for f in p.iterdir() if p.is_dir() else ():
                assert_not_quarantined(f)
    except ComplianceError as e:
        raise Refused(str(e)) from None


def guard_paths(c: dict) -> None:
    guard_files([c["export"]["dir"], c["package"]["dir"], *(x["dir"] for x in c["start"]), *(x["file"] for x in c["data"]), *(x["log"] for x in c["training"]),
                 *([c["vocab_check"]["file"]] if c["vocab_check"] else [])])


def training_check(c: dict) -> str:
    """The training's end (or the blend's time) is before the cutoff; returns the latest of these times."""
    ends = []
    for x in c["training"]:
        f = Path(x["log"])
        if not f.is_file() or v.sha256_file(f) != x["sha256"]:
            raise Refused(f"the training log {f} is missing or not the pinned file")
        if x["ended"] != last_line(f):
            raise Refused(f"{x['ended'][:90]!r} is not the line of the training log {f} that says the training ended")
        ends.append(mg.parse_time(TIME_RX.match(x["ended"]).group(1)))
    if c["kind"] == "blend":
        ends.append(max(v.file_time(f) for f in Path(c["export"]["dir"]).glob("*.safetensors")))
    if max(ends) > TRAINED_BY:
        raise Refused(f"{c['run']} was finished at {mg.iso(max(ends))}, after {mg.iso(TRAINED_BY)}: it cannot be a candidate (L-4)")
    return mg.iso(max(ends))


def last_line(log: Path) -> str:
    """The line of a training log that says the training ended, with its time: the last 'swift exit' line, and it says 0."""
    if not log.is_file():
        raise Refused(f"the training log {log} is missing")
    got = [x for x in log.read_text(errors="replace").splitlines() if TIME_RX.match(x) and x.split(" ", 1)[1].startswith("swift exit ")]
    if not got or got[-1].split(" ", 1)[1] != "swift exit 0":
        raise Refused(f"{log} holds no line '<time> swift exit 0' as its last 'swift exit' line: the training did not end, or it failed")
    return got[-1]


# --- how the weights were made -------------------------------------------------------------------------------------------------
NUM = r"-?\d+(?:\.\d+)?"
MIX_TWO = re.compile(rf"\S+ = (/\S+) \+ ({NUM}) \* \((/\S+) - (/\S+)\)")                                      # mixg.py: base + factor x (other - base)
MIX_BACK = re.compile(rf"\S+ = ({NUM}) \* \((/\S+)\) \+ {NUM} \* Qwen3\.6-35B-A3B \(same experts\) on the trained tensors")     # mixs.py: with the original
CUT = re.compile(r"(/\S+) without text layers \[[0-9, ]+\]: \d+ layers left")                                       # cut.py: fewer text layers


def origin_step(t: Track, d: Path, known: dict) -> dict:
    """How the model in folder d was made, from the records that the round's scripts left there (run97.sh, avg97.py, mixg.py, mixs.py, cut.py):
    {model, name, kind, from: {folder: weight}, records: {file: sha256}, ...}. known: {data file: sha256}. Nothing is opened before the guard."""
    guard_files([d])
    out = {"model": str(d), "name": d.parent.name if d.name == "export" else d.name, "from": {}, "records": {}}

    def read(f: Path) -> str:
        guard_files([f])
        if not f.is_file():
            raise Refused(f"no record says how {d} was made: {f} is missing")
        out["records"][str(f)] = v.sha256_file(f)
        return f.read_text(errors="replace")
    if d in [x.resolve() for x in t.original]:
        return {**out, "kind": "original", "name": "the original model"}
    if d.is_relative_to(mg.CKPT.resolve()):
        return {**out, "kind": "earlier", "name": t.ref if d == (mg.CKPT / t.ref_run / "export").resolve() else out["name"]}
    if not (d / "average_report.json").exists():                            # the average keeps its start's small files, also an old MIX.txt
        mix = read(d / "MIX.txt").split("\n")[0] if (d / "MIX.txt").exists() else ""
        if mix.startswith(f"{d.name} = "):                                   # else the file came with a source folder, or a later mix wrote through a link
            if (m := MIX_TWO.fullmatch(mix)) and Path(m[1]).resolve() == Path(m[4]).resolve() != Path(m[3]).resolve():
                return {**out, "kind": "mix", "from": {str(Path(m[1]).resolve()): 1 - Fraction(m[2]), str(Path(m[3]).resolve()): Fraction(m[2])}}
            if (m := MIX_BACK.fullmatch(mix)) and t.no == 3:
                return {**out, "kind": "mix", "from": {str(t.original[0].resolve()): 1 - Fraction(m[1]), str(Path(m[2]).resolve()): Fraction(m[1])}}
        elif (d / "CUT.txt").exists() and (m := CUT.fullmatch(read(d / "CUT.txt").split("\n")[0])):
            return {**out, "kind": "cut", "from": {str(Path(m[1]).resolve()): Fraction(1)}}
        raise Refused(f"no record says how {d} was made: it holds no average_report.json, and " + (f"its MIX.txt says {mix[:150]!r}" if mix else "no MIX.txt"))
    run, bad = d.parent, []
    guard_files([run, run / "ckpt"])
    rep, args = json.loads(read(d / "average_report.json")), [json.loads(read(f)) for f in sorted(run.glob("ckpt/v*/args.json"))]
    plan = dict(x.split("=", 1) for x in read(run / "env.first").splitlines() if "=" in x and not x.startswith("#"))
    if not args:
        raise Refused(f"no record says how {d} was made: {run}/ckpt/v*/args.json is missing")
    start, data, steps = Path(rep["start"]).resolve(), Path(plan["DATA"]).resolve(), args[0]["max_steps"]
    if any(Path(x).resolve() != start for x in (plan["START"], *(a["model"] for a in args))):
        bad.append("they name more than one start model")
    if any([Path(x).resolve() for x in a["dataset"]] != [data] or a["max_steps"] != steps for a in args):
        bad.append("they name more than one data file or number of steps")
    if any(a.get("resume_from_checkpoint") and run / "ckpt" not in Path(a["resume_from_checkpoint"]).resolve().parents for a in args):
        bad.append("it went on from a checkpoint of another training")
    if steps % 8 or sorted(Path(x).resolve() for x in rep["snapshots"]) != sorted((run / "snap" / f"checkpoint-{steps * k // 8}").resolve() for k in EIGHTHS):
        bad.append("it is not the average of this training's five snapshots at 50, 62.5, 75, 87.5 and 100%")
    guard_files([data])
    if not data.is_file() or (known.get(str(data)) or v.sha256_file(data)) != plan["DATA_SHA"]:
        bad.append(f"the data file {data} is missing or not the one that it was trained on")
    read(run / "log")
    ended = last_line(run / "log")
    if mg.parse_time(TIME_RX.match(ended).group(1)) > TRAINED_BY:
        bad.append(f"the training ended after {mg.iso(TRAINED_BY)}")
    if bad:
        raise Refused(f"the records of {d} do not fit: " + "; ".join(bad))
    return {**out, "kind": "training", "name": run.name, "from": {str(start): Fraction(1)}, "data": str(data), "data_sha256": plan["DATA_SHA"], "steps": steps, "log": str(run / "log"), "ended": ended}


def made_of(steps: dict, d: str) -> dict:
    """{trained or earlier model: its weight in d}. Mixes of mixes are worked out; a step from the start of a model's own training counts as it stands (L-2)."""
    s, out = steps[d], collections.Counter()
    if s["kind"] not in ("mix", "cut"):
        return {d: Fraction(1)}
    if any(steps[x]["kind"] == "training" and {*steps[x]["from"], x} == {*s["from"]} for x in s["from"]):
        return dict(s["from"])
    for x, w in s["from"].items():
        for k, y in made_of(steps, x).items():
            out[k] += w * y
    return dict(out)


def origin_check(t: Track, c: dict) -> dict:
    """The candidate file's start models, weights, data files and logs are those of the records beside the export, followed back to models from before this
    round (reading 11). c: kind, start, data, training and export of the file. Returns the steps, sources first, and the weights worked out."""
    exp, steps = str(Path(c["export"]["dir"]).resolve()), {}
    known, logs = {str(Path(x["file"]).resolve()): x["sha256"] for x in c["data"]}, {str(Path(x["log"]).resolve()) for x in c["training"]}

    def follow(d: str, via: tuple) -> None:
        if d in via or len(via) > 20:
            raise Refused(f"the records of {d} lead back to itself")
        if d not in steps:
            try:
                s = origin_step(t, Path(d), known)
            except (ValueError, KeyError, TypeError, AttributeError, OSError) as e:
                raise Refused(f"the records of {d} cannot be read ({type(e).__name__}: {e})") from None
            for x in s["from"]:
                follow(x, (*via, d))
            steps[d] = s
    follow(exp, ())
    last, bad, made = steps[exp], [], [s for s in steps.values() if s["kind"] == "training"]
    said = {str(Path(x["dir"]).resolve()): v.dec(x.get("weight", 1)) for x in c["start"]}
    if last["kind"] != {"training": "training", "blend": "mix"}[c["kind"]] or said != last["from"] or len(said) != len(c["start"]):
        bad.append("another start, other weights or another kind")
    if any(steps[x]["kind"] == "original" for s in made for x in s["from"]):
        bad.append("a training that starts from the original model, not from one of ours")
    parts = made_of(steps, exp)
    if not all(WEIGHTS[0] <= w <= WEIGHTS[1] for w in parts.values()):
        bad.append("worked out it is " + " + ".join(f"{float(w):g} x {steps[d]['name']}" for d, w in parts.items()) + ", and no weight may lie outside -0.25 to 1.25 (L-2: a step of at most 125%)")

    def before(d):                                                           # the models that d was trained from, step by step
        return {x for y in steps[d]["from"] for x in (y, *before(y))} if steps[d]["kind"] == "training" else set()
    far = [steps[d]["name"] for d, w in parts.items() if w < 0 and not any(y > 0 and d in before(k) for k, y in parts.items())]
    if far:
        bad.append(f"it goes away from {', '.join(far)}, which is not the start of a training in it (L-2: a step of up to 125% from a model's start)")
    # the last training alone, or every training of the round behind the model; a mix has more than one source, so all of them
    if made and not any((set(known), logs) == ({s["data"] for s in m}, {s["log"] for s in m}) for m in ([made, [last]] if last["kind"] == "training" else [made])):
        bad.append("other data files or logs than " + ", ".join(x for s in made for x in (s["data"], s["log"])))
    if logs and not made:
        bad.append("training logs, but no training of this round is behind the model")
    out = {"steps": list(steps.values()), "weights": parts, "data_and_logs_checked": bool(made)}
    if bad:
        raise Refused(f"the candidate file does not say what the records of {exp} say: {'; '.join(bad)}. The records: {origin_text(out)}")
    return out


def origin_text(o: dict) -> str:
    name, L = {s["model"]: s["name"] for s in o["steps"]}, []
    for s in o["steps"]:
        src = " + ".join(f"{float(w):g} x {name[d]}" for d, w in s["from"].items())
        if s["kind"] == "training":
            L.append(f"{s['name']} = {name[next(iter(s['from']))]} trained for {s['steps']:,} steps on {Path(s['data']).parent.name}/{Path(s['data']).name} until {s['ended'].split(' ')[0]}, average of 5 snapshots")
        elif s["from"]:
            L.append(f"{s['name']} = {src}" + (" with fewer text layers" if s["kind"] == "cut" else ""))
    return "; ".join(L or ["no step of this round"]) + ("" if o["data_and_logs_checked"] else "; no training of this round is behind it, so its data files are only what the candidate file says")


# --- the package --------------------------------------------------------------------------------------------------------------
def token_key(k: str) -> bool:
    return k.endswith(("_token_id", "_token_ids"))


def config_diff(a, b, free, at: str = "") -> list[str]:
    """The keys in which two configs differ, without those that free(key) allows."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [x for k in sorted({*a, *b}) if not free(k) for x in ([f"{at}{k}"] if (k in a) != (k in b) else config_diff(a[k], b[k], free, f"{at}{k}."))]
    return [] if a == b else [at.rstrip(".")]


def package_facts(t: Track, pkg: Path) -> tuple[dict, list[str]]:
    """({layers, vocab_rows, active, total}, problems) of a package, from its files alone. It must be the uploaded package's model with other values in the
    weights, and possibly fewer vocabulary rows and (Track 3) fewer text layers: same tensors, types and shapes, same settings, no other files."""
    p, ref = [], t.ref_package
    names = {f.name for f in pkg.iterdir() if f.is_file()} if pkg.is_dir() else set()
    p += no_folders(pkg)
    more = sorted(n for n in names if not SHARD_RX.fullmatch(n) and n not in READER_TEXTS and not (ref / n).is_file())
    if more:
        p.append(f"files that {t.ref}'s package does not have (code or working files): {', '.join(more[:5])}")
    for n in ("mmbu_eval.yaml", "preprocessor_config.json", "video_preprocessor_config.json", "chat_template.jinja"):
        if n not in names or (pkg / n).read_bytes() != (ref / n).read_bytes():
            p.append(f"{n} is missing or not {t.ref}'s")
    for n in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "model.safetensors.index.json"):
        if n not in names:
            p.append(f"{n} is missing")
    cfg, rcfg = (v.load_json(d / "config.json", f"config of {d}") for d in (pkg, ref))
    tc, rtc = cfg.get("text_config") or {}, rcfg.get("text_config") or {}
    n, lt = tc.get("num_hidden_layers"), tc.get("layer_types")
    if n not in t.layers or lt != (rtc.get("layer_types") or [])[:n]:
        p.append(f"{n} text layers with {len(lt or [])} layer types; allowed are {', '.join(map(str, t.layers))}, in {t.ref}'s pattern")
        n = rtc["num_hidden_layers"]
    diff = config_diff(cfg, rcfg, lambda k: token_key(k) or k in ("num_hidden_layers", "layer_types", "vocab_size"))
    if "generation_config.json" in names:
        diff += [f"generation_config: {x}" for x in config_diff(*(json.loads((d / "generation_config.json").read_text()) for d in (pkg, ref)), token_key)]
    if "tokenizer_config.json" in names:
        diff += [f"tokenizer_config: {x}" for x in config_diff(*(v.load_json(d / "tokenizer_config.json", f"tokenizer settings of {d}") for d in (pkg, ref)), lambda k: k == "added_tokens_decoder")]
    if diff:
        p.append(f"settings that differ from {t.ref}'s package: {', '.join(diff[:6])}")
    T, R = mg.tensors(pkg), mg.tensors(ref)
    want = {k for k in R if not (m := LAYER_RX.match(k)) or int(m.group(1)) < n}
    if set(T) != want:
        p.append(f"tensors that {t.ref}'s package does not have in these layers: {sorted(set(T) - want)[:3]}, missing: {sorted(want - set(T))[:3]}")

    def form(k, x):
        return x["dtype"], x["shape"][1:] if k in mg.VOCAB_TENSORS else x["shape"]
    bad = [k for k in sorted(want & set(T)) if form(k, T[k]) != form(k, R[k])]
    if bad:
        p.append(f"tensors of another type or shape than in {t.ref}'s package: {bad[:3]}")
    rows = {T[k]["shape"][0] for k in mg.VOCAB_TENSORS if k in T}
    if rows != {tc.get("vocab_size")}:
        p.append(f"vocabulary rows {sorted(rows)}, the config says {tc.get('vocab_size')}")
    total = sum(mg.numel(x["shape"]) for k, x in T.items() if not k.startswith("mtp."))
    active = total
    if t.no == 3:
        c = mg.census(pkg)
        total, active = c["total"], c["active"]
        if c["mtp_tensors"] or c["layers_not_E"] or c["other_expert_tensors"] or (c["routed_layers"], c["routers"]) != (n, n):
            p.append(f"the experts are not complete: {c['layers_not_E']} {c['other_expert_tensors']}, {c['routed_layers']} layers, {c['routers']} routers")
        if active > mg.MOE_CAP_ACTIVE or total > mg.MOE_CAP_TOTAL:
            p.append(f"over the size limits of 4B active and 12B total: {active:,} and {total:,}")
    return {"layers": n, "vocab_rows": max(rows, default=0), "active": active, "total": total}, p


def vocab_check(f: Path) -> tuple[dict, list[int]]:
    """({file, sha256, rows and the shares}, the rows of the export that the list keeps) of a calculation for a smaller vocabulary (L-4, Size). The file is JSON with
    rows, list_file, list_sha256 and the shares share_questions, share_answers and share_items from 0 to 1 (also accepted: without 'share_'; README.md)."""
    guard_files([f])
    k = v.load_json(f, "the check of the word pieces")
    said = {x: [k[y] for y in (f"share_{x}", x) if y in k] for x in SHARES} if isinstance(k, dict) else {}
    if not said or not {"rows", "list_file", "list_sha256"} <= set(k) or any(not y or y != y[:1] * len(y) for y in said.values()):
        raise Refused(f"{f} needs rows, list_file, list_sha256, share_questions, share_answers and share_items, each with one value")
    lst = Path(str(k["list_file"]))
    guard_files([lst])
    if not lst.is_file() or v.sha256_file(lst) != k["list_sha256"]:
        raise Refused(f"the list of rows {lst} is missing or not the one that {f} is about")
    keep = json.loads(lst.read_text())
    if not isinstance(keep, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in keep) or len(set(keep)) != k["rows"]:
        raise Refused(f"{lst} is not a list of {k['rows']} rows")
    return {"file": str(f), "sha256": v.sha256_file(f), "rows": k["rows"], **{x: y[0] for x, y in said.items()}}, sorted(set(keep))


def vocab_problems(t: Track, rows: int, k: dict | None) -> list[str]:
    """L-4, Size: only Track 3 may keep fewer vocabulary rows than the uploaded package, and only with a calculation that says how many items that touches."""
    R = mg.tensors(t.ref_package)
    full = max(R[x]["shape"][0] for x in mg.VOCAB_TENSORS if x in R)
    if t.no == 2:
        return [] if rows == full else [f"{rows:,} vocabulary rows; Track 2 keeps the {full:,} of {t.ref} (L-4 allows fewer only for Track 3)"]
    if rows >= full:
        return []
    if k is None:
        return [f"{rows:,} vocabulary rows are fewer than the {full:,} of {t.ref}, and no check of the word pieces is named (L-4, Size; --vocab-check)"]
    p = []
    if vocab_check(Path(k["file"]))[0] != k:
        p.append(f"the check of the word pieces {k['file']} is not as the candidate file says")
    if k["rows"] > rows:                                                    # the trim may keep a few rows more than the list, for our own texts
        p.append(f"the check of the word pieces is about {k['rows']:,} rows, the package has only {rows:,}")
    if v.dec(k["items"]) > VOCAB_LIMIT:
        p.append(f"{100 * k['items']:.2f}% of the items would be written with other word pieces (L-4: at most 1%)")
    return p


def package_check(t: Track, c: dict) -> dict:
    """The package's facts, equal to the candidate file's."""
    facts, p = package_facts(t, Path(c["package"]["dir"]))
    said = {"layers": c["layers"], "vocab_rows": c["vocab_rows"], **c["P"]}
    p += vocab_problems(t, facts["vocab_rows"], c["vocab_check"])
    if facts != said:
        p.append(f"counted {facts}, the candidate file says {said}")
    if p:
        raise Refused(f"wrong package {c['package']['dir']}: " + "; ".join(p))
    return facts


def same_model(pkg: Path, exp: Path, keep: list[int] | None = None) -> dict:
    """The package holds the export's weights byte for byte; every row of its vocabulary tables is one row of the export's, the same in both tables. keep: the
    export's rows that the checked list keeps; all of them must be there."""
    s = mg.same_weights(pkg, exp)
    if not s["ok"]:
        raise Refused(f"the package is not the export apart from the vocabulary: {s['why']}")
    A, B = mg.tensors(pkg), mg.tensors(exp)
    names = [k for k in mg.VOCAB_TENSORS if k in A]
    if names != [k for k in mg.VOCAB_TENSORS if k in B] or any((A[k]["dtype"], A[k]["shape"][1:]) != (B[k]["dtype"], B[k]["shape"][1:]) for k in names):
        raise Refused("the vocabulary tables of package and export have another type or width")

    def rows(x):
        with open(x["file"], "rb") as f:
            f.seek(x["start"])
            raw = f.read(x["end"] - x["start"])
        w = len(raw) // x["shape"][0]
        return [hashlib.blake2b(raw[i:i + w], digest_size=16).digest() for i in range(0, len(raw), w)]
    have, got = (list(zip(*(rows(x[k]) for k in names))) for x in (B, A))
    every = set(have)
    bad = sum(x not in every for x in got)
    if bad:
        raise Refused(f"{bad} vocabulary rows of the package are not rows of the export")
    here = set(got)
    lost = sum(not 0 <= i < len(have) or have[i] not in here for i in keep or [])
    if lost:
        raise Refused(f"{lost} of the {len(keep):,} vocabulary rows that the check of the word pieces is about are not in the package")
    return {"tensors_equal": s["tensors_compared"], "vocabulary_rows_found_in_export": len(got), "rows_of_the_checked_list": len(keep or [])}


def candidate_check(t: Track, c: dict, deep: bool) -> dict:
    """The candidate as its file describes it. deep: also the start models, the export, the data and the logs (once, before the scoring)."""
    out = {"package_texts_changed": folder_check(c["package"], "package"), "facts": package_check(t, c)}
    if deep:
        out["finished_at"] = training_check(c)
        out["origin"] = origin_check(t, c)
        folder_check(c["export"], "export")
        out["same_model"] = same_model(Path(c["package"]["dir"]), Path(c["export"]["dir"]), vocab_check(Path(c["vocab_check"]["file"]))[1] if c["vocab_check"] else None)
        for x in c["start"]:
            if digest_of(file_hashes(Path(x["dir"]))) != x["digest"]:
                raise Refused(f"wrong start model {x['dir']}: its files are not those of the candidate file")
        for x in c["data"]:
            f = Path(x["file"])
            if not f.is_file() or v.sha256_file(f) != x["sha256"]:
                raise Refused(f"wrong data file {f}: missing or another sha256 than in the candidate file")
    return out


# --- questions, verdicts, sides ------------------------------------------------------------------------------------------------
def load_items(pins: dict) -> dict[str, tuple[list, list | None]]:
    """The questions of every set through eval.msv, from the pinned files."""
    M, out = v.mods(), {}
    for s, x in SETS.items():
        rows = []
        for i, raw in enumerate(x.raw, 1):
            if raw is None:
                rows.append(None)
                continue
            f = Path(M["resolve"](MSV / raw))
            if f != pin_file(pins, f"ITEMS_{s.upper()}_P{i}"):
                raise Refused(f"eval.msv reads {raw} from {f}, not from the pinned file")
            rows.append(M["read_items"](MSV / raw))
        out[s] = (rows[0], rows[1])
    return out


def pairs_in(d: Path) -> list[tuple[Path, Path]]:
    return [(x / "pending.jsonl", x / "verdicts.jsonl") for x in sorted(d.glob("S_*")) if (x / "pending.jsonl").is_file() and (x / "verdicts.jsonl").is_file()]


def history_pairs() -> list[tuple[Path, Path]]:
    """Every judge pair made before this gate's own, in the order of scratch/lift24/sc.py."""
    return v.global_pairs() + [x for r in PAIR_ROOTS for x in pairs_in(W / r)]


def verdicts(t: Track, scoring: dict):
    """The verdicts: the pairs frozen at begin, unchanged, then this track's own."""
    old = [(Path(f["requests"]), Path(f["verdicts"])) for f in scoring["judge_pairs"]]
    cache = v.Cache(old + pairs_in(ROOT / "judge" / t.name))
    if cache.files[:len(old)] != scoring["judge_pairs"]:
        raise Refused("a judge pair that was listed when the scoring began has changed")
    return cache


def once(rows: list[dict], a: dict, what: str) -> dict[str, int]:
    """Right or wrong by question id; every id once."""
    c = {i: x for (i, _), x in a["c"].items()}
    if len(c) != len(rows):
        raise Refused(f"{what}: a question id occurs twice")
    return c


def score_counting(rows: list[dict], preds: list[dict], what: str) -> dict:
    """The counting set as scratch/lift24/own.py scores it: the official parser, then an exact match with the right number, never a judge. Same result
    as v95_gate.score_pass1, which would ask for a verdict on every other number."""
    M = v.mods()
    it, seen = {r["id"]: r for r in rows}, collections.Counter()
    c, ok, cut, g1, g2 = {}, 0, 0, 0, 0
    for p in preds:
        if p["id"] not in it:
            continue
        x = M["parse_pass1"](p["raw"], M["key"], bool(p.get("opened_think")))
        c[p["id"], seen[p["id"]]] = int(bool(M["pass1_correct"](it[p["id"]], x, None)))
        seen[p["id"]] += 1
        ok, cut = ok + (x.status == "ok"), cut + bool(p.get("truncated"))
        g1, g2 = g1 + bool(M["grader"](p["raw"])), g2 + any(rx.search(p["raw"]) for _, rx in v.COMPLIANCE_GRADER)
    if seen != collections.Counter(r["id"] for r in rows):
        raise Refused(f"{what}: predictions do not cover each question exactly once")
    return {"c": c, "ok": ok, "n": len(c), "judged_null": [], "truncated": cut, "grader_guard": g1, "grader_compliance": g2}


def score_fields(rows: list[dict], preds: list[dict]) -> dict:
    """Pass 2 field by field: {id: credits}, one entry per id (the last row and reply of an id count, as in scratch/lift24/sc.py)."""
    M, it = v.mods(), {r["id"]: r for r in rows}
    credit, absent, cut, lost = {}, 0, 0, 0
    for p in preds:
        if p["id"] not in it:
            continue
        gt = it[p["id"]]["metadata_gt"]
        want, x = M["fields_for"](gt), M["parse_pass2"](p["raw"], list(gt), bool(p.get("opened_think")))
        credit[p["id"]] = [v.exact(M["meta_field_credit"](f, x.values.get(f), want[f])) for f in gt]
        absent += sum(z in ("missing", "key_case_mismatch") for z in x.field_status.values())
        cut, lost = cut + bool(p.get("truncated")), lost + (bool(p.get("truncated")) and x.status != "ok")
    return {"credit": credit, "fields_absent": absent, "cut": cut, "cut_unparsed": lost}


def score_side(name: str, files: dict[str, tuple[Path, Path | None]], items: dict, cache) -> dict[str, dict]:
    """A model's own-set results: {set: {p1: {id: 0 or 1}, p2: {id: credits}, p2_items: the older reading, counts, files}}."""
    out = {}
    for s, (f1, f2) in files.items():
        (r1, r2), what = items[s], f"{name} on {s}"
        for f in (f1, f2):
            if f is not None and not f.is_file():
                raise Refused(f"{what}: no predictions {f}")
        a = score_counting(r1, v.jsonl(f1), what) if s == "m1" else v.score_pass1(r1, v.jsonl(f1), cache, what)
        x = {"p1": once(r1, a, what), "unreadable_verdicts": len(a["judged_null"]), "files": {str(f1): v.sha256_file(f1)},
             "pass1": {"replies": a["n"], "parsed": a["ok"], "cut": a["truncated"], "grader": a["grader_guard"] + a["grader_compliance"]}}
        if f2 is not None:
            preds = v.jsonl(f2)
            b, c = v.score_pass2(r2, preds, what), score_fields(r2, preds)
            x.update(p2=c["credit"], p2_items=b["c"], pass2={"replies": b["n"], "parsed": b["ok"], "cut": b["truncated"], "cut_unparsed": c["cut_unparsed"],
                                                            "fields_absent": c["fields_absent"], "grader": b["grader_guard"] + b["grader_compliance"]})
            x["files"][str(f2)] = v.sha256_file(f2)
        out[s] = x
    return out


# --- the bars of L-3 and the number E of L-2 -------------------------------------------------------------------------------------
def boxes(r: dict) -> bool:
    return r["task"].startswith("object")


def spread(diff: list, weight: list) -> tuple[float, float]:
    """The 95% range of sum(diff) / sum(weight) when the questions are drawn again 4,000 times (fixed seed; reported only)."""
    import numpy as np
    kinds, times = np.unique(np.array([[float(a), float(b)] for a, b in zip(diff, weight)]), axis=0, return_counts=True)
    drawn = np.random.default_rng(24).multinomial(len(diff), times / times.sum(), size=v.BOOT)
    m = np.sort((drawn @ kinds[:, 0]) / (drawn @ kinds[:, 1]))
    return float(m[int(0.025 * v.BOOT)]), float(m[int(0.975 * v.BOOT) - 1])


def compare(x: dict, r: dict, ids: list, limit=None) -> dict:
    """Candidate against reference over the same questions. x, r: {id: 0 or 1} or {id: [credits]}. Percent and points; exact Fractions inside."""
    if not ids or any(i not in x or i not in r for i in ids):
        raise Refused("the two models were not scored on the same questions")
    many = isinstance(x[ids[0]], list)
    a, b = ([sum(s[i], Fraction(0)) if many else Fraction(s[i]) for i in ids] for s in (x, r))
    w = [len(x[i]) if many else 1 for i in ids]
    p, q, n = sum(a) / sum(w), sum(b) / sum(w), sum(w)
    out = {"n": len(ids), "candidate": p, "reference": q, "diff": p - q, "range95": spread([i - j for i, j in zip(a, b)], w)}
    if many:
        out["fields"] = n
    if limit is not None:
        out.update(limit=Fraction(limit) * PCT, passed=p - q >= Fraction(limit) * PCT)
    return out


def dataset_mean(groups: list[tuple[list[dict], dict]]) -> tuple[Fraction, int]:
    """(the mean of the datasets' accuracies, how many datasets): every dataset counts the same, over all sets that hold it."""
    ds = collections.defaultdict(list)
    for rows, c in groups:
        for r in rows:
            ds[r["dataset_id"]].append(c[r["id"]])
    return sum((Fraction(sum(x), len(x)) for x in ds.values()), Fraction(0)) / len(ds), len(ds)


def proxy_rows(items: dict) -> list[dict]:
    rows = [r for r in items["unseen_v92"][0] if r["dataset_id"] not in CHANCE]
    if len({r["dataset_id"] for r in items["unseen_v92"][0]}) - len({r["dataset_id"] for r in rows}) != len(CHANCE):
        raise Refused(f"the proxy does not hold {' and '.join(CHANCE)}")
    return rows


def deciding_number(t: Track, items: dict, X: dict, P: int) -> dict:
    """E of L-2 for one model, with its parts. P: active parameters with the vocabulary the package has."""
    def fields(s):
        c = X[s]["p2"].values()
        return sum((sum(y, Fraction(0)) for y in c), Fraction(0)) / sum(map(len, c))
    a, na = dataset_mean([(items[s][0], X[s]["p1"]) for s in KNOWN])
    b, nb = dataset_mean([([r for r in items["covcheck_v1"][0] if r["role"] == "cell"], X["covcheck_v1"]["p1"])])
    ids = [r["id"] for r in proxy_rows(items)]
    c = Fraction(sum(X["unseen_v92"]["p1"][i] for i in ids), len(ids))
    c_each, nc = dataset_mean([(proxy_rows(items), X["unseen_v92"]["p1"])])                # not in E; reading 10
    Ca, Cc = fields("msv_id"), fields("unseen_v92")
    T = Fraction(4, 10) * a + Fraction(1, 10) * b + Fraction(5, 10) * c
    base = Fraction(8, 10) * T + Fraction(2, 10) * (Ca + Cc) / 2
    with localcontext() as ctx:
        ctx.prec = 60
        size = mg.mult(P) if t.no == 3 else Decimal(1)
        E = mg.dec60(base) * size
    each = collections.defaultdict(lambda: [0, 0])
    for r in proxy_rows(items):
        each[r["dataset_id"]][0] += X["unseen_v92"]["p1"][r["id"]]
        each[r["dataset_id"]][1] += 1
    return {"a": a, "datasets_a": na, "b": b, "datasets_b": nb, "c": c, "c_mean_over_datasets": c_each, "datasets_c": nc, "c_right_of_all_by_dataset": dict(each), "C_a": Ca, "C_c": Cc, "T": T, "base": base, "P_active": P, "size_factor": size, "E": E}


def format_bar(X: dict) -> dict:
    """Bar 5 over all sets and both passes (reading 8)."""
    one = {"MSV-ID": X["msv_id"]["pass1"], "all sets": {k: sum(x["pass1"][k] for x in X.values()) for k in ("parsed", "replies")}}
    two = [x["pass2"] for x in X.values() if "pass2" in x]
    left = sum(y["replies"] - y["parsed"] - y["cut_unparsed"] for y in two)                                  # neither parsed nor cut off
    every = [x["pass1"] for x in X.values()] + two
    cut, grader = sum(y["cut"] for y in every), sum(y["grader"] for y in every)
    parts = {"pass1": all(1000 * y["parsed"] >= 997 * y["replies"] for y in one.values()), "pass2": left == 0, "cut": cut <= MAX_CUT, "grader": grader == 0}
    return {"pass1_parsed": {k: [y["parsed"], y["replies"]] for k, y in one.items()}, "pass2_replies": sum(y["replies"] for y in two),
            "pass2_not_cut_off_and_not_parsed": left, "pass2_fields_absent": sum(y["fields_absent"] for y in two), "cut_off": cut, "cut_off_allowed": MAX_CUT,
            "grader_directed": grader, "replies": sum(y["replies"] for y in every), "parts": parts, "passed": all(parts.values()),
            "per_set": {s: {k: x[k] for k in ("pass1", "pass2") if k in x} for s, x in X.items()}}


def own_bars(t: Track, items: dict, X: dict, R: dict) -> tuple[dict, dict]:
    """(bars 1 to 5 of L-3, comparisons that are only reported)."""
    lim = t.limits
    msv, cov = items["msv_id"][0], items["covcheck_v1"][0]

    def p1(s, rows, key=None):
        return compare(X[s]["p1"], R[s]["p1"], [r["id"] for r in rows], lim.get(key))

    def p2(s, key=None):
        return compare(X[s]["p2"], R[s]["p2"], sorted(R[s]["p2"]), lim.get(key))

    def gap(role, box):
        return [r for r in cov if r["role"] == role and boxes(r) == box]
    bars = {"MSV_ID_P1": p1("msv_id", msv, "MSV_ID_P1"), "MSV_ID_P2": p2("msv_id", "MSV_ID_P2"), "EXT5": p1("new_v9_ext5", items["new_v9_ext5"][0], "EXT5"),
            "EXT6": p1("new_v9_ext6", items["new_v9_ext6"][0], "EXT6"), "EXT7": p1("new_v9_ext7", items["new_v9_ext7"][0], "EXT7"),
            "PROXY": p1("unseen_v92", proxy_rows(items), "PROXY"), "COUNTING": p1("m1", items["m1"][0], "COUNTING"),
            "BOXES": p1("msv_id", [r for r in msv if boxes(r)], "BOXES"), "CELL": p1("covcheck_v1", gap("cell", False), "CELL"),
            "NEIGHBOUR": p1("covcheck_v1", gap("neighbour", False), "NEIGHBOUR")}
    more = {LABEL[k]: bars.pop(k) for k in list(bars) if k not in lim}                  # Track 2: ext7
    more |= {"full proxy, Pass 1": p1("unseen_v92", items["unseen_v92"][0]), "full proxy, Pass 2": p2("unseen_v92"),
             **{f"{s[7:]}, Pass 2": p2(s) for s in ("new_v9_ext5", "new_v9_ext6", "new_v9_ext7")},
             **{f"gap test, boxes, role {x}": p1("covcheck_v1", gap(x, True)) for x in ("cell", "neighbour")}}
    return {**bars, "FORMAT": format_bar(X)}, more


def older_readings(t: Track, pins: dict, items: dict, X: dict, R: dict, files: dict, bars: dict) -> dict:
    """The four numbers that the earlier gates would have computed another way (readings 3 to 6), and whether each would decide the same. An error here
    is recorded and decides nothing."""
    def pooled():
        a, b = ({(s, i): x for s in ("new_v9_ext5", "new_v9_ext6") for i, x in y[s]["p1"].items()} for y in (X, R))
        return compare(a, b, sorted(a), t.limits["EXT5"]), bars["EXT5"]["passed"] and bars["EXT6"]["passed"]

    def items_mean():
        a, b = ({k: [x] for k, x in y["msv_id"]["p2_items"].items()} for y in (X, R))
        return compare(a, b, sorted(a), t.limits["MSV_ID_P2"]), bars["MSV_ID_P2"]["passed"]

    def proxy():
        ids, _, _ = v.proxy_ids([v.fixed_file_pins()["V94_FREEZE_MANIFEST"]], old_pins())
        keep = {r["id"] for r in proxy_rows(items)}
        return compare(X["unseen_v92"]["p1"], R["unseen_v92"]["p1"], [i for i in ids if i in keep], t.limits["PROXY"]), bars["PROXY"]["passed"]

    def counting():
        a, b = (v.m1_side(f.parents[2], f.parents[1].name, old_pins())["c"] for f in (files[k]["m1"][0] for k in ("X", "R")))
        return compare(a, b, sorted(a), t.limits["COUNTING"]), bars["COUNTING"]["passed"]
    out = {}
    for k, f in (("ext5 and ext6 in one number", pooled), ("MSV-ID Pass 2 as the mean over questions", items_mean),
                 ("proxy without leon_ncct_stroke's 123 questions too", proxy), ("counting set M1 by the tolerant rule", counting)):
        try:
            c, same = f()
            out[k] = {**c, "decides_the_same": c["passed"] == same}
        except Exception as e:  # noqa: BLE001 -- reported only
            out[k] = {"error": f"{type(e).__name__}: {e}"}
    return out


def own_results(t: Track, pins: dict, c: dict, scoring: dict) -> dict:
    """The candidate and the reference on our own sets: bars 1 to 5, E of both, everything they were computed from."""
    items, cache = load_items(pins), verdicts(t, scoring)
    files = {"X": {s: pred_files(ROOT / c["run"], s) for s in SETS}, "R": {s: pred_files(REF_ROOT[t.no][s], s) for s in SETS}}
    X, R = score_side(c["run"], files["X"], items, cache), score_side(t.ref, files["R"], items, cache)
    made, began = model_time(Path(c["package"]["dir"])), mg.parse_time(scoring["written_at"])
    for f in [Path(f) for x in X.values() for f in x["files"]]:
        if v.file_time(f) < max(made, began):
            raise Refused(f"{f} is older than the package or than the start of the scoring: not made by this job with this package")
    bars, more = own_bars(t, items, X, R)
    e = {"candidate": deciding_number(t, items, X, c["P"]["active"]), t.ref: deciding_number(t, items, R, reference_size(t))}
    return {"bars": bars, "own_sets_passed": all(b["passed"] for b in bars.values()), "E": e, "reported_only": more,
            "older_readings": older_readings(t, pins, items, X, R, files, bars), "questions": {s: [len(x) if x else 0 for x in r] for s, r in items.items()},
            "predictions": {"candidate": {s: x["files"] for s, x in X.items()}, t.ref: {s: x["files"] for s, x in R.items()}},
            "unreadable_verdicts_counted_wrong": {n: sum(x["unreadable_verdicts"] for x in y.values()) for n, y in (("candidate", X), (t.ref, R))},
            "judge_pairs": {"frozen_at_begin": len(scoring["judge_pairs"]), "of_this_job": cache.files[len(scoring["judge_pairs"]):], "conflicting_verdicts": cache.conflicts}}


# --- the references ----------------------------------------------------------------------------------------------------------------
P_X3 = 2_890_179_952                     # active parameters of X3's package: its gate's record and the package itself
DEV_N, DEV_N_OTHER = v.DEV_N, v.DEV_N_OTHER            # 3,107 questions, 2,900 without the counting questions


def reference_size(t: Track) -> int:
    return P_X3 if t.no == 3 else sum(mg.numel(x["shape"]) for k, x in mg.tensors(t.ref_package).items() if not k.startswith("mtp."))


def right_answers(share: float, n: int, digits: int) -> int:
    """The whole number of right answers that a rounded share stands for."""
    k = round(share * n)
    if abs(Fraction(k, n) - v.dec(share)) > Fraction(1, 2 * 10 ** digits):
        raise Refused(f"{share} is not a rounded share of {n}")
    return k


def reference_on_dev(t: Track, pins: dict) -> dict:
    """The uploaded model's dev numbers, exactly, from the final records of the gates that decided it (no score file is opened)."""
    if t.no == 3:
        r = v.load_json(pin_file(pins, "X3_FINAL_RECORD"), "X3's final record")
        d, b = (r.get("dev") or {}).get(t.ref_run) or {}, (r.get("bars") or {}).get("DEV") or {}
        if (r.get("status"), r.get("X")) != ("PASSED", t.ref_run) or not d or b.get("P") != P_X3 or d.get("n") != DEV_N:
            raise Refused("X3's final record is not the PASSED record of X3")
        nc, base, C = right_answers(d["T_nc"], DEV_N_OTHER, 6), v.dec(d["base"]), v.dec(d["C"])
        out = {"base": base, "T_nc": Fraction(nc, DEV_N_OTHER), "C": C, "base_nc": Fraction(4, 5) * Fraction(nc, DEV_N_OTHER) + C / 5, "malformed": d["malformed"],
               "P": P_X3, "aggregate_sha256": d["sha256"]}
        with localcontext() as ctx:
            ctx.prec = 60
            m = mg.mult(P_X3)
            out.update(S=mg.dec60(base) * m, S_nc=mg.dec60(out["base_nc"]) * m)
        if abs(float(out["S"]) - b["a"]["S"]) > 1e-12 or abs(float(out["S_nc"]) - b["b"]["S_nc"]) > 1e-12 or round(float(out["base_nc"]), 6) != d["base_nc"]:
            raise Refused("X3's final record does not reproduce its own S")
        return out
    a = (v.load_json(pin_file(pins, "RC5_GATE_RECORD"), "rc5's gate record").get("dev_sides") or {}).get(t.ref_run) or {}
    b = (v.load_json(pin_file(pins, "RC5_AGAIN_RECORD"), "N2's final record").get("dev") or {}).get(t.ref_run) or {}
    if a.get("n_items") != DEV_N or not b or a.get("base") != b.get("base") or a.get("dummy"):
        raise Refused("the records of rc5 do not hold its dev numbers, or not the same ones")
    C = v.dec(a["C"])
    nc = round((v.dec(b["base_without_counting"]) - C / 5) * Fraction(5, 4) * DEV_N_OTHER)
    out = {"base": v.dec(a["base"]), "T": Fraction(right_answers(a["T"], DEV_N, 4), DEV_N), "T_nc": Fraction(nc, DEV_N_OTHER), "C": C,
           "base_nc": Fraction(4, 5) * Fraction(nc, DEV_N_OTHER) + C / 5, "malformed": b["malformed"], "aggregate_sha256": a["sha256"]}
    if round(float(out["base_nc"]), 6) != b["base_without_counting"]:
        raise Refused("rc5's records do not reproduce its base without counting")
    return out


# --- the dry runs --------------------------------------------------------------------------------------------------------------------
def dry_runs(t: Track, c: dict) -> dict:
    """Bar 6: vLLM 0.32.0 on one H100 at two memory settings, at most 10 s per question, both in batches and one at a time."""
    pkg = Path(c["package"]["dir"]).resolve()
    f = ROOT / c["run"] / "package.txt"
    if not f.is_file() or f.read_text().strip() != str(pkg):
        raise Refused(f"{f} does not name the package {pkg} (score_l24.sh dryrun writes it)")
    runs = {u: mg.dry_run_check(ROOT / c["run"] / f"dry_run_{u}", u) for u in mg.X7_UTILS}
    if t.no == 2:                                                                       # a dense model has no expert kernel to log
        for r in runs.values():
            r["defects"] = [x for x in r["defects"] if not x.startswith("no MoE kernel")]
    bad = [f"{u}: {x}" for u, r in runs.items() for x in r["defects"]]
    if bad:
        raise Refused("the dry runs were not made as the rules say: " + "; ".join(bad[:6]))
    if {r["repo"] for r in runs.values() if r["repo"] is not None} - {str(pkg)}:
        raise Refused(f"the dry runs were made with another folder than {pkg}")
    made, problems = model_time(pkg), []
    for u, r in runs.items():
        if v.file_time(Path(r["file"])) < made:
            raise Refused(f"the dry run at {u} is older than the package")
        problems += [f"{u}: {x}" for x in r["problems"]]
        one = r.get("s_per_q_sequential")
        if r["repo"] is not None and (not isinstance(one, (int, float)) or one > MAX_S_PER_Q):
            problems.append(f"{u}: {one} s per question one at a time (limit {MAX_S_PER_Q})")
    return {"dry_runs": runs, "problems": problems, "passed": not problems, "many_cut_off": any((r.get("truncated") or 0) > MAX_CUT for r in runs.values())}


# --- records, the choice, traces of a look ---------------------------------------------------------------------------------------------
def records(t: Track, run: str) -> dict[str, dict]:
    out = {}
    for n in ("scoring", "prelook", "final", "withdrawn"):
        f = rec_dir(t, run) / f"{n}.json"
        if f.is_file():
            out[n] = {**json.loads(f.read_text()), "_sha256": v.sha256_file(f)}
    return out


def not_withdrawn(run: str, recs: dict) -> None:
    if "withdrawn" in recs:
        raise Refused(f"{run} was withdrawn: {recs['withdrawn']['why']}")


def lock_file(t: Track) -> Path:
    return ROOT / "gate" / t.name / "LOOK"


def pins_kept(pins: dict, recs: dict, name: str) -> list[str]:
    """The filled pins that changed since a record was written (the candidate is compared for itself). Between the start of the scoring and the authorization
    the gate and the job may still be corrected (the record names both versions), and a scoring begun before the approval does not hold the rules fixed:
    the approved text counts. After the authorization nothing may change."""
    rec = recs.get(name, {})
    free = {f"{t.name}_CANDIDATE" for t in TRACKS.values()} | ({"GATE_SHA256", "SCORE_JOB_SHA256", "INDEPENDENT_CHECK"} if name == "scoring" else set())
    free |= {"RULES_TEXT_SHA256"} if name == "scoring" and rec.get("approval") is None else set()
    return [f"{k} was {str(old)[:60]} in {name}.json, now {str(pins.get(k))[:60]}" for k, old in (rec.get("pins") or {}).items()
            if old != TO_FILL and pins.get(k) != old and k not in free]


def against(mine: dict, other: dict) -> str:
    """Another candidate's place against this one by L-2: 'higher', 'lower', or a tie: 'tie' (within 0.3% of E) or 'tie: c' (less than 1.5 points apart, and the
    mean of c over the datasets does not point the same way)."""
    (e, d), (E, D) = ([v.dec(float(x[k])) for k in ("E", "c_mean_over_datasets")] for x in (mine, other))
    if E <= e * (1 + TIE) and e <= E * (1 + TIE):
        return "tie"
    up = 1 if E > e else -1
    if abs(E - e) < CLOSE and (D - d) * up <= 0:
        return "tie: c"
    return "higher" if up == 1 else "lower"


def rivals(t: Track, run: str, mine: dict) -> list[dict]:
    """The other candidates of the track that this gate has scored and that are not out, each with its place against this one."""
    out, top = [], ROOT / "gate" / t.name
    for d in sorted(x for x in top.iterdir() if x.is_dir() and x.name != run) if top.is_dir() else []:
        own, pre, gone = sorted(d.glob("own_*.json")), d / "prelook.json", d / "withdrawn.json"
        f = pre if pre.is_file() and json.loads(pre.read_text()).get("E") else own[-1] if own else None
        if f is None:
            continue
        r = json.loads(f.read_text())
        if not r.get("own_sets_passed") or r.get("status") in ("NOT_PASSED", "ABANDONED"):
            continue
        e = r["E"]["candidate"]
        out.append({"run": d.name, **{k: e[k] for k in ("E", "c", "c_mean_over_datasets")}, "record": str(f),
                    "place": "withdrawn: " + json.loads(gone.read_text())["why"] if gone.is_file() else against(mine, e)})
    return out


def unreported(t: Track, run: str) -> list[str]:
    """Candidates whose scoring began and that have neither a report nor a withdrawal: their E is not known."""
    top = ROOT / "gate" / t.name
    return [d.name for d in sorted(top.iterdir()) if d.is_dir() and d.name != run and (d / "scoring.json").is_file() and not list(d.glob("own_*.json")) and
            not any((d / f"{x}.json").is_file() for x in ("prelook", "withdrawn"))] if top.is_dir() else []


def tried_before(t: Track, c: dict) -> list[str]:
    """Runs of this track with the same trained weights (the export's, whatever the vocabulary) that missed a bar."""
    def key(x):
        return sorted(h for n, h in x["export"]["files"].items() if n.endswith(".safetensors"))
    out, top = [], ROOT / "gate" / t.name
    for d in sorted(x for x in top.iterdir() if x.is_dir() and x.name != c["run"]) if top.is_dir() else []:
        if (d / "scoring.json").is_file() and key(json.loads((d / "scoring.json").read_text())["candidate"]) == key(c):
            seen = [json.loads(f.read_text()) for f in (*d.glob("own_*.json"), d / "prelook.json") if f.is_file()]
            out += [d.name] if any(r.get("own_sets_passed") is False or r.get("status") == "NOT_PASSED" for r in seen) else []
    return out


def only_one_try(t: Track, c: dict) -> None:
    if x := tried_before(t, c):
        raise Refused(f"the same trained weights missed a bar as {', '.join(x)}: a second scoring would be a second try; stop and ask")


def highest(t: Track, run: str, mine: dict) -> list[dict]:
    if u := unreported(t, run):
        raise Refused(f"begun and neither reported nor withdrawn: {', '.join(u)} (L-2: the highest E goes to the look, and theirs is not known)")
    r = rivals(t, run, mine)
    if any(x["place"] == "higher" for x in r):
        raise Refused(f"another candidate has a higher E and passes our own sets: {', '.join(x['run'] for x in r if x['place'] == 'higher')} (L-2: the highest E goes to the look)")
    return r


def look_lines(t: Track) -> list[tuple[dt.datetime, str]]:
    """The lines of our scoring job in logs/dev_access.log for this track."""
    out = []
    if v.DEV_ACCESS_LOG.is_file():
        with open(v.DEV_ACCESS_LOG, errors="replace") as f:
            for line in f:
                c = line.rstrip("\n").split("\t")
                if len(c) == 3 and c[1] == JOB_CALLER and f" cand={t.name} " in f"{c[2]} ":
                    out.append((mg.parse_time(c[0]), c[2]))
    return out


def name_rx(t: Track) -> re.Pattern:
    return re.compile(rf"(?<![A-Za-z0-9_]){t.prefix}[a-z0-9_]+")


def other_looks() -> list[str]:
    """Lines of logs/dev_access.log since this round began that belong to a dev look of a run without our prefixes: the scorer's lines on a run's folder and
    any job's DEV-LOOK lines. The scorer's lines on images and tables name no run."""
    out, held = [], {json.loads(lock_file(t).read_text()).get("X") for t in TRACKS.values() if lock_file(t).exists()}
    if v.DEV_ACCESS_LOG.is_file():
        with open(v.DEV_ACCESS_LOG, errors="replace") as f:
            for line in f:
                c = line.rstrip("\n").split("\t")
                try:
                    old = mg.parse_time(c[0]) < ROUND_START
                except ValueError:
                    old = False
                if not old and ("DEV-LOOK" in line or (DEV_SCORER in line and "/runs/" in line)) and not (0 < len(names := {n for t in TRACKS.values() for n in name_rx(t).findall(line)}) and names <= held):
                    out.append(line.strip()[:160])
    return out


def dev_traces(t: Track, run: str) -> list[str]:
    """Any trace of a dev access of a candidate of this track: the lock, score and log files of the run, lines of the access log."""
    out = [str(lock_file(t))] if lock_file(t).exists() else []
    out += v.dev_traces(run) + [x for _, x in look_lines(t)]
    if v.DEV_ACCESS_LOG.is_file():
        with open(v.DEV_ACCESS_LOG, errors="replace") as f:
            out += [line.strip()[:160] for line in f if name_rx(t).search(line)][:3]
    return out + other_looks()[:3]


def no_dev_trace(t: Track, run: str) -> None:
    seen = dev_traces(t, run)
    if seen:
        raise Refused(f"a dev access of a Track {t.no} candidate exists already ({seen[:3]}): there is one look per track, never a second; stop and ask")


def accesses_in_look(t: Track, run: str, start: dt.datetime, end: dt.datetime) -> dict:
    """Every line of logs/dev_access.log that names a candidate of this track belongs to the one look. Also counts the other lines of this round."""
    if x := other_looks():
        raise Refused(f"logs/dev_access.log names another dev look of this round ({x[0]}): L-4 allows one per track; stop and ask")
    other = collections.Counter()
    with open(v.DEV_ACCESS_LOG, errors="replace") as f:
        for line in f:
            names, c = set(name_rx(t).findall(line)), line.rstrip("\n").split("\t")
            try:
                at = mg.parse_time(c[0])
            except ValueError:
                at = None
            if not names:
                if at and at >= ROUND_START and not start <= at <= end and len(c) > 1:
                    other[c[1][:80]] += 1
                continue
            if not (names == {run} and len(c) == 3 and c[1] in (JOB_CALLER, DEV_SCORER) and at and start <= at <= end):
                raise Refused(f"logs/dev_access.log names {sorted(names)} outside the one look ({c[0][:25]}, {c[1][:60] if len(c) > 1 else '?'}): stop and ask")
    return dict(other)


def still_allowed(t: Track) -> None:
    if t.no == 3 and mg.designation("XP", mg.rule_status()["answers"]) != "CANDIDATE":
        raise Refused("the organizers' written answers no longer allow a pruned MoE model: stop and ask")


# --- the decision -------------------------------------------------------------------------------------------------------------------------
def prelook(t: Track, pins: dict, appr: dict, c: dict, sha: str, recs: dict) -> dict:
    t0, run = now(), c["run"]
    rec = {"phase": "prelook", "track": t.no, "written_at": t0, "X": run, "reference": t.ref_run, "plan": {"k4_latest": LOOK_BY}, "pins": pins,
           "approval": appr, "candidate_file_sha256": sha, "candidate": c}
    no_dev_trace(t, run)
    if t0 > LOOK_BY:
        return {**rec, "status": "ABANDONED", "why": f"no dev look by {mg.iso(LOOK_BY)}: {t.ref} stays"}
    not_withdrawn(run, recs)
    s = recs.get("scoring")
    if not s:
        raise Refused(f"the scoring of {run} never began (score_l24.sh sets)")
    p = pins_kept(pins, recs, "scoring") + ([] if same_candidate(c, s) else ["the candidate file (more than its words)"])
    if p:
        raise Refused("changed since the scoring began: " + "; ".join(p) + ". Use a new run name for another candidate")
    still_allowed(t)
    only_one_try(t, c)
    reference_on_dev(t, pins)                                                # refuses here, not after the one look
    checked, own = candidate_check(t, c, deep=False), own_results(t, pins, c, s)
    for f in sorted(rec_dir(t, run).glob("own_*.json")):
        r = json.loads(f.read_text())
        if r["predictions"]["candidate"] != own["predictions"]["candidate"] or \
                (r["gate"]["sha256"] == gate_id()["sha256"] and r["bars"] != json.loads(json.dumps(plain(own["bars"])))):
            raise Refused(f"the predictions or the bars are not those of the report {f.name}: other answers or verdicts for the same model are a second try; stop and ask")
    own["bars"]["DRY_RUNS"] = dry_runs(t, c)
    failed = [k for k, b in own["bars"].items() if not b["passed"]]
    rec.update(own, package={**checked["facts"], "dir": c["package"]["dir"], "texts_changed_since": checked["package_texts_changed"], **s["checked"]},
               scoring={"began": s["written_at"], "sha256": s["_sha256"], "before_the_approval": s["approval"] is None, "gate_then": s["pins"]["GATE_SHA256"]})
    rec["others"] = (rivals if failed else highest)(t, run, own["E"]["candidate"])
    return {**rec, "status": "NOT_PASSED" if failed else "LOOK_AUTHORIZED",
            "why": f"failed before the look: {', '.join(failed)}; {t.ref} stays" if failed else
                   f"every bar before the look passed: the one dev look of Track {t.no} may begin, until {mg.iso(LOOK_BY)}"}


def authorized(recs: dict) -> dict:
    pre = recs.get("prelook")
    if not pre or pre.get("status") != "LOOK_AUTHORIZED":
        raise Refused(f"no authorized look (prelook: {pre.get('status') if pre else 'none'})")
    return pre


def standing(t: Track, pins: dict, c: dict, sha: str, recs: dict) -> dict:
    """The authorization still holds: same pins, same candidate, same package, still the highest E."""
    pre = authorized(recs)
    not_withdrawn(c["run"], recs)
    p = pins_kept(pins, recs, "prelook") + ([] if pre["candidate_file_sha256"] == sha else ["the candidate file changed"])
    if p:
        raise Refused("changed since the look was authorized: " + "; ".join(p))
    still_allowed(t)
    only_one_try(t, c)
    candidate_check(t, c, deep=False)
    return pre


def look_numbers(run: str, pkg: str, f: Path) -> dict:
    """The dev numbers of the look, after the checks of the earlier gates (option_s_gate.dev_side): this run, this package, this snapshot, this judge."""
    o, a = v.og(), v.load_json(f, "the look's score file")
    want = {"run": run + v.DEV_TAG, "model": pkg, "dev_snapshot": o.DEV_SNAPSHOT, "field_judge_version": o.FACT_JUDGE_VERSION, "base_score_C_source": o.DEV_C_SOURCE,
            "score_tag": None}
    bad = [k for k, x in want.items() if a.get(k) != x]
    p1, judge = a.get("pass1") or {}, (a.get("pass2") or {}).get("judge") or {}
    if p1.get("unjudged", 1) != 0:
        bad.append("answers without a verdict")
    if a.get(o.DUMMY):
        bad.append("a dry run's dummy")
    if "field_credit_strict" not in judge or "base_score_0.8T_0.2C" not in a:
        bad.append("no Pass-2 score")
    if bad:
        raise Refused(f"the look's score file is not the one of this package and this harness: {', '.join(bad)}")
    n = v.dev_numbers(f)                                                     # refuses unless the counts add up to the file's own share
    k = p1["by_task"]["counting"]
    T = (n["T_nc"] * DEV_N_OTHER + round(k["n"] * k["acc"])) / DEV_N
    return {**{x: n[x] for x in ("base", "T_nc", "C", "base_nc", "n", "malformed", "scored_at")}, "T": T, "aggregate": str(f), "aggregate_sha256": n["sha256"],
            "fields_without_a_readable_verdict": judge.get("missing_verdicts")}


def look_bars(t: Track, n: dict, r: dict, P: int) -> dict:
    """The bars of L-4. n: look_numbers of the candidate; r: reference_on_dev; P: the package's active parameters."""
    m = {"value": n["malformed"], "allowed": MAX_MALFORMED, "passed": n["malformed"] <= MAX_MALFORMED}
    if t.no == 3:
        with localcontext() as ctx:
            ctx.prec = 60
            f = mg.mult(P)
            S, S_nc = mg.dec60(n["base"]) * f, mg.dec60(n["base_nc"]) * f
            nc_ok = S_nc - r["S_nc"] + S_NC_MARGIN >= 0
            d, d_nc = S - r["S"], S_nc - r["S_nc"]
        return {"S": {"candidate": S, "reference": r["S"], "diff": d, "needs": "at least the reference", "passed": mg.s_ge(n["base"], P, r["base"], r["P"])},
                "S_WITHOUT_COUNTING": {"candidate": S_nc, "reference": r["S_nc"], "diff": d_nc, "needs": f"at least the reference - {S_NC_MARGIN}", "passed": nc_ok},
                "MALFORMED": m}
    return {**{k: {"candidate": n[x], "reference": r[x], "diff": n[x] - r[x], "needs": "at least the reference", "passed": n[x] >= r[x]}
               for k, x in (("T", "T"), ("BASE", "base"), ("BASE_WITHOUT_COUNTING", "base_nc"))}, "MALFORMED": m}


def final(t: Track, pins: dict, appr: dict, c: dict, sha: str, recs: dict) -> dict:
    pre, t0, run = authorized(recs), now(), c["run"]
    lock = lock_file(t)
    begun = lock.exists() or bool(look_lines(t))
    rec = {"phase": "final", "track": t.no, "written_at": t0, "X": run, "reference": t.ref_run, "pins": pins, "approval": appr, "prelook_sha256": pre["_sha256"],
           "candidate_file_sha256": sha, "candidate": c, "package": pre["package"], "look_begun": begun}
    if not begun and t0 > LOOK_BY:
        return {**rec, "status": "ABANDONED", "why": f"no dev look by {mg.iso(LOOK_BY)}: {t.ref} stays"}
    late = {"status": "ABANDONED", "why": f"not decided by {mg.iso(FROZEN_BY)}: {t.ref} stays"}
    if t0 > FROZEN_BY:
        return {**rec, **late}                                               # no dev number is read
    standing(t, pins, c, sha, recs)
    held = v.load_json(lock, "the lock of the look")
    if (held.get("X"), held.get("prelook_sha256")) != (run, pre["_sha256"]):
        raise Refused(f"the look of Track {t.no} was taken by {held.get('X')}, not under this authorization")
    f = v.DEV_SCORES / f"{run}{v.DEV_TAG}.json"
    if not f.is_file():
        raise Refused(f"no score file of the look {f} (score_l24.sh decide takes the look)")
    lines = look_lines(t)
    s, e = ([x for x in lines if x[1].startswith(f"MOE-DEV-LOOK-{w} cand={t.name} ")] for w in ("START", "END"))
    if len(s) != 1 or len(e) != 1 or len(lines) != 2:
        raise Refused(f"logs/dev_access.log holds {len(lines)} lines of the scoring job for Track {t.no}, {len(s)} START and {len(e)} END, not one of each: stop and ask")
    (ts, start), (te, end), minute = s[0], e[0], dt.timedelta(seconds=60)
    if f" run={run} prelook_sha256={pre['_sha256']}" not in start or f" run={run} rc=0 aggregate_sha256={v.sha256_file(f)}" not in end:
        raise Refused("the look's lines do not name this run, this authorization, a clean end and this score file")
    if not (mg.parse_time(pre["written_at"]) <= mg.parse_time(held["at"]) <= ts + minute and ts <= te and ts - minute <= v.file_time(f) <= te + minute and ts <= LOOK_BY):
        raise Refused("the look's times do not fit: authorization, lock, start (by the cutoff), score file, end")
    other = accesses_in_look(t, run, ts, te)
    r, n = reference_on_dev(t, pins), look_numbers(run, c["package"]["dir"], f)
    bars = look_bars(t, n, r, pre["package"]["active"])
    ok = all(b["passed"] for b in bars.values())
    rec.update(written_at=now(), bars=bars, dev={"candidate": n, t.ref: r}, look={"start": s[0], "end": e[0], "lock": held, "snapshot": v.DEV_TAG[1:]},
               other_dev_accesses_of_this_round=other, status="PASSED" if ok else "NOT_PASSED",
               why=f"every bar passed: {run} replaces {t.ref} if it is frozen and checked by {mg.iso(FROZEN_BY)} and uploaded, with the user's yes, by {mg.iso(UPLOAD_BY)}"
               if ok else f"failed at the dev look: {', '.join(k for k, b in bars.items() if not b['passed'])}; {t.ref} stays, and there is no second look")
    return {**rec, **late} if rec["written_at"] > FROZEN_BY else rec


# --- texts ----------------------------------------------------------------------------------------------------------------------------------
def plain(x):
    """A record as JSON: exact numbers become floats, times ISO text."""
    if isinstance(x, (Fraction, Decimal)):
        return float(x)
    if isinstance(x, dt.datetime):
        return mg.iso(x)
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, dict):
        return {str(k): plain(y) for k, y in x.items()}
    return [plain(y) for y in x] if isinstance(x, (list, tuple)) else x


def cell_line(label: str, b: dict) -> str:
    lim = f"{float(b['limit'] * 100):+6.1f}" if b.get("limit") is not None else "      "
    lo, hi = (100 * z for z in b["range95"])
    mark = "" if "passed" not in b else "  ok" if b["passed"] else "  FAILED"
    return f"  {label:52} {float(b['candidate'] * 100):6.2f} {float(b['reference'] * 100):6.2f} {float(b['diff'] * 100):+7.2f}  {lim}  {lo:+6.2f} to {hi:+6.2f}{mark}"


def own_text(t: Track, r: dict) -> list[str]:
    """The own-set table, for the report and for the summary."""
    L = [f"  {'in percent':52} {'new':>6} {t.ref:>6} {'diff':>7}  {'limit':>6}  95% range"]
    L += [cell_line(LABEL[k], b) for k, b in r["bars"].items() if k in LABEL]
    f = r["bars"]["FORMAT"]
    L.append(f"  Form of the replies: {'ok' if f['passed'] else 'FAILED'}. Pass 1 parsed {f['pass1_parsed']['all sets'][0]:,} of {f['pass1_parsed']['all sets'][1]:,}; Pass 2 "
             f"not parsed {f['pass2_not_cut_off_and_not_parsed']} of {f['pass2_replies']:,}; cut off {f['cut_off']} (at most {MAX_CUT}); directed at a grader {f['grader_directed']}")
    for n, e in r["E"].items():
        L.append(f"  E of {'the new model' if n == 'candidate' else n:14} {float(e['E'] * 100):7.3f}   (a {float(e['a'] * 100):.2f}, b {float(e['b'] * 100):.2f}, c {float(e['c'] * 100):.2f}, "
                 f"by dataset {float(e['c_mean_over_datasets'] * 100):.2f}, C {float(e['C_a'] * 100):.2f} and {float(e['C_c'] * 100):.2f}, size factor {float(e['size_factor']):.4f})")
    return L


def rival_text(x: dict) -> str:
    why = {"tie: c": "a tie: less than 1.5 apart in E, and c by dataset does not point the same way"}.get(x["place"], x["place"])
    return f"{x['run']} E {100 * x['E']:.3f}, c {100 * x['c']:.2f}, by dataset {100 * x['c_mean_over_datasets']:.2f} ({why})"


def more_text(t: Track, r: dict) -> list[str]:
    L = ["Reported only:"] + [cell_line(k, b) for k, b in r["reported_only"].items()] + ["As the earlier gates would have counted (reported only):"]
    for k, b in r["older_readings"].items():
        L.append(f"  {k}: error, {b['error']}" if "error" in b else cell_line(k, b) + ("" if b["decides_the_same"] else "  DECIDES DIFFERENTLY"))
    return L


def head_text(t: Track, rec: dict) -> list[str]:
    c, a, k = rec["candidate"], rec["approval"], rec.get("package") or {}
    L = [f"Track {t.no}: {rec['X']} against {t.ref}, the uploaded model", f"{'BEFORE THE LOOK' if rec['phase'] == 'prelook' else 'DECISION'}: {rec['status']}", f"  {rec['why']}",
         f"  recorded {mg.iso(rec['written_at'])}", "", f"The new model: {c['what']}",
         f"  made from {', '.join(x['name'] + (' x ' + format(x['weight'], 'g') if 'weight' in x else '') for x in c['start'])}, with {', '.join(Path(x['file']).parent.name + '/' + Path(x['file']).name for x in c['data'])}",
         f"  why this one: {c['choice']}", f"  package {c['package']['dir']}"]
    if k:
        L.append(f"  {k['layers']} text layers, {k['vocab_rows']:,} vocabulary rows, {k['active']:,} active and {k['total']:,} total parameters")
        L.append(f"  its records say: {origin_text(k['origin'])}")
    if n := c["vocab_check"]:
        L.append(f"  other word pieces with {n['rows']:,} rows: {100 * n['items']:.2f}% of the items (at most 1%), {100 * n['questions']:.2f}% of the questions, {100 * n['answers']:.2f}% of the answers")
    return L + [f"Rules approved by the user at {a['at']}: \"{a['words']}\" (commit {a['commit'][:12]})", ""]


def prelook_text(t: Track, rec: dict) -> str:
    L = head_text(t, rec)
    if "bars" in rec:
        L += ["Our own validation sets", *own_text(t, rec)]
        d = rec["bars"]["DRY_RUNS"]
        L += [f"  Dry runs with vLLM 0.32.0: {'ok' if d['passed'] else 'FAILED: ' + '; '.join(d['problems'])}"]
        L += [f"    memory {u}: {r.get('s_per_q_batched')} s per question in batches, {r.get('s_per_q_sequential')} s one at a time, peak {r.get('peak_gib')} GiB, "
              f"cut off {r.get('truncated')}" for u, r in d["dry_runs"].items()]
        L += ["  Other candidates that this gate scored and that pass: " + ("; ".join(map(rival_text, rec["others"])) or "none"), ""]
        L += more_text(t, rec)
        if rec["scoring"]["before_the_approval"]:
            L.append("The predictions, verdicts and dry runs were begun before the user's approval; they never touch dev.")
    L += ["", "Next: score_l24.sh decide takes the one look and records the decision." if rec["status"] == "LOOK_AUTHORIZED" else f"Next: nothing. {t.ref} stays."]
    return "\n".join(L) + "\n"


def final_text(t: Track, rec: dict) -> str:
    L = head_text(t, rec)
    if "bars" in rec:
        n, r = rec["dev"]["candidate"], rec["dev"][t.ref]
        name = {"S": "S", "S_WITHOUT_COUNTING": "S without counting questions", "T": "T (Pass 1, share right)", "BASE": "base (0.8 T + 0.2 C)",
                "BASE_WITHOUT_COUNTING": "base without counting questions"}
        L += [f"The one dev look, {mg.iso(rec['look']['start'][0])} to {mg.iso(rec['look']['end'][0])}", f"  {'':34} {'new':>8} {t.ref:>8} {'diff':>8}"]
        L += [f"  {name[k]:34} {float(b['candidate']):8.4f} {float(b['reference']):8.4f} {float(b['diff']):+8.4f}  needs {b['needs']}: {'ok' if b['passed'] else 'FAILED'}"
              for k, b in rec["bars"].items() if k in name]
        m = rec["bars"]["MALFORMED"]
        L += [f"  replies that do not parse {m['value']} (at most {m['allowed']}): {'ok' if m['passed'] else 'FAILED'}",
              f"  parts: base {float(n['base']):.4f} against {float(r['base']):.4f}; C {float(n['C']):.4f} against {float(r['C']):.4f}; Pass 1 without counting "
              f"{float(n['T_nc']):.4f} against {float(r['T_nc']):.4f}"]
        if t.no == 3:
            L.append(f"  active parameters {rec['package']['active']:,} against {r['P']:,}")
        L.append(f"  score file sha256 {n['aggregate_sha256']}")
        L.append("  other entries in logs/dev_access.log since the round began: " + (", ".join(f"{k} {x}" for k, x in rec["other_dev_accesses_of_this_round"].items()) or "none"))
    L += ["", f"Next: freeze and check the package by {mg.iso(FROZEN_BY)}; ask the user for the upload, by {mg.iso(UPLOAD_BY)}." if rec["status"] == "PASSED"
          else f"Next: nothing. {t.ref} stays the model of Track {t.no}. No second look."]
    return "\n".join(L) + "\n"


# --- commands ----------------------------------------------------------------------------------------------------------------------------------
def gate_id() -> dict:
    return {"file": str(REPO / GATE_REL), "sha256": v.sha256_file(Path(__file__).resolve()), "x3_gate_sha256": X3_SHA256, "x2_gate_sha256": g3.X2_SHA256, "moe_gate_sha256": x2.MOE_SHA256}


def record_out(t: Track, rec: dict) -> int:
    d, name = rec_dir(t, rec["X"]), rec["phase"]
    rules = rule_text(rec["approval"]["commit"])
    text = (prelook_text if name == "prelook" else final_text)(t, rec)
    rec |= {"gate": gate_id(), "rules": {"doc": RULES_DOC, "commit": rec["approval"]["commit"], "sha256": v.sha256_text(rules), "text": rules}, "reading": READING}
    (d / f"{name}.txt").unlink(missing_ok=True)                              # left by a crash before the .json, which is the decision
    write_once(d / f"{name}.txt", text)
    write_once(d / f"{name}.json", json.dumps(plain(rec), indent=1) + "\n")
    print(f"TRACK {t.no} {name}: {rec['status']}")
    for k, b in (rec.get("bars") or {}).items():
        print(f"  {k}: {'PASS' if b['passed'] else 'FAIL'}")
    print(f"  record: {d / name}.json, summary: {name}.txt")
    return 0 if rec["status"] in ("LOOK_AUTHORIZED", "PASSED") else 10


def cmd_decide(a, t: Track) -> int:
    with mg.GateLock():
        pins, appr = require("decide", t)
        c, sha = candidate(t, pins)
        recs = records(t, c["run"])
        if a.phase in recs or "final" in recs:
            raise Refused(f"{a.phase} of {c['run']} is recorded already ({rec_dir(t, c['run'])}): it is decided once")
        return record_out(t, (prelook if a.phase == "prelook" else final)(t, pins, appr, c, sha, recs))


def cmd_begin(a, t: Track) -> int:
    with mg.GateLock():
        pins, appr = require("score", t, a.before_approval)
        c, sha = candidate(t, pins)
        recs = records(t, c["run"])
        if "scoring" in recs:
            if not same_candidate(c, recs["scoring"]):
                raise Refused(f"{c['run']} was begun as another candidate: give the new candidate a new run name")
            print(f"Track {t.no}: the scoring of {c['run']} began already, with this candidate file")
            return 0
        if now() > LOOK_BY:
            raise Refused(f"it is after {mg.iso(LOOK_BY)}: no candidate can take a look any more")
        old = [str(f) for s in SETS for f in pred_files(ROOT / c["run"], s) if f is not None and f.exists()]
        if old:
            raise Refused(f"predictions exist before the scoring began: {old[0]}")
        only_one_try(t, c)
        checked = candidate_check(t, c, deep=True)
        rec = {"track": t.no, "X": c["run"], "written_at": now(), "pins": pins, "approval": appr, "candidate_file_sha256": sha, "candidate": c, "gate": gate_id(),
               "checked": {k: x for k, x in checked.items() if k in ("finished_at", "origin", "same_model")}, "facts": checked["facts"], "judge_pairs": v.Cache(history_pairs()).files}
        write_once(rec_dir(t, c["run"]) / "scoring.json", json.dumps(plain(rec), indent=1) + "\n")
        print(f"Track {t.no}: {c['run']} may be scored on our own sets" + ("" if appr else " (before the user's approval: no step that touches dev may follow yet)"))
        return 0


def begun(a, t: Track) -> tuple[dict, dict, str, dict]:
    pins, _ = require("score", t, a.before_approval)
    c, sha = candidate(t, pins)
    recs = records(t, c["run"])
    if "scoring" not in recs or not same_candidate(c, recs["scoring"]):
        raise Refused(f"the scoring of {c['run']} has not begun with this candidate")
    return pins, c, sha, recs


def cmd_pending(a, t: Track) -> int:
    """The judge requests that no pair answers yet, for the candidate and for the reference."""
    pins, c, _, recs = begun(a, t)
    if a.runs != [c["run"]]:
        raise Refused(f"only {c['run']} is scored here, not {a.runs}")
    guard_files([a.out])
    items, cache, M, ask = load_items(pins), verdicts(t, recs["scoring"]), v.mods(), {}
    for root in ({s: ROOT / c["run"] for s in SETS}, REF_ROOT[t.no]):
        for s in SETS:
            f = pred_files(root[s], s)[0]
            if s == "m1" or not f.is_file():
                continue
            it = {r["id"]: r for r in items[s][0]}
            for p in v.jsonl(f):
                if p["id"] not in it:
                    continue
                x = M["parse_pass1"](p["raw"], M["key"], bool(p.get("opened_think")))
                if M["needs_judge"](it[p["id"]], x):
                    q = M["judge_prompt"](it[p["id"]], x)
                    if cache.get(q) is None and not cache.judged_null(q):
                        ask.setdefault(q, p["id"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps({"id": f"{i}#{k}", "prompt": q}) + "\n" for k, (q, i) in enumerate(ask.items())))
    print(json.dumps({"pending": len(ask), "out": str(a.out), "pairs": len(cache.files)}))
    return 0


def cmd_plan(a, t: Track) -> int:
    """score_moe.sh's dry-run function asks this for the run whose package it may load."""
    try:
        _, c, _, recs = begun(a, t)
        why = "" if "prelook" not in recs else "the prelook is recorded already"
    except Refused as e:
        c, why = None, str(e)
    print(json.dumps({"ingredients_final": not why, "why": why, "XP": {"exists": not why, "candidate": c["run"] if c and not why else None}}))
    return 0


def cmd_report(a, t: Track) -> int:
    pins, c, sha, recs = begun(a, t)
    r = own_results(t, pins, c, recs["scoring"])
    L = [f"Track {t.no}: {c['run']} against {t.ref}, our own validation sets only ({mg.iso(now())})", *own_text(t, r), *more_text(t, r)]
    L += [f"Another candidate that passes: {rival_text(x)}" for x in rivals(t, c["run"], r["E"]["candidate"])]
    L.append("ALL BARS ON OUR OWN SETS PASS (dry runs are checked later)" if r["own_sets_passed"] else "FAILED: " + ", ".join(k for k, b in r["bars"].items() if not b["passed"]))
    print("\n".join(L))
    f = rec_dir(t, c["run"]) / f"own_{now():%Y%m%dT%H%M%S}.json"
    write_once(f, json.dumps(plain({"track": t.no, "X": c["run"], "written_at": now(), "candidate_file_sha256": sha, "gate": gate_id(), **r}), indent=1) + "\n")
    print(f"record: {f}")
    return 0


def cmd_verify(a, t: Track) -> int:
    pins, _ = require("decide", t)
    c, sha = candidate(t, pins)
    if a.cmd == "take-look" and a.run != c["run"]:
        raise Refused(f"the job wants the look for {a.run}, PINS.txt now names {c['run']}: no look; stop and ask")
    recs = records(t, c["run"])
    if "final" in recs:
        raise Refused(f"{c['run']} is decided already")
    pre = standing(t, pins, c, sha, recs)
    if now() > LOOK_BY - dt.timedelta(minutes=2 if a.cmd == "take-look" else 0):
        raise Refused(f"it is after {mg.iso(LOOK_BY)} or less than two minutes before it: no look may begin any more")
    highest(t, c["run"], pre["E"]["candidate"])
    no_dev_trace(t, c["run"])
    if a.cmd == "take-look":
        write_once(lock_file(t), json.dumps({"track": t.no, "X": c["run"], "at": mg.iso(now()), "prelook_sha256": pre["_sha256"], "package": c["package"]["dir"],
                                             "note": "the one dev look of this track; never delete this file"}, indent=1) + "\n")
        print(f"Track {t.no}: the one look belongs to {c['run']} ({lock_file(t)})")
    else:
        print(f"Track {t.no}: the authorization of {c['run']} stands")
    return 0


def cmd_withdraw(a, t: Track) -> int:
    """A scored candidate leaves the choice for a reason outside its numbers, for example an error found in its training data."""
    with mg.GateLock():
        recs, lock = records(t, a.run), lock_file(t)
        if "scoring" not in recs or not a.why.strip():
            raise Refused(f"{a.run} was never scored by this gate, or no reason is given")
        if "withdrawn" in recs or "final" in recs or (lock.exists() and json.loads(lock.read_text()).get("X") == a.run):
            raise Refused(f"{a.run} was withdrawn already, or the one look is its own")
        write_once(rec_dir(t, a.run) / "withdrawn.json", json.dumps({"track": t.no, "X": a.run, "written_at": mg.iso(now()), "why": a.why.strip()}, indent=1) + "\n")
        print(f"Track {t.no}: {a.run} is withdrawn")
        return 0


def cmd_check_pins(a, t: Track) -> int:
    pins, appr = require(a.for_, t, a.before_approval)
    c = candidate(t, pins)[0] if pins[f"{t.name}_CANDIDATE"] != TO_FILL else None
    left = [k for k, x in pins.items() if x == TO_FILL]
    print(f"PINS OK for {a.for_}, Track {t.no}" + (f"; candidate {c['run']}" if c else "") + (f"; approved {appr['at']}" if appr else "; rules not approved yet or not checked here")
          + (f"; still TO_FILL: {', '.join(left)}" if left else ""))
    return 0


def cmd_print_pins(a, t) -> int:
    f = REPO / PINS_REL
    pins = v.parse_pins(f.read_text())[0] if f.is_file() else {}
    known = {**fixed_values(), "RULES_TEXT_SHA256": v.sha256_text(rule_text(MAIN_REF)), "GATE_SHA256": v.sha256_file(REPO / GATE_REL), "SCORE_JOB_SHA256": v.sha256_file(REPO / JOB_REL),
             **{k: f"{v.sha256_file(x)}  {x}" for k, x in FIXED_FILES.items() if x.is_file()}}
    for k in SPECS:
        print(f"{k}={known.get(k, pins.get(k, TO_FILL))}")
    return 0


def cmd_approval_line(a, t) -> int:
    print("- L24-GATE: " + json.dumps({"approved": list(ITEMS), "tracks": list(TRACKS), "at": "<ISO time with zone, e.g. 2026-12-25T09:00:00+01:00>", "words": "<the user's own words>"}))
    print("# form only. The status line must also say APPROVED. Only the user can approve; no agent writes this line on its own", file=sys.stderr)
    return 0


def cmd_status(a, t) -> int:
    for t in TRACKS.values():
        top = ROOT / "gate" / t.name
        for d in sorted(x for x in top.iterdir() if x.is_dir()) if top.is_dir() else []:
            r = records(t, d.name)
            gone = f", withdrawn: {r['withdrawn']['why']}" if "withdrawn" in r else ""
            print(f"Track {t.no} {d.name}: " + ", ".join(f"{n} {r[n].get('status', 'begun')} at {r[n]['written_at']}" if n in r else f"{n} none" for n in ("scoring", "prelook", "final"))
                  + f", {len(list(d.glob('own_*.json')))} own-set reports{gone}")
        print(f"Track {t.no}: the one look is {'taken or begun' if lock_file(t).exists() else 'not begun'}; lines of the job in logs/dev_access.log: {len(look_lines(t))}")
    return 0


def cmd_make_candidate(a, t: Track) -> int:
    start = [re.fullmatch(r"([^=:]+)(?::(-?[0-9.]+))?=(/.+)", x) for x in a.start]
    if not all(start) or any((m[2] is None) != (a.kind == "training") for m in start):
        raise Refused("--start needs NAME=FOLDER (kind training) or NAME:WEIGHT=FOLDER for both models of a blend, with absolute folders")
    start = [{"name": m[1], "dir": m[3], **({"weight": float(m[2])} if m[2] else {})} for m in start]
    guard_files([a.export, a.package, a.out, *(x["dir"] for x in start), *a.data, *a.log, *([a.vocab_check] if a.vocab_check else [])])
    if a.out.exists():
        raise Refused(f"{a.out} exists: a candidate file is written once; use a new name")
    if not a.out.resolve().is_relative_to(LIFT.resolve()):
        raise Refused(f"{a.out} is not below {LIFT}: the scoring job reads a candidate file only from there")
    exp, pkg = a.export.resolve(), a.package.resolve()
    if gone := [str(f) for f in (*a.data, *a.log) if not f.is_file()]:
        raise Refused(f"data files or logs that are missing: {', '.join(gone)}")

    def data(f: Path) -> dict:
        with open(f, "rb") as h:
            return {"file": str(f), "sha256": v.sha256_file(f), "rows": sum(b.count(b"\n") for b in iter(lambda: h.read(1 << 24), b""))}
    vocab, keep = vocab_check(a.vocab_check.resolve()) if a.vocab_check else (None, None)
    facts, p = package_facts(t, pkg)
    p += vocab_problems(t, facts["vocab_rows"], vocab)
    if p:
        raise Refused(f"the package {pkg}: " + "; ".join(p))
    c = {"format": CAND_FORMAT, "track": t.no, "run": a.run, "what": a.what, "kind": a.kind, "choice": a.choice, "start": start, "data": [data(f.resolve()) for f in a.data],
         "training": [{"log": str(f.resolve()), "sha256": v.sha256_file(f), "ended": last_line(f)} for f in a.log], "export": {"dir": str(exp)}}
    made = origin_check(t, c)                                                # before the large files are read
    c.update(start=[{**x, "digest": digest_of(file_hashes(Path(x["dir"])))} for x in start], export={"dir": str(exp), "files": file_hashes(exp)},
             package={"dir": str(pkg), "files": file_hashes(pkg)}, layers=facts["layers"], vocab_rows=facts["vocab_rows"], vocab_check=vocab,
             P={"active": facts["active"], "total": facts["total"]}, written_at=mg.iso(now()))
    p = cand_problems(t, c)
    if p:
        raise Refused("; ".join(p))
    training_check(c)
    same_model(pkg, exp, keep)
    write_once(a.out, json.dumps(c, indent=1) + "\n")
    print(f"{c['run']}: {facts['layers']} layers, {facts['vocab_rows']:,} vocabulary rows, {facts['active']:,} active and {facts['total']:,} total parameters")
    print(f"its records say: {origin_text(made)}")
    print("pin line for tools/l24/PINS.txt (commit it on l24-gate):")
    print(f"{t.name}_CANDIDATE={v.sha256_file(a.out)}  {a.out.resolve()}")
    return 0


COMMANDS = {"decide": cmd_decide, "begin": cmd_begin, "pending": cmd_pending, "plan": cmd_plan, "report": cmd_report, "verify": cmd_verify, "take-look": cmd_verify, "withdraw": cmd_withdraw,
            "check-pins": cmd_check_pins, "print-pins": cmd_print_pins, "approval-line": cmd_approval_line, "status": cmd_status, "make-candidate": cmd_make_candidate}
EARLY_OK = ("check-pins", "begin", "pending", "plan", "report")
NO_TRACK = ("print-pins", "approval-line", "status")


def refusal(t: Track | None, a, msg: str) -> None:
    """The message on the screen and, for the steps of a decision, a file beside the records."""
    what = getattr(a, "phase", a.cmd)
    print(f"L24 GATE{f' Track {t.no}' if t else ''} {what}: REFUSED: {msg}", file=sys.stderr)
    if t is None or a.cmd not in ("decide", "begin", "verify", "take-look"):
        return
    try:
        run = candidate(t, v.parse_pins((REPO / PINS_REL).read_text())[0])[0]["run"]
    except (Refused, OSError, KeyError, AttributeError):
        run = "no_candidate"
    try:
        d = rec_dir(t, run)
        d.mkdir(parents=True, exist_ok=True)
        (d / f"refused_{what}_{now():%Y%m%dT%H%M%S}_{os.getpid()}.json").write_text(json.dumps({"track": t.no, "step": what, "refused": msg, "at": mg.iso(now())}, indent=1) + "\n")
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="L24 gate (see the text at the top of the file)")
    ap.add_argument("--track", type=int, choices=sorted(TRACKS))
    ap.add_argument("--before-approval", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in COMMANDS:
        p = sub.add_parser(n)
        if n == "decide":
            p.add_argument("--phase", required=True, choices=("prelook", "final"))
        elif n == "check-pins":
            p.add_argument("--for", dest="for_", choices=STAGES, default="now")
        elif n == "withdraw":
            p.add_argument("--run", required=True)
            p.add_argument("--why", required=True)
        elif n == "pending":
            p.add_argument("--runs", nargs="+", required=True)
            p.add_argument("--out", type=Path, required=True)
        elif n == "make-candidate":
            for k, many in (("run", 0), ("what", 0), ("choice", 0), ("start", 1)):
                p.add_argument(f"--{k}", required=True, **({"action": "append"} if many else {}))
            p.add_argument("--kind", choices=KINDS, default="training")
            for k in ("export", "package", "out"):
                p.add_argument(f"--{k}", type=Path, required=True)
            p.add_argument("--data", type=Path, action="append", required=True)
            p.add_argument("--log", type=Path, action="append", default=[])
            p.add_argument("--vocab-check", type=Path)
        elif n == "take-look":
            p.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    if a.track is None and a.cmd not in NO_TRACK:
        ap.error(f"{a.cmd} needs --track 3 or --track 2 before it")
    if a.before_approval and (a.cmd not in EARLY_OK or getattr(a, "for_", "") == "decide"):
        ap.error("--before-approval is only for steps that never touch dev: " + ", ".join(EARLY_OK))
    os.umask(0o077)
    os.chdir(REPO)                       # eval.* and data_engine.* are imported from this checkout
    t = TRACKS.get(a.track)
    if t:
        use(t)
    try:
        return COMMANDS[a.cmd](a, t)
    except Refused as e:
        refusal(t, a, str(e))
        return 2
    except Exception:  # noqa: BLE001 -- an error outside the checks: nothing is decided
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
