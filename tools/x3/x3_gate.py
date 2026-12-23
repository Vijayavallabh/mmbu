"""X3 gate: decides whether X3, or else U, replaces X2 as the Track-3 model (tools/x3/x3_gate.py).

Rules: docs/overhaul_addendum_x3_2026-12-23.md, X3-1 to X3-4, as the user approved them (7076587), before any result of X3 and any dev
number of U; quoted verbatim into every record. Nothing runs without the approval line and, for X3, the recipe line, both on registry-v1.
  X3  X2 trained once more with K = 4 experts per token on v9.6a; the average of five snapshots of that training
  U   X3's start model as it is, nothing trained: X2 with K = 4 and one factor per layer on the experts' output; the fallback
Reference: X2 = sft_t3_q36moe72_v94_heal_x2, through its stored own-set predictions, exactly the judge pairs its record lists, and the
dev aggregate that its final record pins by sha256. ONE dev look for both together: see READING 1.
The scoring functions are those of tools/x2/x2_gate.py, tools/moe/moe_gate.py and tools/v95/v95_gate.py, imported from this checkout
(sha256 checked) and never changed. CPU only: it runs no model and takes no dev look.

  --cand X3|U             before the command; needed by every command marked *
  check-pins* [--for now|score|decide]   the pins as committed on x3-gate and every pinned file; score and decide also the approval, the
                          run or U's folder, and the hashes of its weights (24 GB)
  print-pins              every pin that can be computed now (sha256 only, no score)
  digest DIR              the value X3_EXPORT_DIGEST or U_EXPORT_DIGEST needs
  approval-line           the form of the line '- X3-GATE: {json}' for the addendum's section '## Approval'
  recipe-line             the line 'X3-RECIPE: {json}' for K = 4 with the factor
  prelaunch CHAIN         before the launch: approval, recipe, start folder (every tensor), CHAIN's files and the data
  check-command FILE      a smoke test's log or args.json against the recipe (data, steps, GPUs, start, DeepSpeed file and folder only shown)
  make-u                  builds U's folder: hard links to the start folder's files and a copy of its config.json (CPU, a second)
  begin*                  before the first prediction: records the pins of the scoring (scoring.json, once)
  pending* --runs R --out F, plan*   what the scoring job's shared functions ask for
  decide* --phase prelook the own-set bars and the dry runs. Exit 0: LOOK_AUTHORIZED (the one dev look); 10: decided without a look
                          (NOT_PASSED, DROPPED, ABANDONED)
  verify*                 the authorization still stands and no dev access exists (run just before the look)
  decide* --phase final   the dev bars on that look. Exit 0: PASSED; 10: NOT_PASSED or ABANDONED
  status                  what is recorded (no number)
Exit 2: REFUSED (nothing decided; eval_x3/gate/<cand>/refused_*.json says why). Exit 1: an error (nothing decided).
Records: eval_x3/gate/<cand>/{scoring,prelook,final}.json with .txt, written once, read-only. No number of a dev look is printed.

  cd <this checkout> && env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \\
      uv run --project /home/prachh/v/mmbu-moe --no-sync python tools/x3/x3_gate.py [--cand X3|U] <command>
Tests: tools/x3/test_x3.py (fakes), tools/x3/rehearse.py (stored data, no dev number). Who fills which pin when: tools/x3/README.md.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import contextlib  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from decimal import localcontext  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
X2_FILE = REPO / "tools" / "x2" / "x2_gate.py"
X2_SHA256 = "36916b20240f1169d7b7196b2ff27e6afcd5e5d2e512a82bf2f9f8511b57df3c"         # the gate that decided X2


def _load_x2():
    if hashlib.sha256(X2_FILE.read_bytes()).hexdigest() != X2_SHA256:
        raise SystemExit(f"x3_gate: REFUSED: {X2_FILE} is not the gate that decided X2 ({X2_SHA256[:12]}..)")
    spec = importlib.util.spec_from_file_location("x2_gate_for_x3", X2_FILE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


x2 = _load_x2()                        # a private instance (it checks and loads the MoE gate): the places set below are this module's
mg, v = x2.mg, x2.v
Refused, CET = mg.Refused, mg.CET

W = mg.W
CKPT, LOGS = mg.CKPT, mg.LOGS
X2 = "sft_t3_q36moe72_v94_heal_x2"
VARIANT = "XP"                         # the shape of X2: 72 of 256 routed experts
CANDS = ("X3", "U")
K, FORM = 4, "factor"                  # the result of rule X3-2, as the approved text states it
U_RUN = "u_t3_q36moe72_x2_k4s"         # U's name for predictions, records and the look; its folder is ckpt/<name>/export
X2_ROOT, ROOT = W / "eval_x2", W / "eval_x3"
GATE_DIR, JUDGE_DIR = ROOT / "gate", ROOT / "judge"
mg.MOE, mg.GATE_DIR, mg.JUDGE_DIR = ROOT, GATE_DIR, JUDGE_DIR      # the candidates' predictions, records and judge pairs
X3_REF, MAIN_REF = "x3-gate", "registry-v1"
PINS_REL, GATE_REL, JOB_REL = "tools/x3/PINS.txt", "tools/x3/x3_gate.py", "tools/x3/score_x3.sh"
PINS_FILE = REPO / PINS_REL
JOB_CALLER = JOB_REL                   # the caller field of the look's lines in logs/dev_access.log
DEV_SCORER = x2.DEV_SCORER
DESIGN = W / "scratch" / "xp_t3" / "x3"
K_CHOSEN = DESIGN / "K_CHOSEN"

# --- the rules ---------------------------------------------------------------------------------------------------------
RULES_DOC = "docs/overhaul_addendum_x3_2026-12-23.md"
RULES_COMMIT = "7076587708e6027029e77e0aeb957545d3095fd7"      # the approved text (as proposed at e836d6e) and the approval
RULE_BLOCK = ("**What changes in our own rules**", "## X3-5. ")
PROPOSED_AT = dt.datetime(2026, 12, 23, 10, 22, 16, tzinfo=CET)      # e836d6e: no approval of an earlier text counts
ITEMS = ("X3-1", "X3-2", "X3-3", "X3-4", "X3-5")
NEED_ITEMS = {"X3": ("X3-1", "X3-2", "X3-3", "X3-4"), "U": ("X3-1", "X3-2", "X3-4")}
BAR_MSV_ID, BAR_MSV_NEW, BAR_PROXY, BAR_COUNTING = -mg.POINT, -2 * mg.POINT, -mg.POINT, -3 * mg.POINT
BAR_U_BASE = Fraction(-73, 10_000)     # U: at most 0.73 base points lost on MSV-ID, the break-even on dev at K = 4
S_NC_MARGIN = mg.X8B_MARGIN            # 0.0157
MAX_MALFORMED, MAX_CUT, N_REPLIES = 5, 2, 14_204
CHANCE = ("firat_lumbar_mri_stenosis_grade", "garden_femoral_neck_ct")
N_PROXY, N_PROXY7 = 1930, 1232
START_FIRST = dt.datetime(2026, 12, 23, 20, 0, tzinfo=CET)
START_BY = dt.datetime(2026, 12, 24, 20, 0, tzinfo=CET)
TRAINED_BY = dt.datetime(2026, 12, 25, 12, 0, tzinfo=CET)
EXPORT_BY = dt.datetime(2026, 12, 26, 0, 0, tzinfo=CET)
LOOK_BY = dt.datetime(2026, 12, 26, 12, 0, tzinfo=CET)
UPLOAD_BY = dt.datetime(2026, 12, 27, 12, 0, tzinfo=CET)
START_GRACE = x2.START_GRACE           # ms-swift makes the attempt's folder, which gives the launch time, after the start

# --- sizes ---------------------------------------------------------------------------------------------------------------
KS = (6, 5, 4)
EXPERT = 125_829_120                   # active parameters of one more expert per token: 40 layers x 3 x 2,048 x 512
P_X2 = mg.EXPECTED[VARIANT]["active"]  # 3,393,496,432 at K = 8
SHAPE8 = (mg.TOP_K, dict(mg.EXPECTED[VARIANT]), dict(mg.XP_UNTRIMMED))

# --- the recipe (X3-3) -----------------------------------------------------------------------------------------------------
DATA = W / "sft" / "v96a" / "full.jsonl"
DATA_SHA256 = "7f1cf26e417b09760a20fa0b322ace4f789d43a2da992f796d6ac3edb3fa4473"
STEPS, SAVE, SNAPSHOTS = 10_256, 1282, (5128, 6410, 7692, 8974, 10_256)
LR, WARMUP, DECAY, FLOOR = 1e-5, 308, 4820, 0.5
SCHEDULER, SCHEDULER_KW = "warmup_stable_decay", {"num_stable_steps": 0, "num_decay_steps": DECAY, "min_lr_ratio": FLOOR}
SEED, GPUS, TRAINED = 44, "3,4,5,6", 6_129_582_080      # GPUs: reading 10
SMOKE_STEPS = 200                      # a training from X2 with at most so many steps is a technical test
MAX_ATTEMPTS = 3                       # one training, one automatic resume, one more by hand after a reboot
CHAIN = {"X3_CHAIN_SCRIPT": "chain_x3.sh", "X3_CHAIN_ENV": "x3.env", "X3_CHAIN_FILES": "PINS.files", "X3_CHAIN_COMMIT": "CODE_COMMIT"}
CHAIN_REL, AVG_REL = "train/chain_x3.sh", "train/x3_avg.py"
CHAIN_CODE = ("train/sft.sh", "train/trainable_args.sh", "train/x2_avg.py", "train/x3_start.py", AVG_REL, *x2.MOE_CODE)
MOE_TYPE = "qwen3_5_moe"
# the finished trainings of this kind of model, none of them from X2's weights: name -> its start
KNOWN_TRAININGS = {"sft_t3_q36moe_v94_nr": "Qwen/Qwen3.6-35B-A3B", "sft_t3_q36moe72_v94_heal": str(CKPT / "q36moe72_v94_xp_base"),
                   X2: str(CKPT / "sft_t3_q36moe72_v94_heal" / "export")}
# args.json: keys that follow from the folder, the logging and saving, or repeat other keys as text
ARGS_FREE = {"training_args", "model_info", "model_meta", "num_train_epochs", "eval_steps", "dataloader_num_workers", "dataset_num_proc",
             "report_to", "logging_steps", "save_total_limit", "model_suffix", "logging_dir", "run_name", "output_dir", "resume_from_checkpoint"}
NEUTRAL = (mg.NEUTRAL_ARGS | {"--num_train_epochs"}) - {"--seed", "--data_seed", "--model_type", "--output_dir", "--save_steps"}
DOWN_RX = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(?:\d+\.down_proj\.weight|down_proj)")    # not the shared expert

# --- the held-out items of the seven new datasets: scored and reported, never a bar ----------------------------------------------
EXT7 = "new_v9_ext7"
v.SETS[EXT7] = {"p1": v.MSV_ROOT / EXT7 / "items.jsonl", "p2": v.MSV_ROOT / EXT7 / "metadata_items.jsonl", "d1": f"official_{EXT7}",
                "d2": f"official_{EXT7}_meta", "k1": "NEW7_P1", "k2": "NEW7_P2"}
v.FILTERED |= {"NEW7_P1": v.MSV_ROOT / EXT7 / "items_f2.jsonl", "NEW7_P2": v.MSV_ROOT / EXT7 / "metadata_items_f2.jsonl"}
v.SET_ROWS |= {"NEW7_P1": 576, "NEW7_P2": 225}

READING = """\
How this gate reads the rules where they leave a choice (written before any result of X3 and any dev number of U; the own-set results of
X2 with these 4 experts were known, X3-2):
1. One look for both. X3 is decided first. U can be decided only when X3 is out WITHOUT a look: its prelook record says NOT_PASSED,
   DROPPED or ABANDONED, or its look was authorized and the look's cutoff passed with no trace of a look. Once a look of X3 has begun, U is
   refused for good, also after a broken look. Any line of the scoring job and any trace of a dev access of X3 (at any K) or U before the
   authorized look refuses. U may be scored on our own sets at any time after the approval; that decides nothing.
2. DROPPED is recorded for X3 when a rule drops it: not launched by Thu Dec 24 20:00 (15 minutes' grace: the launch is read from ms-swift's
   folder name); not all 10,256 steps saved by Fri Dec 25 12:00 (the time of the last save's trainer_state.json). A launch after Wed 20:00
   and before Thu 20:00 is accepted; the record says which case holds.
3. ABANDONED: no verified export by Sat Dec 26 00:00; no look begun by Sat Dec 26 12:00; the final not recorded by Sun Dec 27 12:00. X2
   stays after NOT_PASSED, DROPPED and ABANDONED. U's export time is the time of the config.json that make-u copied.
4. Bars 1 to 4 are point estimates of paired differences, candidate minus X2, over the same items; a value exactly at the bar passes. The
   paired 95% bootstrap ranges (4,000 draws, the seeds of X2's gate) are reported and never decide. MSV-ID after ruling 3; MSV-new is ext5
   and ext6 pooled; the proxy rows are the 1,930 of X2; without the two chance-level datasets 1,232 must be left, else refused.
5. X2's side is scored again from its stored predictions with exactly the judge pairs its record lists; predictions, pairs, parse counts,
   cut-off replies and conflicts must be those of the record, else refused. The candidates' new pairs come after them.
6. Bar 5: over the 14,204 replies on MSV-ID, MSV-new, the proxy set (both passes) and M1, at most 2 are cut off and none holds
   grader-directed text (both of X5's lists). Pass 1 parses at 0.997 or more, and every Pass-2 reply that was not cut off parses, on MSV-ID
   alone and over all these sets together. A Pass-2 reply that was cut off counts within the 2 and does not fail the parse bar by itself
   (as docs/overhaul_addendum_t2_27b_2026-12-22.md, Approval); a cut-off Pass-1 reply that does not parse still counts against 0.997.
7. Bar 6: X7 of the MoE gate, on the package folder, with the counts of K = 4: total 11,446,560,112, active 2,890,179,952 (X2's
   3,393,496,432 less 125,829,120 for each expert fewer than 8). Another count, other weights than the scored export apart from the trimmed
   vocabulary, or a dry run made differently is a defect and refuses. A failed or slow dry run fails the bar.
8. Bar 7: S = base x (4.66e9 / active)^0.1, each model with its own active count. S at least X2's, compared exactly; S without counting
   items at least X2's - 0.0157; at most 5 malformed Pass-1 replies. X2's aggregate must reproduce S, count and parameters of its record.
9. U is X3's start folder byte for byte, nothing trained; it takes K_CHOSEN's K and form, so it needs that pin, and an approval that covers
   X3-2. The start folder is checked as for X3 (reading 10). U meets the same bars, and may lose at most 0.73 base points (0.8 Pass 1 + 0.2
   Pass 2) on MSV-ID, exactly 0.73 included.
10. X3 is one thing only: the uniform average, 1/5 each, of the five snapshots of the one training that the recipe line describes. It needs:
   - the approval line, with X3-1 to X3-4 (U: X3-1, X3-2 and X3-4), and the recipe line for K = 4 with the factor, both committed on
     registry-v1 before the launch and unchanged there; K_CHOSEN must say the same K and form;
   - a start folder that is X2's export with K = 4 in config.json, each routed expert's down_proj times its layer's factor of alpha.json (to
     half a BF16 step) and nothing else changed. Every tensor is compared, before the launch and at begin, and the start folder's own
     verification (x3_start_k4_verify.json, pinned) must say the same of the same files;
   - GPUs 3, 4, 5 and 6, as the recipe line says since 09cc1cf, before any launch. X3-3 names 0, 1, 2 and 7; the addendum's Approval records the
     user's offer of 3 to 6 (11:44:09). It is four GPUs either way, so steps, packs, rates and seeds stay, and the model does not depend on it;
   - the chain's files older than the launch and equal to the recipe; the averaging and export code that made X's and X2's exports;
   - a command and an args.json equal to X2's, every value included, except the recipe's changes and settings without effect on the model.
     --num_train_epochs is free: the fixed number of steps decides the length. No plugin, no teacher;
   - the data file byte for byte; all 10,256 steps; in every logged step a finite loss and the recipe's rate: from 5e-6 at step 0 straight
     up to 1e-5 at step 308, down along a half cosine to 5e-6 at step 5,128, then 5e-6;
   - at most three attempts, each later one resumed from a checkpoint of an earlier one (from the start only if none left a checkpoint);
     no other training from X2's weights except technical tests of at most 200 steps, whatever their K. To be sure of that, any other
     training of X2's kind of model (qwen3_5_moe) of more than 200 steps in logs/sft_*.log refuses, wherever it starts, except the three
     finished ones: sft_t3_q36moe_v94_nr, sft_t3_q36moe72_v94_heal and X2 itself;
   - each snapshot exported from its own checkpoint and verified, none ever scored; package.soup's report on exactly these five in order;
     the chain's verification, which recomputed the mean; the average's files unchanged since.
11. The one look: every line of logs/dev_access.log that names the run lies between the look's START and END and comes from the scoring job
   or dev_score.py. What needs no dev number of the candidate is checked before the look.
12. new_v9_ext7 (576 + 225 items) is reported for the candidate, and for X2 if the job scored it; an error there decides nothing."""


# --- pins --------------------------------------------------------------------------------------------------------------
TO_FILL = v.TO_FILL
STAGES = ("now", "score", "decide")
X2_ARGS = CKPT / X2 / "v0-20261222-153512" / "args.json"
START = CKPT / f"x3_start_k{K}"
FIXED_FILES = {"X2_GATE_RECORD": X2_ROOT / "gate" / "X2" / "prelook.json", "X2_FINAL_RECORD": X2_ROOT / "gate" / "X2" / "final.json",
               "X2_TRAIN_LOG": LOGS / f"sft_{X2}.log", "X2_ARGS": X2_ARGS, "ALPHA": DESIGN / "design" / "alpha.json",
               "START_VERIFY": START.with_name(f"{START.name}_verify.json"),
               "NEW7_P1": v.FILTERED["NEW7_P1"], "NEW7_P2": v.FILTERED["NEW7_P2"]}
# key -> (kind, the first stage that needs it, the candidate that needs it or None = both)
SPECS = {
    **{k: ("fixed", "now", None) for k in ("PINS_FORMAT", "RULES_COMMIT")}, "RULES_TEXT_SHA256": ("hex64", "now", None),
    "GATE_SHA256": ("hex64", "now", None), "SCORE_JOB_SHA256": ("hex64", "now", None),
    **{k: ("fixed", "now", None) for k in ("X2_GATE_SHA256", "MOE_GATE_SHA256", "X2_RUN", "X2_EXPORT_DIGEST", "U_RUN", "DATA_SHA256", "EXPORT_BY",
                                           "LOOK_BY", "UPLOAD_BY")},
    **{k: ("file", "now", None) for k in FIXED_FILES},
    "INDEPENDENT_CHECK": ("text", "score", None), "APPROVAL_COMMIT": ("commit", "score", None),
    "K_CHOSEN": ("vfile", "score", None), "X3_RECIPE_COMMIT": ("commit", "score", "X3"), **{k: ("vfile", "score", "X3") for k in CHAIN},
    "X3_TRAIN_LOG": ("vfile", "score", "X3"), "X3_EXPORT_VERIFY": ("vfile", "score", "X3"), "X3_EXPORT_DIGEST": ("hex64", "score", "X3"),
    "X3_PACKAGE_DIR": ("path", "decide", "X3"),
    "U_EXPORT_DIGEST": ("hex64", "score", "U"), "U_PACKAGE_DIR": ("path", "decide", "U")}


def now() -> dt.datetime:
    return dt.datetime.now(CET)


def rec_dir(cand: str) -> Path:
    return GATE_DIR / cand


def x3_run(k: int) -> str:
    return f"sft_t3_q36moe72_v96a_k{k}_x3"


def all_runs() -> list[str]:
    return [*(x3_run(k) for k in KS), U_RUN]


def active(k: int) -> int:
    """The package's active parameters at K = k."""
    return P_X2 - (8 - k) * EXPERT


@contextlib.contextmanager
def shape(k: int):
    """The MoE gate's expected counts at K = k, for its census and package checks only."""
    top, exp, raw = SHAPE8
    mg.TOP_K, mg.EXPECTED[VARIANT] = k, {**exp, "active": active(k)}
    mg.XP_UNTRIMMED.update(active=raw["active"] - (8 - k) * EXPERT)
    try:
        yield
    finally:
        mg.TOP_K, mg.EXPECTED[VARIANT] = top, dict(exp)
        mg.XP_UNTRIMMED.update(raw)


def fixed_values() -> dict[str, str]:
    return {"PINS_FORMAT": "x3-pins-1", "RULES_COMMIT": RULES_COMMIT, "X2_GATE_SHA256": X2_SHA256, "MOE_GATE_SHA256": x2.MOE_SHA256, "X2_RUN": X2,
            "X2_EXPORT_DIGEST": "0d9a3904d8cbbf6800b99a7b955721588c895b7b4383cc882dc4dd5704e7fb39", "U_RUN": U_RUN, "DATA_SHA256": DATA_SHA256,
            "EXPORT_BY": mg.iso(EXPORT_BY), "LOOK_BY": mg.iso(LOOK_BY), "UPLOAD_BY": mg.iso(UPLOAD_BY)}


def doc_at(rev: str) -> str:
    raw = mg.git_show(rev, RULES_DOC)
    if raw is None:
        raise Refused(f"git show {rev}:{RULES_DOC} failed")
    return raw.decode()


def bare(line: str) -> str:
    return line.strip(" `-*")


def rules_text(rev: str) -> str:
    """The table of changed rules and X3-1 to X3-4 at a commit, byte for byte."""
    lines = doc_at(rev).split("\n")
    at = [i for i, x in enumerate(lines) if x.startswith(RULE_BLOCK[0])]
    end = next((i for i in range(at[0] + 1, len(lines)) if lines[i].startswith(RULE_BLOCK[1])), None) if len(at) == 1 else None
    if end is None:
        raise Refused(f"{RULES_DOC} at {rev[:12]}: the text from '{RULE_BLOCK[0]}' to '{RULE_BLOCK[1]}' is not there exactly once")
    return "\n".join(lines[at[0]:end])


def value_problem(key: str, kind: str, val: str) -> str | None:
    if kind == "fixed":
        want = fixed_values()[key]
        return None if val == want else f"must be {want}"
    want = K_CHOSEN if key == "K_CHOSEN" else FIXED_FILES.get(key)
    if want and (m := v.FILE_PIN.fullmatch(val)) and Path(m.group(2)) != want:
        return f"path must be {want}"
    return x2.value_problem(key, "vfile" if kind == "file" else kind, val)


pin_file = x2.pin_file


def records() -> dict[str, dict]:
    """{candidate: {scoring, prelook, final: record}}, each with its own sha256."""
    out: dict = {c: {} for c in CANDS}
    for c in CANDS:
        for name in ("scoring", "prelook", "final"):
            f = rec_dir(c) / f"{name}.json"
            if f.is_file():
                out[c][name] = {**json.loads(f.read_text()), "_sha256": v.sha256_file(f)}
    return out


def check_pins(stage: str, cand: str, recs: dict | None = None) -> tuple[dict, list[str]]:
    """(pins, problems) for a stage, without the MoE gate's pins, the approval and the run (require does all of it)."""
    if not PINS_FILE.is_file():
        return {}, [f"{PINS_FILE} is missing"]
    data = PINS_FILE.read_bytes()
    pins, p = v.parse_pins(data.decode())
    if mg.git_show(X3_REF, PINS_REL) != data:
        p.append(f"{PINS_REL} differs from {X3_REF}'s committed file (pins are read only as committed)")
    p += [f"PINS: unknown key {k}" for k in sorted(set(pins) - set(SPECS))]
    for key, (kind, first, who) in SPECS.items():
        if key not in pins:
            p.append(f"PINS: key {key} missing")
            continue
        val = pins[key]
        if val == TO_FILL:
            if STAGES.index(first) <= STAGES.index(stage) and who in (None, cand):
                p.append(f"PINS: {key} is TO_FILL but needed for {stage} of {cand}")
            continue
        bad = value_problem(key, kind, val)
        if bad:
            p.append(f"PINS: {key}={val[:90]}: {bad}")
        elif kind in ("file", "vfile"):
            f = pin_file(pins, key)
            if not f.is_file() or v.sha256_file(f) != v.FILE_PIN.fullmatch(val).group(1):
                p.append(f"PINS: {key}: {f} is missing or not the pinned file")
    for key, rel in (("GATE_SHA256", GATE_REL), ("SCORE_JOB_SHA256", JOB_REL)):
        want, c, f = pins.get(key), mg.git_show(X3_REF, rel), REPO / rel
        if want != TO_FILL and (not f.is_file() or v.sha256_file(f) != want or c is None or hashlib.sha256(c).hexdigest() != want):
            p.append(f"{rel} is not the pinned file, here and as committed on {X3_REF}")
    seen = pins.get("INDEPENDENT_CHECK", TO_FILL)
    if seen != TO_FILL and not all(str(pins.get(k)) in seen for k in ("GATE_SHA256", "SCORE_JOB_SHA256")):
        p.append("INDEPENDENT_CHECK does not name the pinned GATE_SHA256 and SCORE_JOB_SHA256: the check was of other code")
    t0 = rules_text(RULES_COMMIT)
    if pins.get("RULES_TEXT_SHA256") not in (TO_FILL, v.sha256_text(t0)):
        p.append(f"RULES_TEXT_SHA256 is not the rule text at {RULES_COMMIT}")
    if rules_text(MAIN_REF) != t0:
        p.append(f"the rules in {RULES_DOC} changed on {MAIN_REF} since {RULES_COMMIT[:12]}: this gate was written for the old ones; stop and ask")
    for c, rs in (recs or {}).items():                # a filled pin never changes once a record holds it
        for name, rec in rs.items():
            p += [f"PINS: {k} was {str(old)[:60]} in {c}'s {name}.json, now {str(pins.get(k))[:60]}: a filled pin never changes"
                  for k, old in (rec.get("pins") or {}).items() if old != TO_FILL and pins.get(k) != old]
    return pins, p


def pins_or_refuse(stage: str, cand: str, recs: dict) -> dict:
    pins, p = check_pins(stage, cand, recs)
    if p:
        raise Refused("pins: " + "; ".join(p[:12]) + (f" (+{len(p) - 12} more)" if len(p) > 12 else ""))
    return pins


def require(stage: str, cand: str, recs: dict, deep: bool = False) -> tuple[dict, dict, dict | None]:
    """(our pins, the MoE gate's pins, the candidate's run): everything a stage relies on, or Refused."""
    pins = pins_or_refuse(stage, cand, recs)
    moe_pins = mg.require_pins(VARIANT, mg.pin_records(x2.moe_records()), job_copy=True)
    if stage == "now":
        return pins, moe_pins, None
    appr = approval(pins["APPROVAL_COMMIT"], NEED_ITEMS[cand])
    done = (recs[cand].get("scoring") or {}).get("run")
    done = None if deep else done
    run = x3_check(pins, appr, done) if cand == "X3" else u_check(pins, done)
    return pins, moe_pins, {**run, "approval": appr}


# --- what is committed on registry-v1: the approval, the recipe -------------------------------------------------------------
def on_main(rev: str, what: str) -> dt.datetime:
    """The commit's time; Refused if it is not on registry-v1."""
    rc, when = mg.git("log", "-1", "--format=%cI", rev)
    if rc != 0 or mg.git("merge-base", "--is-ancestor", rev, MAIN_REF)[0] != 0:
        raise Refused(f"{what} {rev[:12]} is not on {MAIN_REF}")
    return mg.parse_time(when.strip())


def approval_line(rev: str) -> dict:
    """The one line '- X3-GATE: {json}' of the section '## Approval' at a commit."""
    text, where = doc_at(rev), f"{RULES_DOC} at {rev[:12]}"
    parts = re.split(r"(?m)^## ", text)
    sec = [p for p in parts if p.startswith("Approval")]
    got = [bare(x) for p in sec for x in p.split("\n") if bare(x).startswith("X3-GATE:")]
    if len(sec) != 1 or len(got) != 1 or sum(bare(x).startswith("X3-GATE:") for x in text.split("\n")) != 1:
        raise Refused(f"the user's approval is not recorded: {where} does not hold exactly one line '- X3-GATE: {{json}}', in '## Approval'")
    try:
        d = json.loads(got[0].removeprefix("X3-GATE:"))
        ok = isinstance(d, dict) and set(d) == {"approved", "at", "words"} and isinstance(d["approved"], list) and \
            len(set(d["approved"])) == len(d["approved"]) and set(d["approved"]) <= set(ITEMS) and isinstance(d["words"], str) and d["words"].strip()
        at = dt.datetime.fromisoformat(d["at"]) if ok else None
    except (ValueError, TypeError):
        ok, at = False, None
    if not ok or at.tzinfo is None:
        raise Refused(f"{where}: the X3-GATE line needs exactly approved (a list out of {', '.join(ITEMS)}), at (a time with its zone) and words "
                      "(the user's own)")
    return d


def approval(rev: str, need: tuple[str, ...]) -> dict:
    if rev == TO_FILL:
        raise Refused("the user's approval is not recorded (APPROVAL_COMMIT is TO_FILL): nothing of X3 or U is scored or decided")
    d, when = approval_line(rev), on_main(rev, "APPROVAL_COMMIT")
    if approval_line(MAIN_REF) != d:
        raise Refused(f"the X3-GATE line on {MAIN_REF} is not the one of APPROVAL_COMMIT: the approval changed")
    if not PROPOSED_AT <= dt.datetime.fromisoformat(d["at"]) <= when + dt.timedelta(minutes=5):
        raise Refused(f"the approval's time {d['at']} is not between the proposal and its commit ({mg.iso(when)})")
    miss = [x for x in need if x not in d["approved"]]
    if miss:
        raise Refused(f"the user's approval does not cover {', '.join(miss)}, which this needs")
    return {**d, "commit": rev, "committed_at": when}


def k_chosen(f: Path) -> dict:
    """{'k', 'form', 'rule_output_sha256'} of K_CHOSEN, exactly three lines, which must be the result that the approved text states."""
    lines = f.read_text().split() if f.is_file() else []
    m = re.fullmatch(rf"K={K} FORM={FORM} RULE_OUTPUT_SHA256=([0-9a-f]{{64}})", " ".join(lines))
    if not m:
        raise Refused(f"{f} is missing or not the three lines K={K}, FORM={FORM}, RULE_OUTPUT_SHA256=<64 hex>: the approved text fixes this K and form")
    return {"k": K, "form": FORM, "rule_output_sha256": m.group(1)}


def recipe_wanted(k: int, form: str) -> dict:
    """The one recipe this gate accepts for a K and a form, as the committed line must state it."""
    return {"run": x3_run(k), "start_model": str(CKPT / f"x3_start_k{k}"), "k": k, "form": form, "teacher": None, "data": str(DATA),
            "data_sha256": DATA_SHA256, "steps": STEPS, "gpus": GPUS, "learning_rate": LR, "lr_scheduler": SCHEDULER, "lr_scheduler_kwargs": SCHEDULER_KW,
            "warmup_ratio": 0.03, "seed": SEED, "data_seed": SEED, "save_steps": SAVE, "snapshots": list(SNAPSHOTS),
            "average": "uniform, of the five snapshots: weight 1/5 each; the start model is not in it"}


def recipe_line(k: int, form: str) -> str:
    return "X3-RECIPE: " + json.dumps(recipe_wanted(k, form))


def recipe(rev: str, k: int, form: str) -> str:
    """The recipe line at a commit: exactly one in the document, with the values of recipe_wanted(k, form)."""
    where = f"{RULES_DOC} at {rev[:12]}"
    got = [bare(x) for x in doc_at(rev).split("\n") if bare(x).startswith("X3-RECIPE:")]
    if len(got) != 1:
        raise Refused(f"{where} holds {len(got)} lines 'X3-RECIPE: {{json}}', not one")
    try:
        r = json.loads(got[0].removeprefix("X3-RECIPE:"))
    except ValueError:
        r = None
    want = recipe_wanted(k, form)
    if r != want:
        bad = sorted(x for x in set(r) | set(want) if x not in r or x not in want or r[x] != want[x]) if isinstance(r, dict) else ["not JSON"]
        raise Refused(f"{where}: the recipe is not the one this gate accepts for K = {k}, form {form}: {', '.join(bad)}")
    return got[0]


# --- folders of weights ----------------------------------------------------------------------------------------------------
weights_of, same = x2.weights_of, x2.same


def file_hashes(d: Path) -> dict[str, str]:
    files = sorted((f for f in Path(d).iterdir() if f.is_file()), key=lambda f: f.name.encode()) if Path(d).is_dir() else []
    if not files:
        raise Refused(f"{d}: no files")
    with ThreadPoolExecutor(6) as ex:
        return dict(zip([f.name for f in files], ex.map(v.sha256_file, files)))


def digest_of(files: dict[str, str]) -> str:
    """sha256 of `cd DIR && LC_ALL=C sha256sum *`'s output."""
    return v.sha256_text("".join(f"{files[n]}  {n}\n" for n in sorted(files, key=str.encode)))


def config_is_x2s(d: Path, k: int) -> None:
    """d/config.json is X2's with num_experts_per_tok = k and no other difference."""
    a, b = (v.load_json(Path(x) / "config.json", f"config of {x}") for x in (d, CKPT / X2 / "export"))
    got = (a.get("text_config") or {}).get("num_experts_per_tok")
    if got != k:
        raise Refused(f"{d}/config.json: num_experts_per_tok {got}, not {k}")
    a["text_config"]["num_experts_per_tok"] = (b.get("text_config") or {}).get("num_experts_per_tok")
    if a != b:
        raise Refused(f"{d}/config.json differs from X2's in more than num_experts_per_tok")


def scaled_problem(a: dict, b: dict, alpha: list[float]) -> str | None:
    """None if folder b's tensors are a's, byte for byte, with each routed expert's down_proj times its layer's factor (|stored - exact
    product| at most half a BF16 step, with room for a float32 product), else the reason. a, b: moe_gate.tensors."""
    import numpy as np
    if set(a) != set(b):
        return f"tensor names differ: {sorted(set(a) ^ set(b))[:3]}"

    def raw(t):
        with open(t["file"], "rb") as f:
            f.seek(t["start"])
            return f.read(t["end"] - t["start"])

    def f64(x):
        return (np.frombuffer(x, "<u2").astype(np.uint32) << 16).view(np.float32)

    def one(n):
        p, q, m = a[n], b[n], DOWN_RX.fullmatch(n)
        if (p["dtype"], p["shape"]) != (q["dtype"], q["shape"]):
            return f"{n}: dtype or shape differs"
        x, y = raw(p), raw(q)
        if not m:
            return None if x == y else f"{n} differs from X2's"
        if p["dtype"] != "BF16":
            return f"{n} is {p['dtype']}"
        got, want = f64(y), f64(x).astype(np.float64) * alpha[int(m.group(1))]
        ok = np.abs(got - want) <= np.maximum(np.spacing(np.abs(got)).astype(np.float64) * 32768 * 1.001, 1e-37)
        return None if bool(ok.all()) else f"{n} is not X2's times {alpha[int(m.group(1))]:.6f}"
    with ThreadPoolExecutor(6) as ex:
        bad = [x for x in ex.map(one, sorted(a)) if x]
    n = sum(t["shape"][0] if x.endswith("experts.down_proj") else 1 for x, t in a.items() if DOWN_RX.fullmatch(x))
    if n != mg.LAYERS * mg.XP_EXPERTS:
        bad.insert(0, f"{n} routed experts' down_proj, not {mg.LAYERS * mg.XP_EXPERTS:,}")
    return "; ".join(bad[:3]) + (f" (+{len(bad) - 3} more)" if len(bad) > 3 else "") if bad else None


def start_check() -> dict:
    """The start folder: X2's export with K = 4 and the factors of alpha.json. Every file is hashed, every tensor is compared, and the
    folder's own verification must be of these files."""
    d, ref = CKPT / f"x3_start_k{K}", CKPT / X2 / "export"
    files, rf = file_hashes(d), file_hashes(ref)
    if digest_of(rf) != fixed_values()["X2_EXPORT_DIGEST"]:
        raise Refused(f"{ref} is not X2's export as its gate decided it")
    config_is_x2s(d, K)
    own = {"config.json", "export_report.json", "soup_report.json"}             # they state counts; the model does not read the last two
    diff = sorted(n for n in rf if n not in own and not n.endswith(".safetensors") and files.get(n) != rf[n])
    extra = sorted(n for n in files if n not in rf)
    if diff or any(not n.endswith((".json", ".txt", ".md")) for n in extra):
        raise Refused(f"{d}: files that are not X2's: {(diff + extra)[:5]}")
    alpha = v.load_json(FIXED_FILES["ALPHA"], "the factors").get(str(K))
    if not isinstance(alpha, list) or len(alpha) != mg.LAYERS:
        raise Refused(f"{FIXED_FILES['ALPHA']} holds no {mg.LAYERS} factors for K = {K}")
    bad = scaled_problem(mg.tensors(ref), mg.tensors(d), alpha)
    if bad:
        raise Refused(f"{d}: form {FORM}, but {bad}")
    with shape(K):
        bad = mg.ms1_census_problems(mg.census(d))
    if bad:
        raise Refused(f"wrong start folder {d}: " + "; ".join(bad))
    r = v.load_json(FIXED_FILES["START_VERIFY"], "the start folder's verification")
    a = r.get("against_x2") or {}
    want = {"ok": True, "problems": [], "k": K, "form": FORM, "export_final": str(d), "x2": str(ref), "factors": alpha,
            "alpha_sha256": v.sha256_file(FIXED_FILES["ALPHA"])}
    bad = [x for x, y in want.items() if r.get(x) != y] + ([] if (a.get("problems"), a.get("scaled")) == ([], mg.LAYERS * mg.XP_EXPERTS) else ["against_x2"]) \
        + ([] if (r.get("tensors") or {}).get("sha256") == files else ["the files' sha256"])
    if bad:
        raise Refused(f"{FIXED_FILES['START_VERIFY']} is not the verification of {d} as it is: {', '.join(bad)}")
    return {"dir": str(d), "k": K, "form": FORM, "factors": alpha, "files": files, "safetensors": weights_of(files), "extra_files": extra}


# --- U ----------------------------------------------------------------------------------------------------------------------
U_WHAT = f"X3's start model as it is, nothing trained: X2 with {K} experts per token and one factor per layer on the experts' output"


def u_check(pins: dict, done: dict | None) -> dict:
    """U is the start folder, file for file. done: as in x3_check."""
    ch = k_chosen(K_CHOSEN)
    d = CKPT / U_RUN / "export"
    files = file_hashes(d)
    if digest_of(files) != pins["U_EXPORT_DIGEST"]:
        raise Refused(f"wrong export {d}: its digest is {digest_of(files)[:12]}.., pinned {pins['U_EXPORT_DIGEST'][:12]}..")
    start = done["start"] if done else start_check()
    if files != start["files"]:
        raise Refused(f"{d} is not X3's start model as it is: {sorted(n for n in {*files, *start['files']} if files.get(n) != start['files'].get(n))[:5]}")
    with shape(K):
        c = mg.census(d)
        bad = mg.ms1_census_problems(c)
    if bad:
        raise Refused(f"wrong export {d}: " + "; ".join(bad))
    return {"run": U_RUN, "k": K, "form": FORM, "k_chosen": ch, "what": U_WHAT, "start": start, "export_time": v.file_time(d / "config.json"),
            "export_digest": pins["U_EXPORT_DIGEST"], "safetensors": weights_of(files), "census": {x: c[x] for x in ("total", "active", "num_experts", "top_k")}}


def cmd_make_u(a) -> int:
    src, dst = CKPT / f"x3_start_k{K}", CKPT / U_RUN / "export"
    if dst.parent.exists():
        raise Refused(f"{dst.parent} exists")
    tmp = dst.with_name("export.partial")
    tmp.mkdir(parents=True)
    try:
        for f in sorted(src.iterdir()):
            (shutil.copyfile if f.name == "config.json" else os.link)(f, tmp / f.name)      # config.json's time says when U was made
        os.rename(tmp, dst)
    except BaseException:
        shutil.rmtree(dst.parent)
        raise
    print(f"U: {dst} (hard links to {src}, config.json copied); next: digest {dst}")
    return 0


# --- X3's training (reading 10) ------------------------------------------------------------------------------------------------
commands, command, logged = x2.commands, x2.command, x2.logged


def is_kwargs(x) -> bool:
    try:
        return (json.loads(x) if isinstance(x, str) else x) == SCHEDULER_KW
    except ValueError:
        return False


def command_problems(args: dict, k: int) -> dict[str, str]:
    """{argument: what is wrong} against X2's command with the recipe's changes."""
    c = commands(FIXED_FILES["X2_TRAIN_LOG"])
    if len(c) != 1:
        raise Refused(f"X2's training log holds {len(c)} 'run sh:' lines, not 1")
    want = {**c[0], "--model": str(CKPT / f"x3_start_k{k}"), "--dataset": str(DATA), "--nproc_per_node": "4", "--learning_rate": "1e-5",
            "--lr_scheduler_type": SCHEDULER, "--lr_scheduler_kwargs": SCHEDULER_KW, "--max_steps": str(STEPS), "--save_steps": str(SAVE),
            "--seed": str(SEED), "--data_seed": str(SEED), "--output_dir": str(CKPT / x3_run(k))}
    out = {}
    for key in sorted((set(args) | set(want)) - NEUTRAL):
        ok = key in args and key in want and (is_kwargs(args[key]) if key == "--lr_scheduler_kwargs" else same(args[key], want[key]))
        if not ok:
            out[key] = f"{key} {args.get(key)}, not {want.get(key)}"
    return out


def args_diff(a: dict, k: int) -> dict[str, str]:
    """{key: what is wrong} of an args.json against X2's (every key), with the recipe's changes."""
    r = v.load_json(FIXED_FILES["X2_ARGS"], "X2's arguments")
    start = str(CKPT / f"x3_start_k{k}")
    want = {**r, "model": start, "model_dir": start, "dataset": [str(DATA)], "learning_rate": LR, "lr_scheduler_type": SCHEDULER,
            "lr_scheduler_kwargs": SCHEDULER_KW, "max_steps": STEPS, "save_steps": SAVE, "seed": SEED, "data_seed": SEED, "global_world_size": 4,
            "local_world_size": 4}
    return {x: f"{x} {str(a.get(x, 'missing'))[:80]}, not {str(want.get(x, 'missing'))[:80]}" for x in sorted((set(a) | set(want)) - ARGS_FREE)
            if not (x in a and x in want and (is_kwargs(a[x]) if x == "lr_scheduler_kwargs" else a[x] == want[x]))}


def args_problems(f: Path, k: int) -> list[str]:
    """What is wrong in an attempt's own args.json."""
    a = v.load_json(f, "the training's arguments")
    bad = list(args_diff(a, k).values())
    if Path(str(a.get("output_dir"))) != f.parent:
        bad.append(f"output_dir {a.get('output_dir')}, not {f.parent}")
    return bad


def rate(step: int) -> float:
    """The recipe's learning rate after `step` steps (transformers' warmup_stable_decay with these options)."""
    if step < WARMUP:
        x = step / WARMUP
    elif step < WARMUP + DECAY:
        x = 0.5 * (1 + math.cos(math.pi * (step - WARMUP) / DECAY))
    else:
        x = 0.0
    return LR * (FLOOR + (1 - FLOOR) * x)


def steps_problem(rows: list[dict]) -> str | None:
    """Every logged step (logging.jsonl: rates rounded to 8 decimals) has a finite loss and the recipe's rate."""
    seen = 0
    for x in rows:
        if "loss" not in x:
            continue
        loss, lr, at = x["loss"], x.get("learning_rate"), re.fullmatch(r"(\d+)/(\d+)", str(x.get("global_step/max_steps")))
        if not at or int(at.group(2)) != STEPS:
            return f"a step of {x.get('global_step/max_steps')}, not of {STEPS}"
        n = int(at.group(1))
        if not isinstance(loss, (int, float)) or not 0 <= loss < float("inf"):
            return f"loss {loss} at step {n}"
        if not isinstance(lr, (int, float)) or not abs(lr - rate(n)) <= x2.LR_TOL:
            return f"learning rate {lr} at step {n}, the recipe has {rate(n):.4g}"
        seen += 1
    return None if seen else "no logged step"


def state_problem(state: dict) -> str | None:
    """The last save's own record: all steps done, and its log history (a resume carries it on) on the recipe's rate, not rounded."""
    if (state.get("global_step"), state.get("max_steps")) != (STEPS, STEPS):
        return f"trained {state.get('global_step')}/{state.get('max_steps')} steps, the recipe has {STEPS}"
    hist = [h for h in state.get("log_history") or [] if "learning_rate" in h]
    steps = [h.get("step") for h in hist]
    if steps != sorted(set(steps)) or not steps or steps[-1] < STEPS - 10 or len(steps) < STEPS // 10:
        return "its log history does not cover the training"
    for h in hist:
        if not all(isinstance(h.get(k), (int, float)) and math.isfinite(h[k]) for k in ("loss", "grad_norm")):
            return f"a loss or gradient that is not finite at step {h['step']}"
        if abs(h["learning_rate"] / rate(h["step"]) - 1) > 1e-6:
            return f"learning rate {h['learning_rate']} at step {h['step']}, the recipe has {rate(h['step']):.6g}"
    return None


def attempt_dirs(run: str) -> list[tuple[dt.datetime, Path]]:
    """The attempts' folders by time (ms-swift: v<n>-<date>-<time>)."""
    out = [(dt.datetime.strptime(m.group(1), "%Y%m%d-%H%M%S").replace(tzinfo=CET), d) for d in (CKPT / run).glob("v*-*")
           if (m := re.fullmatch(r"v\d+-(\d{8}-\d{6})", d.name))]
    return sorted(out)


def attempts(run: str, k: int) -> tuple[list[tuple[dt.datetime, Path]], dict[int, Path]]:
    """(the attempts, {snapshot step: the attempt whose checkpoint it must come from}). Each later attempt resumes from a checkpoint
    of an earlier one; from the start only if none left a complete checkpoint."""
    dirs = attempt_dirs(run)
    if not 1 <= len(dirs) <= MAX_ATTEMPTS:
        raise Refused(f"{run}: {len(dirs)} training attempts (ckpt/{run}/v*-*): one training and at most {MAX_ATTEMPTS - 1} resumes are allowed")
    origin: dict[Path, tuple[Path | None, int]] = {}
    for i, (_, d) in enumerate(dirs):
        bad = args_problems(d / "args.json", k)
        if bad:
            raise Refused(f"{d}/args.json is not the recipe: {'; '.join(bad[:6])}")
        rows, last = logged(d / "logging.jsonl"), i == len(dirs) - 1
        if not last and any("train_runtime" in x for x in rows):
            raise Refused(f"{run}: {d.name} finished and another training followed: only one training is allowed")
        why = steps_problem(rows) if rows or last else None                    # a crash before the first logged step leaves none
        if why:
            raise Refused(f"{d}/logging.jsonl: {why}")
        src, before = json.loads((d / "args.json").read_text()).get("resume_from_checkpoint"), [x for _, x in dirs[:i]]
        if src is None:
            parts = ("latest", "trainer_state.json", "config.json")          # as the chain's own test of a complete save
            whole = [c for e in before for c in e.glob("checkpoint-*") if all((c / n).is_file() for n in parts)]
            if whole:
                raise Refused(f"{run} was started again although {whole[0].parent.name} left {whole[0].name}: a second training, not a resume")
            origin[d] = (None, 0)
        else:
            c = Path(src)
            if c.parent not in before or not re.fullmatch(r"checkpoint-\d+", c.name):
                raise Refused(f"{run} was resumed from {src}, not from its own earlier attempt")
            origin[d] = (c.parent, int(c.name.split("-")[1]))
    made = {}
    for n in SNAPSHOTS:
        d = dirs[-1][1]
        while origin[d][0] is not None and n <= origin[d][1]:
            d = origin[d][0]
        made[n] = d
    return dirs, made


def is_moe(args: dict[str, str]) -> bool | None:
    """Whether a training's command starts from a model of X2's kind (qwen3_5_moe): by the command, else by the start's config.json.
    None: neither tells."""
    model, kind = args.get("--model", ""), args.get("--model_type")
    if kind == MOE_TYPE or re.search(r"-A\d+B\b", model):
        return True
    if model.startswith("/"):
        try:
            c = json.loads((Path(model) / "config.json").read_text())
            return c.get("model_type") == MOE_TYPE or "num_experts" in (c.get("text_config") or {})
        except (OSError, ValueError, AttributeError):
            pass
    return False if kind or model.startswith("Qwen/") else None


def other_trainings(run: str) -> None:
    """No other training from X2's weights, at any K, apart from technical tests. No list of folders decides it: every training of a model
    of X2's kind with more than SMOKE_STEPS steps refuses, wherever it starts, except X3's own and KNOWN_TRAININGS (logs' commands only)."""
    for f in sorted(LOGS.glob("sft_*.log")):
        with open(f, errors="replace") as h:
            cmds = [m.group(1) for line in h if line.startswith("run sh:") and (m := mg.RUN_SH.match(line.rstrip("\n").split("\r")[0]))]
        for cmd in cmds:
            a = dict(re.findall(r"(?<=\s)(--\w+)[ =]+(?!--)(\S+)", cmd))             # given twice: the last one counts
            n, out, start = a.get("--max_steps", ""), a.get("--output_dir", ""), a.get("--model", "").rstrip("/")
            if re.fullmatch(r"\d+", n) and 0 < int(n) <= SMOKE_STEPS:
                continue
            if out == str(CKPT / run) and f.name.startswith(f"sft_{run}."):
                continue                                                       # X3's own: run_check reads its command and its attempts
            name = Path(out).name
            if (out == str(CKPT / name) and KNOWN_TRAININGS.get(name) == start and f.name in (f"sft_{name}.log", f"sft_{name}.outer.log")
                    and "--resume_from_checkpoint" not in cmd):
                continue
            moe = is_moe(a)
            if moe is not False:
                raise Refused(f"{f.name} is another training of more than {SMOKE_STEPS} steps "
                              + (f"of X2's kind of model (from {start})" if moe else f"and nothing tells what model it starts from ({start or 'no --model'})")
                              + ": only X3's own is allowed; stop and ask")


def not_scored() -> None:
    """No snapshot and no checkpoint of the training was scored: only the average, under the run's own name, may be."""
    rx = re.compile(r"sft_t3_q36moe72_v96a_k\d_x3(?:[A-Za-z0-9_-]|/(?!export(?![A-Za-z0-9_.-])))")
    seen = [str(p) for r, pat in ((ROOT, "*"), (X2_ROOT, "*"), (v.DEV_SCORES, "*"), (LOGS, "eval_dev_*")) if r.is_dir() for p in r.glob(pat)
            if rx.search(p.name)]
    if v.DEV_ACCESS_LOG.is_file():
        with open(v.DEV_ACCESS_LOG, errors="replace") as f:
            seen += [f"a line of {v.DEV_ACCESS_LOG}"] if any(rx.search(line) for line in f) else []
    if seen:
        raise Refused(f"a snapshot or checkpoint of the training was scored ({seen[:3]}): only the average may be; stop and ask")


def chain_env(f: Path) -> dict[str, str]:
    """x3.env's KEY=value lines as bash reads them: plain values, a value in single quotes, ${K} and $K after K's own line, and the one
    sum that gives the active parameters. Anything else is refused."""
    out: dict[str, str] = {}
    for line in f.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = re.fullmatch(r"([A-Z][A-Z0-9_]*)=(?:'([^']*)'|\$\(\( (\d+) \+ K \* (\d+) \)\)|((?:[A-Za-z0-9_./:,+@%-]|\$\{K\}|\$K(?![A-Za-z0-9_]))*))(\s+#.*|\s*)", line)
        k = out.get("K", "")
        if not m or m.group(1) in out or ("$" in line.split("#")[0] and m.group(2) is None and not re.fullmatch(r"\d", k)):
            raise Refused(f"{f}: not a plain KEY=value line, or a second one: {line[:80]!r}")
        key, quoted, a, b, plain = m.groups()[:5]
        out[key] = quoted if quoted is not None else str(int(a) + int(k) * int(b)) if a else plain.replace("${K}", k).replace("$K", k)
    return out


def chain_check(d: Path, k: int, form: str, start: dict) -> dict[str, str]:
    """The hashes of PINS.files: the chain in folder d is committed code with the recipe's settings, the start folder's weights and
    the recipe's data."""
    env, code = chain_env(d / "x3.env"), (d / "CODE_COMMIT").read_text().strip()
    if not v.HEX40.fullmatch(code):
        raise Refused(f"{d}/CODE_COMMIT is not a full commit")
    for rel, f in {CHAIN_REL: d / "chain_x3.sh", **{c: d / "code" / c for c in CHAIN_CODE}}.items():
        if not f.is_file() or f.read_bytes() != mg.git_show(code, rel):
            raise Refused(f"the chain's {f} is not {rel} of its commit {code[:12]}")
        if rel in x2.MOE_CODE and f.read_bytes() != mg.git_show(x2.MOE_CODE_COMMIT, rel):
            raise Refused(f"the chain's {f} is not the {rel} that made X's and X2's exports")
    raw = SHAPE8[2]
    want = {"K": k, "FORM": form, "LR_SCHED": SCHEDULER, "WARMUP": "0.03", "DEEPSPEED": "zero3", "RUN": x3_run(k), "START_MODEL": str(CKPT / f"x3_start_k{k}"), "DATA": str(DATA), "DATA_SHA": DATA_SHA256, "LR": "1e-5", "SEED": SEED,
            "DATA_SEED": SEED, "SAVE_STEPS": SAVE, "SNAP_STEPS": ",".join(map(str, SNAPSHOTS)), "MAX_STEPS": STEPS, "GPUS": GPUS,
            "EXPECT_TOPK": k, "EXPECT_EXPERTS": 72, "EXPECT_TOTAL": raw["total"], "EXPECT_ACTIVE": raw["active"] - (8 - k) * EXPERT, "EXPECT_TRAINED": TRAINED}
    bad = [f"{x}={env.get(x)}, not {y}" for x, y in want.items() if not same(env.get(x), y)]
    if not is_kwargs(env.get("LR_KWARGS")):
        bad.append(f"LR_KWARGS={env.get('LR_KWARGS')}")
    if env.get("TEST", "0") != "0":
        bad.append(f"TEST={env['TEST']}")
    if bad:
        raise Refused(f"{d}/x3.env is not the recipe: {'; '.join(bad)}")
    pinned = {}
    for line in (d / "PINS.files").read_text().splitlines():
        m = v.FILE_PIN.fullmatch(line)
        if not m or m.group(2) in pinned:
            raise Refused(f"{d}/PINS.files: not one '<sha256>  <path>' line per file")
        pinned[m.group(2)] = m.group(1)
    if {n: pinned.get(f"{want['START_MODEL']}/{n}") for n in start["safetensors"]} != start["safetensors"]:
        raise Refused(f"{d}/PINS.files does not hold the start folder's weights")
    if pinned.get(want["DATA"]) != DATA_SHA256:
        raise Refused(f"{d}/PINS.files does not hold the recipe's data (v9.6a)")
    return pinned


def data_check() -> dict:
    if not DATA.is_file() or v.sha256_file(DATA) != DATA_SHA256:
        raise Refused(f"{DATA} is not the recipe's data (v9.6a, sha256 {DATA_SHA256[:12]}..)")
    return {"file": str(DATA), "sha256": DATA_SHA256}


def snapshot(run: str, n: int, made_by: Path) -> tuple[str, dict[str, str]]:
    """(export folder, its weights' sha256) of the snapshot at step n: the verified export of the checkpoint that attempt made_by
    saved at that step."""
    s, e = CKPT / run / "snapshots" / f"checkpoint-{n}", CKPT / run / "snapshot_exports" / f"checkpoint-{n}"
    link, ev = v.load_json(s / "SNAPSHOT.json", f"snapshot {n}'s origin"), v.load_json(e.with_name(f"{e.name}_verify.json"), f"snapshot {n}'s verification")
    bad = [f"{k} {got}, not {x}" for k, got, x in (("step", link.get("step"), n), ("source", link.get("source"), str(made_by / f"checkpoint-{n}")),
                                                 ("ok", ev.get("ok"), True), ("checkpoint", ev.get("checkpoint"), str(s))) if got != x]
    w = weights_of((ev.get("tensors") or {}).get("sha256") or {})
    if bad or not w:
        raise Refused(f"snapshot {n}: {'; '.join(bad) or 'no weights in its verification'}")
    return str(e), w


def average_check(d: Path, files: dict, parts: list[tuple[str, dict]], ev: dict, start: str) -> None:
    """package.soup's report and the chain's own verification (ev, which recomputed the mean): exactly these five exports, in this
    order, with these weights; these files as the result; the untrained tensors those of the start folder."""
    r = v.load_json(d / "soup_report.json", "the average's report")
    got = [(i.get("export"), i.get("safetensors_sha256")) for i in r.get("ingredients") or []]
    names = [x for x, _ in parts]
    if [x for x, _ in got] != names:
        raise Refused(f"the average was made from {[x for x, _ in got]}, not from the five snapshots in order")
    bad = [x for (x, h), (_, want) in zip(got, parts) if h != want]
    if bad:
        raise Refused(f"the average was made from other weights than the verified ones of {bad}")
    if len({tuple(sorted(h.items())) for _, h in parts}) != len(parts):
        raise Refused("two of the averaged exports hold the same weights")
    if r.get("kind") != "uniform weight average" or r.get("verify_ok") is not True or r.get("soup_safetensors_sha256") != weights_of(files):
        raise Refused(f"{d} is not the verified uniform average that its soup_report.json describes")
    mean, ax = ev.get("mean") or {}, ev.get("against_x") or {}
    if ev.get("ok") is not True or ev.get("problems") != [] or ev.get("export_final") != str(d) or ev.get("snapshots") != names or mean.get("problems") != [] \
            or not mean.get("tensors") or (ev.get("tensors") or {}).get("sha256") != files:
        raise Refused(f"export_verify.json does not say that {d}, as it is now, is the recomputed mean of the five snapshots")
    if ev.get("x") != start or ax.get("problems") != [] or ax.get("trained_params") != TRAINED:
        raise Refused(f"export_verify.json does not compare the average with the start folder {start} (x, against_x)")


def go_check(chain: Path, commit: str, launched: dt.datetime) -> list[str]:
    """The chain's GO file, written by the coordinator after the user's yes: it names the pinned recipe commit, before the launch."""
    f = chain / "GO"
    lines = f.read_text().splitlines() if f.is_file() else []
    if f"RECIPE_COMMIT={commit}" not in lines or not any(re.match(r"APPROVED=.{10,}", x) for x in lines):
        raise Refused(f"{f} does not name the approval and the recipe commit")
    if v.file_time(f) > launched:
        raise Refused(f"{f} was written after the launch at {mg.iso(launched)}")
    return lines


def x3_check(pins: dict, appr: dict, done: dict | None) -> dict:
    """X3's start, training, five snapshots and their average are finished and are the pre-registered ones. done: the run as
    scoring.json holds it: the start folder was compared then, tensor by tensor, and is not read again."""
    ch = k_chosen(K_CHOSEN)
    k, form = ch["k"], ch["form"]
    run, chain = x3_run(k), pin_file(pins, "X3_CHAIN_SCRIPT").parent
    log = LOGS / f"sft_{run}.log"
    for key, f in {"X3_TRAIN_LOG": log, "X3_EXPORT_VERIFY": CKPT / run / "export_verify.json", **{x: chain / n for x, n in CHAIN.items()}}.items():
        if pin_file(pins, key) != f:
            raise Refused(f"{key} must be {f}")
    # the recipe: committed, still there, and the chain's
    commit = pins["X3_RECIPE_COMMIT"]
    line, _, when = recipe(commit, k, form), recipe(MAIN_REF, k, form), on_main(commit, "X3_RECIPE_COMMIT")
    start = done["start"] if done else start_check()
    chain_check(chain, k, form, start)
    # the training: complete, once, X2's command and arguments with the recipe's changes
    f = CKPT / run / "snapshots" / f"checkpoint-{STEPS}" / "trainer_state.json"
    bad = state_problem(v.load_json(f, f"{run} did not finish: the state at its last step"))
    if bad:
        raise Refused(f"{run}: {bad}")
    if v.file_time(f) > TRAINED_BY:
        raise Refused(f"{run}: the last step was saved at {mg.iso(v.file_time(f))}, after {mg.iso(TRAINED_BY)}: X3 is dropped")
    older = sorted(LOGS.glob(f"sft_{run}.before_*.log"))                  # the chain moves a crashed attempt's log there
    cmds = commands(log)
    if len(cmds) != 1 or len(older) >= MAX_ATTEMPTS:
        raise Refused(f"{run}: {len(cmds)} commands in its log and {len(older)} earlier logs: one training and at most {MAX_ATTEMPTS - 1} resumes are allowed")
    for c in [*cmds, *(c for g in older for c in commands(g))]:
        bad = command_problems(c, k)
        if bad:
            raise Refused(f"{run}'s command is not the recipe: {'; '.join(bad.values())}")
    data = data_check()
    dirs, made = attempts(run, k)
    launched = dirs[0][0]
    if launched > START_BY + START_GRACE:
        raise Refused(f"launched at {mg.iso(launched)}, after {mg.iso(START_BY)}: X3 is dropped")
    other_trainings(run)
    not_scored()
    # the order in time
    for t, what in ((appr["committed_at"], "the approval was committed"), (when, "the recipe was committed"),
                    *((v.file_time(x), f"{x} was written") for x in (K_CHOSEN, *(chain / n for n in CHAIN.values())))):
        if t > launched:
            raise Refused(f"{what} at {mg.iso(t)}, after the launch at {mg.iso(launched)}")
    go = go_check(chain, commit, launched)
    # the average: verified, of the five snapshots, X2's untrimmed shape at this K, unchanged since it was pinned
    d, ev = CKPT / run / "export", pin_file(pins, "X3_EXPORT_VERIFY")
    if not (d / "config.json").is_file():
        raise Refused(f"{run}: no verified average ({d}): the run is not finished")
    parts = [snapshot(run, n, made[n]) for n in SNAPSHOTS]
    with shape(k):
        c = mg.census(d)
        bad = mg.ms1_census_problems(c)
    if bad:
        raise Refused(f"wrong export {d}: " + "; ".join(bad))
    files = file_hashes(d)
    if digest_of(files) != pins["X3_EXPORT_DIGEST"]:
        raise Refused(f"wrong export {d}: its digest is {digest_of(files)[:12]}.., pinned {pins['X3_EXPORT_DIGEST'][:12]}..")
    average_check(d, files, parts, v.load_json(ev, "the average's verification"), start["dir"])
    return {"run": run, "k": k, "form": form, "k_chosen": ch, "start": start, "steps": STEPS, "launched_at": launched,
            "by_the_first_deadline": launched <= START_FIRST + START_GRACE, "attempts": [x.name for _, x in dirs],
            "snapshot_from": {n: x.name for n, x in made.items()}, "recipe": line, "recipe_commit": commit, "data": data, "chain": str(chain), "go": go,
            "averaged": dict(parts), "export_time": v.file_time(ev), "export_digest": digest_of(files), "safetensors": weights_of(files),
            "census": {x: c[x] for x in ("total", "active", "num_experts", "top_k")}}


def x3_dropped(t: dt.datetime) -> str | None:
    """Why a rule drops X3 at time t (reading 2), or None."""
    dirs = attempt_dirs(x3_run(K))
    if t > START_BY + START_GRACE and (not dirs or dirs[0][0] > START_BY + START_GRACE):
        return f"not launched by {mg.iso(START_BY)}"
    f = CKPT / x3_run(K) / "snapshots" / f"checkpoint-{STEPS}" / "trainer_state.json"
    if t > TRAINED_BY and not (f.is_file() and v.file_time(f) <= TRAINED_BY and json.loads(f.read_text()).get("global_step") == STEPS):
        return f"not all {STEPS} steps by {mg.iso(TRAINED_BY)}"
    return None


# --- the two sides -------------------------------------------------------------------------------------------------------
def x2_record() -> dict:
    """The pinned gate's own record of X2 (its inputs, judge pairs and counts; no dev number)."""
    rec = v.load_json(FIXED_FILES["X2_GATE_RECORD"], "X2's gate record")
    if rec.get("X") != X2 or rec.get("status") != "LOOK_AUTHORIZED":
        raise Refused(f"X2's gate record is of {rec.get('X')}, {rec.get('status')}")
    return rec


def all_pairs() -> list[tuple[Path, Path]]:
    """Exactly the judge pairs X2's record lists, in its order, then the candidates'."""
    return [(Path(f["requests"]), Path(f["verdicts"])) for f in x2_record()["verdict_files"]] + mg.moe_pairs()


mg.all_pairs = all_pairs


class Sides(mg.Sides):
    """The MoE gate's memoized sides: X2 from eval_x2, the candidate from eval_x3, one judge cache for both."""

    def __init__(self, pins: dict, run: str):
        self.pins, self.run = pins, run
        self.moe = {X2, run}
        self.G = v.Cache(all_pairs())
        self.m: dict = {}

    def root(self, run: str) -> Path:
        return ROOT if run == self.run else X2_ROOT

    def pass2_cut(self, run: str, side: dict) -> dict:
        """How many Pass-2 replies of a side were cut off, and how many of those did not parse."""
        M = v.mods()
        gt = {r["id"]: list(r["metadata_gt"]) for r in v.items(side["set"])[1]}
        ok = cut = lost = 0
        for p in v.jsonl(v.pred_paths(self.root(run), run, side["set"])[1]):
            if p["id"] in gt:                                 # as v95_gate.score_pass2
                good = M["parse_pass2"](p["raw"], gt[p["id"]], bool(p.get("opened_think"))).status == "ok"
                ok, cut, lost = ok + good, cut + bool(p.get("truncated")), lost + (bool(p.get("truncated")) and not good)
        if ok != side["ok2"]:
            raise Refused(f"{run} {side['set']}: two counts of the parsed Pass-2 replies differ")
        return {"cut": cut, "cut_unparsed": lost}

    def m1_parsed(self, m1: dict) -> int:
        M = v.mods()
        ids = {r["id"] for r in m1["rows"]}
        return sum(M["parse_pass1"](p["raw"], M["key"], bool(p.get("opened_think"))).status == "ok" for p in v.jsonl(Path(m1["file"])) if p["id"] in ids)


def x2_side_check(rec: dict, S: Sides, sides: list[dict], m1: dict) -> None:
    """X2's side is what its record holds: predictions, judge pairs, parse and cut-off counts (reading 5)."""
    if S.G.files[:len(rec["verdict_files"])] != rec["verdict_files"]:
        raise Refused("a judge pair of X2's record changed")
    for s in sides:
        if s["files"] != rec["inputs"].get(f"{X2} {s['set']}"):
            raise Refused(f"X2's predictions on {s['set']} are not those of its record")
    if m1["sha256"] != rec["m1_files"][X2]["sha256"]:
        raise Refused("X2's M1 predictions are not those of its record")
    b, want = v.b5(sides[0], sides, (m1,)), rec["bars"]["FORMAT"]
    if any(b[k] != want[k] for k in ("parse", "truncated", "grader_directed_outputs", "grader_compliance_s7")):
        raise Refused("X2's parse, cut-off or grader-string counts are not those of its record")
    null = {f"{X2} {s['set']}": len(s["judged_null"]) for s in sides if s["judged_null"]}
    if S.G.conflicts != rec["cache_conflicts"] or null != {k: n for k, n in rec["judged_null_scored_0"].items() if n and k.startswith(f"{X2} ")}:
        raise Refused(f"the judge pairs hold {S.G.conflicts} conflicting verdicts (X2's record {rec['cache_conflicts']}), or other "
                      "unparsable ones than X2's record: a new pair touches X2's side")


def proxy_keys(ids1: list[str]) -> tuple[list, dict[str, list]]:
    """(the proxy keys of bar 3, {left-out dataset: its keys})."""
    ds = {r["id"]: r["dataset_id"] for r in v.items("unseen_v92")[0]}
    out = {c: [(i, 0) for i in ids1 if ds[i] == c] for c in CHANCE}
    keep = [(i, 0) for i in ids1 if ds[i] not in CHANCE]
    if len(ids1) != N_PROXY or len(keep) != N_PROXY7 or not all(out.values()):
        raise Refused(f"the proxy has {len(ids1)} items and {len(keep)} without {' and '.join(CHANCE)}, not {N_PROXY} and {N_PROXY7}")
    return keep, out


# --- the bars ------------------------------------------------------------------------------------------------------------
def bar_msv_id(m: dict, r: dict, keep: dict) -> dict:
    c = v.msv_vs(m, [r], keep)
    return {**c, "bar": "MSV-ID Pass 1 and Pass 2 each at least X2 - 1.0 (paired)",
            "passed": c["pass1"]["diff"] >= BAR_MSV_ID and c["pass2"]["diff"] >= BAR_MSV_ID}


def bar_u_base(b1: dict) -> dict:
    d = Fraction(4, 5) * b1["pass1"]["diff"] + Fraction(1, 5) * b1["pass2"]["diff"]
    return {"base_diff": d, "base_diff_points": float(d * 100), "bar": "U loses at most 0.73 base points on MSV-ID", "passed": d >= BAR_U_BASE}


def bar_msv_new(n: dict, r: dict) -> dict:
    c = v.b2(n, r)["cell"]
    return {"cell": c, "bar": "MSV-new Pass 1 at least X2 - 2.0", "passed": c["diff"] >= BAR_MSV_NEW}


def bar_proxy(p: dict, r: dict, keys: list, out: dict[str, list]) -> dict:
    v.same_keys(p, r, "proxy candidate / X2")

    def cell(ks):
        return v.diff_cell(p, [r], ks, random.Random(mg.SEEDS["x3"]), "Random(2) (as X2's gate)")
    c = cell(keys)
    return {"cell": c, "bar": "proxy without the two chance-level datasets at least X2 - 1.0 (point estimate)", "passed": c["diff"] >= BAR_PROXY,
            "reported_only": {"full_proxy": cell(sorted([*keys, *(k for ks in out.values() for k in ks)])), **{d: cell(ks) for d, ks in out.items()}}}


def bar_counting(c1: dict, r: dict) -> dict:
    v.same_keys(c1, r, "M1 candidate / X2")
    c = v.diff_cell(c1, [r], sorted(c1), random.Random(mg.SEEDS["x4"]), "Random(4) (as X2's gate)")
    return {"cell": c, "bar": "counting slice M1 at least X2 - 3.0", "passed": c["diff"] >= BAR_COUNTING}


def bar_format(sides: list[dict], m1: dict, cuts: dict[str, dict], m1_ok: int) -> dict:
    """sides: MSV-ID first, then MSV-new and proxy; cuts: pass2_cut per set; m1_ok: parsed replies on M1 (reading 6)."""
    m, every = sides[0], [*sides, m1]
    p1 = {"msv_id": [m["ok1"], m["n1"]], "all_sets": [sum(s["ok1"] for s in sides) + m1_ok, sum(s["n1"] for s in sides) + len(m1["c"])]}
    whole = {s["set"]: [s["ok2"] - cuts[s["set"]]["cut"] + cuts[s["set"]]["cut_unparsed"], s["n2"] - cuts[s["set"]]["cut"]] for s in sides}
    p2 = {"msv_id": whole[m["set"]], "all_sets": [sum(w[i] for w in whole.values()) for i in (0, 1)]}
    n = p1["all_sets"][1] + sum(s["n2"] for s in sides)
    if n != N_REPLIES:
        raise Refused(f"{n} replies on our own sets, not {N_REPLIES}")
    cut = {s["set"]: s["truncated"] for s in every}
    text = {s["set"]: s["grader_guard"] + s["grader_compliance"] for s in every}
    ok = {"pass1": all(1000 * a >= 997 * b for a, b in p1.values()), "pass2": all(a == b for a, b in p2.values()),
          "cut_off": sum(cut.values()) <= MAX_CUT, "grader_text": sum(text.values()) == 0}
    return {"pass1_parsed": p1, "pass2_not_cut_off_parsed": p2, "pass2_cut_off": cuts, "cut_off": {"per_set": cut, "total": sum(cut.values()), "max": MAX_CUT},
            "grader_directed": {"per_set": text, "total": sum(text.values())}, "replies": n, "parts": ok, "passed": all(ok.values()),
            "bar": f"Pass 1 parsed >= 0.997, Pass 2 all that were not cut off, no grader-directed text, at most {MAX_CUT} cut-off replies of {N_REPLIES:,}"}


def bar_dev(N: dict, R: dict, P: int, PR: int) -> dict:
    """N, R: v95_gate.dev_numbers of the candidate and X2; P, PR: their active parameters."""
    m, mr = mg.mult(P), mg.mult(PR)
    with localcontext() as ctx:
        ctx.prec = 60
        s, sr = mg.dec60(N["base"]) * m, mg.dec60(R["base"]) * mr
        n, nr = mg.dec60(N["base_nc"]) * m, mg.dec60(R["base_nc"]) * mr
        d = n - nr
        b_ok = d + S_NC_MARGIN >= 0
    a = {"S": s, "S_X2": sr, "diff": s - sr, "passed": mg.s_ge(N["base"], P, R["base"], PR)}
    b = {"S_nc": n, "S_nc_X2": nr, "diff": d, "passed": b_ok}
    c = {"malformed": N["malformed"], "X2": R["malformed"], "max": MAX_MALFORMED, "passed": N["malformed"] <= MAX_MALFORMED}
    return {"P": P, "P_X2": PR, "a": a, "b": b, "c": c, "passed": a["passed"] and b["passed"] and c["passed"],
            "bar": "(a) S at least X2's S; (b) S without counting items at least X2's - 0.0157; (c) at most 5 malformed Pass-1 replies"}


def ext7_report(S: Sides, run: str) -> dict:
    """The held-out items of the seven new datasets, reported only: an error is recorded and decides nothing."""
    try:
        a = v.side_from_preds(ROOT, run, EXT7, S.G)
        r = v.side_from_preds(ROOT, X2, EXT7, S.G) if v.pred_paths(ROOT, X2, EXT7)[0].is_file() else None
        ds: dict[str, list] = {}
        for row in v.items(EXT7)[0]:
            ds.setdefault(row["dataset_id"], []).append((row["id"], 0))
        keys = sorted(a["p1"])
        out = {"n": [a["n1"], a["n2"]], "pass1": Fraction(sum(a["p1"].values()), a["n1"]), "pass2": sum(a["p2"].values(), Fraction(0)) / a["n2"],
               "parsed": [a["ok1"], a["ok2"]], "cut_off": a["truncated"], "files": a["files"],
               "per_dataset": {d: {"n": len(ks), "candidate": Fraction(sum(a["p1"][k] for k in ks), len(ks)),
                                   "X2": Fraction(sum(r["p1"][k] for k in ks), len(ks)) if r else None} for d, ks in sorted(ds.items())}}
        if r:
            out.update(X2_files=r["files"], pass1_minus_X2=v.diff_cell(a["p1"], [r["p1"]], keys, random.Random(mg.SEEDS["x3"]), "Random(2)"))
        return out
    except Exception as e:  # noqa: BLE001 -- reported only
        return {"error": f"{type(e).__name__}: {e}"}


# --- the one look, shared (reading 1) --------------------------------------------------------------------------------------
def look_lines() -> list[tuple[dt.datetime, str]]:
    """Every line of our scoring job in logs/dev_access.log, whichever the candidate."""
    out = []
    if v.DEV_ACCESS_LOG.is_file():
        with open(v.DEV_ACCESS_LOG, errors="replace") as f:
            for line in f:
                c = line.rstrip("\n").split("\t")
                if len(c) == 3 and c[1] == JOB_CALLER:
                    out.append((mg.parse_time(c[0]), c[2]))
    return out


def dev_traces() -> list[str]:
    return [x for r in all_runs() for x in v.dev_traces(r)] + [x for _, x in look_lines()]


def no_dev_trace() -> None:
    seen = dev_traces()
    if seen:
        raise Refused(f"a dev access of X3 or U exists ({seen[:3]}): there is one look for both and never a second; stop and ask")


def x3_closed(recs: dict) -> None:
    """X3 is out without a look, so that U may be decided; else Refused with the reason."""
    pre, fin = recs["X3"].get("prelook"), recs["X3"].get("final")
    if not pre:
        raise Refused("X3 is not decided yet: U can take the look only if X3 misses a bar before the look or is not finished in time")
    st = (fin or pre).get("status")
    if fin and (fin.get("look_taken") is not False or st != "ABANDONED"):
        raise Refused(f"X3 took the one dev look ({st}): U gets no look")
    if st == "LOOK_AUTHORIZED":
        raise Refused("the one dev look is authorized for X3: U cannot take it")
    if st not in ("NOT_PASSED", "DROPPED", "ABANDONED"):
        raise Refused(f"X3's record says {st}: stop and ask")
    no_dev_trace()


def accesses_in_look(run: str, start: dt.datetime, end: dt.datetime) -> None:
    """Every line of logs/dev_access.log that names a candidate belongs to the one look of run."""
    rx = re.compile(rf"(?<![A-Za-z0-9_])({'|'.join(map(re.escape, all_runs()))})(?![A-Za-z0-9_])")
    with open(v.DEV_ACCESS_LOG, errors="replace") as f:
        for line in f:
            names = set(rx.findall(line))
            if not names:
                continue
            c = line.rstrip("\n").split("\t")
            try:
                ok = names == {run} and len(c) == 3 and c[1] in (JOB_CALLER, DEV_SCORER) and start <= mg.parse_time(c[0]) <= end
            except ValueError:
                ok = False
            if not ok:
                raise Refused(f"logs/dev_access.log names {sorted(names)} outside the one look ({c[0][:25]}, {c[1][:60] if len(c) > 1 else '?'}): "
                              "another dev access; stop and ask")


# --- the decision --------------------------------------------------------------------------------------------------------
def still_allowed() -> None:
    if mg.designation(VARIANT, mg.rule_status()["answers"]) != "CANDIDATE":
        raise Refused("the organizers' written answers no longer allow this model: stop and ask")


def exported_in_time(cand: str) -> bool:
    d = CKPT / (U_RUN if cand == "U" else x3_run(K))
    f = d / ("export/config.json" if cand == "U" else "export_verify.json")      # X3: when the average was verified; x3_check reads the content
    return (d / "export" / "config.json").is_file() and f.is_file() and v.file_time(f) <= EXPORT_BY


def own_bars(cand: str, S: Sides, name: str, xr: dict, moe_pins: dict) -> tuple[dict, dict]:
    """(bars 1 to 5 of the candidate against X2, what else the record needs). Reads own-set predictions and verdicts only."""
    m, r, p, rp, n, rn, c, rc = S.msv(name), S.msv(X2), S.proxy(name), S.proxy(X2), S.new(name), S.new(X2), S.m1(name), S.m1(X2)
    x2_side_check(xr, S, [r, *rn["sides"], rp], rc)
    keep = v.msv_keep(r)
    ids1, _, rows = v.proxy_ids([v.fixed_file_pins()["V94_FREEZE_MANIFEST"]], moe_pins)
    if v.to_json(rows) != xr["proxy_rows"]:
        raise Refused("the proxy rows are not those of X2's record")
    keys, out = proxy_keys(ids1)
    sides = [m, *n["sides"], p]
    b1 = bar_msv_id(m, r, keep)
    bars = {"MSV_ID": b1, **({"U_BASE": bar_u_base(b1)} if cand == "U" else {}), "MSV_NEW": bar_msv_new(n["p1"], rn["p1"]),
            "PROXY": bar_proxy(p["p1"], rp["p1"], keys, out), "COUNTING": bar_counting(c["c"], rc["c"]),
            "FORMAT": bar_format(sides, c, {s["set"]: S.pass2_cut(name, s) for s in sides}, S.m1_parsed(c))}
    every = [*sides, r, *rn["sides"], rp]
    return bars, {"proxy_rows": rows, "inputs": {f"{s['run']} {s['set']}": s["files"] for s in every},
                  "m1_files": {s["run"]: {"file": s["file"], "sha256": s["sha256"]} for s in (c, rc)},
                  "judged_null_scored_0": {f"{s['run']} {s['set']}": len(s["judged_null"]) for s in every}, "msv_id_ruling3": keep["excluded"],
                  "slices_reported": v.m3_report(m, r, keep, p, rp, [(i, 0) for i in ids1], n, rn), "new_datasets_reported": ext7_report(S, name),
                  "verdict_files": S.G.files, "cache_conflicts": S.G.conflicts}


def prelook(cand: str, recs: dict) -> dict:
    t = now()
    rec: dict = {"candidate": cand, "phase": "prelook", "written_at": t, "reference": X2, "plan": {"k4_latest": LOOK_BY}}
    pins = pins_or_refuse("now", cand, recs)
    approval(pins["APPROVAL_COMMIT"], NEED_ITEMS["U"])                     # enough to record that a candidate is out; the rest is in require
    if cand == "U":
        x3_closed(recs)
    else:
        no_dev_trace()
        why = x3_dropped(t)
        if why:
            return {**rec, "pins": pins, "status": "DROPPED", "why": f"{why}: X3 is dropped; X2 stays, and U may take the look"}
    if t > LOOK_BY or (t > EXPORT_BY and not exported_in_time(cand)):
        return {**rec, "pins": pins, "status": "ABANDONED", "why": (
            f"no dev look by {mg.iso(LOOK_BY)}" if t > LOOK_BY else f"no verified export by {mg.iso(EXPORT_BY)}") + f": {cand} is dropped, X2 stays"}
    pins, moe_pins, run = require("decide", cand, recs)
    if "scoring" not in recs[cand]:
        raise Refused(f"no scoring.json: the scoring job (x3_gate.py --cand {cand} begin) never started")
    name = run["run"]
    if run["export_time"] > EXPORT_BY:
        raise Refused(f"the export's time {mg.iso(run['export_time'])} is after {mg.iso(EXPORT_BY)}")
    still_allowed()                                                       # what could refuse without a dev number of the candidate
    x2_dev_numbers()                                                      # refuses here, not after the one look
    xr = x2_record()
    S = Sides(moe_pins, name)
    bars, more = own_bars(cand, S, name, xr, moe_pins)
    for f in [f for k, fs in more["inputs"].items() if k.startswith(f"{name} ") for f in fs] + [more["m1_files"][name]["file"]]:
        if v.file_time(Path(f)) < run["export_time"]:
            raise Refused(f"{f} is older than the export: not made with these weights")
    pf, pkg = ROOT / name / "package.txt", pins[f"{cand}_PACKAGE_DIR"]
    if not pf.is_file() or pf.read_text().strip() != str(Path(pkg).resolve()):
        raise Refused(f"{pf} does not name the pinned package (score_x3.sh dryrun writes it)")
    with shape(run["k"]):
        bars["DRY_RUNS"] = mg.x7(VARIANT, name, Path(pf.read_text().strip()))
    census = bars["DRY_RUNS"]["package"]["census"]
    if (census["total"], census["active"]) != (SHAPE8[1]["total"], active(run["k"])):
        raise Refused(f"the package has {census['total']:,} / {census['active']:,} parameters, not those of K = {run['k']}")
    failed = [k for k, b in bars.items() if not b["passed"]]
    after = " and U may take the look" if cand == "X3" else ""
    return {**rec, "X": name, "pins": pins, "run": run, "bars": bars, "P": {"active": census["active"], "total": census["total"]}, **more,
            "status": "NOT_PASSED" if failed else "LOOK_AUTHORIZED",
            "why": f"failed before the dev look: {', '.join(failed)}; X2 stays the candidate{after}" if failed else
                   f"every bar before the look passed: the one dev look, of {name}, is authorized, until {mg.iso(LOOK_BY)}"}


def authorized(cand: str, recs: dict) -> dict:
    pre = recs[cand].get("prelook")
    if not pre or pre.get("status") != "LOOK_AUTHORIZED":
        raise Refused(f"no authorized look of {cand} (prelook: {pre.get('status') if pre else 'none'})")
    return pre


def x2_dev_numbers() -> tuple[dict, dict, int]:
    """(its side, numbers, active parameters) of X2's dev aggregate as its final record pins it, reproducing the record's S, count and
    parameters (reading 8). Prints and records nothing."""
    rec = v.load_json(FIXED_FILES["X2_FINAL_RECORD"], "X2's final record")
    d, b = (rec.get("dev") or {}).get(X2) or {}, (rec.get("bars") or {}).get("DEV") or {}
    if rec.get("status") != "PASSED" or rec.get("X") != X2 or not d or not b:
        raise Refused("X2's final record is not a PASSED record of X2")
    f = Path(d["file"])
    if not f.is_file() or v.sha256_file(f) != d["sha256"]:
        raise Refused(f"{f} is not the aggregate X2's final record pins")
    n, P = v.dev_numbers(f), int(b["P_X2"])
    if abs(float(mg.dec60(n["base"]) * mg.mult(P)) - b["a"]["S_X2"]) > 1e-9 or n["malformed"] != b["c"]["X2"] or P != P_X2:
        raise Refused("X2's aggregate does not reproduce the S, the malformed count or the parameters of its final record")
    return v.og_call("dev_side", X2, f, v.og().FACT_JUDGE_VERSION), n, P


def final(cand: str, recs: dict) -> dict:
    pre, t0 = authorized(cand, recs), now()
    name, seen = pre["X"], bool(dev_traces())
    base = {"candidate": cand, "phase": "final", "written_at": t0, "X": name, "reference": X2, "prelook_sha256": pre["_sha256"], "pins": pre["pins"],
            "look_taken": seen}
    late = {"status": "ABANDONED", "why": f"not decided by {mg.iso(UPLOAD_BY)}: {cand} is dropped, X2 stays"}
    if not seen and t0 > LOOK_BY:                                      # nothing was read
        return {**base, "status": "ABANDONED", "why": f"no dev look by {mg.iso(LOOK_BY)}: {cand} is dropped, X2 stays"}
    if t0 > UPLOAD_BY:
        return {**base, **late}                                       # no dev number is read
    require("decide", cand, recs)
    still_allowed()
    agg = v.DEV_SCORES / f"{name}{v.DEV_TAG}.json"
    if not agg.is_file():
        raise Refused(f"no dev aggregate {agg} (score_x3.sh decide takes the look)")
    lines = look_lines()
    s = [x for x in lines if x[1].startswith(f"MOE-DEV-LOOK-START cand={cand} ")]
    e = [x for x in lines if x[1].startswith(f"MOE-DEV-LOOK-END cand={cand} ")]
    if len(s) != 1 or len(e) != 1 or len(lines) != 2:
        raise Refused(f"logs/dev_access.log holds {len(lines)} lines of the scoring job, {len(s)} START and {len(e)} END of {cand}, not one START and one "
                      "END in all: stop and ask")
    (ts, start), (te, end), minute = s[0], e[0], dt.timedelta(seconds=60)
    if f" run={name} prelook_sha256={pre['_sha256']}" not in start or f" run={name} rc=0 aggregate_sha256={v.sha256_file(agg)}" not in end:
        raise Refused(f"the look's lines do not name {name}, this authorization, rc=0 and this aggregate")
    if not (mg.parse_time(pre["written_at"]) <= ts <= te and ts - minute <= v.file_time(agg) <= te + minute and ts <= LOOK_BY):
        raise Refused("the aggregate was not written during the logged look after the authorization")
    accesses_in_look(name, ts, te)
    ref_side, nr, PR = x2_dev_numbers()
    dev = {name: v.og_call("dev_side", name, agg, v.og().FACT_JUDGE_VERSION), X2: ref_side}
    v.og_call("same_dev_basis", dev[name], dev[X2])
    code = v.og_call("dev_code_check", {f"{cand} vs X2": [name, X2]}, dev)
    n = v.dev_numbers(agg)
    bar = bar_dev(n, nr, int(pre["P"]["active"]), PR)
    out = {**base, "written_at": now(), "dev": {name: n, X2: nr}, "dev_look": {"start": s[0], "end": e[0]}, "dev_code": code, "bars": {"DEV": bar},
           "status": "PASSED" if bar["passed"] else "NOT_PASSED",
           "why": f"every bar passed: {cand} replaces X2 as the Track-3 candidate if it is uploaded by {mg.iso(UPLOAD_BY)}"
                  if bar["passed"] else "failed at the dev look; X2 stays the candidate and nothing else gets a look"}
    return {**out, **late} if out["written_at"] > UPLOAD_BY else out


# --- records and commands -------------------------------------------------------------------------------------------------
write_once = x2.write_once


def render(rec: dict, rules: str) -> str:
    L = [f"{rec['candidate']} GATE {rec['phase']}: {rec['status']} ({rec['why']})", f"at {rec['written_at']}; {rec['candidate']} = {rec.get('X')}; reference {X2}"]

    def show(cells):
        return [f"{n} {c['diff_points']:+.2f} (95% {c['ci95_points'][0]:+.2f}..{c['ci95_points'][1]:+.2f}, n {c['n']})" for n, c in cells.items()
                if isinstance(c, dict) and "diff_points" in c]
    for k, b in (rec.get("bars") or {}).items():
        cells = show(b)
        if k == "PROXY":
            cells += [f"reported only: {x}" for x in show(b["reported_only"])]
        if k == "U_BASE":
            cells = [f"base {b['base_diff_points']:+.3f} points"]
        if k == "FORMAT":
            cells = [f"Pass 1 {b['pass1_parsed']}", f"Pass 2 not cut off {b['pass2_not_cut_off_parsed']}", f"cut off {b['cut_off']['total']} of {b['replies']}",
                     f"grader-directed {b['grader_directed']['total']}"]
        if k == "DRY_RUNS":
            cells = [f"{u}: {r.get('s_per_q_batched')} s per question, peak {r.get('peak_gib')} GiB" for u, r in b["dry_runs"].items()]
        if k == "DEV":
            cells = [f"S {b['a']['S']:.4f} against {b['a']['S_X2']:.4f}", f"without counting {b['b']['diff']:+.4f}", f"malformed {b['c']['malformed']} (at most {b['c']['max']})",
                     f"active {b['P']:,} against {b['P_X2']:,}"]
        L.append(f"{k}: {'PASS' if b['passed'] else 'FAIL'} [{b['bar']}] " + "; ".join(cells))
    x7 = rec.get("new_datasets_reported")
    if x7:
        L.append("NEW DATASETS (reported only): " + (x7.get("error") or "; ".join(
            [f"Pass 1 {x7['pass1']:.4f}, Pass 2 {x7['pass2']:.4f}", *show(x7), *(f"{d} {c['candidate']:.3f}" + (f" against {c['X2']:.3f}" if c["X2"] is not None else "")
                                                                               for d, c in x7["per_dataset"].items())])))
    return "\n".join([*L, "", f"RULES ({RULES_DOC} at {RULES_COMMIT}, verbatim)", rules, f"APPROVAL: {json.dumps(rec['approval'])}", f"RECIPE: {rec['recipe']}", "",
                      READING]) + "\n"


def record_out(rec: dict) -> int:
    cand, rules, pins = rec["candidate"], rules_text(RULES_COMMIT), rec["pins"]
    rec["gate"] = {"file": str(REPO / GATE_REL), "sha256": v.sha256_file(Path(__file__).resolve()), "x2_gate_sha256": X2_SHA256, "moe_gate_sha256": x2.MOE_SHA256}
    rec["rules"] = {"doc": RULES_DOC, "commit": RULES_COMMIT, "sha256": v.sha256_text(rules), "text": rules}
    rec["approval"] = approval(pins["APPROVAL_COMMIT"], NEED_ITEMS["U"])
    rec["recipe"] = (rec.get("run") or {}).get("recipe") or (U_WHAT if cand == "U" else None)
    rec["reading"] = READING
    out = mg.to_json(rec)
    txt = rec_dir(cand) / f"{rec['phase']}.txt"
    txt.unlink(missing_ok=True)                  # left by a crash before the .json, which is the decision
    write_once(txt, render(out, rules))
    write_once(rec_dir(cand) / f"{rec['phase']}.json", json.dumps(out, indent=1) + "\n")
    print(f"{cand} GATE {rec['phase']}: {rec['status']}")
    for k, b in (rec.get("bars") or {}).items():
        print(f"  {k}: {'PASS' if b['passed'] else 'FAIL'}")
    print(f"  record: {rec_dir(cand) / (rec['phase'] + '.json')}")
    return 0 if rec["status"] in ("LOOK_AUTHORIZED", "PASSED") else 10


def cmd_decide(a) -> int:
    with mg.GateLock():
        recs = records()
        if a.phase in recs[a.cand] or "final" in recs[a.cand]:
            raise Refused(f"{a.cand}'s {a.phase} is recorded already ({rec_dir(a.cand)}): it is decided once")
        return record_out((prelook if a.phase == "prelook" else final)(a.cand, recs))


def cmd_begin(a) -> int:
    with mg.GateLock():
        recs = records()
        pins, _, run = require("score", a.cand, recs)
        if "scoring" in recs[a.cand]:
            print(f"{a.cand} scoring: begun already, with these pins")
            return 0
        if run["export_time"] > EXPORT_BY or now() > LOOK_BY:
            raise Refused("past the cutoff: no scoring; run decide --phase prelook, which records ABANDONED")
        write_once(rec_dir(a.cand) / "scoring.json", json.dumps(mg.to_json({"written_at": now(), "pins": pins, "run": run}), indent=1) + "\n")
        print(f"{a.cand} scoring: {run['run']} may be scored ({rec_dir(a.cand) / 'scoring.json'})")
        return 0


def cmd_verify(a) -> int:
    recs = records()
    authorized(a.cand, recs)
    if "final" in recs[a.cand]:
        raise Refused(f"{a.cand} is decided already")
    if a.cand == "U":
        x3_closed(recs)
    no_dev_trace()
    require("decide", a.cand, recs)
    print(f"{a.cand}: the authorization stands")
    return 0


def cmd_check_pins(a) -> int:
    pins, _, run = require(a.for_, a.cand, records())
    left = [k for k, x in pins.items() if x == TO_FILL]
    print(f"{a.cand} PINS OK for {a.for_}" + (f"; {run['run']}, export digest {run['export_digest'][:12]}.." if run else "") +
          (f"; still TO_FILL: {', '.join(left)}" if left else ""))
    return 0


def cmd_print_pins(a) -> int:
    pins, _ = v.parse_pins(PINS_FILE.read_text()) if PINS_FILE.is_file() else ({}, [])
    known = {**fixed_values(), "RULES_TEXT_SHA256": v.sha256_text(rules_text(RULES_COMMIT)), "GATE_SHA256": v.sha256_file(REPO / GATE_REL),
             "SCORE_JOB_SHA256": v.sha256_file(REPO / JOB_REL), **{k: f"{v.sha256_file(f)}  {f}" for k, f in FIXED_FILES.items()}}
    for k in SPECS:
        print(f"{k}={known.get(k, pins.get(k, TO_FILL))}")
    return 0


def cmd_plan(a) -> int:
    """score_moe.sh's mode_dryrun asks this for the run whose package it may load."""
    recs = records()[a.cand]
    ok = "scoring" in recs and "prelook" not in recs
    print(json.dumps({"ingredients_final": ok, "why": "" if ok else f"{a.cand}'s scoring has not begun, or its prelook is recorded",
                      VARIANT: {"exists": ok, "candidate": recs["scoring"]["run"]["run"] if ok else None}}))
    return 0


def cmd_status(a) -> int:
    recs = records()
    for c in CANDS:
        for n in ("scoring", "prelook", "final"):
            r = recs[c].get(n)
            print(f"{c} {n}: " + (f"{r.get('status', 'begun')} at {r['written_at']}" if r else "none"))
    print(f"lines of the scoring job in logs/dev_access.log: {len(look_lines())}")
    return 0


def cmd_approval_line(a) -> int:
    print("- X3-GATE: " + json.dumps({"approved": list(ITEMS), "at": "<ISO time with zone, e.g. 2026-12-23T11:38:10+01:00>", "words": "<the user's own words>"}))
    print("# format only: list only what the user approved; X3 needs X3-1 to X3-4, U needs X3-1, X3-2 and X3-4", file=sys.stderr)
    return 0


def cmd_recipe_line(a) -> int:
    print(recipe_line(K, FORM))
    return 0


def cmd_prelaunch(a) -> int:
    d, ch, t = a.dir.resolve(), k_chosen(K_CHOSEN), now()
    k, form = ch["k"], ch["form"]
    if t > START_BY:
        raise Refused(f"it is after {mg.iso(START_BY)}: X3 is dropped")
    line = approval_line(MAIN_REF)
    miss = [x for x in NEED_ITEMS["X3"] if x not in line["approved"]]
    if miss:
        raise Refused(f"the user's approval does not cover {', '.join(miss)}, which X3 needs")
    recipe(MAIN_REF, k, form)
    if rules_text(MAIN_REF) != rules_text(RULES_COMMIT):
        raise Refused(f"the rules in {RULES_DOC} changed on {MAIN_REF} since {RULES_COMMIT[:12]}: stop and ask")
    run = x3_run(k)
    if (CKPT / run).exists() or list(LOGS.glob(f"sft_{run}.*")):
        raise Refused(f"{run} has a checkpoint folder or a training log already")
    other_trainings(run)
    not_scored()
    go = (d / "GO").read_text() if (d / "GO").is_file() else ""
    at = re.search(r"(?m)^RECIPE_COMMIT=([0-9a-f]{40})$", go)
    if go and not at:
        raise Refused(f"{d}/GO names no recipe commit")
    if at:
        on_main(at.group(1), "GO's RECIPE_COMMIT")
        recipe(at.group(1), k, form)
        approval_line(at.group(1))
    data_check()
    chain_check(d, k, form, start_check())
    print(f"X3 prelaunch: OK (K = {k}, form {form})" + ("" if at else "; GO is not written yet: not checked") + ("" if t <= START_FIRST else f"; after {mg.iso(START_FIRST)}: Thursday's start"))
    return 0


SMOKE_FREE = {"--model", "--dataset", "--max_steps", "--save_steps", "--nproc_per_node", "--deepspeed", "--lr_scheduler_kwargs", "--output_dir",
              "model", "model_dir", "dataset", "max_steps", "save_steps", "global_world_size", "local_world_size", "deepspeed", "lr_scheduler_kwargs"}


def cmd_check_command(a) -> int:
    """A smoke test's log (its command) or args.json: every other setting must be the recipe's."""
    if a.log.suffix == ".json":
        bad = args_diff(v.load_json(a.log, "the training's arguments"), K)
    else:
        c = commands(a.log)
        if not c:
            raise Refused(f"{a.log} holds no 'run sh:' line")
        bad = command_problems(c[0], K)
    free = {x: bad.pop(x) for x in sorted(SMOKE_FREE & set(bad))}
    for x in free.values():
        print(f"  allowed in a smoke test only: {x}")
    if bad:
        raise Refused("not the recipe's settings: " + "; ".join(bad.values()))
    print("X3 command: as the recipe" + (", apart from these" if free else ""))
    return 0


def cmd_digest(a) -> int:
    print(digest_of(file_hashes(a.dir)))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="X3 gate (module docstring)")
    ap.add_argument("--cand", choices=CANDS)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("decide").add_argument("--phase", required=True, choices=("prelook", "final"))
    sub.add_parser("check-pins").add_argument("--for", dest="for_", choices=STAGES, default="now")
    p = sub.add_parser("pending")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    for n in ("digest", "prelaunch"):
        sub.add_parser(n).add_argument("dir", type=Path)
    sub.add_parser("check-command").add_argument("log", type=Path)
    for n in ("recipe-line", "approval-line", "print-pins", "make-u", "begin", "plan", "verify", "status"):
        sub.add_parser(n)
    a = ap.parse_args(argv)
    if a.cand is None and a.cmd in ("decide", "check-pins", "pending", "begin", "plan", "verify"):
        ap.error(f"{a.cmd} needs --cand X3 or --cand U before it")
    os.umask(0o077)
    os.chdir(REPO)                       # eval.* and data_engine.* are imported from this checkout
    phase = getattr(a, "phase", a.cmd)
    try:
        return {"decide": cmd_decide, "check-pins": cmd_check_pins, "pending": mg.cmd_pending, "digest": cmd_digest, "print-pins": cmd_print_pins,
                "recipe-line": cmd_recipe_line, "approval-line": cmd_approval_line, "prelaunch": cmd_prelaunch, "check-command": cmd_check_command,
                "make-u": cmd_make_u, "begin": cmd_begin, "plan": cmd_plan, "verify": cmd_verify, "status": cmd_status}[a.cmd](a)
    except Refused as e:
        if a.cmd in ("decide", "begin", "verify"):
            mg.refusal(a.cand, phase, str(e))            # the record, and the message on stderr
        else:
            print(f"X3 GATE {phase}: REFUSED: {e}", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001 -- an error outside the checks: nothing is decided
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
