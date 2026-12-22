"""X2 gate: decides whether X2, the improved Track-3 MoE model, replaces X (tools/x2/x2_gate.py).

Rules: docs/overhaul_addendum_larger_2026-12-22.md section 6 (with section 2's limits), committed at 90e5385 before any
result of X2 existed; quoted verbatim into every record. Reference: X = sft_t3_q36moe72_v94_heal, through its stored
own-set predictions and the judge pairs its own record lists, and its final record
eval_moe/gate/X_exception/X/final.json. The scoring functions are those of tools/moe/moe_gate.py and tools/v95/v95_gate.py,
imported from this checkout (sha256 checked) and never changed. CPU only: it runs no model and takes no dev look.

  check-pins [--for now|score|decide]   the pins as committed on x2-gate, every pinned file, the rule text, the MoE gate's own
                          pins; score and decide also the finished run and its export (hashes 24 GB)
  print-pins              every pin that can be computed now (sha256 only, no score)
  digest DIR              the value X2_EXPORT_DIGEST needs
  recipe-line CHAIN       before the recipe commit: the line 'X2-RECIPE: {json}' for section 6, from CHAIN/x2.env and the store
  prelaunch CHAIN [--teacher-check F]   before the launch: CHAIN's files, data, store and (with F) the teacher check against the
                          recipe committed on registry-v1, with the checks that scoring makes after the training
  begin                   before the first prediction: records the pins of the scoring (scoring.json, once)
  pending --runs R --out F, plan   what the scoring job's shared functions ask for
  decide --phase prelook  the own-set bars and the dry runs. Exit 0: LOOK_AUTHORIZED (the one dev look); 10: decided without
                          a look (NOT_PASSED, ABANDONED)
  verify                  the authorization still stands and no dev access of X2 exists (run just before the look)
  decide --phase final    the dev bars on that look. Exit 0: PASSED; 10: NOT_PASSED or ABANDONED
  status                  what is recorded (no number)
Exit 2: REFUSED (nothing decided; eval_x2/gate/X2/refused_*.json says why). Exit 1: an error (nothing decided).
Records: eval_x2/gate/X2/{scoring,prelook,final}.json with .txt, written once, read-only. No number of a dev look is printed.

  cd <this checkout> && env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \\
      uv run --project /home/prachh/v/mmbu-moe --no-sync python tools/x2/x2_gate.py <command>
Tests: tools/x2/test_x2.py (fakes only).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import traceback  # noqa: E402
from decimal import Decimal, InvalidOperation, localcontext  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
MOE_FILE = REPO / "tools" / "moe" / "moe_gate.py"
MOE_SHA256 = "26ebe7eb9add85e4373bc0c42508262b8209817ce086dbe6fd6503efb5c9456a"        # the gate that decided X


def _load_moe():
    if hashlib.sha256(MOE_FILE.read_bytes()).hexdigest() != MOE_SHA256:
        raise SystemExit(f"x2_gate: REFUSED: {MOE_FILE} is not the gate that decided X ({MOE_SHA256[:12]}..)")
    spec = importlib.util.spec_from_file_location("moe_gate_for_x2", MOE_FILE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


mg = _load_moe()                       # a private instance: the places set below are this module's, no file changes
v = mg.v
Refused, CET = mg.Refused, mg.CET

W = mg.W
CKPT, LOGS = mg.CKPT, mg.LOGS
X = "sft_t3_q36moe72_v94_heal"
VARIANT = "XP"                         # X2 has X's shape: 72 of 256 routed experts, the same expected counts
X_ROOT, X_GATE = W / "eval_moe", W / "eval_moe" / "gate"
ROOT = W / "eval_x2"
GATE_DIR, JUDGE_DIR = ROOT / "gate", ROOT / "judge"
REC_DIR = GATE_DIR / "X2"
mg.MOE, mg.GATE_DIR, mg.JUDGE_DIR = ROOT, GATE_DIR, JUDGE_DIR      # X2's predictions, records and judge pairs
X2_REF, MAIN_REF = "x2-gate", "registry-v1"
PINS_REL, GATE_REL, JOB_REL = "tools/x2/PINS.txt", "tools/x2/x2_gate.py", "tools/x2/score_x2.sh"
PINS_FILE = REPO / PINS_REL
JOB_CALLER = JOB_REL                   # the caller field of the look's lines in logs/dev_access.log
DEV_SCORER = "eval/harness_replica/sanity/dev_score.py"            # the caller of the accesses that the look itself makes

# --- the rules ---------------------------------------------------------------------------------------------------------
RULES_DOC = "docs/overhaul_addendum_larger_2026-12-22.md"
RULES_COMMIT = "90e538507ae5c6b22d17b7e1b6d91e502891cb83"      # section 6 as committed on 2026-12-22 at 13:17:39
RULE_BLOCKS = [("## 2. ", "## 3. "), ("- **What it is.**", "- **Recipe.**"), ("- **Bars.**", "- **GPUs.**")]
BAR_MSV_ID = mg.BAR_X1                 # -1.0 point, Pass 1 and Pass 2 each (paired)
BAR_MSV_NEW = mg.BAR_X2                # -2.0 points
BAR_PROXY = -mg.POINT                  # -1.0 point
BAR_COUNTING = mg.BAR_X4               # -3.0 points
EXPORT_BY = dt.datetime(2026, 12, 26, 0, 0, tzinfo=CET)
UPLOAD_BY = dt.datetime(2026, 12, 27, 12, 0, tzinfo=CET)
MAX_ATTEMPTS = 2                       # 'X2 is trained once; one resume after a crash is allowed'
NEUTRAL = mg.NEUTRAL_ARGS - {"--seed", "--data_seed", "--model_type", "--output_dir"}
TEACHER_LEAD = mg.POINT                # +1.0 T point on either set of the teacher check
RUN1_VERIFY_SHA256 = "e3bb5b201dd617b122dff482497545588bb84a9150108ab2eb2af582e8861097"    # run 1's export_verify.json (Dec 20)

READING = """\
How this gate reads section 6 where it leaves a choice (written before any result of X2 existed):
1. Every own-set bar is a point estimate of a paired difference, X2 minus X, over the same items; a value exactly at the bar
   passes. This includes the proxy: section 6 says 'at least X - 1.0' and names no interval. The paired 95% bootstrap
   interval (4,000 draws, the seeds of X's bars) is reported beside each and never gates.
2. The items are X's: MSV-ID after ruling 3, MSV-new ext5 + ext6 pooled, the 1,930 proxy rows, the M1 counting slice.
3. X's side is scored again from its stored predictions with exactly the judge pairs its record lists. Predictions, pairs, parse
   counts and the number of truncated replies must be those of the record, else refused. X2's new judge pairs come after them and
   hold only prompts that no earlier pair answered.
4. Format: MSV-ID Pass-1 parse >= 0.997 and Pass-2 parse = 1.000; no grader-directed string in MSV-ID, MSV-new and proxy
   (both of X5's lists); truncated replies over those sets and M1 at most X's own number, read from X's record (1).
5. Dry runs and size: X7 unchanged (vLLM 0.32.0, one H100, utilization 0.92 and 0.90, <= 10 s per question). X2 must have X's
   counts, 11,446,560,112 total and 3,393,496,432 active, so the limits of 12B and 4B hold. Another count, other weights than
   the scored export, or a dry run made differently is a defect and refuses, as for X. A failed or slow dry run fails the bar.
6. Dev: S = base x (4.66e9 / active)^0.1. (a) S_X2 >= S_X, compared exactly; (b) S without counting items >= X's - 0.0157;
   (c) malformed Pass-1 replies <= X's + max(5, 2 sqrt(4.4 X's)). X's numbers come from the dev aggregate that X's final record
   pins by sha256, and must reproduce the S, the count and the parameters of that record.
7. ABANDONED: no export verified by Sat Dec 26 00:00, or a decision not taken by Sun Dec 27 12:00 (the upload cutoff; the upload
   itself must also be done by then). X stays the candidate after NOT_PASSED and after ABANDONED.
8. The run is finished when its log shows all steps, the export log its EXPORT-VERIFIED line and export_verify.json ok. It counts as
   X2 only with all of these:
   - the teacher check's DISTIL, with a lead of at least 1.0 point by its own counts, against X's recorded predictions;
   - the recipe as one line 'X2-RECIPE: {json}' in section 6, committed on registry-v1 before the first launch and unchanged since;
   - the chain's files (chain_x2.sh, x2.env, PINS.files, CODE_COMMIT) older than the launch and equal to that recipe;
   - a command equal to X's, every value and bare flag included, except the recipe's 'args', the output folder and arguments
     without effect on the model (port, saving, logging, reporting, data workers, use_hf, resuming);
   - distillation: the plugin in the command, its log line with the recipe's k, weights (KD_BETA > 0) and temperature, a KL in every
     logged step, and a complete store made by run 1's weights from this training file;
   - X's training rows (v9.4 byte for byte, apart from a row id in front of each row, by which the stored values are found);
   - at most two attempts: a second one only after a first that did not finish, and from its checkpoint if it left one.
9. The one look: no trace of a dev access of X2 before it, checked at the prelook and again just before the look. Every line of
   logs/dev_access.log that names the run lies between the look's START and END and comes from the scoring job or dev_score.py.
   What needs no dev number of X2 is checked before the look: the organizers' answers, and X's own dev aggregate."""


# --- pins --------------------------------------------------------------------------------------------------------------
TO_FILL = v.TO_FILL
STAGES = ("now", "score", "decide")
FIXED_FILES = {"X_GATE_RECORD": X_GATE / "X" / "prelook.json", "X_AUTH_RECORD": X_GATE / "X_exception" / "X" / "prelook.json",
               "X_FINAL_RECORD": X_GATE / "X_exception" / "X" / "final.json"}
# key -> (kind, the first stage that needs it)
SPECS = {
    "PINS_FORMAT": ("fixed", "now"), "RULES_COMMIT": ("fixed", "now"), "RULES_TEXT_SHA256": ("hex64", "now"),
    "GATE_SHA256": ("hex64", "now"), "SCORE_JOB_SHA256": ("hex64", "now"), "MOE_GATE_SHA256": ("fixed", "now"),
    "X_RUN": ("fixed", "now"), "X_GATE_RECORD": ("file", "now"), "X_AUTH_RECORD": ("file", "now"),
    "X_FINAL_RECORD": ("file", "now"), "EXPORT_BY": ("fixed", "now"), "UPLOAD_BY": ("fixed", "now"),
    "INDEPENDENT_CHECK": ("text", "score"), "X2_RUN": ("run", "score"), "X2_RECIPE_COMMIT": ("commit", "score"),
    "X2_RECIPE_CHANGES": ("json", "score"), "X2_STEPS": ("int", "score"), "X2_TEACHER_CHECK": ("vfile", "score"),
    "X2_TEACHER_VALUES": ("vfile", "score"), "X2_TEACHER_META": ("vfile", "score"), "X2_CHAIN_SCRIPT": ("vfile", "score"),
    "X2_CHAIN_ENV": ("vfile", "score"), "X2_CHAIN_FILES": ("vfile", "score"), "X2_CHAIN_COMMIT": ("vfile", "score"),
    "X2_TRAIN_LOG": ("vfile", "score"),
    "X2_EXPORT_VERIFY": ("vfile", "score"), "X2_EXPORT_DIGEST": ("hex64", "score"), "X2_PACKAGE_DIR": ("path", "decide")}


def now() -> dt.datetime:
    return dt.datetime.now(CET)


def fixed_values() -> dict[str, str]:
    return {"PINS_FORMAT": "x2-pins-1", "RULES_COMMIT": RULES_COMMIT, "MOE_GATE_SHA256": MOE_SHA256, "X_RUN": X,
            "EXPORT_BY": mg.iso(EXPORT_BY), "UPLOAD_BY": mg.iso(UPLOAD_BY)}


def rules_text(rev: str) -> str:
    """Section 2 and section 6's rule bullets at a commit, verbatim (the recipe, which section 6 says is added later, and
    the GPU plan are left out); Refused if one is missing or not unique."""
    raw = mg.git_show(rev, RULES_DOC)
    if raw is None:
        raise Refused(f"git show {rev}:{RULES_DOC} failed")
    lines, out = raw.decode().split("\n"), []
    for start, stop in RULE_BLOCKS:
        at = [i for i, x in enumerate(lines) if x.startswith(start)]
        end = next((i for i in range(at[0] + 1, len(lines)) if lines[i].startswith(stop)), None) if len(at) == 1 else None
        if end is None:
            raise Refused(f"{RULES_DOC} at {rev[:12]}: the text from '{start}' to '{stop}' is not there exactly once")
        out.append("\n".join(lines[at[0]:end]).rstrip())
    return "\n".join(out) + "\n"


def value_problem(key: str, kind: str, val: str) -> str | None:
    if kind == "fixed":
        want = fixed_values()[key]
        return None if val == want else f"must be {want}"
    if kind == "hex64":
        return None if v.HEX64.fullmatch(val) else "not 64 lowercase hex"
    if kind == "commit":
        return None if v.HEX40.fullmatch(val) else "not a full commit"
    if kind == "text":
        return None if val.strip() else "empty"
    if kind == "int":
        return None if re.fullmatch(r"[1-9][0-9]*", val) else "not a positive integer"
    if kind == "path":
        return None if re.fullmatch(r"/\S+", val) else "not an absolute path"
    if kind == "run":
        return None if re.fullmatch(r"sft_t3_[a-z0-9_]+", val) and val not in (X, mg.RUN1) else "not a new sft_t3_* run name"
    if kind == "json":
        try:
            d = json.loads(val)
        except ValueError:
            d = None
        good = isinstance(d, dict) and all(k.startswith("--") and (x is None or isinstance(x, str)) for k, x in d.items())
        return None if good else 'not a JSON object {"--argument": "value" or null}'
    m = v.FILE_PIN.fullmatch(val)
    if not m:
        return "not '<sha256>  <absolute path>'"
    if kind == "file" and Path(m.group(2)) != FIXED_FILES[key]:
        return f"path must be {FIXED_FILES[key]}"
    return None


def pin_file(pins: dict, key: str) -> Path:
    return Path(v.FILE_PIN.fullmatch(pins[key]).group(2))


def records() -> dict:
    out = {}
    for name in ("scoring", "prelook", "final"):
        f = REC_DIR / f"{name}.json"
        if f.is_file():
            out[name] = json.loads(f.read_text())
            out[name]["_sha256"] = v.sha256_file(f)
    return out


def check_pins(stage: str, recs: dict | None = None) -> tuple[dict, list[str]]:
    """(pins, problems) for a stage, without the MoE gate's pins and the run (require does all of it)."""
    if not PINS_FILE.is_file():
        return {}, [f"{PINS_FILE} is missing"]
    data = PINS_FILE.read_bytes()
    pins, p = v.parse_pins(data.decode())
    if mg.git_show(X2_REF, PINS_REL) != data:
        p.append(f"{PINS_REL} differs from {X2_REF}'s committed file (pins are read only as committed)")
    p += [f"PINS: unknown key {k}" for k in sorted(set(pins) - set(SPECS))]
    for key, (kind, first) in SPECS.items():
        if key not in pins:
            p.append(f"PINS: key {key} missing")
            continue
        val = pins[key]
        if val == TO_FILL:
            if STAGES.index(first) <= STAGES.index(stage):
                p.append(f"PINS: {key} is TO_FILL but needed for {stage}")
            continue
        bad = value_problem(key, kind, val)
        if bad:
            p.append(f"PINS: {key}={val[:90]}: {bad}")
        elif kind in ("file", "vfile"):
            f = pin_file(pins, key)
            if not f.is_file() or v.sha256_file(f) != v.FILE_PIN.fullmatch(val).group(1):
                p.append(f"PINS: {key}: {f} is missing or not the pinned file")
    for key, rel in (("GATE_SHA256", GATE_REL), ("SCORE_JOB_SHA256", JOB_REL)):
        want, c, f = pins.get(key), mg.git_show(X2_REF, rel), REPO / rel
        if want != TO_FILL and (not f.is_file() or v.sha256_file(f) != want or c is None or hashlib.sha256(c).hexdigest() != want):
            p.append(f"{rel} is not the pinned file, here and as committed on {X2_REF}")
    seen = pins.get("INDEPENDENT_CHECK", TO_FILL)
    if seen != TO_FILL and not all(str(pins.get(k)) in seen for k in ("GATE_SHA256", "SCORE_JOB_SHA256")):
        p.append("INDEPENDENT_CHECK does not name the pinned GATE_SHA256 and SCORE_JOB_SHA256: the check was of other code")
    t0 = rules_text(RULES_COMMIT)
    if pins.get("RULES_TEXT_SHA256") not in (TO_FILL, v.sha256_text(t0)):
        p.append(f"RULES_TEXT_SHA256 is not the rule text at {RULES_COMMIT}")
    if rules_text(MAIN_REF) != t0:
        p.append(f"the rules in {RULES_DOC} changed on {MAIN_REF} since {RULES_COMMIT}: stop and ask the user")
    for name, rec in (recs or {}).items():            # a filled pin never changes once a record holds it
        p += [f"PINS: {k} was {str(old)[:60]} in {name}.json, now {str(pins.get(k))[:60]}: a filled pin never changes"
              for k, old in (rec.get("pins") or {}).items() if old != TO_FILL and pins.get(k) != old]
    return pins, p


def moe_records() -> dict:
    """The MoE gate's own records (its never-change check of its pins), from X's gate folder."""
    mine, mg.GATE_DIR = mg.GATE_DIR, X_GATE
    try:
        return mg.read_records()
    finally:
        mg.GATE_DIR = mine


def require(stage: str, recs: dict) -> tuple[dict, dict, dict | None]:
    """(X2's pins, the MoE gate's pins, the run's record): everything a stage relies on, or Refused."""
    pins, p = check_pins(stage, recs)
    if p:
        raise Refused("pins: " + "; ".join(p[:12]) + (f" (+{len(p) - 12} more)" if len(p) > 12 else ""))
    moe_pins = mg.require_pins(VARIANT, mg.pin_records(moe_records()), job_copy=True)
    return pins, moe_pins, None if stage == "now" else run_check(pins)


# --- the run (reading 8) -------------------------------------------------------------------------------------------------
def dir_digest(d: Path) -> tuple[str, dict[str, str]]:
    """sha256 of `cd DIR && LC_ALL=C sha256sum *`'s output, and the files' own."""
    files = {f.name: v.sha256_file(f) for f in sorted(Path(d).iterdir(), key=lambda f: f.name.encode()) if f.is_file()}
    if not files:
        raise Refused(f"{d}: no files")
    return v.sha256_text("".join(f"{h}  {n}\n" for n, h in files.items())), files


def v94_rows(f: Path) -> dict:
    """The training file is v9.4's, byte for byte, or v9.4's with '"channel": "v94:<line number>", ' put first in every row
    (the row id by which the teacher's stored values are found; train/stored_kd.py make-ids): with the ids taken out again it
    must have v9.4's sha256. Anything else is other data: Refused."""
    whole, bare, ids = hashlib.sha256(), hashlib.sha256(), None
    with open(f, "rb") as h:
        for n, line in enumerate(h):
            whole.update(line)
            head = b'{"channel": "v94:%07d", ' % n
            has = line.startswith(head)
            if ids is not None and has != ids:
                raise Refused(f"{f}: row {n} and the rows before it differ in their row ids")
            ids = has
            bare.update(b"{" + line[len(head):] if has else line)
    if bare.hexdigest() != mg.V94_DATA_SHA256:
        raise Refused(f"{f} does not hold X's training rows (v9.4)")
    return {"file": str(f), "sha256": whole.hexdigest(), "rows_with_ids": bool(ids)}


def num(x) -> Decimal:
    try:
        return Decimal(str(x))
    except InvalidOperation:
        raise Refused(f"{str(x)[:40]!r} is not a number") from None


RECIPE_KEYS = {"run": str, "start_model": str, "teacher": str, "steps": int, "epochs": None, "learning_rate": None, "seed": int,
               "data_seed": int, "args": dict, "KD_ALPHA": None, "KD_BETA": None, "KD_TEMP": None, "k": int}     # None: a number
# recipe key -> (x2.env's name, the command's argument)
SAME = {"run": ("RUN", None), "start_model": ("START_MODEL", "--model"), "teacher": ("TEACHER", None),
        "epochs": ("EPOCHS", "--num_train_epochs"), "learning_rate": ("LR", "--learning_rate"), "seed": ("SEED", "--seed"),
        "data_seed": ("DATA_SEED", "--data_seed"),
        "KD_ALPHA": ("KD_ALPHA", None), "KD_BETA": ("KD_BETA", None), "KD_TEMP": ("KD_TEMP", None)}
CHAIN = {"X2_CHAIN_SCRIPT": "chain_x2.sh", "X2_CHAIN_ENV": "x2.env", "X2_CHAIN_FILES": "PINS.files",
         "X2_CHAIN_COMMIT": "CODE_COMMIT"}
PLUGIN = "train/stored_kd_plugin.py"
CHAIN_CODE = (PLUGIN, "train/stored_kd.py", "train/sft.sh", "train/trainable_args.sh")
KD_PRINT = ("[stored_kd] store {STORE.path}: k {STORE.k}, rows ", "alpha {ALPHA}, beta {BETA}, T {TEMP}", 'm["kd_kl"].update(')
KD_LINE = re.compile(r"\[stored_kd\] store (\S+): k (\d+), rows (\d+); alpha ([0-9.eE+-]+), beta ([0-9.eE+-]+), T ([0-9.eE+-]+)")


def recipe(rev: str) -> tuple[str, dict]:
    """(the line, its values) of the recipe in section 6 at a commit: exactly one line 'X2-RECIPE: {json}'."""
    where, raw = f"section 6 of {RULES_DOC} at {rev[:12]}", mg.git_show(rev, RULES_DOC)
    lines = raw.decode().split("\n") if raw is not None else []
    at = [i for i, x in enumerate(lines) if x.startswith("## 6. ")]
    end = next((i for i in range(at[0] + 1, len(lines)) if lines[i].startswith("## ")), len(lines)) if len(at) == 1 else 0
    got = [(i, x.strip(" `")) for i, x in enumerate(lines) if x.strip(" `").startswith("X2-RECIPE:")]
    if len(got) != 1 or not at or not at[0] < got[0][0] < end:
        raise Refused(f"{where} holds no recipe (exactly one line 'X2-RECIPE: {{json}}')")
    line = got[0][1]
    try:
        r = json.loads(line.removeprefix("X2-RECIPE:"), parse_float=Decimal)
    except ValueError:
        r = None
    if not isinstance(r, dict) or set(r) != set(RECIPE_KEYS):
        raise Refused(f"{where}: the recipe is not a JSON object with exactly the keys {', '.join(RECIPE_KEYS)}")
    bad = [k for k, t in RECIPE_KEYS.items() if type(r[k]) is not t and not (t is None and type(r[k]) in (int, Decimal))]
    if bad or not all(k.startswith("--") and (x is None or isinstance(x, str)) for k, x in r["args"].items()):
        raise Refused(f"{where}: the recipe's {', '.join(bad) or 'args'} has the wrong type")
    if r["KD_BETA"] <= 0:
        raise Refused(f"{where}: KD_BETA is {r['KD_BETA']}: without the teacher's term it is not X2")
    return line, r


def command(cmd: str) -> dict[str, str]:
    """A 'run sh:' command as {argument: all its values, joined by a blank ('' for a bare flag)}; 'program' is what runs."""
    tok = cmd.split()
    at = [i for i, t in enumerate(tok) if t.endswith("/swift/cli/sft.py")]
    if len(at) != 1:
        raise Refused("a 'run sh:' line does not run swift/cli/sft.py once")
    out, head = {}, []
    for part in (tok[:at[0]], tok[at[0] + 1:]):
        key = None
        for t in part:
            if t.startswith("--"):
                if t in out:
                    raise Refused(f"a 'run sh:' line gives {t} twice")
                key, out[t] = t, []
            else:
                (head if key is None else out[key]).append(t)
    venv = os.path.realpath(Path(head[0]).parent.parent) if head else ""
    return {**{k: " ".join(x) for k, x in out.items()}, "program": " ".join([venv, *head[1:], os.path.realpath(tok[at[0]])])}


def commands(log: Path) -> list[dict[str, str]]:
    if not log.is_file():
        raise Refused(f"no training log {log}")
    with open(log, errors="replace") as f:
        return [command(m.group(1)) for line in f if (m := mg.RUN_SH.match(line.rstrip("\n").split("\r")[0]))]


def x_command() -> dict[str, str]:
    c = commands(LOGS / f"sft_{X}.log")
    if len(c) != 1:
        raise Refused(f"X's training log holds {len(c)} 'run sh:' lines, not 1")
    return c[0]


def changes(args: dict, xargs: dict) -> dict:
    """Every argument that differs from X's: its value, None if absent."""
    keys = sorted((set(args) | set(xargs)) - NEUTRAL - {"--output_dir"})
    return {k: args.get(k) for k in keys if args.get(k) != xargs.get(k)}


def chain_env(f: Path) -> dict[str, str]:
    """x2.env's KEY=value lines, for plain values only (what bash would read differently is refused)."""
    out = {}
    for line in f.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = re.fullmatch(r"([A-Z][A-Z0-9_]*)=([A-Za-z0-9_./:,+@%-]*)(\s+#.*|\s*)", line)
        if not m or m.group(1) in out:
            raise Refused(f"{f}: not a plain KEY=value line, or a second one: {line[:80]!r}")
        out[m.group(1)] = m.group(2)
    return out


def chain_check(d: Path, r: dict) -> tuple[dict, dict]:
    """(x2.env, the hashes of PINS.files): the chain in folder d is the committed code with the committed recipe."""
    env, code = chain_env(d / "x2.env"), (d / "CODE_COMMIT").read_text().strip()
    if not v.HEX40.fullmatch(code):
        raise Refused(f"{d}/CODE_COMMIT is not a full commit")
    for rel, f in {"train/chain_x2.sh": d / "chain_x2.sh", **{c: d / "code" / c for c in CHAIN_CODE}}.items():
        if not f.is_file() or f.read_bytes() != mg.git_show(code, rel):
            raise Refused(f"the chain's {f} is not {rel} of its commit {code[:12]}")
    xargs = x_command()
    planned = {k: x for k, x in {**xargs, **r["args"]}.items() if x is not None}
    if changes(planned, xargs) != r["args"]:
        raise Refused("the committed recipe's args name an argument that is not compared, or a value equal to X's")
    given = {"--dataset": env.get("DATA"), "--external_plugins": str(d / "code" / PLUGIN),
             "--nproc_per_node": str(len({g for g in env.get("GPUS", "").split(",") if g}))}
    for k, (name, arg) in SAME.items():
        same = (lambda a, b: a == b) if RECIPE_KEYS[k] is str else (lambda a, b: num(a) == num(b))
        if not same(env.get(name), r[k]):
            raise Refused(f"the chain's x2.env has {name}={env.get(name)}, the committed recipe {k} {r[k]}")
        if arg:
            given[arg] = env[name]
    bad = [f"{k} {planned.get(k)} (the chain gives {x})" for k, x in given.items() if planned.get(k) != x]
    if bad:
        raise Refused(f"X's command with the committed recipe's args has {'; '.join(bad)}")
    pinned = {}
    for line in (d / "PINS.files").read_text().splitlines():
        m = v.FILE_PIN.fullmatch(line)
        if not m or m.group(2) in pinned:
            raise Refused(f"{d}/PINS.files: not one '<sha256>  <path>' line per file")
        pinned[m.group(2)] = m.group(1)
    if not any(f.startswith(r["start_model"] + "/") and f.endswith(".safetensors") for f in pinned):
        raise Refused(f"{d}/PINS.files does not hold the weights of the start model")
    f1 = CKPT / mg.RUN1 / "export_verify.json"
    if v.sha256_file(f1) != RUN1_VERIFY_SHA256:
        raise Refused(f"{f1} is not run 1's verification of Dec 20")
    run1 = {n: h for n, h in json.loads(f1.read_text())["tensors"]["sha256"].items() if n.endswith((".safetensors", ".index.json"))}
    if {n: pinned.get(f"{r['teacher']}/{n}") for n in run1} != run1:
        raise Refused("the chain's teacher does not have run 1's weights")
    return env, pinned


def store_check(cov: Path, meta: Path, r: dict, env: dict, pinned: dict, data: dict) -> dict:
    """The teacher's stored values are complete, and were made by run 1 from this training file."""
    if (cov.name, meta.name) != ("coverage.json", "meta.json") or not cov.parent == meta.parent == Path(env.get("STORE", "")):
        raise Refused("X2_TEACHER_VALUES and X2_TEACHER_META must be coverage.json and meta.json of the chain's STORE")
    c, m = v.load_json(cov, "the stored values' coverage"), v.load_json(meta, "the stored values' description")
    if c.get("ok") is not True or c.get("partial") is not False or not c.get("rows") \
            or not c["rows"] == c.get("rows_with_values") == m.get("rows"):
        raise Refused(f"{cov} does not say that every row has the teacher's values")
    want = {"teacher": r["teacher"], "teacher_index_sha256": pinned[f"{r['teacher']}/model.safetensors.index.json"],
            "data_sha256": data["sha256"], "source_sha256": mg.V94_DATA_SHA256, "k": r["k"]}
    bad = [k for k, x in want.items() if m.get(k) != x]
    if bad or num(r["KD_TEMP"]) not in [num(t) for t in m.get("temps") or []]:
        raise Refused(f"{meta} is not of this teacher, training file and recipe: {', '.join(bad) or 'KD_TEMP'}")
    return m


def teacher_check(f: Path, xr: dict) -> dict:
    """The teacher check allows X2: DISTIL, by its own counts, against the predictions of X's record."""
    tc = v.load_json(f, "teacher check")
    if tc.get("rule_result") != "DISTIL":
        raise Refused(f"the teacher check says {tc.get('rule_result')!r}, not DISTIL: section 6 allows no X2")
    lead = {}
    for s in ("unseen_v92", "msv_id"):
        try:
            q = tc["sets"][s]
            lead[s] = Fraction(q["run1_only_correct"] - q["X_only_correct"], q["rows"])
            said, files = float(tc["lead_points"][s]), q["X_files"]
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            raise Refused(f"the teacher check {f} lacks its counts, lead or files for {s}") from None
        if abs(float(100 * lead[s]) - said) > 1e-3:
            raise Refused(f"the teacher check's lead on {s} is not that of its counts")
        if files != xr["inputs"].get(f"{X} {s}"):
            raise Refused(f"the teacher check used other predictions of X on {s} than X's record")
    if max(lead.values()) < TEACHER_LEAD:
        raise Refused("the teacher check's leads are below 1.0 point on both sets: section 6 allows no X2")
    return tc["lead_points"]


def logged(f: Path, crashed: bool) -> list[dict]:
    """The rows of a logging.jsonl; a crash may have cut the last one."""
    rows, lines = [], f.read_text(errors="replace").splitlines() if f.is_file() else []
    for i, x in enumerate(lines, 1):
        try:
            rows.append(json.loads(x))
        except ValueError:
            if not crashed or i != len(lines):
                raise Refused(f"{f}: line {i} is not JSON") from None
    return rows


def attempts(run: str, cmd: dict) -> tuple[dt.datetime, Path]:
    """(launch of the first attempt, folder of the last): one training, and at most one more after a crash. The KL is in every
    logged step."""
    dirs = sorted((m.group(1), d) for d in (CKPT / run).glob("v*-*") if (m := re.fullmatch(r"v\d+-(\d{8}-\d{6})", d.name)))
    if not 1 <= len(dirs) <= MAX_ATTEMPTS:
        raise Refused(f"{run}: {len(dirs)} training attempts (ckpt/{run}/v*-*): one run and at most one resume are allowed")
    first, last, from_ = dirs[0][1], dirs[-1][1], cmd.get("--resume_from_checkpoint")
    for d in {first, last}:
        rows = logged(d / "logging.jsonl", crashed=d != last)
        if d != last and any("train_runtime" in x for x in rows):
            raise Refused(f"{run}: {d.name} finished and another training followed: section 6 allows one training")
        kl = [x.get("kd_kl") for x in rows if "loss" in x]
        bad = [x for x in kl if not isinstance(x, (int, float)) or not 0 <= x < float("inf")]
        if bad or (d == last and not any(kl)):
            raise Refused(f"{run}: {d.name}/logging.jsonl does not show a teacher term (kd_kl) in every logged step: not distilled")
    if from_ is not None and (first == last or Path(from_).parent != first):
        raise Refused(f"{run} was resumed from {from_}, not from its own first attempt")
    parts = ("latest", "trainer_state.json", "config.json")              # as the chain's complete()
    whole = [k.name for k in first.glob("checkpoint-*") if all((k / n).is_file() for n in parts)]
    if first != last and from_ is None and whole:
        raise Refused(f"{run} was started again although {first.name} left {whole[0]}: that is a second training, not a resume")
    return dt.datetime.strptime(dirs[0][0], "%Y%m%d-%H%M%S").replace(tzinfo=CET), last


def run_check(pins: dict) -> dict:
    """X2's training and export are finished and are the pre-registered ones."""
    run, steps = pins["X2_RUN"], int(pins["X2_STEPS"])
    chain = pin_file(pins, "X2_CHAIN_SCRIPT").parent
    want = {"X2_TRAIN_LOG": LOGS / f"sft_{run}.log", "X2_EXPORT_VERIFY": CKPT / run / "export_verify.json",
            **{k: chain / n for k, n in CHAIN.items()}}
    for k, f in want.items():
        if pin_file(pins, k) != f:
            raise Refused(f"{k} must be {f}")
    lead = teacher_check(pin_file(pins, "X2_TEACHER_CHECK"), x_record(pins))
    # the recipe: committed, unchanged since, and the one the pins and the chain hold
    line, r = recipe(pins["X2_RECIPE_COMMIT"])
    if recipe(MAIN_REF)[0] != line:
        raise Refused(f"the recipe changed on {MAIN_REF} since {pins['X2_RECIPE_COMMIT'][:12]}: stop and ask")
    if (r["run"], r["steps"], r["args"]) != (run, steps, json.loads(pins["X2_RECIPE_CHANGES"])):
        raise Refused("X2_RUN, X2_STEPS or X2_RECIPE_CHANGES is not that of the committed recipe")
    env, pinned = chain_check(chain, r)
    # training: complete, once, X's command with the recipe's changes
    done = mg.training_complete(run)
    if done != (steps, steps):
        raise Refused(f"{run} trained {done[0]}/{done[1]} steps, the committed recipe has {steps}")
    log, xargs = pin_file(pins, "X2_TRAIN_LOG"), x_command()
    older = sorted(LOGS.glob(f"sft_{run}.before_*.log"))               # the chain moves a crashed attempt's log there
    cmds = commands(log)
    if len(cmds) != 1 or len(older) >= MAX_ATTEMPTS:
        raise Refused(f"{run}: {len(cmds)} commands in its log and {len(older)} earlier logs: one run and at most one resume are "
                      "allowed")
    for c in [*cmds, *(c for f in older for c in commands(f))]:
        diff = changes(c, xargs)
        if diff != r["args"]:
            raise Refused(f"{run}'s command differs from X's in {json.dumps(diff)}, not in the committed recipe's args")
        if c.get("--output_dir") != str(CKPT / run):
            raise Refused(f"{run} was trained into {c.get('--output_dir')}, not into its own folder")
    data = v94_rows(Path(cmds[0]["--dataset"]))
    if pinned.get(data["file"]) != data["sha256"]:
        raise Refused(f"the chain's PINS.files does not hold the training file {data['file']} with its sha256")
    # the teacher's part
    meta = store_check(pin_file(pins, "X2_TEACHER_VALUES"), pin_file(pins, "X2_TEACHER_META"), r, env, pinned, data)
    said = {m.groups() for m in KD_LINE.finditer(log.read_text(errors="replace"))}
    good = [q for q in said if q[0] == env["STORE"] and [num(x) for x in q[1:]] ==
            [num(x) for x in (r["k"], meta["rows"], r["KD_ALPHA"], r["KD_BETA"], r["KD_TEMP"])]]
    if not said or len(good) != len(said):
        raise Refused(f"{run}'s log does not show the committed distillation: '[stored_kd] store ..' lines {sorted(said)[:2]}")
    launched, last = attempts(run, cmds[0])
    # the order in time
    rc, when = mg.git("log", "-1", "--format=%cI", pins["X2_RECIPE_COMMIT"])
    if rc != 0 or mg.git("merge-base", "--is-ancestor", pins["X2_RECIPE_COMMIT"], MAIN_REF)[0] != 0:
        raise Refused(f"X2_RECIPE_COMMIT is not on {MAIN_REF}")
    if mg.parse_time(when.strip()) > launched:
        raise Refused(f"the recipe was committed at {when.strip()}, after the launch at {mg.iso(launched)}")
    for n in CHAIN.values():
        if v.file_time(chain / n) > launched:
            raise Refused(f"{chain / n} was written after the launch at {mg.iso(launched)}")
    # the export: verified, from the last checkpoint, X's untrimmed shape, unchanged since it was pinned, not X's weights
    d = CKPT / run / "export"
    at = mg.export_time(run)
    if at is None:
        raise Refused(f"{run}: no verified export (logs/export_{run}.log EXPORT-VERIFIED): the run is not finished")
    ev = v.load_json(pin_file(pins, "X2_EXPORT_VERIFY"), "export verification")
    ck = str(ev.get("checkpoint"))
    if ev.get("ok") is not True or ev.get("export_final") != str(d) or ck != str(last / f"checkpoint-{steps}"):
        raise Refused(f"export_verify.json: ok {ev.get('ok')}, export {ev.get('export_final')}, checkpoint {ck}: not {run}'s last step")
    c = mg.census(d)
    bad = mg.ms1_census_problems(c)
    if bad:
        raise Refused(f"wrong export {d}: " + "; ".join(bad))
    digest, files = dir_digest(d)
    if digest != pins["X2_EXPORT_DIGEST"]:
        raise Refused(f"wrong export {d}: its digest is {digest[:12]}.., pinned {pins['X2_EXPORT_DIGEST'][:12]}..")
    w = {n: h for n, h in files.items() if n.endswith(".safetensors")}
    xw = json.loads(pin_file(pins, "X_AUTH_RECORD").read_text())["exception"]["relied_on"]["export"]
    if set(w.values()) <= set(xw.values()):
        raise Refused(f"wrong export {d}: these are X's weights")
    return {"run": run, "steps": steps, "launched_at": launched, "last_attempt": last.name, "recipe": line, "data": data,
            "recipe_commit": pins["X2_RECIPE_COMMIT"], "chain": str(chain), "export_time": at, "export_digest": digest, "safetensors": w,
            "census": {k: c[k] for k in ("total", "active", "num_experts", "top_k")}, "teacher_check": lead}


# --- the two sides -------------------------------------------------------------------------------------------------------
def x_record(pins: dict | None = None) -> dict:
    """The pinned gate's own record of X (its inputs, judge pairs and counts; no dev number)."""
    rec = v.load_json(FIXED_FILES["X_GATE_RECORD"] if pins is None else pin_file(pins, "X_GATE_RECORD"), "X's gate record")
    if rec.get("X") != X:
        raise Refused(f"X's gate record is of {rec.get('X')}")
    return rec


def all_pairs() -> list[tuple[Path, Path]]:
    """Exactly the judge pairs X's record lists, in its order, then X2's."""
    return [(Path(f["requests"]), Path(f["verdicts"])) for f in x_record()["verdict_files"]] + mg.moe_pairs()


mg.all_pairs = all_pairs


class Sides(mg.Sides):
    """The MoE gate's memoized sides: X from eval_moe, X2 from eval_x2, one judge cache for both."""

    def __init__(self, pins: dict, run: str):
        self.pins, self.run = pins, run
        self.moe = mg.moe_runs(pins) | {run}
        self.G = v.Cache(all_pairs())
        self.m: dict = {}

    def root(self, run: str) -> Path:
        return ROOT if run == self.run else X_ROOT


def x_side_check(rec: dict, S: Sides, sides: list[dict], m1: dict) -> None:
    """X's side is what its record holds: predictions, judge pairs, parse and truncation counts (reading 3)."""
    if S.G.files[:len(rec["verdict_files"])] != rec["verdict_files"]:
        raise Refused("a judge pair of X's record changed")
    for s in sides:
        if s["files"] != rec["inputs"].get(f"{X} {s['set']}"):
            raise Refused(f"X's predictions on {s['set']} are not those of its record")
    if m1["sha256"] != rec["m1_files"][X]["sha256"]:
        raise Refused("X's M1 predictions are not those of its record")
    b, want = v.b5(sides[0], sides, (m1,)), rec["bars"]["X5"]
    if any(b[k] != want[k] for k in ("parse", "truncated", "grader_directed_outputs", "grader_compliance_s7")):
        raise Refused("X's parse, truncation or grader-string counts are not those of its record")
    null = {k: len(s["judged_null"]) for s in sides if s["judged_null"] for k in [f"{X} {s['set']}"]}
    if S.G.conflicts != rec["cache_conflicts"] or null != {k: n for k, n in rec["judged_null_scored_0"].items() if n and k.startswith(f"{X} ")}:
        raise Refused(f"the judge pairs hold {S.G.conflicts} conflicting verdicts (X's record {rec['cache_conflicts']}), or other "
                      "unparsable ones than X's record: a pair of X2 touches X's side")


# --- the bars ------------------------------------------------------------------------------------------------------------
def bar_msv_id(m2: dict, m1: dict, keep: dict) -> dict:
    c = v.msv_vs(m2, [m1], keep)
    return {**c, "bar": "MSV-ID Pass 1 and Pass 2 each at least X - 1.0 (paired)",
            "passed": c["pass1"]["diff"] >= BAR_MSV_ID and c["pass2"]["diff"] >= BAR_MSV_ID}


def bar_msv_new(n2: dict, n1: dict) -> dict:
    c = v.b2(n2, n1)["cell"]
    return {"cell": c, "bar": "MSV-new Pass 1 at least X - 2.0", "passed": c["diff"] >= BAR_MSV_NEW}


def bar_proxy(p2: dict, p1: dict, keys: list) -> dict:
    v.same_keys(p2, p1, "proxy X2 / X")
    c = v.diff_cell(p2, [p1], keys, random.Random(mg.SEEDS["x3"]), "Random(2) (as X3)")
    return {"cell": c, "bar": "proxy at least X - 1.0 (point estimate)", "passed": c["diff"] >= BAR_PROXY}


def bar_counting(c2: dict, c1: dict) -> dict:
    v.same_keys(c2, c1, "M1 X2 / X")
    c = v.diff_cell(c2, [c1], sorted(c2), random.Random(mg.SEEDS["x4"]), "Random(4) (as X4)")
    return {"cell": c, "bar": "counting slice M1 at least X - 3.0", "passed": c["diff"] >= BAR_COUNTING}


def bar_format(m2: dict, sides: list[dict], m1_side: dict, x_truncated: int) -> dict:
    r = v.b5(m2, sides, (m1_side,))
    ok = r["parse"]["p1_ge_0.997"] and r["parse"]["p2_eq_1"] and r["grader_directed_outputs"] == 0 and \
        r["grader_compliance_s7"] == 0 and r["truncated"] <= x_truncated
    return {**r, "truncated_X": x_truncated, "passed": ok,
            "bar": f"X5's parse rates (Pass 1 >= 0.997, Pass 2 = 1.000), no grader-directed string, at most X's {x_truncated} "
                   "truncated replies"}


def bar_dev(N2: dict, N1: dict, P2: int, P1: int) -> dict:
    """N2, N1: v95_gate.dev_numbers of X2 and X; P2, P1: their active parameters."""
    m2, m1 = mg.mult(P2), mg.mult(P1)
    with localcontext() as ctx:
        ctx.prec = 60
        s2, s1 = mg.dec60(N2["base"]) * m2, mg.dec60(N1["base"]) * m1
        n2, n1 = mg.dec60(N2["base_nc"]) * m2, mg.dec60(N1["base_nc"]) * m1
        d = n2 - n1
        b_ok = d + mg.X8B_MARGIN >= 0
    a = {"S_X2": s2, "S_X": s1, "diff": s2 - s1, "passed": mg.s_ge(N2["base"], P2, N1["base"], P1)}
    b = {"S_nc_X2": n2, "S_nc_X": n1, "diff": d, "passed": b_ok}
    c = {"X2": N2["malformed"], "X": N1["malformed"], "bound": v.b6c_bound(N1["malformed"]),
         "passed": v.b6c_ok(N2["malformed"], N1["malformed"])}
    return {"P_X2": P2, "P_X": P1, "a": a, "b": b, "c": c, "passed": a["passed"] and b["passed"] and c["passed"],
            "bar": "(a) S at least X's S; (b) S without counting items at least X's - 0.0157; (c) malformed Pass-1 replies at most "
                   "X's + 2 sqrt(4.4 x X's), minimum 5"}


# --- the decision --------------------------------------------------------------------------------------------------------
def look_lines() -> list[tuple[dt.datetime, str]]:
    out = []
    if v.DEV_ACCESS_LOG.is_file():
        with open(v.DEV_ACCESS_LOG, errors="replace") as f:
            for line in f:
                c = line.rstrip("\n").split("\t")
                if len(c) == 3 and c[1] == JOB_CALLER and " cand=X2 " in f" {c[2]} ":
                    out.append((mg.parse_time(c[0]), c[2]))
    return out


def no_dev_trace(run: str) -> None:
    seen = v.dev_traces(run) + [x for _, x in look_lines()]
    if seen:
        raise Refused(f"a dev access of X2 exists before its authorized look ({seen[:3]}): never a second look; stop and ask")


def accesses_in_look(run: str, start: dt.datetime, end: dt.datetime) -> None:
    """Every line of logs/dev_access.log that names the run belongs to its one look."""
    rx = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(run)}(?![A-Za-z0-9_])")
    with open(v.DEV_ACCESS_LOG, errors="replace") as f:
        for line in f:
            if not rx.search(line):
                continue
            c = line.rstrip("\n").split("\t")
            try:
                ok = len(c) == 3 and c[1] in (JOB_CALLER, DEV_SCORER) and start <= mg.parse_time(c[0]) <= end
            except ValueError:
                ok = False
            if not ok:
                raise Refused(f"logs/dev_access.log names {run} outside its one look ({c[0][:25]}, {c[1][:60] if len(c) > 1 else '?'}): "
                              "another dev access; stop and ask")


def still_allowed() -> None:
    if mg.designation(VARIANT, mg.rule_status()["answers"]) != "CANDIDATE":
        raise Refused("the organizers' written answers no longer allow this model: stop and ask")


def exported_in_time(pins: dict) -> bool:
    run = pins.get("X2_RUN", TO_FILL)
    at = None if run == TO_FILL else mg.export_time(run)
    return at is not None and at <= EXPORT_BY


def prelook(recs: dict) -> dict:
    t = now()
    rec: dict = {"candidate": "X2", "phase": "prelook", "written_at": t, "reference": X, "plan": {"k4_latest": UPLOAD_BY}}
    late = t > UPLOAD_BY
    pins, p = check_pins("now", recs)
    if p:
        raise Refused("pins: " + "; ".join(p[:12]))
    if late or (t > EXPORT_BY and not exported_in_time(pins)):
        return {**rec, "pins": pins, "status": "ABANDONED", "why": (
            f"not decided by {mg.iso(UPLOAD_BY)}" if late else f"no export verified by {mg.iso(EXPORT_BY)}") + ": X2 is dropped, X stays"}
    pins, moe_pins, run = require("decide", recs)
    if "scoring" not in recs:
        raise Refused("no scoring.json: the scoring job (x2_gate.py begin) never started")
    name = run["run"]
    no_dev_trace(name)
    still_allowed()                                                       # what could refuse without a dev number of X2
    x_dev_numbers(pins)                                                   # refuses here, not after the one look
    xr = x_record(pins)
    S = Sides(moe_pins, name)
    m2, m1, p2, p1, n2, n1, c2, c1 = S.msv(name), S.msv(X), S.proxy(name), S.proxy(X), S.new(name), S.new(X), S.m1(name), S.m1(X)
    x_side_check(xr, S, [m1, *n1["sides"], p1], c1)
    for f in [f for s in (m2, *n2["sides"], p2) for f in s["files"]] + [c2["file"]]:
        if v.file_time(Path(f)) < run["export_time"]:
            raise Refused(f"{f} is older than X2's export: not made with these weights")
    keep = v.msv_keep(m1)
    ids1, _, rows = v.proxy_ids([v.fixed_file_pins()["V94_FREEZE_MANIFEST"]], moe_pins)
    if keep["excluded"] != xr["msv_id_ruling3"] or len(ids1) != xr["proxy_rows"]["pass1"]:
        raise Refused("the scored rows are not those of X's record")
    pf = ROOT / name / "package.txt"
    if not pf.is_file() or pf.read_text().strip() != str(Path(pins["X2_PACKAGE_DIR"]).resolve()):
        raise Refused(f"{pf} does not name the pinned package (score_x2.sh dryrun writes it)")
    x7 = mg.x7(VARIANT, name, Path(pf.read_text().strip()))
    bars = {"MSV_ID": bar_msv_id(m2, m1, keep), "MSV_NEW": bar_msv_new(n2["p1"], n1["p1"]),
            "PROXY": bar_proxy(p2["p1"], p1["p1"], [(i, 0) for i in ids1]), "COUNTING": bar_counting(c2["c"], c1["c"]),
            "FORMAT": bar_format(m2, [m2, *n2["sides"], p2], c2, xr["bars"]["X5"]["truncated"]), "DRY_RUNS": x7}
    failed = [k for k, b in bars.items() if not b["passed"]]
    census = x7["package"]["census"]
    rec.update(X=name, pins=pins, run=run, bars=bars, P={"active": census["active"], "total": census["total"]}, proxy_rows=rows,
               inputs={f"{s['run']} {s['set']}": s["files"] for s in (m2, m1, p2, p1, *n2["sides"], *n1["sides"])},
               m1_files={s["run"]: {"file": s["file"], "sha256": s["sha256"]} for s in (c2, c1)},
               judged_null_scored_0={f"{s['run']} {s['set']}": len(s["judged_null"]) for s in (m2, m1, p2, p1, *n2["sides"], *n1["sides"])},
               verdict_files=S.G.files, cache_conflicts=S.G.conflicts,
               slices_reported=v.m3_report(m2, m1, keep, p2, p1, [(i, 0) for i in ids1], n2, n1),
               status="NOT_PASSED" if failed else "LOOK_AUTHORIZED",
               why=f"failed before the dev look: {', '.join(failed)}; X stays the candidate" if failed else
                   f"every bar before the look passed: the one dev look of {name} is authorized, until {mg.iso(UPLOAD_BY)}")
    return rec


def authorized(recs: dict) -> dict:
    pre = recs.get("prelook")
    if not pre or pre.get("status") != "LOOK_AUTHORIZED":
        raise Refused(f"no authorized look (prelook: {pre.get('status') if pre else 'none'})")
    return pre


def x_dev_numbers(pins: dict) -> tuple[dict, dict, int]:
    """(its side, numbers, active parameters) of X's dev aggregate as its final record pins it, reproducing the record's S, count
    and parameters (reading 6). Prints and records nothing."""
    rec = v.load_json(pin_file(pins, "X_FINAL_RECORD"), "X's final record")
    d, x8 = (rec.get("dev") or {}).get(X) or {}, (rec.get("bars") or {}).get("X8") or {}
    if rec.get("status") != "PASSED" or rec.get("X") != X or not d or not x8:
        raise Refused("X's final record is not a PASSED record of X")
    f = Path(d["file"])
    if not f.is_file() or v.sha256_file(f) != d["sha256"]:
        raise Refused(f"{f} is not the aggregate X's final record pins")
    n, P = v.dev_numbers(f), int(x8["active"]["P_X"])
    if abs(float(mg.dec60(n["base"]) * mg.mult(P)) - x8["active"]["S_X"]) > 1e-9 or n["malformed"] != x8["c"]["X"] \
            or P != mg.EXPECTED[VARIANT]["active"]:
        raise Refused("X's aggregate does not reproduce the S, the malformed count or the parameters of its final record")
    return v.og_call("dev_side", X, f, v.og().FACT_JUDGE_VERSION), n, P


def final(recs: dict) -> dict:
    pre, t0 = authorized(recs), now()
    base = {"candidate": "X2", "phase": "final", "written_at": t0, "X": pre["X"], "reference": X, "prelook_sha256": pre["_sha256"],
            "pins": pre["pins"]}
    late = {"status": "ABANDONED", "why": f"not decided by {mg.iso(UPLOAD_BY)}: X2 is dropped, X stays"}
    if t0 > UPLOAD_BY:
        return {**base, **late}                                       # no dev number is read
    pins, _, run = require("decide", recs)
    still_allowed()
    name = run["run"]
    agg = v.DEV_SCORES / f"{name}{v.DEV_TAG}.json"
    if not agg.is_file():
        raise Refused(f"no dev aggregate {agg} (score_x2.sh decide takes the look)")
    lines = look_lines()
    s = [x for x in lines if x[1].startswith("MOE-DEV-LOOK-START ")]
    e = [x for x in lines if x[1].startswith("MOE-DEV-LOOK-END ")]
    if len(s) != 1 or len(e) != 1 or len(lines) != 2:
        raise Refused(f"logs/dev_access.log holds {len(s)} START and {len(e)} END lines of X2's look, not one each: stop and ask")
    (ts, start), (te, end), minute = s[0], e[0], dt.timedelta(seconds=60)
    if f" run={name} prelook_sha256={pre['_sha256']}" not in start or \
            f" run={name} rc=0 aggregate_sha256={v.sha256_file(agg)}" not in end:
        raise Refused("the look's lines do not name X2, this authorization, rc=0 and this aggregate")
    if not (mg.parse_time(pre["written_at"]) <= ts <= te and ts - minute <= v.file_time(agg) <= te + minute and ts <= UPLOAD_BY):
        raise Refused("the aggregate was not written during the logged look after the authorization")
    accesses_in_look(name, ts, te)
    x_side, n1, P1 = x_dev_numbers(pins)
    dev = {name: v.og_call("dev_side", name, agg, v.og().FACT_JUDGE_VERSION), X: x_side}
    v.og_call("same_dev_basis", dev[name], dev[X])
    code = v.og_call("dev_code_check", {"X2 vs X": [name, X]}, dev)
    n2 = v.dev_numbers(agg)
    bar = bar_dev(n2, n1, int(pre["P"]["active"]), P1)
    out = {**base, "written_at": now(), "dev": {name: n2, X: n1}, "dev_look": {"start": s[0], "end": e[0]}, "dev_code": code,
           "bars": {"DEV": bar}, "status": "PASSED" if bar["passed"] else "NOT_PASSED",
           "why": "every bar passed: X2 replaces X as the Track-3 candidate if it is uploaded by " + mg.iso(UPLOAD_BY)
                  if bar["passed"] else "failed at the dev look; X stays the candidate"}
    return {**out, **late} if out["written_at"] > UPLOAD_BY else out


# --- records and commands -------------------------------------------------------------------------------------------------
def write_once(p: Path, text: str) -> None:
    """A complete, read-only file under a new name; Refused if the name exists."""
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}")
    tmp.unlink(missing_ok=True)
    with open(tmp, "x") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp, 0o400)
    try:
        os.link(tmp, p)
    except FileExistsError:
        raise Refused(f"{p} exists: written once") from None
    finally:
        tmp.unlink()


def render(rec: dict, rules: str) -> str:
    L = [f"X2 GATE {rec['phase']}: {rec['status']} ({rec['why']})", f"at {rec['written_at']}; X2 {rec.get('X')}; reference {X}"]
    for k, b in (rec.get("bars") or {}).items():
        cells = [f"{n} {c['diff_points']:+.2f} (95% {c['ci95_points'][0]:+.2f}..{c['ci95_points'][1]:+.2f})"
                 for n, c in b.items() if isinstance(c, dict) and "diff_points" in c]
        if k == "FORMAT":
            cells = [f"parse {b['parse']}", f"truncated {b['truncated']} (X {b['truncated_X']})"]
        if k == "DRY_RUNS":
            cells = [f"{u}: {r.get('s_per_q_batched')} s per question, peak {r.get('peak_gib')} GiB" for u, r in b["dry_runs"].items()]
        if k == "DEV":
            cells = [f"S {b['a']['S_X2']:.4f} against {b['a']['S_X']:.4f}", f"without counting {b['b']['diff']:+.4f}",
                     f"malformed {b['c']['X2']} (bound {b['c']['bound']})"]
        L.append(f"{k}: {'PASS' if b['passed'] else 'FAIL'} [{b['bar']}] " + "; ".join(cells))
    return "\n".join([*L, "", f"RULES ({RULES_DOC} at {RULES_COMMIT}, verbatim)", rules, READING]) + "\n"


def record_out(rec: dict) -> int:
    rules = rules_text(RULES_COMMIT)
    rec["gate"] = {"file": str(REPO / GATE_REL), "sha256": v.sha256_file(Path(__file__).resolve()), "moe_gate_sha256": MOE_SHA256}
    rec["rules"] = {"doc": RULES_DOC, "commit": RULES_COMMIT, "sha256": v.sha256_text(rules)}
    rec["reading"] = READING
    out = mg.to_json(rec)
    txt = REC_DIR / f"{rec['phase']}.txt"
    txt.unlink(missing_ok=True)                  # left by a crash before the .json, which is the decision
    write_once(txt, render(out, rules))
    write_once(REC_DIR / f"{rec['phase']}.json", json.dumps(out, indent=1) + "\n")
    print(f"X2 GATE {rec['phase']}: {rec['status']}")
    for k, b in (rec.get("bars") or {}).items():
        print(f"  {k}: {'PASS' if b['passed'] else 'FAIL'}")
    print(f"  record: {REC_DIR / (rec['phase'] + '.json')}")
    return 0 if rec["status"] in ("LOOK_AUTHORIZED", "PASSED") else 10


def cmd_decide(a) -> int:
    with mg.GateLock():
        recs = records()
        if a.phase in recs or "final" in recs:
            raise Refused(f"X2's {a.phase} is recorded already ({REC_DIR}): X2 is decided once")
        return record_out((prelook if a.phase == "prelook" else final)(recs))


def cmd_begin(a) -> int:
    with mg.GateLock():
        recs = records()
        pins, _, run = require("score", recs)
        if "scoring" in recs:
            print("X2 scoring: begun already, with these pins")
            return 0
        if run["export_time"] > EXPORT_BY or now() > UPLOAD_BY:
            raise Refused("past the cutoff: no scoring; run decide --phase prelook, which records ABANDONED")
        write_once(REC_DIR / "scoring.json", json.dumps(mg.to_json({"written_at": now(), "pins": pins, "run": run}), indent=1) + "\n")
        print(f"X2 scoring: {run['run']} may be scored ({REC_DIR / 'scoring.json'})")
        return 0


def cmd_verify(a) -> int:
    recs = records()
    authorized(recs)
    if "final" in recs:
        raise Refused("X2 is decided already")
    no_dev_trace(require("decide", recs)[2]["run"])
    print("X2: the authorization stands")
    return 0


def cmd_check_pins(a) -> int:
    pins, _, run = require(a.for_, records())
    left = [k for k, x in pins.items() if x == TO_FILL]
    print(f"X2 PINS OK for {a.for_}" + (f"; run {run['run']}, export digest {run['export_digest'][:12]}.." if run else "") +
          (f"; still TO_FILL: {', '.join(left)}" if left else ""))
    return 0


def cmd_print_pins(a) -> int:
    pins, _ = v.parse_pins(PINS_FILE.read_text()) if PINS_FILE.is_file() else ({}, [])
    known = {**fixed_values(), "RULES_TEXT_SHA256": v.sha256_text(rules_text(RULES_COMMIT)),
             "GATE_SHA256": v.sha256_file(REPO / GATE_REL), "SCORE_JOB_SHA256": v.sha256_file(REPO / JOB_REL),
             **{k: f"{v.sha256_file(f)}  {f}" for k, f in FIXED_FILES.items()}}
    for k in SPECS:
        print(f"{k}={known.get(k, pins.get(k, TO_FILL))}")
    return 0


def cmd_plan(a) -> int:
    """score_moe.sh's mode_dryrun asks this for the run whose package it may load."""
    recs = records()
    ok = "scoring" in recs and "prelook" not in recs
    print(json.dumps({"ingredients_final": ok, "why": "" if ok else "X2's scoring has not begun, or X2's prelook is recorded",
                      VARIANT: {"exists": ok, "candidate": recs["scoring"]["pins"]["X2_RUN"] if ok else None}}))
    return 0


def cmd_status(a) -> int:
    recs = records()
    for n in ("scoring", "prelook", "final"):
        print(f"{n}: " + (f"{recs[n].get('status', 'begun')} at {recs[n]['written_at']}" if n in recs else "none"))
    print(f"look lines in logs/dev_access.log: {len(look_lines())}")
    return 0


def recipe_steps(meta: dict, env: dict) -> int:
    """ms-swift's step count for one pack per GPU and step; X's by the same rule: 20,251 // 4 x 2 = 10,124."""
    return int(meta["packs"] // len(env["GPUS"].split(",")) * num(env["EPOCHS"]))


def cmd_recipe_line(a) -> int:
    d = a.dir.resolve()
    env = chain_env(d / "x2.env")
    meta = v.load_json(Path(env["STORE"]) / "meta.json", "the stored values' description")
    r = {k: env[n] if RECIPE_KEYS[k] is str else num(env[n]) for k, (n, _) in SAME.items()}
    args = {**x_command(), "--dataset": env["DATA"], "--nproc_per_node": str(len(env["GPUS"].split(","))),
            "--external_plugins": str(d / "code" / PLUGIN), **{arg: env[n] for n, arg in SAME.values() if arg}}
    r |= {"steps": recipe_steps(meta, env), "k": meta["k"], "args": changes(args, x_command())}
    enc = lambda x: json.dumps(x) if not isinstance(x, Decimal) else str(x)  # noqa: E731
    print("X2-RECIPE: {" + ", ".join(f'"{k}": {enc(r[k])}' for k in RECIPE_KEYS) + "}")
    return 0


def cmd_prelaunch(a) -> int:
    d = a.dir.resolve()
    _, r = recipe(MAIN_REF)
    env, pinned = chain_check(d, r)
    if any(x not in (d / "code" / PLUGIN).read_text() for x in KD_PRINT):
        raise Refused("the plugin does not write the log line and the KL that scoring reads: fix this before the training")
    data = v94_rows(Path(env["DATA"]))
    if pinned.get(data["file"]) != data["sha256"]:
        raise Refused(f"{d}/PINS.files does not hold the training file {data['file']} with its sha256")
    store, notes = Path(env["STORE"]), []
    meta = v.load_json(store / "meta.json", "the stored values' description")
    if r["steps"] != recipe_steps(meta, env):
        raise Refused(f"the recipe has {r['steps']} steps, its packs, GPUs and epochs give {recipe_steps(meta, env)}")
    if (store / "coverage.json").is_file():
        store_check(store / "coverage.json", store / "meta.json", r, env, pinned, data)
    else:
        notes.append("the teacher pass is not finished: not checked")
    if a.teacher_check:
        teacher_check(a.teacher_check, x_record())
    else:
        notes.append("the teacher check was not given: not checked")
    if (CKPT / r["run"]).exists() or list(LOGS.glob(f"sft_{r['run']}.*")):
        raise Refused(f"{r['run']} has a checkpoint folder or a training log already")
    print("X2 prelaunch: OK" + "".join(f"; {n}" for n in notes))
    return 0


def cmd_digest(a) -> int:
    print(dir_digest(a.dir)[0])
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="X2 gate (module docstring)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("decide").add_argument("--phase", required=True, choices=("prelook", "final"))
    c = sub.add_parser("check-pins")
    c.add_argument("--for", dest="for_", choices=STAGES, default="now")
    p = sub.add_parser("pending")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    sub.add_parser("digest").add_argument("dir", type=Path)
    sub.add_parser("recipe-line").add_argument("dir", type=Path)
    p = sub.add_parser("prelaunch")
    p.add_argument("dir", type=Path)
    p.add_argument("--teacher-check", type=Path)
    for n in ("print-pins", "begin", "plan", "verify", "status"):
        sub.add_parser(n)
    a = ap.parse_args(argv)
    os.umask(0o077)
    os.chdir(REPO)                       # eval.* and data_engine.* are imported from this checkout
    phase = getattr(a, "phase", a.cmd)
    try:
        return {"decide": cmd_decide, "check-pins": cmd_check_pins, "pending": mg.cmd_pending, "digest": cmd_digest,
                "print-pins": cmd_print_pins, "recipe-line": cmd_recipe_line,
                "prelaunch": cmd_prelaunch, "begin": cmd_begin, "plan": cmd_plan, "verify": cmd_verify,
                "status": cmd_status}[a.cmd](a)
    except Refused as e:
        if a.cmd in ("decide", "begin", "verify"):
            mg.refusal("X2", phase, str(e))              # the record, and the message on stderr
        else:
            print(f"X2 GATE {phase}: REFUSED: {e}", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001 -- an error outside the checks: nothing is decided
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
