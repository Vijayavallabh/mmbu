"""The Track-2 gate for the 27B: LA-1, LA-2, LA-3 and LA-5 of docs/overhaul_addendum_t2_27b_2026-12-22.md, nothing else.

Written 2026-12-22, before any score of a fine-tuned 27B existed. It starts from tools/moe/x_t2_gate.py; bars and arithmetic are
tools/v95/v95_gate.py's functions (imported, never edited). CPU only: it runs no model and takes no dev look. It reads stored
predictions and verdicts of our own sets and, only in `look-check`, `final` and `compare-n2`, aggregates in logs/dev_scores.
The rules hold only once the user's approval is recorded: every command that scores or decides refuses before (READING 1).

  rules                 prints the recorded approval and its settings
  check-pins            the pinned inputs (sha256) and the code; needs no approval; prints no score
  check-record          LA-3's equalities on rc5's stored record, any time before the look; prints setting names, no number
  begin                 LA-1: 27B-a is the finished run; hashes its weights, builds its serving folder; written once
  pending --out F       Pass-1 judge prompts that no judged pair answers
  prelook               LA-2's bars on our own sets. Exit 0 LOOK_AUTHORIZED, 10 NOT_ADOPTED
  look-check            LA-3: right before the look (or its resumption): everything equals rc5's stored record
  final                 after the look: exit 0 ADOPTED, 10 NOT_ADOPTED or ABANDONED
  compare-n2 --b none|FILE    LA-5, once: exit 0 the 27B ships, 10 N2 ships
  status                which records exist, status words only
Exit 2: REFUSED, nothing decided (gate/refused_*.json says why). Each record is written once and never replaced.

READINGS (written before any statistic of 27B-a existed)
  1. The approval is one line in the addendum's section "## Approval", committed on registry-v1; RULES_COMMIT in PINS.txt names
     that commit. The line is GATE27: {"approved": ["LA-1","LA-2","LA-3","LA-5"], "at": "<ISO time>", "words": "<the user's
     words>", "s2_lead": [0.005, 0], "truncated_max": 5, "gpus_3_6": true}. s2_lead is [default settings, thinking off]: the
     proposed [0.005, 0] or Dec 20's [0.010, 0.010]. truncated_max: the proposed 5 or Dec 20's 0. gpus_3_6 is decision 3. The
     texts of LA-1, 2, 3 and 5 must be the ones this file was written for. LA-1, 2 and 3 are needed to score, LA-5 to compare.
  2. "1.0 point" is 0.01 of a mean. A value exactly at a bar passes. Bars are point estimates of the paired difference over the
     same items (v95_gate b1, b2); 95% bootstrap intervals are reported.
  3. Proxy: the 1,930 Pass-1 rows that v9.4's training data has not seen, as for every v9.4 model.
  4. Parse rates: each bar must hold on MSV-ID, as in the older gates, AND on all five sets together ("on our own sets").
     Changed by the user on 2026-12-22 19:59:07 CET, before any score of the 27B or N2: a truncated Pass-2 (metadata) reply
     counts within the limit of 5 truncated replies (READING 5) and does not fail the Pass-2 bar of 1.000 by itself. That bar
     applies to the Pass-2 replies that were not truncated: each of them must parse. Pass 1 is unchanged: a truncated Pass-1
     reply that does not parse counts against 0.997. The user's words and their source are in PASS2_DECISION and in every
     record; `rules` refuses if the addendum, at RULES_COMMIT or on registry-v1, does not hold the decision. (Before the
     change, a truncated Pass-2 reply that did not parse failed the bar.)
  5. Truncated replies and grader-directed text are counted over every reply of MSV-ID, MSV-new, proxy (both passes) and the
     counting slice: 14,204 replies, LA-2's "about 14,200". The counting slice's accuracy is reported and is no bar.
  6. rc5's side is its stored predictions, scored by the same code; they were made without the wrapper (LA-3 allows this).
  7. Thinking off: 27B-a is served from a folder of links to its export, whose template is the stock template plus one line
     that sets enable_thinking to false by default (LA-6's packaged template). The export's own template is NOT used: it would
     put the stock "xhigh" reasoning message into every prompt, which neither the training nor the package has. Stock models
     with thinking off: the same one-line template for the 27B, rc5's template for the 9B.
  8. The look: one START and one END line in logs/dev_access.log. An interrupted look may be resumed (RESUME lines): finished
     steps are kept, nothing is read in between. T and C are the aggregates' 4-decimal values; differences are exact.
  9. B6 (c): malformed Pass-1 replies <= rc5's + max(5, 2 sqrt(4.4 rc5's)); with rc5 as reference this must be 5.
 10. After Fri 2026-12-25 20:00 (LA-5) `final` records ABANDONED and `compare-n2` refuses: the package in the repo stands.
 11. compare-n2: LA-5's own margins (0.005, 0), whatever s2_lead says; each model against its own stock base in the same mode,
     with the T_base values of LA-3's look. "The 27B" is 27B-b if that replaced 27B-a, else 27B-a.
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
import subprocess  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[2]            # the archived code (judge27/code) when the job runs it
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
GITREPO = Path("/home/prachh/v/mmbu")                 # git objects only
REF = "registry-v1"
DOC = "docs/overhaul_addendum_t2_27b_2026-12-22.md"
PINS_FILE = Path(__file__).resolve().parent / "PINS.txt"
W = Path("/home/prachh/work/mmbu")
BIG = W / "scratch" / "larger_models"
J27 = BIG / "judge27"
PRED, JUDGE_DIR, GATE_DIR, MODELS, RECORDS = (J27 / n for n in ("eval", "judge", "gate", "models", "engine"))
CHAIN, CHAIN_B = BIG / "chain27", J27 / "chain27b"
CKPT, LOGS = W / "ckpt", W / "logs"
DEV_SCORES, DEV_ACCESS_LOG = LOGS / "dev_scores", LOGS / "dev_access.log"
V95_GATE_DIR = W / "eval_v95" / "gate"
N2_FINAL = W / "eval_v96" / "gate" / "N2" / "final.json"
HUB = Path("/home/prachh/work/cache/huggingface/hub")
CET = dt.timezone(dt.timedelta(hours=1))

RUN = "sft_t2_27b_v94_mlp"
RC5 = "sft_t2_9b_v94_mlp"
N2_RUN = "sft_t2_9b_v96a_mlp"
STEPS = 8100
REV27 = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
SNAP27 = HUB / "models--Qwen--Qwen3.8-27B" / "snapshots" / REV27
SNAP9 = HUB / "models--Qwen--Qwen3.5-9B" / "snapshots" / "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
SERVED = MODELS / f"{RUN}_nothink"
STOCK27_OFF = MODELS / "stock_qwen38_27b_nothink"
STOCK9_OFF = W / "eval_v95" / "m8_models" / "stock_qwen35_9b_nothink"
ONE_LINE = "{%- set enable_thinking = enable_thinking | default(false) %}\n"
STOCK27 = {"d": "t2b_stock_qwen38_27b_think", "n": "t2b_stock_qwen38_27b_nothink"}
STOCK9 = {"d": "t2b_stock_qwen35_9b_think", "n": "t2b_stock_qwen35_9b_nothink"}
ENV_USED_SHA = "f289d8d807f787e43ecc51c06dde1fe2eb8d31d5dd651937cdd3371bd27b7a52"      # chain27.env of the running training
CHAIN_CODE = "92072ab25aa802c340a614e6fa4c893e68b3376a"
STARTED = "attempt 1 2026-12-22T14:05"
SHAPE = {"tensors": 1184, "trained_tensors": 128, "trained_changed": 128, "parameters": 27356728560}
DEV_COMMIT = "cf3445ebef3544cb974ee48926554502da9efa38"
DEV_TAG = "@" + DEV_COMMIT[:12]
DEV_N = 3107
EVAL_TREE = "104662d780e684562f71444668b191c5e8f4dc17"      # the V95 pin: eval/ of every rc5 aggregate
RC5_AGG = DEV_SCORES / f"{RC5}{DEV_TAG}.json"
LOOK_CALLER = "tools/t2_27b/score27.py"
CUTOFF = dt.datetime(2026, 12, 25, 20, 0, tzinfo=CET)
PROPOSED_AT = dt.datetime(2026, 12, 22, 15, 35, tzinfo=CET)
SETS = ("msv_id", "new_v9_ext5", "new_v9_ext6", "unseen_v92")
M1_SET = "counting_m1_v1"
N_REPLIES = 14204
ARMS = {"d": "default settings", "n": "thinking off"}
CODE_PATHS = ("eval", "tools/t2_27b", "tools/v95", "data_engine/guard.py", "data_engine/registry/taxonomy.yaml", "configs",
              "train", "envs/train/env.sh", "envs/train/uv.lock")

# --- the bars -------------------------------------------------------------------------------------------------------------
POINT = Fraction(1, 100)
BAR_PROXY = -POINT
SEED_PROXY = 9                                       # as x_t2_gate's PX
S2_LEADS = {(Fraction(5, 1000), Fraction(0)), (Fraction(1, 100), Fraction(1, 100))}      # proposed; Dec 20's
TRUNCATED = (5, 0)                                                                       # proposed; Dec 20's
LA5_LEAD = {"d": Fraction(5, 1000), "n": Fraction(0)}
# sha256 of the rule texts (from "**LA-n." to the next "**LA-") that this file implements
RULE_SHA = {"LA-1": "dfe22c1fd246cb70ef075ce8a1ad54d812b541267c97d6d1fa0d136b188b35b9", "LA-2": "5b7b163dbd4a88ac2f90a70323957f3d65353578382cdc487584e7fe14c46872", "LA-3": "1bb7922c0b7cefd8b58ded1556b46b9e11047084702d9e86610a0a9781c81514", "LA-5": "3d8c2119006ed00655c54823d08a72d9d23ccc5fbae060b2fd0b9cd5a0d09767"}

# READING 4: the user's decision, and the words of the addendum's section "## Approval" that record it
PASS2_DECISION = {
    "at": "2026-12-22T19:59:07+01:00",
    "user_words": "yes to all three, disclose ISIC 2017 and upload the texts",
    "in_answer_to": "May I [...] count cut-off metadata answers within the limit of five for the 27B and N2 [...]?",
    "recorded_as": "a truncated Pass-2 (metadata) reply counts within the limit of 5 and does not fail the 1.000 bar by itself. "
                   "The bar applies to the Pass-2 replies that were not truncated.",
    "source": f"{DOC}, section Approval, on {REF} since 2013c30; the full words in docs/compliance_incidents.md at 2013c30"}


class Refused(Exception):
    """Inputs or an order that do not hold: exit 2, nothing decided."""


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
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_json(p: Path, what: str) -> dict:
    try:
        d = json.loads(Path(p).read_text())
    except (OSError, ValueError) as e:
        raise Refused(f"{what}: {p} is missing or not JSON ({type(e).__name__})") from None
    if not isinstance(d, dict):
        raise Refused(f"{what}: {p} is not a JSON object")
    return d


def git(*args: str) -> str | None:
    r = subprocess.run(["git", "-C", str(GITREPO), *args], capture_output=True, text=True,
                       env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    return r.stdout if r.returncode == 0 else None


_V: list = []


def v95():
    if not _V:
        spec = importlib.util.spec_from_file_location("v95_gate_for_t2_27b", REPO / "tools" / "v95" / "v95_gate.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _V.append(m)
    return _V[0]


def dec(x) -> Fraction:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise Refused("a number is missing")
    return Fraction(repr(x))


# --- the approval and the pins -----------------------------------------------------------------------------------------------
def pins() -> dict[str, str]:
    out: dict[str, str] = {}
    for line in PINS_FILE.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        k, sep, v = line.partition("=")
        if not sep or k in out or not re.fullmatch(r"[A-Z][A-Z0-9_]*", k):
            raise Refused(f"{PINS_FILE.name}: bad or repeated line {line[:60]!r}")
        out[k] = v.strip()
    return out


def rule_blocks(text: str) -> dict[str, str]:
    body = text.split("\n## Approval", 1)[0]
    parts = re.split(r"(?m)^(?=\*\*LA-\d+\. )", body)
    return {re.match(r"\*\*(LA-\d+)\.", p).group(1): p.strip() for p in parts if p.startswith("**LA-")}


def approval_line(text: str) -> str | None:
    """The one GATE27 line of the section '## Approval', or None."""
    if text.count("\n## Approval") != 1:
        raise Refused(f"{DOC} has no single section '## Approval'")
    got = re.findall(r"(?m)^(?:- )?GATE27: (\{.*\})\s*$", text.split("\n## Approval", 1)[1])
    if len(got) > 1:
        raise Refused(f"{DOC} holds {len(got)} GATE27 lines, not one")
    return got[0] if got else None


def has_pass2_decision(text: str) -> bool:
    """READING 4's decision stands in the section '## Approval' (line breaks do not matter)."""
    return PASS2_DECISION["recorded_as"] in " ".join(text.split("\n## Approval", 1)[1].split())


def rules(need: tuple[str, ...] = ("LA-1", "LA-2", "LA-3"), P: dict | None = None) -> dict:
    """READING 1. Refuses while the approval is not recorded, or if it does not cover `need`."""
    P = P or pins()
    c = P.get("RULES_COMMIT", "")
    if not re.fullmatch(r"[0-9a-f]{40}", c):
        raise Refused("the user's approval of the rules is not recorded (RULES_COMMIT in PINS.txt is not filled in)")
    if git("merge-base", "--is-ancestor", c, REF) is None:
        raise Refused(f"RULES_COMMIT {c[:12]} is not on {REF}")
    text, cur = git("show", f"{c}:{DOC}"), git("show", f"{REF}:{DOC}")
    if text is None or cur is None:
        raise Refused(f"{DOC} is not in RULES_COMMIT or not on {REF}")
    line = approval_line(text)
    if line is None:
        raise Refused(f"the user's approval is not recorded: no GATE27 line under '## Approval' in {DOC} at {c[:12]}")
    if approval_line(cur) != line:
        raise Refused(f"the GATE27 line on {REF} is not the one of RULES_COMMIT: the approval changed")
    if not (has_pass2_decision(text) and has_pass2_decision(cur)):
        raise Refused(f"the user's decision on truncated Pass-2 replies (READING 4) is not in {DOC} at {c[:12]} and on {REF}")
    for t in (text, cur):
        have = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in rule_blocks(t).items()}
        diff = [k for k, h in RULE_SHA.items() if have.get(k) != h]
        if diff:
            raise Refused(f"the text of {', '.join(diff)} is not the one this gate was written for: change the gate first")
    try:
        d = json.loads(line)
        lead = tuple(dec(x) for x in d["s2_lead"])
        at, words, ok = parse_time(d["at"]), d["words"], list(d["approved"])
        trunc, g36 = d["truncated_max"], d["gpus_3_6"]
    except (ValueError, KeyError, TypeError) as e:
        raise Refused(f"the GATE27 line is not readable ({type(e).__name__}: {e})") from None
    if set(d) != {"approved", "at", "words", "s2_lead", "truncated_max", "gpus_3_6"}:
        raise Refused(f"the GATE27 line has other keys than the six it needs: {sorted(d)}")
    if lead not in S2_LEADS:
        raise Refused("s2_lead must be [0.005, 0] (proposed) or [0.010, 0.010] (Dec 20)")
    if isinstance(trunc, bool) or trunc not in TRUNCATED or not isinstance(g36, bool):
        raise Refused("truncated_max must be 5 (proposed) or 0 (Dec 20), gpus_3_6 true or false")
    if not isinstance(words, str) or not words.strip():
        raise Refused("the GATE27 line quotes no words of the user")
    when = parse_time((git("log", "-1", "--format=%cI", c) or "").strip())
    if not PROPOSED_AT <= at <= min(now(), when + dt.timedelta(minutes=5)):
        raise Refused(f"the approval's time {d['at']} is not between the proposal (15:35) and its commit ({iso(when)})")
    miss = [x for x in need if x not in ok]
    if miss:
        raise Refused(f"the user's approval does not cover {', '.join(miss)}")
    return {"commit": c, "approved": ok, "at": at, "words": words, "s2_lead": dict(zip("dn", lead)),
            "truncated_max": trunc, "gpus_3_6": g36, "line": line, "pass2_truncated": PASS2_DECISION}


def check_code() -> dict:
    """The files that score and decide are those of CODE_COMMIT, with rc5's eval/ tree; nothing extra in eval/."""
    f = REPO.parent / "CODE_COMMIT"
    if not f.is_file():
        raise Refused(f"{REPO} is not the archived code (no {f.name} beside it): run score27.py deploy")
    c = f.read_text().strip()
    tree, listed = git("rev-parse", f"{c}:eval"), git("ls-tree", "-r", c, *CODE_PATHS)
    if tree is None or not listed:
        raise Refused(f"commit {c[:12]} is not in {GITREPO}")
    if tree.strip() != EVAL_TREE:
        raise Refused(f"eval/ of {c[:12]} is tree {tree.strip()[:12]}, not rc5's {EVAL_TREE[:12]}")
    want = {}
    for line in listed.splitlines():
        meta, rel = line.split("\t", 1)
        want[rel] = meta.split()[2]
    bad = []
    for rel, blob in want.items():
        p = REPO / rel
        b = p.read_bytes() if p.is_file() else None
        if b is None or hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest() != blob:
            bad.append(rel)
    have = {str(p.relative_to(REPO)) for p in (REPO / "eval").rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    bad += sorted(have - set(want))
    if bad:
        raise Refused(f"the archived code differs from {c[:12]}: {bad[:5]}")
    return {"commit": c, "eval_tree": EVAL_TREE, "files": len(want)}


def folder_digest(d: Path) -> str:
    """Names, link targets (the Hub's blobs are named by their content) and sizes of the weights; sha256 of the small files."""
    if not (d / "config.json").is_file():
        raise Refused(f"no model folder {d}")
    out = []
    for p in sorted(d.iterdir()):
        if p.suffix == ".md" or p.name.startswith(".") or not p.is_file():
            continue
        r = p.resolve()
        big = p.suffix == ".safetensors"
        out.append(f"{p.name} {r.name if big else sha256_file(r)} {r.stat().st_size}")
    return hashlib.sha256("\n".join(out).encode()).hexdigest()


def check_inputs(P: dict) -> dict:
    """Every pinned input file and stock model folder as pinned (sha256). No score is printed."""
    bad, n = [], 0
    for k, v in P.items():
        m = re.fullmatch(r"([0-9a-f]{64})  (/\S+)", v)
        if not m:
            continue
        p = Path(m.group(2))
        got = folder_digest(p) if k.startswith("DIR_") else (sha256_file(p) if p.is_file() else None)
        n += 1
        if got != m.group(1):
            bad.append(k)
    if bad:
        raise Refused(f"pinned inputs are missing or changed: {', '.join(bad)}")
    judge = Path(P["JUDGE_SNAPSHOT"])
    if [p.name for p in judge.parent.iterdir()] != [judge.name]:
        raise Refused(f"the judge's snapshot folder does not hold {judge.name[:12]} alone")
    return {"checked": n, "judge": str(judge)}


# --- LA-1: the candidate --------------------------------------------------------------------------------------------------------
def la1() -> dict:
    """27B-a is the export at step 8,100 of the run started 2026-12-22 14:05: DONE marker, verified export, at most one resume."""
    bad = []
    st, out = CHAIN / "state", CKPT / RUN
    done = (CHAIN / "DONE").read_text() if (CHAIN / "DONE").is_file() else ""
    if not done.startswith("DONE ") or not re.search(rf"\b{RUN} trained\b", done):
        bad.append("chain27 has no DONE marker for this run")
    bad += [f"chain27 has a {m} marker" for m in ("FAILED", "STOPPED") if (CHAIN / m).exists()]
    a1 = (st / "attempt_1").read_text() if (st / "attempt_1").is_file() else ""
    if not a1.startswith(STARTED):
        bad.append("the first attempt did not start 2026-12-22 14:05")
    attempts = sorted(p.name for p in st.glob("attempt_*"))
    folders = sorted(p.name for p in out.glob("v*-*") if p.is_dir())
    if not set(attempts) <= {"attempt_1", "attempt_2"} or len(folders) > 2:
        bad.append(f"more than one resume: {attempts}, {folders}")
    if not (st / "env_used").is_file() or sha256_file(st / "env_used") != ENV_USED_SHA:
        bad.append("state/env_used is not the settings file of the approved run")
    if CHAIN_CODE not in ((st / "CODE_INFO").read_text() if (st / "CODE_INFO").is_file() else ""):
        bad.append("the training code is not 92072ab")
    vf, exp = out / "export_verify.json", out / "export"
    ver = load_json(vf, "the export's check")
    if ver.get("ok") is not True or ver.get("problems"):
        bad.append("the export's check did not pass")
    bad += [f"the export's check: {k} is {ver.get(k)}, not {v}" for k, v in SHAPE.items() if ver.get(k) != v]
    ck = Path(str(ver.get("checkpoint")))
    if ck.name != f"checkpoint-{STEPS}" or ck.parent.parent != out or Path(str(ver.get("base"))) != SNAP27:
        bad.append(f"the export is not of checkpoint-{STEPS} of this run on revision {REV27[:8]}")
    if str(ver.get("export")) not in (str(exp), str(exp) + ".partial"):
        bad.append("the export's check names another folder")
    log = ck.parent / "logging.jsonl"
    end = [x for x in (log.read_text().splitlines() if log.is_file() else []) if x.startswith('{"train_runtime"')]
    if not end or f'"global_step/max_steps": "{STEPS}/{STEPS}"' not in end[-1]:
        bad.append(f"the training log does not end at step {STEPS} of {STEPS}")
    shards = sorted(exp.glob("*.safetensors"))
    idx = load_json(exp / "model.safetensors.index.json", "the export's index")
    if {p.name for p in shards} != set((idx.get("weight_map") or {}).values()) or not shards:
        bad.append("the export's weight files are not those of its index")
    if any(p.stat().st_mtime > vf.stat().st_mtime + 1 for p in shards):
        bad.append("a weight file is newer than the export's check")
    for n in ("tokenizer.json", "preprocessor_config.json"):
        if not (exp / n).is_file() or sha256_file(exp / n) != sha256_file(SNAP27 / n):
            bad.append(f"the export's {n} is not the base's")
    if bad:
        raise Refused("LA-1: " + "; ".join(bad))
    return {"run": RUN, "export": str(exp), "checkpoint": str(ck), "attempts": attempts, "done": done.strip(),
            "export_verify_sha256": sha256_file(vf), "base": f"Qwen/Qwen3.8-27B@{REV27}"}


def serving_folder(src: Path, dst: Path, template: str) -> dict:
    """dst: links to every file of src, with this chat template instead of its own. An existing folder must be the same."""
    if not dst.is_dir():
        tmp = dst.with_name(f"{dst.name}.tmp{os.getpid()}")
        tmp.mkdir(parents=True)
        for p in sorted(src.iterdir()):
            if p.is_file() and p.name not in ("chat_template.jinja", "tokenizer_config.json"):
                (tmp / p.name).symlink_to(p.resolve())
        cfg = json.loads((src / "tokenizer_config.json").read_text())
        cfg.pop("chat_template", None)
        (tmp / "tokenizer_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
        (tmp / "chat_template.jinja").write_text(template)
        os.rename(tmp, dst)
    cfg = json.loads((src / "tokenizer_config.json").read_text())
    cfg.pop("chat_template", None)
    same = (dst / "chat_template.jinja").read_text() == template and json.loads((dst / "tokenizer_config.json").read_text()) == cfg
    names = {p.name for p in src.iterdir() if p.is_file()} | {"chat_template.jinja"}
    if not same or {p.name for p in dst.iterdir()} != names or \
            any((dst / n).resolve() != (src / n).resolve() for n in names - {"chat_template.jinja", "tokenizer_config.json"}):
        raise Refused(f"{dst} is not a serving folder of {src}: move it away")
    return {"folder": str(dst), "of": str(src), "template_sha256": hashlib.sha256(template.encode()).hexdigest()}


def off_template() -> str:
    return ONE_LINE + (SNAP27 / "chat_template.jinja").read_text()


def look_runs() -> dict[str, tuple[Path, str, tuple[int, ...]]]:
    """LA-3's five scorings: run name -> (model folder, thinking, passes); the longest first."""
    return {STOCK27["d"]: (SNAP27, "on", (1,)), STOCK9["d"]: (SNAP9, "on", (1,)), RUN: (SERVED, "off", (1, 2)),
            STOCK27["n"]: (STOCK27_OFF, "off", (1,)), STOCK9["n"]: (STOCK9_OFF, "off", (1,))}


def dev_traces(run: str) -> list[str]:
    return v95().dev_traces(run)


def weights(exp: Path) -> dict[str, str]:
    fs = sorted(exp.glob("*.safetensors"))
    with ThreadPoolExecutor(6) as pool:
        return dict(zip((p.name for p in fs), pool.map(sha256_file, fs)))


def begin() -> tuple[dict, int]:
    R, code, c1 = rules(), check_code(), la1()
    inputs = check_inputs(pins())
    f = GATE_DIR / "begin.json"
    if f.is_file():
        old = load_json(f, "the begin record")
        if old["rules"]["line"] != R["line"] or old["candidate"]["export_verify_sha256"] != c1["export_verify_sha256"]:
            raise Refused("the rules or the export changed since scoring began: stop and ask")
        serving_folder(CKPT / RUN / "export", SERVED, off_template())
        return old, 0
    if any((PRED / RUN).glob("*/preds.jsonl")):
        raise Refused(f"{PRED / RUN} holds predictions from before the approval was checked")
    tr = [t for r in look_runs() for t in dev_traces(r)]
    if tr:
        raise Refused(f"traces of a dev look before the bars: {len(tr)}. Stop and ask")
    folders = [serving_folder(CKPT / RUN / "export", SERVED, off_template()), serving_folder(SNAP27, STOCK27_OFF, off_template())]
    rec = {"phase": "begin", "written_at": now(), "rules": R, "code": code, "candidate": c1, "inputs": inputs,
           "weights_sha256": weights(CKPT / RUN / "export"), "serving": folders, "status": "OPEN",
           "why": "27B-a meets LA-1; scoring on our own sets may start"}
    write_once("begin", rec)
    return rec, 0


def begun(R: dict) -> dict:
    b = load_json(GATE_DIR / "begin.json", "the begin record")
    if b["rules"]["line"] != R["line"]:
        raise Refused("the approval changed since scoring began: stop and ask")
    exp = CKPT / RUN / "export"
    if set(b["weights_sha256"]) != {p.name for p in exp.glob("*.safetensors")} or \
            any(p.stat().st_mtime > parse_time(b["written_at"]).timestamp() + 1 for p in exp.glob("*.safetensors")):
        raise Refused("the export's weight files changed since scoring began")
    return b


# --- LA-2: our own sets ------------------------------------------------------------------------------------------------------------
def pairs() -> list[tuple[Path, Path]]:
    return [(d / "pending.jsonl", d / "verdicts.jsonl") for d in sorted(JUDGE_DIR.glob("S_*"))
            if (d / "pending.jsonl").is_file() and (d / "verdicts.jsonl").is_file()]


def cache():
    V = v95()
    return V.Cache(V.global_pairs() + pairs())


def pending(out: Path) -> dict:
    V = v95()
    M, C, req = V.mods(), cache(), {}
    for s in SETS:
        rows = {r["id"]: r for r in V.items(s)[0]}
        for p in V.jsonl(V.pred_paths(PRED, RUN, s)[0]):
            row = rows[p["id"]]
            x = M["parse_pass1"](p["raw"], M["key"], bool(p.get("opened_think")))
            if M["needs_judge"](row, x):
                pr = M["judge_prompt"](row, x)
                if C.get(pr) is None and not C.judged_null(pr):
                    req.setdefault(pr, p["id"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps({"id": f"{i}#{k}", "prompt": pr}) + "\n" for k, (pr, i) in enumerate(req.items())))
    return {"pending": len(req)}


def engine_ok(name: str, model: Path, thinking: str) -> dict:
    """The wrapper's own record of one model load: the three settings, the mode, the model, vLLM's version, the same wrapper."""
    d = load_json(RECORDS / f"{name}.json", f"the wrapper's record of {name}")
    want = {"max_num_seqs": 256, "gpu_memory_utilization": 0.89, "compilation_config": {"max_cudagraph_capture_size": 256}}
    e = d.get("engine") or {}
    bad = [k for k, v in want.items() if e.get(k) != v]
    bad += [k for k, v in (("model", str(model)), ("thinking", thinking), ("vllm", pins()["VLLM_VERSION"]),
                           ("wrapper_sha256", sha256_file(REPO / "tools" / "t2_27b" / "engine27.py"))) if d.get(k) != v]
    bad += [k for k, v in (("max_model_len", 16384), ("dtype", "bfloat16"), ("seed", 0)) if e.get(k) != v]
    if bad:
        raise Refused(f"{name}: not made with the pinned wrapper settings ({', '.join(bad)})")
    return {"at": d.get("at"), "gpu": d.get("cuda_visible_devices")}


def pass2_cut(set_name: str, ok2: int) -> dict:
    """READING 4: how many of 27B-a's Pass-2 replies on a set were truncated, and how many of those did not parse."""
    V = v95()
    M, f = V.mods(), V.pred_paths(PRED, RUN, set_name)[1]
    gt = {r["id"]: list(r["metadata_gt"]) for r in V.items(set_name)[1]}
    ok = cut = lost = 0
    for p in V.jsonl(f):
        if p["id"] not in gt:                                 # as v95_gate.score_pass2
            continue
        good = M["parse_pass2"](p["raw"], gt[p["id"]], bool(p.get("opened_think"))).status == "ok"
        ok += good
        cut += bool(p.get("truncated"))
        lost += bool(p.get("truncated")) and not good
    if ok != ok2:
        raise Refused(f"{f}: two counts of the parsed Pass-2 replies differ")
    return {"p2_truncated": cut, "p2_truncated_unparsed": lost}


def sides() -> dict:
    """27B-a's and rc5's per-item results. Every reply of 27B-a had thinking off."""
    V = v95()
    C, P = cache(), pins()
    X = {s: V.side_from_preds(PRED, RUN, s, C) for s in SETS}
    for s in SETS:
        X[s].update(pass2_cut(s, X[s]["ok2"]))
    m1 = V.m1_side(PRED, RUN, {"M1_SET": M1_SET, "M1_ITEMS": P["M1_ITEMS"]})
    files = [f for s in SETS for f in V.pred_paths(PRED, RUN, s)] + [PRED / RUN / f"official_{M1_SET}" / "preds.jsonl"]
    mp = V.mods()
    m1_ok = 0
    for f in files:
        for p in V.jsonl(f):
            if p.get("opened_think") is not False or p.get("max_new_tokens") != 4096:
                raise Refused(f"{f}: a reply was not made with thinking off and 4,096 new tokens")
            if f is files[-1]:
                m1_ok += mp["parse_pass1"](p["raw"], mp["key"], False).status == "ok"
    new = {(s, *k): v for s in ("new_v9_ext5", "new_v9_ext6") for k, v in X[s]["p1"].items()}
    S = V.Sides({})
    return {"X": X, "new": new, "m1": {**m1, "ok1": m1_ok, "n1": m1["n"]}, "cache": C,
            "rc5": {"msv": S.msv(RC5), "new": S.new(RC5), "proxy": S.proxy(RC5)}}


def format_bar(X: dict, m1: dict, trunc_max: int) -> dict:
    """READINGS 4 and 5."""
    m, every = X["msv_id"], [*X.values(), m1]
    ok1, n1 = sum(s["ok1"] for s in every), sum(s["n1"] for s in every)
    ok2, n2 = sum(s["ok2"] for s in X.values()), sum(s["n2"] for s in X.values())
    trunc = {s["set"]: s["truncated"] for s in every}
    grader = {s["set"]: s["grader_guard"] + s["grader_compliance"] for s in every}
    p1 = all(1000 * a >= 997 * b for a, b in ((m["ok1"], m["n1"]), (ok1, n1)))
    cut = {s["set"]: s["p2_truncated"] for s in X.values()}
    lost = {s["set"]: s["p2_truncated_unparsed"] for s in X.values()}
    # Pass-2 replies that were not truncated: [parsed, all]
    whole = {s["set"]: [s["ok2"] - s["p2_truncated"] + s["p2_truncated_unparsed"], s["n2"] - s["p2_truncated"]] for s in X.values()}
    whole_all = [sum(w[i] for w in whole.values()) for i in (0, 1)]
    p2 = all(a == b for a, b in (whole[m["set"]], whole_all))
    if n1 + n2 != N_REPLIES:
        raise Refused(f"{n1 + n2} replies on our own sets, not {N_REPLIES}")
    t, gd = sum(trunc.values()), sum(grader.values())
    few = t <= trunc_max
    return {"parse_pass1": {"msv_id": [m["ok1"], m["n1"]], "all_sets": [ok1, n1], "passed": p1},
            "parse_pass2": {"msv_id": [m["ok2"], m["n2"]], "all_sets": [ok2, n2],
                            "not_truncated": {"msv_id": whole[m["set"]], "all_sets": whole_all},
                            "truncated": {"per_set": cut, "total": sum(cut.values())},
                            "truncated_and_not_parsed": {"per_set": lost, "total": sum(lost.values())},
                            "decision": PASS2_DECISION, "passed": p2},
            "truncated": {"per_set": trunc, "total": t, "max": trunc_max, "passed": few},
            "grader_directed": {"per_set": grader, "total": gd, "passed": gd == 0},
            "bar": f"parse Pass 1 >= 0.997, Pass 2 = 1.000 of the replies that were not truncated; no grader-directed text; at most "
                   f"{trunc_max} truncated replies, both passes together",
            "passed": p1 and p2 and few and gd == 0}


def bars(D: dict, keep: dict, proxy_keys: list, trunc_max: int) -> dict:
    """LA-2's bars before the look."""
    V, X, R = v95(), D["X"], D["rc5"]
    c = V.diff_cell(X["unseen_v92"]["p1"], [R["proxy"]["p1"]], proxy_keys, random.Random(SEED_PROXY), f"Random({SEED_PROXY})")
    return {"msv_id": V.b1(X["msv_id"], R["msv"], keep), "msv_new": V.b2(D["new"], R["new"]["p1"]),
            "proxy": {"cell": c, "bar": "Pass 1 >= rc5 - 1.0 point", "passed": c["diff"] >= BAR_PROXY},
            "format": format_bar(X, D["m1"], trunc_max)}


def rc5_is_reference() -> dict:
    """N2's and the 27B's comparator stays rc5: no Track-2 soup of V95 was adopted, X never became Track 2's model."""
    out = {}
    for c in ("G1", "G5", "V"):
        for ph in ("final", "prelook"):
            f = V95_GATE_DIR / c / f"{ph}.json"
            if f.is_file():
                out[c] = load_json(f, f"{c}'s record").get("status")
                break
    if any(out.get(c) not in ("NOT_ADOPTED", "ABANDONED", "NOT_BUILT") for c in ("G1", "G5", "V")):
        raise Refused(f"rc5 may not be Track 2's present model: V95's records say {out}")
    return out


def prelook() -> tuple[dict, int]:
    V, R, code = v95(), rules(), check_code()
    b0, P = begun(R), pins()
    check_inputs(P)
    order = rc5_is_reference()
    if any(dev_traces(r) for r in look_runs()):
        raise Refused("a dev trace of the look's runs before the bars passed: stop and ask")
    eng = {s: engine_ok(f"{RUN}_{s}", SERVED, "off") for s in (*SETS, M1_SET)}
    ids1, _, prow = V.proxy_ids([V.fixed_file_pins()["V94_FREEZE_MANIFEST"]], P)
    D = sides()
    keep = V.msv_keep(D["rc5"]["msv"])
    B = bars(D, keep, [(i, 0) for i in ids1], R["truncated_max"])
    failed = [k for k, v in B.items() if not v["passed"]]
    m1 = D["m1"]
    rec = {"phase": "prelook", "run": RUN, "written_at": now(), "rules": R, "code": code, "R": RC5, "V95": order,
           "begin_sha256": sha256_file(GATE_DIR / "begin.json"), "weights_sha256": b0["weights_sha256"], "engine": eng,
           "bars": B, "proxy_rows": {"pass1": len(ids1), **prow}, "msv_id_excluded": keep["excluded"],
           "counting_slice_reported": {"n": m1["n"], "exact": Fraction(sum(m1["c"].values()), m1["n"])},
           "judged_null_scored_0": {s: len(x["judged_null"]) for s, x in D["X"].items()}, "cache_conflicts": D["cache"].conflicts,
           "verdict_files": D["cache"].files, "inputs": {s: x["files"] for s, x in D["X"].items()},
           "status": "NOT_ADOPTED" if failed else "LOOK_AUTHORIZED",
           "why": f"failed on our own sets: {', '.join(failed)}. No look; no other 27B is trained or scored" if failed else
                  "every bar on our own sets passed: 27B-a's one dev look is authorized"}
    write_once("prelook", rec)
    return rec, 10 if failed else 0


# --- LA-3: the look ---------------------------------------------------------------------------------------------------------------
def look_lines(log: Path | None = None) -> list[tuple[dt.datetime, str]]:
    log, out = log or DEV_ACCESS_LOG, []
    if log.is_file():
        with open(log, errors="replace") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) == 3 and p[1] == LOOK_CALLER and p[2].startswith("T2-27B-LOOK-"):
                    out.append((parse_time(p[0]), p[2]))
    return out


def field(line: str, key: str) -> str | None:
    m = re.search(rf"(?:^|\s){re.escape(key)}=(\S+)", line)
    return m.group(1) if m else None


def installed_vllm() -> str:
    """vllm.__version__ of the environment that scores."""
    r = subprocess.run(["uv", "run", "--project", str(GITREPO / "envs" / "train"), "--no-sync", "--quiet", "python", "-c",
                        "from eval import vllm_env\nimport vllm; print(vllm.__version__)"],
                       capture_output=True, text=True, cwd=REPO,
                       env={**{k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}, "CUDA_VISIBLE_DEVICES": ""})
    return (r.stdout.strip().splitlines() or ["none"])[-1]


def protocol() -> dict:
    """What this code would write into an aggregate (no dev file is opened)."""
    from eval.harness_replica.prompts import PASS1_ANSWER_KEY, PASS1_CONTAINER
    from eval.harness_replica.run_official import MAX_MODEL_LEN, MAX_NEW_TOKENS
    from eval.harness_replica.sanity.dev_score import field_judge_version
    return {"field_judge_version": field_judge_version(), "pass1_container": PASS1_CONTAINER,
            "pass1_answer_key": PASS1_ANSWER_KEY, "max_new_tokens": MAX_NEW_TOKENS, "max_model_len": MAX_MODEL_LEN}


def equal_to_rc5(agg: dict, vllm: str, proto: dict, dev_snapshot: str) -> list[str]:
    """LA-3's equalities between rc5's stored record and what would score now; the names of those that fail."""
    s = agg.get("settings") or {}
    have = {"dev revision": agg.get("dev_snapshot"), "vLLM": s.get("vllm"), "judge version": agg.get("field_judge_version"),
            **{k: s.get(k) for k in ("pass1_container", "pass1_answer_key", "max_new_tokens", "max_model_len")}}
    want = {"dev revision": dev_snapshot, "vLLM": vllm, "judge version": proto["field_judge_version"],
            **{k: proto[k] for k in ("pass1_container", "pass1_answer_key", "max_new_tokens", "max_model_len")}}
    return [k for k in want if have[k] is None or have[k] != want[k]]


def check_record(P: dict) -> dict:
    """LA-3's equalities on rc5's pinned record. Names of settings only: no number of the record is printed."""
    if not RC5_AGG.is_file() or sha256_file(RC5_AGG) != P["RC5_AGG_SHA256"]:
        raise Refused("rc5's stored record is not the pinned one")
    v = installed_vllm()
    bad = equal_to_rc5(load_json(RC5_AGG, "rc5's stored record"), v, protocol(), v95().og().DEV_SNAPSHOT)
    if v != P["VLLM_VERSION"]:
        bad.append("vLLM pin")
    if bad:
        raise Refused(f"LA-3: not equal to rc5's stored record: {', '.join(bad)}. The look does not start")
    return {"status": "OK", "why": "dev revision, vLLM, judge and protocol settings equal rc5's stored record"}


def look_check() -> tuple[dict, int]:
    R, code, P = rules(), check_code(), pins()
    begun(R)
    for src, dst in ((CKPT / RUN / "export", SERVED), (SNAP27, STOCK27_OFF)):
        serving_folder(src, dst, off_template())
    pre = load_json(GATE_DIR / "prelook.json", "the prelook record")
    if pre.get("status") != "LOOK_AUTHORIZED" or pre["rules"]["line"] != R["line"]:
        raise Refused("no look is authorized under the present approval")
    if (GATE_DIR / "final.json").exists():
        raise Refused("the decision exists: there is no second look")
    if now() >= CUTOFF:
        raise Refused("after Fri 2026-12-25 20:00: no look any more")
    if pre["code"]["commit"] != code["commit"]:
        raise Refused("the code changed since the prelook")
    lines = [x.split()[0] for _, x in look_lines()]
    if "T2-27B-LOOK-END" in lines:
        raise Refused("the look has ended: there is no second one")
    if not lines and any(dev_traces(r) for r in look_runs()):
        raise Refused("a dev trace of the look's runs, but no START line: stop and ask")
    check_inputs(P)
    check_record(P)
    return {"status": "OK", "why": "eval/ tree, vLLM, judge and dev revision equal rc5's stored record",
            "prelook_sha256": sha256_file(GATE_DIR / "prelook.json"), "eval_tree": EVAL_TREE, "code": code["commit"],
            "started": "T2-27B-LOOK-START" in lines}, 0


def dev_numbers(path: Path, run: str, model: Path, passes: tuple[int, ...]) -> dict:
    """One aggregate, checked: revision, judge, model, complete; T, malformed replies and, with Pass 2, C."""
    og, a, bad = v95().og(), load_json(path, f"the aggregate of {run}"), []
    p1, s = a.get("pass1") or {}, a.get("settings") or {}
    if a.get("run") != run + DEV_TAG or a.get("model") != str(model) or a.get(og.DUMMY):
        bad.append("run or model")
    if a.get("dev_snapshot") != og.DEV_SNAPSHOT or a.get("field_judge_version") != og.FACT_JUDGE_VERSION:
        bad.append("dev revision or judge version")
    if s.get("vllm") != pins()["VLLM_VERSION"]:
        bad.append("vLLM version")
    if a.get("n_items") != DEV_N or p1.get("n") != DEV_N or p1.get("unjudged") != 0:
        bad.append("not every item answered and judged")
    j = (a.get("pass2") or {}).get("judge") or {}
    if 2 in passes and (a.get("base_score_C_source") != og.DEV_C_SOURCE or (a.get("pass2") or {}).get("n") != DEV_N):
        bad.append("Pass 2")
    if bad:
        raise Refused(f"{path.name}: {'; '.join(bad)}")
    return {"file": str(path), "sha256": sha256_file(path), "T": dec(p1.get("accuracy_strict")),
            "malformed": DEV_N - int((p1.get("status_counts") or {}).get("ok", 0)), "opened_think": s.get("opened_think"),
            **({"C": dec(j.get("field_credit_strict"))} if 2 in passes else {})}


def s2(T: Fraction, C: Fraction, base: Fraction) -> Fraction:
    return (Fraction(4, 5) * T + Fraction(1, 5) * C) * (T - base)


def s2_bar(X: dict, R: dict, base_x: dict, base_r: dict, lead: dict, names=("27B-a", "rc5")) -> dict:
    """S2 of X at least R's plus the mode's lead, in both modes; each against its own stock base in the same mode."""
    out = {}
    for m, label in ARMS.items():
        a, b = s2(X["T"], X["C"], base_x[m]), s2(R["T"], R["C"], base_r[m])
        out[label] = {f"S2 {names[0]}": a, f"S2 {names[1]}": b, "lead": a - b, "needed": lead[m], "passed": a - b >= lead[m]}
    return {"modes": out, "bar": f"S2 >= {names[1]}'s + {float(lead['d'])} at default settings and + {float(lead['n'])} with "
            "thinking off", "passed": all(v["passed"] for v in out.values())}


def look_record(pre_sha: str, code: str) -> dict:
    L = look_lines()
    kinds = [x.split()[0].removeprefix("T2-27B-LOOK-") for _, x in L]
    if kinds.count("START") != 1 or kinds.count("END") != 1 or kinds[0] != "START" or kinds[-1] != "END" or \
            set(kinds) - {"START", "RESUME", "END"}:
        raise Refused(f"logs/dev_access.log does not hold one look, started and ended: {kinds}")
    st, en = L[0], L[-1]
    for _, x in L[:-1]:
        if (field(x, "prelook_sha256"), field(x, "eval_tree"), field(x, "code")) != (pre_sha, EVAL_TREE, code):
            raise Refused("a START or RESUME line does not name this prelook, eval/ tree and code")
    if field(en[1], "rc") != "0":
        raise Refused("the look did not end with rc=0")
    return {"start": st, "end": en, "resumed": kinds.count("RESUME")}


def final() -> tuple[dict, int]:
    R, code, P = rules(), check_code(), pins()
    b0, pf = begun(R), GATE_DIR / "prelook.json"
    pre = load_json(pf, "the prelook record")
    if pre.get("status") != "LOOK_AUTHORIZED" or pre["rules"]["line"] != R["line"]:
        raise Refused("no look was authorized under the present approval")
    base = {"phase": "final", "run": RUN, "written_at": now(), "rules": R, "code": code, "R": RC5,
            "prelook_sha256": sha256_file(pf), "weights_sha256": b0["weights_sha256"]}
    if now() >= CUTOFF:
        rec = {**base, "status": "ABANDONED", "why": "not decided by Fri 2026-12-25 20:00: the package in the repo stands"}
        write_once("final", rec)
        return rec, 10
    L = look_record(base["prelook_sha256"], pre["code"]["commit"])
    nums = {}
    for run, (model, thinking, passes) in look_runs().items():
        f = DEV_SCORES / f"{run}{DEV_TAG}.json"
        if not f.is_file() or field(L["end"][1], f"sha256[{run}]") != sha256_file(f):
            raise Refused(f"{f.name}: missing, or not the file that the END line names")
        mt = dt.datetime.fromtimestamp(f.stat().st_mtime, CET)
        if not L["start"][0] - dt.timedelta(minutes=1) <= mt <= L["end"][0] + dt.timedelta(minutes=1):
            raise Refused(f"{f.name} was not written during the look")
        engine_ok(f"dev_{run}", model, thinking)
        nums[run] = dev_numbers(f, run, model, passes)
        if bool((nums[run]["opened_think"] or {}).get("1")) != (thinking == "on"):
            raise Refused(f"{run}: not scored with thinking {thinking}")
    rc5 = dev_numbers(RC5_AGG, RC5, CKPT / RC5 / "export", (1, 2))
    if rc5["sha256"] != P["RC5_AGG_SHA256"]:
        raise Refused("rc5's stored record is not the pinned one")
    V, X = v95(), nums[RUN]
    tb = {"Qwen3.8-27B": {m: nums[r]["T"] for m, r in STOCK27.items()}, "Qwen3.5-9B": {m: nums[r]["T"] for m, r in STOCK9.items()}}
    bound = V.b6c_bound(rc5["malformed"])
    if bound != V.B6C_PLAN_BOUND[2]:
        raise Refused(f"B6 (c) with rc5 computes to {bound}, the plan states {V.B6C_PLAN_BOUND[2]}: stop and ask")
    B = {"S2": s2_bar(X, rc5, tb["Qwen3.8-27B"], tb["Qwen3.5-9B"], R["s2_lead"]),
         "B6c": {"malformed": X["malformed"], "at_most": bound, "bar": "malformed Pass-1 replies within B6 (c)",
                 "passed": V.b6c_ok(X["malformed"], rc5["malformed"])}}
    ok = all(b["passed"] for b in B.values())
    rec = {**base, "written_at": now(), "look": L, "dev": {**nums, RC5: rc5}, "T_base": tb, "bars": B,
           "status": "ADOPTED" if ok else "NOT_ADOPTED",
           "why": "27B-a passed LA-2: it is adopted (the comparison with N2 is LA-5's)" if ok else
                  f"failed at the look: {', '.join(k for k, b in B.items() if not b['passed'])}. No other 27B is trained or scored"}
    write_once("final", rec)
    return rec, 0 if ok else 10


# --- LA-5: N2 against the adopted 27B ------------------------------------------------------------------------------------------------
def compare_n2(b: str, n2_final: Path | None = None) -> tuple[dict, int]:
    n2_final = n2_final or N2_FINAL
    R = rules(("LA-1", "LA-2", "LA-3", "LA-5"))
    code = check_code()
    if now() >= CUTOFF:
        raise Refused("after Fri 2026-12-25 20:00: the package in the repo stands")
    fa = load_json(GATE_DIR / "final.json", "27B-a's final record")
    if fa.get("status") != "ADOPTED":
        raise Refused(f"27B-a is {fa.get('status')}: there is no adopted 27B to compare with N2")
    who, d27, src = "27B-a", fa["dev"][RUN], {"27B-a": sha256_file(GATE_DIR / "final.json")}
    if b == "none":
        if (CHAIN_B / "state" / "attempt_1").exists() and not (CHAIN_B / "RULED_OUT").exists():
            raise Refused("27B-b was launched and is not ruled out: decide it first, then pass its final record with --b")
    else:
        fb = load_json(Path(b), "27B-b's final record")
        if fb.get("status") not in ("ADOPTED", "NOT_ADOPTED", "ABANDONED") or not str(fb.get("run", "")).startswith("sft_t2_27b_v96"):
            raise Refused(f"{b} is not a decision about 27B-b")
        src["27B-b"] = sha256_file(Path(b))
        if fb["status"] == "ADOPTED":
            who, d27 = "27B-b", fb["dev"][fb["run"]]
    n = load_json(n2_final, "N2's final record")
    if n.get("test") or n.get("candidate") != "N2" or n.get("status") not in ("ADOPTED", "NOT_ADOPTED", "ABANDONED"):
        raise Refused("N2 is not decided")
    src["N2"] = sha256_file(n2_final)
    base = {"phase": "compare_n2", "written_at": now(), "rules": R, "code": code, "the_27B": who, "records": src}
    if n["status"] != "ADOPTED":
        rec = {**base, "status": "27B_SHIPS", "why": f"N2 is {n['status']}: {who} is the only adopted model", "ships": who}
        write_once("compare_n2", rec)
        return rec, 0
    dn = n["dev"][N2_RUN]
    f = DEV_SCORES / f"{N2_RUN}{DEV_TAG}.json"
    if not f.is_file() or dn.get("sha256") != sha256_file(f):
        raise Refused("N2's aggregate is not the one its final record names")
    n2 = dev_numbers(f, N2_RUN, CKPT / N2_RUN / "export", (1, 2))
    if sha256_file(Path(d27["file"])) != d27["sha256"]:
        raise Refused(f"{who}'s aggregate changed since its decision")
    X = {k: dec(d27[k]) for k in ("T", "C")}
    tb = {k: {m: dec(v) for m, v in t.items()} for k, t in fa["T_base"].items()}
    B = s2_bar(X, n2, tb["Qwen3.8-27B"], tb["Qwen3.5-9B"], LA5_LEAD, (who, "N2"))
    rec = {**base, "dev": {who: d27, "N2": n2}, "T_base": tb, "bars": {"S2": B}, "ships": who if B["passed"] else "N2",
           "status": "27B_SHIPS" if B["passed"] else "N2_SHIPS",
           "why": f"{who if B['passed'] else 'N2'} ships by LA-5; which model is submitted stays the user's decision"}
    write_once("compare_n2", rec)
    return rec, 0 if B["passed"] else 10


# --- records --------------------------------------------------------------------------------------------------------------------------
def write_once(phase: str, rec: dict) -> Path:
    out = GATE_DIR / f"{phase}.json"
    rec["gate"] = {"file": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__)), "pins_sha256": sha256_file(PINS_FILE)}
    rec["readings"] = __doc__.split("READINGS (written before any statistic of 27B-a existed)\n")[1].strip()
    # Fractions become 6-decimal numbers; T and C have four, so they read back exactly
    js = json.dumps(v95().to_json(rec), indent=1) + "\n"
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.tmp{os.getpid()}")
    tmp.write_text(js)
    try:
        os.link(tmp, out)
    except FileExistsError:
        raise Refused(f"{out} exists: each record is written once") from None
    finally:
        tmp.unlink()
    out.chmod(0o444)
    lines = [f"{phase}: {rec['status']}. {rec['why']}", f"written {iso(rec['written_at'])}; rules {rec['rules']['commit'][:12]}"]
    lines += [f"  {k}: {'PASS' if b['passed'] else 'FAIL'} ({b['bar']})" for k, b in rec.get("bars", {}).items()]
    (GATE_DIR / f"{phase}.txt").write_text("\n".join(lines) + "\n")
    return out


def refusal(cmd: str, msg: str) -> None:
    print(f"gate27 {cmd}: REFUSED: {msg}", file=sys.stderr)
    if cmd in ("begin", "prelook", "look-check", "final", "compare-n2"):
        GATE_DIR.mkdir(parents=True, exist_ok=True)
        (GATE_DIR / f"refused_{cmd}_{now():%Y%m%dT%H%M%S}_{os.getpid()}.json").write_text(
            json.dumps({"command": cmd, "refused": msg, "at": iso(now())}, indent=1) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("rules", "check-pins", "check-record", "begin", "prelook", "look-check", "final", "status"):
        sub.add_parser(c)
    sub.add_parser("pending").add_argument("--out", required=True, type=Path)
    sub.add_parser("compare-n2").add_argument("--b", required=True, help="none, or 27B-b's final record")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "status":
            print(json.dumps({p: load_json(GATE_DIR / f"{p}.json", p)["status"] if (GATE_DIR / f"{p}.json").is_file() else None
                              for p in ("begin", "prelook", "final", "compare_n2")}))
            return 0
        if a.cmd == "rules":
            print(json.dumps(v95().to_json(rules()), indent=1))
            return 0
        if a.cmd == "check-pins":
            print(json.dumps({**check_inputs(pins()), **(check_code() if (REPO.parent / "CODE_COMMIT").is_file() else {})}))
            return 0
        if a.cmd == "check-record":
            check_code()
            print(json.dumps(check_record(pins())))
            return 0
        if a.cmd == "pending":
            rules()
            print(json.dumps(pending(a.out)))
            return 0
        if a.cmd in ("prelook", "final") and (GATE_DIR / f"{a.cmd}.json").exists():
            raise Refused(f"{a.cmd}.json exists: each phase runs once")
        rec, rc = {"begin": begin, "prelook": prelook, "look-check": look_check, "final": final,
                   "compare-n2": lambda: compare_n2(a.b)}[a.cmd]()
        print(json.dumps({"status": rec["status"], "why": rec["why"],
                          **{k: rec[k] for k in ("prelook_sha256", "eval_tree", "started") if a.cmd == "look-check"},
                          **({"code": rec["code"]} if a.cmd == "look-check" else {})}))
        return rc
    except Exception as e:                     # this file's and v95_gate's Refused; anything else is an error (exit 1)
        if isinstance(e, Refused) or type(e).__name__ in ("Refused", "NotYet"):
            refusal(a.cmd, str(e))
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
