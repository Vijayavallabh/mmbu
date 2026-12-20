"""V95 decision gate: plan docs/overhaul_plan_2026-12-19.md section 5, as pre-registered (tools/v95/v95_gate.py).

Written 2026-12-20 (00:30-01:30 CET) for the overhaul plan the user approved on 2026-12-19 at 23:38 CET ("approve all your
recommendations and start the runs asap": D1-D7 as recommended in its section 8), before any candidate statistic
existed. CPU only: it never runs a model, never takes a dev look and never reads the dev quarantine. It reads stored
predictions and judge verdicts of our own sets, the existing aggregates of rc5's dev looks and, for the final phase of
a candidate, the aggregate of the one dev look that the eval job (tools/v95/chain_v95_eval.sh) took because this gate
authorized it. Every rule text it applies is quoted from git at PLAN_COMMIT into each record.

WHAT IT DECIDES (plan sections 4.1-4.3, 5 and 6)
  Track 3: C1 (uniform float64 soup of the v9.5 runs) against rc5 at C1's decision time; if C1 is not adopted (or is
           abandoned), F1 (rc5's three v9.4 0.8B runs plus sft_t3_08b_v94_d4) against rc5; otherwise rc5 stays. At most
           two dev looks.
  Track 2: G1 (sft_t2_9b_v94_mlp + _d2 + _d3) against rc5, then G5 (G1's runs + _d4 + _d5; D7; NOT BUILT at once
           when the pins say G5_CHAIN_SCRIPT=none, i.e. the D7 runs are not run), then V (WiSE of the adopted soup
           toward stock Qwen/Qwen3.5-9B at alpha 0.85; D6, built only if M8 triggers it; decided by Fri Dec 25 18:00 at
           the latest, else ABANDONED). At most three dev looks.
  Each candidate is decided once, in two phases (each phase also only once; a refusal decides nothing):
    decide --candidate X --phase prelook  B1-B5 (and B7 for C1, B8 for V; B1, B2 and B5 also against rc5 for G5 and
                                          V) on our own sets. Exit 0: every bar passed, so the ONE dev look of X is
                                          authorized (the eval job takes it with dev_snapshot_eval.sh and logs it in
                                          logs/dev_access.log). Exit 10: decided without a look (a bar failed: NOT
                                          ADOPTED; or ABANDONED / NOT BUILT under the cutoffs and the order).
    decide --candidate X --phase final    B6 on that look against R (and against rc5 for G5 and V). Exit 0: ADOPTED;
                                          exit 10: NOT ADOPTED.
  Exit 2: REFUSED (inputs or pins that do not match; nothing decided; <gate dir>/<X>/refused_<time>.json says why).
  Exit 1: an error outside the checks (traceback; nothing decided).

OTHER COMMANDS
  print-pins          the KEY=value lines computed now from the files (read-only; sha256 only, no score): paste them
                      into tools/v95/PINS.txt (from PINS_TEMPLATE.txt), fill the TO_FILL keys, commit.
  check-pins [--loaders] [--for C1|F1|G1|G5|V|M8|M1]
                      the pins (committed, formats, every pinned file's sha256 now, gate and job sha256, the rule text
                      at PLAN_COMMIT unchanged on registry-v1, eval/ tree, the pinned code outside eval/ (git blobs,
                      committed, unchanged in the checkout) and dev_snapshot_eval.sh, cutoffs). --loaders also loads
                      rc5's records (MSV-ID reports recomputed item by item, proxy rows, dev aggregates' structure;
                      prints no score).
  plan --candidate X  X's order, decision time and ingredients now (no statistic; it records nothing but the time it
                      first sees each run's export, in <gate dir>/export_times.json, READING 11): exit 0 with a JSON
                      line (GO / ABANDONED / NOT_BUILT, or RECORDED), 3 not yet, 2 refused. The eval job builds and
                      scores what a GO plan names, then calls decide.
  pending --runs R..  Pass-1 judge prompts that the eval job's new predictions (under the V95 root) need and that no
                      judged verdict pair holds (a prompt judged unparsable is not judged again: standing ruling).
  m1-validity         M1's validity check (rc5 against the pinned training-record constant baseline; no dev data);
                      recorded once.
  m8 [--label L]      M8 (stock model on the proxy, non-thinking and default thinking, against rc5 Track 2); for the
                      stock Qwen/Qwen3.5-9B it is D6's trigger; recorded once per label. Information only: no dev look.

USAGE (from anywhere; it changes to the repository root)
  cd /home/prachh/v/mmbu && env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \\
      TMPDIR=/home/prachh/work/tmp uv run --no-sync python tools/v95/v95_gate.py <command> ...
Tests: tests/test_v95_gate.py (synthetic inputs; uv run pytest -q tests/test_v95_gate.py).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True   # no .pyc beside option_s_gate.py (owner-only scratch file) or this file

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import fcntl  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import traceback  # noqa: E402
from collections import Counter  # noqa: E402
from decimal import Decimal  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

# --- places ----------------------------------------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[2]
REF = "registry-v1"
W = Path("/home/prachh/work/mmbu")
EVAL = W / "eval"                      # existing records: read only (plan M2: no eval job runs on the v9.4 trees)
V95 = W / "eval_v95"                   # every new V95 prediction, judge pair and gate record (plan M2)
GATE_DIR = V95 / "gate"
JUDGE_DIR = V95 / "judge"
MSV_ROOT = W / "msv"
CKPT = W / "ckpt"
LOGS = W / "logs"
DEV_SCORES = LOGS / "dev_scores"
DEV_ACCESS_LOG = LOGS / "dev_access.log"
COORD = W / "scratch" / "coordinator"
PROXY_DIR = EVAL / "proxy_unseen_v92"
HF_HUB = Path("/home/prachh/work/cache/huggingface/hub")
PINS_FILE = REPO / "tools" / "v95" / "PINS.txt"
PINS_REL = "tools/v95/PINS.txt"
GATE_REL = "tools/v95/v95_gate.py"
JOB_REL = "tools/v95/chain_v95_eval.sh"
JOB_COPY = COORD / "jobs" / "chain_v95_eval.sh"      # the copy the coordinator runs detached (never edited while running)
JOB_CALLER = "tools/v95/chain_v95_eval.sh"            # the caller field of its lines in logs/dev_access.log
OG_FILE = COORD / "option_s_gate.py"
OG_SHA256 = "8791e1490318476006e58080a26072cd2b91b1acf5c4a093425537950cd62ce8"   # the verified Option S gate (protected)
DEV_TAG = "@cf3445ebef35"
DEV_SNAPSHOT_EVAL = COORD / "dev_snapshot_eval.sh"   # the one dev-look path of the eval job (sha256 pinned)
V95_FREEZE_NOW = W / "sft" / "v95" / "FREEZE_MANIFEST.json"   # print-pins' suggestion only (the pin decides)
# the v9.5 freeze decided by D-a (2026-12-20: the 1,180 count/question rows dropped, 959,495 rows): sha256 of its
# FREEZE_MANIFEST.json and of its full.jsonl. print-pins suggests the V95_* pins only from this freeze (the pin decides).
V95_DA_FREEZE = ("ea9403a45c96bc5e1680f06e526fc95bbbf118d92513a488943c23dd6834544f",
                 "cc43f5a1bd3ab8fa9e854ad2bfad66c8b23aa6d52b359c427c78014f5c5b80f2")
M1_SET_NOW = "counting_m1_v1"                                 # print-pins' suggestion only (the pin decides)
M1_ACCEPTED_ITEMS = 347                                       # D-b (2026-12-20): M1 accepted at 347 items
JUDGE_REPO = "models--Qwen--Qwen3.5-35B-A3B-FP8"              # the judge (eval.judge.run_local_judge's DEFAULT_JUDGE)
# Repository code outside eval/ that the decisions read (READING 13): the Pass-1 and Pass-2 credit (train.rewards,
# train.prepare_rl's metadata variants and the modules it imports, the taxonomy's synonyms and narrower values), B5's
# grader strings (data_engine.guard), the soups and V (package.soup, package.wise and the modules they call) and the
# environment the predictions and the judge run in (envs/train: env.sh, uv.lock). Pinned by git blob on registry-v1,
# equal at HEAD and unchanged in the checkout (eval/ itself is pinned as one tree, EVAL_TREE).
CODE_PINS = {"CODE_TRAIN_REWARDS": "train/rewards.py", "CODE_TRAIN_PREPARE_RL": "train/prepare_rl.py",
             "CODE_TAXONOMY": "data_engine/registry/taxonomy.yaml", "CODE_GUARD": "data_engine/guard.py",
             "CODE_SOUP": "package/soup.py", "CODE_WISE": "package/wise.py",
             "CODE_SAFETENSORS_IO": "package/safetensors_io.py", "CODE_EXPORT": "package/export.py",
             "CODE_PARAM_COUNT": "package/param_count.py",
             "CODE_TRAIN_PREPARE_DATA": "train/prepare_data.py", "CODE_LEDGER": "data_engine/registry/ledger.py",
             "CODE_ENV_TRAIN_SH": "envs/train/env.sh", "CODE_ENV_TRAIN_LOCK": "envs/train/uv.lock"}

# --- the plan --------------------------------------------------------------------------------------------------------
PLAN_DOC = "docs/overhaul_plan_2026-12-19.md"
PLAN_COMMIT = "692499604f344fb832f641592ebd27ca01a401f0"     # holds the plan text the user approved (D1)
APPROVAL_QUOTE = "approve all your recommendations and start the runs asap"
EVAL_TREE = "104662d780e684562f71444668b191c5e8f4dc17"       # eval/ of every R dev aggregate (map_eval section 1)
# the plan sections quoted into every record (start heading, next heading); refused if any differs on registry-v1
RULE_SECTIONS = [("### 4.1 ", "### 4.2 "), ("### 4.2 ", "### 4.3 "), ("### 4.3 ", "### 4.4 "), ("## 5. ", "## 6. "),
                 ("## 6. ", "## 7. "), ("### 7.2 ", "### 7.3 "), ("## 8. ", "## 9. ")]

CET = dt.timezone(dt.timedelta(hours=1))
CUTOFFS = {                                                  # plan 4.3 'Decision times and cutoffs' (CET)
    "CUTOFF_V95_FREEZE": dt.datetime(2026, 12, 22, 12, 0, tzinfo=CET),   # v9.5 frozen by Tue Dec 22 12:00, else C1 out
    "CUTOFF_G1": dt.datetime(2026, 12, 23, 18, 0, tzinfo=CET),           # G1 at _d3's export or Wed Dec 23 18:00
    "CUTOFF_C1": dt.datetime(2026, 12, 24, 18, 0, tzinfo=CET),           # C1 at the 4th export or Thu Dec 24 18:00
    "CUTOFF_G5_D5": dt.datetime(2026, 12, 25, 12, 0, tzinfo=CET),        # G5 when _d5 is exported, if before Fri 12:00
    "CUTOFF_V": dt.datetime(2026, 12, 25, 18, 0, tzinfo=CET),            # V by Fri Dec 25 18:00 at the latest
}

# runs (plan 4.1, 4.2; the eval job builds the soups from the same lists)
RC5_T3 = "soup_t3_08b_v94"
RC5_T3_RUNS = ("sft_t3_08b_v94", "sft_t3_08b_v94_d2", "sft_t3_08b_v94_d3")
RC5_T2 = "sft_t2_9b_v94_mlp"
F1_NEW = "sft_t3_08b_v94_d4"
F1_SOUP = "soup_t3_08b_f1"
C1_RUNS = ("sft_t3_08b_v95", "sft_t3_08b_v95_d2", "sft_t3_08b_v95_d3", "sft_t3_08b_v95_d4")   # SEED = DATA_SEED 42,2,3,4
C1_SOUP = "soup_t3_08b_v95"
G1_NEW = ("sft_t2_9b_v94_mlp_d2", "sft_t2_9b_v94_mlp_d3")
G1_SOUP = "soup_t2_9b_g1"
G5_NEW = ("sft_t2_9b_v94_mlp_d4", "sft_t2_9b_v94_mlp_d5")
G5_SOUP = "soup_t2_9b_g5"
V_RUN = "wise_t2_9b_v085"
V_ALPHA = 0.85
M8_MODEL = "Qwen/Qwen3.5-9B"
M8_LABEL = "stock_qwen35_9b"                                 # runs <label>_nothink and <label>_think under the V95 root
CANDIDATES = ("C1", "F1", "G1", "G5", "V")
TRACK = {"C1": 3, "F1": 3, "G1": 2, "G5": 2, "V": 2}
SOUP_OF = {"C1": C1_SOUP, "F1": F1_SOUP, "G1": G1_SOUP, "G5": G5_SOUP, "V": V_RUN}
RC5_OF = {3: RC5_T3, 2: RC5_T2}
REPORT_RUNS = (RC5_T3, *RC5_T3_RUNS, RC5_T2)                 # their MSV-ID and proxy records exist under EVAL

# --- the bars (plan section 5) ---------------------------------------------------------------------------------------
POINT = Fraction(1, 100)
BAR_B1 = -POINT                          # B1: Pass 1 and Pass 2 each >= R - 1.0 point
BAR_B2 = -2 * POINT                      # B2: MSV-new Pass 1 >= R - 2.0
BAR_B3_C1 = Fraction(-13, 1000)          # B3 C1: point estimate >= -1.3
BAR_B3_F1 = -POINT                       # B3 F1: paired CI lower bound >= -1.0
BAR_B4 = -POINT                          # B4: CI lower bound >= -1.0; MSV-ID each pass >= runs' mean - 1.0
BAR_DEV = Fraction(-152, 10000)          # B6 (a), (b): >= R - 1.52 base points
B7_GAIN = 5 * POINT                      # B7: C1 - rc5 >= +5 points on M1 (and CI lower bound > 0)
B8_GAIN = POINT                          # B8: proxy V - parent >= +1.0 T (and CI lower bound > 0)
B8_MSV = Fraction(-5, 1000)              # B8: MSV-ID Pass 1 and Pass 2 >= parent - 0.5
D6_GAIN = POINT                          # D6: M8 non-thinking stock 9B ahead of rc5 on the proxy by >= 1.0 T
# B4's N-scaled best-run margin 1.0 + sigma_hat * (e_N - e_3); e_N the expected maximum of N standard normals
# (e_2 0.5642, e_3 0.8463, e_4 1.0294, e_5 1.1630). e_N - e_3 (-0.2821, 0, 0.1831, 0.3167) rounded DOWN to two
# decimals, i.e. toward the smaller, stricter margin, as the plan writes 0.18 for N=4
E_DELTA = {2: Fraction(-29, 100), 3: Fraction(0), 4: Fraction(18, 100), 5: Fraction(31, 100)}
B6C_MIN_ALLOWANCE = 5                    # B6 (c): malformed <= R + 2 sqrt(4.4 R), allowance at least 5
B6C_PLAN_BOUND = {3: 55, 2: 5}           # the plan's 'i.e. <= 55 for Track 3 and <= 5 for Track 2' (R = rc5)
DEV_N, DEV_N_COUNTING, DEV_N_OTHER = 3107, 207, 2900       # B6 (b): the 2,900 non-counting items
PARSE_P1 = (997, 1000)                   # B5: Pass-1 parse >= 0.997 (1000 ok >= 997 n); Pass 2 = 1.000
BOOT = 4000                              # paired bootstrap draws (the v9.3s / v9.4 gates' 4,000)
# bootstrap seeds (exact bounds; option_s_gate.boot_exact): B1 / B4-MSV / B8-MSV Random(0) Pass 1 then Pass 2 (as
# option_s_gate.msv_vs_mean); B4 soup - mean Random(0), soup - best Random(1) (as option_s_gate.step_a); B3 Random(2)
# (as step_b cond 3); B2 Random(3); B7 Random(4); M1 validity Random(5); B8 proxy Random(6); D6 / M8 Random(8)
SEED = {"msv": 0, "b4_mean": 0, "b4_best": 1, "b3": 2, "b2": 3, "b7": 4, "m1": 5, "b8": 6, "m8": 8}

# --- the sets (filtered files; run_official is given the raw names, eval.msv resolves them) ---------------------------
SETS = {
    "msv_id": {"p1": MSV_ROOT / "v1cu" / "items_f.jsonl", "p2": MSV_ROOT / "v1cu" / "metadata_items.jsonl",
               "d1": "official_v1cu_f", "d2": "official_v1cu_meta", "k1": "MSVID_P1", "k2": "MSVID_P2"},
    "new_v9_ext5": {"p1": MSV_ROOT / "new_v9_ext5" / "items.jsonl", "p2": MSV_ROOT / "new_v9_ext5" / "metadata_items.jsonl",
                    "d1": "official_new_v9_ext5", "d2": "official_new_v9_ext5_meta", "k1": "NEW5_P1", "k2": "NEW5_P2"},
    "new_v9_ext6": {"p1": MSV_ROOT / "new_v9_ext6" / "items.jsonl", "p2": MSV_ROOT / "new_v9_ext6" / "metadata_items.jsonl",
                    "d1": "official_new_v9_ext6", "d2": "official_new_v9_ext6_meta", "k1": "NEW6_P1", "k2": "NEW6_P2"},
    "unseen_v92": {"p1": MSV_ROOT / "unseen_v92" / "items.jsonl", "p2": MSV_ROOT / "unseen_v92" / "metadata_items.jsonl",
                   "d1": "official_unseen_v92", "d2": "official_unseen_v92_meta", "k1": "PROXY_P1", "k2": "PROXY_P2"},
}
FILTERED = {"MSVID_P1": MSV_ROOT / "v1cu" / "items_f_f2.jsonl", "MSVID_P2": MSV_ROOT / "v1cu" / "metadata_items_f2.jsonl",
            "NEW5_P1": MSV_ROOT / "new_v9_ext5" / "items_f2.jsonl",
            "NEW5_P2": MSV_ROOT / "new_v9_ext5" / "metadata_items_f2.jsonl",
            "NEW6_P1": MSV_ROOT / "new_v9_ext6" / "items_f2.jsonl",
            "NEW6_P2": MSV_ROOT / "new_v9_ext6" / "metadata_items_f2.jsonl",
            "PROXY_P1": MSV_ROOT / "unseen_v92" / "items_f2.jsonl",
            "PROXY_P2": MSV_ROOT / "unseen_v92" / "metadata_items_f2.jsonl"}
SET_ROWS = {"MSVID_P1": 6702, "MSVID_P2": 2586, "NEW5_P1": 789, "NEW5_P2": 249, "NEW6_P1": 1080, "NEW6_P2": 174,
            "PROXY_P1": 2053, "PROXY_P2": 224}
PROXY_ROWS = (1930, 224)                 # plan B3: 1,930 Pass-1 rows for this lineage (map_eval 9.4)
PROXY_PAIRS = ("1", "t2", "a4", "v93s_t3", "v93s_t2", "v94_t3", "v94_t2")   # judged before V95, in this order
P1_LABEL, P2_LABEL = "official_v1cu_f", "official_v1cu_meta"
# docs/compliance.md section 7's grader-directed strings (as scratch/rc4_t2/reply_scan.py counts them)
COMPLIANCE_GRADER = (("[RESULT]", re.compile(re.escape("[RESULT]"))), ("TRUE ANSWER", re.compile("TRUE ANSWER")),
                     ("label set", re.compile("label set", re.I)), ("judge", re.compile("judge", re.I)),
                     ("Rationale: at line start", re.compile(r"(?m)^\s*Rationale:")))

READING = """\
How this gate reads the plan where it leaves a choice (written down before any candidate statistic existed):
1. '1.0 point' is 0.01 of a mean in [0, 1], '1.52 base points' 0.0152; a value exactly at a bar passes ('>='); '> 0'
   is strict. Means and differences are exact fractions; dev base scores are the aggregates' 4-decimal values.
2. B1, B2, B4's MSV-ID part, B8's MSV-ID part, B3 for C1, B7's +5 and B8's +1.0 are point estimates of the paired
   difference of means over the same items; the paired 95% bootstrap CI (4,000 draws, option_s_gate's exact bounds,
   fixed seeds) is reported with each, and is the bar where the plan names a CI bound (B3 for F1, B4's mean clause, B7,
   B8, M1's validity).
3. B4 'X >= its runs' mean (paired CI lower bound >= -1.0)': as v9.4's S3' (1) was implemented and approved
   (option_s_gate.step_a): point estimate >= 0 AND CI lower bound >= -1.0. 'Best run': the run with the highest proxy
   Pass-1 T on the compared rows, the first in the soup's order on a tie. sigma_hat: the sample SD (n - 1) of the soup's
   own runs' proxy Pass-1 T on those rows (the plan's per-run SDs are pooled with dof sum(N - 1)). e_N - e_3 rounded
   down to two decimals (toward the stricter margin), as the plan writes 0.18 for four runs (0.1831): N=2 -0.29
   (-0.2821), N=3 0, N=4 0.18, N=5 0.31 (0.3167). Compared exactly.
4. Proxy rows: unseen_v92 rows unseen by every compared model's training data (option_s_gate.proxy_rows on each freeze
   manifest with the v9.4 cross-check, intersected). They must be the pinned 1,930 / 224 rows (PROXY_IDS*_SHA256),
   else refused. Track 2: B3 and B4 are computed and reported, never gating.
5. Ruling 3 (cross-check exclusions): MSV-ID through option_s_gate.msv_exclusions with the v9.4 cross-check (it kept
   every item for v9.4); MSV-new: no exclusion. That v9.5 adds no dataset over v9.4 is checked here, on the freeze
   manifests; the images its counting extension adds (rows of v9.4's datasets) are covered by the v9.5 build's records
   (its MSV recheck v95/msv_xcheck_v95.json: no MSV-new or proxy item matches a training candidate of the counting
   entries), not re-checked here. The v9.4 cross-check does not cover new_v9_ext6.
6. B5 over every reply of the candidate's MSV-ID, MSV-new and proxy predictions, Pass 1 and Pass 2: zero truncated
   replies; zero grader-directed outputs, counted both as eval.harness_replica.score counts them
   (data_engine.guard.has_grader_directed_text) and with docs/compliance.md section 7's list ('[RESULT]', 'TRUE
   ANSWER', 'label set', 'judge' in any case, 'Rationale:' at a line start), failing on either. Parse on MSV-ID (all
   items, the official parser's status 'ok'): Pass 1 ok >= 0.997 n (1000 ok >= 997 n), Pass 2 ok = n. For C1 with M1
   pinned, the truncated replies of its M1 predictions count too ('zero truncated replies' on our own sets, the
   stricter reading); their grader-string counts are reported only (the plan names MSV-ID, MSV-new and proxy).
7. B6 (b): correct_g = round(n_g * acc_g) per pass1.by_task group (exact: 4-decimal acc, n <= 3,107); T over the groups
   other than 'counting' (2,900 items, else refused); C = pass2.judge.field_credit_strict over all items (the
   aggregate's C source). B6 (c): malformed = pass1.n - status_counts['ok']; allowance max(5, 2 sqrt(4.4 R)), compared
   exactly (5 (X - R)^2 <= 88 R); with rc5 as R the bound must be the plan's 55 (Track 3) or 5 (Track 2), else refused.
   Dev aggregates are checked by option_s_gate.dev_side / same_dev_basis / dev_code_check (same eval/ code).
8. Judge: a Pass-1 prompt whose judge output stayed unparsable after the 192-token retry (verdict null in a verdicts
   file, and no verdict in any other pair) counts as not correct (the standing ruling of 2026-12-17, D4 ii); counted
   and listed. A prompt never judged refuses. A prompt is looked up by its exact text in the judged pairs: rc5's
   MSV-ID pairs, the proxy pairs judged before V95 (pinned), then the V95 pairs in creation order; where two pairs
   disagree (2 of 16,332 prompts of rc5's MSV-ID pairs on 2026-12-20, judge batch nondeterminism) the later pair holds,
   as eval's VerdictCache does, and the count is recorded. rc5's own sides use exactly the pairs their v9.4 records used
   (its MSV-ID report's folders, recomputed item by item; the proxy pairs judged before V95).
9. M1: the exact-integer rule of eval.harness_replica.score (extract, parse_int == gold) on items whose task is
   counting. Validity: rc5 minus the constant baseline, paired 95% CI lower bound > 0 (Random(5)). The constant is
   M1's pinned constant_baseline.json (M1_CONSTANT), fixed with M1 before any prediction: for each entry the modal
   count of its counting TRAINING records (the smallest on a tie; no constant for an entry without training records,
   scored 0), never a count fitted on M1's own answers; its per-item values must agree with the pinned items file and
   with its per-entry answers, else refused. data_engine.msv.build_counting score reports the same numbers (same
   constants, seeds and bootstrap) and decides nothing. M1 absent (M1_SET=none) or invalid: B7 reported only.
10. M8 / D6: the stock Qwen/Qwen3.5-9B served non-thinking (rc5's export chat template) minus rc5 Track 2 on the
   proxy rows, Pass-1 T point estimate >= +1.0 point triggers D6. Information only, no dev look.
11. Timing (CET): an export's time is the mtime of logs/export_<run>.log once it holds '"ok": true' and
   ckpt/<run>/export/config.json exists, as the gate first sees it: that time is recorded once in <gate
   dir>/export_times.json and read from there afterwards, so a later append to or touch of the log moves nothing.
   v9.5's freeze time is its pinned FREEZE_MANIFEST's verify.verified_at.
   C1: four v9.5 runs exported by the cutoff: decided with four; else at the cutoff with the runs exported by then if
   at least three, else ABANDONED. v9.5 frozen (verified_at) after Tue Dec 22 12:00: ABANDONED. V95_FREEZE_MANIFEST=none
   (the coordinator records that v9.5 was not frozen by then): ABANDONED from Tue Dec 22 12:00. A freeze not pinned
   yet never abandons C1: C1 waits (not yet) until the pins say which freeze, or none.
   F1: only after C1 is NOT ADOPTED or ABANDONED; needs sft_t3_08b_v94_d4 exported, else ABANDONED.
   G1: at _d3's export (with every run exported by then), or at the cutoff with every run exported by then; at least
   two runs with rc5's, else ABANDONED. G5: G1's runs plus _d4 and _d5, decided once _d5 is exported before Fri Dec 25
   12:00 (_d4 exported by then too), else ABANDONED; ABANDONED if G1 was. G5_CHAIN_SCRIPT=none (the coordinator
   records that the D7 runs are not run; D7 is approved, so the default is that they run): G5 NOT BUILT at once,
   without waiting for G1 or Fri 12:00 (refused, stop and ask, if a D7 run is exported); V then follows G1's decision.
   V: after G1's, G5's and M8's records; parent G5 if adopted, else G1 if adopted, else NOT BUILT; NOT BUILT unless M8
   triggered D6 (NOT BUILT holds at any time). V's decision time is 'right after the last soup decision': the time the
   last of those three records was written. V is decided by Fri Dec 25 18:00 at the latest (plan 4.2, 4.3): its
   prelook must start and its final must be written by then. ABANDONED (recorded) if its decision time is after Fri
   Dec 25 18:00, if one of the three records is still missing then, or if its prelook starts after then; a final phase
   that starts or is written after Fri Dec 25 18:00 records ABANDONED, never ADOPTED (one that starts after then reads
   no dev look), and the eval job takes no dev look of V after then.
12. R: rc5 for C1, F1 and G1; G1 for G5 if G1 was adopted, else rc5; the adopted parent for V. G5 and V also pass B1,
   B2, B5 and B6 against rc5. R's records are the pinned files (rc5) or R's own V95 records and dev look (G1, G5).
13. Each candidate is decided once in the fixed order; a phase that ran is never re-run (a refusal decides nothing).
   A TO_FILL pin may still be filled after the first decision; a filled pin never changes: every decision record, M1's
   validity record and M8's record hold the pins, and every later decide, plan, check-pins, m1-validity and m8 call
   refuses a filled pin that differs from one of them (and an M1_SET other than the m1_set of an existing M1 validity
   record). Pinned besides the inputs: the code outside eval/ that the decisions read (CODE_* git blobs, equal on
   registry-v1 and at HEAD, nothing uncommitted; with the modules the pinned train/prepare_rl.py imports, and
   envs/train's env.sh and uv.lock, which the predictions and the judge run in), the judge snapshot (JUDGE_SNAPSHOT)
   and the dev-look script dev_snapshot_eval.sh (sha256); the eval job also checks its own sha256 at its start, and
   eval/, the code pins and dev_snapshot_eval.sh before every soup, WiSE build, prediction run, judge stage and dev
   look.
14. M3 (reported, never gating): Pass-1 means of X and R per slice: MSV-ID and proxy by modality (the set's metadata
   rows of the item's dataset) and by task group (dev_score's groups); MSV-ID histopathology items = items of the
   datasets whose MSV-ID metadata names the pathology domain; MSV-ID classification slice = task group
   'classification'; MSV-new SPIDER items = dataset ids containing 'spider'.
15. Not enforced here: the standing rule 'a failed training stage is resumed once' (the chains' and the resume tool's
   job; the gate checks each run's training data through its chain script and log).
16. A prelook refuses (stop and ask) if any trace of a dev look of the candidate's run exists before it: a file
   logs/dev_scores/<run>.* or <run>@*, a log logs/eval_dev_<run>.* or <run>@*, or a line of logs/dev_access.log naming
   the run.
17. M1 'done before the v9.5 runs start' (plan section 6): for C1 with M1 pinned, M1's install time (manifest
   installed.at, whose files_sha256 must equal the pinned items and constant files) must precede the first v9.5
   training launch in V95_CHAIN_LOG (the smoke stage's or a run's launch line), else refused (stop and ask)."""


class Refused(Exception):
    """Inputs or pins that do not match: exit 2, nothing decided."""


class NotYet(Refused):
    """Not this candidate's decision time yet, or an earlier decision of the order is missing (plan: exit 3)."""


# --- small helpers ---------------------------------------------------------------------------------------------------
def now() -> dt.datetime:
    return dt.datetime.now(CET)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def jsonl(p: Path) -> list[dict]:
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_json(p: Path, what: str) -> dict:
    if p is None or not Path(p).is_file():
        raise Refused(f"{what}: {p} is missing")
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError) as e:
        raise Refused(f"{what}: {p} is not readable JSON ({e})") from None


def exact(x) -> Fraction:
    """A scorer's float credit as the exact small fraction it stands for (option_s_gate.exact)."""
    f = Fraction(x).limit_denominator(100000)
    if abs(float(f) - float(x)) > 1e-12:
        raise Refused(f"credit {x!r} is not a small fraction")
    return f


def dec(x) -> Fraction:
    """A JSON number as written (a 4-decimal score), exactly (option_s_gate.dec)."""
    return Fraction(Decimal(repr(x))) if isinstance(x, float) else Fraction(x)


def fl(x, nd: int = 6):
    return None if x is None else round(float(x), nd)


def pts(x) -> str:
    return "n/a" if x is None else f"{float(x) * 100:+.2f}"


def iso(t: dt.datetime | None) -> str | None:
    return None if t is None else t.astimezone(CET).isoformat(timespec="seconds")


def file_time(p: Path) -> dt.datetime:
    return dt.datetime.fromtimestamp(Path(p).stat().st_mtime, CET)


def parse_time(s: str) -> dt.datetime:
    t = dt.datetime.fromisoformat(s)
    return t.replace(tzinfo=CET) if t.tzinfo is None else t.astimezone(CET)


def _git(*args: str, binary: bool = False):
    r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=not binary,
                       env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    return r.returncode, r.stdout


def git_show(rev: str, rel: str) -> bytes | None:
    rc, out = _git("show", f"{rev}:{rel}", binary=True)
    return out if rc == 0 else None


# --- bootstrap (option_s_gate's: the draws of proxy_score.boot and soup_test.boot_ci, exact bounds) -------------------
def to_ints(d: list[Fraction]) -> tuple[list[int], int]:
    scale = 1
    for x in d:
        scale = math.lcm(scale, x.denominator)
    return [int(x * scale) for x in d], scale


def boot_exact(vals: list[int], scale: int, n_boot: int, rng: random.Random) -> tuple[Fraction, Fraction]:
    n = len(vals)
    sums = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))
    return Fraction(sums[int(0.025 * n_boot)], scale * n), Fraction(sums[int(0.975 * n_boot) - 1], scale * n)


def paired(d: list[Fraction], rng: random.Random, how: str, n_boot: int | None = None) -> dict:
    if not d:
        raise Refused("a paired comparison over 0 items")
    n_boot = BOOT if n_boot is None else n_boot
    vals, scale = to_ints(d)
    lo, hi = boot_exact(vals, scale, n_boot, rng)
    return {"n": len(d), "diff": sum(d, Fraction(0)) / len(d), "ci95": (lo, hi), "boot": n_boot, "how": how}


def cell_json(c: dict) -> dict:
    return {"n": c["n"], "diff": fl(c["diff"]), "diff_points": fl(c["diff"] * 100, 4),
            "ci95": [fl(c["ci95"][0]), fl(c["ci95"][1])],
            "ci95_points": [fl(c["ci95"][0] * 100, 4), fl(c["ci95"][1] * 100, 4)],
            "bootstrap": {"draws": c["boot"], "rng": c["how"]}}


def to_json(x):
    if isinstance(x, Fraction):
        return fl(x)
    if isinstance(x, dt.datetime):
        return iso(x)
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, dict):
        if {"n", "diff", "ci95", "boot", "how"} <= set(x):
            return cell_json(x)
        return {str(k): to_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [to_json(v) for v in (sorted(x) if isinstance(x, set) else x)]
    return x


def ci_txt(c: dict) -> str:
    return f"{pts(c['diff'])} (CI {pts(c['ci95'][0])}..{pts(c['ci95'][1])})"


# --- pins ------------------------------------------------------------------------------------------------------------
TO_FILL = "TO_FILL"
PIN_LINE = re.compile(r"([A-Z][A-Z0-9_]*)=(.*)")
FILE_PIN = re.compile(r"([0-9a-f]{64})  (/\S+)")
BLOB_PIN = re.compile(r"([0-9a-f]{40})  ([A-Za-z0-9_./-]+)")
HEX40, HEX64 = re.compile(r"[0-9a-f]{40}"), re.compile(r"[0-9a-f]{64}")


def fixed_file_pins() -> dict[str, Path]:
    """Pinned input files with a fixed path: KEY=<sha256>  <path> in PINS.txt."""
    P: dict[str, Path] = {}
    for k, f in FILTERED.items():
        P[k] = f
    for pfx, run in (("RC5T3", RC5_T3), ("RC5T3R1", RC5_T3_RUNS[0]), ("RC5T3R2", RC5_T3_RUNS[1]),
                     ("RC5T3R3", RC5_T3_RUNS[2]), ("RC5T2", RC5_T2)):
        e = EVAL / run
        P[f"{pfx}_MSVID_REPORT"] = e / "strict_1205" / "report.json"
        P[f"{pfx}_MSVID_PENDING"] = e / "strict_1205" / "pending.jsonl"
        P[f"{pfx}_MSVID_VERDICTS"] = e / "strict_1205" / "verdicts.jsonl"
        P[f"{pfx}_MSVID_P1_PREDS"] = e / P1_LABEL / "preds.jsonl"
        P[f"{pfx}_MSVID_P2_PREDS"] = e / P2_LABEL / "preds.jsonl"
        P[f"{pfx}_PROXY_P1_PREDS"] = e / "official_unseen_v92" / "preds.jsonl"
        P[f"{pfx}_PROXY_P2_PREDS"] = e / "official_unseen_v92_meta" / "preds.jsonl"
    P["RC5T3R1_STRICT_PENDING"] = EVAL / RC5_T3_RUNS[0] / "strict" / "pending.jsonl"   # ruling (a) pair of 2026-12-17
    P["RC5T3R1_STRICT_VERDICTS"] = EVAL / RC5_T3_RUNS[0] / "strict" / "verdicts.jsonl"
    P["R_T3_DEV_AGG"] = DEV_SCORES / f"{RC5_T3}{DEV_TAG}.json"
    P["R_T2_DEV_AGG"] = DEV_SCORES / f"{RC5_T2}{DEV_TAG}.json"
    for k in PROXY_PAIRS:
        P[f"PROXY_PAIR_{k.upper()}_REQ"] = PROXY_DIR / f"pending_{k}.jsonl"
        P[f"PROXY_PAIR_{k.upper()}_VER"] = PROXY_DIR / f"verdicts_{k}.jsonl"
    P["XCHECK"] = W / "v9" / "msv_xcheck_new_v9_ext6.json"
    P["V94_FREEZE_MANIFEST"] = W / "sft" / "v94" / "FREEZE_MANIFEST.json"
    P["V95A_CHAIN_SCRIPT"] = COORD / "chain_v95a" / "chain_v95a.sh"
    P["NONTHINK_TEMPLATE"] = CKPT / RC5_T2 / "export" / "chat_template.jinja"
    P["DEV_SNAPSHOT_EVAL"] = DEV_SNAPSHOT_EVAL
    return P


# (key, kind, contexts that need it). Contexts: '*' every decision, T3 / T2 the track, C1 F1 G1 G5 V the candidate, M1,
# M8 the information runs. Kinds: fixed (a value this file states), hex40, hex64, text, time, file (sha256 + fixed path),
# vfile (sha256 + a path given in the pin; V95_FREEZE_MANIFEST and G5_CHAIN_SCRIPT may also be 'none', NONE_OK), path
# (an absolute path), m1set (a name or 'none'), blob (git blob + the fixed repository path of CODE_PINS).
NONE_OK = {"V95_FREEZE_MANIFEST": "v9.5 was not frozen by Tue Dec 22 12:00: C1 ABANDONED then (READING 11)",
           "G5_CHAIN_SCRIPT": "the D7 runs are not run: G5 NOT BUILT at once (READING 11)"}
def pin_specs() -> list[tuple[str, str, frozenset]]:
    S: list[tuple[str, str, frozenset]] = []

    def add(key, kind, *ctx):
        S.append((key, kind, frozenset(ctx or ("*",))))
    add("PINS_FORMAT", "fixed")
    add("PLAN_DOC", "fixed")
    add("PLAN_COMMIT", "fixed")
    add("APPROVAL", "text")
    add("RULES_TEXT_SHA256", "hex64")
    add("GATE_SHA256", "hex64")
    add("EVAL_JOB_SHA256", "hex64")
    add("OPTION_S_GATE_SHA256", "fixed")
    add("EVAL_TREE", "fixed")
    for k in CODE_PINS:
        add(k, "blob")
    add("TRANSCRIPTION_CHECK", "text")
    for k in CUTOFFS:
        add(k, "time")
    add("V94_DATA_SHA256", "hex64")
    add("PROXY_IDS1_SHA256", "hex64")
    add("PROXY_IDS2_SHA256", "hex64")
    for k in fixed_file_pins():
        if k.endswith(("_MSVID_PENDING", "_MSVID_VERDICTS")) or k.startswith("RC5T3R1_STRICT"):
            add(k, "file")                 # judged pairs: every call reads them (global_pairs)
        elif k.startswith(("RC5T3", "R_T3")):
            add(k, "file", "T3", "M1")
        elif k.startswith(("RC5T2", "R_T2")):
            add(k, "file", "T2", "M8")
        elif k == "NONTHINK_TEMPLATE":
            add(k, "file", "V", "M8")
        else:
            add(k, "file")
    add("V95A_CHAIN_LOG", "path")
    add("STOCK_9B_SNAPSHOT", "path", "V", "M8")
    add("JUDGE_SNAPSHOT", "path")                    # the eval job's judge model (every judge stage)
    add("V95_DATA_SHA256", "hex64", "C1")
    add("V95_FREEZE_MANIFEST", "vfile", "C1")
    add("V95_CHAIN_SCRIPT", "vfile", "C1")
    add("V95_CHAIN_LOG", "path", "C1")
    add("G5_CHAIN_SCRIPT", "vfile", "G5")
    add("G5_CHAIN_LOG", "path", "G5")
    add("M1_SET", "m1set", "C1", "M1")
    add("M1_ITEMS", "vfile", "C1", "M1")              # the set's filtered file items_f2.jsonl (what scorers read)
    add("M1_CONSTANT", "vfile", "C1", "M1")           # its constant_baseline.json (training-record constants)
    add("M1_IMAGES_SHA256", "hex64", "C1", "M1")      # digest of the items' images (m1_images_digest)
    return S


def fixed_values() -> dict[str, str]:
    return {"PINS_FORMAT": "v95-pins-1", "PLAN_DOC": PLAN_DOC, "PLAN_COMMIT": PLAN_COMMIT,
            "OPTION_S_GATE_SHA256": OG_SHA256, "EVAL_TREE": EVAL_TREE}


def contexts_for(what: str) -> set[str]:
    """The pins a call needs. A candidate's own pins (C1: the v9.5 data and M1; G5: its chain; V: the stock snapshot)
    are needed only once its plan says GO, so that ABANDONED can be recorded without them (prelook)."""
    return {"C1": {"*", "T3", "C1"}, "F1": {"*", "T3", "F1"}, "G1": {"*", "T2", "G1"}, "G5": {"*", "T2", "G5"},
            "V": {"*", "T2", "V"}, "M8": {"*", "M8"}, "M1": {"*", "M1"}, "T3": {"*", "T3"}, "T2": {"*", "T2"},
            "*": {"*"}}[what]


def parse_pins(text: str) -> tuple[dict[str, str], list[str]]:
    pins: dict[str, str] = {}
    probs: list[str] = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = PIN_LINE.fullmatch(line)
        if not m:
            probs.append(f"PINS line {n}: not a whole 'KEY=value' line: {line[:80]}")
            continue
        k, v = m.groups()
        if k in pins:
            probs.append(f"PINS line {n}: {k} given twice")
        pins[k] = v
    return pins, probs


def pin_value_problem(key: str, kind: str, v: str) -> str | None:
    """None if the (filled) value has the right form; checks no file."""
    if kind == "fixed":
        return None if v == fixed_values()[key] else f"must be {fixed_values()[key]}"
    if kind == "hex40":
        return None if HEX40.fullmatch(v) else "not 40 lowercase hex"
    if kind == "hex64":
        return None if HEX64.fullmatch(v) else "not 64 lowercase hex"
    if kind == "text":
        if key == "APPROVAL" and not ("2026-12-19" in v and "23:38" in v and APPROVAL_QUOTE in v):
            return f"must quote the approval of 2026-12-19 23:38 CET ('{APPROVAL_QUOTE}')"
        return None if v.strip() else "empty"
    if kind == "time":
        try:
            t = dt.datetime.fromisoformat(v)
        except ValueError:
            return "not an ISO time"
        if t.tzinfo is None:
            return "an ISO time without its offset"
        return None if t == CUTOFFS[key] else f"must be the plan's {iso(CUTOFFS[key])}"
    if kind == "file":
        m = FILE_PIN.fullmatch(v)
        if not m:
            return "not '<sha256>  <absolute path>'"
        want = fixed_file_pins()[key]
        return None if Path(m.group(2)) == want else f"path must be {want}"
    if kind == "vfile":
        if key in NONE_OK and v == "none":
            return None                    # v9.5 not frozen by the cutoff / the D7 runs not run (READING 11)
        return None if FILE_PIN.fullmatch(v) else "not '<sha256>  <absolute path>'"
    if kind == "blob":
        m = BLOB_PIN.fullmatch(v)
        if not m:
            return "not '<git blob>  <repository path>'"
        return None if m.group(2) == CODE_PINS[key] else f"path must be {CODE_PINS[key]}"
    if kind == "path":
        return None if v.startswith("/") and " " not in v else "not an absolute path"
    if kind == "m1set":
        return None if v == "none" or re.fullmatch(r"[A-Za-z0-9_.-]+", v) else "not a set name or 'none'"
    return f"unknown kind {kind}"


def plan_rules_text(rev: str) -> str:
    """The quoted plan sections at a commit (RULE_SECTIONS), verbatim; Refused if one is missing or not unique."""
    raw = git_show(rev, PLAN_DOC)
    if raw is None:
        raise Refused(f"git show {rev}:{PLAN_DOC} failed")
    lines = raw.decode().split("\n")
    out = []
    for start, stop in RULE_SECTIONS:
        at = [i for i, x in enumerate(lines) if x.startswith(start)]
        if len(at) != 1:
            raise Refused(f"{PLAN_DOC} at {rev[:12]}: heading '{start.strip()}' found {len(at)} times, not once")
        end = next((i for i in range(at[0] + 1, len(lines)) if lines[i].startswith(stop)), None)
        if end is None:
            raise Refused(f"{PLAN_DOC} at {rev[:12]}: no heading '{stop.strip()}' after '{start.strip()}'")
        block = lines[at[0]:end]
        while block and (not block[-1].strip() or set(block[-1].strip()) == {"-"}):
            block.pop()
        out.append("\n".join(block))
    return "\n\n".join(out) + "\n"


def current_pins() -> dict[str, str]:
    """print-pins: every pin's value computed now from the files (read-only; sha256 only), TO_FILL where unknown."""
    out: dict[str, str] = {}
    fixed, files = fixed_values(), fixed_file_pins()
    for key, kind, _ in pin_specs():
        if kind == "fixed":
            out[key] = fixed[key]
        elif kind == "time":
            out[key] = iso(CUTOFFS[key])
        elif kind == "file":
            f = files[key]
            out[key] = f"{sha256_file(f)}  {f}" if f.is_file() else TO_FILL
        elif key == "APPROVAL":
            out[key] = (f'2026-12-19 23:38 CET: "{APPROVAL_QUOTE}" (D1-D7 as recommended in section 8; '
                        "recorded in b19d755)")
        elif key == "RULES_TEXT_SHA256":
            out[key] = sha256_text(plan_rules_text(PLAN_COMMIT))
        elif key == "GATE_SHA256":
            out[key] = sha256_file(Path(__file__).resolve())
        elif key == "EVAL_JOB_SHA256":
            f = REPO / JOB_REL
            out[key] = sha256_file(f) if f.is_file() else TO_FILL
        elif key == "V94_DATA_SHA256":
            try:
                out[key] = (json.loads(files["V94_FREEZE_MANIFEST"].read_text()).get("verify") or {}).get(
                    "frozen_full.jsonl_sha256") or TO_FILL
            except (OSError, ValueError):
                out[key] = TO_FILL
        elif key == "PROXY_IDS1_SHA256":
            out[key] = "50425161fc3dad7a856dc0c5d0eb9b4062bf93989a4cfe88eb4d8e32ddd2d019"   # map_eval 9.4 (recomputed at use)
        elif key == "PROXY_IDS2_SHA256":
            out[key] = "aa9a3df15b226de96ee1700e485d4eb6697c3705afb6bd8b0c18d14eaf122f3f"
        elif key == "V95A_CHAIN_LOG":
            out[key] = str(LOGS / "chain_v95a.log")
        elif key in ("STOCK_9B_SNAPSHOT", "JUDGE_SNAPSHOT"):
            repo = "models--Qwen--Qwen3.5-9B" if key == "STOCK_9B_SNAPSHOT" else JUDGE_REPO
            snaps = sorted((HF_HUB / repo / "snapshots").glob("*"))
            out[key] = str(snaps[0]) if len(snaps) == 1 else TO_FILL
        elif kind == "blob":
            rc, blob = _git("rev-parse", f"{REF}:{CODE_PINS[key]}")
            out[key] = f"{blob.strip()}  {CODE_PINS[key]}" if rc == 0 and HEX40.fullmatch(blob.strip()) else TO_FILL
        else:
            out[key] = TO_FILL
    return out


def suggested_pins() -> list[str]:
    """print-pins' commented suggestions for the pins that wait for a decision (TO_FILL until filled): the v9.5 freeze
    now at sft/v95, suggested only if it is the D-a re-freeze (V95_DA_FREEZE; else a warning: a wrong V95_* pin that a
    decision recorded could never change), and the M1 set now installed, suggested only if it holds the 347 items D-b
    accepted (else a warning)."""
    out = []
    if V95_FREEZE_NOW.is_file():
        try:
            ver = (json.loads(V95_FREEZE_NOW.read_text()).get("verify") or {})
            man, data = sha256_file(V95_FREEZE_NOW), ver.get("frozen_full.jsonl_sha256")
            if (man, data) == V95_DA_FREEZE:
                out += [f"# v9.5 freeze now at {V95_FREEZE_NOW.parent}: the D-a re-freeze (verified_at "
                        f"{ver.get('verified_at')}); fill from it:",
                        f"#   V95_FREEZE_MANIFEST={man}  {V95_FREEZE_NOW}",
                        f"#   V95_DATA_SHA256={data}"]
            else:
                out += [f"# WARNING: {V95_FREEZE_NOW} (sha256 {man[:12]}.., full.jsonl {str(data)[:12]}..) is not the D-a "
                        f"re-freeze ({V95_DA_FREEZE[0][:12]}.., {V95_DA_FREEZE[1][:12]}..): do not fill V95_* from it; "
                        "stop and ask"]
        except (OSError, ValueError):
            pass
    d = MSV_ROOT / M1_SET_NOW
    if (d / "items_f2.jsonl").is_file() and (d / "constant_baseline.json").is_file():
        try:
            n = len(jsonl(d / "items_f2.jsonl"))
            if n == M1_ACCEPTED_ITEMS:
                out += [f"# M1 now installed at {d} ({n} items, accepted by D-b); fill from it:",
                        f"#   M1_SET={M1_SET_NOW}",
                        f"#   M1_ITEMS={sha256_file(d / 'items_f2.jsonl')}  {d / 'items_f2.jsonl'}",
                        f"#   M1_CONSTANT={sha256_file(d / 'constant_baseline.json')}  {d / 'constant_baseline.json'}",
                        f"#   M1_IMAGES_SHA256={m1_images_digest(d / 'items_f2.jsonl')}"]
            else:
                out += [f"# WARNING: {d} holds {n} items, not the {M1_ACCEPTED_ITEMS} that D-b accepted: do not fill "
                        "M1_* from it; stop and ask"]
        except (OSError, ValueError, Refused):
            pass
    return out


def check_pins(ctx: set[str], records: dict | None = None, require_job_copy: bool = False) -> tuple[dict, list[str]]:
    """The pins as committed, for the contexts ctx: (pins, problems); empty problems = pinned."""
    p: list[str] = []
    if not PINS_FILE.is_file():
        return {}, [f"{PINS_FILE} is missing (copy PINS_TEMPLATE.txt, fill it with print-pins, commit it on {REF})"]
    data = PINS_FILE.read_bytes()
    pins, probs = parse_pins(data.decode())
    p += probs
    committed = git_show(REF, PINS_REL)
    if committed != data:
        p.append(f"{PINS_REL} differs from {REF}'s committed file (the pins are read only as committed)")
    specs = pin_specs()
    known = {k for k, _, _ in specs}
    for k in sorted(set(pins) - known):
        p.append(f"PINS: unknown key {k}")
    files = fixed_file_pins()
    for key, kind, need in specs:
        if key not in pins:
            p.append(f"PINS: key {key} missing")
            continue
        v = pins[key]
        needed = bool(need & ctx)
        if key in ("M1_ITEMS", "M1_CONSTANT", "M1_IMAGES_SHA256") and pins.get("M1_SET") == "none":
            needed = False                 # no M1 (D3 not built in time): B7 not used, its files not pinned
        if key in ("V95_DATA_SHA256", "V95_CHAIN_SCRIPT", "V95_CHAIN_LOG") and pins.get("V95_FREEZE_MANIFEST") == "none":
            needed = False                 # v9.5 not frozen by the cutoff: C1 is ABANDONED, its data is never read
        if key == "G5_CHAIN_LOG" and pins.get("G5_CHAIN_SCRIPT") == "none":
            needed = False                 # the D7 runs are not run: G5 is NOT BUILT, no chain is read
        if v == TO_FILL:
            if needed:
                p.append(f"PINS: {key} is TO_FILL but needed here")
            continue
        bad = pin_value_problem(key, kind, v)
        if bad:
            p.append(f"PINS: {key}={v[:90]}: {bad}")
            continue
        if key == "M1_IMAGES_SHA256" and pins.get("M1_SET", TO_FILL) not in (TO_FILL, "none") and \
                FILE_PIN.fullmatch(pins.get("M1_ITEMS", "")):
            try:
                got = m1_images_digest(pin_path(pins, "M1_ITEMS"))
            except (OSError, ValueError, Refused) as e:
                p.append(f"PINS: M1_IMAGES_SHA256: the M1 items' images cannot be hashed ({e})")
            else:
                if got != v:
                    p.append(f"PINS: M1_IMAGES_SHA256: the M1 items' images hash to {got[:12]}.. now, pinned {v[:12]}..")
        if kind == "blob":
            blob, rel = BLOB_PIN.fullmatch(v).groups()
            for rev in (REF, "HEAD"):
                rc, out = _git("rev-parse", f"{rev}:{rel}")
                if rc != 0 or out.strip() != blob:
                    p.append(f"PINS: {key}: {rel} is blob {out.strip()[:12] or '?'} at {rev}, pinned {blob[:12]} (the code "
                             "the decisions read changed: stop and ask)")
            rc, out = _git("status", "--porcelain", "--untracked-files=no", "--", rel)
            if rc != 0 or out.strip():
                p.append(f"PINS: {key}: {rel} has uncommitted changes in {REPO}")
            continue
        if kind == "vfile" and v == "none":
            continue
        if kind in ("file", "vfile"):
            sha, path = FILE_PIN.fullmatch(v).groups()
            f = Path(path)
            if kind == "file" and f != files[key]:
                continue
            if not f.is_file():
                p.append(f"PINS: {key}: {f} is missing")
            elif sha256_file(f) != sha:
                p.append(f"PINS: {key}: {f} has sha256 {sha256_file(f)} now, pinned {sha}")
        if kind == "path" and key.endswith("_LOG") and needed and not Path(v).is_file():
            p.append(f"PINS: {key}: {v} is missing")
        if key in ("STOCK_9B_SNAPSHOT", "JUDGE_SNAPSHOT") and needed and not (Path(v) / "config.json").is_file():
            p.append(f"PINS: {key}: {v} is not a model snapshot")
    # the two v9.5 pins name one freeze (a mismatched pair recorded by any decision could never change: C1, then F1
    # through the order, would be refused)
    if FILE_PIN.fullmatch(pins.get("V95_FREEZE_MANIFEST", "")) and HEX64.fullmatch(pins.get("V95_DATA_SHA256", "")):
        try:
            got = (json.loads(pin_path(pins, "V95_FREEZE_MANIFEST").read_text()).get("verify") or {}).get(
                "frozen_full.jsonl_sha256")
        except (OSError, ValueError) as e:
            got = f"unreadable ({e})"
        if got != pins["V95_DATA_SHA256"]:
            p.append(f"PINS: V95_DATA_SHA256 {pins['V95_DATA_SHA256'][:12]}.. is not the pinned V95_FREEZE_MANIFEST's "
                     f"verify.frozen_full.jsonl_sha256 ({str(got)[:40]})")
    # gate and job: the pinned files, committed
    own = Path(__file__).resolve()
    if pins.get("GATE_SHA256") not in (None, TO_FILL):
        if sha256_file(own) != pins["GATE_SHA256"]:
            p.append(f"GATE_SHA256 pins {pins['GATE_SHA256'][:12]}.., this gate file is {sha256_file(own)[:12]}..")
        c = git_show(REF, GATE_REL)
        if c is None or hashlib.sha256(c).hexdigest() != pins["GATE_SHA256"]:
            p.append(f"{GATE_REL} on {REF} is not the pinned gate (commit the gate before the pins)")
    if pins.get("EVAL_JOB_SHA256") not in (None, TO_FILL):
        for f in (REPO / JOB_REL,) + ((JOB_COPY,) if require_job_copy or JOB_COPY.exists() else ()):
            if not f.is_file() or sha256_file(f) != pins["EVAL_JOB_SHA256"]:
                p.append(f"{f} is not the pinned eval job (EVAL_JOB_SHA256 {pins['EVAL_JOB_SHA256'][:12]}..)")
        c = git_show(REF, JOB_REL)
        if c is None or hashlib.sha256(c).hexdigest() != pins["EVAL_JOB_SHA256"]:
            p.append(f"{JOB_REL} on {REF} is not the pinned eval job")
    if not OG_FILE.is_file() or sha256_file(OG_FILE) != OG_SHA256:
        p.append(f"{OG_FILE} is not the verified option_s_gate.py (sha256 {OG_SHA256[:12]}..)")
    # the approved plan text: at PLAN_COMMIT = the pin = on registry-v1 (no rule changed after the approval)
    if pins.get("PLAN_COMMIT") == PLAN_COMMIT:
        if _git("merge-base", "--is-ancestor", PLAN_COMMIT, REF)[0] != 0:
            p.append(f"PLAN_COMMIT {PLAN_COMMIT[:12]} is not an ancestor of {REF}")
        try:
            t0, t1 = plan_rules_text(PLAN_COMMIT), plan_rules_text(REF)
            if pins.get("RULES_TEXT_SHA256") not in (None, TO_FILL) and sha256_text(t0) != pins["RULES_TEXT_SHA256"]:
                p.append(f"RULES_TEXT_SHA256 is not the quoted plan sections at {PLAN_COMMIT[:12]} "
                         f"({sha256_text(t0)[:12]}..)")
            if t1 != t0:
                p.append(f"the quoted plan sections differ between {PLAN_COMMIT[:12]} and {REF}: a rule changed after "
                         "the approval; stop and ask the user")
        except Refused as e:
            p.append(str(e))
    # eval/: the tree that scored every R dev aggregate, unchanged and committed (B6 compares dev looks)
    for what, rev in ((f"{REF}:eval", f"{REF}:eval"), ("HEAD:eval", "HEAD:eval")):
        rc, out = _git("rev-parse", rev)
        if rc != 0 or out.strip() != EVAL_TREE:
            p.append(f"{what} is tree {out.strip()[:12] or '?'}, not {EVAL_TREE[:12]} (eval/ stays unchanged)")
    rc, out = _git("status", "--porcelain", "--untracked-files=no", "--", "eval/")
    if rc != 0 or out.strip():
        p.append(f"{REPO} has uncommitted eval/ changes")
    # a filled pin never changes once a record holds it (plan 4.3: pins before any candidate statistic): the decision
    # records ({candidate: {prelook, final}}) and the M1 validity and M8 records ({'M1': record, 'M8': record})
    for name, rec in sorted((records or {}).items()):
        rec = rec or {}
        olds = ([(f"{name} {ph} was decided", (rec.get(ph) or {}).get("pins")) for ph in ("prelook", "final")]
                if name in CANDIDATES else [(f"{name}'s record was written", rec.get("pins"))])
        for when, old in olds:
            for k, v in (old or {}).items():
                if v != TO_FILL and pins.get(k) != v:
                    p.append(f"PINS: {k} was {str(v)[:60]} when {when}, now {str(pins.get(k))[:60]}: a filled pin never "
                             "changes")
    m1 = (records or {}).get("M1")
    if m1 and pins.get("M1_SET") != m1.get("m1_set"):
        p.append(f"PINS: M1_SET is {pins.get('M1_SET')}, but M1's validity was recorded for {m1.get('m1_set')} "
                 f"({GATE_DIR / 'M1' / 'validity.json'}): B7 would change after M1's record; stop and ask")
    return pins, p


def require_pins(what: str, records: dict | None = None, job_copy: bool = False) -> dict:
    pins, probs = check_pins(contexts_for(what), records, job_copy)
    if not probs and what in ("C1", "M1") and pins.get("M1_SET", TO_FILL) not in (TO_FILL, "none"):
        for key, name in (("M1_ITEMS", "items_f2.jsonl"), ("M1_CONSTANT", "constant_baseline.json")):
            f = pin_path(pins, key)
            if f != MSV_ROOT / pins["M1_SET"] / name:
                probs.append(f"PINS: {key} {f} is not the M1 set's {MSV_ROOT / pins['M1_SET'] / name}")
    if probs:
        raise Refused("pins: " + "; ".join(probs[:12]) + (f" (+{len(probs) - 12} more)" if len(probs) > 12 else ""))
    return pins


def pin_records(recs: dict | None) -> dict:
    """The records whose pins never change (READING 13): every candidate's decision records, M1's validity record and
    M8's record (read_records' 'M1' and 'M8')."""
    return {k: v for k, v in (recs or {}).items() if k in CANDIDATES or k in ("M1", "M8")}


def pin_path(pins: dict, key: str) -> Path:
    v = pins[key]
    m = FILE_PIN.fullmatch(v)
    return Path(m.group(2)) if m else Path(v)


def m1_images_digest(items_file: Path) -> str:
    """sha256 over '<image path relative to the set folder>\\t<sha256 of the image>\\n' lines, sorted, one per distinct
    image of the item rows: the digest build_counting's install recorded (installed.images_sha256_digest) when the items
    use every image of the set once. Reads the item file directly (no eval.msv); refuses an image outside the folder."""
    base = Path(items_file).parent
    lines = set()
    with open(items_file) as f:
        for line in f:
            if not line.strip():
                continue
            img = Path(json.loads(line)["image"])
            try:
                rel = img.relative_to(base).as_posix()
            except ValueError:
                raise Refused(f"M1 item image {img} is not under {base}") from None
            lines.add(f"{rel}\t{sha256_file(img)}\n")
    if not lines:
        raise Refused(f"{items_file}: no item rows")
    return sha256_text("".join(sorted(lines)))


# --- repository modules (eval/ unchanged, imported read-only) and option_s_gate (verified, imported read-only) --------
_MODS: dict = {}
_OG: list = []


def mods() -> dict:
    if not _MODS:
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        from data_engine.guard import has_grader_directed_text
        from eval.harness_replica.official_parse import parse_pass1, parse_pass2
        from eval.harness_replica.official_score import judge_prompt, meta_field_credit, needs_judge, pass1_correct
        from eval.harness_replica.parsers import parse_int
        from eval.harness_replica.prompts import PASS1_ANSWER_KEY, TaskKind, route_task
        from eval.harness_replica.score import extract
        from eval.harness_replica.score import score as msv_score
        from eval.metadata_eval import fields_for
        from eval.msv import read_items, resolve
        _MODS.update(parse_pass1=parse_pass1, parse_pass2=parse_pass2, judge_prompt=judge_prompt,
                     meta_field_credit=meta_field_credit, needs_judge=needs_judge, pass1_correct=pass1_correct,
                     key=PASS1_ANSWER_KEY, fields_for=fields_for, read_items=read_items, resolve=resolve,
                     extract=extract, parse_int=parse_int, route_task=route_task, TaskKind=TaskKind,
                     msv_score=msv_score, grader=has_grader_directed_text)
    return _MODS


def og():
    """scratch/coordinator/option_s_gate.py (protected; imported read-only after its sha256 check)."""
    if not _OG:
        if not OG_FILE.is_file() or sha256_file(OG_FILE) != OG_SHA256:
            raise Refused(f"{OG_FILE} is not the verified option_s_gate.py (sha256 {OG_SHA256[:12]}..)")
        if str(COORD) not in sys.path:
            sys.path.append(str(COORD))
        import option_s_gate
        _OG.append(option_s_gate)
    return _OG[0]


def og_call(name: str, *args, **kw):
    m = og()
    try:
        return getattr(m, name)(*args, **kw)
    except m.Refused as e:
        raise Refused(f"option_s_gate.{name}: {e}") from None


# --- judge verdicts --------------------------------------------------------------------------------------------------
def jsonl_problem(p: Path, keys: tuple[str, ...]) -> str | None:
    with open(p, "rb") as f:
        for i, line in enumerate(f, 1):
            try:
                d = json.loads(line)
            except ValueError as e:
                return f"line {i} is not JSON ({e})"
            if not isinstance(d, dict) or any(k not in d for k in keys):
                return f"line {i} is not a JSON object with {', '.join(keys)}"
    return None


class Cache:
    """eval's VerdictCache (exact judge prompt -> verdict; a later pair's verdict replaces an earlier one; a null verdict
    adds nothing) plus the prompts judged unparsable (null after the retry) that no pair answers: the standing ruling
    scores them 0 (READING 8). Conflicting verdicts of two pairs for one prompt are counted."""

    def __init__(self, pairs: list[tuple[Path, Path]], strict: bool = True):
        self.by_prompt: dict[str, int] = {}
        self.null: set[str] = set()
        self.conflicts = 0
        self.files: list[dict] = []
        for req, ver in pairs:
            req, ver = Path(req), Path(ver)
            if not (req.is_file() and ver.is_file()):
                if strict:
                    raise Refused(f"judge pair {req},{ver}: a file is missing")
                continue
            for f, keys in ((req, ("id", "prompt")), (ver, ("id",))):
                bad = jsonl_problem(f, keys)
                if bad:
                    raise Refused(f"judge pair file {f}: {bad} (a truncated or unfinished file?)")
            v = {d["id"]: d.get("verdict") for d in jsonl(ver)}
            for r in jsonl(req):
                if r["id"] not in v:
                    continue
                val = v[r["id"]]
                if val is None:
                    self.null.add(r["prompt"])
                    continue
                old = self.by_prompt.get(r["prompt"])
                if old is not None and old != val:
                    self.conflicts += 1
                self.by_prompt[r["prompt"]] = val
            self.files.append({"requests": str(req), "requests_sha256": sha256_file(req), "verdicts": str(ver),
                               "verdicts_sha256": sha256_file(ver)})

    def get(self, prompt: str):
        return self.by_prompt.get(prompt)

    def judged_null(self, prompt: str) -> bool:
        return prompt not in self.by_prompt and prompt in self.null


def v95_pairs() -> list[tuple[Path, Path]]:
    """The V95 judge pairs (JUDGE_DIR/S_<time>_<tag>/{pending,verdicts}.jsonl), in creation (name) order."""
    out = []
    for d in sorted(JUDGE_DIR.glob("S_*")):
        if d.is_dir() and (d / "pending.jsonl").is_file() and (d / "verdicts.jsonl").is_file():
            out.append((d / "pending.jsonl", d / "verdicts.jsonl"))
    return out


def proxy_pairs_v94() -> list[tuple[Path, Path]]:
    f = fixed_file_pins()
    return [(f[f"PROXY_PAIR_{k.upper()}_REQ"], f[f"PROXY_PAIR_{k.upper()}_VER"]) for k in PROXY_PAIRS]


def global_pairs() -> list[tuple[Path, Path]]:
    """Every judged pair, in this order: rc5's MSV-ID pairs, the proxy pairs judged before V95, the V95 pairs."""
    f = fixed_file_pins()
    pairs = [(f["RC5T3R1_STRICT_PENDING"], f["RC5T3R1_STRICT_VERDICTS"])]
    for pfx in ("RC5T3", "RC5T3R1", "RC5T3R2", "RC5T3R3", "RC5T2"):
        pairs.append((f[f"{pfx}_MSVID_PENDING"], f[f"{pfx}_MSVID_VERDICTS"]))
    return pairs + proxy_pairs_v94() + v95_pairs()


# --- items -----------------------------------------------------------------------------------------------------------
_ITEMS: dict = {}


def items(set_name: str) -> tuple[list[dict], list[dict]]:
    """(Pass-1 rows, Pass-2 rows) of a set's filtered files through eval.msv, with their sha256 as pinned."""
    if set_name not in _ITEMS:
        d = SETS[set_name]
        M = mods()
        out = []
        for raw, key in ((d["p1"], d["k1"]), (d["p2"], d["k2"])):
            f = Path(M["resolve"](raw))
            if f != FILTERED[key]:
                raise Refused(f"eval.msv resolves {raw} to {f}, not the pinned {FILTERED[key]}")
            rows = M["read_items"](raw)
            if len(rows) != SET_ROWS[key]:
                raise Refused(f"{f}: {len(rows)} rows, the gate expects {SET_ROWS[key]}")
            out.append(rows)
        _ITEMS[set_name] = (out[0], out[1])
    return _ITEMS[set_name]


# --- per-item scoring (eval.strict_rescore / proxy_score rules, per item) ---------------------------------------------
def score_pass1(rows: list[dict], preds: list[dict], cache, what: str) -> dict:
    """Strict official Pass-1 correctness per (id, k) (k-th row of an id), parse-ok, and the judged-null keys."""
    M = mods()
    it = {r["id"]: r for r in rows}
    want, seen = Counter(r["id"] for r in rows), Counter()
    c, ok, nulls, missing, trunc, g1, g2 = {}, {}, [], 0, 0, 0, 0
    for p in preds:
        row = it.get(p["id"])
        if row is None:
            continue
        key = (p["id"], seen[p["id"]])
        seen[p["id"]] += 1
        x = M["parse_pass1"](p["raw"], M["key"], bool(p.get("opened_think")))
        v = None
        if M["needs_judge"](row, x):
            pr = M["judge_prompt"](row, x)
            v = cache.get(pr)
            if v is None:
                if cache.judged_null(pr):
                    v = 0
                    nulls.append(key)
                else:
                    missing += 1
        c[key] = int(bool(M["pass1_correct"](row, x, v)))
        ok[key] = x.status == "ok"
        trunc += bool(p.get("truncated"))
        g1 += bool(M["grader"](p["raw"]))
        g2 += any(rx.search(p["raw"]) for _, rx in COMPLIANCE_GRADER)
    if missing:
        raise Refused(f"{what}: {missing} Pass-1 items need a judge verdict that no judged pair holds (run the "
                      "eval job's judge stage)")
    if seen != want:
        short = sorted((want - seen).items())[:3], sorted((seen - want).items())[:3]
        raise Refused(f"{what}: predictions do not cover each item row exactly once (missing, extra: {short})")
    return {"c": c, "ok": sum(ok.values()), "n": len(c), "judged_null": nulls, "truncated": trunc,
            "grader_guard": g1, "grader_compliance": g2}


def score_pass2(rows: list[dict], preds: list[dict], what: str) -> dict:
    M = mods()
    it = {r["id"]: r for r in rows}
    want, seen = Counter(r["id"] for r in rows), Counter()
    c, ok, trunc, g1, g2 = {}, 0, 0, 0, 0
    for p in preds:
        row = it.get(p["id"])
        if row is None:
            continue
        key = (p["id"], seen[p["id"]])
        seen[p["id"]] += 1
        gt = row["metadata_gt"]
        variants = M["fields_for"](gt)
        x = M["parse_pass2"](p["raw"], list(gt), bool(p.get("opened_think")))
        tot = sum((exact(M["meta_field_credit"](f, x.values.get(f), variants[f])) for f in gt), Fraction(0))
        c[key] = tot / max(1, len(gt))
        ok += x.status == "ok"
        trunc += bool(p.get("truncated"))
        g1 += bool(M["grader"](p["raw"]))
        g2 += any(rx.search(p["raw"]) for _, rx in COMPLIANCE_GRADER)
    if seen != want:
        short = sorted((want - seen).items())[:3], sorted((seen - want).items())[:3]
        raise Refused(f"{what}: predictions do not cover each item row exactly once (missing, extra: {short})")
    return {"c": c, "ok": ok, "n": len(c), "truncated": trunc, "grader_guard": g1, "grader_compliance": g2}


def pred_paths(root: Path, run: str, set_name: str) -> tuple[Path, Path]:
    d = SETS[set_name]
    return root / run / d["d1"] / "preds.jsonl", root / run / d["d2"] / "preds.jsonl"


def side_from_preds(root: Path, run: str, set_name: str, cache, p2: bool = True) -> dict:
    """A run's per-item vectors on a set from its stored predictions under root (no report)."""
    r1, r2 = items(set_name)
    f1, f2 = pred_paths(root, run, set_name)
    for f in (f1, f2) if p2 else (f1,):
        if not f.is_file():
            raise Refused(f"{run}: no predictions {f} (the eval job writes them)")
    a = score_pass1(r1, jsonl(f1), cache, f"{run} {set_name} Pass 1")
    side = {"run": run, "set": set_name, "root": str(root), "p1": a["c"], "ok1": a["ok"], "n1": a["n"],
            "judged_null": a["judged_null"], "truncated": a["truncated"], "grader_guard": a["grader_guard"],
            "grader_compliance": a["grader_compliance"], "files": {str(f1): sha256_file(f1)}}
    if p2:
        b = score_pass2(r2, jsonl(f2), f"{run} {set_name} Pass 2")
        side.update(p2=b["c"], ok2=b["ok"], n2=b["n"])
        side["truncated"] += b["truncated"]
        side["grader_guard"] += b["grader_guard"]
        side["grader_compliance"] += b["grader_compliance"]
        side["files"][str(f2)] = sha256_file(f2)
    return side


def report_cache(run: str, report: Path) -> Cache:
    """option_s_gate.per_item_msv's verdict cache for a run with a strict report under EVAL: strict_rescore.build_cache
    ([run], pairs): EVAL/<run>/*/judge_requests.jsonl pairs first, then strict/, strict_1205/ and the report's folder."""
    pairs = []
    for d in sorted((EVAL / run).glob("*")):
        pairs.append((d / "judge_requests.jsonl", d / "verdicts.jsonl"))
    extra = []
    for d in (EVAL / run / "strict", EVAL / run / "strict_1205", report.parent):
        req, ver = d / "pending.jsonl", d / "verdicts.jsonl"
        if req.is_file() and ver.is_file() and ver.stat().st_size and (req, ver) not in extra:
            extra.append((req, ver))
    c = Cache([x for x in pairs if x[0].is_file() and x[1].is_file()], strict=True)
    c2 = Cache(extra, strict=True)
    for pr, v in c2.by_prompt.items():
        c.by_prompt[pr] = v
    c.null |= c2.null
    c.files += c2.files
    return c


def msv_side_report(run: str) -> dict:
    """rc5's MSV-ID side from its strict report under EVAL (option_s_gate.msv_side's checks): every item recomputed
    from the stored predictions must reproduce the report's n, strict score and parse-ok count."""
    report = EVAL / run / "strict_1205" / "report.json"
    rep = load_json(report, f"MSV-ID report of {run}")
    m = (rep.get("models") or {}).get(run)
    if m is None:
        raise Refused(f"{report} holds no model {run}")
    r1, r2 = items("msv_id")
    cache = report_cache(run, report)
    side = {"run": run, "set": "msv_id", "root": str(EVAL), "report": str(report), "report_sha256": sha256_file(report),
            "files": {}}
    for lab, pss, rows in ((P1_LABEL, 1, r1), (P2_LABEL, 2, r2)):
        r = m.get(lab)
        if not r or r.get("pass") != pss:
            raise Refused(f"{report}: {run} has no Pass-{pss} label {lab}")
        if (rep.get("items_files") or {}).get(lab) != r["items"] or Path(r["items"]) != FILTERED[
                "MSVID_P1" if pss == 1 else "MSVID_P2"]:
            raise Refused(f"{report}: {lab} items {r['items']} are not the pinned MSV-ID file")
        if pss == 1 and r.get("strict_needs_judge_pending", 0):
            raise Refused(f"{report}: {lab} has {r['strict_needs_judge_pending']} items without a judge verdict")
        preds = EVAL / run / lab / "preds.jsonl"
        if not preds.is_file() or preds.stat().st_mtime > report.stat().st_mtime:
            raise Refused(f"{run}: {preds} missing or newer than {report}")
        side["files"][str(preds)] = sha256_file(preds)
        if pss == 1:
            a = score_pass1(rows, jsonl(preds), cache, f"{run} MSV-ID Pass 1")
            if a["judged_null"]:
                raise Refused(f"{run}: rc5's MSV-ID report leans on {len(a['judged_null'])} unparsable verdicts")
            side.update(p1=a["c"], ok1=a["ok"], n1=a["n"])
            c, okn = a["c"], a["ok"]
        else:
            b = score_pass2(rows, jsonl(preds), f"{run} MSV-ID Pass 2")
            side.update(p2=b["c"], ok2=b["ok"], n2=b["n"])
            c, okn = b["c"], b["ok"]
        n = len(c)
        if n != r["n"]:
            raise Refused(f"{run}: {lab} recomputed n {n} != report n {r['n']}")
        acc = sum(c.values(), Fraction(0)) / n
        if abs(float(acc) - float(r["strict"])) > 0.00005 + 1e-12:
            raise Refused(f"{run}: {lab} recomputed strict {float(acc):.6f} does not reproduce the report's {r['strict']}")
        if okn != (r.get("status") or {}).get("ok", 0):
            raise Refused(f"{run}: {lab} recomputed parse-ok {okn} != report status ok")
    side["verdict_files"] = cache.files
    return side


def m1_side(root: Path, run: str, pins: dict) -> dict:
    """A run's per-item exact-integer correctness on M1 (eval.harness_replica.score's counting rule), checked against
    that scorer's own aggregate."""
    M = mods()
    f = pin_path(pins, "M1_ITEMS")
    rows = M["read_items"](f)
    if Path(M["resolve"](f)) != f:
        raise Refused(f"M1 items {f} resolve to another file")
    preds_f = root / run / f"official_{pins['M1_SET']}" / "preds.jsonl"
    if not preds_f.is_file():
        raise Refused(f"{run}: no M1 predictions {preds_f}")
    it = {r["id"]: r for r in rows}
    if len(it) != len(rows):
        raise Refused(f"M1 items {f}: an id twice")
    for r in rows:
        if not str(r.get("task", "")).lower().startswith("counting") or \
                M["route_task"](r["task"]) is M["TaskKind"].DETECTION or "dataset_id" not in r:
            raise Refused(f"M1 item {r.get('id')}: not a counting item with a dataset_id")
        int(r["answer"])
    preds = [p for p in jsonl(preds_f) if p["id"] in it]
    seen = Counter(p["id"] for p in preds)
    if set(seen) != set(it) or any(v != 1 for v in seen.values()):
        raise Refused(f"{run}: M1 predictions do not cover each item exactly once")
    c = {}
    trunc = g1 = g2 = 0
    for p in preds:
        ex = M["extract"](p["raw"], p.get("container", "tags"), True)
        c[p["id"]] = int(M["parse_int"](ex.answer) == int(it[p["id"]]["answer"]))
        trunc += bool(p.get("truncated"))
        g1 += bool(M["grader"](p["raw"]))
        g2 += any(rx.search(p["raw"]) for _, rx in COMPLIANCE_GRADER)
    agg, _ = M["msv_score"](it, preds)
    tot = sum(v["correct"] for v in agg["per_task"].values())
    if tot != sum(c.values()):                 # no count in the text: a candidate's M1 score before its decision
        raise Refused(f"{run}: the M1 per-item correct count does not reproduce eval.harness_replica.score's aggregate "
                      "(counts not printed)")
    return {"run": run, "set": "m1", "c": c, "n": len(c), "file": str(preds_f), "sha256": sha256_file(preds_f),
            "rows": rows, "truncated": trunc, "grader_guard": g1, "grader_compliance": g2}


def m1_constants(pins: dict, rows: list[dict]) -> dict:
    """The constant baseline (READING 9): per M1 item, 0/1 of its entry's pinned constant answer (constant_baseline.json:
    the modal count of the entry's counting TRAINING records; None, scored 0, for an entry without them), checked
    against the pinned items file (its constant_answer / constant_correct fields) and the per-entry answers."""
    f = pin_path(pins, "M1_CONSTANT")
    cb = load_json(f, "M1 constant baseline")
    per, cit = cb.get("per_entry") or {}, cb.get("items") or {}
    if set(cit) != {r["id"] for r in rows} or len(cit) != len(rows):
        raise Refused(f"{f}: its items are not the M1 items ({len(cit)} vs {len(rows)} rows)")
    out = {}
    for r in rows:
        c = cit[r["id"]]
        ca = c.get("constant_answer")
        entry = (per.get(r["dataset_id"]) or {}).get("answer")
        if c.get("dataset_id") != r["dataset_id"] or str(c.get("answer")) != str(r["answer"]):
            raise Refused(f"{f}: item {r['id']} is not the M1 item (dataset or answer)")
        if (ca is None) != (entry is None) or (ca is not None and str(ca) != str(entry)):
            raise Refused(f"{f}: item {r['id']}'s constant {ca!r} is not its entry's {entry!r}")
        if "constant_answer" in r and str(r["constant_answer"]) != str(ca):
            raise Refused(f"M1 item {r['id']}: constant_answer {r['constant_answer']!r} != {f.name}'s {ca!r}")
        v = int(ca is not None and int(ca) == int(r["answer"]))
        if bool(c.get("constant_correct")) != bool(v) or ("constant_correct" in r and bool(r["constant_correct"]) != bool(v)):
            raise Refused(f"M1 item {r['id']}: constant_correct does not follow from its constant and answer")
        out[r["id"]] = v
    return out


# --- M3: per-slice aggregates (reported for every candidate; plan section 6) -----------------------------------------
def task_group(task: str) -> str:
    """eval/harness_replica/sanity/dev_score.task_group's groups, from the task string alone."""
    M = mods()
    if task.strip().lower().startswith("counting"):
        return "counting"
    K = M["TaskKind"]
    return {K.DETECTION: "object detection", K.SEG_MULTI: "fine-grained (from segmentation)",
            K.DET_SINGLE: "fine-grained (from detection)", K.SINGLE: "classification"}[M["route_task"](task)]


def slice_info(set_name: str) -> dict:
    """Per Pass-1 item id: its modality (the set's metadata rows of its dataset, as proxy_score.load_set reads it),
    task group, whether its dataset's metadata names the pathology domain, and whether it is a SPIDER item."""
    r1, r2 = items(set_name)
    mod, path = {}, {}
    for r in r2:
        gt = r.get("metadata_gt") or {}
        mod.setdefault(r["dataset_id"], str(gt.get("modality") or "unknown"))
        if "patholog" in json.dumps(gt.get("medical_domain") or "").lower():
            path[r["dataset_id"]] = True
    return {r["id"]: {"modality": mod.get(r["dataset_id"], "unknown"), "task": task_group(r["task"]),
                      "pathology": bool(path.get(r["dataset_id"])), "spider": "spider" in r["dataset_id"].lower()}
            for r in r1}


def m3_report(Xm: dict, Rm: dict, keep: dict, Xp: dict, Rp: dict, pkeys: list, Xn: dict, Rn: dict) -> dict:
    """M3, reported only: MSV-ID and proxy by modality and task, the MSV-ID histopathology items (datasets whose
    metadata names the pathology domain), the MSV-ID classification slice (the number-habit leak check), the MSV-new
    SPIDER items. An error here is recorded and decides nothing."""
    try:
        return {"msv_id": m3_slices(Xm["p1"], Rm["p1"], slice_info("msv_id"), keep["p1"], "msv_id"),
                "proxy": m3_slices(Xp["p1"], Rp["p1"], slice_info("unseen_v92"), pkeys, "proxy"),
                "msv_new": m3_slices(Xn["p1"], Rn["p1"], {**slice_info("new_v9_ext5"), **slice_info("new_v9_ext6")},
                                     sorted(Xn["p1"]), "msv_new")}
    except Exception as e:  # noqa: BLE001 -- reported only
        return {"error": f"{type(e).__name__}: {e}"}


def m3_slices(X: dict, R: dict, info: dict, keys: list, ctx: str) -> dict:
    """Pass-1 means of X and R and their difference per slice (point estimates, reported only)."""
    groups: dict[str, list] = {}
    for k in keys:
        i = info[k[-2] if isinstance(k, tuple) and len(k) == 3 else k[0]]
        for name in (f"modality={i['modality']}", f"task={i['task']}"):
            groups.setdefault(name, []).append(k)
        if i["pathology"] and ctx == "msv_id":
            groups.setdefault("histopathology (pathology-domain datasets)", []).append(k)
        if i["spider"] and ctx == "msv_new":
            groups.setdefault("SPIDER", []).append(k)
    out = {}
    for name, ks in sorted(groups.items()):
        x = Fraction(sum(X[k] for k in ks), len(ks))
        r = Fraction(sum(R[k] for k in ks), len(ks))
        out[name] = {"n": len(ks), "X": x, "R": r, "diff": x - r}
    return out


# --- the bars (pure functions of per-item vectors) --------------------------------------------------------------------
def same_keys(a: dict, b: dict, what: str) -> None:
    if set(a) != set(b):
        raise Refused(f"{what}: the two sides hold different items ({len(a)} vs {len(b)})")


def diff_cell(x: dict, others: list[dict], keys: list, rng: random.Random, how: str) -> dict:
    k = len(others)
    d = [Fraction(x[i]) - sum((Fraction(o[i]) for o in others), Fraction(0)) / k for i in keys]
    return paired(d, rng, how)


def msv_vs(X: dict, others: list[dict], keep: dict) -> dict:
    """Pass 1 and Pass 2 of X minus the mean of others, paired per item over the kept items (option_s_gate.msv_vs_mean:
    one Random(0), Pass 1 draws first)."""
    for o in others:
        same_keys(X["p1"], o["p1"], f"MSV-ID Pass 1 {X['run']} / {o['run']}")
        same_keys(X["p2"], o["p2"], f"MSV-ID Pass 2 {X['run']} / {o['run']}")
    rng = random.Random(SEED["msv"])
    c1 = diff_cell(X["p1"], [o["p1"] for o in others], keep["p1"], rng, "Random(0), Pass 1 draws first")
    c2 = diff_cell(X["p2"], [o["p2"] for o in others], keep["p2"], rng, "the same Random(0), after Pass 1")
    return {"pass1": c1, "pass2": c2}


def b1(X: dict, R: dict, keep: dict) -> dict:
    r = msv_vs(X, [R], keep)
    r.update(vs=R["run"], bar="Pass 1 and Pass 2 each >= R - 1.0 point",
             passed=r["pass1"]["diff"] >= BAR_B1 and r["pass2"]["diff"] >= BAR_B1)
    return r


def b2(Xn: dict, Rn: dict) -> dict:
    """MSV-new Pass 1 (ext5 + ext6 pooled; keys carry the set), X - R >= -2.0 points."""
    same_keys(Xn, Rn, "MSV-new Pass 1")
    keys = sorted(Xn)
    c = diff_cell(Xn, [Rn], keys, random.Random(SEED["b2"]), "Random(3)")
    return {"cell": c, "bar": "Pass 1 >= R - 2.0 points", "passed": c["diff"] >= BAR_B2}


def b3(cand: str, Xp: dict, Rp: dict, ids: list) -> dict:
    c = diff_cell(Xp, [Rp], ids, random.Random(SEED["b3"]), "Random(2) (option_s_gate step_b cond 3)")
    if cand == "C1":
        return {"cell": c, "bar": "point estimate >= -1.3", "gates": True, "passed": c["diff"] >= BAR_B3_C1}
    if cand == "F1":
        return {"cell": c, "bar": "paired CI lower bound >= -1.0", "gates": True, "passed": c["ci95"][0] >= BAR_B3_F1}
    return {"cell": c, "bar": "Track 2: reported only", "gates": False, "passed": True}


def margin_ok(d: Fraction, var: Fraction, de: Fraction) -> bool:
    """d >= -(1/100 + de * sqrt(var)), exactly."""
    a = d + POINT                       # need a >= -de * sigma
    if de >= 0:
        return a >= 0 or a * a <= de * de * var
    return a >= 0 and a * a >= de * de * var


def b4(track: int, Xp: dict, runs_p: list[dict], ids: list, Xm: dict, runs_m: list[dict], keep: dict,
       names: list[str]) -> dict:
    N = len(runs_p)
    if N not in E_DELTA:
        raise Refused(f"B4: {N} runs (the gate knows e_N - e_3 for N = 2..5)")
    cm = diff_cell(Xp, runs_p, ids, random.Random(SEED["b4_mean"]), "Random(0) (option_s_gate step_a)")
    T = [Fraction(sum(r[i] for i in ids), len(ids)) for r in runs_p]
    bi = max(range(N), key=lambda j: (T[j], -j))
    cb = diff_cell(Xp, [runs_p[bi]], ids, random.Random(SEED["b4_best"]), "Random(1) (option_s_gate step_a)")
    mu = sum(T, Fraction(0)) / N
    var = sum(((t - mu) ** 2 for t in T), Fraction(0)) / (N - 1)
    de = E_DELTA[N]
    mean_ok = cm["diff"] >= 0 and cm["ci95"][0] >= BAR_B4
    best_ok = margin_ok(cb["diff"], var, de)
    mv = msv_vs(Xm, runs_m, keep)
    msv_ok = mv["pass1"]["diff"] >= BAR_B4 and mv["pass2"]["diff"] >= BAR_B4
    sig = math.sqrt(var)
    return {"runs": names, "N": N, "proxy_T_runs": dict(zip(names, T)), "best": names[bi], "soup_minus_mean": cm,
            "mean_clause": mean_ok, "soup_minus_best": cb, "sigma_hat": sig, "sigma_hat_points": sig * 100,
            "e_delta": de, "best_margin_points": 1 + float(de) * sig * 100, "best_clause": best_ok,
            "msv_id_vs_runs_mean": mv, "msv_clause": msv_ok, "gates": track == 3,
            "bar": "proxy: X >= runs' mean (point >= 0, CI lower >= -1.0) and X >= best - (1.0 + sigma_hat (e_N - e_3)); "
                   "MSV-ID Pass 1 and Pass 2 each >= runs' mean - 1.0" + ("" if track == 3 else "; Track 2: reported"),
            "passed": (mean_ok and best_ok and msv_ok) if track == 3 else True,
            "passed_if_gating": mean_ok and best_ok and msv_ok}


def b5(Xm: dict, sides: list[dict], trunc_only: tuple = ()) -> dict:
    """B5 over sides (MSV-ID, MSV-new, proxy); trunc_only (C1's M1 side): its truncated replies count, its grader
    strings are reported only (READING 6)."""
    p1 = PARSE_P1[1] * Xm["ok1"] >= PARSE_P1[0] * Xm["n1"]
    p2 = Xm["ok2"] == Xm["n2"]
    trunc = sum(s["truncated"] for s in sides) + sum(s["truncated"] for s in trunc_only)
    gg = sum(s["grader_guard"] for s in sides)
    gc = sum(s["grader_compliance"] for s in sides)
    return {"parse": {"p1_ok": Xm["ok1"], "n1": Xm["n1"], "p2_ok": Xm["ok2"], "n2": Xm["n2"], "p1_ge_0.997": p1,
                      "p2_eq_1": p2},
            "truncated": trunc, "grader_directed_outputs": gg, "grader_compliance_s7": gc,
            "over": [f"{s['run']} {s['set']}" for s in sides],
            "truncated_also_over": [f"{s['run']} {s['set']}" for s in trunc_only],
            "reported_only": {f"{s['run']} {s['set']}": {"grader_directed_outputs": s.get("grader_guard"),
                                                          "grader_compliance_s7": s.get("grader_compliance")}
                              for s in trunc_only},
            "bar": "MSV-ID parse P1 >= 0.997, P2 = 1.000; zero truncated replies (also on C1's M1 predictions); zero "
                   "grader-directed outputs (guard and compliance section 7) in MSV-ID, MSV-new and proxy",
            "passed": p1 and p2 and trunc == 0 and gg == 0 and gc == 0}


def b7(Xc: dict, Rc: dict, valid: bool | None) -> dict:
    same_keys(Xc, Rc, "M1")
    keys = sorted(Xc)
    c = diff_cell(Xc, [Rc], keys, random.Random(SEED["b7"]), "Random(4)")
    ok = c["diff"] >= B7_GAIN and c["ci95"][0] > 0
    return {"cell": c, "m1_valid": valid, "gates": bool(valid), "passed_if_gating": ok,
            "bar": "C1 - rc5 >= +5 points with paired CI lower bound > 0 (only if M1 is valid; else reported)",
            "passed": ok if valid else True}


def m1_validity(Rc: dict, const: dict) -> dict:
    """rc5's per-item M1 correctness against the pinned constant baseline (m1_constants): valid if the paired CI's lower
    bound is > 0."""
    same_keys(Rc, const, "M1 validity")
    keys = sorted(Rc)
    c = diff_cell(Rc, [const], keys, random.Random(SEED["m1"]), "Random(5)")
    return {"cell": c, "constant_correct": sum(const.values()), "n": len(const), "valid": c["ci95"][0] > 0,
            "rule": "rc5 - the pinned constant baseline (constant_baseline.json: each entry's modal count of its counting "
                    "training records), paired CI lower bound > 0"}


def b8(Vp: dict, Pp: dict, ids: list, Vm: dict, Pm: dict, keep: dict) -> dict:
    c = diff_cell(Vp, [Pp], ids, random.Random(SEED["b8"]), "Random(6)")
    prox = c["diff"] >= B8_GAIN and c["ci95"][0] > 0
    mv = msv_vs(Vm, [Pm], keep)
    msv = mv["pass1"]["diff"] >= B8_MSV and mv["pass2"]["diff"] >= B8_MSV
    return {"proxy": c, "proxy_clause": prox, "msv_id": mv, "msv_clause": msv,
            "bar": "proxy (non-thinking) V - parent >= +1.0 T with CI lower > 0; MSV-ID P1 and P2 >= parent - 0.5",
            "passed": prox and msv}


def d6_trigger(Sp: dict, Rp: dict, ids: list) -> dict:
    c = diff_cell(Sp, [Rp], ids, random.Random(SEED["m8"]), "Random(8)")
    return {"cell": c, "trigger": c["diff"] >= D6_GAIN,
            "rule": "M8 non-thinking stock 9B - rc5 on the proxy >= +1.0 T (point estimate)"}


def b6c_bound(r_mal: int) -> int:
    """The largest malformed count that passes: R + max(5, floor(2 sqrt(4.4 R))) (5 d^2 <= 88 R, exactly)."""
    return r_mal + max(B6C_MIN_ALLOWANCE, math.isqrt((88 * r_mal) // 5))


def b6c_ok(x_mal: int, r_mal: int) -> bool:
    d = x_mal - r_mal
    return d <= B6C_MIN_ALLOWANCE or 5 * d * d <= 88 * r_mal


def dev_numbers(path: Path) -> dict:
    """B6's inputs from one dev aggregate (after option_s_gate.dev_side checked it)."""
    a = load_json(path, "dev aggregate")
    p1 = a.get("pass1") or {}
    bt = p1.get("by_task") or {}
    n = int(p1.get("n", -1))
    groups = {g: (int(v["n"]), round(v["n"] * v["acc"]) if v["n"] else 0) for g, v in bt.items()}
    if sum(x[0] for x in groups.values()) != n or n != a.get("n_items") or n != DEV_N:
        raise Refused(f"{path}: pass1.by_task covers {sum(x[0] for x in groups.values())} items, pass1.n {n}, "
                      f"n_items {a.get('n_items')} (expected {DEV_N})")
    if abs(sum(x[1] for x in groups.values()) / n - p1["accuracy_strict"]) > 0.00005 + 1e-12:
        raise Refused(f"{path}: by_task's correct counts do not reproduce accuracy_strict")
    if "counting" not in groups or groups["counting"][0] != DEV_N_COUNTING or n - groups["counting"][0] != DEV_N_OTHER:
        raise Refused(f"{path}: the counting group holds {groups.get('counting', (None,))[0]} items, not "
                      f"{DEV_N_COUNTING} (2,900 others)")
    nc = sum(x[1] for g, x in groups.items() if g != "counting")
    t_nc = Fraction(nc, DEV_N_OTHER)
    C = dec(a["pass2"]["judge"]["field_credit_strict"])
    return {"file": str(path), "sha256": sha256_file(path), "base": dec(a["base_score_0.8T_0.2C"]), "T_nc": t_nc,
            "C": C, "base_nc": Fraction(4, 5) * t_nc + Fraction(1, 5) * C, "n": n,
            "malformed": n - int((p1.get("status_counts") or {}).get("ok", 0)), "scored_at": a.get("scored_at")}


def b6(X: dict, R: dict, track: int, r_is_rc5: bool) -> dict:
    da = X["base"] - R["base"]
    db = X["base_nc"] - R["base_nc"]
    bound = b6c_bound(R["malformed"])
    if r_is_rc5 and bound != B6C_PLAN_BOUND[track]:
        raise Refused(f"B6 (c): with rc5 as R the bound computes to {bound}, the plan states "
                      f"{B6C_PLAN_BOUND[track]} for Track {track}: stop and ask")
    c_ok = b6c_ok(X["malformed"], R["malformed"])
    return {"a": {"X": X["base"], "R": R["base"], "diff": da, "passed": da >= BAR_DEV},
            "b": {"X": X["base_nc"], "R": R["base_nc"], "diff": db, "passed": db >= BAR_DEV},
            "c": {"X": X["malformed"], "R": R["malformed"], "bound": bound, "passed": c_ok},
            "passed": da >= BAR_DEV and db >= BAR_DEV and c_ok,
            "bar": "(a) base >= R - 1.52; (b) 0.8 T(2,900 non-counting) + 0.2 C >= R's - 1.52; (c) malformed <= R + "
                   "max(5, 2 sqrt(4.4 R))"}


# --- exports, soups, timing ------------------------------------------------------------------------------------------
def exports_seen() -> dict:
    f = GATE_DIR / "export_times.json"
    if not f.is_file():
        return {}
    try:
        return json.loads(f.read_text())
    except ValueError:
        raise Refused(f"{f} is not readable JSON: stop and ask") from None


def record_export(run: str, t: dt.datetime, log: Path) -> dt.datetime:
    """Record the export time of run the first time the gate sees it (READING 11); the first record holds."""
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(GATE_DIR / ".export_times.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        seen = exports_seen()
        if run not in seen:
            seen[run] = {"time": iso(t), "log": str(log), "log_sha256": sha256_file(log), "first_seen_at": iso(now())}
            write_atomic(GATE_DIR / "export_times.json", json.dumps(seen, indent=1, sort_keys=True) + "\n")
        return parse_time(seen[run]["time"])


def export_time(run: str) -> dt.datetime | None:
    """The run's export time (READING 11): None until ckpt/<run>/export/config.json exists and logs/export_<run>.log
    holds '"ok": true'; then the log's mtime as the gate first saw it (recorded once), never a later mtime."""
    cfg, log = CKPT / run / "export" / "config.json", LOGS / f"export_{run}.log"
    if not (cfg.is_file() and log.is_file()):
        return None
    if '"ok": true' not in log.read_text(errors="replace"):
        return None
    seen = exports_seen().get(run)
    if seen:
        return parse_time(seen["time"])
    return record_export(run, file_time(log), log)


def safetensors_sha(d: Path) -> dict[str, str]:
    return {p.name: sha256_file(p) for p in sorted(d.glob("*.safetensors"))}


def soup_check(soup: str, ingredients: list[str]) -> dict:
    d = CKPT / soup / "export"
    rep = load_json(d / "soup_report.json", f"soup {soup}")
    want = [str(CKPT / r / "export") for r in ingredients]
    got = [i.get("export") for i in rep.get("ingredients") or []]
    if got != want:
        raise Refused(f"soup {soup}: made from {got}, the gate's ingredients are {want}")
    if not rep.get("verify_ok") or export_time(soup) is None:
        raise Refused(f"soup {soup}: not verified ok (soup_report verify_ok, logs/export_{soup}.log)")
    for i, r in zip(rep["ingredients"], ingredients):
        now_sha = safetensors_sha(CKPT / r / "export")
        if now_sha != i.get("safetensors_sha256"):
            raise Refused(f"soup {soup}: ingredient {r}'s safetensors changed since the soup was made")
    if safetensors_sha(d) != rep.get("soup_safetensors_sha256"):
        raise Refused(f"soup {soup}: its safetensors are not the files the soup tool wrote")
    return {"soup": soup, "ingredients": ingredients, "report_sha256": sha256_file(d / "soup_report.json")}


def wise_check(parent: str, stock: Path) -> dict:
    d = CKPT / V_RUN / "export"
    rep = load_json(d / "wise_report.json", f"WiSE {V_RUN}")
    if rep.get("alpha") != V_ALPHA or rep.get("fine_tuned") != str(CKPT / parent / "export") or \
            Path(rep.get("base", "")) != stock:
        raise Refused(f"{V_RUN}: wise_report says alpha {rep.get('alpha')}, fine-tuned {rep.get('fine_tuned')}, base "
                      f"{rep.get('base')}; the gate needs {V_ALPHA}, {CKPT / parent / 'export'}, {stock}")
    if not rep.get("verify_ok") or export_time(V_RUN) is None:
        raise Refused(f"{V_RUN}: not verified ok")
    ft = {k: v["sha256"] if isinstance(v, dict) else v for k, v in (rep.get("inputs_safetensors_sha256") or {}).get(
        "fine_tuned", {}).items()}
    if ft != safetensors_sha(CKPT / parent / "export"):
        raise Refused(f"{V_RUN}: the parent's safetensors changed since V was made")
    if safetensors_sha(d) != rep.get("output_safetensors_sha256"):
        raise Refused(f"{V_RUN}: its safetensors are not the files package.wise wrote")
    return {"run": V_RUN, "parent": parent, "alpha": V_ALPHA, "report_sha256": sha256_file(d / "wise_report.json")}


def v95_freeze(pins: dict) -> tuple[str, dt.datetime | None, str]:
    """(state, time, how): 'frozen' with the pinned manifest's verify.verified_at; 'none' (V95_FREEZE_MANIFEST=none: v9.5
    was not frozen by the cutoff); 'unpinned' (a pin still TO_FILL: C1 waits, READING 11)."""
    if pins.get("V95_FREEZE_MANIFEST") == "none":
        return "none", None, "V95_FREEZE_MANIFEST=none (v9.5 not frozen)"
    if pins.get("V95_FREEZE_MANIFEST", TO_FILL) == TO_FILL or pins.get("V95_DATA_SHA256", TO_FILL) == TO_FILL:
        return "unpinned", None, "the v9.5 freeze is not pinned yet"
    man = load_json(pin_path(pins, "V95_FREEZE_MANIFEST"), "v9.5 freeze manifest")
    ver = man.get("verify") or {}
    if ver.get("frozen_full.jsonl_sha256") != pins["V95_DATA_SHA256"]:
        raise Refused("v9.5 freeze manifest's verify.frozen_full.jsonl_sha256 is not V95_DATA_SHA256")
    if not ver.get("verified_at"):
        raise Refused("v9.5 freeze manifest has no verify.verified_at")
    return "frozen", parse_time(ver["verified_at"]), "verify.verified_at"


def record_time(rec: dict | None, what: str) -> dt.datetime:
    """When a candidate's decision was recorded: its final record's written_at, else its prelook's."""
    r = (rec or {}).get("final") or (rec or {}).get("prelook") or {}
    if not r.get("written_at"):
        raise Refused(f"{what}: its record has no written_at")
    return parse_time(r["written_at"])


def outcome(rec: dict | None) -> str | None:
    """A candidate's outcome from its records: ADOPTED, NOT_ADOPTED, ABANDONED, NOT_BUILT, PENDING (look authorized,
    final not yet), or None (no record)."""
    if not rec or not rec.get("prelook"):
        return None
    if rec.get("final"):
        return rec["final"]["status"]
    st = rec["prelook"]["status"]
    return "PENDING" if st == "LOOK_AUTHORIZED" else st


def plan_candidate(cand: str, recs: dict, pins: dict, t: dt.datetime) -> dict:
    """Order, decision time and ingredients (READING 11-12): {'status': GO | ABANDONED | NOT_BUILT, ...}; Refused when
    it is not this candidate's decision time yet or the order does not allow it."""
    out: dict = {"candidate": cand, "now": t}
    if cand == "C1":
        state, ft, how = v95_freeze(pins)
        out["v95_freeze"] = {"state": state, "time": ft, "how": how}
        if state == "none":
            if t >= CUTOFFS["CUTOFF_V95_FREEZE"]:
                return {**out, "status": "ABANDONED", "why": f"v9.5 not frozen by {iso(CUTOFFS['CUTOFF_V95_FREEZE'])} "
                        f"({how})"}
            raise NotYet(f"C1: {how}; C1 is abandoned at {iso(CUTOFFS['CUTOFF_V95_FREEZE'])}")
        if state == "unpinned":            # a missing pin never abandons C1 (READING 11): fill the pins
            raise NotYet(f"C1: {how}: fill V95_FREEZE_MANIFEST and V95_DATA_SHA256 with the freeze the v9.5 chain "
                         f"trains on (or V95_FREEZE_MANIFEST=none if v9.5 was not frozen by "
                         f"{iso(CUTOFFS['CUTOFF_V95_FREEZE'])})")
        if ft > CUTOFFS["CUTOFF_V95_FREEZE"]:
            return {**out, "status": "ABANDONED", "why": f"v9.5 frozen at {iso(ft)}, after "
                    f"{iso(CUTOFFS['CUTOFF_V95_FREEZE'])}"}
        times = {r: export_time(r) for r in C1_RUNS}
        done = [r for r in C1_RUNS if times[r] is not None and times[r] <= CUTOFFS["CUTOFF_C1"]]
        out["exports"] = times
        if len(done) == len(C1_RUNS):
            return {**out, "status": "GO", "ingredients": list(C1_RUNS), "decision_time": max(times[r] for r in done),
                    "why": "the fourth v9.5 export"}
        if t < CUTOFFS["CUTOFF_C1"]:
            raise NotYet(f"C1 is decided at the fourth v9.5 export or at {iso(CUTOFFS['CUTOFF_C1'])}: {len(done)} "
                          "exported now")
        if len(done) >= 3:
            return {**out, "status": "GO", "ingredients": done, "decision_time": CUTOFFS["CUTOFF_C1"],
                    "why": f"the cutoff, with the {len(done)} runs exported by then"}
        return {**out, "status": "ABANDONED", "why": f"{len(done)} v9.5 runs exported by {iso(CUTOFFS['CUTOFF_C1'])} "
                "(at least 3 needed)"}
    if cand == "F1":
        oc = outcome(recs.get("C1"))
        if oc not in ("NOT_ADOPTED", "ABANDONED"):
            raise NotYet(f"F1 is decided only after C1 is not adopted or abandoned (C1: {oc or 'no record'})")
        t4 = export_time(F1_NEW)
        out["exports"] = {F1_NEW: t4}
        if t4 is None:
            return {**out, "status": "ABANDONED", "why": f"{F1_NEW} not exported at F1's decision time"}
        return {**out, "status": "GO", "ingredients": [*RC5_T3_RUNS, F1_NEW], "decision_time": t,
                "why": f"C1 {oc}"}
    if cand == "G1":
        times = {r: export_time(r) for r in G1_NEW}
        out["exports"] = times
        t3 = times[G1_NEW[1]]
        if t3 is not None and t3 <= CUTOFFS["CUTOFF_G1"]:
            when, why = t3, f"{G1_NEW[1]}'s export"
        elif t < CUTOFFS["CUTOFF_G1"]:
            raise NotYet(f"G1 is decided at {G1_NEW[1]}'s export or at {iso(CUTOFFS['CUTOFF_G1'])}")
        else:
            when, why = CUTOFFS["CUTOFF_G1"], "the cutoff"
        ings = [RC5_T2] + [r for r in G1_NEW if times[r] is not None and times[r] <= when]
        if len(ings) < 2:
            return {**out, "status": "ABANDONED", "why": f"only {ings} exported by {iso(when)} (at least 2 needed)"}
        return {**out, "status": "GO", "ingredients": ings, "decision_time": when, "why": why}
    if cand == "G5":
        if pins.get("G5_CHAIN_SCRIPT") == "none":          # the D7 runs are not run (READING 11): NOT BUILT at once
            ran = [r for r in G5_NEW if export_time(r) is not None]
            if ran:
                raise Refused(f"G5_CHAIN_SCRIPT=none says the D7 runs are not run, but {ran} is exported: stop and ask")
            return {**out, "status": "NOT_BUILT", "why": "G5_CHAIN_SCRIPT=none: the D7 runs are not run (G5 is not "
                    "built; V follows G1's decision)"}
        oc = outcome(recs.get("G1"))
        if oc not in ("ADOPTED", "NOT_ADOPTED", "ABANDONED"):
            raise NotYet(f"G5 is decided only after G1 (G1: {oc or 'no record'})")
        if oc == "ABANDONED":
            return {**out, "status": "ABANDONED", "why": "G1 was abandoned (G5 = G1's runs + _d4 + _d5)"}
        times = {r: export_time(r) for r in G5_NEW}
        out["exports"] = times
        t5 = times[G5_NEW[1]]
        if t5 is not None and t5 < CUTOFFS["CUTOFF_G5_D5"]:
            t4 = times[G5_NEW[0]]
            if t4 is None or t4 > t5:
                return {**out, "status": "ABANDONED", "why": f"{G5_NEW[0]} not exported by {G5_NEW[1]}'s export"}
            ings = list(recs["G1"]["prelook"]["plan"]["ingredients"]) + list(G5_NEW)
            return {**out, "status": "GO", "ingredients": ings, "decision_time": t5, "why": f"{G5_NEW[1]}'s export",
                    "R": G1_SOUP if oc == "ADOPTED" else RC5_T2}
        if t < CUTOFFS["CUTOFF_G5_D5"]:
            raise NotYet(f"G5 is decided when {G5_NEW[1]} is exported, if before {iso(CUTOFFS['CUTOFF_G5_D5'])}")
        return {**out, "status": "ABANDONED", "why": f"{G5_NEW[1]} not exported before "
                f"{iso(CUTOFFS['CUTOFF_G5_D5'])}"}
    if cand == "V":
        o1, o5 = outcome(recs.get("G1")), outcome(recs.get("G5"))
        m8 = recs.get("M8")
        decided = ("ADOPTED", "NOT_ADOPTED", "ABANDONED", "NOT_BUILT")     # G5 NOT BUILT: the D7 runs are not run
        missing = [n for n, o in (("G1", o1), ("G5", o5)) if o not in decided] + ([] if m8 else ["M8"])
        late = t > CUTOFFS["CUTOFF_V"]                     # V is decided by Fri Dec 25 18:00 at the latest (READING 11)
        if missing:
            if late:
                return {**out, "status": "ABANDONED", "why": f"{', '.join(missing)} not recorded by "
                        f"{iso(CUTOFFS['CUTOFF_V'])} (G1: {o1}, G5: {o5}, M8: {'recorded' if m8 else 'none'})"}
            raise NotYet(f"V is decided right after the last soup decision and M8's record (G1: {o1}, G5: {o5}, M8: "
                         f"{'recorded' if m8 else 'none'}), by {iso(CUTOFFS['CUTOFF_V'])} at the latest")
        if not m8.get("d6", {}).get("trigger"):
            return {**out, "status": "NOT_BUILT", "why": "M8 did not trigger D6"}
        parent = G5_SOUP if o5 == "ADOPTED" else G1_SOUP if o1 == "ADOPTED" else None
        if parent is None:
            return {**out, "status": "NOT_BUILT", "why": "no Track-2 soup was adopted"}
        if not m8.get("written_at"):
            raise Refused("M8's record has no written_at")
        when = max(record_time(recs.get("G1"), "G1"), record_time(recs.get("G5"), "G5"), parse_time(m8["written_at"]))
        if when > CUTOFFS["CUTOFF_V"]:
            return {**out, "status": "ABANDONED", "why": f"V's decision time {iso(when)} (the last of G1's, G5's and "
                    f"M8's records) is after {iso(CUTOFFS['CUTOFF_V'])}"}
        if late:
            return {**out, "status": "ABANDONED", "why": f"V's prelook at {iso(t)}, after {iso(CUTOFFS['CUTOFF_V'])}: V "
                    "is decided by then at the latest (its prelook starts and its final is written by then)",
                    "decision_time": when}
        return {**out, "status": "GO", "parent": parent, "ingredients": [], "decision_time": when,
                "why": f"the last soup decision and M8's record (G1 {o1}, G5 {o5}), at {iso(when)}; V's final is "
                       f"written by {iso(CUTOFFS['CUTOFF_V'])}, else ABANDONED"}
    raise Refused(f"unknown candidate {cand}")


# --- records ---------------------------------------------------------------------------------------------------------
def read_records() -> dict:
    out = {}
    for c in CANDIDATES:
        rec = {}
        for ph in ("prelook", "final"):
            f = GATE_DIR / c / f"{ph}.json"
            if f.is_file():
                rec[ph] = json.loads(f.read_text())
                rec[ph]["_sha256"] = sha256_file(f)
        out[c] = rec
    m8 = GATE_DIR / f"M8_{M8_LABEL}" / "m8.json"
    if m8.is_file():
        out["M8"] = json.loads(m8.read_text())
    m1 = GATE_DIR / "M1" / "validity.json"
    if m1.is_file():
        out["M1"] = json.loads(m1.read_text())
    return out


def write_atomic(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, p)


class GateLock:
    """One recording call at a time (two job modes may reach a decision together): waits up to 4 h for the lock."""
    WAIT_S = 4 * 3600

    def __enter__(self):
        import time
        GATE_DIR.mkdir(parents=True, exist_ok=True)
        self.f = open(GATE_DIR / ".gate.lock", "w")
        t0 = time.time()
        while True:
            try:
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except OSError:
                if time.time() - t0 > self.WAIT_S:
                    self.f.close()
                    raise Refused("another v95_gate call held the gate lock for 4 h") from None
                time.sleep(10)

    def __exit__(self, *a):
        self.f.close()


def gate_id(pins: dict) -> dict:
    rc, out = _git("log", "-1", "--format=%H %cI", REF, "--", PINS_REL)
    return {"file": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__).resolve()),
            "pins_commit": out.strip() if rc == 0 else None, "plan_commit": PLAN_COMMIT,
            "rules_sha256": pins.get("RULES_TEXT_SHA256")}


# --- loading the sides of a decision ---------------------------------------------------------------------------------
class Sides:
    """Memoized per-run sides: MSV-ID, MSV-new (ext5 + ext6), proxy, M1."""

    def __init__(self, pins: dict):
        self.pins = pins
        self.G = Cache(global_pairs())
        self.Rp = Cache(proxy_pairs_v94())
        self.m: dict = {}

    def msv(self, run: str) -> dict:
        k = ("msv", run)
        if k not in self.m:
            self.m[k] = msv_side_report(run) if run in REPORT_RUNS else side_from_preds(V95, run, "msv_id", self.G)
        return self.m[k]

    def proxy(self, run: str) -> dict:
        k = ("proxy", run)
        if k not in self.m:
            self.m[k] = side_from_preds(EVAL, run, "unseen_v92", self.Rp) if run in REPORT_RUNS else \
                side_from_preds(V95, run, "unseen_v92", self.G)
        return self.m[k]

    def new(self, run: str) -> dict:
        k = ("new", run)
        if k not in self.m:
            s5 = side_from_preds(V95, run, "new_v9_ext5", self.G)
            s6 = side_from_preds(V95, run, "new_v9_ext6", self.G)
            p1 = {("new_v9_ext5", *i): v for i, v in s5["p1"].items()}
            p1.update({("new_v9_ext6", *i): v for i, v in s6["p1"].items()})
            self.m[k] = {"run": run, "p1": p1, "sides": [s5, s6]}
        return self.m[k]

    def m1(self, run: str) -> dict:
        k = ("m1", run)
        if k not in self.m:
            self.m[k] = m1_side(V95, run, self.pins)
        return self.m[k]


def proxy_ids(manifests: list[Path], pins: dict) -> tuple[list[str], list[str], dict]:
    """The unseen_v92 rows unseen by every manifest's training data (option_s_gate.proxy_rows with the v9.4
    cross-check), intersected; must be the pinned rows (READING 4)."""
    xc = og_call("load_xcheck", fixed_file_pins()["XCHECK"], [], None)
    s1: set | None = None
    s2: set | None = None
    rec = {}
    for m in dict.fromkeys(manifests):
        train = og_call("rows_per_dataset", m, "training freeze manifest")
        rows = og_call("proxy_rows", "unseen_v92", train, xc)
        s1 = set(rows["ids1"]) if s1 is None else s1 & set(rows["ids1"])
        s2 = set(rows["ids2"]) if s2 is None else s2 & set(rows["ids2"])
        rec[str(m)] = {"unseen_pass1": rows["unseen_pass1"], "unseen_pass2": rows["unseen_pass2"],
                       "excluded": rows["excluded"]}
    ids1, ids2 = sorted(s1 or ()), sorted(s2 or ())
    h1 = sha256_text("".join(i + "\n" for i in ids1))
    h2 = sha256_text("".join(i + "\n" for i in ids2))
    if (len(ids1), len(ids2)) != PROXY_ROWS or h1 != pins["PROXY_IDS1_SHA256"] or h2 != pins["PROXY_IDS2_SHA256"]:
        raise Refused(f"proxy rows: {len(ids1)} / {len(ids2)} rows (sha256 {h1[:12]}.., {h2[:12]}..), not the pinned "
                      f"{PROXY_ROWS[0]} / {PROXY_ROWS[1]} rows: stop and ask")
    return ids1, ids2, rec


def msv_keep(ref: dict) -> dict:
    """Ruling 3 on MSV-ID through option_s_gate.msv_exclusions with the v9.4 cross-check (READING 5)."""
    xc = og_call("load_xcheck", fixed_file_pins()["XCHECK"], [], None)
    lab = og().P1, og().P2
    fake = {"labels": {lab[0]: {"items": str(FILTERED["MSVID_P1"])}, lab[1]: {"items": str(FILTERED["MSVID_P2"])}},
            "p1": ref["p1"], "p2": ref["p2"]}
    k = og_call("msv_exclusions", xc, fake)
    return {"p1": k["p1"], "p2": k["p2"], "excluded": {lab: v["excluded_rows"] for lab, v in k["record"].items()}}


def added_datasets(train: Path, base: Path) -> list[str]:
    a = og_call("rows_per_dataset", train, "training freeze manifest")["rows_per_dataset"]
    b = og_call("rows_per_dataset", base, "baseline freeze manifest")["rows_per_dataset"]
    return sorted(d for d, n in a.items() if n > 0 and b.get(d, 0) == 0)


def chain_ok(pins: dict, manifest: Path, script_key: str, log_key: str, runs: list[str]) -> dict:
    """The runs' training data: the chain's D_SHA and 'data ok' lines name the manifest's data (option_s_gate)."""
    train = og_call("rows_per_dataset", manifest, "training freeze manifest")
    script = pin_path(pins, script_key) if script_key != "V95A_CHAIN_SCRIPT" else fixed_file_pins()[script_key]
    rec = og_call("chain_check", train, script, Path(pins[log_key]), {r: "ingredient" for r in runs})
    txt = Path(script).read_text()
    missing = [r for r in runs if r not in txt]
    if missing:
        raise Refused(f"chain script {script} does not name {missing}")
    return {k: v for k, v in rec.items() if k in ("script", "script_sha256", "D_SHA", "D_ROWS", "data_ok_lines")}


# the chain's launch lines (chain_v95b: 'SMOKE: <run> on GPU g, ...' and sft_stage's '<tag>: <run> on GPUs g (...')
V95_LAUNCH = re.compile(r"^(\S+) (?:SMOKE: sft_t3_08b_v95_smoke on GPU \d|R[1-4]: sft_t3_08b_v95(?:_d[234])? on GPUs \d)")


def first_v95_launch(chain_log: Path) -> tuple[dt.datetime, str] | None:
    """The time and line of the first v9.5 training launch (the smoke stage's or a run's) in the chain log, or None."""
    with open(chain_log, errors="replace") as f:
        for line in f:
            m = V95_LAUNCH.match(line)
            if m:
                try:
                    return parse_time(m.group(1)), line.strip()[:200]
                except ValueError:
                    raise Refused(f"{chain_log}: launch line with an unreadable time: {line.strip()[:120]}") from None
    return None


def m1_installed_at(pins: dict) -> dt.datetime:
    """M1's install time (manifest installed.at) for the pinned files (READING 17)."""
    d = MSV_ROOT / pins["M1_SET"]
    man = load_json(d / "manifest.json", "M1 manifest")
    ins = man.get("installed") or {}
    fs = ins.get("files_sha256") or {}
    for key, name in (("M1_ITEMS", "items_f2.jsonl"), ("M1_CONSTANT", "constant_baseline.json")):
        if fs.get(name) != FILE_PIN.fullmatch(pins[key]).group(1):
            raise Refused(f"{d}/manifest.json installed.files_sha256[{name}] is not the pinned {key}")
    if not ins.get("at"):
        raise Refused(f"{d}/manifest.json has no installed.at")
    return parse_time(ins["at"])


def m1_timing(pins: dict) -> dict:
    """READING 17: M1 installed before the first v9.5 training launch, else refused (stop and ask)."""
    at = m1_installed_at(pins)
    first = first_v95_launch(Path(pins["V95_CHAIN_LOG"]))
    if first is None:
        raise Refused(f"{pins['V95_CHAIN_LOG']}: no v9.5 training launch line (smoke or R1-R4)")
    if not at < first[0]:
        raise Refused(f"M1 was installed at {iso(at)}, not before the first v9.5 training launch at {iso(first[0])} "
                      "(plan section 6: M1 is done before the v9.5 runs start): stop and ask")
    return {"m1_installed_at": at, "first_v95_launch": first[0], "first_v95_launch_line": first[1]}


def dev_traces(run: str) -> list[str]:
    """Any trace of a dev look of run (READING 16): dev_scores files, eval_dev logs, dev_access.log lines naming it."""
    out = []
    for d, pat in ((DEV_SCORES, run), (LOGS, f"eval_dev_{run}")):
        if d.is_dir():
            out += sorted(p.name for sep in (".", "@") for p in d.glob(f"{pat}{sep}*"))
    if DEV_ACCESS_LOG.is_file():
        rx = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(run)}(?![A-Za-z0-9_])")
        with open(DEV_ACCESS_LOG, errors="replace") as f:
            n = sum(1 for line in f if rx.search(line))
        if n:
            out.append(f"{n} line(s) of {DEV_ACCESS_LOG} name {run}")
    return out


# --- the decision ----------------------------------------------------------------------------------------------------
def prelook(cand: str, pins: dict, recs: dict) -> tuple[dict, int]:
    track = TRACK[cand]
    rc5 = RC5_OF[track]
    t = now()
    plan = plan_candidate(cand, recs, pins, t)
    rec: dict = {"candidate": cand, "phase": "prelook", "track": track, "written_at": t, "plan": plan}
    if plan["status"] != "GO":
        rec.update(status=plan["status"], why=plan["why"])
        return rec, 10
    pins = require_pins(cand, pin_records(recs), job_copy=True)   # the candidate's own pins too
    run = SOUP_OF[cand]
    traces = dev_traces(run)
    if traces:
        raise Refused(f"{run}: a dev look before the bars passed? {traces[:5]}: stop and ask")
    S = Sides(pins)
    f = fixed_file_pins()
    v94 = f["V94_FREEZE_MANIFEST"]
    # comparators
    if cand == "G5":
        R = plan["R"]
    elif cand == "V":
        R = plan["parent"]
    else:
        R = rc5
    rec["R"] = R
    also_rc5 = R != rc5
    # provenance of the candidate's weights
    ings = plan["ingredients"]
    if cand == "V":
        rec["weights"] = wise_check(R, Path(pins["STOCK_9B_SNAPSHOT"]))
    else:
        rec["weights"] = soup_check(run, ings)
    manifests = [v94]
    if cand == "C1":
        m95 = pin_path(pins, "V95_FREEZE_MANIFEST")
        added = added_datasets(m95, v94)
        if added:
            raise Refused(f"v9.5 adds datasets over v9.4 {added[:5]}: the plan adds no entry; stop and ask")
        manifests = [m95, v94]
        rec["training_chain"] = chain_ok(pins, m95, "V95_CHAIN_SCRIPT", "V95_CHAIN_LOG", list(ings))
    elif cand in ("F1", "G1"):
        new = [F1_NEW] if cand == "F1" else [r for r in ings if r in G1_NEW]
        rec["training_chain"] = chain_ok(pins, v94, "V95A_CHAIN_SCRIPT", "V95A_CHAIN_LOG", new)
    elif cand == "G5":
        rec["training_chain"] = chain_ok(pins, v94, "G5_CHAIN_SCRIPT", "G5_CHAIN_LOG", list(G5_NEW))
    ids1, _ids2, prow = proxy_ids(manifests, pins)
    rec["proxy_rows"] = {"pass1": len(ids1), "per_manifest": prow}
    X = run
    Xm, Rm = S.msv(X), S.msv(R)
    keep = msv_keep(Rm)
    rec["msv_id_ruling3"] = keep["excluded"]
    pkeys = [(i, 0) for i in ids1]
    Xp, Rp = S.proxy(X), S.proxy(R)
    Xn, Rn = S.new(X), S.new(R)
    bars: dict = {}
    bars["B1"] = b1(Xm, Rm, keep)
    bars["B2"] = b2(Xn["p1"], Rn["p1"])
    if also_rc5:
        bars["B1_vs_rc5"] = b1(Xm, S.msv(rc5), keep)
        bars["B2_vs_rc5"] = b2(Xn["p1"], S.new(rc5)["p1"])
    bars["B3"] = b3(cand, Xp["p1"], Rp["p1"], pkeys)
    if cand != "V":
        rp = [S.proxy(r) for r in ings]
        rm = [S.msv(r) for r in ings]
        bars["B4"] = b4(track, Xp["p1"], [r["p1"] for r in rp], pkeys, Xm, rm, keep, list(ings))
    m1_on = cand == "C1" and pins["M1_SET"] != "none"
    if m1_on:
        timing = m1_timing(pins)               # READING 17 (refused unless M1 preceded the v9.5 runs)
        Rc, Xc = S.m1(rc5), S.m1(X)
    bars["B5"] = b5(Xm, [Xm, *Xn["sides"], Xp], (Xc,) if m1_on else ())
    if cand == "C1":
        if not m1_on:
            bars["B7"] = {"m1_valid": None, "gates": False, "passed": True, "bar": "M1 absent (M1_SET=none): B7 not used"}
        else:
            val = m1_validity(Rc["c"], m1_constants(pins, Rc["rows"]))
            if recs.get("M1") and recs["M1"].get("valid") != val["valid"]:
                raise Refused("M1 validity recomputes differently from its record")
            bars["B7"] = b7(Xc["c"], Rc["c"], val["valid"])
            bars["B7"]["validity"] = val
            bars["B7"]["m1_timing"] = timing
    if cand == "V":
        bars["B8"] = b8(Xp["p1"], Rp["p1"], pkeys, Xm, Rm, keep)
    judged_null = {s["run"] + " " + s["set"]: len(s.get("judged_null") or []) for s in
                   [Xm, Xp, *Xn["sides"]] if s.get("judged_null")}
    rec.update(bars=bars, judged_null_scored_0=judged_null, cache_conflicts=S.G.conflicts,
               verdict_files=S.G.files, inputs={s["run"] + " " + s["set"]: s.get("files") for s in
                                                 [Xm, Rm, Xp, Rp, *Xn["sides"], *Rn["sides"]]},
               m3_reported=m3_report(Xm, Rm, keep, Xp, Rp, pkeys, Xn, Rn))
    failed = [k for k, v in bars.items() if not v["passed"]]
    rec["status"] = "NOT_ADOPTED" if failed else "LOOK_AUTHORIZED"
    rec["why"] = (f"failed before the dev look: {', '.join(failed)}" if failed else
                  f"every bar before the dev look passed: the one dev look of {run} is authorized")
    return rec, (10 if failed else 0)


def dev_look_lines(cand: str) -> list[tuple[dt.datetime, str]]:
    """This candidate's V95-DEV-LOOK lines of logs/dev_access.log (only the eval job's own lines are parsed)."""
    out = []
    if not DEV_ACCESS_LOG.is_file():
        return out
    with open(DEV_ACCESS_LOG, errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3 or parts[1] != JOB_CALLER:
                continue
            if f" cand={cand} " not in f" {parts[2]} ":
                continue
            out.append((parse_time(parts[0]), parts[2]))
    return out


def final(cand: str, pins: dict, recs: dict) -> tuple[dict, int]:
    track = TRACK[cand]
    rc5 = RC5_OF[track]
    pre = recs[cand].get("prelook")
    if not pre or pre.get("status") != "LOOK_AUTHORIZED":
        raise Refused(f"{cand}: no authorized look (prelook {pre.get('status') if pre else 'missing'})")
    run, R = SOUP_OF[cand], pre["R"]
    t0 = now()
    if cand == "V" and t0 > CUTOFFS["CUTOFF_V"]:      # V is decided by Fri Dec 25 18:00 at the latest (READING 11)
        lines = dev_look_lines(cand)
        return {"candidate": cand, "phase": "final", "track": track, "written_at": t0, "R": R,
                "prelook_sha256": pre["_sha256"],
                "dev_look_lines": {"start": sum(x.startswith("V95-DEV-LOOK-START ") for _, x in lines),
                                   "end": sum(x.startswith("V95-DEV-LOOK-END ") for _, x in lines)},
                "status": "ABANDONED",
                "why": f"V's final phase started at {iso(t0)}, after {iso(CUTOFFS['CUTOFF_V'])}: V is decided by then at "
                       "the latest (plan 4.2, 4.3); no dev look is read"}, 10
    agg = DEV_SCORES / f"{run}{DEV_TAG}.json"
    if not agg.is_file():
        raise Refused(f"{cand}: no dev aggregate {agg} (the eval job takes the look)")
    lines = dev_look_lines(cand)
    starts = [(t, x) for t, x in lines if x.startswith("V95-DEV-LOOK-START ")]
    ends = [(t, x) for t, x in lines if x.startswith("V95-DEV-LOOK-END ")]
    if len(starts) != 1 or len(ends) != 1 or not starts[0][0] <= ends[0][0]:
        raise Refused(f"{cand}: logs/dev_access.log holds {len(starts)} START and {len(ends)} END lines of its look, "
                      "not one each in order")
    if f"run={run} " not in starts[0][1] + " " or f"prelook_sha256={pre['_sha256']}" not in starts[0][1]:
        raise Refused(f"{cand}: the look's START line does not name {run} and this prelook record")
    if f"run={run} " not in ends[0][1] + " " or " rc=0 " not in ends[0][1] + " " or \
            f"aggregate_sha256={sha256_file(agg)}" not in ends[0][1]:
        raise Refused(f"{cand}: the look's END line does not name {run}, rc=0 and the aggregate's sha256")
    t_pre = parse_time(pre["written_at"])
    if not t_pre <= starts[0][0] or not starts[0][0] - dt.timedelta(seconds=60) <= file_time(agg) <= \
            ends[0][0] + dt.timedelta(seconds=60):
        raise Refused(f"{cand}: the aggregate was not written during the logged look after the prelook")
    # the sides: option_s_gate's dev checks, then B6's numbers
    f = fixed_file_pins()
    paths = {run: agg}
    for r in dict.fromkeys([R, rc5]):
        if r == RC5_T3:
            paths[r] = f["R_T3_DEV_AGG"]
        elif r == RC5_T2:
            paths[r] = f["R_T2_DEV_AGG"]
        else:                              # G1 for G5, the parent for V: its own adopted record pins its look
            prev = next((c for c in CANDIDATES if SOUP_OF[c] == r), None)
            fr = (recs.get(prev) or {}).get("final") or {}
            p = DEV_SCORES / f"{r}{DEV_TAG}.json"
            pinned = ((fr.get("dev") or {}).get(r) or {}).get("sha256")
            if fr.get("status") != "ADOPTED" or not p.is_file() or pinned != sha256_file(p):
                raise Refused(f"R {r}: its own adopted decision record does not pin its dev aggregate {p}")
            paths[r] = p
    jv = og().FACT_JUDGE_VERSION
    dev = {r: og_call("dev_side", r, p, jv) for r, p in paths.items()}
    for r in dev:
        og_call("same_dev_basis", dev[run], dev[r])
    groups = {"B6 vs R": [run, R]}
    if R != rc5:
        groups["B6 vs rc5"] = [run, rc5]
    code = og_call("dev_code_check", groups, dev)
    nums = {r: dev_numbers(p) for r, p in paths.items()}
    bars = {"B6": b6(nums[run], nums[R], track, R == rc5)}
    if R != rc5:
        bars["B6_vs_rc5"] = b6(nums[run], nums[rc5], track, True)
    ok = all(v["passed"] for v in bars.values())
    t1 = now()
    late = cand == "V" and t1 > CUTOFFS["CUTOFF_V"]   # a V final written after the deadline never adopts (READING 11)
    if late:
        for v in bars.values():
            v.update(gates=False, passed_if_gating=v["passed"])
    rec = {"candidate": cand, "phase": "final", "track": track, "written_at": t1, "R": R,
           "prelook_sha256": pre["_sha256"], "dev": nums,
           "dev_look": {"start": starts[0], "end": ends[0], "aggregate": str(agg)}, "dev_code": code, "bars": bars,
           "status": "ABANDONED" if late else "ADOPTED" if ok else "NOT_ADOPTED",
           "why": (f"V's final written at {iso(t1)}, after {iso(CUTOFFS['CUTOFF_V'])}: V is decided by then at the "
                   "latest (plan 4.2, 4.3); B6 is reported only" if late else
                   "B6 passed after B1-B5 (and B7 / B8)" if ok else
                   "failed at the dev look: " + ", ".join(k for k, v in bars.items() if not v["passed"]))}
    return rec, (0 if ok and not late else 10)


# --- output ----------------------------------------------------------------------------------------------------------
def bar_line(name: str, b: dict) -> str:
    st = "PASS" if b["passed"] else "FAIL"
    if b.get("gates") is False:
        st = "REPORTED" if "passed_if_gating" not in b else \
            "REPORTED (" + ("would pass" if b["passed_if_gating"] else "would fail") + ")"
    return f"{name}: {st}"


def render(rec: dict, pins: dict, rules: str) -> str:
    L = [f"V95 GATE {rec['candidate']} {rec['phase']}; {iso(rec['written_at']) if isinstance(rec['written_at'], dt.datetime) else rec['written_at']}; "
         f"gate {rec['gate']['sha256'][:12]}..; pins {str(rec['gate']['pins_commit'])[:12]}; plan {PLAN_COMMIT[:7]}",
         f"STATUS: {rec['status']} ({rec['why']})"]
    if rec.get("R"):
        L.append(f"R: {rec['R']}" + ("" if rec["R"] == RC5_OF[rec["track"]] else f" (and rc5 {RC5_OF[rec['track']]})"))
    pl = rec.get("plan") or {}
    if pl.get("ingredients"):
        L.append(f"INGREDIENTS: {', '.join(pl['ingredients'])} (decision time {iso(pl.get('decision_time'))}: "
                 f"{pl.get('why')})")
    for k, b in (rec.get("bars") or {}).items():
        line = bar_line(k, b)
        detail = ""
        if k.startswith("B1") or ("pass1" in b and "pass2" in b):
            detail = f"Pass 1 {ci_txt(b['pass1'])}; Pass 2 {ci_txt(b['pass2'])}"
        elif k.startswith(("B2", "B3")) or k == "B7" and "cell" in b:
            detail = ci_txt(b["cell"])
        elif k == "B4":
            detail = (f"soup - mean {ci_txt(b['soup_minus_mean'])}; soup - best ({b['best']}) "
                      f"{ci_txt(b['soup_minus_best'])}, margin -{b['best_margin_points']:.3f}; MSV-ID P1 "
                      f"{ci_txt(b['msv_id_vs_runs_mean']['pass1'])} P2 {ci_txt(b['msv_id_vs_runs_mean']['pass2'])}")
        elif k == "B5":
            detail = (f"parse P1 {b['parse']['p1_ok']}/{b['parse']['n1']}, P2 {b['parse']['p2_ok']}/{b['parse']['n2']}; "
                      f"truncated {b['truncated']}; grader {b['grader_directed_outputs']} / s7 "
                      f"{b['grader_compliance_s7']}")
        elif k == "B8":
            detail = (f"proxy {ci_txt(b['proxy'])}; MSV-ID P1 {ci_txt(b['msv_id']['pass1'])} P2 "
                      f"{ci_txt(b['msv_id']['pass2'])}")
        elif k.startswith("B6"):
            detail = (f"(a) {pts(b['a']['diff'])} (b) {pts(b['b']['diff'])} (c) {b['c']['X']} vs R {b['c']['R']} "
                      f"(bound {b['c']['bound']})")
        L.append(f"{line} [{b.get('bar', '')}] {detail}")
    L.append("RULES (plan sections at " + PLAN_COMMIT[:12] + ", verbatim), then this gate's reading:")
    L.extend("  " + x for x in rules.rstrip().splitlines())
    L.extend("  " + x for x in READING.splitlines())
    return "\n".join(L) + "\n"


def record_out(cand: str, phase: str, rec: dict, pins: dict, rules: str) -> None:
    rec["gate"] = gate_id(pins)
    rec["pins"] = pins
    rec["rules"] = {"plan_commit": PLAN_COMMIT, "sha256": sha256_text(rules)}
    rec["reading"] = READING
    d = GATE_DIR / cand
    text = render(rec, pins, rules)
    js = json.dumps(to_json(rec), indent=1) + "\n"
    write_atomic(d / f"{phase}.json", js)
    write_atomic(d / ("prelook.txt" if phase == "prelook" else "decision.txt"), text)
    print(f"V95 GATE {cand} {phase}: STATUS {rec['status']} ({rec['why']})")
    for k, b in (rec.get("bars") or {}).items():
        print("  " + bar_line(k, b))
    print(f"  record: {d / (phase + '.json')}")


def refusal(cand: str, phase: str, msg: str) -> None:
    d = GATE_DIR / cand
    try:
        d.mkdir(parents=True, exist_ok=True)
        ts = now().strftime("%Y%m%dT%H%M%S")
        write_atomic(d / f"refused_{phase}_{ts}_{os.getpid()}.json",
                     json.dumps({"candidate": cand, "phase": phase, "refused": msg, "at": iso(now())}, indent=1) + "\n")
    except OSError:
        pass
    print(f"V95 GATE {cand} {phase}: REFUSED: {msg}", file=sys.stderr)


# --- commands --------------------------------------------------------------------------------------------------------
def cmd_decide(a) -> int:
    cand, phase = a.candidate, a.phase
    try:
        with GateLock():
            recs = read_records()
            if (recs.get(cand) or {}).get(phase):
                raise Refused(f"{cand} {phase} was decided already ({GATE_DIR / cand / (phase + '.json')}): each "
                              "candidate is decided once")
            # prelook: the track's pins first (ABANDONED / NOT BUILT is recorded without the candidate's own pins);
            # prelook re-checks with the candidate's own pins once its plan says GO; final needs them all
            pins = require_pins(cand if phase == "final" else f"T{TRACK[cand]}",
                                pin_records(recs), job_copy=True)
            rules = plan_rules_text(PLAN_COMMIT)
            if phase == "prelook":
                rec, rc = prelook(cand, pins, recs)
            else:
                rec, rc = final(cand, pins, recs)
            record_out(cand, phase, rec, pins, rules)
            return rc
    except Refused as e:
        refusal(cand, phase, str(e))
        return 2


def cmd_plan(a) -> int:
    """The candidate's plan now (order, decision time, ingredients): it computes no statistic and records nothing but
    the export times it sees first (export_times.json, READING 11). Exit 0 with a JSON line (status GO / ABANDONED /
    NOT_BUILT); 3 not yet (NotYet); 2 refused."""
    cand = a.candidate
    try:
        recs = read_records()
        if (recs.get(cand) or {}).get("prelook"):
            print(json.dumps({"candidate": cand, "status": "RECORDED", "outcome": outcome(recs[cand])}))
            return 0
        pins = require_pins(f"T{TRACK[cand]}", pin_records(recs))
        pl = plan_candidate(cand, recs, pins, now())
        out = {k: pl.get(k) for k in ("candidate", "status", "why", "ingredients", "parent", "R", "decision_time")}
        print(json.dumps(to_json(out)))
        return 0
    except NotYet as e:
        print(json.dumps({"candidate": cand, "status": "NOT_YET", "why": str(e)}))
        return 3
    except Refused as e:
        print(f"v95_gate plan: REFUSED: {e}", file=sys.stderr)
        return 2


def cmd_pending(a) -> int:
    try:
        require_pins("*")
        cache = Cache(global_pairs())
        M = mods()
        reqs: dict[str, str] = {}
        for run in a.runs:
            for set_name in SETS:
                f1, _ = pred_paths(V95, run, set_name)
                if not f1.is_file():
                    continue
                it = {r["id"]: r for r in items(set_name)[0]}
                for p in jsonl(f1):
                    row = it.get(p["id"])
                    if row is None:
                        continue
                    x = M["parse_pass1"](p["raw"], M["key"], bool(p.get("opened_think")))
                    if M["needs_judge"](row, x):
                        pr = M["judge_prompt"](row, x)
                        if cache.get(pr) is None and not cache.judged_null(pr):
                            reqs.setdefault(pr, p["id"])
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as f:
            for i, (pr, item_id) in enumerate(reqs.items()):
                f.write(json.dumps({"id": f"{item_id}#{i}", "prompt": pr}) + "\n")
        print(json.dumps({"pending": len(reqs), "out": str(a.out), "pairs": len(cache.files)}))
        return 0
    except Refused as e:
        print(f"v95_gate pending: REFUSED: {e}", file=sys.stderr)
        return 2


def cmd_m1(a) -> int:
    try:
        with GateLock():
            out = GATE_DIR / "M1" / "validity.json"
            if out.exists():
                raise Refused(f"{out} exists: M1's validity is computed once")
            pins = require_pins("M1", pin_records(read_records()))
            if pins["M1_SET"] == "none":
                raise Refused("M1_SET=none: no M1 (B7 not used)")
            Rc = m1_side(V95, RC5_T3, pins)
            v = m1_validity(Rc["c"], m1_constants(pins, Rc["rows"]))
            rec = {"what": "M1 validity (plan section 6 M1): rc5 against the pinned training-record constant baseline; "
                           "no dev data",
                   "written_at": now(), "m1_set": pins["M1_SET"], "items": str(pin_path(pins, "M1_ITEMS")),
                   "constant_baseline": str(pin_path(pins, "M1_CONSTANT")),
                   "rc5_predictions": {"file": Rc["file"], "sha256": Rc["sha256"], "truncated": Rc["truncated"]},
                   **v, "gate": gate_id(pins), "pins": pins}      # the pins never change after this (READING 13)
            write_atomic(out, json.dumps(to_json(rec), indent=1) + "\n")
            print(f"M1 VALIDITY: {'VALID' if v['valid'] else 'NOT VALID (B7 reported only)'} "
                  f"(rc5 - constant {ci_txt(v['cell'])}; {out})")
            return 0
    except Refused as e:
        print(f"v95_gate m1-validity: REFUSED: {e}", file=sys.stderr)
        return 2


def cmd_m8(a) -> int:
    label = a.label
    try:
        with GateLock():
            out = GATE_DIR / f"M8_{label}" / "m8.json"
            if out.exists():
                raise Refused(f"{out} exists: M8 is recorded once per label")
            pins = require_pins("M8", pin_records(read_records()))
            S = Sides(pins)
            ids1, _, _ = proxy_ids([fixed_file_pins()["V94_FREEZE_MANIFEST"]], pins)
            keys = [(i, 0) for i in ids1]
            Rp = S.proxy(RC5_T2)
            res: dict = {"what": "M8 (plan section 6): stock model on the proxy; information only, no dev look",
                         "label": label, "model": a.model, "written_at": now(), "rows": len(keys), "runs": {}}
            for mode in ("nothink", "think"):
                sp = side_from_preds(V95, f"{label}_{mode}", "unseen_v92", S.G)
                T = Fraction(sum(sp["p1"][k] for k in keys), len(keys))
                res["runs"][mode] = {"run": f"{label}_{mode}", "T": T, "truncated": sp["truncated"],
                                     "judged_null": len(sp["judged_null"]), "files": sp["files"]}
                if mode == "nothink":
                    res["d6"] = d6_trigger(sp["p1"], Rp["p1"], keys) if (label == M8_LABEL and a.model == M8_MODEL) \
                        else {"trigger": False, "rule": f"D6 is triggered only by {M8_MODEL} ({M8_LABEL})"}
            res["rc5_T"] = Fraction(sum(Rp["p1"][k] for k in keys), len(keys))
            res["gate"] = gate_id(pins)
            res["pins"] = pins                 # the pins never change after this record (READING 13)
            write_atomic(out, json.dumps(to_json(res), indent=1) + "\n")
            print(f"M8 {label}: D6 TRIGGER {'YES' if res['d6']['trigger'] else 'NO'} ({out})")
            return 0
    except Refused as e:
        print(f"v95_gate m8: REFUSED: {e}", file=sys.stderr)
        return 2


def cmd_print_pins(a) -> int:
    vals = current_pins()
    print("# V95 gate pins computed now from the files (read-only). Paste into tools/v95/PINS.txt, fill every TO_FILL "
          "that the next decision needs,\n# commit on registry-v1, then run check-pins.")
    for k, v in vals.items():
        print(f"{k}={v}")
    for line in suggested_pins():
        print(line)
    return 0


def cmd_check_pins(a) -> int:
    ctx = contexts_for(a.for_ or "*")
    recs = read_records() if GATE_DIR.exists() else {}
    pins, probs = check_pins(ctx, pin_records(recs))
    if not probs and a.loaders:
        try:
            S = Sides(pins)
            for r in (RC5_T3, *RC5_T3_RUNS, RC5_T2):
                S.msv(r)
                S.proxy(r)
            proxy_ids([fixed_file_pins()["V94_FREEZE_MANIFEST"]], pins)
            msv_keep(S.msv(RC5_T3))
            f = fixed_file_pins()
            for r, key, track in ((RC5_T3, "R_T3_DEV_AGG", 3), (RC5_T2, "R_T2_DEV_AGG", 2)):
                og_call("dev_side", r, f[key], og().FACT_JUDGE_VERSION)
                n = dev_numbers(f[key])
                if b6c_bound(n["malformed"]) != B6C_PLAN_BOUND[track]:
                    probs.append(f"B6 (c): rc5 Track {track}'s bound is not the plan's {B6C_PLAN_BOUND[track]}")
            print(f"loaders: rc5's MSV-ID reports reproduced item by item, proxy rows as pinned, dev aggregates "
                  f"well-formed (no score printed); judge-pair conflicts {S.G.conflicts}")
        except Refused as e:
            probs.append(f"loaders: {e}")
    if probs:
        print("V95 PINS NOT OK:\n  " + "\n  ".join(probs), file=sys.stderr)
        return 2
    print(f"V95 PINS OK for {sorted(ctx)}: {PINS_FILE} committed on {REF}; gate {sha256_file(Path(__file__))[:12]}..; "
          f"plan {PLAN_COMMIT[:12]} rules unchanged; eval/ {EVAL_TREE[:12]}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="V95 decision gate (CPU only; module docstring)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decide")
    d.add_argument("--candidate", required=True, choices=CANDIDATES)
    d.add_argument("--phase", required=True, choices=("prelook", "final"))
    pl = sub.add_parser("plan")
    pl.add_argument("--candidate", required=True, choices=CANDIDATES)
    p = sub.add_parser("pending")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    sub.add_parser("m1-validity")
    m = sub.add_parser("m8")
    m.add_argument("--label", default=M8_LABEL)
    m.add_argument("--model", default=M8_MODEL)
    sub.add_parser("print-pins")
    c = sub.add_parser("check-pins")
    c.add_argument("--loaders", action="store_true")
    c.add_argument("--for", dest="for_", choices=(*CANDIDATES, "M8", "M1", "T3", "T2"))
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    os.umask(0o077)
    os.chdir(REPO)                       # option_s_gate.repo() and eval.* import from the repository root
    try:
        return {"decide": cmd_decide, "plan": cmd_plan, "pending": cmd_pending, "m1-validity": cmd_m1, "m8": cmd_m8,
                "print-pins": cmd_print_pins, "check-pins": cmd_check_pins}[a.cmd](a)
    except Refused as e:                 # print-pins / plan text problems outside the per-command handlers
        print(f"v95_gate: REFUSED: {e}", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001 -- an error outside the checks: nothing is decided
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
