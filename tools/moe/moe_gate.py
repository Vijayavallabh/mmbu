"""MoE gate: the Track-3 MoE route's pre-registered decision rules, as approved (tools/moe/moe_gate.py).

docs/overhaul_addendum_moe_2026-12-20.md section 4 (pins, MS1, bars X1-X8, cutoffs K1-K5, order, standing rules),
with sections 1.5 (disk rules D-1, D-2) and 2 (recipe), approved by the user on 2026-12-20 at 09:35 CET ("approve all
the decisions in the addendum": E1-E11 of docs/overhaul_addendum_bases_2026-12-20.md, which merge U1-U7 of the MoE
addendum; recorded in 16e93b6). Written the same day, before any MoE statistic existed. CPU only: it never runs a model,
never takes a dev look and never reads dev items. It reads stored predictions and judge verdicts of our own sets, the
V95 gate's records of R (read-only), rc5's pinned records, safetensors headers, training logs, the dry-run records of
the final artifact and, in the final phase only, the aggregate of the ONE dev look that tools/moe/score_moe.sh took
because this gate authorized it. Functions of tools/v95/v95_gate.py are reused by import; that file is never changed.

WHAT IT DECIDES
  X, once, against R: the Track-3 package adopted under plan section 5 (C1, else F1, else rc5), read from the V95
  gate's records (eval_v95/gate/{C1,F1}). X is never decided before R. The variant is chosen at the decision (K4) by
  the organizers' WRITTEN answers (tools/moe/RULE_STATUS.txt, committed) and by what exists, never by scores:
    X_U = run 1 (sft_t3_q36moe_v94_nr), or the uniform soup of the X_U runs exported by K3;
    X_P = the heal of run 1 pruned to 72 of 256 routed experts, or the soup of the heals exported by K3 (one keep-set).
  Shipping rule (U2 as recorded 2026-12-20 09:35): X_U is designated only with Q1, Q2 and Q3 answered yes in writing,
  X_P only with Q1 and Q3 answered yes in writing (U2: "Q3 = active, or a written statement of how the 'Total
  Parameters' field feeds P that gives the active count"); a written Q3 = no (P is the total) means no MoE at all
  (NO_MOE: X_U is out and X_P cannot be designated, so no Track-3 dev look is spent); otherwise X is a standby only.
    decide --phase prelook   X1-X7 (our own sets; the final artifact). Exit 0: every bar passed, so the ONE dev look of
                             X is authorized (score_moe.sh devlook takes it, logged in logs/dev_access.log). Exit 10:
                             decided without a look (NOT_PASSED; ABANDONED after K4; NO_MOE when no variant applies).
    decide --phase final     X8 on that look against R. Exit 0: PASSED (designation CANDIDATE, STANDBY or OUT by the
                             written answers); exit 10: NOT_PASSED, DROPPED (a written no) or ABANDONED.
  Exit 2: REFUSED (inputs or pins that do not match; nothing decided; <gate dir>/X/refused_<time>.json says why).
  Exit 3: not yet (R undecided, or before K3). Exit 1: an error outside the checks (traceback; nothing decided).

OTHER COMMANDS
  print-pins           the KEY=value lines computed now (sha256 only, no score): paste into tools/moe/PINS.txt (from
                       PINS_TEMPLATE.txt), fill the TO_FILL keys, commit on moe-route.
  check-pins [--for XU|XP|MS1|E5|K2] [--loaders]   the pins as committed, every pinned file's sha256 now, the V95 values
                       copied from registry-v1's committed tools/v95/PINS.txt, the code blobs, the rule text.
  rule-status          the committed RULE_STATUS.txt as the gate reads it (written answers; no score).
  plan                 R's status, both variants' existence and ingredients, the variant the written answers select now
                       (no statistic; records only export times and the K2 decision once decided). Exit 0 GO /
                       NO_MOE / RECORDED, 3 not yet, 2 refused.
  pending --runs R.. --out F   Pass-1 judge prompts of MoE predictions (eval_moe) that no judged pair holds.
  ms1                  MS1 (the X_P build, by K1): census of the pruned folder from its headers, plus the build
                       evidence (slice equivalence, loads, parse, smoke); recorded once.
  designation          after a PASSED final: the shipping rule on the answers committed now (append-only record).
  disk-check --stage heal|xu_seed   D-1 and D-2 (and E10 (ii)) before an MoE launch: exit 0 GO, 3 WAIT.

USAGE (from anywhere; it changes to the repository root)
  cd /home/prachh/v/mmbu-moe && env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \\
      TMPDIR=/home/prachh/work/tmp uv run --no-sync python tools/moe/moe_gate.py <command> ...
Tests: tests/test_moe_gate.py (synthetic inputs only).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import fcntl  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import struct  # noqa: E402
import traceback  # noqa: E402
from decimal import Decimal, localcontext  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
V95_FILE = REPO / "tools" / "v95" / "v95_gate.py"


def _load_v95():
    spec = importlib.util.spec_from_file_location("v95_gate_for_moe", V95_FILE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


v = _load_v95()                       # the V95 gate (read-only reuse: bootstrap, scoring, sides, R's records)
Refused, NotYet, CET = v.Refused, v.NotYet, v.CET

# --- places ----------------------------------------------------------------------------------------------------------
W = Path("/home/prachh/work/mmbu")
CKPT = W / "ckpt"
LOGS = W / "logs"
MOE = W / "eval_moe"                   # every MoE prediction, judge pair, dry run and gate record (new root, plan M2)
GATE_DIR = MOE / "gate"
JUDGE_DIR = MOE / "judge"
E5_RECORD = MOE / "e5" / "run1_proxy_t.json"           # e5_read_proxy_t.py's record (tools/moe/e5_check.py reads it)
COORD = W / "scratch" / "coordinator"
JOB_COPY = COORD / "jobs" / "score_moe.sh"            # the copy the coordinator runs detached (never edited running)
HF_HUB = Path("/home/prachh/work/cache/huggingface/hub")
MOE_REF, V95_REF = "moe-route", "registry-v1"
PINS_REL, RULES_REL = "tools/moe/PINS.txt", "tools/moe/RULE_STATUS.txt"
GATE_REL, JOB_REL, E5_REL = "tools/moe/moe_gate.py", "tools/moe/score_moe.sh", "tools/moe/e5_read_proxy_t.py"
PINS_FILE, RULES_FILE = REPO / PINS_REL, REPO / RULES_REL
OHL_REL = "docs/office_hours_log.md"
JOB_CALLER = "tools/moe/score_moe.sh"                 # the caller field of the look's lines in logs/dev_access.log

# --- the approved text -----------------------------------------------------------------------------------------------
ADDENDUM_DOC = "docs/overhaul_addendum_moe_2026-12-20.md"
BASES_DOC = "docs/overhaul_addendum_bases_2026-12-20.md"
ADDENDUM_COMMIT = "464afbb36ec71484f7341793e391f205c7c5d7e7"     # both addenda as the user approved them
APPROVAL_COMMIT = "16e93b61b46addee8716e8154ec5a9e7570b1fd2"     # the approval recorded (no addendum text changed)
APPROVAL_QUOTE = "approve all the decisions in the addendum"
# quoted verbatim into every record: (doc, first line starts with, next section starts with; None = end of file)
RULE_SECTIONS = [(ADDENDUM_DOC, "**1.5 Cost**", "**1.6 Residual risks**"),
                 (ADDENDUM_DOC, "## 2. Recipe", "## 3. Schedule"),
                 (ADDENDUM_DOC, "## 4. Pre-registered decision rules", "## 5. E-mail"),
                 (ADDENDUM_DOC, "## 6. Decisions for you", None),
                 (BASES_DOC, "### 2.3 The MoE route", "### 2.4 "),
                 (BASES_DOC, "## 5. Decisions for you", "## 6. Still blocked")]

# --- the bars (addendum section 4, 'Bars on X') -----------------------------------------------------------------------
POINT = Fraction(1, 100)
BAR_X1 = -POINT                        # X1: MSV-ID Pass 1 and Pass 2 each >= R - 1.0 (paired) and >= rc5 - 1.0
BAR_X2 = -2 * POINT                    # X2: MSV-new Pass 1 >= R - 2.0 and >= rc5 - 2.0
X3_GAIN = 2 * POINT                    # X3: proxy X - R >= +2.0 T with the paired item CI lower bound > 0
BAR_X4 = -3 * POINT                    # X4: M1 X >= R - 3.0 (R = F1 or rc5), X >= rc5 - 3.0 (R = C1, U4 item 8)
PARSE_P1 = (997, 1000)                 # X5: MSV-ID Pass-1 parse >= 0.997; Pass 2 = 1.000 (v95 b5)
BAR_X6 = -POINT                        # X6: proxy CI lower bound >= -1.0; MSV-ID each pass >= runs' mean - 1.0
X7_UTILS = ("0.92", "0.90")            # X7: vLLM 0.32.0 dry runs at gpu_memory_utilization 0.92 and 0.90
X7_VLLM = "0.32.0"
X7_MAX_S_PER_Q = 10                    # X7: 'limit 10 s average' (Guide: 'Average <= 10 s per question')
X8B_MARGIN = Decimal("0.0157")         # X8 (b): S without counting items >= R's - 0.0157
B6C_RC5_BOUND = 55                     # X8 (c) with rc5 as R: the plan's '<= 55 for Track 3'
SEEDS = {"x3": 2, "x4": 4, "x6": 0}    # X1 Random(0) and X2 Random(3) inside v95.b1 / v95.b2 (as B1, B2)

# --- P (addendum 1.1, 2.2, 2.3; c_training section 2) -----------------------------------------------------------------
PMAX = 4_660_000_000
P_R = 729_738_304                      # every Track-3 0.8B package (plan 4.1), dense: total = active
EXPECTED = {"XU": {"total": 34_614_191_472, "active": 3_408_569_712, "num_experts": 256},
            "XP": {"total": 11_446_560_112, "active": 3_393_496_432, "num_experts": 72}}
XP_UNTRIMMED = {"total": 11_939_550_576, "active": 3_886_486_896, "num_experts": 72}     # MS1 census
MULT_STATED = {"XU": "1.0318", "XP": "1.0322", "XP_total": "0.914", "XU_total": "0.818", "R": "1.2037"}
MOE_CAP_TOTAL, MOE_CAP_ACTIVE = 12_000_000_000, 4_000_000_000
TOP_K, BASE_EXPERTS, XP_EXPERTS, LAYERS, HIDDEN = 8, 256, 72, 40, 2048
VOCAB_FULL, VOCAB_TRIMMED = 248_320, 127_961
VOCAB_TENSORS = ("model.language_model.embed_tokens.weight", "lm_head.weight")
# routed experts in either on-disk layout (tools/moe/moe_checks.py): 'fused' (the Hub's experts.gate_up_proj [E, 2I, H] and
# experts.down_proj [E, H, I]) or 'per_expert' (ms-swift's save under transformers 5.16.1: experts.<e>.{gate,up,down}_proj)
FUSED_RX = re.compile(r"^(?!mtp\.)(.*)\.mlp\.experts\.(gate_up_proj|down_proj)$")
PER_EXPERT_RX = re.compile(r"^(?!mtp\.)(.*)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
ROUTER_RX = re.compile(r"^(?!mtp\.)(.*)\.mlp\.gate\.weight$")
E5_T_BAR = Fraction(93, 1000)          # bases addendum E5 (b): run 1's proxy Pass-1 T >= 0.093 (0.9 x 0.1036)

# --- cutoffs (addendum section 4 'Cutoffs', CET; the gate's constants: a different pin refuses) -----------------------
CUTOFFS = {
    "K1": dt.datetime(2026, 12, 21, 6, 0, tzinfo=CET),       # X_P built and MS1 passed, else X_P dropped
    "K2": dt.datetime(2026, 12, 21, 12, 0, tzinfo=CET),      # heal seed 42 running, else X_P dropped
    "K3": dt.datetime(2026, 12, 22, 12, 0, tzinfo=CET),      # the last MoE training run is exported
    "K4_FLOOR": dt.datetime(2026, 12, 23, 18, 0, tzinfo=CET),     # K4 at the latest: later of this and R + 6 h
    "K4_CAP": dt.datetime(2026, 12, 25, 0, 0, tzinfo=CET),        # 'so K4 is Fri 25 00:00 at the latest'
    "UPLOAD_CUTOFF": dt.datetime(2026, 12, 28, 12, 0, tzinfo=CET),   # a standby replaces R only with answers by then
    "GPU_RELEASE_LATEST": dt.datetime(2026, 12, 23, 18, 0, tzinfo=CET),  # GPUs 3-6 back at the latest (score_moe.sh)
}
K4_AFTER_R = dt.timedelta(hours=6)
K5_AFTER_K4 = dt.timedelta(hours=24)

# --- disk (addendum 1.5 D-1, D-2; bases addendum E10 (ii)) --------------------------------------------------------------
FLOOR_GB = 300
SAVE_PEAK_GB = {"heal": 218, "xu_seed": 339}
PLAN_RESERVE_GB = ((dt.datetime(2026, 12, 20, 14, 0, tzinfo=CET), 450), (dt.datetime(2026, 12, 21, 0, 0, tzinfo=CET), 380),
                   (dt.datetime(2026, 12, 21, 12, 0, tzinfo=CET), 280), (dt.datetime(2026, 12, 22, 0, 0, tzinfo=CET), 185),
                   (dt.datetime(2026, 12, 22, 8, 0, tzinfo=CET), 95), (None, 40))      # (until, GB): 'later, 40'
E10_ROUTE_MIN_GIB = 640

# --- runs and recipes (addendum 2.2, 2.3) ------------------------------------------------------------------------------
RUN1 = "sft_t3_q36moe_v94_nr"
RUN1_STEPS = 10124
BASE_MODEL = "Qwen/Qwen3.6-35B-A3B"
BASE_REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
RUN1_CODE_COMMIT = "c7671c04c04c50ddf3e65ca397623adf92029288"
V94_DATA = W / "sft" / "v94" / "full.jsonl"
V94_DATA_SHA256 = "1245c3289643ff86b997c00487ad2d6b1559194afbc6139433d69a709840b2cd"
SEED_ORDER = (42, 2, 3)                # slot 1, 2, 3 of each lineage: SEED = DATA_SEED
MOE_HEAL_REGEX = (r"^model\.language_model\.layers\.[0-9]+\.mlp\.(experts\.gate_up_proj|gate\.weight|"
                  r"shared_expert\.(gate_proj|up_proj)\.weight)$")
# the recipe values in a training log's 'run sh:' command (ms-swift's first log line)
XU_RECIPE = {"--model": BASE_MODEL, "--dataset": str(V94_DATA), "--learning_rate": "2e-5", "--num_train_epochs": "2",
             "--lr_scheduler_type": "cosine", "--warmup_ratio": "0.03", "--weight_decay": "0.0", "--packing": "true",
             "--padding_free": "true", "--max_length": "16384", "--deepspeed": "zero3", "--nproc_per_node": "4",
             "--freeze_vit": "false", "--freeze_aligner": "false", "--vit_lr": "2e-6", "--aligner_lr": "1e-5",
             "--freeze_parameters_regex": r"\.mlp\.experts\.", "--router_aux_loss_coef": "0.001",
             "--tuner_type": "full", "--template": "qwen3_5"}
XP_RECIPE = {"--dataset": str(V94_DATA), "--learning_rate": "1e-5", "--num_train_epochs": "2",
             "--lr_scheduler_type": "cosine", "--warmup_ratio": "0.03", "--weight_decay": "0.0", "--packing": "true",
             "--max_length": "16384", "--deepspeed": "zero3", "--nproc_per_node": "4", "--freeze_vit": "true",
             "--freeze_aligner": "true", "--freeze_parameters_ratio": "1", "--trainable_parameters_regex": MOE_HEAL_REGEX,
             "--router_aux_loss_coef": "0.001", "--tuner_type": "full", "--template": "qwen3_5"}
# keys a run may set differently from run 1 without changing the recipe (logging, saving, ports, loaders, resume)
NEUTRAL_ARGS = {"--master_port", "--save_steps", "--save_total_limit", "--logging_steps", "--dataloader_num_workers",
                "--dataset_num_proc", "--report_to", "--save_strategy", "--resume_from_checkpoint", "--use_hf",
                "--model_type", "--output_dir", "--seed", "--data_seed"}
XP_DROPS = {"--vit_lr", "--aligner_lr", "--padding_free"}     # run 1's keys a heal may omit (if present: run 1's value)
XP_FORBIDDEN = {"--freeze_parameters_regex"}                   # a heal trains the kept experts: never this freeze

READING = """\
How this gate reads the addendum where it leaves a choice (written down before any MoE statistic existed):
1. Units and exactness as the V95 gate (its READING 1): '1.0 point' is 0.01; a value exactly at a bar passes ('>=');
   '> 0' is strict; means and paired differences are exact fractions; dev bases are the aggregates' 4-decimal values.
   S = base x m with m = (4.66e9 / P)^0.1 (60-digit decimal); X8 (a) is compared exactly as base_X^10 P_R >= base_R^10
   P_X (the same as S_X >= S_R for non-negative bases).
2. X1, X2, X4 and X3's +2.0 are point estimates of paired differences of means over the same items; the paired 95%
   bootstrap CI (4,000 draws, option_s_gate's exact bounds, fixed seeds) is reported with each and is the bar where
   the addendum names a CI bound (X3: lower bound > 0; X6's mean clause: lower bound >= -1.0). Seeds as the V95 bars
   they mirror: X1 Random(0) Pass 1 then Pass 2 (B1), X2 Random(3) (B2), X3 Random(2) (B3), X4 Random(4) (B7), X6
   Random(0) (B4's mean clause; its MSV-ID part Random(0) as B4's).
3. X1 and X2 '>= R - m and >= rc5 - m': two comparisons when R is C1 or F1, one when R is rc5.
4. X3's proxy rows: unseen_v92 Pass-1 rows unseen by v9.4 (X's data) and, when R = C1, by v9.5 (C1's data)
   (option_s_gate.proxy_rows with the v9.4 cross-check, intersected): they must be the pinned 1,930 rows, else refused.
5. X4 'if valid': the V95 gate's M1 validity record (eval_v95/gate/M1/validity.json, read-only) says valid, for the
   pinned M1 set. R = F1 or rc5: X - R >= -3.0 points (point estimate; CI reported). R = C1 (U4 item 8, approved as
   recommended): X - rc5 >= -3.0 gates, X - C1 is reported. M1 not valid: reported only. R's M1 predictions: eval_v95
   when they exist there (rc5, C1), else eval_moe (F1: new predictions in the MoE root, plan M2).
6. X5 as the V95 gate's B5 (its READING 6) over X's MSV-ID, MSV-new and proxy predictions, both passes, plus the
   truncated replies of X's M1 predictions (their grader-string counts reported only).
7. X6 only when X is a soup of two or more runs: 'proxy X >= its runs' mean (paired CI lower bound >= -1.0)' as the
   V95 gate read the same words (READING 3): point estimate >= 0 AND CI lower bound >= -1.0; MSV-ID Pass 1 and Pass 2
   each >= the runs' mean - 1.0 (kept items).
8. X7: the two dry-run records score_moe.sh writes (package.dry_run on X's final artifact in envs/compat-vllm032,
   --gpu-mem 0.92 and 0.90; eval_moe/<X>/dry_run_<u>/dry_run.json and moe_kernel.txt). 'Passes': each record exists;
   both name the same package folder; vLLM 0.32.0; tensor_parallel_size 1 and trust_remote_code false (the yaml); the
   resolved gpu_memory_utilization is the requested one, set by --gpu-mem; an H100; Pass-1 and Pass-2 requests
   answered; seconds per question batched <= 10 (the average over the run; one-at-a-time reported); peak memory
   recorded; the MoE kernel recorded (vLLM's 'Using <backend> Unquantized MoE backend' line). A dry run not run that
   way (another version, TP, utilization, GPU, or a missing kernel or memory line) refuses; a FAILED marker (two failed
   attempts: the engine did not load or answer at that utilization) fails X7. The package is X's final artifact (the
   folder score_moe.sh records in eval_moe/<X>/package.txt and the dry runs load): P is recounted from its safetensors
   headers and config (MTP excluded and none present; routed experts in either on-disk layout, fused or per expert, E
   per layer; active = total - routed x (1 - k/E)) and must be the addendum's counts for the variant (X_U
   34,614,191,472 / 3,408,569,712; X_P 11,446,560,112 / 3,393,496,432), active <= 4e9 and, for X_P, total <= 12e9; its
   embed_tokens and lm_head hold the 127,961 rows of the ASCII trim, and every other tensor is byte-identical to X's
   scored export ckpt/<X>/export. A package that is not so is a packaging defect: the prelook refuses (stop and ask);
   X7 fails only on the dry runs (a FAILED marker, no request answered, or more than 10 s per question).
9. X8 as the V95 gate's B6 in S terms (its READING 7 for the inputs): (a) S_X >= S_R; (b) m_X (0.8 T_nc + 0.2 C)_X -
   m_R (0.8 T_nc + 0.2 C)_R >= -0.0157, T_nc over the 2,900 non-counting items, C over all items; (c) malformed Pass-1
   replies <= R's + max(5, 2 sqrt(4.4 R's)) (with rc5 as R the bound must be the plan's 55). P_X is item 8's recount,
   the active count: the gate never gates on the total, because a written Q3 = no (P is the total) means no MoE at the
   prelook and DROPPED at the final phase before the look is read (READING 12); the total-basis S is computed and
   reported. P_R = 729,738,304 (plan 4.1; rc5's FREEZE_FINAL record checked).
10. Judge verdicts as the V95 gate (its READING 8): a prompt judged unparsable after the 192-token retry (null in a
   verdicts file, no verdict in any other pair) counts as not correct; a prompt never judged refuses. Pairs: rc5's
   MSV-ID pairs, the proxy pairs judged before V95, the V95 pairs (eval_v95/judge), then the MoE pairs
   (eval_moe/judge/S_*), each in creation order; the later pair holds where two disagree (conflicts counted).
11. Timing (CET). An MoE training run's export time: the time on tools/moe/export_run.sh's '<ISO time>
   EXPORT-VERIFIED: ' line in logs/export_<run>.log, once ckpt/<run>/export/config.json exists; a soup's: the mtime of
   logs/export_<soup>.log once it holds package.soup's '"ok": true' (the V95 gate's READING 11); recorded once in
   eval_moe/gate/export_times.json when first seen. K1: MS1 passes only with the prune tool's report
   (tools/moe/prune_experts.py ms1 --part report: ms1_report.json, pinned as XP_MS1_EVIDENCE) written (mtime) at or
   before Mon 21 06:00, every check in it true, 20 of 20 MS1 rows parsed, a named MoE kernel, a 20-step smoke with
   finite loss, and this gate's own census of XP_PRUNED_DIR (72 experts per layer in either layout, routers [72, 2048],
   no mtp.*, 11,939,550,576 total and 3,886,486,896 active untrimmed) and the keep-set's form (40 strictly increasing
   lists of 72 ids in [0, 256)); the gate's MS1 record says PASSED, FAILED (any failure drops X_P) or DROPPED (report
   after K1). K2: heal seed 42 (the first XP_HEAL_RUNS name) is running at Mon 21 12:00: in its chain log
   (logs/chain_moe_heal42.log, tools/moe/make_chain_moe.sh; its one resume writes the same log) an attempt, the first
   launch or the resume ('<ISO time> ... launching <run> on GPUs ...'), launched at or before K2 and had not ended in
   failure at K2: no end line ('<ISO time> heal42: train/sft.sh exit <rc>', or 'CHAIN-MOE-heal42-FAILED' after a signal)
   at or before K2, or an end by K2 followed by the chain's 'heal42: trained:' line; and its training log exists
   (recorded once, when decided, in eval_moe/gate/K2/k2.json); otherwise X_P is dropped. An attempt that failed before
   K2 never counts, whatever launched after K2.
   K3 ('the last MoE training run is exported'):
   a training run is an ingredient only if its export time is at or before Tue 22 12:00, so the ingredients are final
   at K3; the decision therefore starts no earlier than K3. K4: X's prelook starts only after R is decided (the V95
   records: C1 ADOPTED, or F1 decided after C1 was not adopted or abandoned; R = rc5 when F1 is not adopted or
   abandoned) and at or after K3; K4_latest = min(max(Wed 23 18:00, R's decision + 6 h), Fri 25 00:00) (R's decision
   time: the written_at of the V95 record that decided it). A prelook that starts after K4_latest records ABANDONED; a
   final that starts or is written after K4_latest records ABANDONED (no dev look read), and score_moe.sh takes no dev
   look after it. K5 (upload) is the coordinator's; GPUs 3-6 go back by the coordinator's release, at the latest by
   tools/moe/gpus36.sh's release-at watcher (Wed 23 18:00), and score_moe.sh stops its GPU 3-6 blocks before then.
12. The variant at the prelook (= K4), from RULE_STATUS.txt as committed on moe-route then and what exists, never from
   scores: Q1 = no: no MoE (NO_MOE). Q3 = no (P is the total): no MoE (NO_MOE), because X_U is out (section 4: 'If a
   written answer says P = total, ... X_U is out') and X_P cannot be designated (U2, approved: 'X_P only with Q1 and Q3
   (Q3 = active, or a written statement of how the "Total Parameters" field feeds P that gives the active count)'), so
   no Track-3 dev look is spent on a model that cannot ship. X_U is out if Q2 = no (the 12B cap applies). X = X_U if
   Q1 = yes, Q2 = yes, X_U is not out and run 1 is exported by K3. Otherwise X = X_P if X_P exists: XP_KEEP_SET pinned,
   the MS1 record PASSED (K1), K2 met, and at least one heal exported by K3 (a pinned MS1 report without the gate's MS1
   record refuses: run ms1 first). Otherwise X = X_U as a standby if X_U exists and is not out; otherwise NO_MOE. The
   basis is always active. Designation (shipping rule): X_U CANDIDATE only with Q1 = Q2 = Q3 = yes; X_P CANDIDATE only
   with Q1 = Q3 = yes (a written statement that the 'Total Parameters' field feeds P with the active count is filed as
   Q3 = yes); a written no to a question the variant needs makes it OUT (Q1 or Q3 for X_P; Q1, Q2 or Q3 for X_U;
   DROPPED at the final phase, before the look is read, if it arrives between the phases); otherwise STANDBY, which
   replaces R only if the answers are committed by Mon Dec 28 12:00 (the designation command). The variant never
   changes after the prelook. An answered question needs its verbatim words and source in RULE_STATUS.txt and the same
   words (whitespace-normalized, at least MIN_VERBATIM characters) inside the 'Answer / ruling' cell of a six-cell row,
   dated OHL_ANSWERS_FROM (2026-12-20, the e-mail) or later, of
   docs/office_hours_log.md (committed on registry-v1 or moe-route) whose 'Confirmed in writing?' cell starts with
   'Yes'; the user's relay of 2026-12-20 00:20 never counts (U2).
13. Pins as the V95 gate's READING 13: a filled pin never changes once a record holds it (every decision record, the
   MS1, K2 and E5 records); the values copied from the V95 pins must equal registry-v1's committed tools/v95/PINS.txt;
   the scoring code (eval/ as EVAL_TREE; the CODE_* blobs) must be equal on registry-v1 and at HEAD and committed; the
   MoE code (MOECODE_* blobs: soup, export, safetensors_io, dry_run, validate_submission, param_count, the vLLM 0.32.0
   env) at HEAD and committed; this gate, score_moe.sh (and its jobs/ copy) and e5_read_proxy_t.py as pinned.
14. Training provenance of every ingredient: its training log logs/sft_<run>.log, whose 'run sh:' command holds the
   recipe: run 1 = addendum 2.2 (seed 42); an X_U seed = run 1's command except --seed/--data_seed (its slot's seed),
   --output_dir and neutral keys; a heal = addendum 2.3 step 4 (model XP_PRUNED_DIR; its slot's seed) and otherwise run
   1's command (neutral keys excepted; run 1's ViT/aligner rates and --padding_free may be absent, and a heal never
   passes --freeze_parameters_regex); every 'run sh:' line of a log agrees on the recipe (a resume adds
   --resume_from_checkpoint; the number of lines is reported, the one-resume rule is not enforced here); training
   complete (the 'train_runtime' summary with 'global_step/max_steps' N/N; run 1: 10,124); the stage's chain script
   names the run and v9.4's data sha256 (run 1: the pinned chain_moe1.sh and its 'MOE1-TRAINED' line; the others:
   scratch/coordinator/moe/chain_moe_<tag>/chain_moe_<tag>.sh of tools/moe/make_chain_moe.sh, tags xu2, xu3, heal42,
   heal2, heal3); the data file's sha256 is v9.4's now. Soups: package.soup's report names exactly the ingredients in
   order with their safetensors sha256 now (as the V95 gate's soup check).
15. R's records: rc5's from the pinned files (V95 pins); C1's or F1's predictions from eval_v95 with the sha256 its V95
   prelook record lists (when listed); its dev aggregate as its V95 final record pins it.
16. A prelook refuses (stop and ask) if any trace of a dev look of X's run exists (the V95 gate's READING 16). M3
   slices of X against R are reported, never gating. Before the prelook no MoE candidate statistic is read; the E5
   exception (run 1's proxy T, read once by e5_read_proxy_t.py) is never read by this gate."""


# --- small helpers ---------------------------------------------------------------------------------------------------
def now() -> dt.datetime:
    return dt.datetime.now(CET)


sha256_file, sha256_text, jsonl, load_json = v.sha256_file, v.sha256_text, v.jsonl, v.load_json
iso, parse_time, fl, pts, ci_txt, write_atomic = v.iso, v.parse_time, v.fl, v.pts, v.ci_txt, v.write_atomic
TO_FILL = v.TO_FILL
FILE_PIN, BLOB_PIN, HEX40, HEX64 = v.FILE_PIN, v.BLOB_PIN, v.HEX40, v.HEX64
NAME_RX = re.compile(r"[a-z0-9][a-z0-9_]*")


def git(*args: str, binary: bool = False):
    return v._git(*args, binary=binary)


def git_show(rev: str, rel: str) -> bytes | None:
    return v.git_show(rev, rel)


def dec60(x) -> Decimal:
    with localcontext() as c:
        c.prec = 60
        if isinstance(x, Fraction):
            return Decimal(x.numerator) / Decimal(x.denominator)
        return Decimal(x)


def mult(p: int) -> Decimal:
    """m = (4.66e9 / P)^0.1, to 60 digits."""
    if int(p) <= 0:
        raise Refused(f"P {p} is not positive")
    with localcontext() as c:
        c.prec = 60
        return ((Decimal(PMAX) / Decimal(int(p))).ln() / 10).exp()


def s_ge(base_x: Fraction, p_x: int, base_r: Fraction, p_r: int) -> bool:
    """base_x (Pmax / p_x)^0.1 >= base_r (Pmax / p_r)^0.1, exactly: base_x^10 p_r >= base_r^10 p_x (bases >= 0)."""
    if base_x < 0 or base_r < 0:
        raise Refused("a negative base score")
    return Fraction(base_x) ** 10 * p_r >= Fraction(base_r) ** 10 * p_x


def to_json(x):
    if isinstance(x, Decimal):
        return float(x)
    if isinstance(x, dict) and not ({"n", "diff", "ci95", "boot", "how"} <= set(x)):
        return {str(k): to_json(val) for k, val in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_json(val) for val in x]
    return v.to_json(x)


def norm_ws(s: str) -> str:
    return " ".join(str(s).split())


# --- the approved rule text --------------------------------------------------------------------------------------------
def rules_text(rev: str) -> str:
    """The quoted sections of both addenda at a commit, verbatim; Refused if one is missing or not unique."""
    out = []
    for doc, start, stop in RULE_SECTIONS:
        raw = git_show(rev, doc)
        if raw is None:
            raise Refused(f"git show {rev}:{doc} failed")
        lines = raw.decode().split("\n")
        at = [i for i, x in enumerate(lines) if x.startswith(start)]
        if len(at) != 1:
            raise Refused(f"{doc} at {rev[:12]}: '{start}' found {len(at)} times, not once")
        if stop is None:
            end = len(lines)
        else:
            end = next((i for i in range(at[0] + 1, len(lines)) if lines[i].startswith(stop)), None)
            if end is None:
                raise Refused(f"{doc} at {rev[:12]}: no '{stop}' after '{start}'")
        block = lines[at[0]:end]
        while block and (not block[-1].strip() or set(block[-1].strip()) == {"-"}):
            block.pop()
        out.append(f"[{doc}]\n" + "\n".join(block))
    return "\n\n".join(out) + "\n"


# --- pins ------------------------------------------------------------------------------------------------------------
# the scoring code outside eval/ (as the V95 gate pins it; equal on registry-v1 and at HEAD), and the MoE code at HEAD
SCORING_CODE = {k: v.CODE_PINS[k] for k in ("CODE_TRAIN_REWARDS", "CODE_TRAIN_PREPARE_RL", "CODE_TAXONOMY", "CODE_GUARD",
                                            "CODE_TRAIN_PREPARE_DATA", "CODE_LEDGER", "CODE_ENV_TRAIN_SH",
                                            "CODE_ENV_TRAIN_LOCK")}
MOE_CODE = {"MOECODE_SOUP": "package/soup.py", "MOECODE_EXPORT": "package/export.py",
            "MOECODE_SAFETENSORS_IO": "package/safetensors_io.py", "MOECODE_DRY_RUN": "package/dry_run.py",
            "MOECODE_VALIDATE": "package/validate_submission.py", "MOECODE_PARAM_COUNT": "package/param_count.py",
            "MOECODE_COMPAT032_LOCK": "envs/compat-vllm032/uv.lock", "MOECODE_COMPAT032_ENV": "envs/compat-vllm032/env.sh"}
BLOBS = {**SCORING_CODE, **MOE_CODE, "V95_GATE_BLOB": "tools/v95/v95_gate.py"}
# values copied from the V95 pins (registry-v1, committed): the files and values this gate reads through v95_gate
V95_FILE_KEYS = (*v.FILTERED, "RC5T3_MSVID_REPORT", "RC5T3_MSVID_PENDING", "RC5T3_MSVID_VERDICTS",
                 "RC5T3_MSVID_P1_PREDS", "RC5T3_MSVID_P2_PREDS", "RC5T3_PROXY_P1_PREDS", "RC5T3_PROXY_P2_PREDS",
                 *(f"{p}_MSVID_{k}" for p in ("RC5T3R1", "RC5T3R2", "RC5T3R3", "RC5T2") for k in ("PENDING", "VERDICTS")),
                 "RC5T3R1_STRICT_PENDING", "RC5T3R1_STRICT_VERDICTS",
                 *(f"PROXY_PAIR_{k.upper()}_{x}" for k in v.PROXY_PAIRS for x in ("REQ", "VER")),
                 "R_T3_DEV_AGG", "XCHECK", "V94_FREEZE_MANIFEST")
V95_VALUE_KEYS = ("EVAL_TREE", "OPTION_S_GATE_SHA256", "V94_DATA_SHA256", "PROXY_IDS1_SHA256", "PROXY_IDS2_SHA256",
                  "JUDGE_SNAPSHOT", "M1_SET", "M1_ITEMS", "M1_CONSTANT", "M1_IMAGES_SHA256", "V95_DATA_SHA256",
                  "V95_FREEZE_MANIFEST")
NONE_OK = {"XP_KEEP_SET": "X_P is not built (no keep-set): X_P does not exist"}
NAME_KEYS = {"XU_SEED_RUNS": 2, "XU_SOUP": 1, "XP_HEAL_RUNS": 3, "XP_SOUP": 1}
NAME_DEFAULTS = {"XU_SEED_RUNS": f"{RUN1}_d2 {RUN1}_d3", "XU_SOUP": "soup_t3_q36moe_v94_xu",   # tools/moe/make_chain_moe.sh
                 "XP_HEAL_RUNS": "sft_t3_q36moe72_v94_heal sft_t3_q36moe72_v94_heal_d2 sft_t3_q36moe72_v94_heal_d3",
                 "XP_SOUP": "soup_t3_q36moe72_v94_xp"}


def chain_tag(lineage: str, slot: int) -> str:
    """make_chain_moe.sh's chain tag of a stage: heal42 / heal2 / heal3, xu2 / xu3 (run 1: chain_moe1)."""
    return f"{'heal' if lineage == 'XP' else 'xu'}{SEED_ORDER[slot]}"


def chain_files(lineage: str, slot: int) -> tuple[Path, Path]:
    tag = chain_tag(lineage, slot)
    return COORD / "moe" / f"chain_moe_{tag}" / f"chain_moe_{tag}.sh", LOGS / f"chain_moe_{tag}.log"


def fixed_values() -> dict[str, str]:
    return {"PINS_FORMAT": "moe-pins-1", "ADDENDUM_DOC": ADDENDUM_DOC, "BASES_ADDENDUM_DOC": BASES_DOC,
            "ADDENDUM_COMMIT": ADDENDUM_COMMIT, "APPROVAL_COMMIT": APPROVAL_COMMIT, "EVAL_TREE": v.EVAL_TREE,
            "OPTION_S_GATE_SHA256": v.OG_SHA256, "BASE_MODEL": BASE_MODEL, "BASE_REVISION": BASE_REVISION,
            "V94_DATA_SHA256": V94_DATA_SHA256, "RUN1": RUN1, "RUN1_CODE_COMMIT": RUN1_CODE_COMMIT,
            "RUN1_CHAIN_LOG": str(LOGS / "chain_moe1.log")}


def fixed_file_paths() -> dict[str, Path]:
    f = v.fixed_file_pins()
    out = {k: f[k] for k in V95_FILE_KEYS}
    out["BASE_CONFIG"] = HF_HUB / "models--Qwen--Qwen3.6-35B-A3B" / "snapshots" / BASE_REVISION / "config.json"
    out["RUN1_RECIPE"] = COORD / "moe" / "chain_moe1" / "chain_moe1.sh"
    out["RC5_FREEZE"] = W / "release" / "FREEZE_FINAL_20261218.json"
    return out


def pin_specs() -> list[tuple[str, str, frozenset]]:
    """(key, kind, contexts). Contexts: '*' every call, XU / XP the variant, MS1, K2, E5. Kinds: fixed, text, hex64,
    time, file (sha256 + this gate's path), vfile (sha256 + a path; NONE_OK keys may be 'none'), path, blob (git blob +
    the repository path of BLOBS), names (space-separated run names, NAME_KEYS counts), v95 (equal to registry-v1's V95
    pin of that key)."""
    S: list[tuple[str, str, frozenset]] = []

    def add(key, kind, *ctx):
        S.append((key, kind, frozenset(ctx or ("*",))))
    for k in ("PINS_FORMAT", "ADDENDUM_DOC", "BASES_ADDENDUM_DOC", "ADDENDUM_COMMIT", "APPROVAL_COMMIT"):
        add(k, "fixed")
    add("APPROVAL", "text")
    add("RULES_TEXT_SHA256", "hex64")
    add("GATE_SHA256", "hex64")
    add("SCORE_JOB_SHA256", "hex64")
    add("E5_SCRIPT_SHA256", "hex64", "E5")
    for k in BLOBS:
        add(k, "blob", *(("XU", "XP") if k in MOE_CODE else ()))   # the MoE code: read by the decision (soup, dry run)
    add("TRANSCRIPTION_CHECK", "text")
    for k in CUTOFFS:
        add(k, "time")
    for k in ("BASE_MODEL", "BASE_REVISION", "RUN1", "RUN1_CODE_COMMIT", "RUN1_CHAIN_LOG"):
        add(k, "fixed")
    add("BASE_CONFIG", "file")
    add("RUN1_RECIPE", "file")
    add("RC5_FREEZE", "file")
    for k in NAME_KEYS:
        add(k, "names")
    add("XP_KEEP_SET", "vfile", "XP", "MS1")
    add("XP_PRUNED_DIR", "path", "XP", "MS1")
    add("XP_MS1_EVIDENCE", "vfile", "MS1")
    for k in V95_VALUE_KEYS:
        add(k, "v95")
    for k in V95_FILE_KEYS:
        add(k, "v95")
    return S


def contexts_for(what: str) -> set[str]:
    return {"*": {"*"}, "XU": {"*", "XU"}, "XP": {"*", "XP"}, "MS1": {"*", "MS1"}, "E5": {"*", "E5"}}[what]


def pin_path(pins: dict, key: str) -> Path:
    val = pins[key]
    m = FILE_PIN.fullmatch(val)
    return Path(m.group(2)) if m else Path(val)


def names(pins: dict, key: str) -> list[str]:
    return pins.get(key, "").split()


def pin_value_problem(key: str, kind: str, val: str) -> str | None:
    """None if the (filled) value has the right form; checks no file."""
    if kind == "fixed":
        want = fixed_values()[key]
        return None if val == want else f"must be {want}"
    if kind == "hex64":
        return None if HEX64.fullmatch(val) else "not 64 lowercase hex"
    if kind == "text":
        if key == "APPROVAL" and not ("2026-12-20" in val and "09:35" in val and APPROVAL_QUOTE in val):
            return f"must quote the approval of 2026-12-20 09:35 CET ('{APPROVAL_QUOTE}')"
        return None if val.strip() else "empty"
    if kind == "time":
        try:
            t = dt.datetime.fromisoformat(val)
        except ValueError:
            return "not an ISO time"
        if t.tzinfo is None:
            return "an ISO time without its offset"
        return None if t == CUTOFFS[key] else f"must be the addendum's {iso(CUTOFFS[key])}"
    if kind == "file":
        m = FILE_PIN.fullmatch(val)
        if not m:
            return "not '<sha256>  <absolute path>'"
        want = fixed_file_paths()[key]
        return None if Path(m.group(2)) == want else f"path must be {want}"
    if kind == "vfile":
        if key in NONE_OK and val == "none":
            return None
        return None if FILE_PIN.fullmatch(val) else "not '<sha256>  <absolute path>'"
    if kind == "path":
        return None if val.startswith("/") and " " not in val else "not an absolute path"
    if kind == "blob":
        m = BLOB_PIN.fullmatch(val)
        if not m:
            return "not '<git blob>  <repository path>'"
        return None if m.group(2) == BLOBS[key] else f"path must be {BLOBS[key]}"
    if kind == "names":
        xs = val.split()
        if len(xs) != NAME_KEYS[key] or not all(NAME_RX.fullmatch(x) for x in xs) or len(set(xs)) != len(xs):
            return f"not {NAME_KEYS[key]} distinct run names"
        return None
    if kind == "v95":
        return None if val.strip() else "empty"          # equality with registry-v1's V95 pin is checked by check_pins
    return f"unknown kind {kind}"


def v95_committed_pins() -> dict:
    raw = git_show(V95_REF, v.PINS_REL)
    if raw is None:
        raise Refused(f"git show {V95_REF}:{v.PINS_REL} failed")
    pins, probs = v.parse_pins(raw.decode())
    if probs:
        raise Refused(f"{V95_REF}:{v.PINS_REL}: {probs[:3]}")
    return pins


def current_pins() -> dict[str, str]:
    """print-pins: every pin's value computed now (read-only; sha256 only), TO_FILL where unknown."""
    out: dict[str, str] = {}
    fixed, files = fixed_values(), fixed_file_paths()
    try:
        vp = v95_committed_pins()
    except Refused:
        vp = {}
    for key, kind, _ in pin_specs():
        if kind == "fixed":
            out[key] = fixed[key]
        elif kind == "time":
            out[key] = iso(CUTOFFS[key])
        elif kind == "file":
            f = files[key]
            out[key] = f"{sha256_file(f)}  {f}" if f.is_file() else TO_FILL
        elif kind == "v95":
            out[key] = vp.get(key, TO_FILL)
        elif kind == "blob":
            rc, blob = git("rev-parse", f"HEAD:{BLOBS[key]}")
            out[key] = f"{blob.strip()}  {BLOBS[key]}" if rc == 0 and HEX40.fullmatch(blob.strip()) else TO_FILL
        elif kind == "names":
            out[key] = NAME_DEFAULTS[key]
        elif key == "APPROVAL":
            out[key] = (f'2026-12-20 09:35 CET: "{APPROVAL_QUOTE}" (E1-E11 of {BASES_DOC} section 5, which merge U1-U7; '
                        "recorded in 16e93b6)")
        elif key == "RULES_TEXT_SHA256":
            out[key] = sha256_text(rules_text(ADDENDUM_COMMIT))
        elif key == "GATE_SHA256":
            out[key] = sha256_file(Path(__file__).resolve())
        elif key == "SCORE_JOB_SHA256":
            f = REPO / JOB_REL
            out[key] = sha256_file(f) if f.is_file() else TO_FILL
        elif key == "E5_SCRIPT_SHA256":
            f = REPO / E5_REL
            out[key] = sha256_file(f) if f.is_file() else TO_FILL
        else:
            out[key] = TO_FILL
    return out


def blob_problems(key: str, val: str, refs: tuple[str, ...]) -> list[str]:
    p = []
    blob, rel = BLOB_PIN.fullmatch(val).groups()
    for rev in refs:
        rc, out = git("rev-parse", f"{rev}:{rel}")
        if rc != 0 or out.strip() != blob:
            p.append(f"PINS: {key}: {rel} is blob {out.strip()[:12] or '?'} at {rev}, pinned {blob[:12]} (the code the "
                     "decisions read changed: stop and ask)")
    rc, out = git("status", "--porcelain", "--untracked-files=no", "--", rel)
    if rc != 0 or out.strip():
        p.append(f"PINS: {key}: {rel} has uncommitted changes in {REPO}")
    return p


def check_pins(ctx: set[str], records: dict | None = None, require_job_copy: bool = False) -> tuple[dict, list[str]]:
    """The pins as committed on moe-route, for the contexts ctx: (pins, problems); empty problems = pinned."""
    p: list[str] = []
    if not PINS_FILE.is_file():
        return {}, [f"{PINS_FILE} is missing (copy PINS_TEMPLATE.txt, fill it with print-pins, commit it on {MOE_REF})"]
    data = PINS_FILE.read_bytes()
    pins, probs = v.parse_pins(data.decode())
    p += probs
    if git_show(MOE_REF, PINS_REL) != data:
        p.append(f"{PINS_REL} differs from {MOE_REF}'s committed file (the pins are read only as committed)")
    specs = pin_specs()
    for k in sorted(set(pins) - {k for k, _, _ in specs}):
        p.append(f"PINS: unknown key {k}")
    files = fixed_file_paths()
    try:
        vp = v95_committed_pins()
    except Refused as e:
        vp = {}
        p.append(str(e))
    for key, kind, need in specs:
        if key not in pins:
            p.append(f"PINS: key {key} missing")
            continue
        val = pins[key]
        needed = bool(need & ctx)
        if key in ("XP_PRUNED_DIR", "XP_MS1_EVIDENCE") and pins.get("XP_KEEP_SET") == "none":
            needed = False                     # X_P not built: nothing of it is read
        if val == TO_FILL:
            if needed:
                p.append(f"PINS: {key} is TO_FILL but needed here")
            continue
        bad = pin_value_problem(key, kind, val)
        if bad:
            p.append(f"PINS: {key}={val[:90]}: {bad}")
            continue
        if kind == "v95":
            if vp and vp.get(key) != val:
                p.append(f"PINS: {key} is not registry-v1's committed V95 pin ({str(vp.get(key))[:60]})")
                continue
            if key in fixed_values() and val != fixed_values()[key]:
                p.append(f"PINS: {key}={val[:70]} is not this gate's {fixed_values()[key][:70]}")
                continue
            if FILE_PIN.fullmatch(val):
                kind = "vfile"                 # then its file is checked below
        if kind == "blob":
            if key in MOE_CODE and not needed:
                continue                       # MoE code: checked for the decision only (E5, plan, pending, MS1 skip it)
            refs = (V95_REF, "HEAD") if key in SCORING_CODE or key == "V95_GATE_BLOB" else ("HEAD",)
            p += blob_problems(key, val, refs)
            continue
        if kind == "vfile" and val == "none":
            continue
        if kind in ("file", "vfile"):
            sha, path = FILE_PIN.fullmatch(val).groups()
            f = Path(path)
            if kind == "file" and f != files[key]:
                continue
            if not f.is_file():
                p.append(f"PINS: {key}: {f} is missing")
            elif sha256_file(f) != sha:
                p.append(f"PINS: {key}: {f} has sha256 {sha256_file(f)} now, pinned {sha}")
        if kind == "path" and needed and key.endswith("_LOG") and not Path(val).is_file():
            p.append(f"PINS: {key}: {val} is missing")
        if key == "JUDGE_SNAPSHOT" and not (Path(val) / "config.json").is_file():
            p.append(f"PINS: {key}: {val} is not a model snapshot")
    # the MoE run names: distinct from each other and from run 1
    allnames = [RUN1] + [x for k in NAME_KEYS for x in names(pins, k)]
    if len(set(allnames)) != len(allnames):
        p.append(f"PINS: the MoE run names repeat: {allnames}")
    # this gate, the job (and its jobs/ copy), the E5 script: the pinned files, committed on moe-route
    for key, rel, path in (("GATE_SHA256", GATE_REL, Path(__file__).resolve()), ("SCORE_JOB_SHA256", JOB_REL, REPO / JOB_REL),
                           ("E5_SCRIPT_SHA256", E5_REL, REPO / E5_REL)):
        want = pins.get(key)
        if want in (None, TO_FILL):
            continue
        if not path.is_file() or sha256_file(path) != want:
            p.append(f"{rel} is not the pinned file ({key} {want[:12]}..)")
        c = git_show(MOE_REF, rel)
        if c is None or hashlib.sha256(c).hexdigest() != want:
            p.append(f"{rel} on {MOE_REF} is not the pinned file (commit it before the pins)")
        if key == "SCORE_JOB_SHA256" and (require_job_copy or JOB_COPY.exists()):
            if not JOB_COPY.is_file() or sha256_file(JOB_COPY) != want:
                p.append(f"{JOB_COPY} is not the pinned score_moe.sh")
    if not v.OG_FILE.is_file() or sha256_file(v.OG_FILE) != v.OG_SHA256:
        p.append(f"{v.OG_FILE} is not the verified option_s_gate.py")
    # the approved text: equal at ADDENDUM_COMMIT, on moe-route and on registry-v1 (no rule changed after approval)
    try:
        t0 = rules_text(ADDENDUM_COMMIT)
        if pins.get("RULES_TEXT_SHA256") not in (None, TO_FILL) and sha256_text(t0) != pins["RULES_TEXT_SHA256"]:
            p.append(f"RULES_TEXT_SHA256 is not the quoted sections at {ADDENDUM_COMMIT[:12]} ({sha256_text(t0)[:12]}..)")
        for rev in (MOE_REF, V95_REF, "HEAD"):
            if rules_text(rev) != t0:
                p.append(f"the quoted addendum sections differ between {ADDENDUM_COMMIT[:12]} and {rev}: a rule changed "
                         "after the approval; stop and ask the user")
        for rev in (MOE_REF, V95_REF):
            if git("merge-base", "--is-ancestor", APPROVAL_COMMIT, rev)[0] != 0:
                p.append(f"the approval commit {APPROVAL_COMMIT[:12]} is not an ancestor of {rev}")
    except Refused as e:
        p.append(str(e))
    # eval/: the tree that scored every R record, unchanged at HEAD and on registry-v1, nothing uncommitted
    for rev in (f"{V95_REF}:eval", "HEAD:eval"):
        rc, out = git("rev-parse", rev)
        if rc != 0 or out.strip() != v.EVAL_TREE:
            p.append(f"{rev} is tree {out.strip()[:12] or '?'}, not {v.EVAL_TREE[:12]} (eval/ stays unchanged)")
    rc, out = git("status", "--porcelain", "--untracked-files=no", "--", "eval/")
    if rc != 0 or out.strip():
        p.append(f"{REPO} has uncommitted eval/ changes")
    # a filled pin never changes once a record holds it
    for name, rec in sorted((records or {}).items()):
        olds = [(f"X {ph} was decided", (rec.get(ph) or {}).get("pins")) for ph in ("prelook", "final")] \
            if name == "X" else [(f"{name}'s record was written", (rec or {}).get("pins"))]
        for when, old in olds:
            for k, val in (old or {}).items():
                if val != TO_FILL and pins.get(k) != val:
                    p.append(f"PINS: {k} was {str(val)[:60]} when {when}, now {str(pins.get(k))[:60]}: a filled pin "
                             "never changes")
    return pins, p


def require_pins(what: str, records: dict | None = None, job_copy: bool = False) -> dict:
    pins, probs = check_pins(contexts_for(what), records, job_copy)
    if probs:
        raise Refused("pins: " + "; ".join(probs[:12]) + (f" (+{len(probs) - 12} more)" if len(probs) > 12 else ""))
    return pins


def gate_id(pins: dict) -> dict:
    rc, out = git("log", "-1", "--format=%H %cI", MOE_REF, "--", PINS_REL)
    me = Path(__file__).resolve()
    return {"file": str(me), "sha256": sha256_file(me), "pins_commit": out.strip() if rc == 0 else None,
            "addendum_commit": ADDENDUM_COMMIT, "rules_sha256": pins.get("RULES_TEXT_SHA256"),
            "v95_gate": str(V95_FILE), "v95_gate_sha256": sha256_file(V95_FILE)}


# --- the organizers' written answers (RULE_STATUS.txt) ---------------------------------------------------------------
QUESTIONS = ("Q1", "Q2", "Q3")
ANSWERS = ("yes", "no", "unanswered")
RELAY_QUOTES = ("Organizers have no issues with the changes",            # the user's relay of 2026-12-20 00:20 (U2)
                "understand that I can basically change all the options")
MIN_VERBATIM = 12                      # characters (whitespace-normalized) of an answer's verbatim words
OHL_ANSWERS_FROM = "2026-12-20"        # the MoE questions were e-mailed on 2026-12-20: an answer row is dated then or later


def parse_rule_status(text: str) -> dict:
    vals, probs = v.parse_pins(text)
    if probs:
        raise Refused(f"{RULES_REL}: {probs[:3]}")
    want = {"RULE_STATUS_FORMAT"} | {f"{q}{s}" for q in QUESTIONS for s in ("", "_VERBATIM", "_SOURCE")}
    if set(vals) != want:
        raise Refused(f"{RULES_REL}: keys {sorted(set(vals) ^ want)} missing or unknown")
    if vals["RULE_STATUS_FORMAT"] != "moe-rules-1":
        raise Refused(f"{RULES_REL}: RULE_STATUS_FORMAT must be moe-rules-1")
    out = {}
    for q in QUESTIONS:
        a = vals[q].strip()
        if a not in ANSWERS:
            raise Refused(f"{RULES_REL}: {q}={a!r} (yes, no or unanswered)")
        words, src = vals[f"{q}_VERBATIM"].strip(), vals[f"{q}_SOURCE"].strip()
        if a == "unanswered":
            if words or src:
                raise Refused(f"{RULES_REL}: {q} is unanswered but has verbatim words or a source")
        else:
            if len(norm_ws(words)) < MIN_VERBATIM or not src:
                raise Refused(f"{RULES_REL}: {q}={a} needs the organizers' words ({q}_VERBATIM, at least {MIN_VERBATIM} "
                              f"characters: quote enough of their reply to be unambiguous) and {q}_SOURCE")
            if any(norm_ws(r).lower() in norm_ws(words).lower() for r in RELAY_QUOTES):
                raise Refused(f"{RULES_REL}: {q}'s words are the user's relay, not the organizers' written answer (U2)")
        out[q] = {"answer": a, "verbatim": words, "source": src}
    return out


def ohl_written_rows(text: str) -> list[str]:
    """The 'Answer / ruling' cells (4th), whitespace-normalized, of the table rows of docs/office_hours_log.md that have
    exactly the log's six cells, a Date cell starting with a date on or after OHL_ANSWERS_FROM (the MoE questions were
    sent then: an answer to them cannot be older) and a 'Confirmed in writing?' cell (5th) starting with 'Yes'. A row
    with a stray '|' inside a cell does not count (fails closed)."""
    rows = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = line.split("|")
        if len(cells) != 8 or cells[0].strip() or cells[7].strip():
            continue
        m = re.match(r"\s*(\d{4}-\d{2}-\d{2})\b", cells[1])
        if m and m.group(1) >= OHL_ANSWERS_FROM and cells[5].strip().startswith("Yes"):
            rows.append(norm_ws(cells[4]))
    return rows


def rule_status() -> dict:
    """RULE_STATUS.txt as committed on moe-route, each answered question's words filed in the office-hours log."""
    if not RULES_FILE.is_file():
        raise Refused(f"{RULES_FILE} is missing")
    data = RULES_FILE.read_bytes()
    if git_show(MOE_REF, RULES_REL) != data:
        raise Refused(f"{RULES_REL} differs from {MOE_REF}'s committed file (the written answers are read only as "
                      "committed)")
    st = parse_rule_status(data.decode())
    rows = []
    for rev in (V95_REF, MOE_REF):
        raw = git_show(rev, OHL_REL)
        if raw is not None:
            rows += ohl_written_rows(raw.decode())
    for q, a in st.items():
        if a["answer"] != "unanswered" and not any(norm_ws(a["verbatim"]) in r for r in rows):
            raise Refused(f"{q}={a['answer']}: its words are not in the 'Answer / ruling' cell of a row of {OHL_REL} "
                          f"dated {OHL_ANSWERS_FROM} or later whose 'Confirmed in writing?' cell starts with 'Yes' "
                          f"(committed on {V95_REF} or {MOE_REF}): file them verbatim first (U2)")
    rc, out = git("log", "-1", "--format=%H %cI", MOE_REF, "--", RULES_REL)
    rc2, blob = git("rev-parse", f"{MOE_REF}:{RULES_REL}")
    return {"answers": {q: a["answer"] for q, a in st.items()}, "detail": st,
            "commit": out.strip().split(" ")[0] if rc == 0 and out.strip() else None,
            "committed_at": out.strip().split(" ")[1] if rc == 0 and len(out.strip().split(" ")) > 1 else None,
            "blob": blob.strip() if rc2 == 0 else None}


def choose_variant(q: dict, xu_ok: bool, xp_ok: bool) -> dict:
    """READING 12. q: {'Q1','Q2','Q3': yes|no|unanswered}; xu_ok: run 1 exported by K3; xp_ok: X_P exists."""
    q1, q2, q3 = q["Q1"], q["Q2"], q["Q3"]
    if q1 == "no":
        return {"variant": None, "why": "Q1 = no in writing: the base is not allowed: no MoE (GPUs 3-6 released at "
                                        "once)"}
    if q3 == "no":
        return {"variant": None, "why": "Q3 = no in writing: P is the total: X_U is out (addendum 4) and X_P cannot be "
                                        "designated (U2: X_P needs Q3 = active): no MoE, so no Track-3 dev look is "
                                        "spent"}
    xu_out = q2 == "no"
    if q1 == "yes" and q2 == "yes" and xu_ok:
        return {"variant": "XU", "basis": "active", "why": "Q1 and Q2 yes in writing: X = X_U",
                "designation": designation("XU", q)}
    if xp_ok:
        return {"variant": "XP", "basis": "active",
                "why": "X = X_P (built, MS1 passed by K1, heal seed 42 running by K2, a heal exported by K3)",
                "designation": designation("XP", q)}
    if xu_ok and not xu_out:
        return {"variant": "XU", "basis": "active", "why": "no X_P: X = X_U as a standby",
                "designation": designation("XU", q)}
    why = "X_U is out (Q2 = no: the 12B cap applies)" if xu_out else "run 1 is not exported by K3"
    return {"variant": None, "why": f"no variant: X_P does not exist and {why}"}


def designation(variant: str, q: dict, x8_passed: dict | None = None) -> str:
    """The shipping rule (READING 12; U2 as approved): CANDIDATE, STANDBY or OUT. X_U needs Q1 = Q2 = Q3 = yes, X_P
    Q1 = Q3 = yes (Q3 = P is the active count); a written no to a question the variant needs makes it OUT. x8_passed:
    {'active': bool, 'total': bool} after the final phase; only the active basis designates (Q3 = no is OUT)."""
    q1, q2, q3 = q["Q1"], q["Q2"], q["Q3"]
    needed = (q1, q2, q3) if variant == "XU" else (q1, q3)
    if "no" in needed:
        return "OUT"
    if x8_passed is not None and not x8_passed.get("active"):
        return "OUT"
    return "CANDIDATE" if all(a == "yes" for a in needed) else "STANDBY"


# --- records, locking, export times ----------------------------------------------------------------------------------
class GateLock:
    """One recording call at a time: waits up to 4 h for the lock."""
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
                    raise Refused("another moe_gate call held the gate lock for 4 h") from None
                time.sleep(10)

    def __exit__(self, *a):
        self.f.close()


def read_records() -> dict:
    out: dict = {"X": {}}
    for ph in ("prelook", "final"):
        f = GATE_DIR / "X" / f"{ph}.json"
        if f.is_file():
            out["X"][ph] = json.loads(f.read_text())
            out["X"][ph]["_sha256"] = sha256_file(f)
    for name, f in (("MS1", GATE_DIR / "MS1" / "ms1.json"), ("K2", GATE_DIR / "K2" / "k2.json")):
        if f.is_file():
            out[name] = json.loads(f.read_text())
    if E5_RECORD.is_file():              # only its pins (never-change check): E5's T is never used here (E2)
        out["E5"] = {"pins": json.loads(E5_RECORD.read_text()).get("pins")}
    return out


def exports_seen() -> dict:
    f = GATE_DIR / "export_times.json"
    if not f.is_file():
        return {}
    try:
        return json.loads(f.read_text())
    except ValueError:
        raise Refused(f"{f} is not readable JSON: stop and ask") from None


def record_export(run: str, t: dt.datetime, log: Path) -> dt.datetime:
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(GATE_DIR / ".export_times.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        seen = exports_seen()
        if run not in seen:
            seen[run] = {"time": iso(t), "log": str(log), "log_sha256": sha256_file(log), "first_seen_at": iso(now())}
            write_atomic(GATE_DIR / "export_times.json", json.dumps(seen, indent=1, sort_keys=True) + "\n")
        return parse_time(seen[run]["time"])


VERIFIED_RX = re.compile(r"^(\S+) EXPORT-VERIFIED: ")


def export_time(run: str, soup: bool = False) -> dt.datetime | None:
    """READING 11: None until ckpt/<run>/export/config.json exists and logs/export_<run>.log holds, for a training run,
    tools/moe/export_run.sh's '<ISO time> EXPORT-VERIFIED: ' line (that time) or, for a soup, package.soup's '"ok":
    true' (the log's mtime); recorded once when first seen, then read from the record."""
    cfg, log = CKPT / run / "export" / "config.json", LOGS / f"export_{run}.log"
    if not (cfg.is_file() and log.is_file()):
        return None
    seen = exports_seen().get(run)
    if seen:
        return parse_time(seen["time"])
    text = log.read_text(errors="replace")
    if soup:
        if '"ok": true' not in text:
            return None
        return record_export(run, v.file_time(log), log)
    m = next((VERIFIED_RX.match(x) for x in text.splitlines() if VERIFIED_RX.match(x)), None)
    if m is None:
        return None
    try:
        t = parse_time(m.group(1))
    except ValueError:
        raise Refused(f"{log}: EXPORT-VERIFIED line with an unreadable time") from None
    return record_export(run, t, log)


def safetensors_sha(d: Path) -> dict[str, str]:
    return {p.name: sha256_file(p) for p in sorted(Path(d).glob("*.safetensors"))}


def soup_check(soup: str, ingredients: list[str]) -> dict:
    """package.soup's report names exactly these exports in order, with their safetensors sha256 now (V95 soup_check,
    with this gate's export times)."""
    d = CKPT / soup / "export"
    rep = load_json(d / "soup_report.json", f"soup {soup}")
    want = [str(CKPT / r / "export") for r in ingredients]
    got = [i.get("export") for i in rep.get("ingredients") or []]
    if got != want:
        raise Refused(f"soup {soup}: made from {got}, the gate's ingredients are {want}")
    if not rep.get("verify_ok") or export_time(soup, soup=True) is None:
        raise Refused(f"soup {soup}: not verified ok (soup_report verify_ok, logs/export_{soup}.log)")
    for i, r in zip(rep["ingredients"], ingredients):
        if safetensors_sha(CKPT / r / "export") != i.get("safetensors_sha256"):
            raise Refused(f"soup {soup}: ingredient {r}'s safetensors changed since the soup was made")
    if safetensors_sha(d) != rep.get("soup_safetensors_sha256"):
        raise Refused(f"soup {soup}: its safetensors are not the files the soup tool wrote")
    return {"soup": soup, "ingredients": ingredients, "report_sha256": sha256_file(d / "soup_report.json")}


# --- safetensors headers: the parameter census ----------------------------------------------------------------------
def st_header(p: Path) -> tuple[dict, int]:
    with open(p, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise Refused(f"{p}: not a safetensors file")
        n = struct.unpack("<Q", raw)[0]
        if not 0 < n < 200_000_000:
            raise Refused(f"{p}: header length {n}")
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h, 8 + n


def tensors(model_dir: Path) -> dict[str, dict]:
    """name -> {file, dtype, shape, start, end} over every *.safetensors of a folder (a name in two files refuses)."""
    out: dict[str, dict] = {}
    files = sorted(Path(model_dir).glob("*.safetensors"))
    if not files:
        raise Refused(f"{model_dir}: no *.safetensors")
    for f in files:
        h, base = st_header(f)
        for name, t in h.items():
            if name in out:
                raise Refused(f"{model_dir}: tensor {name} in two files")
            s, e = t["data_offsets"]
            out[name] = {"file": f, "dtype": t["dtype"], "shape": [int(x) for x in t["shape"]], "start": base + s,
                         "end": base + e}
    return out


def numel(shape) -> int:
    n = 1
    for x in shape:
        n *= int(x)
    return n


def census(model_dir: Path) -> dict:
    """Total (MTP excluded) and active parameters from the headers and config.json: active = total - routed x (E - k)
    / E, routed = the routed-expert tensors outside mtp.* in either layout; per layer the experts must number E."""
    T = tensors(model_dir)
    cfg = load_json(Path(model_dir) / "config.json", f"config of {model_dir}")
    tc = cfg.get("text_config") or cfg
    try:
        E, k = int(tc["num_experts"]), int(tc["num_experts_per_tok"])
    except (KeyError, TypeError, ValueError):
        raise Refused(f"{model_dir}/config.json: no num_experts / num_experts_per_tok") from None
    routed, layers = 0, {}
    for n, t in T.items():
        m = FUSED_RX.match(n) or PER_EXPERT_RX.match(n)
        if not m:
            continue
        routed += numel(t["shape"])
        L = layers.setdefault(m.group(1), {"fused": [], "ids": set(), "n": 0})
        L["n"] += 1
        if m.re is FUSED_RX:
            L["fused"].append(t["shape"][0])
        else:
            L["ids"].add(int(m.group(2)))
    if E <= 0 or not 0 < k <= E or routed % E:
        raise Refused(f"{model_dir}: E {E}, k {k}, routed {routed}: the active count is not defined")
    layouts, bad = {}, []
    for name, L in sorted(layers.items()):
        lay = "mixed" if L["fused"] and L["ids"] else "fused" if L["fused"] else "per_expert"
        layouts[lay] = layouts.get(lay, 0) + 1
        ok = (lay == "fused" and L["n"] == 2 and set(L["fused"]) == {E}) or \
            (lay == "per_expert" and L["ids"] == set(range(E)) and L["n"] == 3 * E)
        if not ok:
            bad.append(name)
    other = sorted(n for n in T if ".mlp.experts." in n and not n.startswith("mtp.")
                   and not (FUSED_RX.match(n) or PER_EXPERT_RX.match(n)))
    total = sum(numel(t["shape"]) for n, t in T.items() if not n.startswith("mtp."))
    routers = {n: T[n]["shape"] for n in T if ROUTER_RX.match(n)}
    return {"dir": str(model_dir), "total": total, "active": total - routed * (E - k) // E, "routed": routed,
            "num_experts": E, "top_k": k, "mtp_tensors": sum(n.startswith("mtp.") for n in T),
            "routed_layers": len(layers), "expert_layouts": layouts, "layers_not_E": bad[:5],
            "other_expert_tensors": other[:5], "routers": len(routers),
            "router_shapes": sorted({tuple(x) for x in routers.values()}),
            "vocab_rows": {n: T[n]["shape"][0] for n in VOCAB_TENSORS if n in T}}


def same_weights(pkg: Path, exp: Path, skip: tuple[str, ...] = VOCAB_TENSORS, chunk: int = 1 << 26) -> dict:
    """Every tensor of the export except `skip` is in the package with the same dtype, shape and bytes, and the package
    has no other tensor than those and `skip`."""
    A, B = tensors(pkg), tensors(exp)
    extra = sorted(set(A) - set(B) - set(skip))
    missing = sorted(set(B) - set(A) - set(skip))
    if extra or missing:
        return {"ok": False, "why": f"tensor names differ (package only {extra[:3]}, export only {missing[:3]})"}
    n = 0
    for name in sorted(set(B) - set(skip)):
        a, b = A[name], B[name]
        if (a["dtype"], a["shape"]) != (b["dtype"], b["shape"]) or a["end"] - a["start"] != b["end"] - b["start"]:
            return {"ok": False, "why": f"{name}: {a['dtype']} {a['shape']} in the package, {b['dtype']} {b['shape']}"}
        with open(a["file"], "rb") as fa, open(b["file"], "rb") as fb:
            fa.seek(a["start"])
            fb.seek(b["start"])
            left = a["end"] - a["start"]
            while left:
                k = min(chunk, left)
                if fa.read(k) != fb.read(k):
                    return {"ok": False, "why": f"{name}: bytes differ"}
                left -= k
        n += 1
    return {"ok": True, "tensors_compared": n, "skipped": list(skip)}


# --- training provenance (READING 14) ---------------------------------------------------------------------------------
RUN_SH = re.compile(r"^run sh: `(.*)`\s*$")
STEPS_DONE = re.compile(r"\{'train_runtime'[^}]*'global_step/max_steps': '(\d+)/(\d+)'")


def run_sh_args(run: str) -> tuple[dict, int]:
    """The '--key value' pairs (and --nproc_per_node) of every 'run sh:' line of logs/sft_<run>.log; all lines must
    agree except --resume_from_checkpoint / --master_port. (args of the first line, number of lines)."""
    log = LOGS / f"sft_{run}.log"
    if not log.is_file():
        raise Refused(f"{run}: no training log {log}")
    lines = []
    with open(log, errors="replace") as f:
        for line in f:
            m = RUN_SH.match(line.rstrip("\n").split("\r")[0])
            if m:
                lines.append(m.group(1))
    if not lines:
        raise Refused(f"{log}: no 'run sh:' line")
    parsed = []
    for cmd in lines:
        tok = cmd.split()
        args = {}
        for i, t in enumerate(tok):
            if t.startswith("--") and i + 1 < len(tok) and not tok[i + 1].startswith("--"):
                if t in args and args[t] != tok[i + 1]:
                    raise Refused(f"{log}: {t} given twice")
                args[t] = tok[i + 1]
        parsed.append(args)
    base = {k: x for k, x in parsed[0].items() if k not in ("--resume_from_checkpoint", "--master_port")}
    for other in parsed[1:]:
        o = {k: x for k, x in other.items() if k not in ("--resume_from_checkpoint", "--master_port")}
        if o != base:
            raise Refused(f"{log}: its 'run sh:' lines disagree on {sorted(set(o.items()) ^ set(base.items()))[:4]}")
    return parsed[0], len(lines)


def training_complete(run: str) -> tuple[int, int]:
    log = LOGS / f"sft_{run}.log"
    last = None
    with open(log, errors="replace") as f:
        for line in f:
            for m in STEPS_DONE.finditer(line):
                last = (int(m.group(1)), int(m.group(2)))
    if last is None or last[0] != last[1] or last[0] <= 0:
        raise Refused(f"{run}: {log} shows no complete training ('train_runtime' with global_step N/N): {last}")
    return last


def recipe_problems(run: str, args: dict, lineage: str, seed: int, pins: dict, run1_args: dict | None) -> list[str]:
    want = dict(XU_RECIPE if lineage == "XU" else XP_RECIPE)
    if lineage == "XP":
        want["--model"] = pins["XP_PRUNED_DIR"]
    want.update({"--seed": str(seed), "--data_seed": str(seed), "--output_dir": str(CKPT / run)})
    p = [f"{k} {args.get(k)!r}, the recipe says {x!r}" for k, x in want.items() if args.get(k) != x]
    if lineage == "XP":
        p += [f"{k} {args[k]!r}: a heal never passes it" for k in sorted(XP_FORBIDDEN & set(args))]
    if run1_args is not None and run != RUN1:
        drops = XP_DROPS if lineage == "XP" else set()
        for k in sorted(set(run1_args) | set(args)):
            if k in NEUTRAL_ARGS or k in want or (lineage == "XP" and k in XP_FORBIDDEN):
                continue
            if k in drops and k not in args:
                continue
            if args.get(k) != run1_args.get(k):
                p.append(f"{k} {args.get(k)!r}, run 1 has {run1_args.get(k)!r}")
    return [f"{run}: {x}" for x in p]


def provenance(run: str, lineage: str, slot: int, pins: dict) -> dict:
    """READING 14 for one training run: its 'run sh:' recipe, complete training, its chain script, v9.4's data."""
    args, n_lines = run_sh_args(run)
    run1_args = run_sh_args(RUN1)[0] if run != RUN1 else None
    probs = recipe_problems(run, args, lineage, SEED_ORDER[slot], pins, run1_args)
    if probs:
        raise Refused("training recipe: " + "; ".join(probs[:6]))
    steps = training_complete(run)
    if run == RUN1:
        if steps != (RUN1_STEPS, RUN1_STEPS):
            raise Refused(f"run 1 trained {steps}, the addendum says {RUN1_STEPS} steps")
        script, log = pin_path(pins, "RUN1_RECIPE"), Path(pins["RUN1_CHAIN_LOG"])
        if f"MOE1-TRAINED: {RUN1} steps {RUN1_STEPS}/{RUN1_STEPS}" not in log.read_text(errors="replace"):
            raise Refused(f"{log}: no 'MOE1-TRAINED: {RUN1} steps {RUN1_STEPS}/{RUN1_STEPS}' line")
    else:
        script, log = chain_files(lineage, slot)
        if not script.is_file():
            raise Refused(f"{run}: no chain script {script} (tools/moe/make_chain_moe.sh writes it)")
    txt = Path(script).read_text(errors="replace")
    if run not in txt or V94_DATA_SHA256 not in txt:
        raise Refused(f"chain script {script} does not name {run} and v9.4's data sha256")
    return {"run": run, "lineage": lineage, "seed": SEED_ORDER[slot], "run_sh_lines": n_lines, "steps": steps,
            "chain_script": str(script), "chain_script_sha256": sha256_file(Path(script)), "chain_log": str(log),
            "recipe": {k: args.get(k) for k in sorted(XU_RECIPE if lineage == "XU" else XP_RECIPE)}}


def v94_data_ok() -> dict:
    if sha256_file(V94_DATA) != V94_DATA_SHA256:
        raise Refused(f"{V94_DATA} is not v9.4's frozen data ({V94_DATA_SHA256[:12]}..)")
    return {"file": str(V94_DATA), "sha256": V94_DATA_SHA256}


# --- K2: heal seed 42 running at Mon 21 12:00 -------------------------------------------------------------------------
LAUNCH = re.compile(r"^(\S+) .*\blaunching (\S+) on GPUs\b")


def heal_attempts(pins: dict) -> list[dict]:
    """Heal seed 42's training attempts in its chain log (logs/chain_moe_heal42.log: the chain of
    tools/moe/make_chain_moe.sh and its one resume write the same log), in order. An attempt starts at a '<ISO time> ...
    launching <run> on GPUs' line and ends at the first '<ISO time> heal42: train/sft.sh exit <rc>' line after it, or
    at a '<ISO time> CHAIN-MOE-heal42-FAILED' line if that comes first (the driver stopped by a signal). Its outcome:
    'trained' (the chain's 'heal42: trained:' line after the end), 'failed' (a 'FAIL: heal42:' or
    'CHAIN-MOE-heal42-FAILED' line after the end, or the end itself such a line) or None (not logged yet).
    Refused: a line with an unreadable time, or a launch while the previous attempt has no end line (stop and ask)."""
    run, tag = names(pins, "XP_HEAL_RUNS")[0], chain_tag("XP", 0)
    log = chain_files("XP", 0)[1]
    if not log.is_file():
        return []
    q = re.escape(tag)
    exit_rx = re.compile(rf"^(\S+) {q}: train/sft\.sh exit -?\d+\b")
    failed_rx = re.compile(rf"^(\S+) CHAIN-MOE-{q}-FAILED\b")
    fail_rx = re.compile(rf"^(\S+) FAIL: {q}: ")
    trained_rx = re.compile(rf"^(\S+) {q}: trained: ")
    out: list[dict] = []

    def at(m: re.Match, line: str) -> dt.datetime:
        try:
            return parse_time(m.group(1))
        except ValueError:
            raise Refused(f"{log}: a line with an unreadable time: {line.strip()[:120]}") from None
    with open(log, errors="replace") as f:
        for line in f:
            m = LAUNCH.match(line)
            if m and m.group(2) == run:
                if out and out[-1]["ended_at"] is None:
                    raise Refused(f"{log}: {run} launched again at {m.group(1)} while its attempt launched at "
                                  f"{iso(out[-1]['launched_at'])} has no end line: stop and ask")
                out.append({"launched_at": at(m, line), "line": line.strip()[:200], "ended_at": None,
                            "end_line": None, "outcome": None})
            elif out and out[-1]["ended_at"] is None:
                m = exit_rx.match(line) or failed_rx.match(line)
                if m:
                    out[-1].update(ended_at=at(m, line), end_line=line.strip()[:200],
                                   outcome="failed" if failed_rx.match(line) else None)
            elif out and out[-1]["outcome"] is None:
                if trained_rx.match(line):
                    out[-1]["outcome"] = "trained"
                elif fail_rx.match(line) or failed_rx.match(line):
                    out[-1]["outcome"] = "failed"
    return out


def k2_status(pins: dict, recs: dict, t: dt.datetime) -> dict:
    """READING 11 K2, 'heal seed 42 running' at Mon 21 12:00: {'met': True|False|None}. Met only if an attempt of heal
    seed 42 (its first launch or its one resume: heal_attempts) launched at or before K2 and had not ended in failure at
    K2: no end line at or before K2 (it was running at K2), or an end by K2 followed by the chain's 'trained' line. An
    attempt that failed before K2 never counts, whatever launched after K2. None: not decided yet (before K2 while an
    attempt runs or none has launched; an ended attempt's outcome not logged yet). Recorded once, when decided."""
    if recs.get("K2"):
        return recs["K2"]
    if pins.get("XP_KEEP_SET") == "none":
        return {"met": False, "why": "XP_KEEP_SET=none: no heal"}
    run, k2 = names(pins, "XP_HEAL_RUNS")[0], CUTOFFS["K2"]
    atts = [a for a in heal_attempts(pins) if a["launched_at"] <= k2]
    if atts and not (LOGS / f"sft_{run}.log").is_file():
        if t <= k2:
            return {"met": None, "why": f"{run} launched, its training log not yet written"}
        raise Refused(f"{run}: launched at {iso(atts[0]['launched_at'])} but no training log "
                      f"{LOGS / f'sft_{run}.log'}: stop and ask")
    seen = [{k: a[k] for k in ("launched_at", "ended_at", "outcome")} for a in atts]
    ran = [a for a in atts if a["ended_at"] is None or a["ended_at"] > k2]           # no end at or before K2
    trained = [a for a in atts if a["ended_at"] is not None and a["ended_at"] <= k2 and a["outcome"] == "trained"]
    if trained or (ran and t >= k2):
        a = (trained or ran)[0]
        end = f"ended {iso(a['ended_at'])}" if a["ended_at"] else "no end line yet"
        how = f"{'trained by' if trained else 'running at'} K2 (launched {iso(a['launched_at'])}, {end})"
        rec = {"met": True, "run": run, "launched_at": a["launched_at"], "line": a["line"], "how": how,
               "attempts": seen, "first_seen_at": t, "pins": pins}
        write_atomic(GATE_DIR / "K2" / "k2.json", json.dumps(to_json(rec), indent=1) + "\n")
        return json.loads(json.dumps(to_json(rec)))
    if ran:
        return {"met": None, "why": f"{run} runs (launched {iso(ran[0]['launched_at'])}); K2 {iso(k2)} is decided "
                                    "when it comes"}
    unknown = [a for a in atts if a["outcome"] is None]
    if unknown:
        return {"met": None, "why": f"{run}: the attempt launched {iso(unknown[0]['launched_at'])} ended "
                                    f"{iso(unknown[0]['ended_at'])}; its outcome is not logged yet"}
    if t <= k2:
        return {"met": None, "why": f"{run} {'not launched yet' if not atts else 'not running (failed)'}; K2 is "
                                    f"{iso(k2)}"}
    rec = {"met": False, "run": run, "why": f"{run} was not running at {iso(k2)} ({len(atts)} attempt(s) launched by "
           "then, each ended in failure before it): X_P is dropped", "attempts": seen, "first_seen_at": t, "pins": pins}
    write_atomic(GATE_DIR / "K2" / "k2.json", json.dumps(to_json(rec), indent=1) + "\n")
    return json.loads(json.dumps(to_json(rec)))


# --- R (the V95 gate's records, read-only) -------------------------------------------------------------------------------
def v95_records() -> dict:
    return v.read_records() if v.GATE_DIR.exists() else {}


def r_status(v95recs: dict) -> dict:
    """R = the Track-3 package adopted under plan section 5: C1, else F1, else rc5 (READING 11); NotYet until decided."""
    c1, f1 = v.outcome(v95recs.get("C1")), v.outcome(v95recs.get("F1"))
    if c1 == "ADOPTED":
        return {"R": v.C1_SOUP, "by": "C1", "outcomes": {"C1": c1}, "decided_at": v.record_time(v95recs["C1"], "C1")}
    if c1 not in ("NOT_ADOPTED", "ABANDONED"):
        raise NotYet(f"R is not decided: C1 {c1 or 'no record'} (X is never decided before R)")
    if f1 == "ADOPTED":
        return {"R": v.F1_SOUP, "by": "F1", "outcomes": {"C1": c1, "F1": f1},
                "decided_at": v.record_time(v95recs["F1"], "F1")}
    if f1 in ("NOT_ADOPTED", "ABANDONED"):
        return {"R": v.RC5_T3, "by": "rc5", "outcomes": {"C1": c1, "F1": f1},
                "decided_at": v.record_time(v95recs["F1"], "F1")}
    raise NotYet(f"R is not decided: C1 {c1}, F1 {f1 or 'no record'} (X is never decided before R)")


def k4_latest(r_at: dt.datetime) -> dt.datetime:
    return min(max(CUTOFFS["K4_FLOOR"], r_at + K4_AFTER_R), CUTOFFS["K4_CAP"])


# --- what exists (never scores) ---------------------------------------------------------------------------------------
def lineage_exports(pins: dict, lineage: str) -> dict:
    runs = [RUN1, *names(pins, "XU_SEED_RUNS")] if lineage == "XU" else names(pins, "XP_HEAL_RUNS")
    times = {r: export_time(r) for r in runs}
    return {"runs": runs, "times": times,
            "by_k3": [r for r in runs if times[r] is not None and times[r] <= CUTOFFS["K3"]],
            "after_k3": [r for r in runs if times[r] is not None and times[r] > CUTOFFS["K3"]]}


def xp_state(pins: dict, recs: dict, t: dt.datetime) -> dict:
    """X_P exists: keep-set pinned, MS1 PASSED by K1, K2 met, at least one heal exported by K3."""
    if pins.get("XP_KEEP_SET") == "none":
        return {"exists": False, "why": "XP_KEEP_SET=none: X_P is not built"}
    ms1 = recs.get("MS1")
    if not ms1:
        if t <= CUTOFFS["K1"]:
            return {"exists": None, "why": "MS1 not recorded yet"}
        if pins.get("XP_MS1_EVIDENCE") in (None, TO_FILL):
            return {"exists": False, "why": f"no MS1 report pinned (XP_MS1_EVIDENCE) after K1 {iso(CUTOFFS['K1'])}: X_P "
                                            "is dropped"}
        raise Refused("XP_MS1_EVIDENCE is pinned but MS1 is not recorded: run `moe_gate.py ms1` (it judges the report "
                      "by its time) or set XP_KEEP_SET=none; stop and ask")
    if ms1.get("status") != "PASSED":
        return {"exists": False, "why": f"MS1 {ms1.get('status')}: X_P is dropped"}
    k2 = k2_status(pins, recs, t)
    k2s = {k: k2.get(k) for k in ("met", "launched_at", "run", "why")}
    if k2.get("met") is not True:
        return {"exists": None if k2.get("met") is None else False, "why": f"K2: {k2.get('why')}", "k2": k2s}
    ex = lineage_exports(pins, "XP")
    if not ex["by_k3"]:
        return {"exists": None if t <= CUTOFFS["K3"] else False, "why": "no heal exported by K3", "exports": ex,
                "k2": k2s}
    return {"exists": True, "ingredients": ex["by_k3"], "exports": ex, "k2": k2s,
            "ms1": {k: ms1.get(k) for k in ("status", "written_at", "keep_set_sha256", "census")}}


def candidate_run(pins: dict, variant: str, ingredients: list[str]) -> str:
    if len(ingredients) == 1:
        return ingredients[0]
    return pins["XU_SOUP"] if variant == "XU" else pins["XP_SOUP"]


def plan_x(pins: dict, recs: dict, v95recs: dict, t: dt.datetime, decide: bool = False) -> dict:
    """Both variants (what exists), R's status, the variant chosen by the written answers now (READING 11-12).
    status NOT_YET before R is decided or before K3 (decide=True: NotYet raised instead)."""
    out: dict = {"now": t, "k3": CUTOFFS["K3"], "ingredients_final": t >= CUTOFFS["K3"]}
    xu = lineage_exports(pins, "XU")
    out["XU"] = {"exists": RUN1 in xu["by_k3"], "ingredients": xu["by_k3"], "exported_after_k3": xu["after_k3"],
                 "candidate": candidate_run(pins, "XU", xu["by_k3"]) if xu["by_k3"] and RUN1 in xu["by_k3"] else None}
    xp = xp_state(pins, recs, t)
    out["XP"] = {"exists": xp["exists"], "why": xp.get("why"), "ingredients": xp.get("ingredients", []),
                 "candidate": candidate_run(pins, "XP", xp["ingredients"]) if xp["exists"] else None,
                 "k2": xp.get("k2"), "ms1": xp.get("ms1")}
    try:
        R = r_status(v95recs)
    except NotYet as e:
        if decide:
            raise
        out.update(status="NOT_YET", why=str(e))
        return out
    k4 = k4_latest(R["decided_at"])
    out.update(R=R["R"], R_by=R["by"], R_outcomes=R["outcomes"], R_decided_at=R["decided_at"], k4_latest=k4)
    if t < CUTOFFS["K3"]:
        why = f"X is decided at or after K3 {iso(CUTOFFS['K3'])} (the ingredients are final then)"
        if decide:
            raise NotYet(why)
        out.update(status="NOT_YET", why=why)
        return out
    if t > k4:
        out.update(status="ABANDONED", why=f"after K4's latest {iso(k4)} (the later of {iso(CUTOFFS['K4_FLOOR'])} and "
                   f"R's decision + 6 h, at most {iso(CUTOFFS['K4_CAP'])})")
        return out
    rs = rule_status()
    out["rule_status"] = {"answers": rs["answers"], "commit": rs["commit"], "blob": rs["blob"]}
    ch = choose_variant(rs["answers"], bool(out["XU"]["exists"]), xp["exists"] is True)
    out["choice"] = ch
    if ch["variant"] is None:
        out.update(status="NO_MOE", why=ch["why"])
        return out
    var = ch["variant"]
    out.update(status="GO", variant=var, candidate=out[var]["candidate"], ingredients=out[var]["ingredients"],
               basis=ch["basis"], designation=ch["designation"], why=ch["why"])
    return out


# --- the sides of a decision --------------------------------------------------------------------------------------------
def moe_pairs() -> list[tuple[Path, Path]]:
    out = []
    for d in sorted(JUDGE_DIR.glob("S_*")):
        if d.is_dir() and (d / "pending.jsonl").is_file() and (d / "verdicts.jsonl").is_file():
            out.append((d / "pending.jsonl", d / "verdicts.jsonl"))
    return out


def all_pairs() -> list[tuple[Path, Path]]:
    return v.global_pairs() + moe_pairs()


def moe_runs(pins: dict) -> set[str]:
    return {RUN1, *names(pins, "XU_SEED_RUNS"), pins.get("XU_SOUP"), *names(pins, "XP_HEAL_RUNS"), pins.get("XP_SOUP")}


class Sides:
    """Memoized per-run sides: MoE runs from eval_moe; rc5 from its pinned records; C1 / F1 from eval_v95."""

    def __init__(self, pins: dict):
        self.pins = pins
        self.moe = moe_runs(pins)
        self.G = v.Cache(all_pairs())
        self.Rp = v.Cache(v.proxy_pairs_v94())
        self.m: dict = {}

    def root(self, run: str) -> Path:
        return MOE if run in self.moe else v.V95

    def msv(self, run: str) -> dict:
        k = ("msv", run)
        if k not in self.m:
            self.m[k] = v.msv_side_report(run) if run in v.REPORT_RUNS else \
                v.side_from_preds(self.root(run), run, "msv_id", self.G)
        return self.m[k]

    def proxy(self, run: str) -> dict:
        k = ("proxy", run)
        if k not in self.m:
            self.m[k] = v.side_from_preds(v.EVAL, run, "unseen_v92", self.Rp) if run in v.REPORT_RUNS else \
                v.side_from_preds(self.root(run), run, "unseen_v92", self.G)
        return self.m[k]

    def new(self, run: str) -> dict:
        k = ("new", run)
        if k not in self.m:
            s5 = v.side_from_preds(self.root(run), run, "new_v9_ext5", self.G)
            s6 = v.side_from_preds(self.root(run), run, "new_v9_ext6", self.G)
            p1 = {("new_v9_ext5", *i): x for i, x in s5["p1"].items()}
            p1.update({("new_v9_ext6", *i): x for i, x in s6["p1"].items()})
            self.m[k] = {"run": run, "p1": p1, "sides": [s5, s6]}
        return self.m[k]

    def m1(self, run: str) -> dict:
        k = ("m1", run)
        if k not in self.m:
            root = self.root(run)
            if run not in self.moe and not (v.V95 / run / f"official_{self.pins['M1_SET']}" / "preds.jsonl").is_file():
                root = MOE                     # R without an eval_v95 M1 record (F1): its MoE-root predictions
            s = v.m1_side(root, run, self.pins)
            s["root"] = str(root)
            self.m[k] = s
        return self.m[k]


def r_inputs_check(R: str, v95recs: dict, sides: list[dict]) -> dict:
    """C1 / F1: their eval_v95 prediction files have the sha256 their V95 prelook record lists (READING 15)."""
    cand = next((c for c in ("C1", "F1") if v.SOUP_OF[c] == R), None)
    if cand is None:
        return {"R": R, "checked": "rc5: the pinned V95 files"}
    inputs = ((v95recs.get(cand) or {}).get("prelook") or {}).get("inputs") or {}
    checked = 0
    for s in sides:
        rec = inputs.get(f"{s['run']} {s['set']}")
        for f, sha in (s.get("files") or {}).items():
            if rec and f in rec:
                if rec[f] != sha:
                    raise Refused(f"R {R}: {f} changed since {cand}'s V95 decision")
                checked += 1
    return {"R": R, "from": f"{cand}'s V95 prelook record", "files_checked": checked}


def m1_valid(pins: dict, v95recs: dict) -> dict:
    rec = v95recs.get("M1")
    if not rec:
        raise Refused("no V95 M1 validity record (eval_v95/gate/M1/validity.json): X4 needs it; stop and ask")
    if rec.get("m1_set") != pins["M1_SET"]:
        raise Refused(f"the V95 M1 validity record is for {rec.get('m1_set')}, the pins name {pins['M1_SET']}")
    return {"valid": bool(rec.get("valid")), "record_written_at": rec.get("written_at"), "m1_set": rec.get("m1_set")}


# --- the bars (pure functions of per-item vectors and records) ----------------------------------------------------------
def x1(Xm: dict, Rm: dict, rc5m: dict | None, keep: dict) -> dict:
    out = {"vs_R": v.b1(Xm, Rm, keep)}
    if rc5m is not None:
        out["vs_rc5"] = v.b1(Xm, rc5m, keep)
    out["bar"] = "MSV-ID Pass 1 and Pass 2 each >= R - 1.0 (paired) and >= rc5 - 1.0"
    out["passed"] = all(c["passed"] for k, c in out.items() if k.startswith("vs_"))
    return out


def x2(Xn: dict, Rn: dict, rc5n: dict | None) -> dict:
    out = {"vs_R": v.b2(Xn, Rn)}
    if rc5n is not None:
        out["vs_rc5"] = v.b2(Xn, rc5n)
    out["bar"] = "MSV-new Pass 1 >= R - 2.0 and >= rc5 - 2.0"
    out["passed"] = all(c["passed"] for k, c in out.items() if k.startswith("vs_"))
    return out


def x3(Xp: dict, Rp: dict, keys: list) -> dict:
    c = v.diff_cell(Xp, [Rp], keys, random.Random(SEEDS["x3"]), "Random(2) (as B3)")
    return {"cell": c, "bar": "proxy (1,930 rows) X - R >= +2.0 T with the paired item CI lower bound > 0",
            "passed": c["diff"] >= X3_GAIN and c["ci95"][0] > 0}


def x4(Xc: dict, refs: dict, r_name: str, valid: bool) -> dict:
    """refs: {'R': R's per-item M1 vector, 'rc5': rc5's}; R = C1: X - rc5 gates, X - C1 is reported (U4 item 8)."""
    gate_ref = "rc5" if r_name == v.C1_SOUP else "R"
    out: dict = {"m1_valid": valid, "gates": bool(valid), "against": gate_ref}
    for name in ("R", "rc5"):
        if name in refs and refs[name] is not None and not (name == "rc5" and r_name == v.RC5_T3):
            v.same_keys(Xc, refs[name], f"M1 X / {name}")
            out[f"vs_{name}"] = v.diff_cell(Xc, [refs[name]], sorted(Xc), random.Random(SEEDS["x4"]),
                                            "Random(4) (as B7)")
    if r_name == v.RC5_T3:
        out["vs_rc5"] = out["vs_R"]
    ok = out[f"vs_{gate_ref}"]["diff"] >= BAR_X4
    out["passed_if_gating"] = ok
    out["passed"] = ok if valid else True
    out["bar"] = ("M1 (if valid): X >= rc5 - 3.0 points, X - C1 reported (R = C1, U4 item 8)" if r_name == v.C1_SOUP
                  else "M1 (if valid): X >= R - 3.0 points")
    return out


def x5(Xm: dict, sides: list[dict], m1_sides: tuple = ()) -> dict:
    r = v.b5(Xm, sides, m1_sides)
    r["bar"] = ("MSV-ID Pass-1 parse >= 0.997 and Pass-2 parse = 1.000; zero truncated replies (also X's M1 "
                "predictions); zero grader-directed strings in MSV-ID, MSV-new and proxy")
    return r


def x6(Xp: dict, runs_p: list[dict], keys: list, Xm: dict, runs_m: list[dict], keep: dict, names_: list[str]) -> dict:
    cm = v.diff_cell(Xp, runs_p, keys, random.Random(SEEDS["x6"]), "Random(0) (as B4's mean clause)")
    mean_ok = cm["diff"] >= 0 and cm["ci95"][0] >= BAR_X6
    mv = v.msv_vs(Xm, runs_m, keep)
    msv_ok = mv["pass1"]["diff"] >= BAR_X6 and mv["pass2"]["diff"] >= BAR_X6
    return {"runs": names_, "soup_minus_mean": cm, "mean_clause": mean_ok, "msv_id_vs_runs_mean": mv,
            "msv_clause": msv_ok, "passed": mean_ok and msv_ok,
            "bar": "proxy X >= runs' mean (point >= 0, CI lower >= -1.0); MSV-ID Pass 1 and Pass 2 >= runs' mean - 1.0"}


KERNEL_RX = re.compile(r"Using ([A-Za-z0-9_ ]+?) Unquantized MoE backend")   # e.g. TRITON, FlashInfer TRTLLM


def dry_run_check(d: Path, util: str) -> dict:
    """One X7 dry run (READING 8): {'passed', 'problems' (the bar failed), 'defects' (not run as pre-registered: the
    caller refuses)}. A FAILED marker that score_moe.sh wrote after two failed attempts (the engine did not load or
    answer at this utilization) fails the bar; no record and no marker refuses."""
    f, failed = d / "dry_run.json", d / "FAILED"
    if not f.is_file():
        if failed.is_file():
            return {"util": util, "file": str(failed), "sha256": sha256_file(failed), "repo": None, "defects": [],
                    "problems": [f"the dry run at {util} failed twice ({failed.read_text(errors='replace')[:300]!r})"],
                    "passed": False}
        raise Refused(f"X7: no dry run at {util} ({f}; score_moe.sh dryrun writes it)")
    rec = load_json(f, f"X7 dry run at {util}")
    defects, probs = [], []
    ver = (rec.get("versions") or {}).get("vllm")
    ea = rec.get("engine_args") or {}
    res = rec.get("resources") or {}
    if ver != X7_VLLM:
        defects.append(f"vLLM {ver}, not {X7_VLLM}")
    if ea.get("tensor_parallel_size") != 1 or ea.get("trust_remote_code") is not False:
        defects.append(f"TP {ea.get('tensor_parallel_size')}, trust_remote_code {ea.get('trust_remote_code')}")
    gm = res.get("gpu_memory_utilization")
    if not isinstance(gm, (int, float)) or abs(gm - float(util)) > 1e-9 or res.get("gpu_memory_utilization_set_by") != \
            "--gpu-mem":
        defects.append(f"gpu_memory_utilization {gm} ({res.get('gpu_memory_utilization_set_by')}), not {util} by --gpu-mem")
    if "H100" not in str(rec.get("gpu") or ""):
        defects.append(f"GPU {rec.get('gpu')!r}, not an H100")
    if not isinstance(res.get("peak_gib"), (int, float)):
        defects.append("no peak memory recorded")
    kf = d / "moe_kernel.txt"
    kern = KERNEL_RX.findall(kf.read_text(errors="replace")) if kf.is_file() else []
    if not kern:
        defects.append(f"no MoE kernel recorded ({kf})")
    if not (rec.get("n_pass1") or 0) > 0 or not (rec.get("n_pass2") or 0) > 0:
        probs.append("no Pass-1 or Pass-2 request answered")
    spq = res.get("s_per_q_batched")
    if not isinstance(spq, (int, float)) or spq > X7_MAX_S_PER_Q:
        probs.append(f"seconds per question {spq} (limit {X7_MAX_S_PER_Q} s average)")
    return {"util": util, "file": str(f), "sha256": sha256_file(f), "repo": rec.get("repo"), "vllm": ver,
            "gpu": rec.get("gpu"), "s_per_q_batched": spq, "s_per_q_sequential": res.get("s_per_q_sequential"),
            "peak_gib": res.get("peak_gib"), "moe_kernel": sorted(set(kern)), "truncated": rec.get("truncated"),
            "parse": {k: (rec.get("parse") or {}).get(k) for k in ("pass1_parse_ok", "pass1_n", "pass2_parse_ok",
                                                                    "pass2_n")},
            "defects": defects, "problems": probs, "passed": not probs}


def package_check(variant: str, pkg: Path, export: Path, compare=None) -> dict:
    """X's final artifact (READING 8): P recount, the variant's counts and caps, the trim rows, the other tensors
    byte-identical to X's scored export."""
    c = census(pkg)
    ce = census(export)
    want = EXPECTED[variant]
    probs = []
    if c["mtp_tensors"]:
        probs.append(f"{c['mtp_tensors']} mtp.* tensors in the package (none allowed)")
    if (c["total"], c["active"]) != (want["total"], want["active"]):
        probs.append(f"P recount {c['total']:,} / {c['active']:,}, the addendum's {variant} is {want['total']:,} / "
                     f"{want['active']:,}")
    if (c["num_experts"], c["top_k"]) != (want["num_experts"], TOP_K) or (ce["num_experts"], ce["top_k"]) != \
            (c["num_experts"], c["top_k"]):
        probs.append(f"experts {c['num_experts']} top-{c['top_k']} (export {ce['num_experts']} top-{ce['top_k']})")
    if c["layers_not_E"] or c["other_expert_tensors"] or c["routed_layers"] != LAYERS or len(c["expert_layouts"]) != 1:
        probs.append(f"routed experts: layers not {c['num_experts']} experts {c['layers_not_E']}, other tensors "
                     f"{c['other_expert_tensors']}, {c['routed_layers']} layers, layouts {c['expert_layouts']}")
    if c["active"] > MOE_CAP_ACTIVE or (variant == "XP" and c["total"] > MOE_CAP_TOTAL):
        probs.append(f"over the MoE caps (total {c['total']:,}, active {c['active']:,})")
    if sorted(c["vocab_rows"].values()) != [VOCAB_TRIMMED, VOCAB_TRIMMED] or len(c["vocab_rows"]) != 2:
        probs.append(f"vocabulary rows {c['vocab_rows']}, not {VOCAB_TRIMMED} in embed_tokens and lm_head")
    same = (compare or same_weights)(pkg, export)
    if not same.get("ok"):
        probs.append(f"not X's export apart from the vocabulary: {same.get('why')}")
    return {"package": str(pkg), "export": str(export), "census": c, "export_census": {k: ce[k] for k in (
            "total", "active", "num_experts", "top_k", "vocab_rows")}, "same_weights": same, "problems": probs,
            "passed": not probs}


def x7(variant: str, X: str, package: Path, compare=None) -> dict:
    """package: X's final artifact (the dry runs' folder; a failed dry run names none, so score_moe.sh records the
    folder in eval_moe/<X>/package.txt)."""
    runs = {u: dry_run_check(MOE / X / f"dry_run_{u}", u) for u in X7_UTILS}
    defects = [f"{u}: {x}" for u, r in runs.items() for x in r["defects"]]
    if defects:
        raise Refused("X7: the dry runs were not run as pre-registered: " + "; ".join(defects[:6]))
    repos = {r["repo"] for r in runs.values() if r["repo"] is not None}
    if repos - {str(package)}:
        raise Refused(f"X7: the dry runs name packages {sorted(repos)}, not {package}")
    probs = [f"{u}: {p}" for u, r in runs.items() for p in r["problems"]]
    pkg = Path(package)
    pc = package_check(variant, pkg, CKPT / X / "export", compare)
    if pc["problems"]:                       # a packaging defect, not a property of X: stop and ask (READING 8)
        raise Refused("X7: the final artifact is not X's pre-registered package: " + "; ".join(pc["problems"][:4]))
    return {"dry_runs": runs, "package": pc, "problems": probs, "passed": not probs,
            "bar": "vLLM 0.32.0 dry run at TP 1 on one H100 passes at gpu_memory_utilization 0.92 and 0.90; seconds "
                   "per question (<= 10 s average), peak memory and the MoE kernel recorded; P recounted on the final "
                   "artifact"}


def x8(X: dict, R: dict, P: dict, basis: str, r_is_rc5: bool) -> dict:
    """X, R: v95.dev_numbers records (base, base_nc, malformed); P: {'active', 'total'} of X's final artifact."""
    out: dict = {"basis": basis, "P_R": P_R, "m_R": mult(P_R)}
    for b in ("active", "total"):
        px = P[b]
        mx, mr = mult(px), mult(P_R)
        with localcontext() as ctx:
            ctx.prec = 60
            sx, sr = dec60(X["base"]) * mx, dec60(R["base"]) * mr
            snx, snr = dec60(X["base_nc"]) * mx, dec60(R["base_nc"]) * mr
            a_ok = s_ge(X["base"], px, R["base"], P_R)
            b_diff = snx - snr
            b_ok = b_diff + X8B_MARGIN >= 0
        out[b] = {"P_X": px, "m_X": mx, "S_X": sx, "S_R": sr,
                  "a": {"diff": sx - sr, "passed": a_ok}, "b": {"S_nc_X": snx, "S_nc_R": snr, "diff": b_diff,
                                                              "passed": b_ok}}
    bound = v.b6c_bound(R["malformed"])
    if r_is_rc5 and bound != B6C_RC5_BOUND:
        raise Refused(f"X8 (c): with rc5 as R the bound computes to {bound}, the plan states {B6C_RC5_BOUND}: stop and ask")
    c_ok = v.b6c_ok(X["malformed"], R["malformed"])
    out["c"] = {"X": X["malformed"], "R": R["malformed"], "bound": bound, "passed": c_ok}
    out["passed_by_basis"] = {b: out[b]["a"]["passed"] and out[b]["b"]["passed"] and c_ok for b in ("active", "total")}
    out["passed"] = out["passed_by_basis"][basis]
    out["bar"] = ("(a) S_X >= S_R; (b) S without counting items >= R's - 0.0157; (c) malformed Pass-1 replies <= R's + "
                  "2 sqrt(4.4 R's), minimum 5")
    return out


# --- the decision ------------------------------------------------------------------------------------------------------
def dev_look_lines() -> list[tuple[dt.datetime, str]]:
    out = []
    if not v.DEV_ACCESS_LOG.is_file():
        return out
    with open(v.DEV_ACCESS_LOG, errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 3 and parts[1] == JOB_CALLER and " cand=X " in f" {parts[2]} ":
                out.append((parse_time(parts[0]), parts[2]))
    return out


def prelook(pins: dict, recs: dict, v95recs: dict) -> tuple[dict, int]:
    t = now()
    plan = plan_x(pins, recs, v95recs, t, decide=True)
    rec: dict = {"candidate": "X", "phase": "prelook", "written_at": t, "plan": plan}
    if plan["status"] != "GO":
        rec.update(status=plan["status"], why=plan["why"])
        return rec, 10
    var, X, ings, R = plan["variant"], plan["candidate"], plan["ingredients"], plan["R"]
    pins = require_pins(var, {"X": recs.get("X") or {}, **{k: recs[k] for k in ("MS1", "K2", "E5") if recs.get(k)}},
                        job_copy=True)
    traces = v.dev_traces(X)
    if traces:
        raise Refused(f"{X}: a dev look before the bars passed? {traces[:5]}: stop and ask")
    rec.update(variant=var, X=X, R=R, rc5=v.RC5_T3)
    # provenance: the data, each ingredient's training, the soup
    rec["data"] = v94_data_ok()
    rec["training"] = [provenance(r, var, (([RUN1] + names(pins, "XU_SEED_RUNS")) if var == "XU"
                                           else names(pins, "XP_HEAL_RUNS")).index(r), pins) for r in ings]
    if var == "XP":
        rec["ms1"], rec["k2"] = plan["XP"]["ms1"], plan["XP"]["k2"]
    rec["weights"] = soup_check(X, ings) if len(ings) > 1 else {"run": X, "export_time": export_time(X)}
    vj = CKPT / X / "export_verify.json"               # tools/moe/export_run.sh's <export dir>_verify.json
    if vj.is_file() and len(ings) == 1:
        rec["weights"]["export_verify"] = {"file": str(vj), "sha256": sha256_file(vj)}
    # the rows: proxy rows unseen by v9.4 (and v9.5 when R = C1); MSV-ID ruling 3
    f = v.fixed_file_pins()
    manifests = [f["V94_FREEZE_MANIFEST"]] + ([pin_path(pins, "V95_FREEZE_MANIFEST")] if R == v.C1_SOUP else [])
    ids1, _ids2, prow = v.proxy_ids(manifests, pins)
    rec["proxy_rows"] = {"pass1": len(ids1), "per_manifest": prow}
    S = Sides(pins)
    Xm, Rm = S.msv(X), S.msv(R)
    keep = v.msv_keep(Rm)
    rec["msv_id_ruling3"] = keep["excluded"]
    pkeys = [(i, 0) for i in ids1]
    Xp, Rp, Xn, Rn = S.proxy(X), S.proxy(R), S.new(X), S.new(R)
    also = R != v.RC5_T3
    rc5m, rc5n = (S.msv(v.RC5_T3), S.new(v.RC5_T3)) if also else (None, None)
    rec["R_records"] = r_inputs_check(R, v95recs, [Rm, Rp, *Rn["sides"]])
    Xc = S.m1(X)
    refs = {"R": S.m1(R)["c"]}
    if also:
        refs["rc5"] = S.m1(v.RC5_T3)["c"]
    valid = m1_valid(pins, v95recs)
    bars: dict = {"X1": x1(Xm, Rm, rc5m, keep), "X2": x2(Xn["p1"], Rn["p1"], rc5n["p1"] if rc5n else None),
                  "X3": x3(Xp["p1"], Rp["p1"], pkeys), "X4": x4(Xc["c"], refs, R, valid["valid"])}
    bars["X4"]["validity"] = valid
    bars["X5"] = x5(Xm, [Xm, *Xn["sides"], Xp], (Xc,))
    if len(ings) > 1:
        rp, rm = [S.proxy(r) for r in ings], [S.msv(r) for r in ings]
        bars["X6"] = x6(Xp["p1"], [r["p1"] for r in rp], pkeys, Xm, rm, keep, list(ings))
    else:
        bars["X6"] = {"passed": True, "gates": False, "bar": "soup only: X is one run"}
    pf = MOE / X / "package.txt"
    if not pf.is_file():
        raise Refused(f"X7: no {pf} (score_moe.sh dryrun records X's final artifact folder there)")
    bars["X7"] = x7(var, X, Path(pf.read_text().strip()))
    judged_null = {s["run"] + " " + s["set"]: len(s.get("judged_null") or []) for s in [Xm, Xp, *Xn["sides"]]
                   if s.get("judged_null")}
    rec.update(bars=bars, judged_null_scored_0=judged_null, cache_conflicts=S.G.conflicts, verdict_files=S.G.files,
               inputs={s["run"] + " " + s["set"]: s.get("files") for s in [Xm, Rm, Xp, Rp, *Xn["sides"], *Rn["sides"]]},
               m1_files={s["run"]: {"file": s.get("file"), "sha256": s.get("sha256"), "root": s.get("root")}
                         for s in [Xc, S.m1(R)] + ([S.m1(v.RC5_T3)] if also else [])},
               m3_reported=v.m3_report(Xm, Rm, keep, Xp, Rp, pkeys, Xn, Rn),
               P={"active": bars["X7"]["package"]["census"]["active"], "total": bars["X7"]["package"]["census"]["total"]})
    failed = [k for k, b in bars.items() if not b["passed"]]
    rec["status"] = "NOT_PASSED" if failed else "LOOK_AUTHORIZED"
    rec["why"] = (f"failed before the dev look: {', '.join(failed)}" if failed else
                  f"X1-X7 passed: the one dev look of {X} is authorized (before {iso(plan['k4_latest'])})")
    return rec, (10 if failed else 0)


def final(pins: dict, recs: dict, v95recs: dict) -> tuple[dict, int]:
    pre = (recs.get("X") or {}).get("prelook")
    if not pre or pre.get("status") != "LOOK_AUTHORIZED":
        raise Refused(f"X: no authorized look (prelook {pre.get('status') if pre else 'missing'})")
    X, R, var = pre["X"], pre["R"], pre["variant"]
    t0 = now()
    k4 = parse_time(pre["plan"]["k4_latest"])
    base = {"candidate": "X", "phase": "final", "written_at": t0, "X": X, "R": R, "variant": var,
            "prelook_sha256": pre["_sha256"]}
    if t0 > k4:
        return {**base, "status": "ABANDONED", "why": f"the final phase started at {iso(t0)}, after K4's latest "
                f"{iso(k4)}: no dev look is read"}, 10
    rs = rule_status()
    q = rs["answers"]
    base["rule_status"] = {"answers": q, "commit": rs["commit"], "blob": rs["blob"]}
    if designation(var, q) == "OUT":
        return {**base, "status": "DROPPED", "why": f"a written no ({q}) drops {var} (addendum 4: 'A written \"no\" drops "
                "X'); no dev look is read"}, 10
    agg = v.DEV_SCORES / f"{X}{v.DEV_TAG}.json"
    if not agg.is_file():
        raise Refused(f"X: no dev aggregate {agg} (score_moe.sh devlook takes the look)")
    lines = dev_look_lines()
    starts = [(t, x) for t, x in lines if x.startswith("MOE-DEV-LOOK-START ")]
    ends = [(t, x) for t, x in lines if x.startswith("MOE-DEV-LOOK-END ")]
    if len(starts) != 1 or len(ends) != 1 or not starts[0][0] <= ends[0][0]:
        raise Refused(f"X: logs/dev_access.log holds {len(starts)} START and {len(ends)} END lines of its look, not one "
                      "each in order")
    if f"run={X} " not in starts[0][1] + " " or f"prelook_sha256={pre['_sha256']}" not in starts[0][1]:
        raise Refused(f"X: the look's START line does not name {X} and this prelook record")
    if f"run={X} " not in ends[0][1] + " " or " rc=0 " not in ends[0][1] + " " or \
            f"aggregate_sha256={sha256_file(agg)}" not in ends[0][1]:
        raise Refused(f"X: the look's END line does not name {X}, rc=0 and the aggregate's sha256")
    if not parse_time(pre["written_at"]) <= starts[0][0] or not starts[0][0] - dt.timedelta(seconds=60) <= \
            v.file_time(agg) <= ends[0][0] + dt.timedelta(seconds=60):
        raise Refused("X: the aggregate was not written during the logged look after the prelook")
    if starts[0][0] > k4:
        raise Refused(f"X: the look started at {iso(starts[0][0])}, after K4's latest {iso(k4)}: stop and ask")
    f = v.fixed_file_pins()
    paths = {X: agg}
    if R == v.RC5_T3:
        paths[R] = pin_path(pins, "R_T3_DEV_AGG") if FILE_PIN.fullmatch(pins.get("R_T3_DEV_AGG", "")) else \
            f["R_T3_DEV_AGG"]
    else:
        cand = next(c for c in ("C1", "F1") if v.SOUP_OF[c] == R)
        fr = (v95recs.get(cand) or {}).get("final") or {}
        p = v.DEV_SCORES / f"{R}{v.DEV_TAG}.json"
        pinned = ((fr.get("dev") or {}).get(R) or {}).get("sha256")
        if fr.get("status") != "ADOPTED" or not p.is_file() or pinned != sha256_file(p):
            raise Refused(f"R {R}: its adopted V95 decision record does not pin its dev aggregate {p}")
        paths[R] = p
    jv = v.og().FACT_JUDGE_VERSION
    dev = {r: v.og_call("dev_side", r, p, jv) for r, p in paths.items()}
    v.og_call("same_dev_basis", dev[X], dev[R])
    code = v.og_call("dev_code_check", {"X8 vs R": [X, R]}, dev)
    nums = {r: v.dev_numbers(p) for r, p in paths.items()}
    basis = "active"                  # a written Q3 = no was DROPPED above (READING 12); the total basis is reported
    bars = {"X8": x8(nums[X], nums[R], pre["P"], basis, R == v.RC5_T3)}
    ok = bars["X8"]["passed"]
    t1 = now()
    late = t1 > k4
    if late:
        bars["X8"].update(gates=False, passed_if_gating=ok)
    des = designation(var, q, bars["X8"]["passed_by_basis"]) if ok and not late else None
    rec = {**base, "written_at": t1, "dev": nums, "dev_look": {"start": starts[0], "end": ends[0], "aggregate": str(agg)},
           "dev_code": code, "bars": bars, "designation": des,
           "status": "ABANDONED" if late else "PASSED" if ok else "NOT_PASSED",
           "why": (f"final written at {iso(t1)}, after K4's latest {iso(k4)}: X8 reported only" if late else
                   f"X8 passed after X1-X7 ({basis} basis); designation {des}" if ok else
                   "failed at the dev look: X8")}
    return rec, (0 if ok and not late else 10)


# --- output ----------------------------------------------------------------------------------------------------------
def bar_line(name: str, b: dict) -> str:
    st = "PASS" if b["passed"] else "FAIL"
    if b.get("gates") is False:
        st = "REPORTED" if "passed_if_gating" not in b else \
            "REPORTED (" + ("would pass" if b["passed_if_gating"] else "would fail") + ")"
    return f"{name}: {st}"


def render(rec: dict, rules: str) -> str:
    L = [f"MOE GATE X {rec['phase']}; {iso(rec['written_at']) if isinstance(rec['written_at'], dt.datetime) else rec['written_at']}; "
         f"gate {rec['gate']['sha256'][:12]}..; pins {str(rec['gate']['pins_commit'])[:12]}; addendum {ADDENDUM_COMMIT[:7]}",
         f"STATUS: {rec['status']} ({rec['why']})"]
    if rec.get("variant"):
        L.append(f"VARIANT: {rec['variant']} = {rec.get('X')}; R: {rec.get('R')}" + (
            f"; designation {rec['designation']}" if rec.get("designation") else ""))
    pl = rec.get("plan") or {}
    if pl.get("ingredients"):
        L.append(f"INGREDIENTS: {', '.join(pl['ingredients'])} (exported by K3); K4 latest {pl.get('k4_latest')}")
    if rec.get("rule_status") or pl.get("rule_status"):
        L.append(f"WRITTEN ANSWERS: {(rec.get('rule_status') or pl.get('rule_status'))['answers']}")
    for k, b in (rec.get("bars") or {}).items():
        detail = ""
        if k in ("X1",):
            detail = "; ".join(f"{n}: Pass 1 {ci_txt(c['pass1'])}, Pass 2 {ci_txt(c['pass2'])}"
                               for n, c in b.items() if n.startswith("vs_"))
        elif k == "X2":
            detail = "; ".join(f"{n}: {ci_txt(c['cell'])}" for n, c in b.items() if n.startswith("vs_"))
        elif k == "X3":
            detail = ci_txt(b["cell"])
        elif k == "X4":
            detail = "; ".join(f"{n}: {ci_txt(c)}" for n, c in b.items() if n.startswith("vs_") and isinstance(c, dict))
        elif k == "X5":
            detail = (f"parse P1 {b['parse']['p1_ok']}/{b['parse']['n1']}, P2 {b['parse']['p2_ok']}/{b['parse']['n2']}; "
                      f"truncated {b['truncated']}; grader {b['grader_directed_outputs']} / s7 {b['grader_compliance_s7']}")
        elif k == "X6" and "soup_minus_mean" in b:
            detail = (f"soup - mean {ci_txt(b['soup_minus_mean'])}; MSV-ID P1 {ci_txt(b['msv_id_vs_runs_mean']['pass1'])}"
                      f" P2 {ci_txt(b['msv_id_vs_runs_mean']['pass2'])}")
        elif k == "X7":
            detail = "; ".join(f"{u}: {r['s_per_q_batched']} s/q, peak {r['peak_gib']} GiB, kernel {r['moe_kernel']}"
                               for u, r in b["dry_runs"].items()) + f"; P {b['package']['census']['total']:,} / " \
                f"{b['package']['census']['active']:,}" + (f"; problems {b['problems'][:3]}" if b["problems"] else "")
        elif k == "X8":
            g = b[b["basis"]]
            detail = (f"basis {b['basis']}: S_X {float(g['S_X']):.4f} vs S_R {float(g['S_R']):.4f}; (b) "
                      f"{float(g['b']['diff']):+.4f}; (c) {b['c']['X']} vs R {b['c']['R']} (bound {b['c']['bound']}); "
                      f"other basis passed: {b['passed_by_basis']}")
        L.append(f"{bar_line(k, b)} [{b.get('bar', '')}] {detail}")
    L.append(f"RULES (addenda at {ADDENDUM_COMMIT[:12]}, verbatim), then this gate's reading:")
    L.extend("  " + x for x in rules.rstrip().splitlines())
    L.extend("  " + x for x in READING.splitlines())
    return "\n".join(L) + "\n"


def record_out(phase: str, rec: dict, pins: dict, rules: str) -> None:
    rec["gate"] = gate_id(pins)
    rec["pins"] = pins
    rec["rules"] = {"addendum_commit": ADDENDUM_COMMIT, "sha256": sha256_text(rules)}
    rec["reading"] = READING
    d = GATE_DIR / "X"
    write_atomic(d / f"{phase}.json", json.dumps(to_json(rec), indent=1) + "\n")
    write_atomic(d / ("prelook.txt" if phase == "prelook" else "decision.txt"), render(rec, rules))
    print(f"MOE GATE X {phase}: STATUS {rec['status']} ({rec['why']})")
    for k, b in (rec.get("bars") or {}).items():
        print("  " + bar_line(k, b))
    print(f"  record: {d / (phase + '.json')}")


def refusal(name: str, phase: str, msg: str) -> None:
    d = GATE_DIR / name
    try:
        d.mkdir(parents=True, exist_ok=True)
        ts = now().strftime("%Y%m%dT%H%M%S")
        write_atomic(d / f"refused_{phase}_{ts}_{os.getpid()}.json",
                     json.dumps({"candidate": name, "phase": phase, "refused": msg, "at": iso(now())}, indent=1) + "\n")
    except OSError:
        pass
    print(f"MOE GATE {name} {phase}: REFUSED: {msg}", file=sys.stderr)


def pin_records(recs: dict) -> dict:
    return {k: x for k, x in recs.items() if (k == "X" and x) or k in ("MS1", "K2", "E5")}


# --- MS1 (the X_P build, by K1) ------------------------------------------------------------------------------------------
# tools/moe/prune_experts.py ms1 --part report writes ms1_report.json: {"checks": {name: bool}, "ok": bool, "kernel",
# "smoke", "vllm", "created"}. MS1's six checks map to these required keys (static = census, config, bytes and the
# real-layer slice equivalence; vllm_load_and_replies_parse = vLLM 0.32.0 at TP 1, trust_remote_code false, greedy
# replies on the 20 MS1 rows parse).
MS1_REQUIRED = ("static", "transformers_load", "vllm_load_and_replies_parse", "moe_kernel_logged",
                "swift_smoke_finite_loss")


MS1_TRANSFORMERS = "5.16.1"            # MS1: 'transformers 5.16.1 loads ...' (envs/train)
MS1_VLLM = X7_VLLM                     # MS1: 'vLLM 0.32.0 loads at TP 1 with trust_remote_code false' (the runner's)


def ms1_report_problems(rep: dict) -> tuple[list[str], list[str]]:
    """(failures, malformed): a check recorded false fails MS1 (X_P dropped); a missing check, an unreadable report or a
    check not run as pre-registered (another transformers or vLLM version, TP other than 1, trust_remote_code not false:
    the parts' recorded values) refuses (nothing recorded; rerun the part in the pinned environment)."""
    fail, bad = [], []
    checks = rep.get("checks")
    if not isinstance(checks, dict) or not isinstance(rep.get("ok"), bool):
        return fail, ["no 'checks' object or no boolean 'ok' (tools/moe/prune_experts.py ms1 --part report)"]
    for k in MS1_REQUIRED:
        if not isinstance(checks.get(k), bool):
            bad.append(f"check {k} missing")
    hf, vl0 = rep.get("hf") or {}, rep.get("vllm") or {}
    if hf.get("transformers") != MS1_TRANSFORMERS:
        bad.append(f"the transformers part ran transformers {hf.get('transformers')!r}, not {MS1_TRANSFORMERS} "
                   "(or the report does not record it)")
    if vl0.get("vllm") != MS1_VLLM:
        bad.append(f"the vLLM part ran vLLM {vl0.get('vllm')!r}, not {MS1_VLLM} (or the report does not record it)")
    if vl0.get("tensor_parallel_size") != 1 or vl0.get("trust_remote_code") is not False:
        bad.append(f"the vLLM part ran at TP {vl0.get('tensor_parallel_size')!r} with trust_remote_code "
                   f"{vl0.get('trust_remote_code')!r}, not TP 1 with false")
    fail += [f"check {k} false" for k, x in sorted(checks.items()) if x is not True]
    if not rep["ok"]:
        fail.append("ok false")
    vl = rep.get("vllm") or {}
    if (vl.get("n"), vl.get("parsed")) != (20, 20):
        fail.append(f"greedy replies parsed {vl.get('parsed')} of {vl.get('n')} (20 of 20 MS1 rows)")
    if not str((rep.get("kernel") or {}).get("backend") or "").strip():
        fail.append("no MoE kernel named")
    sm = rep.get("smoke") or {}
    if not (sm.get("ok") is True and sm.get("finite") is True and sm.get("finished") is True and
            list(sm.get("last_step") or []) == [20, 20]):
        fail.append(f"ms-swift smoke: ok {sm.get('ok')}, finite {sm.get('finite')}, last step {sm.get('last_step')} "
                    "(20 steps with finite loss)")
    return fail, bad


def keep_set_problems(doc) -> list[str]:
    keep = doc.get("keep") if isinstance(doc, dict) else doc
    if not (isinstance(keep, list) and len(keep) == LAYERS and all(
            isinstance(x, list) and len(x) == XP_EXPERTS and all(isinstance(i, int) for i in x) and
            all(b > a for a, b in zip(x, x[1:])) and x[0] >= 0 and x[-1] < BASE_EXPERTS for x in keep)):
        return [f"keep-set: not {LAYERS} strictly increasing lists of {XP_EXPERTS} expert ids in [0, {BASE_EXPERTS})"]
    return []


def ms1_census_problems(c: dict) -> list[str]:
    p = []
    if (c["total"], c["active"]) != (XP_UNTRIMMED["total"], XP_UNTRIMMED["active"]):
        p.append(f"census {c['total']:,} / {c['active']:,}, not {XP_UNTRIMMED['total']:,} / {XP_UNTRIMMED['active']:,}")
    if (c["num_experts"], c["top_k"]) != (XP_EXPERTS, TOP_K):
        p.append(f"config num_experts {c['num_experts']}, top-{c['top_k']}")
    if c["mtp_tensors"]:
        p.append(f"{c['mtp_tensors']} mtp.* tensors")
    if c["layers_not_E"] or c["other_expert_tensors"] or c["routed_layers"] != LAYERS or len(c["expert_layouts"]) != 1:
        p.append(f"routed experts not {XP_EXPERTS} per layer in {LAYERS} layers: {c['layers_not_E']} "
                 f"{c['other_expert_tensors']} {c['expert_layouts']}")
    if c["routers"] != LAYERS or c["router_shapes"] != [(XP_EXPERTS, HIDDEN)]:
        p.append(f"routers {c['routers']} of shapes {c['router_shapes']}, not {LAYERS} x [{XP_EXPERTS}, {HIDDEN}]")
    return p


def ms1(pins: dict, recs: dict) -> dict:
    """MS1 (addendum 4; READING 11): the prune tool's report, its time (mtime) at or before K1, this gate's own census of
    the pruned folder from its headers, the keep-set's form."""
    t = now()
    f = pin_path(pins, "XP_MS1_EVIDENCE")
    rep = load_json(f, "MS1 report (ms1_report.json)")
    at = v.file_time(f)
    rec: dict = {"what": "MS1 (addendum 4): the X_P build, by K1; no evaluation-set statistic is read", "written_at": t,
                 "pruned_dir": pins["XP_PRUNED_DIR"], "report": {"file": str(f), "sha256": sha256_file(f),
                                                                  "mtime": at, "checks": rep.get("checks"),
                                                                  "kernel": rep.get("kernel"), "vllm": rep.get("vllm"),
                                                                  "smoke": rep.get("smoke")}}
    if at > CUTOFFS["K1"]:
        rec.update(status="DROPPED", why=f"MS1's report was written at {iso(at)}, after K1 {iso(CUTOFFS['K1'])}: X_P is "
                   "dropped")
        return rec
    fail, bad = ms1_report_problems(rep)
    keep_doc = load_json(pin_path(pins, "XP_KEEP_SET"), "keep-set (keep_experts.json)")
    bad += keep_set_problems(keep_doc)
    if bad:
        raise Refused("MS1: " + "; ".join(bad[:6]))
    c = census(Path(pins["XP_PRUNED_DIR"]))
    fail += ms1_census_problems(c)
    rec.update(census=c, keep_set_sha256=sha256_file(pin_path(pins, "XP_KEEP_SET")),
               status="FAILED" if fail else "PASSED",
               why=("any failure drops X_P: " + "; ".join(fail[:6])) if fail else "every MS1 check passed by K1")
    return rec


# --- disk (D-1, D-2, E10 (ii)) -------------------------------------------------------------------------------------------
def plan_reserve(t: dt.datetime) -> int:
    for until, gb in PLAN_RESERVE_GB:
        if until is None or t < until:
            return gb
    return PLAN_RESERVE_GB[-1][1]


def moe_checkpoints(pins: dict) -> list[str]:
    """D-1: MoE training runs that still hold a checkpoint folder (ckpt/<run>/v*/checkpoint-*)."""
    runs = [RUN1, *names(pins, "XU_SEED_RUNS"), *names(pins, "XP_HEAL_RUNS")]
    return [r for r in runs if any(p.is_dir() for p in (CKPT / r).glob("v*/checkpoint-*"))]


def disk_check(stage: str, pins: dict, t: dt.datetime, free_bytes: int) -> dict:
    gb, gib = free_bytes / 1e9, free_bytes / 2**30
    reserve, peak = plan_reserve(t), SAVE_PEAK_GB[stage]
    d1 = moe_checkpoints(pins)
    d2 = gb - peak - reserve >= FLOOR_GB
    e10 = gib >= E10_ROUTE_MIN_GIB
    probs = []
    if d1:
        probs.append(f"D-1: delete the checkpoint of {d1} once its export is verified (at most one MoE checkpoint; a new "
                     "stage starts only after the previous one's export is verified and its checkpoint deleted)")
    if not d2:
        probs.append(f"D-2: free {gb:.1f} GB - save peak {peak} - plan reserve {reserve} = {gb - peak - reserve:.1f} < "
                     f"{FLOOR_GB}")
    if not e10:
        probs.append(f"E10 (ii): {gib:.1f} GiB free < {E10_ROUTE_MIN_GIB} GiB for a route stage")
    return {"stage": stage, "at": t, "free_gb": round(gb, 1), "free_gib": round(gib, 1), "save_peak_gb": peak,
            "plan_reserve_gb": reserve, "d1_checkpoints": d1, "d2_margin_gb": round(gb - peak - reserve - FLOOR_GB, 1),
            "verdict": "WAIT" if probs else "GO", "problems": probs}


# --- commands --------------------------------------------------------------------------------------------------------
def cmd_decide(a) -> int:
    phase = a.phase
    try:
        with GateLock():
            recs = read_records()
            if (recs.get("X") or {}).get(phase):
                raise Refused(f"X {phase} was decided already ({GATE_DIR / 'X' / (phase + '.json')}): X is decided once")
            pins = require_pins("*" if phase == "prelook" else (recs["X"].get("prelook") or {}).get("variant") or "*",
                                pin_records(recs), job_copy=True)
            rules = rules_text(ADDENDUM_COMMIT)
            v95recs = v95_records()
            rec, rc = (prelook if phase == "prelook" else final)(pins, recs, v95recs)
            record_out(phase, rec, pins, rules)
            return rc
    except NotYet as e:
        print(json.dumps({"candidate": "X", "phase": phase, "status": "NOT_YET", "why": str(e)}))
        return 3
    except Refused as e:
        refusal("X", phase, str(e))
        return 2


def cmd_plan(a) -> int:
    try:
        recs = read_records()
        if (recs.get("X") or {}).get("prelook"):
            pre = recs["X"]["prelook"]
            fin = recs["X"].get("final") or {}
            print(json.dumps({"candidate": "X", "status": "RECORDED", "variant": pre.get("variant"), "X": pre.get("X"),
                              "outcome": fin.get("status") or pre.get("status")}))
            return 0
        pins = require_pins("*", pin_records(recs))
        pl = plan_x(pins, recs, v95_records(), now())
        keys = ("status", "why", "variant", "candidate", "ingredients", "basis", "designation", "R", "R_by", "k4_latest",
                "k3", "ingredients_final", "XU", "XP", "rule_status")
        print(json.dumps(to_json({k: pl.get(k) for k in keys})))
        return 3 if pl["status"] == "NOT_YET" else 0
    except NotYet as e:
        print(json.dumps({"candidate": "X", "status": "NOT_YET", "why": str(e)}))
        return 3
    except Refused as e:
        print(f"moe_gate plan: REFUSED: {e}", file=sys.stderr)
        return 2


def cmd_pending(a) -> int:
    try:
        require_pins("*")
        cache = v.Cache(all_pairs())
        M = v.mods()
        reqs: dict[str, str] = {}
        for run in a.runs:
            for set_name in v.SETS:
                f1, _ = v.pred_paths(MOE, run, set_name)
                if not f1.is_file():
                    continue
                it = {r["id"]: r for r in v.items(set_name)[0]}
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
        print(f"moe_gate pending: REFUSED: {e}", file=sys.stderr)
        return 2


def cmd_ms1(a) -> int:
    try:
        with GateLock():
            out = GATE_DIR / "MS1" / "ms1.json"
            if out.exists():
                raise Refused(f"{out} exists: MS1 is recorded once")
            recs = read_records()
            pins = require_pins("MS1", pin_records(recs))
            if pins["XP_KEEP_SET"] == "none":
                raise Refused("XP_KEEP_SET=none: X_P is not built (nothing to check)")
            rec = ms1(pins, recs)
            rec.update(gate=gate_id(pins), pins=pins)
            write_atomic(out, json.dumps(to_json(rec), indent=1) + "\n")
            print(f"MS1: {rec['status']} ({rec['why']}; {out})")
            return 0 if rec["status"] == "PASSED" else 10
    except Refused as e:
        refusal("MS1", "ms1", str(e))
        return 2


def cmd_designation(a) -> int:
    try:
        recs = read_records()
        fin = (recs.get("X") or {}).get("final")
        if not fin or fin.get("status") != "PASSED":
            raise Refused(f"X has no PASSED final record ({fin.get('status') if fin else 'none'})")
        require_pins(fin["variant"], pin_records(recs))
        rs = rule_status()
        t = now()
        x8b = fin["bars"]["X8"]["passed_by_basis"]
        des = designation(fin["variant"], rs["answers"], x8b)
        committed = parse_time(rs["committed_at"]) if rs.get("committed_at") else None
        if des == "CANDIDATE" and (committed is None or committed > CUTOFFS["UPLOAD_CUTOFF"]):
            des = "STANDBY_EXPIRED"            # the answers were not committed by the upload cutoff: R stays
        line = {"at": iso(t), "variant": fin["variant"], "X": fin["X"], "answers": rs["answers"],
                "rule_status_commit": rs["commit"], "rule_status_committed_at": rs.get("committed_at"),
                "designation": des, "x8_passed_by_basis": x8b,
                "note": "designation (D8) stays the user's; CANDIDATE: X may replace R as the Track-3 entry"}
        GATE_DIR.joinpath("X").mkdir(parents=True, exist_ok=True)
        with open(GATE_DIR / "X" / "designation.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        print(json.dumps(line))
        return 0
    except Refused as e:
        print(f"moe_gate designation: REFUSED: {e}", file=sys.stderr)
        return 2


def cmd_rule_status(a) -> int:
    try:
        rs = rule_status()
        print(json.dumps({"answers": rs["answers"], "commit": rs["commit"], "committed_at": rs.get("committed_at"),
                          "sources": {q: d["source"] for q, d in rs["detail"].items()}}))
        return 0
    except Refused as e:
        print(f"moe_gate rule-status: REFUSED: {e}", file=sys.stderr)
        return 2


def cmd_print_pins(a) -> int:
    print("# MoE gate pins computed now from the files (read-only). Paste into tools/moe/PINS.txt, fill every TO_FILL "
          "that the next call needs,\n# commit on moe-route, then run check-pins.")
    for k, val in current_pins().items():
        print(f"{k}={val}")
    return 0


def cmd_check_pins(a) -> int:
    ctx = contexts_for(a.for_ or "*")
    recs = read_records() if GATE_DIR.exists() else {}
    pins, probs = check_pins(ctx, pin_records(recs))
    if not probs and a.loaders:
        try:
            S = Sides(pins)
            S.msv(v.RC5_T3)
            S.proxy(v.RC5_T3)
            v.proxy_ids([v.fixed_file_pins()["V94_FREEZE_MANIFEST"]], pins)
            v.msv_keep(S.msv(v.RC5_T3))
            rc5 = load_json(pin_path(pins, "RC5_FREEZE"), "rc5 freeze record")
            if ((rc5.get("packages") or {}).get("track3") or {}).get("params") != P_R:
                probs.append(f"rc5's FREEZE_FINAL record does not hold P {P_R:,} for Track 3")
            print(f"loaders: rc5's MSV-ID report reproduced item by item, proxy rows as pinned, rc5's P {P_R:,} "
                  f"(no score printed); judge-pair conflicts {S.G.conflicts}")
        except Refused as e:
            probs.append(f"loaders: {e}")
    if probs:
        print("MOE PINS NOT OK:\n  " + "\n  ".join(probs), file=sys.stderr)
        return 2
    print(f"MOE PINS OK for {sorted(ctx)}: {PINS_FILE} committed on {MOE_REF}; gate {sha256_file(Path(__file__))[:12]}..; "
          f"addenda {ADDENDUM_COMMIT[:12]} rules unchanged; eval/ {v.EVAL_TREE[:12]}")
    return 0


def cmd_disk_check(a) -> int:
    try:
        pins = require_pins("*")
        st = os.statvfs("/home")
        res = disk_check(a.stage, pins, now(), st.f_bavail * st.f_frsize)
        print(json.dumps(to_json(res)))
        return 0 if res["verdict"] == "GO" else 3
    except Refused as e:
        print(f"moe_gate disk-check: REFUSED: {e}", file=sys.stderr)
        return 2


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="MoE gate (CPU only; module docstring)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decide")
    d.add_argument("--phase", required=True, choices=("prelook", "final"))
    sub.add_parser("plan")
    p = sub.add_parser("pending")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    sub.add_parser("ms1")
    sub.add_parser("designation")
    sub.add_parser("rule-status")
    sub.add_parser("print-pins")
    c = sub.add_parser("check-pins")
    c.add_argument("--loaders", action="store_true")
    c.add_argument("--for", dest="for_", choices=("XU", "XP", "MS1", "E5"))
    k = sub.add_parser("disk-check")
    k.add_argument("--stage", required=True, choices=tuple(SAVE_PEAK_GB))
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    os.umask(0o077)
    os.chdir(REPO)                       # option_s_gate.repo() and eval.* import from the repository root
    try:
        return {"decide": cmd_decide, "plan": cmd_plan, "pending": cmd_pending, "ms1": cmd_ms1,
                "designation": cmd_designation, "rule-status": cmd_rule_status, "print-pins": cmd_print_pins,
                "check-pins": cmd_check_pins, "disk-check": cmd_disk_check}[a.cmd](a)
    except Refused as e:
        print(f"moe_gate: REFUSED: {e}", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001 -- an error outside the checks: nothing is decided
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
