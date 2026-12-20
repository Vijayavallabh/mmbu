#!/bin/bash
# tools/moe/make_chain_moe.sh: generate the chain of ONE Track-3 MoE training stage on GPUs 3-6 (task B3 of the MoE
# build; docs/overhaul_addendum_moe_2026-12-20.md 2.2-2.3, 1.5 D-1/D-2, 3 and 4, with E7 (U3) and E10 of
# docs/overhaul_addendum_bases_2026-12-20.md; approved by the user on 2026-12-20 09:35 CET: "approve all the decisions in
# the addendum"). Written by an agent and run by the COORDINATOR; it starts nothing itself. Output:
#   scratch/coordinator/moe/chain_moe_<tag>/{chain_moe_<tag>.sh (0400), code/ (git archive of COMMIT on branch
#   moe-route), CODE_COMMIT, PINS, state/}, in the style of scratch/coordinator/chain_v95a/chain_v95a.sh (helper
#   functions copied verbatim from it and from chain_v95b.sh, whose files are pinned by sha256).
# Stages (one chain each; the next only after the previous one's export is verified and its checkpoint deleted, D-1):
#   KIND=heal SEED=42|2|3   X_P's heal (addendum 2.3 step 4): PRUNED_DIR (run 1 pruned to 72 routed experts per layer,
#                           untrimmed), MODEL_TYPE=qwen3_5_moe, TRAINABLE=moe_heal, LR 1e-5; runs
#                           sft_t3_q36moe72_v94_heal (42), _heal_d2 (2), _heal_d3 (3). Needs MS1_RECORD (MS1's passing
#                           record, last modified by K1 = Mon 2026-12-21 06:00 CET) and MS1_OK='<reviewed reason>'.
#                           Seed 42 must launch by K2 (Mon 21 12:00 CET); seeds 2/3 only from heal 42's keep-set (its
#                           chain's PINS) and only if they can export by K3 (Tue 22 12:00 CET).
#   KIND=xu SEED=2|3        an extra X_U seed, run 1's exact recipe (addendum 2.2): Qwen/Qwen3.6-35B-A3B @345d467b,
#                           TRAINABLE=moe_nonrouted (= TRAINABLE=all + run 1's --freeze_parameters_regex), LR 2e-5;
#                           runs sft_t3_q36moe_v94_nr_d2 / _d3. Needs XU_BASIS=gapfill (seed 2 only: addendum 3's
#                           gap-filler; latest start the earlier of K2 - 11 h, so that the heal can still start by K2,
#                           and K1 - 14 h, so that the X_P build (calibration, slicing and MS1, about 4 h, on GPUs 3-6
#                           and never next to training) can still pass by K1: Sun 2026-12-20 16:00 CET) or
#                           XU_BASIS=written (Q1-Q3 answered yes in writing: tools/moe/RULE_STATUS.txt at COMMIT says
#                           Q1=Q2=Q3=yes, filed in docs/office_hours_log.md; latest start K3 - 10 h), and
#                           XU_OK='<reviewed reason>'.
#   Both: data sft/v94 (950,900 rows, sha256 1245c328...), 2 epochs, ZeRO-3, packing 16k (train/sft.sh), SEED =
#   DATA_SEED, SAVE_STEPS 1000 (about hourly: <= 1,125 keeps hourly at the slowest heal estimate of 3.2 s/step; X_U
#   as run 1), --router_aux_loss_coef 0.001, GPUs 3,4,5,6, HF_HUB_OFFLINE=1. Export after training with task B1's
#   tools/moe/export_run.sh <last checkpoint> ckpt/<run>/export Qwen/Qwen3.6-35B-A3B (package.export into
#   export.partial, tools/moe/verify_export.py against the checkpoint and the sibling, then the rename; record
#   ckpt/<run>/export_verify.json), with the stage's expected counts EXPECT_EXPERTS / EXPECT_TOPK / EXPECT_TOTAL /
#   EXPECT_ACTIVE (heal 72 / 8 / 11,939,550,576 / 3,886,486,896; X_U 256 / 8 / 35,107,181,936 / 3,901,560,176). A
#   scoring export: no --track (the Track-3 limits apply to the trimmed package, package/export.py).
# The chain's launch guards (it waits for them, at most until the stage's latest start): the MoE training lock
# (one MoE training job at a time, E10(i)); GPUs 3-6 hold our reservation (tools/moe/gpus36.sh take, coordinator) and
# nothing else; D-1 (no other MoE checkpoint on disk, no other MoE training process); D-2 (free GB - the save peak, 218
# for a heal and 339 for an X_U seed - the pinned plan reserve >= 300); E10(ii) (>= 640 GiB free). It deletes nothing.
# Refuses unless: the stage's run, chain and markers do not exist; v9.4 data as pinned; COMMIT is on branch moe-route,
# its train/trainable_args.sh gives the expected arguments for the mode, its train/sft.sh and envs/train/ equal run 1's
# code (c7671c0, chain_moe1) unless RECIPE_DIFF_OK='<reviewed reason>', it has tools/moe/export_run.sh with the
# interface above; for a heal, PRUNED_DIR passes tools.moe.moe_checks check-dir (72 experts, 11,939,550,576 parameters,
# tokenizer files) and MS1_RECORD is ms1_report.json with ok true and every check true; for X_U, the HF cache's
# refs/main is 345d467b; the latest start is in the future.
#   KIND=heal SEED=42 COMMIT=<sha> PRUNED_DIR=/home/prachh/work/mmbu/<dir> MS1_RECORD=<ms1_report.json> \
#       MS1_OK='<reason>' bash tools/moe/make_chain_moe.sh
#   KIND=xu SEED=2 COMMIT=<sha> XU_BASIS=gapfill|written XU_OK='<reason>' bash tools/moe/make_chain_moe.sh
#   optional: SAVE_STEPS (heal 500..1125), LATEST_START (an earlier time), RECIPE_DIFF_OK
# RESUME=1 (the standing rule "one resume per failed stage", addendum 4): with the same KIND and SEED, writes
#   <chain>_resume.sh next to a FAILED stage's chain, once (state/resumed): the same code snapshot, model, data, guards
#   (the MoE lock, GPUs 3-6 with only our reservation, D-1 other than this run's own checkpoint, D-2, E10(ii)) and
#   export, launching train/sft.sh with --resume_from_checkpoint <the run's last checkpoint>. Only for a stage that
#   launched (state/launched) and left a checkpoint. Latest start (or an earlier LATEST_START): K3 - (the steps left
#   after that checkpoint x the stage's own measured step time, the slowest of the last 200 logged intervals of its
#   logging.jsonl, + the measured export time, the slowest 'export_run start' to 'EXPORT-VERIFIED' of
#   logs/export_sft_t3_*q36moe*.log, + 1 h): a resume that cannot export by K3 does not launch (no measurement, no
#   resume). Heal seed 42 (K2: running at Mon 21 12:00): its resume may launch after K2 only if its first attempt was
#   still running at K2 and failed after it (the launch and end lines of logs/chain_moe_heal42.log, as the MoE gate
#   reads them); otherwise it must launch before K2. X_U seed 2 as the gap-filler: also so that X_P can still be built
#   by K1 and the heal start by K2 after its export. It keeps the first attempt's logs (logs/sft_<run>.log is copied to
#   sft_<run>.before_resume.log before sft.sh rewrites it) and moves <chain>.FAILED to <chain>.FAILED.before_resume.
#   RESUME=1 KIND=heal SEED=42 bash tools/moe/make_chain_moe.sh
# MAKE_CHAIN_MOE_TEST=1 with MAKE_MOE_X_* overrides: tests/test_moe_tools.py only.
set -euo pipefail
umask 077
TESTMODE=${MAKE_CHAIN_MOE_TEST:-0}
if [ "$TESTMODE" != 1 ] && env | grep -q '^MAKE_MOE_X_'; then
  echo "refused: MAKE_MOE_X_* overrides are for tests/test_moe_tools.py only"; exit 1
fi
W=${MAKE_MOE_X_W:-/home/prachh/work/mmbu}
REPO=${MAKE_MOE_X_REPO:-/home/prachh/v/mmbu-moe}                 # the git worktree of branch moe-route
BRANCH=moe-route
PYPROJ=${MAKE_MOE_X_PYPROJ:-/home/prachh/v/mmbu-moe}             # whose .venv runs checks when the snapshot has none
HUB=${MAKE_MOE_X_HUB:-/home/prachh/work/cache/huggingface/hub}
TRAIN_VENV=${MAKE_MOE_X_TRAIN_VENV:-/home/prachh/v/mmbu/envs/train/.venv}
V95A=${MAKE_MOE_X_V95A:-/home/prachh/work/mmbu/scratch/coordinator/chain_v95a/chain_v95a.sh}
V95B=${MAKE_MOE_X_V95B:-/home/prachh/work/mmbu/scratch/coordinator/chain_v95b/chain_v95b.sh}
V95A_SHA=059be1d46576b88b67f83f9a57e9bce6ad9cc90dd27fbf69feb08ddba135231d
V95B_SHA=47417b423333aa2698a2a5378c6bcdc93e83df48ebd245f21bcb4ce60374f25b
RUN1_CODE=${MAKE_MOE_X_RUN1_CODE:-c7671c04c04c50ddf3e65ca397623adf92029288}   # chain_moe1's code (moe/CODE_COMMIT)
J=$W/scratch/coordinator/moe
C=$W/ckpt
L=$W/logs
D=$W/sft/v94/full.jsonl
GO=$W/sft/v94/V94_TRAIN_GO
D_ROWS=${MAKE_MOE_X_D_ROWS:-950900}
D_SHA=${MAKE_MOE_X_D_SHA:-1245c3289643ff86b997c00487ad2d6b1559194afbc6139433d69a709840b2cd}
RES_PID=$J/user_vllm/reservation.pid                              # tools/moe/gpus36.sh
MOE_LOCK=$J/MOE_TRAINING.lock
BASE_ID=Qwen/Qwen3.6-35B-A3B
BASE_REV=345d467b117d1fd5eda9b879a5988de9ae5f47a7
BASE_CACHE=$HUB/models--Qwen--Qwen3.6-35B-A3B
NOW=${MAKE_MOE_X_NOW:-$(date +%s)}
ep() { date -d "$1" +%s; }
K1=$(ep 2026-12-21T06:00:00+01:00); K2=$(ep 2026-12-21T12:00:00+01:00); K3=$(ep 2026-12-22T12:00:00+01:00)
T_SUN14=$(ep 2026-12-20T14:00:00+01:00); T_MON00=$(ep 2026-12-21T00:00:00+01:00); T_MON12=$K2
T_TUE00=$(ep 2026-12-22T00:00:00+01:00); T_TUE08=$(ep 2026-12-22T08:00:00+01:00)
H2E=10            # hours, launch to verified export, upper bound (heal 4.8-9.0 h of steps + saves + load + export;
                  # X_U: run 1 took 8 h 42 min from launch to its last save, plus the export)
BUILD_H=4         # hours, the X_P build on GPUs 3-6 before K1 (calibration and selection <= 2 h, slicing, MS1)
E10_GIB=640
POLL_S=${MAKE_MOE_X_POLL_S:-120}           # the chain's polling (2 min) and its 3 checks a minute apart
CONFIRM_S=${MAKE_MOE_X_CONFIRM_S:-60}
export GIT_OPTIONAL_LOCKS=0
die() { echo "refused: $*"; exit 1; }
oneline() { [ -n "$1" ] && [ "$(printf '%s' "$1" | tr -cd '\n@"`$\\' | wc -c)" = 0 ]; }

# --- the stage ---------------------------------------------------------------------------------------------------------
KIND=${KIND:-}; SEED=${SEED:-}
case "$KIND:$SEED" in
  heal:42) TAG=heal42; R=sft_t3_q36moe72_v94_heal ;;
  heal:2)  TAG=heal2;  R=sft_t3_q36moe72_v94_heal_d2 ;;
  heal:3)  TAG=heal3;  R=sft_t3_q36moe72_v94_heal_d3 ;;
  xu:2)    TAG=xu2;    R=sft_t3_q36moe_v94_nr_d2 ;;
  xu:3)    TAG=xu3;    R=sft_t3_q36moe_v94_nr_d3 ;;
  *) die "set KIND=heal SEED=42|2|3 or KIND=xu SEED=2|3 (got KIND='$KIND' SEED='$SEED')" ;;
esac
CHAIN=chain_moe_$TAG
S=$J/$CHAIN
G=$S/$CHAIN.sh
RESUME=${RESUME:-0}
case $RESUME in 0|1) ;; *) die "RESUME must be 0 or 1" ;; esac
RESUME_FROM=""
if [ "$RESUME" = 1 ]; then
  [ -s "$S/PINS" ] && [ -f "$G" ] && [ -d "$S/code" ] || die "RESUME=1: $S has no chain, PINS or code: only a generated stage is resumed"
  [ -e "$C/$CHAIN.FAILED" ] || die "RESUME=1: $C/$CHAIN.FAILED is missing: only a failed stage is resumed"
  [ -e "$S/state/launched" ] || die "RESUME=1: $TAG never launched (no $S/state/launched): nothing to resume"
  for f in "$S/state/resumed" "$S/${CHAIN}_resume.sh" "$S/PINS_resume" "$C/$CHAIN.DONE" "$C/$CHAIN.FAILED.before_resume"; do
    [ -e "$f" ] && die "RESUME=1: $f exists: one resume per failed stage (addendum 4)"
  done
  [ -z "${COMMIT:-}" ] || [ "$COMMIT" = "$(cat "$S/CODE_COMMIT")" ] \
    || die "RESUME=1 resumes with the stage's own code $(cat "$S/CODE_COMMIT"); COMMIT=$COMMIT differs (a code fix is a new stage: stop and ask)"
  COMMIT=$(cat "$S/CODE_COMMIT")
  RESUME_FROM=$(ls -d "$C/$R"/v*/checkpoint-* 2>/dev/null | sort -V | tail -1)
  [ -n "$RESUME_FROM" ] && [ -d "$RESUME_FROM" ] || die "RESUME=1: $R left no checkpoint under $C/$R"
  [[ "$RESUME_FROM" =~ ^/[A-Za-z0-9_./-]+$ ]] || die "RESUME=1: $RESUME_FROM has characters a chain line cannot carry"
  pgrep -f "output_dir $C/$R( |$)" > /dev/null && die "RESUME=1: a training process of $R still runs"
  G=$S/${CHAIN}_resume.sh
fi
COMMIT_IN=${COMMIT:-}
[ -n "$COMMIT_IN" ] || die "set COMMIT=<the moe-route commit to snapshot>"
[ -z "${EXPORT_ARGS:-}" ] || die "EXPORT_ARGS is gone: the chain exports with tools/moe/export_run.sh (task B1)"
TOPK=8
if [ "$KIND" = heal ]; then     # addendum 2.3 steps 3-4 (counts untrimmed, MTP excluded)
  MODE=moe_heal; LR=1e-5; E=72; TOTAL=${MAKE_MOE_X_TOTAL:-11939550576}; ACTIVE=${MAKE_MOE_X_ACTIVE:-3886486896}; PEAK_GB=218
  SAVE=${SAVE_STEPS:-1000}
  [[ "$SAVE" =~ ^[0-9]+$ ]] && [ "$SAVE" -ge 500 ] && [ "$SAVE" -le 1125 ] \
    || die "SAVE_STEPS must be 500..1125 for a heal (hourly saves at up to 3.2 s/step)"
else                            # addendum 2.2 (run 1's counts)
  MODE=moe_nonrouted; LR=2e-5; E=256; TOTAL=35107181936; ACTIVE=3901560176; PEAK_GB=339
  SAVE=${SAVE_STEPS:-1000}
  [ "$SAVE" = 1000 ] || die "an X_U seed keeps run 1's SAVE_STEPS 1000"
fi

# --- the latest start (addendum 4: K2, K3; 3: the gap-filler) ----------------------------------------------------------
if [ "$TAG" = heal42 ]; then
  LATEST=$K2; LATEST_REASON="K2: heal seed 42 must be running by Mon 2026-12-21 12:00 CET, else X_P is dropped (addendum 4)"
elif [ "$KIND" = heal ]; then
  LATEST=$((K3 - H2E * 3600)); LATEST_REASON="K3: a later slot runs only if it can be exported by Tue 2026-12-22 12:00 CET (addendum 4); $H2E h launch-to-verified-export bound"
else
  case ${XU_BASIS:-} in
    gapfill)
      [ "$SEED" = 2 ] || die "only X_U seed 2 may fill the gap (addendum 4); seed 3 needs XU_BASIS=written"
      LATEST=$((K2 - (H2E + 1) * 3600))
      LATEST_REASON="gap-filler (addendum 3): the heal must still start by K2 (Mon 2026-12-21 12:00 CET): $H2E h to a verified export + 1 h for D-1 and the heal's launch"
      if [ $((K1 - (H2E + BUILD_H) * 3600)) -lt "$LATEST" ]; then
        LATEST=$((K1 - (H2E + BUILD_H) * 3600))
        LATEST_REASON="gap-filler (addendum 3): X_P must still be built and pass MS1 by K1 (Mon 2026-12-21 06:00 CET) on GPUs 3-6 after it: $H2E h to a verified export + $BUILD_H h for calibration, slicing and MS1 (and so the heal can start by K2)"
      fi ;;
    written)
      LATEST=$((K3 - H2E * 3600))
      LATEST_REASON="K3: exported by Tue 2026-12-22 12:00 CET (addendum 4); $H2E h launch-to-verified-export bound" ;;
    *) die "set XU_BASIS=gapfill (seed 2: the calibration, slicing or MS1 code is not ready when GPUs 3-6 are free) or XU_BASIS=written (Q1-Q3 answered in writing)" ;;
  esac
  oneline "${XU_OK:-}" || die "set XU_OK='<one-line reviewed reason>' (no newline, @, quotes, backquote, \$ or backslash)"
  if [ "$XU_BASIS" = written ]; then
    [[ "$XU_OK" == *office_hours_log* ]] || die "XU_BASIS=written: XU_OK must cite the filed answers (docs/office_hours_log.md line)"
  fi
fi
if [ "$RESUME" = 1 ]; then   # the one resume of a failed stage (addendum 4 standing rule), sized by its own measurements
  # prints: <need s> <steps left> <s/step> <intervals> <export s> <export log> <first launch> <first end> (epochs, or -)
  RESUME_PY=$(cat <<'RESUME_PY_EOF'
import datetime as dt, glob, json, math, os, re, sys
from fractions import Fraction
lj, step, logs, chain_log, tag, run = sys.argv[1:7]


def no(msg):
    print('refused: ' + msg)
    sys.exit(0)


def secs(s):   # elapsed_time as ms-swift logs it: '45s', '1m 17s', '8h 29m 48s', '5d 6h 35m 1s'
    m = re.fullmatch(r'(?:(\d+)d)?\s*(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:(\d+)s)?', str(s).strip())
    if not m or not any(m.groups()):
        raise ValueError('elapsed_time %r' % (s,))
    d, h, mi, se = (int(x or 0) for x in m.groups())
    return ((d * 24 + h) * 60 + mi) * 60 + se


if not step.isdigit():
    no('checkpoint step %r' % step)
pts = []
try:
    with open(lj) as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            if not isinstance(r, dict) or 'train_runtime' in r or r.get('elapsed_time') is None:
                continue
            m = re.fullmatch(r'(\d+)/(\d+)', str(r.get('global_step/max_steps')))
            if not m:
                raise ValueError('line %d: global_step/max_steps %r' % (n, r.get('global_step/max_steps')))
            pts.append((int(m.group(1)), int(m.group(2)), secs(r['elapsed_time'])))
except (OSError, ValueError) as e:
    no('%s: %s' % (lj, e))
if len(pts) < 2:
    no('%s: fewer than two logged steps with an elapsed_time: no measured step time' % lj)
if len({b for _, b, _ in pts}) != 1:
    no('%s: more than one max_steps' % lj)
iv = []
for (s1, _, e1), (s2, _, e2) in zip(pts, pts[1:]):
    if s2 <= s1 or e2 < e1:
        no('%s: steps or elapsed_time go back (step %d at %d s, then step %d at %d s)' % (lj, s1, e1, s2, e2))
    iv.append(Fraction(e2 - e1, s2 - s1))
last = iv[-200:]
slow, left = max(last), pts[0][1] - int(step)
if slow <= 0 or left < 0:
    no('%s: slowest interval %.2f s/step, %d steps left after checkpoint-%s' % (lj, slow, left, step))
best = None
for p in sorted(glob.glob(os.path.join(logs, 'export_sft_t3_*q36moe*.log'))):
    name, t0 = os.path.basename(p), None
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', name):
        no('export log name %r' % name)
    try:
        with open(p, errors='replace') as f:
            for line in f:
                m = re.match(r'(\S+) export_run start: ', line)
                if m:
                    t0 = dt.datetime.fromisoformat(m.group(1))
                    continue
                m = re.match(r'(\S+) EXPORT-VERIFIED: ', line)
                if m and t0 is not None:
                    d = (dt.datetime.fromisoformat(m.group(1)) - t0).total_seconds()
                    if d < 0:
                        no('%s: EXPORT-VERIFIED before its export_run start' % p)
                    if best is None or d > best[0]:
                        best = (d, name)
                    t0 = None
    except (OSError, ValueError) as e:
        no('%s: %s' % (p, e))
if best is None:
    no('no measured MoE export (%s/export_sft_t3_*q36moe*.log with an export_run start line and its EXPORT-VERIFIED '
       'line)' % logs)
fl = fe = None
end = re.compile(r'(\S+) (?:%s: train/sft\.sh exit -?\d+\b|CHAIN-MOE-%s-FAILED\b)' % (re.escape(tag), re.escape(tag)))
try:
    with open(chain_log, errors='replace') as f:
        for line in f:
            if fl is None:
                m = re.match(r'(\S+) .*\blaunching (\S+) on GPUs\b', line)
                if m and m.group(2) == run:
                    fl = dt.datetime.fromisoformat(m.group(1))
            else:
                m = end.match(line)
                if m:
                    fe = dt.datetime.fromisoformat(m.group(1))
                    break
except FileNotFoundError:
    pass
except (OSError, ValueError) as e:
    no('%s: %s' % (chain_log, e))
ep = lambda t: '-' if t is None else str(int(t.timestamp()))  # noqa: E731
print(math.ceil(left * slow + Fraction(best[0]) + 3600), left, '%.2f' % slow, len(last), math.ceil(best[0]), best[1],
      ep(fl), ep(fe))
RESUME_PY_EOF
)
  B=$(env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= uv run --project "$PYPROJ" --no-sync --quiet python -I -c "$RESUME_PY" \
        "$(dirname "$RESUME_FROM")/logging.jsonl" "${RESUME_FROM##*checkpoint-}" "$L" "$L/$CHAIN.log" "$TAG" "$R" 2>&1) \
    || B="refused: the measurement failed: $B"
  case $B in refused:*) die "RESUME=1: ${B#refused: } (no resume: the stage is not exported by K3)" ;; esac
  [[ "$B" =~ ^[0-9]+\ [0-9]+\ [0-9.]+\ [0-9]+\ [0-9]+\ [A-Za-z0-9_.-]+\ (-|[0-9]+)\ (-|[0-9]+)$ ]] \
    || die "RESUME=1: the measurement printed '$(printf '%s' "$B" | tr '\n' ' ' | cut -c1-400)'"
  read -r NEED LEFT STEP_S NINT EXP_S EXP_LOG FIRST_L FIRST_E <<< "$B"
  BUDGET="$LEFT steps left x $STEP_S s/step (the slowest of the last $NINT logged intervals of its logging.jsonl) + $EXP_S s export (the slowest measured, logs/$EXP_LOG) + 1 h = $NEED s"
  LATEST=$((K3 - NEED))
  LATEST_REASON="the one resume of a failed stage (addendum 4 standing rule) launches only if it can still export by K3 (Tue 2026-12-22 12:00 CET): $BUDGET"
  if [ "$TAG" = heal42 ]; then   # K2: heal seed 42 running at Mon 21 12:00 (the MoE gate reads the same lines)
    [ "$FIRST_L" != - ] && [ "$FIRST_E" != - ] \
      || die "RESUME=1: $L/$CHAIN.log has no launch line of $R or no end line after it (train/sft.sh exit, CHAIN-MOE-$TAG-FAILED): stop and ask"
    [ "$FIRST_L" -le "$K2" ] || die "RESUME=1: heal seed 42's first attempt launched after K2 ($(date -d "@$FIRST_L" -Is)): stop and ask"
    if [ "$FIRST_E" -gt "$K2" ]; then
      LATEST_REASON="$LATEST_REASON; heal seed 42's first attempt was running at K2 (launched $(date -d "@$FIRST_L" -Is), ended $(date -d "@$FIRST_E" -Is)), so its resume may launch after K2"
    elif [ "$K2" -lt "$LATEST" ]; then
      LATEST=$K2
      LATEST_REASON="K2: heal seed 42's first attempt ended $(date -d "@$FIRST_E" -Is), by K2: it runs at Mon 2026-12-21 12:00 CET only if this resume launches before then, else X_P is dropped (addendum 4); $BUDGET"
    fi
  fi
  if [ "$KIND" = xu ] && [ "${XU_BASIS:-}" = gapfill ]; then   # the gap-filler's own purpose (addendum 3) binds its resume
    CAP=$((K1 - BUILD_H * 3600 - NEED))
    if [ $((K2 - 3600 - NEED)) -lt "$CAP" ]; then CAP=$((K2 - 3600 - NEED)); fi
    if [ "$CAP" -lt "$LATEST" ]; then
      LATEST=$CAP
      LATEST_REASON="gap-filler (addendum 3): after the resumed seed's export, X_P must still be built and pass MS1 by K1 (Mon 2026-12-21 06:00 CET; $BUILD_H h on GPUs 3-6) and the heal start by K2: $BUDGET"
    fi
  fi
fi
if [ -n "${LATEST_START:-}" ]; then
  L2=$(ep "$LATEST_START") || die "LATEST_START '$LATEST_START' is not a date"
  [ "$L2" -le "$LATEST" ] || die "LATEST_START may only be earlier than the rule's $(date -d "@$LATEST" -Is)"
  LATEST=$L2; LATEST_REASON="$LATEST_REASON; the coordinator set an earlier latest start"
fi
[ "$LATEST" -gt "$NOW" ] || die "the latest start $(date -d "@$LATEST" -Is) has passed ($LATEST_REASON)"
LATEST_ISO=$(date -d "@$LATEST" -Is)

# --- nothing of this stage exists yet (RESUME=1: checked above) ----------------------------------------------------------
if [ "$RESUME" = 0 ]; then
  for f in "$C/$R" "$S" "$C/$CHAIN.DONE" "$C/$CHAIN.FAILED" "$C/$CHAIN.FAILED.start_refused"; do
    [ -e "$f" ] && die "$f exists"
  done
fi

# --- frozen v9.4 data ----------------------------------------------------------------------------------------------------
[ -s "$D" ] && [ -s "$GO" ] || die "$D or $GO missing"
[ "$(wc -l < "$D")" = "$D_ROWS" ] && [ "$(tr -dc 0-9 < "$GO")" = "$D_ROWS" ] || die "v9.4 rows differ from $D_ROWS"
[ "$(sha256sum "$D" | cut -d' ' -f1)" = "$D_SHA" ] || die "sha256 of $D differs from $D_SHA"

# --- the model ---------------------------------------------------------------------------------------------------------
if [ "$KIND" = heal ]; then
  PD=${PRUNED_DIR:-}
  [ -n "$PD" ] || die "set PRUNED_DIR=<run 1 pruned to 72 experts per layer (absolute directory under $W)>"
  case $PD in "$W"/*) ;; *) die "PRUNED_DIR must be under $W (never the root filesystem)" ;; esac
  PD=$(readlink -f "$PD"); [ -d "$PD" ] || die "PRUNED_DIR $PD is not a directory"
  case $PD in "$W"/*) ;; *) die "PRUNED_DIR resolves outside $W" ;; esac
  [[ "$PD" =~ ^/[A-Za-z0-9_./-]+$ ]] || die "PRUNED_DIR $PD has characters a chain line cannot carry unquoted"
  MODEL=$PD; MODEL_DIR=$PD; STAGE_ENV="SEED=$SEED DATA_SEED=$SEED TRAINABLE=$MODE SAVE_STEPS=$SAVE MODEL_TYPE=qwen3_5_moe"
  REFS=""; REFS_WANT=""
  MS1=${MS1_RECORD:-}
  [ -n "$MS1" ] && [ -s "$MS1" ] || die "set MS1_RECORD=<MS1's passing record> (addendum 4: X_P built and MS1 passed by K1)"
  MS1_MT=$(stat -c %Y "$MS1")
  [ "$MS1_MT" -le "$K1" ] || die "MS1_RECORD was last modified $(date -d "@$MS1_MT" -Is), after K1 (Mon 2026-12-21 06:00 CET): X_P is dropped"
  # MS1's record (tools/moe/prune_experts.py ms1 --part report: ms1_report.json): top-level ok true, every check true
  V=$(env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= uv run --project "$PYPROJ" --no-sync --quiet python -I -c "
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception as e:
    print('not JSON: %s' % e); sys.exit(0)
c = d.get('checks') if isinstance(d, dict) else None
bad = sorted(k for k, v in (c or {}).items() if v is not True)
print('pass' if d.get('ok') is True and c and not bad else 'ok=%r, failed checks %s' % (d.get('ok'), bad or 'none listed'))
" "$MS1" 2>&1) || V="unreadable"
  [ "$V" = pass ] || die "MS1_RECORD $MS1 does not record a pass (ms1_report.json: ok true and every check true): $V"
  oneline "${MS1_OK:-}" || die "set MS1_OK='<one-line reviewed reason that MS1 passed>' (no newline, @, quotes, backquote, \$ or backslash)"
  MS1_SHA=$(sha256sum "$MS1" | cut -d' ' -f1)
  BASIS="MS1 (addendum 4): record $MS1 (sha256 $MS1_SHA, last modified $(date -d "@$MS1_MT" -Is), not after K1); coordinator: $MS1_OK"
else
  MODEL=$BASE_ID; MODEL_DIR=$BASE_CACHE/snapshots/$BASE_REV; STAGE_ENV="SEED=$SEED DATA_SEED=$SEED TRAINABLE=$MODE SAVE_STEPS=$SAVE"
  REFS=$BASE_CACHE/refs/main; REFS_WANT=$BASE_REV
  [ "$(cat "$REFS" 2>/dev/null)" = "$BASE_REV" ] || die "$REFS does not hold $BASE_REV (HF_HUB_OFFLINE=1 would load another revision)"
  BASIS="X_U seed basis (addendum 4): $XU_BASIS; coordinator: $XU_OK"
fi
for f in config.json model.safetensors.index.json; do [ -s "$MODEL_DIR/$f" ] || die "$MODEL_DIR/$f missing"; done
MODEL_PINS="config.json=$(sha256sum "$MODEL_DIR/config.json" | cut -d' ' -f1) model.safetensors.index.json=$(sha256sum "$MODEL_DIR/model.safetensors.index.json" | cut -d' ' -f1)"
if [ "$KIND" = heal ] && [ "$SEED" != 42 ]; then
  P42=$J/chain_moe_heal42/PINS
  [ -s "$P42" ] || die "heal seed $SEED follows heal seed 42 and shares its keep-set; $P42 is missing"
  grep -qxF "MODEL_DIR=$MODEL_DIR" "$P42" && grep -qxF "MODEL_PINS=$MODEL_PINS" "$P42" \
    || die "PRUNED_DIR is not heal seed 42's pruned base (X_P is a soup of heals sharing one keep-set, addendum 4)"
fi

# --- the verbatim helpers ------------------------------------------------------------------------------------------------
[ "$(sha256sum "$V95A" | cut -d' ' -f1)" = "$V95A_SHA" ] || die "$V95A is not the pinned chain_v95a.sh ($V95A_SHA)"
[ "$(sha256sum "$V95B" | cut -d' ' -f1)" = "$V95B_SHA" ] || die "$V95B is not the pinned chain_v95b.sh ($V95B_SHA)"
fn_block() {   # file name: the definition of shell function <name>, one line or up to the first line that is '}'
  awk -v n="$2" '!p && index($0, n "() {") == 1 { p = 1; print; if ($0 ~ /}[[:space:]]*$/) exit; next }
                 p { print; if ($0 == "}") exit }' "$1"
}
HELPERS="# chain_v95a.sh (verbatim)"
for f in log note_fail used gpu_line free_gb last_ckpt data_ok; do
  b=$(fn_block "$V95A" "$f"); [ -n "$b" ] || die "no function $f in $V95A"; HELPERS="$HELPERS"$'\n'"$b"
done
HELPERS="$HELPERS"$'\n'"# chain_v95b.sh (verbatim)"
b=$(fn_block "$V95B" losses_ok); [ -n "$b" ] || die "no function losses_ok in $V95B"; HELPERS="$HELPERS"$'\n'"$b"
HELPERS_SHA256=$(printf '%s\n' "$HELPERS" | sha256sum | cut -d' ' -f1)

# --- code: COMMIT on moe-route --------------------------------------------------------------------------------------------
COMMIT=$(git -C "$REPO" rev-parse --verify "$COMMIT_IN^{commit}") || die "COMMIT $COMMIT_IN is not a commit of $REPO"
git -C "$REPO" merge-base --is-ancestor "$COMMIT" "$BRANCH" || die "COMMIT $COMMIT is not on branch $BRANCH"
RECIPE_NOTE="train/sft.sh and envs/train/ equal run 1's code ($RUN1_CODE)"
if ! git -C "$REPO" diff --quiet "$RUN1_CODE" "$COMMIT" -- train/sft.sh envs/train/; then
  [ -n "${RECIPE_DIFF_OK:-}" ] || die "train/sft.sh or envs/train/ differ from run 1's code $RUN1_CODE (git diff $RUN1_CODE $COMMIT -- train/sft.sh envs/train/); review it and set RECIPE_DIFF_OK='<reason>'"
  oneline "$RECIPE_DIFF_OK" || die "RECIPE_DIFF_OK must be one line without @, quotes, backquote, \$ or backslash"
  RECIPE_NOTE="train/sft.sh or envs/train/ differ from run 1's code $RUN1_CODE; accepted: $RECIPE_DIFF_OK"
fi
if [ "$RESUME" = 1 ]; then
  cleanup() { rm -f -- "$G" "$S/PINS_resume" "$S/chain.template" "$S/helpers.block"; }   # never the stage's own files
else
  cleanup() { rm -rf -- "$S"; }
fi
fail() { echo "refused: $*"; cleanup; exit 1; }
trap 'cleanup' ERR                      # any unexpected failure from here on removes what this run wrote
if [ "$RESUME" = 0 ]; then
  mkdir -p "$S/code" "$S/state"
  git -C "$REPO" archive "$COMMIT" | tar -x -C "$S/code"
  echo "$COMMIT" > "$S/CODE_COMMIT"
  # the training venv, as chain_v95a's and chain_moe1's code; a snapshot that carries envs/train/.venv (e.g. a committed
  # symlink) is refused: 'ln -s' onto a symlink to a directory would write a link inside the main checkout's venv
  if [ -e "$S/code/envs/train/.venv" ] || [ -L "$S/code/envs/train/.venv" ]; then
    fail "the snapshot of $COMMIT carries envs/train/.venv (never commit it: .gitignore)"
  fi
  ln -sT "$TRAIN_VENV" "$S/code/envs/train/.venv" || fail "could not link the training venv into $S/code"
fi
if [ "$KIND" = xu ] && [ "${XU_BASIS:-}" = written ]; then   # the written answers as committed at COMMIT (the gate decides)
  for q in Q1 Q2 Q3; do
    grep -qx "$q=yes" "$S/code/tools/moe/RULE_STATUS.txt" 2>/dev/null \
      || fail "XU_BASIS=written: tools/moe/RULE_STATUS.txt at $COMMIT does not say $q=yes (X_U seeds on the written basis need Q1-Q3 answered yes in writing)"
  done
fi
if [ "$TESTMODE" = 1 ] && [ "${MAKE_MOE_X_SKIP_SYNC:-0}" = 1 ]; then
  PYRUN=(env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= uv run --project "$PYPROJ" --no-sync --quiet python)
elif [ "$RESUME" = 1 ]; then
  PYRUN=(env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= uv run --no-sync --quiet python)      # the stage's synced snapshot
else
  ( cd "$S/code" && unset VIRTUAL_ENV && uv sync --frozen --quiet ) || fail "uv sync --frozen in $S/code failed"
  PYRUN=(env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= uv run --no-sync --quiet python)
fi
case $MODE in
  moe_heal) WANT=$'--freeze_vit\ntrue\n--freeze_aligner\ntrue\n--freeze_parameters_ratio\n1\n--trainable_parameters_regex\n^model\\.language_model\\.layers\\.[0-9]+\\.mlp\\.(experts\\.gate_up_proj|gate\\.weight|shared_expert\\.(gate_proj|up_proj)\\.weight)$' ;;
  moe_nonrouted) WANT=$'--freeze_vit\nfalse\n--freeze_aligner\nfalse\n--vit_lr\n2e-6\n--aligner_lr\n1e-5\n--freeze_parameters_regex\n\\.mlp\\.experts\\.' ;;
esac
GOT=$(cd "$S/code" && env -i PATH="$PATH" TRAINABLE="$MODE" bash -c 'set -e; source train/trainable_args.sh; printf "%s\n" "${TRAINABLE_ARGS[@]}"') \
  || fail "train/trainable_args.sh at $COMMIT has no TRAINABLE=$MODE"
[ "$GOT" = "$WANT" ] || fail "TRAINABLE=$MODE at $COMMIT gives other arguments than the reviewed ones: $(echo $GOT)"
for want in 'MAX_STEPS=${8:--1}' '"${@:9}"' '${MODEL_TYPE:+--model_type "$MODEL_TYPE"}' 'SAVE_STEPS=${SAVE_STEPS:-1000}' \
            '--packing true --padding_free true --max_length 16384' '--seed "${SEED:-42}" --data_seed "${DATA_SEED:-42}"' \
            'source train/trainable_args.sh' '"${TRAINABLE_ARGS[@]}" --learning_rate "$LR"'; do
  grep -qF -- "$want" "$S/code/train/sft.sh" || fail "train/sft.sh at $COMMIT lacks: $want"
done
for f in tools/moe/export_run.sh tools/moe/verify_export.py tools/moe/moe_checks.py tools/moe/d1_delete_checkpoint.sh \
         tools/moe/gpus36.sh; do
  [ -s "$S/code/$f" ] || fail "$f missing at $COMMIT"
done
# task B1's export_run.sh: positional <checkpoint> <export dir> <sibling>, the EXPECT_* and EXPORT_LOG variables, the
# <export dir>_verify.json record and its EXPORT-VERIFIED line (the chain relies on exactly these)
for want in 'CK=${1:-' 'OUT=${2:-' 'SIB=${3:-' 'EXPECT_EXPERTS' 'EXPECT_TOPK' 'EXPECT_TOTAL' 'EXPECT_ACTIVE' \
            'LOG=${EXPORT_LOG:-' 'VJ=${OUT}_verify.json' 'EXPORT-VERIFIED' 'mv "$PART" "$OUT"'; do
  grep -qF -- "$want" "$S/code/tools/moe/export_run.sh" \
    || fail "tools/moe/export_run.sh at $COMMIT lacks '$want' (its interface changed: review this generator)"
done
bash -n "$S/code/tools/moe/export_run.sh" || fail "tools/moe/export_run.sh at $COMMIT does not parse"
if [ "$KIND" = heal ]; then
  CHK=$(cd "$S/code" && "${PYRUN[@]}" -m tools.moe.moe_checks check-dir "$PD" --experts "$E" --total "$TOTAL" \
        --require-tokenizer ${MAKE_MOE_X_GEOMETRY:+--geometry "$MAKE_MOE_X_GEOMETRY"} 2>&1) \
    || fail "PRUNED_DIR $PD is not a 72-expert, untrimmed Qwen3.6-35B-A3B model: $(printf '%s' "$CHK" | tr '\n' ' ' | cut -c1-600)"
fi

# --- the chain --------------------------------------------------------------------------------------------------------
TPL=$S/chain.template
cat > "$TPL" <<'CHAIN_TEMPLATE_EOF'
#!/bin/bash
# GENERATED @GEN_TIME@ by tools/moe/make_chain_moe.sh (branch moe-route, code @COMMIT@) for the Track-3 MoE route of
# docs/overhaul_addendum_moe_2026-12-20.md, approved by the user on 2026-12-20 09:35 CET ("approve all the decisions in
# the addendum": U3/E7 GPUs 3-6; U4 with D-1, D-2 and the cutoffs; E10 one MoE training job at a time).
# ONE MoE training stage, @TAG@: run @R@
#   train/sft.sh "@MODEL@" 3,4,5,6 <sft/v94> @R@ 2 @LR@ zero3 -1 --router_aux_loss_coef 0.001
#   with @STAGE_ENV@
#   (2 epochs, ZeRO-3, packing 16k, LR @LR@, SEED = DATA_SEED = @SEED@, saves every @SAVE@ steps, about hourly);
#   data sft/v94 (@D_ROWS@ rows, sha256 @D_SHA@); HF_HUB_OFFLINE=1. @RECIPE_NOTE@.
#   Basis: @BASIS@
# Launch only when, on 3 checks a minute apart, all of these hold; until then it waits (polling every 2 min, logging
# every 30 min) and gives up at its latest start @LATEST_ISO@ (@LATEST_REASON@):
#   - the MoE training lock @MOE_LOCK@ is ours (one MoE training job at a time, E10(i); its training processes
#     inherit the lock, so it stays held while they run);
#   - GPUs 3-6 hold our reservation (@RES_PID@; tools/moe/gpus36.sh take) and no other process;
#   - D-1: no other Track-3 MoE checkpoint on disk (ckpt/sft_t3_*q36moe*/v*/checkpoint-*, this run's own excluded:
#     a resume starts from it; the Track-2 X is guarded by the MoE lock and D-2) and no other MoE training process;
#   - D-2: /home free in GB (df -B1) - @PEAK_GB@ (this stage's save peak) - the pinned plan reserve (450 before Sun 20
#     14:00, 380 to Mon 21 00:00, 280 to Mon 21 12:00, 185 to Tue 22 00:00, 95 to Tue 22 08:00, then 40) >= 300;
#   - E10(ii): >= @E10_GIB@ GiB free (df -BG).
#   It deletes nothing (D-2's deletions of exported plan optimizer folders are the coordinator's, before the launch).
# After training: complete when the newest logging.jsonl ends with global_step == max_steps, the last checkpoint is at
#   that step and every loss is finite; sft.sh's fp32_from_zero epilogue may fail on Qwen3.6's BF16 GDN tensors (exit
#   code logged, not used). Then task B1's tools/moe/export_run.sh from the code snapshot: the last checkpoint ->
#   $C/@R@/export, sibling Qwen/Qwen3.6-35B-A3B, verified by tools/moe/verify_export.py with EXPECT_EXPERTS=@E@
#   EXPECT_TOPK=8 EXPECT_TOTAL=@TOTAL@ EXPECT_ACTIVE=@ACTIVE@ (record $C/@R@/export_verify.json, which must say ok).
#   An export verified after K3 (Tue 2026-12-22 12:00 CET) does not count (state/exported_after_K3).
#   D-1 is the coordinator's separate command: tools/moe/d1_delete_checkpoint.sh @R@ --confirm @R@
# Helper functions log ... data_ok are verbatim from scratch/coordinator/chain_v95a/chain_v95a.sh (sha256 @V95A_SHA@),
# losses_ok from chain_v95b.sh (sha256 @V95B_SHA@); helper block sha256 @HELPERS_SHA256@.
# Start: nohup setsid bash @S@/@CHAIN@.sh > @L@/@CHAIN@.outer.log 2>&1 < /dev/null &
# Never edit this file while it runs (bash reads it incrementally).
set -u
umask 077
S=@S@
CODE=$S/code
ST=$S/state
L=@L@
C=@C@
D=@D@
GO=@GO@
D_ROWS=@D_ROWS@
D_SHA=@D_SHA@
CL=$L/@CHAIN@.log
DONE=$C/@CHAIN@.DONE
FAILED=$C/@CHAIN@.FAILED
TAG=@TAG@
R=@R@
MODEL=@MODEL@
MODEL_DIR=@MODEL_DIR@
MODEL_PINS="@MODEL_PINS@"
REFS=@REFS@
REFS_WANT=@REFS_WANT@
RESUME_FROM=@RESUME_FROM@
LATEST_START=@LATEST@
LATEST_REASON="@LATEST_REASON@"
K3=@K3@
PEAK_GB=@PEAK_GB@
E10_GIB=@E10_GIB@
RES_PID=@RES_PID@
MOE_LOCK=@MOE_LOCK@
T_SUN14=@T_SUN14@; T_MON00=@T_MON00@; T_MON12=@T_MON12@; T_TUE00=@T_TUE00@; T_TUE08=@T_TUE08@
POLL_S=@POLL_S@
CONFIRM_S=@CONFIRM_S@
# one CPU thread per library (was 4): a per-expert MoE checkpoint is stacked on load with OpenMP threads, after which the
# forked datasets.map workers deadlock in the image processor (MS1 smoke hangs of 2026-12-20; a smoke with 1 thread passed)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
export TMPDIR=/home/prachh/work/tmp HF_HOME=/home/prachh/work/cache/huggingface HF_HUB_OFFLINE=1
unset VIRTUAL_ENV TRAINABLE SEED DATA_SEED MODEL_TYPE SAVE_STEPS TEMPLATE; export CUDA_VISIBLE_DEVICES=   # sft.sh pins GPUs

# ---- verbatim helpers (begin) ----
@HELPERS@
# ---- verbatim helpers (end) ----

# ---- added for the MoE route (tools/moe/make_chain_moe.sh) ----------------------------------------------------------
now() { if [ "${MOE_CHAIN_TEST:-0}" = 1 ] && [ -n "${MOE_CHAIN_TEST_NOW:-}" ]; then echo "$MOE_CHAIN_TEST_NOW"; else date +%s; fi; }
before_latest() { [ "$(now)" -lt "$LATEST_START" ]; }
cmd_of() { tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null | cut -c1-120; }
# GPUs 3-6 ready: our reservation (gpus36.sh take) on each of them and no other compute process; else the reason.
# Fails closed: no answer from nvidia-smi is not ready.
gpus36_ready() {
  local map apps rp n=0 bad="" u p g
  map=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>/dev/null | awk -F', ' '$1>=3 && $1<=6 {print $1" "$2}')
  [ "$(printf '%s\n' "$map" | grep -c .)" = 4 ] || { echo "nvidia-smi did not list GPUs 3-6"; return 1; }
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null) \
    || { echo "nvidia-smi --query-compute-apps failed"; return 1; }
  rp=$(tr -dc 0-9 < "$RES_PID" 2>/dev/null)
  if [ -z "$rp" ] || ! kill -0 "$rp" 2>/dev/null || ! tr '\0' ' ' < "/proc/$rp/cmdline" 2>/dev/null | grep -q -- '--mmbu-moe-reservation'; then
    echo "our reservation is not running ($RES_PID: '${rp:-none}'; the coordinator runs tools/moe/gpus36.sh take)"; return 1
  fi
  while IFS=', ' read -r u p; do
    [ -n "$u" ] && [ -n "$p" ] || continue
    g=$(printf '%s\n' "$map" | awk -v u="$u" '$2==u {print $1}')
    [ -n "$g" ] || continue
    if [ "$p" = "$rp" ]; then n=$((n + 1)); else bad="$bad $g:$p($(cmd_of "$p"))"; fi
  done <<< "$apps"
  [ -z "$bad" ] || { echo "other processes on GPUs 3-6:$bad"; return 1; }
  [ "$n" = 4 ] || { echo "our reservation (pid $rp) is on $n of GPUs 3-6"; return 1; }
  bad=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null \
        | awk -F', ' '$1>=3 && $1<=6 && ($2 == "" || $2 >= 2048) {printf "%s:%sMiB ", $1, $2}')
  [ "$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null | awk -F', ' '$1>=3 && $1<=6' | grep -c .)" = 4 ] \
    || { echo "nvidia-smi did not report the memory of GPUs 3-6"; return 1; }
  [ -z "$bad" ] || { echo "GPUs 3-6 hold >= 2,048 MiB beyond what a listed process explains: $bad"; return 1; }
  echo "GPUs 3-6: only our reservation (pid $rp)"
}
gpus36_ready3() { local k; for k in 1 2 3; do gpus36_ready > /dev/null || return 1; [ $k -lt 3 ] && sleep "$CONFIRM_S"; done; return 0; }
plan_reserve_gb() {   # D-2's plan reserve (GB) at epoch $1 (addendum 1.5, pinned)
  if [ "$1" -lt "$T_SUN14" ]; then echo 450; elif [ "$1" -lt "$T_MON00" ]; then echo 380
  elif [ "$1" -lt "$T_MON12" ]; then echo 280; elif [ "$1" -lt "$T_TUE00" ]; then echo 185
  elif [ "$1" -lt "$T_TUE08" ]; then echo 95; else echo 40; fi
}
d2_check() {   # D-2 (GB) and E10(ii) (GiB); prints the margin, or the reason
  local fb fg r m
  fb=$(df -B1 --output=avail /home | tail -1 | tr -dc 0-9); fg=$(free_gb)
  [ -n "$fb" ] && [ -n "$fg" ] || { echo "df failed"; return 1; }
  r=$(plan_reserve_gb "$(now)"); m=$(( fb / 1000000000 - PEAK_GB - r ))
  [ "$m" -ge 300 ] || { echo "D-2: /home free $((fb / 1000000000)) GB - save peak $PEAK_GB - plan reserve $r = $m GB < 300"; return 1; }
  [ "$fg" -ge "$E10_GIB" ] || { echo "E10(ii): /home free $fg GiB < $E10_GIB GiB"; return 1; }
  echo "D-2 margin $((m - 300)) GB (free $((fb / 1000000000)) GB, peak $PEAK_GB, plan reserve $r); E10(ii) $fg GiB"
}
other_moe() {   # D-1 and E10(i): another Track-3 MoE checkpoint on disk (not this run's), or another MoE training process
  local ck pr
  ck=$(ls -d "$C"/sft_t3_*q36moe*/v*/checkpoint-* 2>/dev/null | grep -v "^$C/$R/" | tr '\n' ' ')
  pr=$(pgrep -f "output_dir $C/sft_[^ ]*q36moe" | tr '\n' ' ')
  [ -z "$ck$pr" ] || { echo "D-1/E10(i): other MoE checkpoints [${ck% }] or MoE training processes [${pr% }]"; return 1; }
  echo "no other MoE checkpoint or training process"
}
model_ok() {   # the model files as pinned at generation (and, for the Hub base, refs/main)
  local kv f want got
  for kv in $MODEL_PINS; do
    f=${kv%%=*}; want=${kv#*=}
    got=$(sha256sum "$MODEL_DIR/$f" 2>/dev/null | cut -d' ' -f1)
    [ "$got" = "$want" ] || { echo "$MODEL_DIR/$f sha256 ${got:-missing} != $want"; return 1; }
  done
  if [ -n "$REFS" ] && [ "$(cat "$REFS" 2>/dev/null)" != "$REFS_WANT" ]; then echo "$REFS != $REFS_WANT"; return 1; fi
  echo "model files as pinned"
}
# the export's verification record (tools/moe/verify_export.py via export_run.sh) says ok: true at its top level
verify_ok() {
  ( cd "$CODE" && uv run --quiet --no-sync python -I -c "
import json, sys
sys.exit(0 if json.load(open(sys.argv[1])).get('ok') is True else 1)" "$1" ) 2>/dev/null
}
# chain_v95a's trained_ok without its fp32_overrides condition (the header): steps complete, last checkpoint at the end
moe_trained_ok() {
  local vd lj gs last
  vd=$(ls -d "$C/$R"/v*/ 2>/dev/null | sort -V | tail -1); [ -n "$vd" ] || { echo "no run directory"; return 1; }
  lj=${vd%/}/logging.jsonl; [ -f "$lj" ] || { echo "no $lj"; return 1; }
  gs=$(grep '^{"train_runtime"' "$lj" | tail -1 | grep -oE '"global_step/max_steps": "[0-9]+/[0-9]+"' | grep -oE '[0-9]+/[0-9]+')
  [ -n "$gs" ] && [ "${gs%/*}" = "${gs#*/}" ] || { echo "no final summary with global_step == max_steps (${gs:-none})"; return 1; }
  last=$(last_ckpt "$R")
  [ -n "$last" ] && [ "${last##*-}" = "${gs%/*}" ] || { echo "last checkpoint ${last:-none} is not at step ${gs%/*}"; return 1; }
  echo "steps $gs, checkpoint $last"
}
wait_launch_moe() {
  local last=0 why="" w
  while :; do
    before_latest || { note_fail "$TAG: not launched by its latest start $(date -d "@$LATEST_START" -Is) ($LATEST_REASON); last reason: ${why:-none}"; return 1; }
    why=""
    flock -n 9 || why="the MoE training lock $MOE_LOCK is held by another stage"
    if [ -z "$why" ]; then w=$(other_moe) || why=$w; fi
    if [ -z "$why" ]; then w=$(gpus36_ready) || why=$w; fi
    if [ -z "$why" ]; then w=$(d2_check) || why=$w; fi
    if [ -z "$why" ]; then
      if gpus36_ready3 && w=$(d2_check) && other_moe > /dev/null && before_latest; then
        log "$TAG: launch conditions hold: $w"; return 0
      fi
      why="GPUs 3-6, D-1 or D-2 changed during the 3 checks a minute apart, or the latest start passed"
    fi
    if [ $(( $(date +%s) - last )) -ge 1800 ]; then log "$TAG: waiting: $why"; last=$(date +%s); fi
    sleep "$POLL_S"
  done
}

if [ "${MOE_CHAIN_TEST:-0}" = 1 ]; then return 0 2>/dev/null || exit 0; fi

finish_signal() {
  { echo "$TAG chain FAILED $(date -Is): the driver (pid $$) received a signal; a training process it started may still run"
    cat "$ST/failures" 2>/dev/null; } > "$FAILED"
  log "CHAIN-MOE-$TAG-FAILED (signal)"; exit 1
}
fail_end() {
  note_fail "$TAG: $*"
  { echo "$TAG chain FAILED $(date -Is): $*"; cat "$ST/failures" 2>/dev/null; } > "$FAILED"
  log "CHAIN-MOE-$TAG-FAILED"; exit 1
}
trap finish_signal TERM INT

mkdir -p "$ST"
log "chain @CHAIN@ started (MoE addendum, approved 2026-12-20 09:35 CET; driver pid $$, code $CODE at $(cat "$S/CODE_COMMIT"))${RESUME_FROM:+; the one RESUME of the failed stage from $RESUME_FROM}"
if [ -z "$RESUME_FROM" ]; then
  for f in "$DONE" "$FAILED" "$C/$R" "$ST/failures" "$ST/launched"; do
    if [ -e "$f" ]; then log "ABORT: $f exists (earlier attempt?)"; echo "$TAG chain not started: $f exists" > "$FAILED.start_refused"; exit 1; fi
  done
else
  for f in "$DONE" "$ST/resumed" "$FAILED.before_resume"; do
    if [ -e "$f" ]; then log "ABORT: $f exists (one resume per failed stage)"; echo "$TAG resume not started: $f exists" > "$FAILED.resume_refused"; exit 1; fi
  done
  if [ ! -e "$FAILED" ] || [ ! -d "$RESUME_FROM" ]; then
    log "ABORT: resume needs $FAILED and the checkpoint $RESUME_FROM"; echo "$TAG resume not started: no FAILED marker or no checkpoint" > "$FAILED.resume_refused"; exit 1
  fi
  touch "$ST/resumed"; mv "$FAILED" "$FAILED.before_resume"; mv "$ST/failures" "$ST/failures.before_resume" 2>/dev/null
fi
exec 9>> "$MOE_LOCK"
why=$(data_ok) || fail_end "frozen v9.4 data check failed: $why"
why=$(model_ok) || fail_end "model check failed: $why"
log "$TAG: v94 data ok ($D_ROWS rows, sha256 $D_SHA); $why ($MODEL); waiting for the launch conditions"
wait_launch_moe || fail_end "not launched (see the log)"
why=$(data_ok) || fail_end "frozen v9.4 data check failed: $why"
why=$(model_ok) || fail_end "model check failed: $why"
before_latest || fail_end "the latest start $(date -d "@$LATEST_START" -Is) passed before the launch ($LATEST_REASON)"
if [ -n "$RESUME_FROM" ]; then
  [ -d "$RESUME_FROM" ] || fail_end "the checkpoint to resume from, $RESUME_FROM, is gone"
  for f in "$L/sft_$R.log" "$L/sft_$R.outer.log"; do [ -f "$f" ] && cp -p "$f" "${f%.log}.before_resume.log"; done
fi
log "$TAG: launching $R on GPUs 3,4,5,6 (nvidia-smi: $(gpu_line 3 4 5 6); /home free $(free_gb) GiB)${RESUME_FROM:+ resuming from $RESUME_FROM}"
touch "$ST/launched"
( cd "$CODE" && export @STAGE_ENV@ \
    && exec train/sft.sh "$MODEL" 3,4,5,6 "$D" "$R" 2 @LR@ zero3 -1 --router_aux_loss_coef 0.001 ${RESUME_FROM:+--resume_from_checkpoint "$RESUME_FROM"} ) > "$L/sft_$R.outer.log" 2>&1 &
p=$!; echo "$p" > "$ST/train_pid"; log "$TAG: train/sft.sh pid $p (log $L/sft_$R.log)"
wait $p; rc=$?
log "$TAG: train/sft.sh exit $rc (its fp32_from_zero epilogue may fail on Qwen3.6's BF16 GDN tensors; training is judged below)"
why=$(moe_trained_ok) || fail_end "training of $R did not complete: $why ($L/sft_$R.log)"
losses_ok "$R" || fail_end "a non-finite loss or grad_norm, or a final train_loss outside (0, 20), in $R's logging.jsonl"
touch "$ST/trained"; log "$TAG: trained: $why"
ck=$(last_ckpt "$R")
log "$TAG: exporting $ck with tools/moe/export_run.sh (task B1; log $L/export_$R.log)"
if ( cd "$CODE" && export EXPECT_EXPERTS=@E@ EXPECT_TOPK=8 EXPECT_TOTAL=@TOTAL@ EXPECT_ACTIVE=@ACTIVE@ EXPORT_LOG="$L/export_$R.log" \
       && exec tools/moe/export_run.sh "$ck" "$C/$R/export" Qwen/Qwen3.6-35B-A3B ) > "$L/export_$R.outer.log" 2>&1 \
   && verify_ok "$C/$R/export_verify.json"; then
  if [ "$(now)" -le "$K3" ]; then
    touch "$ST/exported"; log "MOE-$TAG-EXPORTED: $C/$R/export verified ($C/$R/export_verify.json)"
  else
    touch "$ST/exported_after_K3"; log "$TAG: export verified after K3 (Tue 2026-12-22 12:00 CET): it does not count (addendum 4)"
  fi
else
  fail_end "export or its verification failed ($L/export_$R.log, $C/$R/export_verify.json); the checkpoint stays"
fi
{ echo "$TAG chain DONE $(date -Is)"
  echo "$R: export $C/$R/export, verified ($C/$R/export_verify.json)$( [ -f "$ST/exported_after_K3" ] && echo "; after K3: does not count")"
  echo "checkpoint $(last_ckpt "$R") stays until the coordinator runs D-1: tools/moe/d1_delete_checkpoint.sh $R --confirm $R"
} > "$DONE"
log "CHAIN-MOE-$TAG-DONE"
CHAIN_TEMPLATE_EOF
HF=$S/helpers.block
printf '%s\n' "$HELPERS" > "$HF"
GEN_TIME=$(date -Is)
( cd "$S/code" && "${PYRUN[@]}" -I -c "
import re, sys
tpl, hf, out = sys.argv[1], sys.argv[2], sys.argv[3]
vals = dict(a.split('=', 1) for a in sys.argv[4:])
t = open(tpl).read()
if t.count('@HELPERS@') != 1:
    sys.exit('template: @HELPERS@ not once')
t = t.replace('@HELPERS@', open(hf).read().rstrip('\n'))
for k, v in vals.items():
    t = t.replace('@' + k + '@', v)
left = re.findall(r'@[A-Z0-9_]+@', t)
if left:
    sys.exit('template placeholders left: %s' % sorted(set(left)))
open(out, 'x').write(t)
" "$TPL" "$HF" "$G" "GEN_TIME=$GEN_TIME" "COMMIT=$COMMIT" "TAG=$TAG" "R=$R" "MODEL=$MODEL" "MODEL_DIR=$MODEL_DIR" \
  "MODEL_PINS=$MODEL_PINS" "REFS=$REFS" "REFS_WANT=$REFS_WANT" "RESUME_FROM=$RESUME_FROM" "LR=$LR" "STAGE_ENV=$STAGE_ENV" "SEED=$SEED" \
  "SAVE=$SAVE" "D_ROWS=$D_ROWS" "D_SHA=$D_SHA" "RECIPE_NOTE=$RECIPE_NOTE" "BASIS=$BASIS" "LATEST_ISO=$LATEST_ISO" \
  "LATEST_REASON=$LATEST_REASON" "LATEST=$LATEST" "MOE_LOCK=$MOE_LOCK" "RES_PID=$RES_PID" "PEAK_GB=$PEAK_GB" \
  "E10_GIB=$E10_GIB" "ACTIVE=$ACTIVE" "E=$E" "TOTAL=$TOTAL" "V95A_SHA=$V95A_SHA" "V95B_SHA=$V95B_SHA" \
  "HELPERS_SHA256=$HELPERS_SHA256" "S=$S" "L=$L" "C=$C" "D=$D" "GO=$GO" "CHAIN=$CHAIN" "K3=$K3" \
  "T_SUN14=$T_SUN14" "T_MON00=$T_MON00" "T_MON12=$T_MON12" "T_TUE00=$T_TUE00" "T_TUE08=$T_TUE08" \
  "POLL_S=$POLL_S" "CONFIRM_S=$CONFIRM_S" ) \
  || fail "template substitution failed"
rm -f "$TPL" "$HF"
bash -n "$G" || fail "the generated chain does not parse"
[ "$(awk '/^# ---- verbatim helpers \(begin\) ----$/{p=1; next} /^# ---- verbatim helpers \(end\) ----$/{p=0} p' "$G" | sha256sum | cut -d' ' -f1)" = "$HELPERS_SHA256" ] \
  || fail "the helper block in $G is not the verbatim one"
for want in "D=$D" "GO=$GO" "D_ROWS=$D_ROWS" "D_SHA=$D_SHA" "R=$R" "MODEL=$MODEL" "LATEST_START=$LATEST" "K3=$K3" \
            "PEAK_GB=$PEAK_GB" "E10_GIB=$E10_GIB" "RES_PID=$RES_PID" "MOE_LOCK=$MOE_LOCK" "POLL_S=$POLL_S" \
            "CONFIRM_S=$CONFIRM_S" \
            "export TMPDIR=/home/prachh/work/tmp HF_HOME=/home/prachh/work/cache/huggingface HF_HUB_OFFLINE=1" \
            "unset VIRTUAL_ENV TRAINABLE SEED DATA_SEED MODEL_TYPE SAVE_STEPS TEMPLATE; export CUDA_VISIBLE_DEVICES=   # sft.sh pins GPUs" \
            "( cd \"\$CODE\" && export $STAGE_ENV \\" \
            "    && exec train/sft.sh \"\$MODEL\" 3,4,5,6 \"\$D\" \"\$R\" 2 $LR zero3 -1 --router_aux_loss_coef 0.001 \${RESUME_FROM:+--resume_from_checkpoint \"\$RESUME_FROM\"} ) > \"\$L/sft_\$R.outer.log\" 2>&1 &" \
            "RESUME_FROM=$RESUME_FROM" \
            "export EXPECT_EXPERTS=$E EXPECT_TOPK=$TOPK EXPECT_TOTAL=$TOTAL EXPECT_ACTIVE=$ACTIVE EXPORT_LOG=\"\$L/export_\$R.log\" \\" \
            "       && exec tools/moe/export_run.sh \"\$ck\" \"\$C/\$R/export\" $BASE_ID ) > \"\$L/export_\$R.outer.log\" 2>&1 \\" \
            "   && verify_ok \"\$C/\$R/export_verify.json\"; then" \
            'exec 9>> "$MOE_LOCK"' '    flock -n 9 || why="the MoE training lock $MOE_LOCK is held by another stage"'; do
  [ "$(grep -cF -- "$want" "$G")" = 1 ] || fail "the generated chain lacks (or repeats): $want"
done
grep -qE '^[^#]*(\brm |sft/v95|CUDA_VISIBLE_DEVICES=[0-9])' "$G" && fail "the chain deletes, names sft/v95 or pins a GPU outside sft.sh"
[ "$(grep -c -- '--resume_from_checkpoint' "$G")" = 1 ] || fail "--resume_from_checkpoint appears other than in the launch line"
[ "$(grep -c '3,4,5,6' "$G")" = 3 ] || fail "GPUs 3,4,5,6 appear other than in the launch and its log lines"
chmod 0400 "$G"
PINS_OUT=$S/PINS; [ "$RESUME" = 1 ] && PINS_OUT=$S/PINS_resume
{ echo "KIND=$KIND"; echo "SEED=$SEED"; echo "TAG=$TAG"; echo "R=$R"; echo "MODEL=$MODEL"; echo "MODEL_DIR=$MODEL_DIR"
  echo "MODEL_PINS=$MODEL_PINS"; echo "COMMIT=$COMMIT"; echo "TRAINABLE=$MODE"; echo "LR=$LR"; echo "SAVE_STEPS=$SAVE"
  echo "EXPORT=tools/moe/export_run.sh <last checkpoint> $C/$R/export $BASE_ID"; echo "EXPERTS=$E"; echo "TOPK=$TOPK"
  echo "TOTAL=$TOTAL"; echo "ACTIVE=$ACTIVE"; echo "PEAK_GB=$PEAK_GB"
  echo "LATEST_START=$LATEST_ISO"; echo "LATEST_REASON=$LATEST_REASON"; echo "BASIS=$BASIS"; echo "RECIPE_NOTE=$RECIPE_NOTE"
  [ -z "$RESUME_FROM" ] || echo "RESUME_FROM=$RESUME_FROM"
  echo "CHAIN_SHA256=$(sha256sum "$G" | cut -d' ' -f1)"; echo "GENERATED=$GEN_TIME"; } > "$PINS_OUT"
chmod 0400 "$PINS_OUT"
trap - ERR
echo "chain written: $G (0400; sha256 $(sha256sum "$G" | cut -d' ' -f1); code $COMMIT; run $R; latest start $LATEST_ISO)"
echo "now: /home free $(df -BG --output=avail /home | tail -1 | tr -dc 0-9) GiB; other MoE checkpoints: $(ls -d "$C"/sft_*q36moe*/v*/checkpoint-* 2>/dev/null | tr '\n' ' ')"
echo "GPUs 3-6 must be taken first (coordinator): tools/moe/gpus36.sh take '$TAG'   (E7: about 3 h before the launch)"
echo "start: nohup setsid bash $G >> $L/$CHAIN.outer.log 2>&1 < /dev/null &"
