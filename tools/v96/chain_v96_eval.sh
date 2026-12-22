#!/bin/bash
# V96 scoring job of the new-data wave v9.6a (docs/overhaul_addendum_newdata_2026-12-21.md section 5, NA-12, NA-14, NA-15;
# tools/v96/INTERFACES.md section 6). Adapted from tools/v95/chain_v95_eval.sh on 2026-12-22, before any v9.6a row, model
# or statistic existed. It makes the predictions and judge verdicts that tools/v96/n_gate.py reads, builds N3's soups
# (CPU), calls the gate, and takes each candidate's ONE dev look only when the gate's prelook authorized it. It never
# prints or reads a score: of the gate's records it reads .status, of X's records .status through v96_x_state.
#
# The coordinator copies it to $C/jobs/chain_v96_eval.sh and pins that copy (EVAL_JOB). Run the copy detached; never edit
# it while it runs (bash reads scripts incrementally).
#   nohup setsid bash $C/jobs/chain_v96_eval.sh comparators|n2|n3 \
#       > /home/prachh/work/mmbu/logs/chain_v96_eval_<mode>.outer.log 2>&1 < /dev/null &
#   comparators  F1 on ext7 and M1, rc5 T3 on ext7, rc5 T2 on ext7 and M1, judged -> state/COMPARATORS_DONE. Needs every
#                stage-2 pin but OOD_V3. Then their ood_v3 part once OOD_V3 is filled (ABSENT: nothing to score) ->
#                state/COMPARATORS_OOD_DONE. With X PASSED the two Track-3 models are skipped (nothing reads them).
#   n2           waits for all pins and the gate's plan (the export); all sets; judge; N2_SCORED; prelook, look, final.
#   n3           waits for all pins; scores each run as it is exported (MSV-ID and proxy); at the plan's GO builds the
#                shipped soup and the sub-soup of exactly the runs the plan names and scores them; N3_SCORED; prelook,
#                look, final.
# Exit: 0 decided (or comparators done), 1 failed, 2 refused, 3 ABANDONED without scoring, 4 STOP file.
# Log: $L/chain_v96_eval.log, all modes, '<iso time> [<mode>] <text>'. One instance per mode (flock).
#
# Restartable: complete predictions, soups and judged prompts are reused, nothing is overwritten. A stage gets two attempts
# in all, over every restart: state/<stage>_started is written when it launches, state/<stage>_resumed before the second
# attempt; after that it is FAILED (state/<stage>_done: it succeeded). A dev look is never repeated.
# Pins: before every stage PINS.txt must be the committed file, hold no TO_FILL (comparators: but OOD_V3) and its last
# line in V96_PINS_CHECKED.txt must be a PASS; the job HOLDS until that is true, so no N export is scored before. Changed code is refused.
# GPUs: comparators 0 then 1; n2 and n3 1, 2, 7, 0; the functions of tools/v96/v96_gpu.sh; 1, 2 and 7 only once N2's
# training has ended (NA-12 puts N2 first). A process this job did not start is never touched.
# Time limits: a prediction or judge run that takes more than an hour (STAGE_MAX), or still runs once CUTOFF_N2 (mode n2) or
# UPLOAD_LATEST has passed, is ended: this job's own process group only. The dev look has no such limit (INTERFACES, OP15).
# X PASSED: mode n3 stops its own running stage and has the gate record ABANDONED from X's status alone.
# STOP ($E/state/STOP): ends the job before its next stage; a running stage is finished first.
# Judge folders: T_<time>_<tag> while a stage runs, S_... only once its verdicts are complete, X_... if it failed.
# Dev: this job never opens dev data. logs/eval_dev_<run>@cf3445ebef35.log and logs/dev_scores/<run>* are for the gate's
# final phase only. $L/chain_v96_eval_<mode>_gate.out holds the gate's own output: nobody reads it before the decision.
# TEST mode (tests/test_v96_chain_eval.py; INTERFACES section 9): V96_TEST=1 V96_TEST_ROOT=<folder under
# /home/prachh/work/tmp/>: W, MAIN and ND move there, <root>/bin (stubs) leads PATH, V96_TEST_NOW or <root>/NOW is the time.
set -uo pipefail
umask 077
export GIT_OPTIONAL_LOCKS=0 TMPDIR=/home/prachh/work/tmp
MODE=${1:-}
W=/home/prachh/work/mmbu; MAIN=/home/prachh/v/mmbu; ND=$MAIN/.claude/worktrees/newdata-v96
TEST=0
refuse() { echo "chain_v96_eval.sh: $*" >&2; exit 2; }
if [ "${V96_TEST:-}" = 1 ]; then
  TEST=1; W=$(realpath -m "${V96_TEST_ROOT:-/}"); MAIN=$W/main; ND=$W/nd
  case $W in /home/prachh/work/tmp/?*) ;; *) refuse "V96_TEST_ROOT must lie under /home/prachh/work/tmp/" ;; esac
  for x in uv nvidia-smi sleep pgrep; do [ -x "$W/bin/$x" ] || refuse "TEST mode without the stub $W/bin/$x"; done
  for x in logs ckpt eval_v96 msv scratch/coordinator scratch/v96_prep main nd; do
    case $(realpath -m "$W/$x") in "$W"/*) ;; *) refuse "TEST: $W/$x leaves the test root" ;; esac
  done
  export PATH="$W/bin:$PATH"
elif [ -n "$(compgen -v V96_TEST_)" ]; then
  refuse "V96_TEST_* is set without V96_TEST=1"
fi
L=$W/logs; E=$W/eval_v96; P=$W/scratch/v96_prep; C=$W/scratch/coordinator; CK=$W/ckpt
JD=$E/judge; GD=$E/gate; ST=$E/state
PINS=$ND/tools/v96/PINS.txt
CALLER=tools/v96/chain_v96_eval.sh
SNAP=cf3445ebef3544cb974ee48926554502da9efa38
LOG=$L/chain_v96_eval.log; GATE_OUT=$L/chain_v96_eval_${MODE}_gate.out
NOREAD="do not read logs/eval_dev_<run>@cf3445ebef35.log or logs/dev_scores/<run>*: only the gate's final phase does"
POLL=600
STAGE_MAX=3600      # seconds a prediction or judge run may take (V95's longest took 14 minutes, its non-thinking 9B stages up to 7)
PY=(env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python)

now_s() {
  if [ $TEST = 1 ]; then date -d "$(cat "$W/NOW" 2>/dev/null || echo "${V96_TEST_NOW:-now}")" +%s; else date +%s; fi
}
stamp() { date -d "@$(now_s)" "+$1"; }
log() { echo "$(stamp %Y-%m-%dT%H:%M:%S%:z) [$MODE] $*" >> "$LOG"; }
die() { local rc=$1; shift; log "ABORT: $* (stop and ask)"; exit "$rc"; }      # never call it in $( )
sha() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }
rows() { grep -c '[^[:space:]]' "$1" 2>/dev/null; }      # non-blank lines (eval.msv.read_items skips blank ones)
pin() { sed -n "s/^$1=//p" "$PINS" 2>/dev/null | head -1; }
pin_path() { pin "$1" | sed -n 's/^[0-9a-f]\{64\}  \(\/.*\)$/\1/p'; }
past() {   # now is after the pinned time; an unreadable pin counts as past (fails closed)
  local v t; v=$(pin "$1"); [ -n "$v" ] && t=$(date -d "$v" +%s 2>/dev/null) || return 0
  [ "$(now_s)" -gt "$t" ]
}
mark() {   # name: a marker under state/
  printf '{"at": "%s", "mode": "%s", "pid": %s%s}\n' "$(stamp %Y-%m-%dT%H:%M:%S%:z)" "$MODE" $$ \
    "$([ $TEST = 1 ] && echo ', "test": true')" > "$ST/$1"
}
gate() { ( cd "$ND" && "${PY[@]}" tools/v96/n_gate.py "$@" ); }
export_ok() { [ -f "$CK/$1/export/config.json" ] && grep -q '"ok": true' "$L/export_$1.log" 2>/dev/null; }

# --- copied unchanged from tools/v96/v96_gpu.sh (the test compares them) ---------------------------------------------
v96_x_state() {      # PASSED | DECIDED | DUE. Reads .status only. PASSED counts only in final.json
  local st=""
  if [ -s "$X_FINAL" ]; then st=$(jq -r '.status // empty' "$X_FINAL" 2>/dev/null)
  elif [ -s "$X_PRELOOK" ]; then st=$(jq -r '.status // empty' "$X_PRELOOK" 2>/dev/null); [ "$st" = PASSED ] && st=""; fi
  case $st in PASSED) echo PASSED ;; NOT_PASSED|DROPPED|NO_MOE|ABANDONED) echo DECIDED ;; *) echo DUE ;; esac
}
v96_x_running() {    # x_after_k3.sh, or score_moe.sh candidate|dryrun|decide, is alive (argv, not a pattern)
  local p a; for p in $(pgrep -f 'x_after_k3\.sh|score_moe\.sh' 2>/dev/null); do
    a=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null) || continue
    [[ $a =~ ^([^ ]*/)?(ba)?sh\ [^\ ]*(x_after_k3\.sh|score_moe\.sh\ (candidate|dryrun|decide))\  ]] && return 0
  done; return 1
}
v96_gpu0_open() { [ "$(v96_x_state)" != DUE ] && ! v96_x_running; }
v96_gpu_empty() {    # < 1000 MiB and no compute process
  local m u; m=$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -dc 0-9)
  u=$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader 2>/dev/null | tr -d ' ')
  [ -n "$m" ] && [ -n "$u" ] && [ "$m" -lt 1000 ] || return 1
  ! nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -qxF "$u"
}
V96_FDS=()
v96_gpus_drop() { local fd; for fd in "${V96_FDS[@]}"; do exec {fd}>&-; done; V96_FDS=(); }
v96_gpus_take() {    # g...: every lock of every GPU, then all empty 3 times a minute apart; 1 = nothing held
  local g f fd k; V96_FDS=()
  for g in "$@"; do
    case $g in 0) v96_gpu0_open || { v96_gpus_drop; return 1; } ;; 1|2|7) ;; *) v96_gpus_drop; return 1 ;; esac
    for f in "$W/eval_moe/locks/gpu$g.lock" "$W/eval_v95/locks/gpu$g.lock"; do   # opened read-only, if they exist
      [ -e "$f" ] || continue
      exec {fd}<"$f"; V96_FDS+=("$fd"); flock -n "$fd" || { v96_gpus_drop; return 1; }
    done
    exec {fd}>>"$W/eval_v96/locks/gpu$g.lock"; V96_FDS+=("$fd"); flock -n "$fd" || { v96_gpus_drop; return 1; }
  done
  for k in 1 2 3; do
    for g in "$@"; do v96_gpu_empty "$g" || { v96_gpus_drop; return 1; }; done
    if [ $k -lt 3 ]; then sleep 60; fi
  done
  return 0
}
# --- end of the copy ---------------------------------------------------------------------------------------------------

# --- the gate's records, abandonment ----------------------------------------------------------------------------------
outcome() {   # none | PENDING (look authorized, no final) | ADOPTED | NOT_ADOPTED | ABANDONED | UNREADABLE
  local f=$GD/$CAND/final.json st
  [ -e "$f" ] || f=$GD/$CAND/prelook.json
  [ -e "$f" ] || { echo none; return; }
  [ $TEST = 0 ] && jq -e '.test == true' "$f" >/dev/null 2>&1 && { echo UNREADABLE; return; }
  st=$(jq -r '.status // empty' "$f" 2>/dev/null)
  case ${f##*/}:$st in
    prelook.json:LOOK_AUTHORIZED) echo PENDING ;;
    final.json:ADOPTED|*:NOT_ADOPTED|*:ABANDONED) echo "$st" ;;
    *) echo UNREADABLE ;;
  esac
}
gate_decide() {   # phase: 0 and 10 are decisions; its output holds statistics, so it goes to GATE_OUT only
  local rc
  gate decide --candidate "$CAND" --phase "$1" >> "$GATE_OUT" 2>&1; rc=$?
  case $rc in
    0|10) log "$CAND $1: $(outcome)" ;;
    2) die 2 "$CAND $1 refused ($GD/$CAND/refused_*)" ;;
    *) die 1 "$CAND $1 failed (exit $rc)" ;;
  esac
}
finish() {   # the decision is recorded: exit
  local st; st=$(outcome); log "$CAND DECIDED: $st"
  case $st in
    ADOPTED|NOT_ADOPTED) exit 0 ;;
    ABANDONED) [ -e "$ST/${CAND}_SCORED" ] && exit 0; exit 3 ;;
    *) die 2 "$CAND: outcome $st" ;;
  esac
}
abandon() {   # why: no further prediction, judgement or look; the gate records ABANDONED from the stage-1 pins alone
  v96_gpus_drop
  log "closed: $1"
  [ "$MODE" = comparators ] && exit 3
  case $(outcome) in none) gate_decide prelook ;; PENDING) gate_decide final ;; esac
  [ "$(outcome)" = PENDING ] && die 2 "$CAND: closed here ($1), but the gate authorized a look; none is taken"
  finish
}
closed() {   # why this mode can end now without a decision on statistics, or nothing
  [ -e "$P/round/WAVE_CANCELLED" ] && { echo "the wave is cancelled"; return; }
  [ "$MODE" = n2 ] && past CUTOFF_N2 && { echo "past CUTOFF_N2"; return; }
  [ "$MODE" = n3 ] && [ "$(v96_x_state)" = PASSED ] && echo "X PASSED"
}
tick() {   # before every stage and after every wait: STOP, the last upload time, cutoffs, X
  local why
  [ -e "$ST/STOP" ] && { v96_gpus_drop; log "STOP file: end"; exit 4; }
  why=$(closed); [ -z "$why" ] || abandon "$why"
  past UPLOAD_LATEST && die 1 "past UPLOAD_LATEST: nothing scored now can still ship"
}

# --- pins and code -----------------------------------------------------------------------------------------------------
PINS_OK=""; PIN_FOR=""; PIN_OOD=full       # PIN_OOD=open: OOD_V3 may read TO_FILL (the comparators' first part only)
pins_why() {   # why the pins do not allow a stage now, or nothing (cheap; the gate's check-pins hashes the files)
  local k bad=""
  git -C "$ND" show HEAD:tools/v96/PINS.txt 2>/dev/null | cmp -s - "$PINS" || { echo "PINS.txt is not the committed file"; return; }
  for k in $(grep -E '^[A-Z][A-Z0-9_]*=[[:space:]]*(TO_FILL.*)?$' "$PINS" | cut -d= -f1); do
    [ "$k" = OOD_V3 ] && [ $PIN_OOD = open ] || bad="$bad $k"
  done
  for k in OOD_V3 NEW7_P1 NEW7_P2 EVAL_JOB JUDGE_SNAPSHOT DEV_SNAPSHOT_EVAL NONTHINK_TEMPLATE V95_GATE_LIB; do
    grep -q "^$k=" "$PINS" || bad="$bad $k(missing)"
  done
  [ -z "$bad" ] || { echo "not filled:$bad"; return; }
  # the last line of this sha256 counts, as in n_gate.py: an appended FAIL withdraws the check
  [ "$(awk -v s="$(sha "$PINS")" '$1 == s { w = $2 } END { print w }' "$P/round/V96_PINS_CHECKED.txt" 2>/dev/null)" = PASS ] \
    || echo "the last line for PINS.txt in V96_PINS_CHECKED.txt is missing or not PASS"
}
code_why() {   # why eval/ (ND, MAIN), a CODE_* pin, the V95 library or dev_snapshot_eval.sh is not as pinned, or nothing
  local r v want rels got bad=""
  [ "$(git -C "$MAIN" symbolic-ref --short HEAD 2>/dev/null)" = registry-v1 ] || bad=" (the main checkout is not on registry-v1)"
  want=$(grep -E '^(CODE_[A-Z0-9_]+|V95_GATE_LIB)=' "$PINS" 2>/dev/null | cut -d= -f2-; echo "$(pin EVAL_TREE)  eval")
  mapfile -t rels < <(sed 's/^.*  //' <<< "$want")
  [ "${#rels[@]}" -gt 2 ] || bad="$bad (no CODE_* pins)"
  for r in "$ND" "$MAIN"; do                       # one line per path: '<blob or tree at HEAD>  <path>'
    got=$(git -C "$r" rev-parse "${rels[@]/#/HEAD:}" 2>/dev/null | paste -d' ' - /dev/null <(printf '%s\n' "${rels[@]}"))
    [ "$got" = "$want" ] || bad="$bad HEAD@$r ($(diff <(echo "$got") <(echo "$want") | sed -n 's/^> .*  //p' | xargs))"
    got=$(git -C "$r" status --porcelain -- "${rels[@]}" 2>&1); [ -z "$got" ] || bad="$bad uncommitted@$r"
  done
  v=$(pin_path DEV_SNAPSHOT_EVAL)
  [ "$v" = "$C/dev_snapshot_eval.sh" ] && [ "$(pin DEV_SNAPSHOT_EVAL)" = "$(sha "$v")  $v" ] || bad="$bad dev_snapshot_eval.sh"
  [ -z "$bad" ] || echo "code not as pinned:$bad"
}
code_ok() { local why; why=$(code_why); [ -z "$why" ] || { v96_gpus_drop; die 2 "$1 not started: $why"; }; }
hold() {   # label: until the pins allow a stage (tick each time); then the code must be as pinned
  local why me last=0 rc
  while :; do
    tick
    why=$(pins_why)
    if [ -z "$why" ]; then
      me="$(sha "$PINS") $PIN_OOD"
      [ "$me" = "$PINS_OK" ] && break
      if gate check-pins --for "$PIN_FOR" > "$L/chain_v96_eval_${MODE}_pins.out" 2>&1; then
        [ "$(sha "$0")" = "$(pin EVAL_JOB | cut -d' ' -f1)" ] || die 2 "this job file ($0) is not the pinned EVAL_JOB"
        PINS_OK=$me; log "pins OK for $PIN_FOR (PINS.txt ${me:0:12}, OOD_V3 $(pin OOD_V3 | cut -c1-12))"; break
      fi
      why="check-pins --for $PIN_FOR refuses ($L/chain_v96_eval_${MODE}_pins.out)"
    fi
    if [ -n "$CAND" ] && [ "$(outcome)" = none ]; then      # a missed freeze is ABANDONED on the stage-1 pins alone
      gate plan --candidate "$CAND" > /dev/null 2>&1; rc=$?
      [ $rc = 10 ] && abandon "the gate's plan is closed while the pins are open"
    fi
    if [ $(( $(now_s) - last )) -ge 3600 ]; then log "$1 waits for the pins: $why"; last=$(now_s); fi
    sleep $POLL 9>&-                # a waiting sleep never keeps the driver's lock
  done
  code_ok "$1"
}

# --- stages and GPUs ---------------------------------------------------------------------------------------------------
spent() { [ -e "$ST/$1_resumed" ] && [ ! -e "$ST/$1_done" ] && log "$1 FAILED: its one resume is used"; }
attempt() {   # stage: right before its launch
  rm -f "$ST/$1_done"
  if [ -e "$ST/$1_started" ]; then mark "$1_resumed"; log "$1: second and last attempt"; else mark "$1_started"; fi
}
stage_done() { rm -f "$ST/$1_started"; [ -e "$ST/$1_done" ] || mark "$1_done"; }
twice() { "$@" || "$@" || die 1 "$* failed"; }
n2_train_ended() {
  local r; r=$(pin N2_RUN)
  [ -e "$C/chain_n2/state/N2_TRAIN_ENDED" ] || export_ok "$r" \
    || { [ ! -e "$C/chain_n2/state/$r.started" ] && past CUTOFF_LAST_TRAIN_START; }
}
GPU=""
gpu_take() {   # label: sets GPU, with every lock of it held by this shell; pins and code are checked again after the wait
  local g last=0
  while :; do
    hold "$1"
    for g in $GPUS; do
      [ "$g" = 0 ] || n2_train_ended || continue
      v96_gpus_take "$g" || continue
      tick
      if [ -n "$(pins_why)" ]; then v96_gpus_drop; continue 2; fi
      code_ok "$1"
      GPU=$g; return 0
    done
    if [ $(( $(now_s) - last )) -ge 3600 ]; then log "$1 waits for one of GPUs $GPUS"; last=$(now_s); fi
    sleep 300 9>&-
  done
}
gpu_run() {   # log cmd...: the stage in its own process group, which is ended (TERM, then KILL) if X becomes PASSED (mode n3),
  # once STAGE_LAST (CUTOFF_N2 or UPLOAD_LATEST) has passed, or after STAGE_MAX. In the first two cases tick then ends the
  # job; a stage that took too long is a failed attempt (124)
  local out=$1 pid k t0 why; shift
  t0=$(now_s)
  setsid "$@" >> "$out" 2>&1 < /dev/null &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    why=""
    if [ "$MODE" = n3 ] && [ "$(v96_x_state)" = PASSED ]; then why="X PASSED"
    elif [ "$(now_s)" -gt "$STAGE_LAST" ]; then why="past $STAGE_LAST_KEY"
    elif [ $(($(now_s) - t0)) -gt $STAGE_MAX ]; then why="it runs for more than $STAGE_MAX s"; fi
    if [ -n "$why" ]; then
      log "ending this job's own running stage (process group $pid): $why"
      kill -TERM -- "-$pid" 2>/dev/null
      for k in 1 2 3 4 5 6 7 8 9 10 11 12; do kill -0 -- "-$pid" 2>/dev/null || break; sleep 5; done
      kill -KILL -- "-$pid" 2>/dev/null; wait "$pid" 2>/dev/null
      tick; return 124
    fi
    sleep 15
  done
  wait "$pid"
}
# a module of ND's code in MAIN's training environment, on one GPU; the judge's own accuracy line is cut from its log
IN_ENV='set -o pipefail; cd "$1" && source "$2/envs/train/env.sh" && export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 \
  MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES="$3" && \
  E=$2/envs/train && shift 3 && uv run --project "$E" --no-sync python -m "$@" 2>&1 | sed -u "s/; accuracy among parsed.*//"'

# --- sets and predictions ----------------------------------------------------------------------------------------------
SF=()
set_files() {   # set: SF = raw items, filtered items, raw meta, filtered meta, Pass-1 folder, Pass-2 folder ('-': none)
  local k d1 d2=- f1 f2=- r2=- key
  case $1 in
    msv_id) k=MSVID; d1=official_v1cu_f; d2=official_v1cu_meta ;;
    new_v9_ext5) k=NEW5 ;; new_v9_ext6) k=NEW6 ;; new_v9_ext7) k=NEW7 ;; unseen_v92) k=PROXY ;;
    m1) k=M1; d1=official_counting_m1_v1 ;;
    ood_v3) k=OOD; d1=official_ood_v3 ;;
    *) die 2 "unknown set $1" ;;
  esac
  case $k in
    M1) key=M1_ITEMS ;;
    OOD) key=OOD_V3 ;;
    *) key=${k}_P1; f2=$(pin_path "${k}_P2"); r2=${f2%_f2.jsonl}.jsonl
       [ "$(pin "${k}_P2")" = "$(sha "$f2")  $f2" ] || die 2 "$1: ${k}_P2 is not the pinned file"
       d1=${d1:-official_$1}; [ "$d2" = - ] && d2=official_${1}_meta ;;
  esac
  f1=$(pin_path "$key"); [ "$(pin "$key")" = "$(sha "$f1")  $f1" ] || die 2 "$1: $key is not the pinned file"
  SF=("${f1%_f2.jsonl}.jsonl" "$f1" "$r2" "$f2" "$d1" "$d2")
  [ $k = M1 ] && SF[0]=$f1                         # V95 passes M1's filtered file itself
  return 0
}
full() { [ -s "$1" ] && [ "$(rows "$1")" = "$(rows "$2")" ] && [ -z "$(tail -c1 "$1")" ]; }   # one whole row per item row
preds_complete() {   # run (SF set)
  full "$E/$1/${SF[4]}/preds.jsonl" "${SF[1]}" && { [ "${SF[5]}" = - ] || full "$E/$1/${SF[5]}/preds.jsonl" "${SF[3]}"; }
}
predict() {   # run set: run_official into eval_v96/<run>/; an incomplete output is moved aside, never deleted
  local R=$1 S=$2 st=pred_$1_$2 x rc meta=() t
  set_files "$S"
  preds_complete "$R" && { stage_done "$st"; return 0; }
  spent "$st" && return 1
  export_ok "$R" || { log "$R: no verified export"; return 1; }
  if [ "$R" = "$N2_RUN" ] || [ "$R" = "$R2_RUN" ]; then      # Track 2 is served non-thinking
    t=$(pin NONTHINK_TEMPLATE); [ "$(sha "$CK/$R/export/chat_template.jinja")" = "${t%% *}" ] \
      || die 2 "$R: its chat template is not NONTHINK_TEMPLATE"
  fi
  gpu_take "$st"
  for x in "${SF[4]}" "${SF[5]}"; do
    [ "$x" != - ] || continue
    [ -e "$E/$R/$x" ] && mv "$E/$R/$x" "$E/$R/$x.incomplete_$(date +%Y%m%dT%H%M%S_%N)"
    mkdir -p "$E/$R/$x"
  done
  [ "${SF[5]}" = - ] || meta=(--meta-items "${SF[2]}" --meta-out "$E/$R/${SF[5]}/preds.jsonl")
  attempt "$st"
  log "$R: predictions on $S (GPU $GPU)"
  gpu_run "$L/eval_v96_${R}_$S.log" bash -c "$IN_ENV" v96 "$ND" "$MAIN" "$GPU" eval.harness_replica.run_official \
    --model "$CK/$R/export" --items "${SF[0]}" --out "$E/$R/${SF[4]}/preds.jsonl" "${meta[@]}"
  rc=$?
  v96_gpus_drop
  if [ $rc != 0 ] || ! preds_complete "$R"; then
    log "$R: predictions on $S FAILED (exit $rc; $L/eval_v96_${R}_$S.log)"; return 1
  fi
  stage_done "$st"; log "$R: predictions on $S done"
}
predict_sets() { local R=$1 S; shift; for S in "$@"; do twice predict "$R" "$S"; done; }

# --- judge ---------------------------------------------------------------------------------------------------------------
pending() {   # out, then triples (raw items, filtered items, preds): the Pass-1 prompts that no S_* pair holds yet
  ( cd "$ND" && "${PY[@]}" - "$ND" "$W/msv" "$JD" "$@" ) <<'PYEOF'
import importlib.util, json, sys
from pathlib import Path
nd, msv, jd, out, *rest = sys.argv[1:]
spec = importlib.util.spec_from_file_location("v95_gate", Path(nd) / "tools/v95/v95_gate.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)               # a library: Cache, jsonl and mods() only
M = g.mods()
cache = g.Cache([(d / "pending.jsonl", d / "verdicts.jsonl") for d in sorted(Path(jd).glob("S_*"))])
reqs = {}
for raw, filtered, preds in zip(rest[::3], rest[1::3], rest[2::3]):
    if Path(M["resolve"](raw, root=msv)) != Path(filtered):
        sys.exit(f"eval.msv resolves {raw} to another file than the pinned {filtered}")
    it = {r["id"]: r for r in M["read_items"](raw, root=msv)}
    for p in g.jsonl(Path(preds)):
        row = it.get(p["id"])
        if row is None:
            sys.exit(f"{preds}: id {p['id']} is not an item of {filtered}")
        x = M["parse_pass1"](p["raw"], M["key"], bool(p.get("opened_think")))
        if M["needs_judge"](row, x):
            pr = M["judge_prompt"](row, x)
            if cache.get(pr) is None and not cache.judged_null(pr):
                reqs.setdefault(pr, p["id"])
with open(out, "w") as f:
    for i, (pr, item) in enumerate(reqs.items()):
        f.write(json.dumps({"id": f"{item}#{i}", "prompt": pr}) + "\n")
print(json.dumps({"pending": len(reqs)}))
PYEOF
}
judge_stage() {   # tag 'run set'...: judged once into a new folder
  local tag=$1 st=judge_$1 d n rc jm x args=() name; shift
  spent "$st" && return 1
  hold "$st"
  for d in "$JD"/T_*_"$tag"; do [ -d "$d" ] && mv "$d" "$JD/X_${d##*/T_}"; done      # left by a killed attempt
  for x in "$@"; do
    set_files "${x#* }"; preds_complete "${x% *}" || { log "$st: predictions of $x incomplete"; return 1; }
    args+=("${SF[0]}" "${SF[1]}" "$E/${x% *}/${SF[4]}/preds.jsonl")
  done
  name=$(date +%Y%m%dT%H%M%S)_$tag; while [ -e "$JD/S_$name" ] || [ -e "$JD/X_$name" ]; do sleep 1; name=$(date +%Y%m%dT%H%M%S)_$tag; done
  d=$JD/T_$name; mkdir "$d" || return 1
  if ! pending "$d/pending.jsonl" "${args[@]}" > "$d/pending.log" 2>&1; then
    log "$st: pending refused or failed (X_$name/pending.log)"; mv "$d" "$JD/X_$name"; return 1
  fi
  n=$(tail -1 "$d/pending.log" | jq -r '.pending' 2>/dev/null)
  case $n in ''|*[!0-9]*) log "$st: no pending count (X_$name)"; mv "$d" "$JD/X_$name"; return 1 ;; esac
  if [ "$n" = 0 ]; then rm -f "$d/pending.jsonl" "$d/pending.log"; rmdir "$d"; stage_done "$st"; log "$st: nothing pending"; return 0; fi
  jm=$(pin JUDGE_SNAPSHOT)
  [ -f "$jm/config.json" ] || { mv "$d" "$JD/X_$name"; die 2 "JUDGE_SNAPSHOT '$jm' is not a model snapshot"; }
  gpu_take "$st ($n prompts)"
  attempt "$st"
  gpu_run "$d/judge.log" bash -c "$IN_ENV" v96 "$ND" "$MAIN" "$GPU" eval.judge.run_local_judge \
    --model "$jm" --requests "$d/pending.jsonl" --out "$d/verdicts.jsonl"
  rc=$?
  v96_gpus_drop
  if [ $rc != 0 ] || ! full "$d/verdicts.jsonl" "$d/pending.jsonl"; then
    log "$st FAILED (exit $rc, $(rows "$d/verdicts.jsonl") of $n verdicts; X_$name)"; mv "$d" "$JD/X_$name"; return 1
  fi
  mv "$d" "$JD/S_$name"; stage_done "$st"; log "$st: $n prompts judged (S_$name)"
}
score() {   # tag run set...: predictions, then one judge stage
  local tag=$1 R=$2 S list=(); shift 2
  predict_sets "$R" "$@"
  for S in "$@"; do list+=("$R $S"); done
  twice judge_stage "$tag" "${list[@]}"
}

# --- soups ---------------------------------------------------------------------------------------------------------------
soup_matches() {   # soup run...: its soup_report names exactly these exports, in order, with their current sha256
  local S=$1 R=$CK/$1/export/soup_report.json i=0 r f want; shift
  jq -e --argjson n $# '(.ingredients | length) == $n' "$R" >/dev/null 2>&1 || return 1
  for r in "$@"; do
    [ "$(jq -r ".ingredients[$i].export" "$R")" = "$CK/$r/export" ] || return 1
    for f in $(jq -r ".ingredients[$i].safetensors_sha256 | keys[]" "$R"); do
      want=$(jq -r --arg f "$f" ".ingredients[$i].safetensors_sha256[\$f]" "$R")
      [ "$want" = "$(sha "$CK/$r/export/$f")" ] || return 1
    done
    i=$((i + 1))
  done
}
soup_build() {   # soup run...: package.soup (uniform, float64; CPU); an existing soup is reused only if it matches
  local S=$1 st=soup_$1 r ex=(); shift
  hold "$st"
  for r in "$@"; do export_ok "$r" || die 2 "$r has no verified export"; ex+=("$CK/$r/export"); done
  if [ -e "$CK/$S/export" ]; then
    soup_matches "$S" "$@" && export_ok "$S" || die 2 "$CK/$S/export exists but is not the soup of $*"
    stage_done "$st"; log "$S exists and matches $*; reused"; return 0
  fi
  spent "$st" && return 1
  [ "$(df -B1G --output=avail "$W" | tail -1 | tr -dc 0-9)" -ge 310 ] || die 1 "less than 310 GB free: no soup built"
  attempt "$st"; mkdir -p "$CK/$S"
  log "$S: package.soup --track 3 of $*"
  ( cd "$ND" && "${PY[@]}" -m package.soup --track 3 --out "$CK/$S/export" "${ex[@]}" ) > "$L/export_$S.log" 2>&1 \
    && export_ok "$S" && soup_matches "$S" "$@" || { log "$S: soup not ok ($L/export_$S.log)"; return 1; }
  stage_done "$st"; log "$S ready"
}

# --- the dev look and the decision ----------------------------------------------------------------------------------------
dev_line() { printf '%s\t%s\t%s\n' "$(stamp %Y-%m-%dT%H:%M:%S)" "$CALLER" "$1" >> "$L/dev_access.log"; }
look_lines() { grep -F "$(printf '\t%s\tV96-DEV-LOOK-%s cand=%s ' "$CALLER" "$1" "$CAND")" "$L/dev_access.log" 2>/dev/null; }
dev_look() {   # run: the one look the prelook authorized (dev_snapshot_eval.sh with the main checkout's code)
  local R=$1 pre=$GD/$CAND/prelook.json agg=$L/dev_scores/$1@${SNAP:0:12}.json rc why
  if [ -n "$(look_lines START)" ]; then              # a restart: never a second look
    [ "$(look_lines START | wc -l) $(look_lines END | wc -l)" = "1 1" ] && look_lines END | grep -q ' rc=0 ' \
      || die 1 "$CAND: a dev look started and did not finish cleanly ($L/dev_access.log); $NOREAD"
    log "$CAND: its dev look was taken already"; return 0
  fi
  gpu_take "dev look $CAND"                           # its checks: STOP, cutoffs, X, pins, code
  [ "$(outcome)" = PENDING ] || die 2 "$CAND: no authorized look"
  [ ! -e "$agg" ] && [ ! -e "$L/eval_dev_$R@${SNAP:0:12}.log" ] || die 2 "$CAND: traces of a look of $R exist before its look"
  log "$CAND: dev look of $R on GPU $GPU (code $(git -C "$MAIN" rev-parse --short=12 HEAD))"
  dev_line "V96-DEV-LOOK-START cand=$CAND run=$R prelook_sha256=$(sha "$pre")"
  REPO="$MAIN" bash "$C/dev_snapshot_eval.sh" "$SNAP" "$GPU" "$R" >> "$GATE_OUT" 2>&1; rc=$?
  [ $rc != 0 ] || [ -s "$agg" ] || rc=97              # it ended without an aggregate
  dev_line "V96-DEV-LOOK-END cand=$CAND run=$R rc=$rc aggregate_sha256=$(sha "$agg")"
  v96_gpus_drop
  why=$(code_why); [ -z "$why" ] || die 2 "changed during $CAND's look: $why; $NOREAD"
  [ $rc = 0 ] || die 1 "$CAND: the dev look did not complete (exit $rc); $NOREAD"
  log "$CAND: dev look done (aggregate written, not read here)"
}
decide() {   # run (N2's run, N3's shipped soup): prelook, the look if authorized, final
  [ "$(outcome)" = none ] && { hold "$CAND prelook"; gate_decide prelook; }
  if [ "$(outcome)" = PENDING ]; then dev_look "$1"; gate_decide final; fi
  finish
}
PLAN=""
plan() {   # 0 GO (PLAN = its JSON), 3 not yet; ABANDONED ends the job
  local rc
  PLAN=$(gate plan --candidate "$CAND" 2>> "$GATE_OUT"); rc=$?
  case $rc in
    0) log "$CAND plan: $PLAN" ;;
    3) ;;
    10) abandon "the gate's plan: $(jq -r '"\(.status) \(.why // "")"' <<< "$PLAN" 2>/dev/null)" ;;
    2) die 2 "$CAND plan refused" ;;
    *) die 1 "$CAND plan failed (exit $rc)" ;;
  esac
  return $rc
}
wait_comparators() {
  local last=0
  until [ -e "$ST/COMPARATORS_DONE" ] && [ -e "$ST/COMPARATORS_OOD_DONE" ]; do
    if [ $(( $(now_s) - last )) -ge 3600 ]; then log "waiting for the comparators (state/COMPARATORS_DONE, _OOD_DONE)"; last=$(now_s); fi
    tick; sleep 300 9>&-
  done
}

# --- modes -----------------------------------------------------------------------------------------------------------------
ood() { [ "$(pin OOD_V3)" = ABSENT ] || echo ood_v3; }         # after hold with PIN_OOD=full only
mode_comparators() {
  local t3=1
  if [ ! -e "$ST/COMPARATORS_DONE" ]; then
    PIN_OOD=open; hold "the comparators"
    [ "$(v96_x_state)" = PASSED ] && { t3=0; log "X PASSED: the Track-3 comparators are not scored"; }
    if [ $t3 = 1 ]; then
      predict_sets "$F1_RUN" new_v9_ext7 m1; predict_sets "$RC5_RUN" new_v9_ext7
      twice judge_stage cmp_t3 "$F1_RUN new_v9_ext7" "$F1_RUN m1" "$RC5_RUN new_v9_ext7"
    fi
    score cmp_t2 "$R2_RUN" new_v9_ext7 m1
    mark COMPARATORS_DONE; log "comparators done (ext7, m1)"
  fi
  if [ ! -e "$ST/COMPARATORS_OOD_DONE" ]; then
    PIN_OOD=full; hold "the comparators' ood_v3 part"
    if [ -n "$(ood)" ]; then
      set -- "$R2_RUN ood_v3"
      [ "$(v96_x_state)" = PASSED ] || set -- "$F1_RUN ood_v3" "$RC5_RUN ood_v3" "$@"
      for r in "$@"; do predict_sets "${r% *}" ood_v3; done
      twice judge_stage cmp_ood "$@"
    fi
    mark COMPARATORS_OOD_DONE; log "comparators done (ood_v3: $([ -n "$(ood)" ] && echo scored || echo ABSENT))"
  fi
  log "end"; exit 0
}
mode_n2() {
  hold N2
  if [ "$(outcome)" = none ]; then
    until plan; do tick; sleep $POLL 9>&-; done
    score n2 "$N2_RUN" $ALL_SETS $(ood)
    wait_comparators
    mark N2_SCORED
  fi
  decide "$N2_RUN"
}
mode_n3() {
  local r all runs sub list=() S
  hold N3
  if [ "$(outcome)" = none ]; then
    read -ra all <<< "$(pin N3_RUNS)"
    declare -A scored=()
    until plan; do                       # meanwhile, exports are scored as they come; one per plan call
      for r in "${all[@]}"; do
        [ -n "${scored[$r]:-}" ] || ! export_ok "$r" && continue
        score "n3_$r" "$r" $RUN_SETS; scored[$r]=1; continue 2
      done
      tick; sleep $POLL 9>&-
    done
    [ "$(v96_x_state)" = DECIDED ] || die 2 "the plan says GO while X is $(v96_x_state)"
    mapfile -t runs < <(jq -r '.runs[] | select(.exported_at != null) | .name' <<< "$PLAN")
    mapfile -t sub < <(jq -r '.sub_ingredients[]' <<< "$PLAN")
    # the plan's runs: 4 to 7 of N3_RUNS in their order; the sub-soup: the first four of them
    [ "${#runs[@]}" -ge 4 ] && [ "${#sub[@]}" = 4 ] && [ "${sub[*]}" = "${runs[*]:0:4}" ] \
      && [ "${runs[*]}" = "$(for r in "${all[@]}"; do [[ " ${runs[*]} " == *" $r "* ]] && echo "$r"; done | xargs)" ] \
      || die 2 "the plan's runs (${runs[*]}) or sub_ingredients (${sub[*]}) do not follow N3_RUNS"
    for r in "${runs[@]}"; do [ -n "${scored[$r]:-}" ] || score "n3_$r" "$r" $RUN_SETS; done
    twice soup_build "$N3_SHIP" "${runs[@]}"
    predict_sets "$N3_SHIP" $ALL_SETS $(ood)
    for S in $ALL_SETS $(ood); do list+=("$N3_SHIP $S"); done
    if [ "${#runs[@]}" -gt 4 ]; then     # with exactly four runs the shipped soup is also the sub-soup
      twice soup_build "$N3_SUB" "${sub[@]}"
      predict_sets "$N3_SUB" $SUB_SETS $(ood)
      for S in $SUB_SETS $(ood); do list+=("$N3_SUB $S"); done
    fi
    twice judge_stage n3_soups "${list[@]}"
    wait_comparators
    mark N3_SCORED
  fi
  decide "$N3_SHIP"
}

[ $# = 1 ] || refuse "usage: chain_v96_eval.sh comparators|n2|n3"
case $MODE in
  comparators) CAND=""; PIN_FOR=comparators; GPUS="0 1" ;;
  n2) CAND=N2; PIN_FOR=N2; GPUS="1 2 7 0" ;;
  n3) CAND=N3; PIN_FOR=N3; GPUS="1 2 7 0" ;;
  *) refuse "usage: chain_v96_eval.sh comparators|n2|n3" ;;
esac
ALL_SETS="msv_id new_v9_ext5 new_v9_ext6 unseen_v92 new_v9_ext7 m1"      # and ood_v3 unless ABSENT
SUB_SETS="msv_id new_v9_ext5 new_v9_ext6 unseen_v92"
RUN_SETS="msv_id unseen_v92"
F1_RUN=$(pin F1_RUN); RC5_RUN=$(pin RC5_T3_RUN); R2_RUN=$(pin RC5_T2_RUN); N2_RUN=$(pin N2_RUN)
N3_SHIP=$(pin N3_SOUP); N3_SUB=$(pin N3_SUBSOUP); X_FINAL=$(pin X_FINAL); X_PRELOOK=$(pin X_PRELOOK)
for x in "$F1_RUN" "$RC5_RUN" "$R2_RUN" "$N2_RUN" "$N3_SHIP" "$N3_SUB" "$X_FINAL" "$X_PRELOOK"; do
  [ -n "$x" ] || refuse "a stage-1 name is missing in $PINS"
done
# the last second at which a running stage can still count, read once: PINS.txt may be rewritten while a stage runs
STAGE_LAST=""; STAGE_LAST_KEY=""
for x in UPLOAD_LATEST $([ "$MODE" = n2 ] && echo CUTOFF_N2); do
  v=$(pin "$x"); [ -n "$v" ] && v=$(date -d "$v" +%s 2>/dev/null) || refuse "$x is not a time in $PINS"
  if [ -z "$STAGE_LAST" ] || [ "$v" -lt "$STAGE_LAST" ]; then STAGE_LAST=$v; STAGE_LAST_KEY=$x; fi
done
if [ $TEST = 0 ] && grep -qs '"test": true' "$E"/state/*; then refuse "$E/state holds a TEST marker"; fi
mkdir -p "$JD" "$GD" "$ST" "$E/locks"
exec 9>"$L/chain_v96_eval_$MODE.lock"
flock -n 9 || { echo "chain_v96_eval.sh: another $MODE instance (or its running stage) holds $L/chain_v96_eval_$MODE.lock" >&2; exit 1; }
log "start (GPUs $GPUS; pid $$; job sha256 $(sha "$0"))"
"mode_$MODE"
