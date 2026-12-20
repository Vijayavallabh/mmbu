#!/bin/bash
# MoE scoring job (docs/overhaul_addendum_moe_2026-12-20.md, approved by the user on 2026-12-20 at 09:35 CET: "approve
# all the decisions in the addendum"; section 2.5 'Scoring wrapper, new and outside eval/'). Written 2026-12-20 with
# tools/moe/moe_gate.py, before any MoE statistic existed. It makes the predictions and judge verdicts the MoE gate
# reads, builds the MoE soups, runs X7's dry runs, takes X's ONE dev look only when the gate authorized it, and calls
# the gate. It never reads a score.
#   Predictions: eval.harness_replica.run_official (the official protocol of every record R's bars compare with; the
#   harness_replica runner that takes --gpu-mem, as run_vllm.py does) at --gpu-mem 0.92 for MoE models (64.5 GiB of
#   weights need a whole H100 at vLLM's own default 0.92; addendum 2.2), R's default 0.85 for R's own new predictions.
#   Dev look: eval.harness_replica.sanity.dev_score --snapshot <cf3445eb> infer --gpu-mem 0.92, judge, judge-meta,
#   score (the steps of scratch/coordinator/dev_snapshot_eval.sh, which cannot pass --gpu-mem).
#   MSV use (tests/test_msv_filtered.py): a SELECTION-style caller. Its results feed the MoE gate's bars, so it never
#   passes eval.msv's non-selection flag; every item file it names is an MSV file under $MSV, which eval.msv resolves
#   to the filtered copy (items_f.jsonl -> items_f_f2.jsonl), or the pinned M1 set (M1_ITEMS, a filtered derived set).
#
# The coordinator copies it to /home/prachh/work/mmbu/scratch/coordinator/jobs/score_moe.sh (the gate checks that copy's
# sha256 against SCORE_JOB_SHA256) and runs the copy detached; never edit it while it runs (bash reads scripts
# incrementally). Restartable: complete predictions, soups and judged pairs are reused; nothing is overwritten.
#   nohup setsid bash /home/prachh/work/mmbu/scratch/coordinator/jobs/score_moe.sh <mode> [args] \
#       > /home/prachh/work/mmbu/logs/score_moe_<mode>.outer.log 2>&1 < /dev/null &
# Modes (one instance per mode: flock on logs/score_moe_<mode>.lock; each logs to logs/score_moe_<mode>.log):
#   e5          run 1 (sft_t3_q36moe_v94_nr) on the proxy (both passes), its judge stage, then e5_read_proxy_t.py once
#               (bases addendum E5 (b); needs run 1's verified export).
#   runs        every exported MoE training run (run 1, the X_U seeds, the heals; export_run.sh's EXPORT-VERIFIED line)
#               on every set (MSV-ID, MSV-new ext5 + ext6, proxy, M1), then judged; it polls every POLL seconds and ends
#               once K3 (Tue Dec 22 12:00) has passed and every run exported by then is scored.
#   candidate   once the gate's plan says the ingredients are final (K3 passed): for each variant that exists with two
#               or more ingredients, its soup (package.soup, CPU, into ckpt/<soup>/export), the soup on every set; when R
#               is F1 and eval_v95 holds no M1 predictions of F1, F1 on M1; judged.
#   dryrun VARIANT PACKAGE_DIR   X7 (VARIANT XU or XP): package.dry_run of X's final artifact PACKAGE_DIR in vLLM
#               0.32.0 (envs/compat-vllm032 of the main checkout, used read-only) at --gpu-mem 0.92 and 0.90 on MSV-ID,
#               into eval_moe/<X>/dry_run_<u>/ (dry_run.json, dry_run.log, moe_kernel.txt; FAILED after two failed
#               attempts); PACKAGE_DIR is recorded in eval_moe/<X>/package.txt.
#   decide      the gate's prelook; if it authorized the look, X's ONE dev look (START and END lines in
#               logs/dev_access.log) and the gate's final. It waits while the gate says not yet.
# GPUs: GPUS, by default "3 4 5 6"; only 3, 4, 5, 6 and, when the coordinator says so, 0 (GPUS=0) are accepted. A GPU of
# 3-6 is used only while our reservation process (RES_PID_FILE, default scratch/coordinator/moe/user_vllm/reservation.pid)
# is alive and is the only process on it, with < 2,048 MiB used, while no MoE training stage holds
# scratch/coordinator/moe/MOE_TRAINING.lock (a queued or running stage has first claim), on 3 checks a minute apart, and
# never after Wed Dec 23 18:00 (the latest release of GPUs 3-6, U3); calibrate.sh and ms1.sh take eval_moe/locks/gpu<g>
# .lock as these blocks do. GPU 0 only when empty (< 1,000 MiB on 3 checks), not locked by the V95 eval job (its
# eval_v95/locks/gpu0.lock is opened read-only and locked) and open to MoE work: chain_v95b's v9.5 run 1 ended (its
# state/R1_ended, or the chain ended), or, in the Sunday gap (Sun 20 18:38-19:40, bases addendum 3.3 and 4), after the
# V95 eval job's GPU-0 scoring and with a DEADLINE at or before 19:40 (chain_v95b takes GPU 0 when it is empty, without a
# lock). Never while C1's window is open (plan section 5: C1 first; the V95 eval job holds its GPU-0 lock only per
# block): the V95 gate's C1 plan is GO (the eval job's '<time> C1 plan: {... "status": "GO" ...}' line in
# logs/chain_v95_eval_t3.log, or C1's prelook record) and C1 is undecided (no final record in eval_v95/gate/C1/, and no
# prelook record decided without a look); an unreadable C1 record keeps GPU 0 closed. Read only; in addition to the
# DEADLINE. Each block holds eval_moe/locks/gpu<g>.lock, so two modes never share a GPU; processes this job did not start
# are never touched.
# Hard stops: DEADLINE=<ISO> is REQUIRED whenever GPUS names GPU 0 (the coordinator's slot end: Sun 19:40, Mon 08:00
# before the C1 packaging, ...) and optional otherwise; on GPUs 3-6 the deadline is the earlier of DEADLINE and Wed 23
# 18:00. No block starts with less than MIN_LEFT seconds (default 900) before its GPU's deadline, the dev look not with
# less than DEV_MIN_LEFT (default 14,400: it must never be cut), and every GPU process is ended MARGIN seconds (120)
# before the deadline (timeout: TERM to its process group, KILL 60 s later); a stopped block leaves an incomplete output
# that the next start moves aside. NOT_BEFORE=<ISO> (optional): no block starts before it.
# Pins: each mode waits until the gate's check-pins passes, then refuses to run unless its own sha256 is
# SCORE_JOB_SHA256; before every prediction run, judge stage, soup, dry run and the dev look it re-checks eval/
# (EVAL_TREE) and the scoring code pins (CODE_*); soups and dry runs also the MoE code pins (MOECODE_*). The judge model
# is the pinned JUDGE_SNAPSHOT.
# Outputs: /home/prachh/work/mmbu/eval_moe/<run>/official_<set>{,_meta}/preds.jsonl; judged pairs in
# eval_moe/judge/S_<time>_<tag>/ (a failed stage is renamed X_<time>_<tag>); soups in ckpt/<soup>/export (logs/export_<soup>
# .log). Nothing is written under /home/prachh/work/mmbu/eval or /home/prachh/work/mmbu/eval_v95 (the protected trees).
# Dev: only `decide`, only after the gate's prelook authorized the look, only while eval/ is the pinned tree, never after
# K4's latest (the prelook record's plan.k4_latest). dev_score writes logs/eval_dev_<X>@cf3445ebef35.log and
# logs/dev_scores/<X>@cf3445ebef35.json: nobody reads them before the gate's final phase has recorded the decision.
# SCORE_MOE_TEST=1 (tests only): define the functions and return before the lock and any log line.
set -uo pipefail
umask 077
export GIT_OPTIONAL_LOCKS=0
REPO=/home/prachh/v/mmbu-moe
MAIN=/home/prachh/v/mmbu                          # only its envs/compat-vllm032/.venv is used (read-only)
W=/home/prachh/work/mmbu
C=$W/ckpt; L=$W/logs; MSV=$W/msv; J=$W/scratch/coordinator
MOE=$W/eval_moe; JD=$MOE/judge; GD=$MOE/gate; LK=$MOE/locks
V95=$W/eval_v95
PINS=$REPO/tools/moe/PINS.txt
SNAP=cf3445ebef3544cb974ee48926554502da9efa38
RES_PID_FILE=${RES_PID_FILE:-$J/moe/user_vllm/reservation.pid}
MOE_LOCK=${MOE_LOCK:-$J/moe/MOE_TRAINING.lock}    # held by an MoE training stage while it waits to launch and trains
MOE_GPU_MEM=0.92                                  # every MoE model; R's own new predictions keep run_official's 0.85
RUN1=sft_t3_q36moe_v94_nr
RC5_T3=soup_t3_08b_v94; F1_SOUP=soup_t3_08b_f1
ALL_SETS="msv_id new_v9_ext5 new_v9_ext6 unseen_v92 m1"
K3=2026-12-22T12:00:00+01:00
RELEASE_LATEST=2026-12-23T18:00:00+01:00          # GPUs 3-6 back to the user at the latest (addendum 4, U3)
SUN_GAP_START=2026-12-20T18:38:00+01:00           # GPU 0's free gap before v9.5 run 1 (bases addendum 3.3 and 4)
SUN_GAP_STOP=2026-12-20T19:40:00+01:00
V95B_ST=$J/chain_v95b/state                       # chain_v95b's stage markers (read only)
V95B_END="$C/v95b_chain.DONE $C/v95b_chain.FAILED $C/v95b_chain.PARTIAL"
MODE=${1:-}
GPUS=${GPUS:-3 4 5 6}
POLL=${POLL:-600}
DEADLINE=${DEADLINE:-}
NOT_BEFORE=${NOT_BEFORE:-}
MIN_LEFT=${MIN_LEFT:-900}
DEV_MIN_LEFT=${DEV_MIN_LEFT:-14400}
MARGIN=${MARGIN:-120}
DL0=""; NB0=0
PY=(env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 TMPDIR=/home/prachh/work/tmp uv run --no-sync python)
CL=$L/score_moe_${MODE:-none}.log
NOREAD="do not read logs/eval_dev_<X>@cf3445ebef35.log or logs/dev_scores/<X>*: only the gate reads X's dev numbers before its decision"
GPU=""; GFD=""; VFD=""

log() { echo "$(date -Is) $*" >> "$CL"; }
gate() { ( cd "$REPO" && "${PY[@]}" "$REPO/tools/moe/moe_gate.py" "$@" ); }
sha() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }
rows() { grep -c '[^[:space:]]' "$1" 2>/dev/null; }      # non-blank lines (eval.msv.read_items skips blank ones)
pin() { sed -n "s/^$1=//p" "$PINS" 2>/dev/null | head -1; }
pin_path() { pin "$1" | sed -n 's/^[0-9a-f]\{64\}  \(\/.*\)$/\1/p'; }
past() { [ "$(date +%s)" -gt "$(date -d "$1" +%s 2>/dev/null || echo 0)" ]; }   # an unreadable time counts as past
gpus_ok() {   # GPUS holds only 3, 4, 5, 6 and 0
  local g; [ -n "$GPUS" ] || return 1
  for g in $GPUS; do case $g in 0|3|4|5|6) ;; *) return 1 ;; esac; done
}
has_gpu0() { case " $GPUS " in *" 0 "*) return 0 ;; *) return 1 ;; esac; }
deadlines_ok() {   # sets DL0 (DEADLINE) and NB0 (NOT_BEFORE) as epochs; why not, or nothing
  if has_gpu0 && [ -z "$DEADLINE" ]; then
    echo "GPUS names GPU 0: DEADLINE=<ISO> (the GPU-0 slot's hard stop) is required"; return
  fi
  if [ -n "$DEADLINE" ]; then
    DL0=$(date -d "$DEADLINE" +%s 2>/dev/null) || { echo "DEADLINE '$DEADLINE' is not a time"; return; }
    [ $(( DL0 - $(date +%s) )) -ge "$MIN_LEFT" ] || { echo "DEADLINE is less than ${MIN_LEFT}s away"; return; }
  fi
  if [ -n "$NOT_BEFORE" ]; then
    NB0=$(date -d "$NOT_BEFORE" +%s 2>/dev/null) || { echo "NOT_BEFORE '$NOT_BEFORE' is not a time"; return; }
  fi
}
dl_of() {   # GPU: its deadline (epoch): DEADLINE for GPU 0 (0 = none: never usable); for 3-6 the earlier of DEADLINE and
            # RELEASE_LATEST
  local r
  case $1 in
    0) echo "${DL0:-0}" ;;
    *) r=$(date -d "$RELEASE_LATEST" +%s); [ -n "$DL0" ] && [ "$DL0" -lt "$r" ] && echo "$DL0" || echo "$r" ;;
  esac
}
left_of() { echo $(( $(dl_of "$1") - $(date +%s) )); }
gpu_run() {   # cmd...: a GPU command on $GPU, ended MARGIN seconds before $GPU's deadline (timeout: TERM to its process
              # group, KILL 60 s later); 124 without running it if too little time is left
  local secs
  secs=$(( $(dl_of "$GPU") - MARGIN - $(date +%s) ))
  [ "$secs" -gt 60 ] || return 124
  timeout -k 60 "$secs" "$@"
}
any_exists() { local f; for f in "$@"; do [ -e "$f" ] && return 0; done; return 1; }
gpu0_scored() {   # the V95 eval job's GPU-0 scoring is done (chain_v95b's own gpu0_free)
  [ -e "$V95B_ST/GPU0_FREE_FOR_V95" ] && return 0
  [ -s "$V95/gate/M1/validity.json" ] && [ -s "$V95/gate/M8_stock_qwen35_9b/m8.json" ] \
    && grep -q 'F1 scored' "$L/chain_v95_eval_t3.log" 2>/dev/null
}
jq_read() { jq -r "$1 // empty" "$2" 2>/dev/null; }     # a field of a JSON file, or nothing (read only)
c1_window() {   # C1's window: the V95 gate's C1 plan is GO and C1 is undecided (header); read only, fails closed
  local d=$V95/gate/C1 st
  if [ -e "$d/final.json" ]; then [ -z "$(jq_read .status "$d/final.json")" ]; return; fi   # decided, unless unreadable
  if [ -e "$d/prelook.json" ]; then                # LOOK_AUTHORIZED: until the final; another status decided C1 (no look)
    st=$(jq_read .status "$d/prelook.json"); [ -z "$st" ] || [ "$st" = LOOK_AUTHORIZED ]; return
  fi
  grep -qE '^[^ ]+ C1 plan: \{.*"status": *"GO"' "$L/chain_v95_eval_t3.log" 2>/dev/null
}
gpu0_open() {   # GPU 0 is open to MoE work: never in C1's window; v9.5 run 1 ended (or chain_v95b ended), or the Sunday gap
                # with a deadline in it
  local t
  c1_window && return 1
  { [ -e "$V95B_ST/R1_ended" ] || any_exists $V95B_END; } && return 0
  t=$(date +%s)
  [ "$t" -ge "$(date -d "$SUN_GAP_START" +%s)" ] && [ -n "$DL0" ] && [ "$DL0" -le "$(date -d "$SUN_GAP_STOP" +%s)" ] \
    && gpu0_scored
}
used() { nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -dc 0-9; }
gpu_uuid() { nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader 2>/dev/null | tr -d ' '; }
gpu_pids() { nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null | tr -d ' ' \
               | awk -F, -v u="$1" '$1 == u {print $2}'; }
moe_training_idle() {   # no MoE training stage holds the training lock (tools/moe/make_chain_moe.sh's chains)
  [ -e "$MOE_LOCK" ] || return 0
  ( exec 7>>"$MOE_LOCK"; flock -n 7 )
}
reserved_ok() {   # GPU $1 of 3-6: our reservation alive and on it, no other process, < 2,048 MiB used, and no MoE
                  # training stage queued or running (it has first claim on GPUs 3-6: E7's order, K2)
  local g=$1 res u p seen=0 m
  moe_training_idle || return 1
  res=$(tr -dc 0-9 < "$RES_PID_FILE" 2>/dev/null)
  [ -n "$res" ] && kill -0 "$res" 2>/dev/null || return 1
  u=$(gpu_uuid "$g"); [ -n "$u" ] || return 1
  for p in $(gpu_pids "$u"); do [ "$p" = "$res" ] && seen=1 || return 1; done
  [ $seen = 1 ] || return 1
  m=$(used "$g"); [ "${m:-99999}" -lt 2048 ]
}
usable3() {   # GPU $1 usable on 3 checks a minute apart
  local g=$1 k m
  for k in 1 2 3; do
    case $g in
      0) gpu0_open || return 1; m=$(used 0); [ "${m:-99999}" -lt 1000 ] || return 1 ;;
      *) past "$RELEASE_LATEST" && return 1; reserved_ok "$g" || return 1 ;;
    esac
    [ $k -lt 3 ] && sleep 60
  done
  return 0
}
gpu_acquire() {   # label [need]: sets GPU to the first usable GPU of GPUS that no other MoE block holds and whose deadline
                  # is at least need seconds (default MIN_LEFT) away; waits; 1 (nothing held) once no GPU of GPUS can
                  # still give a block that much time
  local lab=$1 need=${2:-$MIN_LEFT} g fd vfd last=0 any
  mkdir -p "$LK"
  while :; do
    any=0
    for g in $GPUS; do
      [ "$(left_of "$g")" -ge "$need" ] || continue
      any=1
      [ "$(date +%s)" -ge "$NB0" ] || continue
      exec {fd}>"$LK/gpu$g.lock"
      if flock -n "$fd"; then
        vfd=""
        if [ "$g" = 0 ] && [ -e "$V95/locks/gpu0.lock" ]; then      # the V95 eval job's GPU-0 lock, read-only
          exec {vfd}<"$V95/locks/gpu0.lock"
          if ! flock -n "$vfd"; then exec {vfd}<&-; flock -u "$fd"; exec {fd}>&-; continue; fi
        fi
        if usable3 "$g" && [ "$(left_of "$g")" -ge "$need" ]; then
          GPU=$g; GFD=$fd; VFD=$vfd; log "$lab: GPU $g (deadline $(date -d "@$(dl_of "$g")" -Is))"; return 0
        fi
        if [ -n "$vfd" ]; then flock -u "$vfd"; exec {vfd}<&-; fi
        flock -u "$fd"
      fi
      exec {fd}>&-
    done
    if [ $any = 0 ]; then
      log "$lab: not started: no GPU of $GPUS has ${need}s before its deadline"; return 1
    fi
    if [ $(( $(date +%s) - last )) -ge 1800 ]; then
      log "$lab: waiting for a usable GPU of $GPUS ($(for g in $GPUS; do printf '%s:%sMiB ' "$g" "$(used "$g")"; done))$(
          has_gpu0 && c1_window && echo "; GPU 0 is closed: the V95 gate's C1 plan is GO and C1 is undecided")"
      last=$(date +%s)
    fi
    sleep 120
  done
}
gpu_release() {
  if [ -n "$VFD" ]; then flock -u "$VFD"; exec {VFD}<&-; fi
  if [ -n "$GFD" ]; then flock -u "$GFD"; exec {GFD}>&-; fi
  GPU=""; GFD=""; VFD=""
}

# --- code and pins -----------------------------------------------------------------------------------------------------
blobs_frozen() {   # prefix refs: why a <prefix>* pin (git blob of a repository file) is not as pinned at those refs, or nothing
  local pfx=$1 line val blob rel r d n=0 bad=""; shift
  while IFS= read -r line; do
    val=${line#*=}; blob=${val%%  *}; rel=${val#*  }; n=$((n + 1))
    if ! [[ "$blob" =~ ^[0-9a-f]{40}$ ]] || [ "$rel" = "$val" ]; then bad="$bad ${line%%=*}(not filled)"; continue; fi
    for r in "$@"; do [ "$(git -C "$REPO" rev-parse "$r:$rel" 2>/dev/null)" = "$blob" ] || bad="$bad $rel@$r"; done
    d=$(git -C "$REPO" status --porcelain --untracked-files=no -- "$rel" 2>/dev/null | wc -l)
    [ "$d" = 0 ] || bad="$bad $rel(uncommitted)"
  done < <(grep -E "^${pfx}[A-Z0-9_]+=" "$PINS" 2>/dev/null)
  [ "$n" -gt 0 ] || bad="$bad (no ${pfx}* pins)"
  [ -z "$bad" ] || echo "code not as pinned:$bad"
}
eval_frozen() {   # scope (score | moe): why eval/ or the pinned code is not as pinned, or nothing
  local want r h d
  want=$(pin EVAL_TREE)
  r=$(git -C "$REPO" rev-parse registry-v1:eval 2>/dev/null); h=$(git -C "$REPO" rev-parse HEAD:eval 2>/dev/null)
  d=$(git -C "$REPO" status --porcelain --untracked-files=no -- eval/ 2>/dev/null | wc -l)
  [ -n "$want" ] && [ "$r" = "$want" ] && [ "$h" = "$want" ] && [ "$d" = 0 ] \
    || echo "eval/ is registry-v1 ${r:0:12} / HEAD ${h:0:12} with $d uncommitted files, not the pinned ${want:0:12}"
  blobs_frozen CODE_ registry-v1 HEAD
  [ "${1:-score}" = moe ] && blobs_frozen MOECODE_ HEAD
  return 0
}
code_ok() {   # what [scope]: eval/ and the code pins as pinned before code runs, else ABORT (stop and ask)
  local why
  why=$(eval_frozen "${2:-score}")
  [ -z "$why" ] && return 0
  log "ABORT: $1 not started: $why (stop and ask)"; return 1
}
self_pinned() {   # the running file is the pinned job
  local me want
  me=$(sha "$0"); want=$(pin SCORE_JOB_SHA256)
  [ -n "$me" ] && [ "$me" = "$want" ] && return 0
  log "ABORT: this job file ($0, sha256 ${me:-?}) is not the pinned score_moe.sh (SCORE_JOB_SHA256 ${want:-?}): stop and ask"
  return 1
}
wait_pins() {   # context: until the gate's check-pins passes (no scoring before the pins are committed and checked)
  local last=0
  until gate check-pins ${1:+--for "$1"} > /dev/null 2>&1; do
    if [ $(( $(date +%s) - last )) -ge 3600 ]; then log "waiting for the pins (check-pins ${1:+--for $1})"; last=$(date +%s); fi
    sleep "$POLL"
  done
  self_pinned || exit 2
  log "pins OK${1:+ for $1}"
}
names() { pin "$1" | tr ' ' '\n' | grep -v '^$'; }
training_runs() { echo "$RUN1"; names XU_SEED_RUNS; names XP_HEAL_RUNS; }

# --- sets and predictions --------------------------------------------------------------------------------------------
set_files() {   # set: prints "<raw items> <filtered items> <raw meta> <filtered meta> <pass-1 dir> <pass-2 dir>"
  local s=$1 m1 m1set
  case $s in
    msv_id) echo "$MSV/v1cu/items_f.jsonl $MSV/v1cu/items_f_f2.jsonl $MSV/v1cu/metadata_items.jsonl" \
                 "$MSV/v1cu/metadata_items_f2.jsonl official_v1cu_f official_v1cu_meta" ;;
    new_v9_ext5|new_v9_ext6|unseen_v92)
      echo "$MSV/$s/items.jsonl $MSV/$s/items_f2.jsonl $MSV/$s/metadata_items.jsonl $MSV/$s/metadata_items_f2.jsonl" \
           "official_$s official_${s}_meta" ;;
    m1) m1set=$(pin M1_SET); m1=$(pin_path M1_ITEMS)
        [ -n "$m1" ] && [ "$m1set" != none ] && [ "$m1set" != TO_FILL ] || return 1
        echo "$m1 $m1 - - official_$m1set -" ;;
    *) return 1 ;;
  esac
}
preds_complete() {   # run set: both prediction files under eval_moe hold one row per filtered item row
  local f a b c d e g
  f=$(set_files "$2") || return 1
  read -r a b c d e g <<< "$f"
  [ "$(rows "$MOE/$1/$e/preds.jsonl")" = "$(rows "$b")" ] || return 1
  [ "$g" = - ] || [ "$(rows "$MOE/$1/$g/preds.jsonl")" = "$(rows "$d")" ]
}
predict() {   # run model_dir gpu_mem set: run_official into eval_moe/<run>/ (skipped when complete; an incomplete output is
              # moved aside, never deleted)
  local R=$1 MD=$2 GM=$3 S=$4 f a b c d e g rc ts x
  f=$(set_files "$S") || { log "$R: set $S not available"; return 1; }
  read -r a b c d e g <<< "$f"
  case $MOE in /home/prachh/work/mmbu/eval_moe) ;; *) log "ABORT: output root $MOE is not eval_moe"; return 1 ;; esac
  preds_complete "$R" "$S" && return 0
  [ -f "$MD/config.json" ] || { log "$R: no model at $MD"; return 1; }
  code_ok "$R predictions on $S" || return 1
  ts=$(date +%Y%m%dT%H%M%S)
  for x in "$e" "$g"; do
    [ "$x" != - ] && [ -e "$MOE/$R/$x" ] && mv "$MOE/$R/$x" "$MOE/$R/$x.incomplete_$ts"
  done
  mkdir -p "$MOE/$R/$e"; [ "$g" = - ] || mkdir -p "$MOE/$R/$g"
  gpu_acquire "$R $S" || return 1
  log "$R: predictions on $S (GPU $GPU, $MD, --gpu-mem $GM)"
  local meta=()
  [ "$g" = - ] || meta=(--meta-items "$c" --meta-out "$MOE/$R/$g/preds.jsonl")
  ( cd "$REPO" && source envs/train/env.sh && export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
      OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0 && gpu_run env CUDA_VISIBLE_DEVICES="$GPU" \
      uv run --project envs/train --no-sync python -m eval.harness_replica.run_official --model "$MD" --items "$a" \
      --out "$MOE/$R/$e/preds.jsonl" "${meta[@]}" --gpu-mem "$GM" ) >> "$L/eval_moe_${R}_$S.log" 2>&1
  rc=$?
  gpu_release
  if [ $rc = 124 ] || [ $rc = 137 ]; then
    log "$R: predictions on $S stopped at the deadline (exit $rc; the next start moves the partial output aside)"
    return 1
  fi
  if [ $rc != 0 ] || ! preds_complete "$R" "$S"; then
    log "$R: predictions on $S FAILED (exit $rc; $L/eval_moe_${R}_$S.log)"; return 1
  fi
  log "$R: predictions on $S done"
}
predict_sets() {   # run model_dir gpu_mem set...
  local R=$1 MD=$2 GM=$3 S; shift 3
  for S in "$@"; do predict "$R" "$MD" "$GM" "$S" || predict "$R" "$MD" "$GM" "$S" || return 1; done   # one retry each
}
judge_stage() {   # tag run...: Pass-1 prompts that no judged pair holds (gate pending), judged once into a new pair
  local tag=$1 d n rc jm; shift
  code_ok "judge $tag" || return 1
  d=$JD/S_$(date +%Y%m%dT%H%M%S)_$tag
  mkdir -p "$d"
  if ! gate pending --runs "$@" --out "$d/pending.jsonl" > "$d/pending.log" 2>&1; then
    log "judge $tag: pending REFUSED or failed ($d/pending.log)"; mv "$d" "$JD/X_${d##*/S_}"; return 1
  fi
  n=$(grep '^{"pending"' "$d/pending.log" | tail -1 | jq -r .pending 2>/dev/null)
  case $n in ''|*[!0-9]*) log "judge $tag: no pending count ($d/pending.log)"; mv "$d" "$JD/X_${d##*/S_}"; return 1 ;; esac
  if [ "$n" = 0 ]; then
    rm -f "$d/pending.jsonl" "$d/pending.log"; rmdir "$d"; log "judge $tag: nothing pending"; return 0
  fi
  jm=$(pin JUDGE_SNAPSHOT)
  if [ -z "$jm" ] || [ ! -f "$jm/config.json" ]; then
    log "judge $tag: JUDGE_SNAPSHOT '${jm:-?}' is not a model snapshot (pins; renamed X_)"; mv "$d" "$JD/X_${d##*/S_}"
    return 1
  fi
  gpu_acquire "judge $tag ($n prompts)" || { mv "$d" "$JD/X_${d##*/S_}"; return 1; }
  ( cd "$REPO" && source envs/train/env.sh && export HF_HUB_OFFLINE=1 && \
      gpu_run env CUDA_VISIBLE_DEVICES="$GPU" uv run --project envs/train --no-sync python -m eval.judge.run_local_judge \
        --model "$jm" --requests "$d/pending.jsonl" --out "$d/verdicts.jsonl" ) > "$d/judge.log" 2>&1
  rc=$?
  gpu_release
  if [ $rc != 0 ] || [ "$(rows "$d/verdicts.jsonl")" != "$n" ]; then
    log "judge $tag FAILED (exit $rc, $(rows "$d/verdicts.jsonl") of $n verdicts; renamed X_)"; mv "$d" "$JD/X_${d##*/S_}"
    return 1
  fi
  log "judge $tag: $n prompts judged ($d)"
}
judge() { judge_stage "$@" || judge_stage "$@"; }   # one retry (a new stage folder)

# --- exports, soups ------------------------------------------------------------------------------------------------------
export_ok() {   # a training run's export verified by tools/moe/export_run.sh (the gate's READING 11)
  [ -f "$C/$1/export/config.json" ] && grep -q ' EXPORT-VERIFIED: ' "$L/export_$1.log" 2>/dev/null
}
exported_by_k3() {   # run: its EXPORT-VERIFIED line's time is at or before K3 (a later export is no ingredient)
  local t
  t=$(grep -m1 ' EXPORT-VERIFIED: ' "$L/export_$1.log" 2>/dev/null | cut -d' ' -f1)
  [ -n "$t" ] && [ "$(date -d "$t" +%s 2>/dev/null || echo 9999999999)" -le "$(date -d "$K3" +%s)" ]
}
soup_ok() { [ -f "$C/$1/export/config.json" ] && grep -q '"ok": true' "$L/export_$1.log" 2>/dev/null; }
soup_matches() {   # soup run...: its soup_report names exactly these exports, in order, with their current sha256
  local S=$1 R=$C/$1/export/soup_report.json i=0 r f want got; shift
  jq -e --argjson n $# '(.ingredients | length) == $n' "$R" >/dev/null 2>&1 || return 1
  for r in "$@"; do
    [ "$(jq -r ".ingredients[$i].export" "$R")" = "$C/$r/export" ] || return 1
    for f in $(jq -r ".ingredients[$i].safetensors_sha256 | keys[]" "$R"); do
      want=$(jq -r --arg f "$f" ".ingredients[$i].safetensors_sha256[\$f]" "$R")
      got=$(sha "$C/$r/export/$f"); [ "$want" = "$got" ] || return 1
    done
    i=$((i + 1))
  done
}
soup_build() {   # soup run...: package.soup (uniform, float64; CPU; no --track: the MoE limits are the gate's); an existing
                 # soup is reused only if it matches
  local S=$1 r ex=(); shift
  for r in "$@"; do export_ok "$r" || { log "ABORT: $r has no verified export"; return 1; }; ex+=("$C/$r/export"); done
  if [ -e "$C/$S/export" ]; then
    soup_matches "$S" "$@" && soup_ok "$S" || { log "ABORT: $C/$S/export exists but is not the soup of $*"; return 1; }
    log "$S exists and matches $*; reused"; return 0
  fi
  code_ok "soup $S" moe || return 1
  local need fb                                  # disk floor (CLAUDE.md: >= 300 GB free on /home) after the soup, +20 GB
  need=$(du -cb "$C/$1"/export/*.safetensors 2>/dev/null | tail -1 | cut -f1)
  fb=$(df -B1 --output=avail /home | tail -1 | tr -dc 0-9)
  if [ -z "$need" ] || [ -z "$fb" ] || [ $(( (fb - need) / 1000000000 )) -lt 320 ]; then
    log "ABORT: soup $S needs about $(( ${need:-0} / 1000000000 )) GB; /home has $(( ${fb:-0} / 1000000000 )) GB free and must keep >= 300 GB (+20 GB margin) after it (stop and ask; D-1/D-2 deletions first)"
    return 1
  fi
  mkdir -p "$C/$S"
  log "$S: package.soup of $*"
  ( cd "$REPO" && env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp uv run --no-sync python -m package.soup \
      --out "$C/$S/export" "${ex[@]}" ) > "$L/export_$S.log" 2>&1
  grep -q '"ok": true' "$L/export_$S.log" || { log "ABORT: soup $S not ok ($L/export_$S.log)"; return 1; }
  log "$S ready"
}

# --- the gate's plan, the dev look ----------------------------------------------------------------------------------------
PLAN=""
plan_now() { PLAN=$(gate plan 2>> "$CL"); }          # exit 0 (GO / NO_MOE / ABANDONED / RECORDED), 3 not yet, 2 refused
plan_field() { jq -r "$1 // empty" <<< "$PLAN"; }
dev_line() { printf '%s\t%s\t%s\n' "$(date +%Y-%m-%dT%H:%M:%S)" "tools/moe/score_moe.sh" "$1" >> "$L/dev_access.log"; }
look_lines() { grep -F "tools/moe/score_moe.sh" "$L/dev_access.log" 2>/dev/null | grep -F " cand=X " ; }
dev_look() {   # X's one dev look, only as the gate's prelook authorized it
  local pre=$GD/X/prelook.json X k4 agg rc why jm
  [ "$(jq -r .status "$pre" 2>/dev/null)" = LOOK_AUTHORIZED ] || { log "ABORT: X: no authorized look"; return 1; }
  X=$(jq -r .X "$pre"); k4=$(jq -r .plan.k4_latest "$pre")
  [[ "$X" =~ ^[a-z0-9_]+$ ]] || { log "ABORT: X's run name '$X'"; return 1; }
  agg=$L/dev_scores/$X@${SNAP:0:12}.json
  if look_lines | grep -q 'MOE-DEV-LOOK-START '; then      # a restart: never a second look
    look_lines | grep -q 'MOE-DEV-LOOK-END ' && { log "X: its dev look was taken already"; return 0; }
    log "ABORT: X: a dev look started and did not finish (no END line in logs/dev_access.log): stop and ask ($NOREAD)"
    return 1
  fi
  if past "$k4"; then log "X: after K4's latest ($k4): no dev look; the gate's final records ABANDONED"; return 0; fi
  why=$(eval_frozen score); [ -z "$why" ] || { log "ABORT: X: no dev look taken: $why (stop and ask)"; return 1; }
  [ ! -e "$agg" ] || { log "ABORT: X: $agg exists before its look (stop and ask)"; return 1; }
  [ -f "$C/$X/export/config.json" ] || { log "ABORT: X: no export $C/$X/export"; return 1; }
  jm=$(pin JUDGE_SNAPSHOT); [ -f "$jm/config.json" ] || { log "ABORT: JUDGE_SNAPSHOT '$jm' is not a snapshot"; return 1; }
  gpu_acquire "dev look X ($X)" "$DEV_MIN_LEFT" || { log "X: no dev look now: no GPU of $GPUS has ${DEV_MIN_LEFT}s before its deadline (restart with a later DEADLINE, before K4's latest $k4)"; return 1; }
  if past "$k4"; then gpu_release; log "X: past K4's latest ($k4) after the GPU wait: no dev look"; return 0; fi
  log "X: dev look of $X on GPU $GPU (code $(git -C "$REPO" rev-parse --short=12 HEAD), eval/ $(git -C "$REPO" rev-parse --short=12 HEAD:eval))"
  dev_line "MOE-DEV-LOOK-START cand=X run=$X prelook_sha256=$(sha "$pre")"
  ( cd "$REPO" && source envs/train/env.sh && export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
      OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 && \
      gpu_run env CUDA_VISIBLE_DEVICES="$GPU" uv run --project envs/train --no-sync python -m eval.harness_replica.sanity.dev_score \
        --snapshot "$SNAP" infer --model "$C/$X/export" --run "$X" --gpu-mem "$MOE_GPU_MEM" && \
      gpu_run env CUDA_VISIBLE_DEVICES="$GPU" uv run --project envs/train --no-sync python -m eval.harness_replica.sanity.dev_score \
        --snapshot "$SNAP" judge --run "$X" --model "$jm" && \
      gpu_run env CUDA_VISIBLE_DEVICES="$GPU" uv run --project envs/train --no-sync python -m eval.harness_replica.sanity.dev_score \
        --snapshot "$SNAP" judge-meta --run "$X" --model "$jm" && \
      CUDA_VISIBLE_DEVICES= uv run --project envs/train --no-sync python -m eval.harness_replica.sanity.dev_score \
        --snapshot "$SNAP" score --run "$X" ) >> "$L/eval_dev_$X@${SNAP:0:12}.log" 2>&1
  rc=$?
  dev_line "MOE-DEV-LOOK-END cand=X run=$X rc=$rc aggregate_sha256=$(sha "$agg")"
  gpu_release
  why=$(eval_frozen score); [ -z "$why" ] || { log "ABORT: eval/ or the pinned code changed during X's look: $why (stop and ask; $NOREAD)"; return 1; }
  [ $rc = 0 ] && [ -s "$agg" ] || { log "ABORT: X: the dev look did not complete (exit $rc): stop and ask ($NOREAD)"; return 1; }
  log "X: dev look done (aggregate written; not read here)"
}
outcome() {   # X: PASSED / NOT_PASSED / ABANDONED / DROPPED / NO_MOE / PENDING / none
  local st
  if [ -s "$GD/X/final.json" ]; then jq -r .status "$GD/X/final.json"; return; fi
  st=$(jq -r .status "$GD/X/prelook.json" 2>/dev/null) || { echo none; return; }
  [ "$st" = LOOK_AUTHORIZED ] && echo PENDING || echo "${st:-none}"
}

# --- modes -------------------------------------------------------------------------------------------------------------
mode_e5() {
  wait_pins E5
  [ -s "$MOE/e5/run1_proxy_t.json" ] && { log "E5's read is recorded already ($MOE/e5/run1_proxy_t.json)"; log "end"; return 0; }
  export_ok "$RUN1" || { log "ABORT: $RUN1 has no verified export (export_run.sh EXPORT-VERIFIED)"; exit 1; }
  predict_sets "$RUN1" "$C/$RUN1/export" "$MOE_GPU_MEM" unseen_v92 || exit 1
  judge e5_run1 "$RUN1" || exit 1
  ( cd "$REPO" && "${PY[@]}" tools/moe/e5_read_proxy_t.py ) >> "$CL" 2>&1 \
    || { log "ABORT: e5_read_proxy_t.py refused or failed: stop and ask"; exit 1; }
  log "end"
}
mode_runs() {
  local r todo
  wait_pins
  while :; do
    todo=0
    for r in $(training_runs); do
      export_ok "$r" || { todo=1; continue; }
      exported_by_k3 "$r" || { log "$r: exported after K3 ($K3): not an ingredient, not scored"; continue; }
      predict_sets "$r" "$C/$r/export" "$MOE_GPU_MEM" $ALL_SETS || exit 1
      judge "runs_$r" "$r" || exit 1
    done
    past "$K3" && break
    [ $todo = 1 ] || break                   # every MoE run is exported and scored
    sleep "$POLL"
  done
  log "end"
}
mode_candidate() {
  local rc v S n ings r last=0
  wait_pins
  while :; do
    plan_now; rc=$?
    [ $rc = 0 ] || [ $rc = 3 ] || { log "ABORT: the gate's plan refused (exit $rc): stop and ask"; exit 1; }
    [ "$(plan_field .ingredients_final)" = true ] && break
    if [ $(( $(date +%s) - last )) -ge 3600 ]; then log "candidate: waiting for K3 ($(plan_field .why))"; last=$(date +%s); fi
    sleep "$POLL"
  done
  log "candidate plan: $PLAN"
  for v in XU XP; do
    [ "$(plan_field ".$v.exists")" = true ] || continue
    mapfile -t ings < <(jq -r ".$v.ingredients[]" <<< "$PLAN")
    S=$(plan_field ".$v.candidate"); n=${#ings[@]}
    [ "$n" -ge 2 ] || continue                # one run: scored by `runs`
    soup_build "$S" "${ings[@]}" || exit 1
    for r in "${ings[@]}"; do predict_sets "$r" "$C/$r/export" "$MOE_GPU_MEM" msv_id unseen_v92 || exit 1; done   # X6
    predict_sets "$S" "$C/$S/export" "$MOE_GPU_MEM" $ALL_SETS || exit 1
    judge "cand_$S" "$S" "${ings[@]}" || exit 1
  done
  if [ "$(plan_field .R)" = "$F1_SOUP" ] && [ ! -s "$V95/$F1_SOUP/official_$(pin M1_SET)/preds.jsonl" ]; then
    predict_sets "$F1_SOUP" "$C/$F1_SOUP/export" 0.85 m1 || exit 1     # R = F1 without an eval_v95 M1 record (X4)
  fi
  log "end"
}
mode_dryrun() {
  local var=${1:-} pkg=${2:-} X u d a rc
  case $var in XU|XP) ;; *) log "ABORT: dryrun VARIANT must be XU or XP"; exit 2 ;; esac
  wait_pins "$var"
  [ -n "$pkg" ] && [ -f "$pkg/config.json" ] && [ -f "$pkg/mmbu_eval.yaml" ] \
    || { log "ABORT: dryrun: '$pkg' is not a package folder (config.json, mmbu_eval.yaml)"; exit 2; }
  plan_now
  [ "$(plan_field .ingredients_final)" = true ] && [ "$(plan_field ".$var.exists")" = true ] \
    || { log "ABORT: dryrun: $var does not exist with final ingredients (gate plan: $(plan_field .why))"; exit 2; }
  X=$(plan_field ".$var.candidate")
  [[ "$X" =~ ^[a-z0-9_]+$ ]] || { log "ABORT: dryrun: X '$X'"; exit 2; }
  mkdir -p "$MOE/$X"
  if [ -s "$MOE/$X/package.txt" ] && [ "$(cat "$MOE/$X/package.txt")" != "$(readlink -f "$pkg")" ]; then
    log "ABORT: dryrun: $MOE/$X/package.txt names another package ($(cat "$MOE/$X/package.txt")): stop and ask"; exit 2
  fi
  readlink -f "$pkg" > "$MOE/$X/package.txt"
  code_ok "dry runs of $X" moe || exit 1
  for u in 0.92 0.90; do
    d=$MOE/$X/dry_run_$u
    if [ -s "$d/dry_run.json" ] || [ -e "$d/FAILED" ]; then log "$X: dry run at $u recorded already"; continue; fi
    for a in 1 2; do
      rm -rf "$d.tmp"; mkdir -p "$d.tmp"
      gpu_acquire "dry run $X at $u (attempt $a)" || { rm -rf "$d.tmp"; log "$X: dry run at $u not started (deadline)"; exit 1; }
      ( cd "$REPO" && source "$MAIN/envs/compat-vllm032/env.sh" && export HF_HUB_OFFLINE=1 TMPDIR=/home/prachh/work/tmp \
          VLLM_CACHE_ROOT=/home/prachh/work/cache/vllm VLLM_USE_FLASHINFER_SAMPLER=0 \
          FLASHINFER_WORKSPACE_BASE=/home/prachh/work/mmbu/compat/fi_ws/compat-vllm032 && unset VIRTUAL_ENV && \
          mkdir -p "$FLASHINFER_WORKSPACE_BASE" && gpu_run env CUDA_VISIBLE_DEVICES="$GPU" \
          uv run --project "$MAIN/envs/compat-vllm032" --no-sync python -m package.dry_run --repo "$(readlink -f "$pkg")" \
          --p1 "$MSV/v1cu/items_f.jsonl" --p2 "$MSV/v1cu/metadata_items.jsonl" --out "$d.tmp" --gpu-index "$GPU" \
          --gpu-mem "$u" ) > "$d.tmp/dry_run.log" 2>&1
      rc=$?
      gpu_release
      grep -oE 'Using [A-Za-z0-9_ ]+ Unquantized MoE backend' "$d.tmp/dry_run.log" | sort -u > "$d.tmp/moe_kernel.txt"
      if [ $rc = 0 ] && [ -s "$d.tmp/dry_run.json" ]; then mv "$d.tmp" "$d"; log "$X: dry run at $u done"; break; fi
      if [ $rc = 124 ] || [ $rc = 137 ]; then     # stopped at the deadline: not an attempt of X7 (no FAILED marker)
        mv "$d.tmp" "$d.stopped_$(date +%Y%m%dT%H%M%S)"; log "$X: dry run at $u stopped at the deadline: rerun later"; exit 1
      fi
      log "$X: dry run at $u attempt $a FAILED (exit $rc; $d.tmp/dry_run.log)"
      if [ $a = 2 ]; then
        mv "$d.tmp" "$d"
        { echo "exit $rc after two attempts at gpu_memory_utilization $u"; tail -n 5 "$d/dry_run.log"; } > "$d/FAILED"
      else
        mv "$d.tmp" "$d.failed_attempt1_$(date +%Y%m%dT%H%M%S)"
      fi
    done
  done
  log "end"
}
mode_decide() {
  local rc last=0
  wait_pins
  while [ ! -s "$GD/X/prelook.json" ]; do
    gate decide --phase prelook >> "$CL" 2>&1; rc=$?
    case $rc in
      0|10) break ;;
      3) if [ $(( $(date +%s) - last )) -ge 3600 ]; then log "X: not yet (R undecided or before K3)"; last=$(date +%s); fi
         sleep "$POLL" ;;
      *) log "ABORT: X prelook exit $rc (refused: $GD/X/refused_*): stop and ask"; exit 1 ;;
    esac
  done
  if [ "$(outcome)" = PENDING ]; then
    dev_look || exit 1
    gate decide --phase final >> "$CL" 2>&1; rc=$?
    case $rc in 0|10) ;; *) log "ABORT: X final exit $rc (refused): stop and ask ($NOREAD)"; exit 1 ;; esac
  fi
  log "X DECIDED: $(outcome)"; log "end"
}

if [ "${SCORE_MOE_TEST:-0}" = 1 ]; then return 0 2>/dev/null || exit 0; fi   # tests: functions only

case $MODE in e5|runs|candidate|dryrun|decide) ;; *) echo "usage: score_moe.sh e5|runs|candidate|dryrun VARIANT PACKAGE_DIR|decide"; exit 2 ;; esac
gpus_ok || { echo "score_moe.sh: GPUS '$GPUS' must name only GPUs 3, 4, 5, 6 (or 0 when the coordinator says)"; exit 2; }
why=$(deadlines_ok); [ -z "$why" ] || { echo "score_moe.sh: $why"; exit 2; }
deadlines_ok > /dev/null                                 # sets DL0 and NB0 in this shell
mkdir -p "$MOE" "$JD" "$GD" "$LK"
exec 9>"$L/score_moe_$MODE.lock"
flock -n 9 || { echo "score_moe.sh: another $MODE instance holds $L/score_moe_$MODE.lock"; exit 1; }
log "start $MODE (GPUs $GPUS; deadline ${DEADLINE:-none} (GPUs 3-6 at the latest $RELEASE_LATEST); not before ${NOT_BEFORE:-now}; pid $$; job sha256 $(sha "$0"))"
case $MODE in
  e5) mode_e5 ;;
  runs) mode_runs ;;
  candidate) mode_candidate ;;
  dryrun) shift; mode_dryrun "$@" ;;
  decide) mode_decide ;;
esac
