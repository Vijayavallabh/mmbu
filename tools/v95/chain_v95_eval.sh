#!/bin/bash
# V95 evaluation job (overhaul plan docs/overhaul_plan_2026-12-19.md, approved by the user on 2026-12-19 at 23:38 CET:
# "approve all your recommendations and start the runs asap"). Written 2026-12-20 with tools/v95/v95_gate.py, before
# any candidate statistic existed. It makes the predictions and judge verdicts the gate reads, builds the soups (and V),
# takes each candidate's ONE dev look only when the gate authorized it, and calls the gate at each decision time.
#
# The coordinator copies it to /home/prachh/work/mmbu/scratch/coordinator/jobs/chain_v95_eval.sh (the gate checks that
# copy's sha256 against EVAL_JOB_SHA256) and runs the copy detached; never edit it while it runs (bash reads scripts
# incrementally). Every parameter is here or in the committed tools/v95/PINS.txt (read at use time), so it never needs
# editing while running. Restartable: predictions, soups and judged pairs already complete are reused, nothing is
# overwritten, and the gate decides each candidate once.
#
#   nohup setsid bash /home/prachh/work/mmbu/scratch/coordinator/jobs/chain_v95_eval.sh <mode> [args] \
#       > /home/prachh/work/mmbu/logs/chain_v95_eval_<mode>.outer.log 2>&1 < /dev/null &
# Modes (one instance per mode: flock on logs/chain_v95_eval_<mode>.lock; each logs to logs/chain_v95_eval_<mode>.log):
#   t3   Track 3. rc5 (soup_t3_08b_v94) on MSV-new; F1 = soup of rc5's three v9.4 0.8B runs + sft_t3_08b_v94_d4 once
#        _d4 is exported (soup, predictions, judge); M1: rc5 on M1 once M1 is pinned, then the gate's M1 validity check;
#        C1 at its decision time (gate plan): soup of the v9.5 runs it names, predictions, judge, decision (prelook,
#        the dev look if authorized, final); if C1 is not adopted or is abandoned: F1's decision. Then it ends.
#   t2   Track 2. rc5 (sft_t2_9b_v94_mlp) on MSV-new; G1 at its decision time: soup, predictions, judge, decision.
#   g5   G5 (D7): at its decision time (after G1's): soup of G1's runs + _d4 + _d5, predictions, judge, decision. With
#        G5_CHAIN_SCRIPT=none in the pins (the D7 runs are not run) the gate records G5 NOT BUILT at once.
#   v    V (D6): after G1's and G5's records and M8's: the gate's plan; if GO, package.wise (alpha 0.85) of the parent
#        toward the stock 9B, predictions, judge, decision; else the gate records NOT BUILT / ABANDONED. V is decided by
#        Fri Dec 25 18:00 at the latest (CUTOFF_V): no dev look of V is started after it (the gate's final then records
#        ABANDONED), and the gate records ABANDONED for a prelook that starts, or a final written, after it.
#   m8 [MODEL_ID [LABEL]]   M8: the stock model (default Qwen/Qwen3.5-9B, label stock_qwen35_9b) on the proxy, served
#        non-thinking (the snapshot with rc5's chat template, or M8_TEMPLATE=<file>) and with its default thinking;
#        judge; the gate's m8 (for the stock 9B: D6's trigger). Other stock bases: information only.
# GPUs: GPUS, by default as plan 4.3 places the scoring: "0" for t3, m8 and v, "1" for t2 and g5 (GPUs 2 and 7 stay
# free for the v9.5 and G5 runs); only 0, 1, 2 and 7 are accepted (3-6 are the user's). Each block takes a GPU of GPUS
# that is empty (< 1000 MiB) on 3 checks a minute apart and holds a lock on it (eval_v95/locks/gpu<g>.lock), so two
# modes never share a GPU; processes this job did not start are never touched.
# Pins: the job waits until the gate's check-pins passes for its mode, then refuses to run unless its own sha256 is
# EVAL_JOB_SHA256; before every soup, WiSE build, prediction run, judge stage and dev look it re-checks eval/
# (EVAL_TREE), the code pins (CODE_*) and dev_snapshot_eval.sh (code_ok / eval_frozen); the judge model is the pinned
# JUDGE_SNAPSHOT.
# Outputs: every new prediction under /home/prachh/work/mmbu/eval_v95/<run>/official_<set>{,_meta}/preds.jsonl (plan
# M2: nothing under /home/prachh/work/mmbu/eval is written; the v9.4 trees stay as they are); judged pairs under
# eval_v95/judge/S_<time>_<tag>/ (never appended or overwritten; a failed stage is renamed X_<time>_<tag>); gate records
# under eval_v95/gate/. MSV-OOD is not scored (no bar reads it).
# Dev: this job never reads dev data. A dev look is ONLY dev_snapshot_eval.sh on the candidate's own new run name,
# only after the gate's prelook authorized it, only while eval/ is the pinned tree, and it is logged in
# logs/dev_access.log by a START and an END line (caller tools/v95/chain_v95_eval.sh) besides dev_score's own lines.
# dev_snapshot_eval.sh writes the candidate's dev numbers to logs/eval_dev_<run>@cf3445ebef35.log and
# logs/dev_scores/<run>@cf3445ebef35.json: nobody reads them before the gate's final phase has recorded the decision
# (plan section 5 standing rule; every ABORT after a look says so).
# CHAIN_V95_EVAL_TEST=1 (tests only): define the functions and return before the lock and any log line.
set -uo pipefail
umask 077
export GIT_OPTIONAL_LOCKS=0
REPO=/home/prachh/v/mmbu
W=/home/prachh/work/mmbu
C=$W/ckpt; L=$W/logs; J=$W/scratch/coordinator; MSV=$W/msv
V95=$W/eval_v95; JD=$V95/judge; GD=$V95/gate; LK=$V95/locks
PINS=$REPO/tools/v95/PINS.txt
HF_HUB=/home/prachh/work/cache/huggingface/hub
SNAP=cf3445ebef3544cb974ee48926554502da9efa38
RC5_T3=soup_t3_08b_v94; RC5_T3_RUNS=(sft_t3_08b_v94 sft_t3_08b_v94_d2 sft_t3_08b_v94_d3); RC5_T2=sft_t2_9b_v94_mlp
F1_NEW=sft_t3_08b_v94_d4; F1_SOUP=soup_t3_08b_f1
C1_SOUP=soup_t3_08b_v95
G1_SOUP=soup_t2_9b_g1
G5_NEW=(sft_t2_9b_v94_mlp_d4 sft_t2_9b_v94_mlp_d5); G5_SOUP=soup_t2_9b_g5
V_RUN=wise_t2_9b_v085; V_ALPHA=0.85
ALL_SETS="msv_id new_v9_ext5 new_v9_ext6 unseen_v92"
RUN_SETS="msv_id unseen_v92"                       # what B4 reads of a soup's runs
MODE=${1:-}
case $MODE in t2|g5) GPUS=${GPUS:-1} ;; *) GPUS=${GPUS:-0} ;; esac   # plan 4.3 (header)
POLL=${POLL:-600}
PY=(env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 TMPDIR=/home/prachh/work/tmp uv run --no-sync python)
CL=$L/chain_v95_eval_${MODE:-none}.log
NOREAD="do not read logs/eval_dev_<run>@cf3445ebef35.log or logs/dev_scores/<run>*: only the gate reads a candidate's dev numbers before its decision"
GPU=""; GFD=""

log() { echo "$(date -Is) $*" >> "$CL"; }
gate() { ( cd "$REPO" && "${PY[@]}" "$REPO/tools/v95/v95_gate.py" "$@" ); }
sha() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }
rows() { grep -c '[^[:space:]]' "$1" 2>/dev/null; }      # non-blank lines (eval.msv.read_items skips blank ones)
pin() { sed -n "s/^$1=//p" "$PINS" 2>/dev/null | head -1; }
pin_path() { pin "$1" | sed -n 's/^[0-9a-f]\{64\}  \(\/.*\)$/\1/p'; }
gpus_ok() {   # GPUS holds only 0, 1, 2 and 7 (3-6 are the user's)
  local g; [ -n "$GPUS" ] || return 1
  for g in $GPUS; do case $g in 0|1|2|7) ;; *) return 1 ;; esac; done
}
used() { nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -dc 0-9; }
empty3() {   # GPU $1 below 1000 MiB on 3 checks a minute apart (the v9.4 jobs' criterion)
  local k m
  for k in 1 2 3; do m=$(used "$1"); [ "${m:-99999}" -lt 1000 ] || return 1; [ $k -lt 3 ] && sleep 60; done
  return 0
}
gpu_acquire() {   # label: sets GPU to the first of GPUS that is free of other V95 blocks (lock) and empty; waits
  local lab=$1 g fd last=0
  mkdir -p "$LK"
  while :; do
    for g in $GPUS; do
      exec {fd}>"$LK/gpu$g.lock"
      if flock -n "$fd"; then
        if empty3 "$g"; then GPU=$g; GFD=$fd; log "$lab: GPU $g"; return 0; fi
        flock -u "$fd"
      fi
      exec {fd}>&-
    done
    if [ $(( $(date +%s) - last )) -ge 1800 ]; then
      log "$lab: waiting for an empty GPU of $GPUS ($(for g in $GPUS; do printf '%s:%sMiB ' "$g" "$(used "$g")"; done))"
      last=$(date +%s)
    fi
    sleep 120
  done
}
gpu_release() { [ -n "$GFD" ] && { flock -u "$GFD"; exec {GFD}>&-; }; GPU=""; GFD=""; }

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
preds_complete() {   # run set: both prediction files under eval_v95 hold one row per filtered item row
  local f a b c d e g
  f=$(set_files "$2") || return 1
  read -r a b c d e g <<< "$f"
  [ "$(rows "$V95/$1/$e/preds.jsonl")" = "$(rows "$b")" ] || return 1
  [ "$g" = - ] || [ "$(rows "$V95/$1/$g/preds.jsonl")" = "$(rows "$d")" ]
}
predict() {   # run model_dir set: run_official into eval_v95/<run>/ (skipped when complete; an incomplete output is
              # moved aside, never deleted)
  local R=$1 MD=$2 S=$3 f a b c d e g rc ts
  f=$(set_files "$S") || { log "$R: set $S not available"; return 1; }
  read -r a b c d e g <<< "$f"
  case $V95 in /home/prachh/work/mmbu/eval_v95) ;; *) log "ABORT: output root $V95 is not eval_v95"; return 1 ;; esac
  preds_complete "$R" "$S" && return 0
  [ -f "$MD/config.json" ] || { log "$R: no model at $MD"; return 1; }
  code_ok "$R predictions on $S" || return 1
  ts=$(date +%Y%m%dT%H%M%S)
  for x in "$e" "$g"; do
    [ "$x" != - ] && [ -e "$V95/$R/$x" ] && mv "$V95/$R/$x" "$V95/$R/$x.incomplete_$ts"
  done
  mkdir -p "$V95/$R/$e"; [ "$g" = - ] || mkdir -p "$V95/$R/$g"
  gpu_acquire "$R $S"
  log "$R: predictions on $S (GPU $GPU, $MD)"
  if [ "$g" = - ]; then
    ( cd "$REPO" && source envs/train/env.sh && export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0 && CUDA_VISIBLE_DEVICES=$GPU \
        uv run --project envs/train --no-sync python -m eval.harness_replica.run_official --model "$MD" --items "$a" \
        --out "$V95/$R/$e/preds.jsonl" ) >> "$L/eval_v95_${R}_$S.log" 2>&1
  else
    ( cd "$REPO" && source envs/train/env.sh && export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0 && CUDA_VISIBLE_DEVICES=$GPU \
        uv run --project envs/train --no-sync python -m eval.harness_replica.run_official --model "$MD" --items "$a" \
        --out "$V95/$R/$e/preds.jsonl" --meta-items "$c" --meta-out "$V95/$R/$g/preds.jsonl" ) \
        >> "$L/eval_v95_${R}_$S.log" 2>&1
  fi
  rc=$?
  gpu_release
  if [ $rc != 0 ] || ! preds_complete "$R" "$S"; then
    log "$R: predictions on $S FAILED (exit $rc; $L/eval_v95_${R}_$S.log)"; return 1
  fi
  log "$R: predictions on $S done"
}
predict_sets() {   # run model_dir set...
  local R=$1 MD=$2 S; shift 2
  for S in "$@"; do predict "$R" "$MD" "$S" || predict "$R" "$MD" "$S" || return 1; done   # one retry each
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
  jm=$(pin JUDGE_SNAPSHOT)                         # the pinned judge snapshot (no 'ls | head -1')
  if [ -z "$jm" ] || [ ! -f "$jm/config.json" ]; then
    log "judge $tag: JUDGE_SNAPSHOT '${jm:-?}' is not a model snapshot (pins; renamed X_)"; mv "$d" "$JD/X_${d##*/S_}"
    return 1
  fi
  gpu_acquire "judge $tag ($n prompts)"
  ( cd "$REPO" && source envs/train/env.sh && export HF_HUB_OFFLINE=1 && \
      CUDA_VISIBLE_DEVICES=$GPU uv run --project envs/train --no-sync python -m eval.judge.run_local_judge \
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

# --- exports, soups, WiSE ---------------------------------------------------------------------------------------------
export_ok() { [ -f "$C/$1/export/config.json" ] && grep -q '"ok": true' "$L/export_$1.log" 2>/dev/null; }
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
soup_build() {   # track soup run...: package.soup (uniform, float64; CPU); an existing soup is reused only if it matches
  local T=$1 S=$2 r ex=(); shift 2
  for r in "$@"; do export_ok "$r" || { log "ABORT: $r has no verified export"; return 1; }; ex+=("$C/$r/export"); done
  if [ -e "$C/$S/export" ]; then
    soup_matches "$S" "$@" && export_ok "$S" || { log "ABORT: $C/$S/export exists but is not the soup of $*"; return 1; }
    log "$S exists and matches $*; reused"; return 0
  fi
  code_ok "soup $S" || return 1
  mkdir -p "$C/$S"
  log "$S: package.soup --track $T of $*"
  ( cd "$REPO" && env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp uv run --no-sync python -m package.soup \
      --track "$T" --out "$C/$S/export" "${ex[@]}" ) > "$L/export_$S.log" 2>&1
  grep -q '"ok": true' "$L/export_$S.log" || { log "ABORT: soup $S not ok ($L/export_$S.log)"; return 1; }
  log "$S ready"
}
wise_build() {   # parent: package.wise alpha 0.85 toward the pinned stock 9B snapshot (CPU)
  local P=$1 stock
  stock=$(pin STOCK_9B_SNAPSHOT)
  [ -f "$stock/config.json" ] || { log "ABORT: STOCK_9B_SNAPSHOT $stock is not a snapshot"; return 1; }
  if [ -e "$C/$V_RUN/export" ]; then
    jq -e --arg p "$C/$P/export" --arg b "$stock" --argjson a "$V_ALPHA" \
      '.fine_tuned == $p and .base == $b and .alpha == $a' "$C/$V_RUN/export/wise_report.json" >/dev/null 2>&1 && export_ok "$V_RUN" \
      || { log "ABORT: $C/$V_RUN/export exists but is not WiSE($P, $V_ALPHA)"; return 1; }
    log "$V_RUN exists (WiSE of $P); reused"; return 0
  fi
  code_ok "WiSE $V_RUN" || return 1
  mkdir -p "$C/$V_RUN"
  ( cd "$REPO" && env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp uv run --no-sync python -m package.wise \
      --base "$stock" --ft "$C/$P/export" --alpha "$V_ALPHA" --out "$C/$V_RUN/export" --track 2 ) > "$L/export_$V_RUN.log" 2>&1
  grep -q '"ok": true' "$L/export_$V_RUN.log" || { log "ABORT: WiSE $V_RUN not ok ($L/export_$V_RUN.log)"; return 1; }
  log "$V_RUN ready (WiSE of $P, alpha $V_ALPHA)"
}

# --- the gate, the dev look ----------------------------------------------------------------------------------------
wait_pins() {   # context: until the gate's check-pins passes (no scoring before the pins are committed and checked)
  local last=0
  until gate check-pins --for "$1" > /dev/null 2>&1; do
    if [ $(( $(date +%s) - last )) -ge 3600 ]; then log "waiting for the pins (check-pins --for $1)"; last=$(date +%s); fi
    sleep "$POLL"
  done
  self_pinned || exit 2
  log "pins OK for $1"
}
self_pinned() {   # the running file is the pinned eval job (the gate checks tools/v95 and the jobs/ copy, not $0)
  local me want
  me=$(sha "$0"); want=$(pin EVAL_JOB_SHA256)
  [ -n "$me" ] && [ "$me" = "$want" ] && return 0
  log "ABORT: this job file ($0, sha256 ${me:-?}) is not the pinned eval job (EVAL_JOB_SHA256 ${want:-?}): stop and ask"
  return 1
}
PLAN=""
plan_wait() {   # cand: until the gate's plan is decided (GO / ABANDONED / NOT_BUILT / RECORDED); PLAN = its JSON
  local cand=$1 rc last=0
  while :; do
    PLAN=$(gate plan --candidate "$cand" 2>> "$CL"); rc=$?
    [ $rc = 0 ] && { log "$cand plan: $PLAN"; return 0; }
    [ $rc = 3 ] || { log "ABORT: $cand plan refused (exit $rc): stop and ask"; return 1; }
    if [ $(( $(date +%s) - last )) -ge 3600 ]; then log "$cand: $(jq -r .why <<< "$PLAN")"; last=$(date +%s); fi
    sleep "$POLL"
  done
}
plan_field() { jq -r "$1 // empty" <<< "$PLAN"; }
eval_frozen() {   # why eval/ or the pinned code is not as pinned (registry-v1 and HEAD, nothing uncommitted), or nothing
  local want r h d
  want=$(pin EVAL_TREE)
  r=$(git -C "$REPO" rev-parse registry-v1:eval 2>/dev/null); h=$(git -C "$REPO" rev-parse HEAD:eval 2>/dev/null)
  d=$(git -C "$REPO" status --porcelain --untracked-files=no -- eval/ 2>/dev/null | wc -l)
  [ -n "$want" ] && [ "$r" = "$want" ] && [ "$h" = "$want" ] && [ "$d" = 0 ] \
    || echo "eval/ is registry-v1 ${r:0:12} / HEAD ${h:0:12} with $d uncommitted files, not the pinned ${want:0:12}"
  code_frozen
}
code_frozen() {   # why a CODE_* pin (git blob of a repository file) or dev_snapshot_eval.sh is not as pinned, or nothing
  local line v blob rel r h d n=0 bad=""
  while IFS= read -r line; do
    v=${line#*=}; blob=${v%%  *}; rel=${v#*  }; n=$((n + 1))
    if ! [[ "$blob" =~ ^[0-9a-f]{40}$ ]] || [ "$rel" = "$v" ]; then bad="$bad ${line%%=*}(not filled)"; continue; fi
    r=$(git -C "$REPO" rev-parse "registry-v1:$rel" 2>/dev/null); h=$(git -C "$REPO" rev-parse "HEAD:$rel" 2>/dev/null)
    d=$(git -C "$REPO" status --porcelain --untracked-files=no -- "$rel" 2>/dev/null | wc -l)
    [ "$r" = "$blob" ] && [ "$h" = "$blob" ] && [ "$d" = 0 ] || bad="$bad $rel"
  done < <(grep -E '^CODE_[A-Z0-9_]+=' "$PINS" 2>/dev/null)
  [ "$n" -gt 0 ] || bad="$bad (no CODE_* pins)"
  v=$(pin DEV_SNAPSHOT_EVAL)
  [ -n "$v" ] && [ "${v%%  *}" = "$(sha "$J/dev_snapshot_eval.sh")" ] && [ "${v#*  }" = "$J/dev_snapshot_eval.sh" ] \
    || bad="$bad dev_snapshot_eval.sh"
  [ -z "$bad" ] || echo "code not as pinned:$bad"
}
code_ok() {   # what: eval/, the CODE_* pins and dev_snapshot_eval.sh as pinned before code runs, else ABORT (stop and ask)
  local why
  why=$(eval_frozen)
  [ -z "$why" ] && return 0
  log "ABORT: $1 not started: $why (stop and ask)"; return 1
}
past_v_cutoff() {   # now is after the pinned CUTOFF_V (V is decided by Fri Dec 25 18:00 at the latest; plan 4.2, 4.3);
                    # an unreadable pin counts as past (fails closed: no look of V; the gate's final decides or refuses)
  local v c
  v=$(pin CUTOFF_V); { [ -n "$v" ] && [ "$v" != TO_FILL ]; } || return 0
  c=$(date -d "$v" +%s 2>/dev/null) || return 0
  [ "$(date +%s)" -gt "$c" ]
}
dev_line() { printf '%s\t%s\t%s\n' "$(date +%Y-%m-%dT%H:%M:%S)" "tools/v95/chain_v95_eval.sh" "$1" >> "$L/dev_access.log"; }
look_lines() { grep -F "tools/v95/chain_v95_eval.sh" "$L/dev_access.log" 2>/dev/null | grep -F " cand=$1 " ; }
dev_look() {   # cand run: the one dev look the gate's prelook authorized (dev_snapshot_eval.sh on cf3445eb)
  local cand=$1 R=$2 pre=$GD/$1/prelook.json agg=$L/dev_scores/$2@${SNAP:0:12}.json why rc
  [ "$(jq -r .status "$pre" 2>/dev/null)" = LOOK_AUTHORIZED ] || { log "ABORT: $cand: no authorized look"; return 1; }
  if look_lines "$cand" | grep -q 'V95-DEV-LOOK-START '; then      # a restart: never a second look
    look_lines "$cand" | grep -q 'V95-DEV-LOOK-END ' && { log "$cand: its dev look was taken already"; return 0; }
    log "ABORT: $cand: a dev look started and did not finish (no END line in logs/dev_access.log): stop and ask ($NOREAD)"
    return 1
  fi
  why=$(eval_frozen); [ -z "$why" ] || { log "ABORT: $cand: no dev look taken: $why (stop and ask)"; return 1; }
  [ ! -e "$agg" ] || { log "ABORT: $cand: $agg exists before its look (stop and ask)"; return 1; }
  gpu_acquire "dev look $cand"
  if [ "$cand" = V ] && past_v_cutoff; then      # the GPU wait may pass V's deadline: re-check before the look
    gpu_release
    log "V: past CUTOFF_V ($(pin CUTOFF_V)) after the GPU wait: no dev look; the gate's final records V ABANDONED"
    return 0
  fi
  log "$cand: dev look of $R on GPU $GPU (code $(git -C "$REPO" rev-parse --short=12 HEAD), eval/ $(git -C "$REPO" rev-parse --short=12 HEAD:eval))"
  dev_line "V95-DEV-LOOK-START cand=$cand run=$R prelook_sha256=$(sha "$pre")"
  REPO="$REPO" "$J/dev_snapshot_eval.sh" "$SNAP" "$GPU" "$R" >> "$CL" 2>&1; rc=$?
  dev_line "V95-DEV-LOOK-END cand=$cand run=$R rc=$rc aggregate_sha256=$(sha "$agg")"
  gpu_release
  why=$(eval_frozen); [ -z "$why" ] || { log "ABORT: eval/ or the pinned code changed during $cand's look: $why (stop and ask; $NOREAD)"; return 1; }
  [ $rc = 0 ] && [ -s "$agg" ] || { log "ABORT: $cand: the dev look did not complete (exit $rc): stop and ask ($NOREAD)"; return 1; }
  log "$cand: dev look done (aggregate written; not read here)"
}
outcome() {   # cand: ADOPTED / NOT_ADOPTED / ABANDONED / NOT_BUILT / PENDING / none
  local st
  if [ -s "$GD/$1/final.json" ]; then jq -r .status "$GD/$1/final.json"; return; fi
  st=$(jq -r .status "$GD/$1/prelook.json" 2>/dev/null) || { echo none; return; }
  [ "$st" = LOOK_AUTHORIZED ] && echo PENDING || echo "${st:-none}"
}
soup_of() { case $1 in C1) echo "$C1_SOUP" ;; F1) echo "$F1_SOUP" ;; G1) echo "$G1_SOUP" ;; G5) echo "$G5_SOUP" ;; V) echo "$V_RUN" ;; esac; }
decide() {   # cand: prelook, then (if authorized) the dev look and final; 0 decided, 1 ABORT (stop and ask)
  local cand=$1 rc
  if [ ! -s "$GD/$cand/prelook.json" ]; then
    gate decide --candidate "$cand" --phase prelook >> "$CL" 2>&1; rc=$?
    case $rc in 0|10) ;; *) log "ABORT: $cand prelook exit $rc (refused: $GD/$cand/refused_*): stop and ask"; return 1 ;; esac
  fi
  if [ "$(outcome "$cand")" = PENDING ]; then
    if [ "$cand" = V ] && past_v_cutoff; then      # V is decided by CUTOFF_V at the latest: no look after it
      log "V: after CUTOFF_V ($(pin CUTOFF_V)): no dev look; the gate's final records V ABANDONED"
    else
      dev_look "$cand" "$(soup_of "$cand")" || return 1
    fi
    gate decide --candidate "$cand" --phase final >> "$CL" 2>&1; rc=$?
    case $rc in 0|10) ;; *) log "ABORT: $cand final exit $rc (refused): stop and ask ($NOREAD)"; return 1 ;; esac
  fi
  log "$cand DECIDED: $(outcome "$cand")"
}

# --- pipelines -------------------------------------------------------------------------------------------------------
m1_pinned() { local s; s=$(pin M1_SET); [ -n "$s" ] && [ "$s" != TO_FILL ] && [ "$s" != none ] && [ -n "$(pin_path M1_ITEMS)" ]; }
m1_baseline() {   # rc5 on M1 and the gate's validity check (once), when M1 is pinned
  m1_pinned || return 0
  predict_sets "$RC5_T3" "$C/$RC5_T3/export" m1 || return 1
  [ -s "$GD/M1/validity.json" ] && return 0
  gate check-pins --for M1 > /dev/null 2>&1 || { log "M1: pins for M1 not complete yet"; return 0; }
  gate m1-validity >> "$CL" 2>&1 || { log "ABORT: m1-validity refused or failed: stop and ask"; return 1; }
}
F1_READY=0
f1_scoring() {   # F1's soup and predictions (and its new run's), once sft_t3_08b_v94_d4 is exported
  [ $F1_READY = 1 ] && return 0
  export_ok "$F1_NEW" || return 0
  soup_build 3 "$F1_SOUP" "${RC5_T3_RUNS[@]}" "$F1_NEW" || return 1
  predict_sets "$F1_SOUP" "$C/$F1_SOUP/export" $ALL_SETS || return 1
  predict_sets "$F1_NEW" "$C/$F1_NEW/export" $RUN_SETS || return 1
  judge t3_f1 "$F1_SOUP" "$F1_NEW" || return 1
  F1_READY=1; log "F1 scored (soup, its runs; judged)"
}
mode_t3() {
  local st r ings rc last=0
  wait_pins T3
  predict_sets "$RC5_T3" "$C/$RC5_T3/export" new_v9_ext5 new_v9_ext6 || exit 1
  judge t3_rc5 "$RC5_T3" || exit 1
  while :; do                          # until C1's decision time; F1 and M1 are scored meanwhile
    f1_scoring || exit 1
    m1_baseline || exit 1
    PLAN=$(gate plan --candidate C1 2>> "$CL"); rc=$?
    [ $rc = 0 ] && break
    [ $rc = 3 ] || { log "ABORT: C1 plan refused (exit $rc): stop and ask"; exit 1; }
    if [ $(( $(date +%s) - last )) -ge 3600 ]; then log "C1: $(jq -r .why <<< "$PLAN")"; last=$(date +%s); fi
    sleep "$POLL"
  done
  log "C1 plan: $PLAN"
  st=$(plan_field .status)
  if [ "$st" = GO ]; then
    mapfile -t ings < <(jq -r '.ingredients[]' <<< "$PLAN")
    soup_build 3 "$C1_SOUP" "${ings[@]}" || exit 1
    predict_sets "$C1_SOUP" "$C/$C1_SOUP/export" $ALL_SETS || exit 1
    if m1_pinned; then m1_baseline || exit 1; predict_sets "$C1_SOUP" "$C/$C1_SOUP/export" m1 || exit 1; fi
    for r in "${ings[@]}"; do predict_sets "$r" "$C/$r/export" $RUN_SETS || exit 1; done
    judge t3_c1 "$C1_SOUP" "${ings[@]}" || exit 1
  fi
  decide C1 || exit 1
  case $(outcome C1) in
    ADOPTED) log "Track 3: C1 ships; F1 is not decided (plan section 5 order)"; log "end"; return 0 ;;
    NOT_ADOPTED|ABANDONED) ;;
    *) log "ABORT: C1 outcome $(outcome C1)"; exit 1 ;;
  esac
  plan_wait F1 || exit 1
  if [ "$(plan_field .status)" = GO ]; then f1_scoring || exit 1; [ $F1_READY = 1 ] || { log "ABORT: F1 not scored"; exit 1; }; fi
  decide F1 || exit 1
  log "Track 3 decided: C1 $(outcome C1), F1 $(outcome F1) (rc5 stays unless one is ADOPTED)"; log "end"
}
mode_t2() {
  local r ings
  wait_pins T2
  predict_sets "$RC5_T2" "$C/$RC5_T2/export" new_v9_ext5 new_v9_ext6 || exit 1
  judge t2_rc5 "$RC5_T2" || exit 1
  plan_wait G1 || exit 1
  if [ "$(plan_field .status)" = GO ]; then
    mapfile -t ings < <(jq -r '.ingredients[]' <<< "$PLAN")
    soup_build 2 "$G1_SOUP" "${ings[@]}" || exit 1
    predict_sets "$G1_SOUP" "$C/$G1_SOUP/export" $ALL_SETS || exit 1
    for r in "${ings[@]}"; do [ "$r" = "$RC5_T2" ] || predict_sets "$r" "$C/$r/export" $RUN_SETS || exit 1; done
    judge t2_g1 "$G1_SOUP" "${ings[@]}" || exit 1
  fi
  decide G1 || exit 1
  log "end"
}
mode_g5() {
  local r ings
  wait_pins T2
  plan_wait G5 || exit 1
  if [ "$(plan_field .status)" = GO ]; then
    mapfile -t ings < <(jq -r '.ingredients[]' <<< "$PLAN")
    soup_build 2 "$G5_SOUP" "${ings[@]}" || exit 1
    predict_sets "$G5_SOUP" "$C/$G5_SOUP/export" $ALL_SETS || exit 1
    for r in "${G5_NEW[@]}"; do predict_sets "$r" "$C/$r/export" $RUN_SETS || exit 1; done
    judge t2_g5 "$G5_SOUP" "${G5_NEW[@]}" || exit 1
  fi
  decide G5 || exit 1
  log "end"
}
mode_v() {
  local P
  wait_pins T2
  plan_wait V || exit 1
  if [ "$(plan_field .status)" = GO ]; then
    P=$(plan_field .parent)
    wise_build "$P" || exit 1
    predict_sets "$V_RUN" "$C/$V_RUN/export" $ALL_SETS || exit 1
    judge t2_v "$V_RUN" || exit 1
  fi
  decide V || exit 1
  log "end"
}
m8_folder() {   # model label: sets M8_SNAP (default thinking: the snapshot as it is) and M8_NT (non-thinking folder)
  local model=$1 label=$2 tmpl d f
  if [ "$model" = Qwen/Qwen3.5-9B ]; then           # D6's trigger: the pinned snapshot that V is built from
    M8_SNAP=$(pin STOCK_9B_SNAPSHOT)
  else
    M8_SNAP=$(ls -d "$HF_HUB/models--${model%%/*}--${model#*/}/snapshots/"* 2>/dev/null | head -1)
  fi
  [ -n "$M8_SNAP" ] && [ -f "$M8_SNAP/config.json" ] || { log "ABORT: no cached snapshot of $model (no download here)"; return 1; }
  tmpl=${M8_TEMPLATE:-$(pin_path NONTHINK_TEMPLATE)}
  [ -f "$tmpl" ] || { log "ABORT: no non-thinking template ($tmpl)"; return 1; }
  d=$V95/m8_models/${label}_nothink
  if [ ! -d "$d" ]; then
    rm -rf "$d.tmp"; mkdir -p "$d.tmp"
    for f in "$M8_SNAP"/*; do
      case ${f##*/} in chat_template.jinja|tokenizer_config.json) ;; *) ln -s "$(readlink -f "$f")" "$d.tmp/${f##*/}" ;; esac
    done
    cp "$tmpl" "$d.tmp/chat_template.jinja"
    if [ -f "$M8_SNAP/tokenizer_config.json" ]; then
      if jq -e 'has("chat_template")' "$M8_SNAP/tokenizer_config.json" >/dev/null 2>&1; then
        jq --rawfile t "$tmpl" '.chat_template = $t' "$M8_SNAP/tokenizer_config.json" > "$d.tmp/tokenizer_config.json" || return 1
      else
        cp "$M8_SNAP/tokenizer_config.json" "$d.tmp/tokenizer_config.json"
      fi
    fi
    mv "$d.tmp" "$d"
  fi
  M8_NT=$d
  log "M8 $label: non-thinking folder $d: stock files linked, chat template $(sha "$d/chat_template.jinja") (stock" \
      "$(sha "$M8_SNAP/chat_template.jinja")); template diff: $(diff "$M8_SNAP/chat_template.jinja" "$d/chat_template.jinja" | grep -c '^[<>]') lines"
}
mode_m8() {
  local model=${1:-Qwen/Qwen3.5-9B} label=${2:-stock_qwen35_9b}
  case $label in *[!A-Za-z0-9_.-]*|"") log "ABORT: label '$label'"; exit 1 ;; esac
  wait_pins M8
  [ -s "$GD/M8_$label/m8.json" ] && { log "M8 $label recorded already"; log "end"; return 0; }
  m8_folder "$model" "$label" || exit 1
  predict_sets "${label}_nothink" "$M8_NT" unseen_v92 || exit 1
  predict_sets "${label}_think" "$M8_SNAP" unseen_v92 || exit 1
  judge "m8_$label" "${label}_nothink" "${label}_think" || exit 1
  gate m8 --label "$label" --model "$model" >> "$CL" 2>&1 || { log "ABORT: gate m8 refused or failed: stop and ask"; exit 1; }
  log "end"
}

if [ "${CHAIN_V95_EVAL_TEST:-0}" = 1 ]; then return 0 2>/dev/null || exit 0; fi   # tests: functions only

case $MODE in t3|t2|g5|v|m8) ;; *) echo "usage: chain_v95_eval.sh t3|t2|g5|v|m8 [model_id [label]]"; exit 2 ;; esac
gpus_ok || { echo "chain_v95_eval.sh: GPUS '$GPUS' must name only GPUs 0, 1, 2, 7 (3-6 are the user's)"; exit 2; }
mkdir -p "$V95" "$JD" "$GD" "$LK"
exec 9>"$L/chain_v95_eval_$MODE.lock"
flock -n 9 || { echo "chain_v95_eval.sh: another $MODE instance holds $L/chain_v95_eval_$MODE.lock"; exit 1; }
log "start $MODE (GPUs $GPUS; pid $$; job sha256 $(sha "$0"))"
case $MODE in
  t3) mode_t3 ;;
  t2) mode_t2 ;;
  g5) mode_g5 ;;
  v) mode_v ;;
  m8) shift; mode_m8 "$@" ;;
esac
