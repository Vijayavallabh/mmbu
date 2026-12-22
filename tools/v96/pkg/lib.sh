#!/bin/bash
# Shared by package_n2.sh and package_n3.sh (tools/v96/INTERFACES.md section 8), which check this file's sha256 before
# they source it and set CAND, TRACK, REPO_ID, RUN, NAME, PREV_NAME, STEPS and the candidate's own functions. Adapted from
# scratch/xp_t3/chain/x_after_decide.sh with the fixes of its two reviews: a stale file at the Hub stops (never deleted),
# Hub calls have time limits and their reads retry with longer waits, a non-decision is STOPPED and never SKIPPED, the
# scripts are hashed again before the freeze and the upload, and the freezes are listed again just before the write.
RC_FATAL=3                                         # a step's rc 3 is never retried automatically
A=/home/prachh/work/mmbu/scratch                   # reviewed tools and synthetic images: read only, by sha256, in TEST mode too
READ_ONLY_INPUTS="4ff62dafe95abe72ff92cba4271fc1744019882a417b6f6a890be1d07c8d526d final-pkg-1210/tools/large_images.py
66f0c6b74169357807597797421e8af719bcfb714961a2c6e9547c7f9be6dd2c final-pkg-1210/tools/known_issue_text.py
f4f33ff62228f7cf2e1d92f6647d51d876e5612ff37d2397b46e2a986db1b090 final-pkg-1210/tools/dev_summary.py
7f0606b012849b345bfb80f47aa2c3a7cdd51933723381cdbe742860a4dd58ac final-pkg-1210/large_images/synthetic_4096x4096.jpg
75c4069a664304a601e5fbc27b55e378b0968aac99fbf243ffa842621aed0565 final-pkg-1210/large_images/synthetic_6000x4000.jpg
27c0ddd685828afae192a256061acd88fb32a05e0efcb2be7afc2d53cc2bd5d0 final-pkg-1210/large_images/synthetic_8192x1024.jpg
7776f27b7ed398afa73509a9c1ee5690b75ac408332099a5fb147a0a59207b7c rc6_t3/weights_check_v94.py
19839d9b15e5d1e8a43ac94926532f8e38d8f3d0e91c374c51905ecd5b33b4f5 rc6_t3/token_set_diff.py
b8b31f24d79e10af062b3548195149b420c6c36ed9d30be7099a03d2df0155e8 rc6_t3/pkg_diff_v93s.py
271eab562a510de4b70a66604a0dc3763414525b2d66b27c48be5d1d37b1c2d4 rc4_t2/stock_identity.py
d343ed33f5230081af616858f25cc7a00aae64dbbf16eba6fac4f2e46fa26b5e rc4_t2/tensor_diff.py
c9741f35fbda82980905a9cd79211181ce1633564d32168876e6e5a9e21a1bfb rc4_t2/mem_issue_text.py
e88cac4b5784eec48d46dc9d6b494387d8cc338911772b8f525b02908239951a ../release/rc3_work_requests/p1_items.jsonl
6ae0e27e89d7c43af48e9abf24737ec5271cac5fedfb39170ac1d9db17df5147 ../release/rc3_work_requests/p2_items.jsonl"
FT=$A/final-pkg-1210
P1=$A/../release/rc3_work_requests/p1_items.jsonl; P2=$A/../release/rc3_work_requests/p2_items.jsonl
DEV_SNAPSHOT=cf3445ebef3544cb974ee48926554502da9efa38
CODE_TREES=(package eval data_engine configs train pyproject.toml uv.lock docs/training_data_inventory.csv
            docs/license_ledger.csv)               # tools/ is left out: PINS.txt changes there; our helpers go by sha256
TEXT_GEN="part of the question wording comes from paraphrases of our question templates generated with Qwen/Qwen3.5-35B-A3B-FP8 (Apache-2.0)"
GPU_ORDER="2 7 1 0"
UPLOAD_MIN=1800                                    # no upload starts with less than this left to UPLOAD_LATEST

# --- copied unchanged from tools/v96/v96_gpu.sh (a test compares them) ---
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
# --- end of the copy ---

refuse() { echo "REFUSED: $*" >&2; exit 2; }
v96_paths() {  # the folders of INTERFACES.md; TEST mode moves them all under V96_TEST_ROOT
  local v
  if [ "${V96_TEST:-0}" = 1 ]; then
    ROOT=$(readlink -f "${V96_TEST_ROOT:-/nonexistent}") || refuse "V96_TEST_ROOT is not a folder"
    [[ $ROOT == /home/prachh/work/tmp/?* && -d $ROOT ]] || refuse "V96_TEST_ROOT must be a folder under /home/prachh/work/tmp/"
    date -d "${V96_TEST_NOW:-x}" +%s > /dev/null 2>&1 || refuse "TEST mode needs V96_TEST_NOW"
    TEST=1; W=$ROOT; MAIN=$ROOT/main; ND=$ROOT/nd; HUB_CACHE=$ROOT/hub
  else
    [ -z "$(compgen -v V96_TEST)" ] || refuse "$(compgen -v V96_TEST | tr '\n' ' ')set without V96_TEST=1"
    TEST=0; W=/home/prachh/work/mmbu; MAIN=/home/prachh/v/mmbu; ND=$MAIN/.claude/worktrees/newdata-v96
    HUB_CACHE=/home/prachh/work/cache/huggingface/hub
  fi
  L=$W/logs; E=$W/eval_v96; P=$W/scratch/v96_prep; C=$W/scratch/coordinator; REL=$W/release
  PINS=$ND/tools/v96/PINS.txt; X_FINAL=$W/eval_moe/gate/X/final.json; X_PRELOOK=$W/eval_moe/gate/X/prelook.json
  if [ $TEST = 1 ]; then
    for v in "$L" "$E/locks" "$P" "$C/package_$CAND" "$REL/trim" "$REL/${NAME:-x}" "$W/ckpt" "$W/sft" "$ND" "$MAIN"; do
      [[ $(readlink -m "$v") == "$ROOT"/* ]] || refuse "$v leaves the TEST root"
    done
  fi
}

now() { date +%s; }                                # TEST mode replaces now, sleep, nvidia-smi, pgrep and gpu_run (stubs.sh)
iso() { date -Is -d "@$(now)"; }
log() { echo "$(iso) $*" | tee -a "$LOG"; }
pin() { sed -n "s/^$1=//p" "$PINS"; }              # the value of a PINS.txt key
sha() { sha256sum -- "$1" 2>/dev/null | cut -c1-64; }
cpu() { ( cd "$ND" && env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= PYTHONPATH="$ND" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
            OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --no-sync python "$@" ); }
net() {  # seconds args...: a Hub call with a time limit; timeout's own child is python, so its KILL cannot leave an upload running
  local t=$1; shift
  ( cd "$ND" && env -u VIRTUAL_ENV -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE CUDA_VISIBLE_DEVICES= PYTHONPATH="$ND" \
      uv run --no-sync timeout --foreground -k 60 "$t" python "$@" )
}

# --- stops and failures: chain_state/ -----------------------------------------------------------------------------------
CUR=""; CUR_N=0
give_back() { [ -z "$CUR" ] || echo $((CUR_N - 1)) > "$STATE/$CUR.attempts"; }   # a stop is no failed attempt
stop_exit() { give_back; echo "$(iso) $2" > "$STATE/STOPPED"; log "STOPPED: $2"; exit "$1"; }
fail_final() { echo "$1 $(iso) $2" > "$STATE/FAILED"; log "FAILED at $1: $2"; exit 1; }
x_guard() {  # N3 only: X must be decided and not PASSED
  [ "$CAND" = n3 ] || return 0
  case $(v96_x_state) in
    DECIDED) ;;
    PASSED) stop_exit 2 "X is PASSED: N3 is not packaged, frozen or uploaded; ask the coordinator" ;;
    *) stop_exit 2 "X has no readable decision, though N3 needs one: ask the coordinator" ;;
  esac
}
guard() {  # after every wait and before every stage
  [ ! -e "$STATE/STOP" ] || stop_exit 4 "chain_state/STOP is present: remove it and arm again"
  [ "$(now)" -lt "$UL" ] || stop_exit 2 "past UPLOAD_LATEST ($UPLOAD_LATEST)"
  x_guard
}
DEVPID=""
on_signal() {  # stops only the GPU run that this chain started (its own process group)
  if [ -n "$DEVPID" ]; then kill -TERM -- "-$DEVPID" 2>/dev/null; command sleep 5; kill -KILL -- "-$DEVPID" 2>/dev/null; fi
  echo "$(iso) signal" > "$STATE/STOPPED"; log "STOPPED by a signal (arm again: the interrupted step has used one attempt)"
  exit 143
}

STEP_WHY=""; STEP_NOTE=""
run_step() {  # one run and one automatic resume; steps 5 and 8 (a dev access, an upload commit) are never repeated by themselves
  local name=$1 fn=step_${1#*_} max=2 n rc
  case $name in 5_*|8_*) max=1 ;; esac
  [ -e "$STATE/$name.done" ] && { log "step $name: done already"; return 0; }
  while :; do
    CUR=""
    [ "$name" = 9_verify ] || guard
    [ "${STOP_BEFORE:-}" != "$name" ] || stop_exit 5 "STOP_BEFORE=$name"
    n=$(cat "$STATE/$name.attempts" 2>/dev/null || echo 0)
    [ "$n" -lt $max ] || fail_final "$name" "${STEP_WHY:-an earlier run was interrupted}; no attempt left"
    n=$((n + 1)); CUR=$name; CUR_N=$n
    [ $n = 1 ] || echo "$(iso) attempt $n" > "$STATE/${name}_resumed"
    echo $n > "$STATE/$name.attempts"
    STEP_WHY=""; STEP_NOTE=""; log "step $name: attempt $n"
    "$fn"; rc=$?
    if [ $rc = 0 ]; then
      CUR=""; echo "$(iso) ${STEP_NOTE:-ok}" > "$STATE/$name.done"; log "step $name: ok${STEP_NOTE:+ ($STEP_NOTE)}"; return 0
    fi
    CUR=""; v96_gpus_drop; log "step $name: attempt $n failed: ${STEP_WHY:-rc $rc}"
    [ $rc != $RC_FATAL ] || fail_final "$name" "${STEP_WHY:-rc $rc}"
    [ $n -ge $max ] || sleep 120 8>&-      # a waiting sleep never keeps the driver's lock
  done
}
need() { STEP_WHY=$1; shift; "$@" >> "$W_LOG" 2>&1 || return 1; STEP_WHY=""; }   # reason command...

# --- code and inputs ------------------------------------------------------------------------------------------------------
helpers_ok() {  # the chain itself, its helpers and the read-only inputs are the checked bytes
  local x f h
  [ "$(sha "$SELF")" = "$SELF_SHA" ] || { STEP_WHY="$SELF changed while it ran"; return 1; }
  for x in $HELPERS; do [ "$(sha "$HERE/pkg/${x#*:}")" = "${x%%:*}" ] || { STEP_WHY="helper ${x#*:} changed"; return 1; }; done
  while read -r h f; do [ "$(sha "$A/$f")" = "$h" ] || { STEP_WHY="$A/$f is not the reviewed file"; return 1; }
  done <<< "$READ_ONLY_INPUTS"
}
code_ok() {  # ND on its branch, the code trees equal CODE_COMMIT's, nothing uncommitted in them
  local p
  [ "$(git -C "$ND" rev-parse --abbrev-ref HEAD)" = newdata-v96 ] || { STEP_WHY="$ND is not on newdata-v96"; return 1; }
  p=$(git -C "$ND" status --porcelain -- "${CODE_TREES[@]}") && [ -z "$p" ] || { STEP_WHY="uncommitted changes in $ND"; return 1; }
  git -C "$ND" diff --quiet "$CODE_COMMIT" HEAD -- "${CODE_TREES[@]}" || { STEP_WHY="the code at $ND's HEAD differs from $CODE_COMMIT"; return 1; }
}
pins_ok() {  # the pinned chain and log are this one; PINS.txt passes and was independently checked
  local K=${CAND^^}
  [ "$(pin "${K}_PACKAGE_CHAIN")" = "$SELF_SHA  $SELF" ] || { STEP_WHY="${K}_PACKAGE_CHAIN in PINS.txt is not this chain"; return 1; }
  [ "$(pin "${K}_PACKAGE_LOG")" = "$LOG" ] || { STEP_WHY="${K}_PACKAGE_LOG in PINS.txt is not $LOG"; return 1; }
  [ "$(awk -v s="$(sha "$PINS")" '$1 == s { w = $2 } END { print w }' "$P/round/V96_PINS_CHECKED.txt" 2>/dev/null)" = PASS ] \
    || { STEP_WHY="the last line for PINS.txt in V96_PINS_CHECKED.txt is missing or not PASS"; return 1; }      # as in n_gate.py
  cpu tools/v96/n_gate.py check-pins --for "$K" >> "$W_LOG" 2>&1 || { STEP_WHY="n_gate.py check-pins --for $K refused"; return 1; }
}
data_ok() {  # v9.6a is the verified freeze
  local d=$W/sft/v96a v=$P/round/V96A_VERIFIED.json m
  m=$(sha "$d/FREEZE_MANIFEST.json")
  [ "$(jq -r '[.verdict, .minimum_wave_ok, .manifest_sha256] | map(tostring) | join(" ")' "$v" 2>/dev/null)" = "PASS true $m" ] \
    || { STEP_WHY="V96A_VERIFIED.json does not pass this FREEZE_MANIFEST.json"; return 1; }
  [ "$(pin V96A_FREEZE_MANIFEST)" = "$m  $d/FREEZE_MANIFEST.json" ] || { STEP_WHY="V96A_FREEZE_MANIFEST in PINS.txt is another file"; return 1; }
  [ "$(jq -r .d_sha "$v")" = "$(sha "$d/full.jsonl")" ] || { STEP_WHY="full.jsonl is not the verified file"; return 1; }
  [ "$(jq -r '.verify["frozen_full.meta.jsonl_sha256"]' "$d/FREEZE_MANIFEST.json")" = "$(sha "$d/full.meta.jsonl")" ] \
    || { STEP_WHY="full.meta.jsonl is not the frozen file"; return 1; }
}
facts() {  # cand out text
  cpu "$HERE/pkg/disclosures.py" facts --cand "$1" --meta "$W/sft/v96a/full.meta.jsonl" --old-meta "$W/sft/v94/full.meta.jsonl" \
    --verified "$P/round/V96A_VERIFIED.json" --shards "$W/v9/shards" --export "$EXPORT" --out "$2" --text "$3"
}
prev_params() { jq -rs --arg t "track$TRACK" --arg d "$PREV" '[.[].packages[$t] | select(.dir == $d) | .params][0]' "$REL"/FREEZE_FINAL_*.json; }

# --- 0_wait -----------------------------------------------------------------------------------------------------------------
status_of() { jq -r 'if .test == true then "TEST " else "" end + (.status // "none")' "$1" 2>/dev/null || echo unreadable; }
decision() {  # the gate's word, from .status alone: final.json, else a prelook that ended the decision
  local g=$E/gate/${CAND^^} s=WAIT
  if [ -s "$g/final.json" ]; then s=$(status_of "$g/final.json")
  elif [ -s "$g/prelook.json" ]; then s=$(status_of "$g/prelook.json"); [[ $s == *ADOPTED && $s != *NOT_ADOPTED ]] && s=unreadable; fi
  case $TEST:$s in 1:TEST\ *) s=${s#TEST } ;; 0:TEST\ *) s="a TEST record" ;; esac
  echo "$s"
}
wait_decision() {
  local s last="" t=0
  while :; do
    [ ! -e "$STATE/STOP" ] || stop_exit 4 "chain_state/STOP is present: remove it and arm again"
    s=$(decision)
    case $s in
      ADOPTED) log "${CAND^^} ADOPTED (.status of final.json; nothing else of it is read)"; return 0 ;;
      NOT_ADOPTED|ABANDONED) echo "$(iso) ${CAND^^} $s" > "$STATE/SKIPPED"; log "SKIPPED: ${CAND^^} $s; nothing is packaged"; exit 0 ;;
    esac
    [ "$(now)" -lt "$UL" ] || stop_exit 2 "no decision by UPLOAD_LATEST ($UPLOAD_LATEST); last word: $s"
    [ "$s" = "$last" ] && [ $(($(now) - t)) -lt 21600 ] || { log "waiting for ${CAND^^}'s decision: $s"; last=$s; t=$(now); }
    sleep 300 8>&-
  done
}

# --- the steps ----------------------------------------------------------------------------------------------------------------
hub() {  # tries command args...: a read-only Hub call, tried again after longer waits; its JSON line goes to HUB
  local tries=$1 k w; shift
  local off=(); [ $TEST = 0 ] || off=(--offline "$ROOT/hub/head.json")
  for ((k = 1; ; k++)); do
    HUB=$(net 600 "$HERE/pkg/hub.py" "$@" --repo "$REPO_ID" "${off[@]}" 2>> "$W_LOG" | tail -1)
    [ "$(jq -r 'has("exists")' <<< "$HUB" 2>/dev/null)" = true ] && return 0
    [ $k -lt "$tries" ] || return 1
    w=$((k < 5 ? 60 * 2 ** (k - 1) : 900)); log "the Hub could not be read ($W_LOG); again in $w s"; sleep $w 8>&-
    [ "$(now)" -lt "$UL" ] || return 1
  done
}
hub_private() {
  log "hub: $HUB"
  [ "$(jq -r .exists <<< "$HUB")" = true ] || { STEP_WHY="$REPO_ID does not exist: the chain never creates a repo"; return 1; }
  [ "$(jq -r .private <<< "$HUB")" = true ] || { STEP_WHY="$REPO_ID is not private: refusing"; return 1; }
  [ "$(jq -c .stale <<< "$HUB")" = '[]' ] || { STEP_WHY="the head holds files that the package lacks: $(jq -c .stale <<< "$HUB"). The chain never deletes; the coordinator decides"; return 1; }
}
step_preflight() {
  local n free; mkdir -p "$WORK/logs" || return 1
  helpers_ok && code_ok && pins_ok && data_ok || return $RC_FATAL
  free=$(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9)
  [ "$free" -ge 300 ] || { STEP_WHY="only $free GB are free, 300 are needed"; return $RC_FATAL; }
  [ -s "$EXPORT/config.json" ] && [ -s "$BASE_DIR/config.json" ] || { STEP_WHY="no export at $EXPORT, or no base snapshot"; return $RC_FATAL; }
  export_ok || return $RC_FATAL
  n=$(jq -rs --arg t "track$TRACK" 'max_by(.frozen_at) | .packages[$t].dir' "$REL"/FREEZE_FINAL_*.json)
  [ "$n" = "$PREV" ] || { STEP_WHY="the newest freeze names $n for track $TRACK, not $PREV: the candidate changed; stop and ask"; return $RC_FATAL; }
  need "the disclosure facts failed ($W_LOG)" facts "$CAND" "$WORK/facts.json" "$WORK/form_numbers.md" || return $RC_FATAL
  hub 5 head --expect-dir "$PREV" || { STEP_WHY="the Hub could not be read"; return 1; }
  hub_private || return $RC_FATAL
  STEP_NOTE="code ${CODE_COMMIT:0:12}, pins, verified v9.6a, $free GB free, private repo without stale files"
}
set_aside() {  # a folder that an interrupted attempt of this chain left behind is moved away, never deleted or reused
  [ -e "$1" ] || { echo "$(iso) $1" > "$STATE/$2.started"; return 0; }
  [ -e "$STATE/$2.started" ] || { STEP_WHY="$1 exists and is not this chain's"; return 1; }
  chmod u+w "$1" && mv "$1" "$1.failed_$(date -d "@$(now)" +%Y%m%dT%H%M%S)"
}
listing() { (cd "$PKG" && sha256sum -- *) > "$WORK/$1"; }
validate() {  # tag [--final]: validate, 0 errors; warnings are logged
  cpu -m package.validate_submission "$PKG" ${2:-} > "$WORK/validate_$1.json" 2>> "$W_LOG"
  [ "$(jq -c '[.ok, .errors]' "$WORK/validate_$1.json" 2>/dev/null)" = '[true,[]]' ] || { STEP_WHY="validate ${2:-} found errors ($WORK/validate_$1.json)"; return 1; }
  log "validate $1: 0 errors, $(jq '.warnings | length' "$WORK/validate_$1.json") warnings"
}
params() {  # tag: P recounted, and as expected
  local lim=(); [ "$TRACK" = 2 ] || lim=(--limit 4000000000)
  cpu -m package.param_count "$PKG" "${lim[@]}" > "$WORK/param_count_$1.json" 2>> "$W_LOG" \
    && cpu "$HERE/pkg/checks.py" params --track "$TRACK" --count "$WORK/param_count_$1.json" --previous-params "$(prev_params)" "${TRIM_ARGS[@]}" >> "$W_LOG" 2>&1 \
    || { STEP_WHY="P is not the expected count ($WORK/param_count_$1.json, $W_LOG)"; return 1; }
}
render() {  # [text-only args]: package.submission, then what NA-9 adds
  need "package.submission failed ($W_LOG)" cpu -m package.submission "${BUILD[@]}" "$@" \
    && need "disclosures.py apply failed ($W_LOG)" cpu "$HERE/pkg/disclosures.py" apply --facts "$WORK/facts.json" --package "$PKG"
}
files_check() { need "the package's files are not the previous package's with new weights and texts ($W_LOG)" \
                  cpu "$HERE/pkg/checks.py" files --track "$TRACK" --package "$PKG" --previous "$PREV" "${TRIM_ARGS[@]}"; }
step_build() {
  code_ok || return $RC_FATAL
  set_aside "$PKG" 3_build || return $RC_FATAL
  render || return 1
  need "the package's files differ from the export's ($W_LOG)" cpu -m package.identity_check files --export "$SRC" --repo "$PKG" --out "$WORK/files_vs_export.json" || return 1
  validate build && params build && files_check || return 1
  listing sha256_build.txt; STEP_NOTE="$PKG"
}
gpu_take() {  # one free GPU, in packaging order; its locks are held until v96_gpus_drop
  local g t=0
  while :; do
    guard
    for g in $GPU_ORDER; do
      if v96_gpus_take "$g"; then guard; GPU=$g; log "GPU $g: locks held, empty three times a minute apart"; return 0; fi
    done
    [ $(($(now) - t)) -lt 3600 ] || { log "waiting for a free GPU of $GPU_ORDER"; t=$(now); }
    sleep 300 8>&-
  done
}
gpu_run() {  # log python-args...: vLLM 0.32.0 on $GPU, offline, at most an hour, in its own process group
  local out=$1 rc env=$MAIN/envs/compat-vllm032; shift
  ( cd "$ND" && source "$env/env.sh" && unset VIRTUAL_ENV \
      && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONPATH="$ND" OMP_NUM_THREADS=4 \
           MKL_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0 FLASHINFER_WORKSPACE_BASE="$VLLM_CACHE/fi_ws/compat-vllm032" \
           VLLM_CACHE_ROOT="$VLLM_CACHE/vllm" TRITON_CACHE_DIR="$VLLM_CACHE/triton" CUDA_CACHE_PATH="$VLLM_CACHE/nv" \
           CUDA_VISIBLE_DEVICES="$GPU" VLLM_USE_FLASHINFER_SAMPLER=0 \
      && mkdir -p "$FLASHINFER_WORKSPACE_BASE" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" \
      && exec timeout -k 60 3600 uv run --project "$env" --no-sync python "$@" ) > "$out" 2>&1 &
  DEVPID=$!; wait "$DEVPID"; rc=$?; DEVPID=""; return $rc
}
gpu_part() {  # label output args...: a part that finished in an earlier attempt is not run again
  local lab=$1 out=$2; shift 2
  [ ! -e "$STATE/4_gpu.$lab.ok" ] || { log "gpu $lab: done already"; return 0; }
  guard; code_ok || return 1
  gpu_run "$WORK/logs/$lab.log" "$@" && [ -s "$out" ] || { STEP_WHY="gpu $lab failed ($WORK/logs/$lab.log)"; return 1; }
  iso > "$STATE/4_gpu.$lab.ok"
  log "gpu $lab: ok; failed allocations logged: $(grep -c 'memory allocation failed with OOM' "$WORK/logs/$lab.log")"
}
dry_run() { gpu_part "$1" "$WORK/$1/dry_run.json" -m package.dry_run --repo "$PKG" --p1 "$P1" --p2 "$P2" --out "$WORK/$1" \
              --gpu-index "$GPU" --sequential 50 --non-selection compat "${@:2}"; }
large_images() {
  local i=("$FT"/large_images/synthetic_{4096x4096,6000x4000,8192x1024}.jpg); mkdir -p "$WORK/large_images"
  gpu_part large_images "$WORK/large_images/large_images.json" "$FT/tools/large_images.py" --repo "$PKG" --track "$TRACK" --team-name Mithrl \
    --images "${i[@]}" --p1 "$P1" --p2 "$P2" --out "$WORK/large_images" --gpu-index "$GPU" \
    && need "known_issue_text.py failed ($W_LOG)" cpu "$FT/tools/known_issue_text.py" "$WORK/large_images/large_images.json" \
         "$WORK/logs/large_images.log" "$WORK/known_issues_large_images.txt"
}
step_gpu() {
  local rc; helpers_ok && code_ok || return $RC_FATAL
  gpu_take; gpu_parts; rc=$?; v96_gpus_drop
  [ $rc = 0 ] && STEP_NOTE="GPU $GPU"; return $rc
}
step_dev_examples() {  # rc6's route: a guarded dev access outside the one look (OP11), so never without the coordinator's word
  local f=$WORK/dev_examples.json rc
  if [ ! -e "$f" ]; then
    [ "${DEV_EXAMPLES_OK:-0}" = 1 ] || stop_exit 2 "the dev examples need DEV_EXAMPLES_OK=1 (OP11): arm again with it"
    helpers_ok && code_ok || return $RC_FATAL
    gpu_take
    log "dev examples: one guarded read of the dev snapshot by eval.harness_replica.sanity.dev_examples"
    gpu_run "$WORK/logs/dev_examples.log" -m eval.harness_replica.sanity.dev_examples --repo "$PKG" --snapshot "$DEV_SNAPSHOT" --out "$f"; rc=$?
    v96_gpus_drop
    [ $rc = 0 ] && [ -s "$f" ] || { STEP_WHY="the dev examples failed (rc $rc; a dev access is not repeated automatically)"; return $RC_FATAL; }
  fi
  cpu "$FT/tools/dev_summary.py" "$f" > "$WORK/dev_summary.json" 2>> "$W_LOG" \
    && cpu "$FT/tools/dev_summary.py" "$PREV_DEV" > "$WORK/dev_summary_previous.json" 2>> "$W_LOG" \
    && cpu "$HERE/pkg/checks.py" devrule --new "$WORK/dev_summary.json" --prev "$WORK/dev_summary_previous.json" --package "$PKG" >> "$W_LOG" 2>&1 \
    || { STEP_WHY="the dev examples do not fit this package or the previous selection rule ($W_LOG)"; return $RC_FATAL; }
  STEP_NOTE="$f"
}
step_checks() {
  local x args=(); code_ok || return $RC_FATAL
  while IFS= read -r x; do [ -z "$x" ] || args+=(--known-issue "$x"); done < "$WORK/known_issues.txt"
  [ -w "$PKG" ] || chmod u+w "$PKG" "$PKG"/* || return 1        # an earlier attempt stopped after chmod a-w
  render --text-only --dry-run-json "$WORK/dryrun_default/dry_run.json" --dev-examples "$WORK/dev_examples.json" "${args[@]}" "${EXTRA_TEXT[@]}" || return 1
  validate final --final && params final && files_check || return 1
  need "MMBU_EVAL.md does not render the dev examples ($W_LOG)" cpu "$HERE/pkg/checks.py" devmd --package "$PKG" --work "$WORK" || return 1
  need "a grader-directed string, think tag or code fence in the replies ($W_LOG)" cpu "$HERE/pkg/checks.py" replies --work "$WORK" || return 1
  need "a private reference, e-mail or TODO in the texts ($W_LOG)" cpu "$HERE/pkg/checks.py" private --package "$PKG" || return 1
  need "pkg_diff failed" cpu "$A/rc6_t3/pkg_diff_v93s.py" "$PREV" "$PKG" || return 1
  weights_check || return 1
  listing sha256_checked.txt
  x=$(sort "$WORK/sha256_build.txt" "$WORK/sha256_checked.txt" | uniq -u | sed 's/^[0-9a-f]*  //' | sort -u | grep -vxE 'README.md|TRAINING_DATA.md|MMBU_EVAL.md')
  [ -z "$x" ] || { STEP_WHY="files other than the texts changed since the build: $x"; return $RC_FATAL; }
  chmod a-w "$PKG"/* "$PKG" && listing sha256_readonly.txt && cmp -s "$WORK/sha256_readonly.txt" "$WORK/sha256_checked.txt" \
    || { STEP_WHY="the package could not be made read-only"; return 1; }
  STEP_NOTE="validate --final 0 errors; package read-only"
}
step_freeze() {
  local out rc k
  helpers_ok && code_ok && pins_ok || return $RC_FATAL
  [ "$(decision)" = ADOPTED ] || { STEP_WHY="final.json no longer reads ADOPTED"; return $RC_FATAL; }
  exec 7>>"$REL/.freeze.lock"; flock -w 3600 7 || { exec 7>&-; STEP_WHY="the freeze lock is busy"; return 1; }
  for k in 1 2 3; do
    out=$(cpu "$HERE/pkg/make_freeze.py" --release "$REL" --cand "$CAND" --run "$RUN" --base-model "$BASE" --package "$PKG" --work "$WORK" \
            --previous "$PREV" --export "$EXPORT" --final "$E/gate/${CAND^^}/final.json" --code-commit "$CODE_COMMIT" --chain "$SELF" \
            --facts "$WORK/facts.json" --now "$(iso)" 2>> "$W_LOG"); rc=$?
    [ $rc = 75 ] || break
  done
  exec 7>&-; log "freeze: $out"
  [ $rc = 0 ] || { STEP_WHY="make_freeze.py: ${out:-rc $rc, $W_LOG}"; return $RC_FATAL; }
  sed -n 's/^\(wrote\|exists and matches:\) \(\/[^ ]*\) sha256 .*/\2/p' <<< "$out" > "$STATE/freeze_path"
  [ -s "$(cat "$STATE/freeze_path")" ] || { STEP_WHY="no freeze file"; return $RC_FATAL; }
  STEP_NOTE=$(cat "$STATE/freeze_path")
}
frozen_ok() {  # the package on disk is the frozen one
  listing sha256_upload.txt && cmp -s "$WORK/sha256_upload.txt" "$WORK/sha256_readonly.txt" \
    && [ "$(jq -r --arg t "track$TRACK" '.packages[$t].files | to_entries[] | .value.sha256 + "  " + .key' "$1" | sort)" = "$(sort "$WORK/sha256_upload.txt")" ]
}
step_upload() {
  local fz head left out rc cmd; fz=$(cat "$STATE/freeze_path")
  helpers_ok && code_ok && pins_ok || return $RC_FATAL
  frozen_ok "$fz" || { STEP_WHY="the package is not the frozen one"; return $RC_FATAL; }
  hub 99 precheck --track "track$TRACK" --freeze "$fz" || { STEP_WHY="the Hub could not be read before the upload"; return $RC_FATAL; }
  hub_private || return $RC_FATAL
  head=$(jq -r .head <<< "$HUB"); guard
  if [ "$(jq -r .matches_freeze <<< "$HUB")" != true ]; then
    left=$((UL - $(now)))
    [ $left -ge $UPLOAD_MIN ] || stop_exit 2 "only $left s are left to UPLOAD_LATEST ($UPLOAD_LATEST): no upload was started"
    cmd=("$HERE/pkg/hub.py" upload --repo "$REPO_ID" --dir "$PKG" --parent-commit "$head")
    if [ $TEST = 1 ]; then stub_upload "${cmd[@]}"; rc=$?
    else log "upload: ${cmd[*]}"; out=$(net $((left < 7200 ? left : 7200)) "${cmd[@]}" 2>> "$W_LOG"); rc=$?; log "upload rc $rc: $out"; fi
    # whatever the call said, the head decides (a call can time out after its commit landed)
    hub 99 precheck --track "track$TRACK" --freeze "$fz" && [ "$(jq -r .matches_freeze <<< "$HUB")" = true ] \
      || { STEP_WHY="the upload did not land (rc $rc, $W_LOG)"; return $RC_FATAL; }
  fi
  jq -r .head <<< "$HUB" > "$STATE/commit"; STEP_NOTE="$REPO_ID at $(cat "$STATE/commit") (private)"
}
step_verify() {
  hub 8 verify --track "track$TRACK" --freeze "$(cat "$STATE/freeze_path")" --commit "$(cat "$STATE/commit")" || { STEP_WHY="the Hub could not be read"; return 1; }
  log "verify: $HUB"
  [ "$(jq -c '[.private, .problems]' <<< "$HUB")" = '[true,[]]' ] || { STEP_WHY="the repo differs from the freeze: $(jq -c .problems <<< "$HUB")"; return 1; }
  STEP_NOTE="private; the head is the commit; every file equals the freeze"
}

pkg_main() {
  local s step
  export GIT_OPTIONAL_LOCKS=0 TMPDIR=/home/prachh/work/tmp PYTHONDONTWRITEBYTECODE=1
  [ "$HERE" = "$(readlink -m "$C/package_$CAND")" ] || refuse "deploy this chain to $C/package_$CAND (make_package_chain.sh)"
  STATE=$HERE/chain_state; LOG=$L/package_$CAND.log; PKG=$REL/$NAME; WORK=$REL/${NAME}_work; PREV=$REL/$PREV_NAME
  SELF_SHA=$(sha "$SELF"); W_LOG=$STATE/steps.log
  mkdir -p "$STATE" "$L" "$E/locks" || refuse "cannot create $STATE or $L"
  [ $TEST = 0 ] || source "$HERE/pkg/stubs.sh"
  exec 8>>"$STATE/.driver.lock"; flock -n 8 || refuse "another package_$CAND.sh is running"
  trap on_signal TERM INT
  log "package_$CAND.sh start (pid $$, sha256 $SELF_SHA, code $CODE_COMMIT, TEST=$TEST, STOP_BEFORE=${STOP_BEFORE:-none}, DEV_EXAMPLES_OK=${DEV_EXAMPLES_OK:-0}, RESUME=${RESUME:-0})"
  for s in DONE SKIPPED; do [ ! -e "$STATE/$s" ] || { log "$s already: $(cat "$STATE/$s")"; exit 0; }; done
  if [ -e "$STATE/FAILED" ]; then
    step=$(cut -d' ' -f1 "$STATE/FAILED")
    [ "${RESUME:-0}" = 1 ] || { log "FAILED marker present ($(cat "$STATE/FAILED")): fix the cause, then arm with RESUME=1"; exit 1; }
    [ ! -e "$STATE/${step}_rearmed" ] || { log "$step was re-armed once already: the coordinator decides"; exit 1; }
    mv "$STATE/FAILED" "$STATE/${step}_rearmed"
    case $step in 5_*|8_*) echo 0 ;; *) echo 1 ;; esac > "$STATE/$step.attempts"      # exactly one more attempt
    log "RESUME=1: $step gets one more attempt"
  fi
  rm -f "$STATE/STOPPED"
  UPLOAD_LATEST=$(pin UPLOAD_LATEST); UL=$(date -d "${UPLOAD_LATEST:-x}" +%s 2>/dev/null) || stop_exit 2 "PINS.txt has no readable UPLOAD_LATEST"
  helpers_ok && code_ok || stop_exit 2 "at arming: $STEP_WHY"
  if [ -s "$P/round/V96A_VERIFIED.json" ]; then      # a missing inventory row should show while someone is there to fix it
    facts n2 "$STATE/arm_facts.json" "$STATE/arm_form_numbers.md" >> "$W_LOG" 2>&1 || stop_exit 2 "at arming: the disclosures cannot be made ($W_LOG)"
  else log "V96A_VERIFIED.json does not exist yet: the disclosures were not tried at arming"; fi
  wait_decision
  for s in $STEPS; do run_step "$s"; done
  echo "$(iso) commit $(cat "$STATE/commit") repo $REPO_ID freeze $(cat "$STATE/freeze_path")" > "$STATE/DONE"
  log "DONE: $(cat "$STATE/DONE"). Independent check next; designation and publication are the user's"
  exit 0
}
