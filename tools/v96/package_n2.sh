#!/bin/bash
# package_n2.sh: after the gate's ADOPTED for N2 (Track 2, the v9.6a 9B run), builds, checks, freezes and
# uploads its package privately, detached, idempotent and resumable (tools/v96/INTERFACES.md section 8; the procedure is
# scratch/rc4_t2's and rc5's). Never run this file: make_package_chain.sh n2 deploys the copy that is pinned (N2_PACKAGE_CHAIN).
#   arm     DEV_EXAMPLES_OK=1 nohup setsid bash $C/package_n2/package_n2.sh > $L/package_n2.outer.log 2>&1 < /dev/null &
#   steps   0_wait, then the STEPS below; markers in chain_state/ next to this file; log $L/package_n2.log
#   stop    touch chain_state/STOP (exit 4), or arm with STOP_BEFORE=<step> (exit 5); arm again to go on
#   resume  each step runs at most twice by itself, 5 and 8 once; after FAILED, RESUME=1 gives that step one more attempt
#   exit    0 DONE or SKIPPED (a real NOT_ADOPTED or ABANDONED), 1 FAILED, 2 refused or STOPPED, 4 STOP, 5 STOP_BEFORE
# X does not affect it. It never designates, publishes, deletes at the Hub, or prints an
# accuracy. TEST mode: section 9 of INTERFACES.md (tests/test_v96_package_chains.py); it prints the upload.
set -uo pipefail
umask 077
CODE_COMMIT=TO_FILL
HELPERS="TO_FILL"
SELF=$(readlink -f "$0"); HERE=$(dirname "$SELF")
[ "$CODE_COMMIT" != TO_FILL ] || { echo "REFUSED: not a deployed chain (tools/v96/make_package_chain.sh n2)" >&2; exit 2; }
for h in $HELPERS; do
  [ "$(sha256sum "$HERE/pkg/${h#*:}" 2>/dev/null | cut -c1-64)" = "${h%%:*}" ] || { echo "REFUSED: helper ${h#*:} is not the deployed one" >&2; exit 2; }
done
CAND=n2; TRACK=2; REPO_ID=jvv7/mithrl-mmbu-track2; BASE=Qwen/Qwen3.5-9B
RUN=sft_t2_9b_v96a_mlp; NAME=rc7_t2_9b_v96a_mlp; PREV_NAME=rc5_t2_9b_v94_mlp
STEPS="1_preflight 3_build 4_gpu 5_dev_examples 6_checks 7_freeze 8_upload 9_verify"
source "$HERE/pkg/lib.sh"
v96_paths
EXPORT=$W/ckpt/$RUN/export; SRC=$EXPORT; VLLM_CACHE=$W/scratch/rc2_t2/cache
PREV_DEV=$REL/rc4_t2_9b_v94_mlp_work/dev_examples.json                    # rc5 kept rc4's dev examples
BASE_DIR=$HUB_CACHE/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
TRIM_ARGS=(); EXTRA_TEXT=(--extra-dry-run-json "$REL/${NAME}_work/dryrun_mem085/dry_run.json")
BUILD=(--export "$EXPORT" --out "$REL/$NAME" --base "$BASE" --track 2 --base-dir "$BASE_DIR" --trainable mlp_gate_up
       --training-meta "$W/sft/v96a/full.meta.jsonl" --shards "$W/v9/shards" --text-generator "$TEXT_GEN" --team-name Mithrl)

export_ok() {
  [ "$(jq -c '[.ok, .problems]' "$EXPORT/export_report.json" 2>/dev/null)" = '[true,[]]' ] || { STEP_WHY="$EXPORT/export_report.json is not ok"; return 1; }
}
gpu_parts() {
  dry_run dryrun_default && dry_run dryrun_mem085 --gpu-mem 0.85 && large_images || return 1
  need "mem_issue_text.py failed ($W_LOG)" cpu "$A/rc4_t2/mem_issue_text.py" "$WORK/dryrun_default/dry_run.json" "$WORK/logs/dryrun_default.log" \
    "$WORK/dryrun_mem085/dry_run.json" "$WORK/logs/dryrun_mem085.log" "$WORK/known_issues_gpu_memory.txt" || return 1
  cat "$WORK/known_issues_large_images.txt" "$WORK/known_issues_gpu_memory.txt" > "$WORK/known_issues.txt"
}
weights_check() {  # exactly the 64 MLP gate and up projections differ from the base, and from rc5
  need "the weights differ from the base outside the trained scope ($W_LOG)" cpu "$A/rc4_t2/stock_identity.py" "$BASE_DIR" "$PKG" "$WORK/stock_identity.json" \
    && need "the weights differ from rc5 outside the trained scope ($W_LOG)" cpu "$A/rc4_t2/tensor_diff.py" "$PREV" "$PKG" "$WORK/tensor_diff.json"
}
pkg_main; exit $?
