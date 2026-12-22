#!/bin/bash
# package_n3.sh: after the gate's ADOPTED for N3 (Track 3, the v9.6a 0.8B soup), trims, builds, checks, freezes and
# uploads its package privately, detached, idempotent and resumable (tools/v96/INTERFACES.md section 8; the procedure is
# scratch/rc6_t3's). Never run this file: make_package_chain.sh n3 deploys the copy that is pinned (N3_PACKAGE_CHAIN).
#   arm     DEV_EXAMPLES_OK=1 nohup setsid bash $C/package_n3/package_n3.sh > $L/package_n3.outer.log 2>&1 < /dev/null &
#   steps   0_wait, then the STEPS below; markers in chain_state/ next to this file; log $L/package_n3.log
#   stop    touch chain_state/STOP (exit 4), or arm with STOP_BEFORE=<step> (exit 5); arm again to go on
#   resume  each step runs at most twice by itself, 5 and 8 once; after FAILED, RESUME=1 gives that step one more attempt
#   exit    0 DONE or SKIPPED (a real NOT_ADOPTED or ABANDONED), 1 FAILED, 2 refused or STOPPED, 4 STOP, 5 STOP_BEFORE
# It is packaged only while X is decided and not PASSED. It never designates, publishes, deletes at the Hub, or prints an
# accuracy. TEST mode: section 9 of INTERFACES.md (tests/test_v96_package_chains.py); it prints the upload.
set -uo pipefail
umask 077
CODE_COMMIT=TO_FILL
HELPERS="TO_FILL"
SELF=$(readlink -f "$0"); HERE=$(dirname "$SELF")
[ "$CODE_COMMIT" != TO_FILL ] || { echo "REFUSED: not a deployed chain (tools/v96/make_package_chain.sh n3)" >&2; exit 2; }
for h in $HELPERS; do
  [ "$(sha256sum "$HERE/pkg/${h#*:}" 2>/dev/null | cut -c1-64)" = "${h%%:*}" ] || { echo "REFUSED: helper ${h#*:} is not the deployed one" >&2; exit 2; }
done
CAND=n3; TRACK=3; REPO_ID=jvv7/mithrl-mmbu-track3; BASE=Qwen/Qwen3.5-0.8B
RUN=soup_t3_08b_n3; NAME=rc7_t3_08b_n3_ascii; PREV_NAME=rc6_t3_08b_f1_ascii
STEPS="1_preflight 2_trim 3_build 4_gpu 5_dev_examples 6_checks 7_freeze 8_upload 9_verify"
source "$HERE/pkg/lib.sh"
v96_paths
EXPORT=$W/ckpt/$RUN/export; TRIM=$REL/trim/${RUN}_ascii; PREV_TRIM=$REL/trim/soup_t3_08b_f1_ascii; SRC=$TRIM
PREV_DEV=$REL/${PREV_NAME}_work/dev_examples.json; VLLM_CACHE=$W/scratch/rc2/cache
BASE_DIR=$HUB_CACHE/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17
TRIM_ARGS=(--trim "$TRIM" --prev-trim "$PREV_TRIM"); EXTRA_TEXT=()
BUILD=(--export "$TRIM" --out "$REL/$NAME" --base "$BASE" --base-dir "$BASE_DIR" --training-meta "$W/sft/v96a/full.meta.jsonl"
       --shards "$W/v9/shards" --text-generator "$TEXT_GEN" --team-name Mithrl)

export_ok() {  # the soup that soup_report.json describes, of 4 to 7 different N3 runs
  local r=$EXPORT/soup_report.json x n
  [ "$(jq -r '.verify_ok, .soup_safetensors_sha256["model.safetensors"]' "$r" 2>/dev/null | tr '\n' ' ')" = "true $(sha "$EXPORT/model.safetensors") " ] \
    || { STEP_WHY="$r does not describe $EXPORT/model.safetensors"; return 1; }
  n=$(jq -r '.ingredients[].export' "$r" | sort -u | wc -l)
  [ "$n" -ge 4 ] && [ "$n" -le 7 ] && [ "$n" = "$(jq '.ingredients | length' "$r")" ] || { STEP_WHY="the soup has $n different runs, not 4 to 7"; return 1; }
  while read -r x; do
    [[ " $(pin N3_RUNS) " == *" $(basename "$(dirname "$x")") "* ]] || { STEP_WHY="$x is not an export of N3_RUNS"; return 1; }
  done < <(jq -r '.ingredients[].export' "$r")
}
trim_run() {  # rc6's command on v9.6a; ood_v3 joins the unseen-source sets that the vocabulary choice must not see
  ( cd "$ND" && source "$MAIN/envs/train/env.sh" && unset VIRTUAL_ENV \
      && export CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$ND" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 RAYON_NUM_THREADS=32 \
      && exec timeout --foreground -k 60 7200 uv run --project "$MAIN/envs/train" --no-sync python -m train.trim_vocab build --src "$EXPORT" --out "$TRIM" \
           --sft "$W/sft/v96a/full.jsonl" --msv "$W/msv" --msv-exclude unseen_v91 unseen_v92 ood_v3 --margin ascii )
}
step_trim() {
  code_ok && set_aside "$TRIM" 2_trim || return $RC_FATAL
  need "the trim failed ($W_LOG)" trim_run || return 1
  [ "$(jq -r '[.source, .margin, (.proofs.ok | tostring)] | join(" ")' "$TRIM/trim_report.json" 2>/dev/null)" = "$EXPORT ascii true" ] \
    || { STEP_WHY="$TRIM/trim_report.json does not report a proven ASCII trim of $EXPORT"; return 1; }
  STEP_NOTE="kept $(jq .kept "$TRIM/trim_report.json") rows"
}
gpu_parts() {
  local i=$WORK/identity; mkdir -p "$i"
  dry_run dryrun_default || return 1
  gpu_part identity_package "$i/repo.jsonl" -m package.identity_check run --model "$PKG" --yaml "$PKG/mmbu_eval.yaml" --p1 "$P1" --p2 "$P2" \
    --out "$i/repo.jsonl" --stage-dir "$i/stage" --remap "$TRIM/vocab_remap.json" || return 1
  gpu_part identity_export "$i/export.jsonl" -m package.identity_check run --model "$EXPORT" --yaml "$PKG/mmbu_eval.yaml" --p1 "$P1" --p2 "$P2" \
    --out "$i/export.jsonl" --stage-dir "$i/stage" || return 1
  cpu -m package.identity_check compare --a "$i/export.jsonl" --b "$i/repo.jsonl" --out "$i/compare.json" >> "$W_LOG" 2>&1
  [ "$(jq -c '[.ok, .n_divergences]' "$i/compare.json" 2>/dev/null)" = '[true,0]' ] || { STEP_WHY="the package's replies are not the untrimmed soup's ($i/compare.json)"; return $RC_FATAL; }
  large_images && cp "$WORK/known_issues_large_images.txt" "$WORK/known_issues.txt"
}
weights_check() {
  need "the weights are not the soup's at the kept rows ($W_LOG)" cpu "$A/rc6_t3/weights_check_v94.py" "$PKG" "$EXPORT" "$TRIM" "$PREV_TRIM" "$WORK/weights_check.json" \
    && need "token_set_diff failed ($W_LOG)" cpu "$A/rc6_t3/token_set_diff.py" "$PREV_TRIM" "$TRIM" "$EXPORT/tokenizer.json" "$WORK/token_set_diff.json"
}
pkg_main; exit $?
