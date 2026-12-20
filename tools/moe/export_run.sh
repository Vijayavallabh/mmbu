#!/bin/bash
# tools/moe/export_run.sh (MoE route, task B1, 2026-12-20): export an MoE run's final checkpoint on CPU and verify it
# (package.export, then tools/moe/verify_export.py). Read-only on the checkpoint and the base; deletes nothing (rule D-1's
# deletion of the checkpoint is the coordinator's step, once this has passed). docs/overhaul_addendum_moe_2026-12-20.md
# section 2.5 "Export first"; notes in the B1 notes file.
#
#   tools/moe/export_run.sh [<checkpoint> [<export dir> [<sibling>]]]
#
# Defaults: MoE run 1 (X_U, seed 42), ckpt/sft_t3_q36moe_v94_nr/v0-20261220-004646/checkpoint-10124 ->
# ckpt/sft_t3_q36moe_v94_nr/export, sibling Qwen/Qwen3.6-35B-A3B from the local HF cache (HF_HUB_OFFLINE=1: no download).
# No --track: this is X_U's scoring export (35.1B total is over the brief's 12B MoE cap; the Track-3 limits apply to the
# trimmed package, train/trim_vocab.py and package.validate_submission, with --moe-over-12b-answers only once the
# organizers' written answers are filed). The expected counts default to run 1's: 256 experts, top-8, 35,107,181,936 total
# and 3,901,560,176 active (MTP excluded; docs/overhaul_addendum_moe_2026-12-20.md 1.1, moe/c_training.md 2.2); for
# another run set EXPECT_EXPERTS, EXPECT_TOPK, EXPECT_TOTAL, EXPECT_ACTIVE (empty = not checked).
#
# The export is written to <export dir>.partial and renamed to <export dir> only after the verification passes. The
# verification report goes to <export dir>_verify.json, the log to /home/prachh/work/mmbu/logs/export_<run>.log, where
# <run> is the run folder under ckpt/ (EXPORT_LOG overrides it). Disk: refuses to start unless /home keeps 300 GB (CLAUDE.md floor) + 20 GB after
# the export's size (the checkpoint's weights). CPU only (CUDA_VISIBLE_DEVICES empty).
# Resume after an interruption: run the same command again. package.export removes the shards it finds in
# <export dir>.partial before writing, so a rerun starts that folder over; a finished <export dir> is never touched.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
REPO=$(pwd)
DEF_CK=/home/prachh/work/mmbu/ckpt/sft_t3_q36moe_v94_nr/v0-20261220-004646/checkpoint-10124
CK=${1:-$DEF_CK}
OUT=${2:-/home/prachh/work/mmbu/ckpt/sft_t3_q36moe_v94_nr/export}
SIB=${3:-Qwen/Qwen3.6-35B-A3B}
if [ "$CK" = "$DEF_CK" ]; then
  : "${EXPECT_EXPERTS=256}" "${EXPECT_TOPK=8}" "${EXPECT_TOTAL=35107181936}" "${EXPECT_ACTIVE=3901560176}"
fi
RUN=$(basename "$(dirname "$(dirname "$CK")")")
LOG=${EXPORT_LOG:-/home/prachh/work/mmbu/logs/export_$RUN.log}
PART=$OUT.partial
VJ=${OUT}_verify.json
export CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TMPDIR=/home/prachh/work/tmp HF_HOME=/home/prachh/work/cache/huggingface
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
unset VIRTUAL_ENV
log() { echo "$(date -Is) $*" | tee -a "$LOG"; }
mkdir -p "$(dirname "$LOG")"
exec 9>"$TMPDIR/export_run_$RUN.lock"
flock -n 9 || { log "ABORT: another export_run holds $TMPDIR/export_run_$RUN.lock"; exit 1; }
log "export_run start: checkpoint $CK -> $OUT (sibling $SIB; repo $REPO at $(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet HEAD -- package tools train || echo '+uncommitted'))"
[ -e "$OUT" ] && { log "ABORT: $OUT exists (never overwritten)"; exit 1; }
[ -f "$CK/config.json" ] || { log "ABORT: no config.json in $CK"; exit 1; }
if [ -f "$CK/latest" ] && [ -f "$CK/trainer_state.json" ]; then
  tag=$(cat "$CK/latest"); step=$(grep -oE '"global_step": [0-9]+' "$CK/trainer_state.json" | head -1 | grep -oE '[0-9]+$')
  [ "$tag" = "global_step${CK##*-}" ] && [ "$step" = "${CK##*-}" ] \
    || { log "ABORT: $CK is not a complete save (latest '$tag', trainer_state global_step '$step')"; exit 1; }
fi
need=0
for f in "$CK"/*.safetensors; do
  [ -f "$f" ] && [ "$(basename "$f")" != fp32_overrides.safetensors ] && need=$((need + $(stat -c %s "$f")))
done
[ "$need" -gt 0 ] || { log "ABORT: no weights (*.safetensors) in $CK"; exit 1; }
part_now=$(du -sb "$PART" 2>/dev/null | cut -f1 || echo 0)
free=$(df -B1 --output=avail /home | tail -1 | tr -d ' ')
left=$((free + ${part_now:-0} - need))
log "disk: /home free $((free / 1000000000)) GB; export $((need / 1000000000)) GB; after it $((left / 1000000000)) GB"
[ "$left" -ge $((320 * 1000000000)) ] || { log "ABORT: the export would leave < 320 GB on /home"; exit 1; }
mkdir -p "$PART"
log "1/2 package.export"
uv run --no-sync python -m package.export --checkpoint "$CK" --out "$PART" --sibling "$SIB" >> "$LOG" 2>&1 \
  || { log "EXPORT-FAILED (see $LOG); $PART left for inspection"; exit 1; }
SIBDIR=$(uv run --no-sync python -c "import json,sys; print(json.load(open(sys.argv[1]))['export']['sibling']['dir'])" "$PART/export_report.json")
log "2/2 tools/moe/verify_export (sibling dir $SIBDIR)"
uv run --no-sync python -m tools.moe.verify_export --checkpoint "$CK" --export "$PART" --sibling-dir "$SIBDIR" \
  ${EXPECT_EXPERTS:+--expect-experts "$EXPECT_EXPERTS"} ${EXPECT_TOPK:+--expect-top-k "$EXPECT_TOPK"} \
  ${EXPECT_TOTAL:+--expect-total "$EXPECT_TOTAL"} ${EXPECT_ACTIVE:+--expect-active "$EXPECT_ACTIVE"} \
  --json "$VJ" >> "$LOG" 2>&1 || { log "VERIFY-FAILED: $VJ; $PART left for inspection (not renamed)"; exit 1; }
mv "$PART" "$OUT"
uv run --no-sync python - "$VJ" "$OUT" <<'EOF' >> "$LOG" 2>&1
import json, sys
p, out = sys.argv[1], sys.argv[2]
r = json.load(open(p))
r["export_final"] = out          # verified as <out>.partial, then renamed (contents unchanged)
open(p, "w").write(json.dumps(r, indent=2) + "\n")
EOF
log "EXPORT-VERIFIED: $OUT (report $VJ); the checkpoint $CK is untouched"
