#!/bin/bash
# tools/moe/d1_delete_checkpoint.sh: rule D-1 of docs/overhaul_addendum_moe_2026-12-20.md 1.5 (approved by the user on
# 2026-12-20 09:35 CET, with E10 (iii)/(iv) pre-approving the same deletions): delete an MoE run's whole checkpoint as soon
# as its export is verified, so at most one MoE checkpoint is on disk and the next MoE stage can launch.
# COORDINATOR ONLY, as a separate explicit command (never inside a chain):
#   tools/moe/d1_delete_checkpoint.sh <run> --confirm <run>
# Refuses (deleting nothing) unless:
#   - <run> is an MoE run name (sft_t2_q36moe... or sft_t3_q36moe...) with a checkpoint under ckpt/<run>/v*/;
#   - the export is complete and verified by task B1's tools/moe/export_run.sh: ckpt/<run>/export/export_report.json
#     (package.export) and ckpt/<run>/export_verify.json (tools/moe/verify_export.py) both say "ok": true, and no
#     ckpt/<run>/export.partial is left;
#   - no process trains or exports <run> (pgrep: its output_dir, package.export / verify_export --checkpoint, export_run.sh);
#   - an independent check passes again now, on the last checkpoint: tools.moe.moe_checks verify-export (every tensor
#     byte-identical in the export; the experts per layer from the export's config, 72 for X_P or 256 for X_U, others
#     refused; the untrimmed total for them, 11,939,550,576 or 35,107,181,936). Record ckpt/<run>/d1_verify.json (outside
#     the export, whose file list verify_export.py checks).
# Then: copies the last checkpoint's small records (args.json, config.json, trainer_state.json, latest) to
# ckpt/<run>/d1_kept/, deletes every ckpt/<run>/v*/checkpoint-* directory and the dangling last-checkpoint links, and
# logs the deletion (free space before and after) to scratch/coordinator/moe/d1_deletions.log and ckpt/<run>/D1_DELETED.
# The run's v*/logging.jsonl and args.json and the export stay. CPU only; reads about twice the export's size.
# D1_TEST=1 with D1_X_W / D1_X_GEOMETRY: tests/test_moe_tools.py only.
set -uo pipefail
umask 022
TEST=${D1_TEST:-0}
if [ "$TEST" != 1 ] && env | grep -q '^D1_X_'; then echo "refused: D1_X_* overrides are for tests only (D1_TEST=1)"; exit 2; fi
W=${D1_X_W:-/home/prachh/work/mmbu}
C=$W/ckpt
REC=$W/scratch/coordinator/moe/d1_deletions.log
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)
RUN=${1:-}
[ "${2:-}" = --confirm ] && [ "${3:-}" = "$RUN" ] && [ $# = 3 ] \
  || { echo "usage: $0 <run> --confirm <run>   (D-1: deletes ckpt/<run>/v*/checkpoint-* once its export is verified)"; exit 2; }
[[ "$RUN" =~ ^sft_t[23]_q36moe[A-Za-z0-9_]*$ ]] || { echo "refused: '$RUN' is not an MoE run name (sft_t2_q36moe* / sft_t3_q36moe*)"; exit 2; }
RD=$C/$RUN
EX=$RD/export
export CUDA_VISIBLE_DEVICES= TMPDIR=${TMPDIR:-/home/prachh/work/tmp}
unset VIRTUAL_ENV
CKS=$(ls -d "$RD"/v*/checkpoint-* 2>/dev/null | sort -V)
[ -n "$CKS" ] || { echo "refused: no checkpoint under $RD/v*/ (already deleted?)"; exit 2; }
LAST=$(printf '%s\n' "$CKS" | tail -1)
[ -e "$RD/export.partial" ] && { echo "refused: $RD/export.partial exists (an export running or failed)"; exit 2; }
pyjson() { ( cd "$REPO" && uv run --quiet --no-sync python -I -c "$1" "${@:2}" ); }
OKS=$(pyjson "
import json, sys
def ok(p):
    try:
        return json.load(open(p)).get('ok') is True
    except Exception:
        return False
print(' '.join('yes' if ok(p) else 'no' for p in sys.argv[1:]))" "$EX/export_report.json" "$RD/export_verify.json")
[ "$OKS" = "yes yes" ] || { echo "refused: $EX/export_report.json and $RD/export_verify.json must both say \"ok\": true ($OKS); export first with tools/moe/export_run.sh"; exit 2; }
E=$(pyjson "
import json, sys
print((json.load(open(sys.argv[1])).get('text_config') or {}).get('num_experts', ''))" "$EX/config.json" 2>/dev/null)
GEO=()
if [ "$TEST" = 1 ] && [ -n "${D1_X_GEOMETRY:-}" ]; then GEO=(--geometry "$D1_X_GEOMETRY")
else
  case $E in 72|256) ;; *) echo "refused: the export's config has num_experts '${E}', not 72 (X_P) or 256 (X_U)"; exit 2 ;; esac
fi
busy=$(pgrep -af -- "output_dir $RD( |\$)|--checkpoint $RD/|export_run.sh $RD/" | grep -v pgrep || true)
[ -z "$busy" ] || { echo "refused: processes still use $RD:"; echo "$busy"; exit 2; }
echo "D-1: verifying $EX against $LAST again ($E experts per layer)..."
( cd "$REPO" && uv run --quiet --no-sync python -m tools.moe.moe_checks verify-export --checkpoint "$LAST" --export "$EX" \
    --experts "$E" --out "$RD/d1_verify.json" "${GEO[@]}" ) > "$RD/d1_verify.log" 2>&1
rc=$?
[ "$rc" = 0 ] || { echo "refused: verify-export failed (exit $rc; $RD/d1_verify.log, $RD/d1_verify.json); nothing deleted"; exit 1; }
VSHA=$(sha256sum "$RD/d1_verify.json" | cut -d' ' -f1)
mkdir -p "$RD/d1_kept"
for f in args.json config.json trainer_state.json latest; do
  [ -f "$LAST/$f" ] && cp -p "$LAST/$f" "$RD/d1_kept/$f"
done
before=$(df -B1 --output=avail "$C" | tail -1 | tr -dc 0-9)
deleted=""
for d in $CKS; do
  case $d in "$RD"/v*/checkpoint-[0-9]*) ;; *) echo "refused: unexpected path $d"; exit 1 ;; esac
  if [ -d "$d" ] && [ ! -L "$d" ]; then rm -rf -- "$d" && deleted="$deleted $d"; fi
done
for l in "$RD"/v*/last-checkpoint; do
  if [ -L "$l" ] && [ ! -e "$l" ]; then rm -f -- "$l"; fi
done
after=$(df -B1 --output=avail "$C" | tail -1 | tr -dc 0-9)
left=$(ls -d "$RD"/v*/checkpoint-* 2>/dev/null | tr '\n' ' ')
line="$(date -Is) D-1 $RUN: deleted$deleted (verified export $EX; $RD/export_verify.json and $RD/d1_verify.json sha256 $VSHA; /home free $((before / 1000000000)) -> $((after / 1000000000)) GB)${left:+; LEFT: $left}"
mkdir -p "$(dirname "$REC")"
echo "$line" >> "$REC"
echo "$line" >> "$RD/D1_DELETED"
echo "$line"
[ -z "$left" ] || { echo "D-1 INCOMPLETE: $left remain"; exit 1; }
