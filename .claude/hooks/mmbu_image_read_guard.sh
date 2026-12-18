#!/usr/bin/env bash
# PreToolUse hook for the Read tool: the repository's project hook (.claude/settings.json) and the same script in the
# user settings of the MMBU Claude Code account (added 2026-12-01; docs/compliance_incidents.md).
#
# MMBU docs/compliance.md section 6: "Only Tier-A images may be sent to external APIs." A Claude session is one: the
# Read tool sends an image file to the model. This hook denies every image read except files under
#   /home/prachh/work/mmbu/scratch/qa/<dataset_id>/         (data_engine.adapters.check --sheet output)
#   /home/prachh/work/mmbu/scratch/qa_tier_a/<dataset_id>/  (other tier-A QA views)
# whose <dataset_id> has tier A, with status approved or pending, in the main checkout's docs/license_ledger.csv (for a
# dataset not merged yet: in every git worktree ledger that has its row; see mmbu_ledger_tier.py).
# PDFs are denied everywhere (added 2026-12-18 by user decision, after that day's incident in
# docs/compliance_incidents.md): the Read tool returns PDF pages as images, figures included, and a figure can show a
# tier-B/C dataset image. Read PDFs as text only (pdftotext).
# Paths are resolved first (symlinks followed). A file is an image or a PDF by its extension or by its first bytes.
# Every doubtful case is denied (fail closed); other reads pass untouched and silently.
JQ=/usr/bin/jq
UV=/home/prachh/.local/bin/uv
LEDGER=/home/prachh/v/mmbu/docs/license_ledger.csv
WORKTREES=/home/prachh/v/mmbu/.claude/worktrees      # unmerged registrations: every worktree row must agree on tier A
TIER_PY="$(dirname "$(readlink -f "$0")")/mmbu_ledger_tier.py"
QA_ROOTS=(/home/prachh/work/mmbu/scratch/qa /home/prachh/work/mmbu/scratch/qa_tier_a)

deny() {
  "$JQ" -cn --arg r "MMBU compliance section 6 (only Tier-A images may be sent to the model API): $1 Check tier-B/C data numerically (label and class counts, mask areas, box statistics, overlap tables). Tier-A QA images may be viewed under /home/prachh/work/mmbu/scratch/qa/<dataset_id>/ or /home/prachh/work/mmbu/scratch/qa_tier_a/<dataset_id>/. Never copy, rename, convert or re-encode an image to get past this guard." \
    '{hookSpecificOutput: {hookEventName: "PreToolUse", permissionDecision: "deny", permissionDecisionReason: $r}}'
  exit 0
}

deny_pdf() {
  "$JQ" -cn --arg r "MMBU compliance section 6 (only Tier-A images may be sent to the model API): $1 is a PDF. The Read tool returns PDF pages as images, figures included, and a figure can show a tier-B/C dataset image (incident of 2026-12-18, docs/compliance_incidents.md). Read PDFs only as text, for example: pdftotext -layout <file> - | sed -n 1,200p. Never convert, rename or re-encode a PDF to get past this guard." \
    '{hookSpecificOutput: {hookEventName: "PreToolUse", permissionDecision: "deny", permissionDecisionReason: $r}}'
  exit 0
}

input=$(cat)
f=$(printf '%s' "$input" | "$JQ" -r '.tool_input.file_path // empty' 2>/dev/null)
[ -n "$f" ] || exit 0
real=$(realpath -m -- "$f" 2>/dev/null)

# PDFs: denied by extension (as given or resolved) or, below, by the %PDF- signature
case "${f,,}" in *.pdf) deny_pdf "$f" ;; esac
case "${real,,}" in *.pdf) deny_pdf "$f" ;; esac

is_image=0
case "${f,,}" in
  *.png|*.jpg|*.jpeg|*.jpe|*.jfif|*.gif|*.webp|*.bmp|*.tif|*.tiff|*.avif|*.heic|*.heif) is_image=1 ;;
esac
case "${real,,}" in
  *.png|*.jpg|*.jpeg|*.jpe|*.jfif|*.gif|*.webp|*.bmp|*.tif|*.tiff|*.avif|*.heic|*.heif) is_image=1 ;;
esac
if [ "$is_image" = 0 ]; then
  # an image or a PDF under another name: PNG, JPEG, GIF, WebP, TIFF and %PDF- signatures
  [ -n "$real" ] && [ -f "$real" ] && [ -r "$real" ] || exit 0
  magic=$(head -c 12 -- "$real" 2>/dev/null | od -An -tx1 | tr -d ' \n')
  case "$magic" in
    255044462d*) deny_pdf "$f" ;;
    89504e47*|ffd8ff*|47494638*|52494646????????57454250*|49492a00*|4d4d002a*) ;;
    *) exit 0 ;;
  esac
fi

[ -n "$real" ] || deny "could not resolve the path $f."
id=""
for root in "${QA_ROOTS[@]}"; do
  case "$real" in
    "$root"/*/*) rest=${real#"$root"/}; id=${rest%%/*}; break ;;
  esac
done
[ -n "$id" ] || deny "$real is an image outside the tier-A QA folders."
tier=$("$UV" run --no-project --quiet python -I "$TIER_PY" "$LEDGER" "$id" "$WORKTREES" 2>/dev/null)
[ "$tier" = "A" ] || deny "$real belongs to dataset '$id', whose ledger tier is '${tier:-unknown}', not A."
exit 0
