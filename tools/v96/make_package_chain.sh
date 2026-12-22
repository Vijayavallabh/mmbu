#!/bin/bash
# Deploys package_n2.sh or package_n3.sh with its helpers to $C/package_n2/ or $C/package_n3/ (tools/v96/INTERFACES.md
# section 8): fills CODE_COMMIT (ND's HEAD) and the sha256 of every helper, makes the files read-only and prints the
# PINS.txt lines for the coordinator. It arms nothing.
#   bash tools/v96/make_package_chain.sh n2|n3        in ND, at the clean newdata-v96 commit to package with
# Exit 0; 2 refused: not ND, uncommitted code, or the folder exists already (it is never replaced).
set -uo pipefail
umask 077
export GIT_OPTIONAL_LOCKS=0
CAND=${1:-}; case $CAND in n2|n3) ;; *) echo "usage: make_package_chain.sh n2|n3" >&2; exit 2 ;; esac
T=$(dirname "$(readlink -f "$0")")
source "$T/pkg/lib.sh"
v96_paths
OUT=$C/package_$CAND; STEP_WHY=""
[ "$T" = "$(readlink -f "$ND")/tools/v96" ] || refuse "run ND's copy ($ND/tools/v96), not $T"
[ ! -e "$OUT" ] || refuse "$OUT exists"
CODE_COMMIT=$(git -C "$ND" rev-parse HEAD) && code_ok || refuse "$STEP_WHY"
[ -z "$(git -C "$ND" status --porcelain -- tools/v96)" ] || refuse "uncommitted changes under tools/v96"
mkdir -p "$OUT/pkg" || refuse "cannot create $OUT"
h=""
for f in "$T"/pkg/*.sh "$T"/pkg/*.py; do
  cp "$f" "$OUT/pkg/" || refuse "copy of $f failed"
  h+="$(sha "$OUT/pkg/$(basename "$f")"):$(basename "$f") "
done
sed "s/^CODE_COMMIT=TO_FILL\$/CODE_COMMIT=$CODE_COMMIT/; s/^HELPERS=\"TO_FILL\"\$/HELPERS=\"${h% }\"/" "$T/package_$CAND.sh" > "$OUT/package_$CAND.sh"
[ "$(grep -c -e "^CODE_COMMIT=$CODE_COMMIT\$" -e "^HELPERS=\"[0-9a-f]" "$OUT/package_$CAND.sh")" = 2 ] && bash -n "$OUT/package_$CAND.sh" || refuse "the placeholders of package_$CAND.sh were not filled"
chmod 0400 "$OUT"/pkg/* "$OUT/package_$CAND.sh"
echo "${CAND^^}_PACKAGE_CHAIN=$(sha "$OUT/package_$CAND.sh")  $OUT/package_$CAND.sh"
echo "${CAND^^}_PACKAGE_LOG=$L/package_$CAND.log"
