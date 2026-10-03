#!/bin/bash
set -e
cd "$(dirname "$0")"

echo "=== Harness Initialization ==="

echo "=== unset VIRTUAL_ENV ==="
unset VIRTUAL_ENV

echo "=== uv sync --locked ==="
uv sync --locked

echo "=== uv run python tools/check_forbidden.py ==="
uv run python tools/check_forbidden.py

echo "=== uv run pytest -q || [ $? -eq 5 ] ==="
uv run pytest -q || [ $? -eq 5 ]

echo "=== uv run python -m compileall -q data_engine eval train package tools ==="
uv run python -m compileall -q data_engine eval train package tools

echo "=== node /home/prachh/.agents/skills/harness-creator/scripts/validate-harness.mjs --target . ==="
node /home/prachh/.agents/skills/harness-creator/scripts/validate-harness.mjs --target .

echo "=== Verification Complete ==="
echo ""
echo "Next steps:"
echo "1. Read feature_list.json to see current feature state"
echo "2. Pick ONE unfinished feature to work on"
echo "3. Implement only that feature"
echo "4. Re-run verification before claiming done"
