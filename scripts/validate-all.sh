#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
git diff --check
grep -qx 'sdk: docker' README.md
grep -qx 'app_port: 7860' README.md
"$PYTHON_BIN" scripts/verify-preservation-v3.py
PYTHONPATH=apps/api "$PYTHON_BIN" -m pytest apps/api/tests -q
npm --prefix apps/web ci --include=dev
npm --prefix apps/web run check
PYTHON_BIN="$PYTHON_BIN" bash scripts/validate-browser.sh
bash scripts/validate-wheel.sh
PYTHON_BIN="$PYTHON_BIN" bash scripts/reproduce-paper-portable.sh
bash scripts/validate-docker.sh

if [[ -n "${HF_SPACE_URL:-}" ]]; then
  bash scripts/validate-hf-space.sh
  BASE_URL="$HF_SPACE_URL" npm --prefix apps/web run browser
fi
