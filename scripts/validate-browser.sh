#!/usr/bin/env bash
set -euo pipefail

export ATTENTIONLAB_STATIC_DIR="$PWD/apps/web/dist"
export PYTHONPATH="$PWD/apps/api"
export BASE_URL=http://127.0.0.1:7860
"${PYTHON_BIN:-python}" -m uvicorn app.main:app --host 127.0.0.1 --port 7860 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
for _ in {1..30}; do
  if curl -fsS "$BASE_URL/api/health" >/dev/null 2>&1; then
    HF_SPACE_URL="$BASE_URL" bash scripts/validate-hf-space.sh
    npm --prefix apps/web run browser
    exit 0
  fi
  kill -0 "$pid" 2>/dev/null || exit 1
  sleep 0.2
done
exit 1
