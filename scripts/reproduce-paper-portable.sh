#!/usr/bin/env bash
set -euo pipefail

python_bin="${PYTHON_BIN:-python}"
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)

if (( $# > 1 )); then
  printf 'Uso: %s [directorio nuevo de salida]\n' "$0" >&2
  exit 2
fi
if (( $# == 1 )); then
  mkdir -- "$1"
  output=$(cd -- "$1" && pwd -P)
else
  output=$(mktemp -d "${TMPDIR:-/tmp}/attentionlab-paper.XXXXXXXX")
fi

cd -- "$root"
"$python_bin" scripts/verify-preservation-v3.py
PYTHONPATH="$root/apps/api" "$python_bin" scripts/generate-paper-kv-results.py --output-dir "$output"
"$python_bin" scripts/verify-paper-reproduction.py --candidate-dir "$output" --canonical-dir data/paper-kv-results
printf 'Artefactos verificados en %s\n' "$output"
