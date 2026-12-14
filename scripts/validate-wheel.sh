#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "${1:-dist}"
output=$(cd "${1:-dist}" && pwd)
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
python -m venv "$temp/build"
"$temp/build/bin/pip" install --require-hashes -r "$root/apps/api/requirements-build.lock"
cp -R "$root/apps/api" "$temp/source"
cd "$temp"
export SOURCE_DATE_EPOCH=1704067200
"$temp/build/bin/pip" wheel --no-index --no-deps --no-build-isolation ./source -w wheels
python -m venv "$temp/consumer"
"$temp/consumer/bin/pip" install --no-index --no-deps wheels/*.whl
"$temp/consumer/bin/python" -I - <<'PY'
from importlib.metadata import version
from attentionlab_core import CapacityQuery, spec_from_hf_config, plan
import pathlib, sys, attentionlab_core
assert pathlib.Path(attentionlab_core.__file__).is_relative_to(sys.prefix)
spec = spec_from_hf_config(dict(model_type="llama", hidden_size=16, num_hidden_layers=2,
    num_attention_heads=2, intermediate_size=64, vocab_size=100, max_position_embeddings=8192))
assert plan(spec, CapacityQuery(context_length=32)).fits
print(version("attentionlab-core"), "installed wheel PASS")
PY
cp wheels/*.whl "$output/"
