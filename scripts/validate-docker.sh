#!/usr/bin/env bash
set -euo pipefail

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker no está instalado o no está disponible en PATH." >&2
  exit 1
fi

root=$(cd "$(dirname "$0")/.." && pwd -P)
context=$(cd "${1:-$root}" && pwd -P)
cd "$root"
IMAGE="attention-ai-lab:$(sed -n 's/^APP_VERSION = "\(.*\)"$/\1/p' apps/api/app/version.py)"
if [[ "$context" == "$root" ]]; then
  unset EXPECTED_SOURCE_SHA
else
  : "${EXPECTED_SOURCE_SHA:?La instantánea requiere el SHA auditado}"
  [[ "$EXPECTED_SOURCE_SHA" =~ ^[0-9a-f]{40}$ ]] || exit 2
fi
unset EXPECTED_VERSION
iid=$(mktemp)
trap 'rm -f "$iid"' EXIT
docker build --iidfile "$iid" -t "$IMAGE" "$context"
IMAGE=$(cat "$iid")
rm -f "$iid"
container=$(docker run -d -p 127.0.0.1::7860 "$IMAGE")
trap 'docker rm -f "$container" >/dev/null' EXIT
address=$(docker port "$container" 7860/tcp)
BASE_URL="http://$address"

for _ in {1..45}; do
  if curl -fsS "$BASE_URL/api/health" >/dev/null 2>&1; then
    HF_SPACE_URL="$BASE_URL" bash scripts/validate-hf-space.sh
    exit 0
  fi
  sleep 1
done

docker logs "$container"
echo "El contenedor no respondió en /api/health." >&2
exit 1
