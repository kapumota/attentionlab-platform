#!/usr/bin/env bash
set -euo pipefail

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker no está instalado o no está disponible en PATH." >&2
  exit 1
fi

root=$(cd "$(dirname "$0")/.." && pwd -P)
context=$(cd "${1:-$root}" && pwd -P)
cd "$root"
IMAGE="attentionlab-ai:$(sed -n 's/^APP_VERSION = "\(.*\)"$/\1/p' apps/api/app/version.py)"
docker build -t "$IMAGE" "$context"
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
