#!/usr/bin/env bash
# Fija las imágenes base del Dockerfile por digest (requiere Docker y acceso a Docker Hub).
# Uso: bash scripts/pin-docker-bases.sh   y luego confirmar el cambio en git.
set -euo pipefail
cd "$(dirname "$0")/.."
for image in $(sed -n 's/^FROM \([^ @]*\).*/\1/p' Dockerfile); do
  docker pull -q "$image" >/dev/null
  digest="$(docker image inspect --format '{{index .RepoDigests 0}}' "$image" | sed 's/.*@//')"
  sed -i "s#^FROM ${image}\(@sha256:[0-9a-f]*\)\?\( .*\)\?\$#FROM ${image}@${digest}\2#" Dockerfile
  echo "${image}@${digest}"
done
grep '^FROM' Dockerfile
