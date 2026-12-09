#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
tag="${1:-pipecat-v1.18.0-1}"
repository="${IMAGE_REPOSITORY:-localhost:6000/leslie2046/pipecat-gateway}"
image="$repository:$tag"
docker build --build-arg "PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.org/simple}" -t "$image" docker/pipecat
if [ "${PUSH:-0}" = 1 ]; then
  docker push "$image"
fi
echo "$image"
