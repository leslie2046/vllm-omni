#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <version> [docker build options...]" >&2
  exit 2
fi

version=$1
shift

# Resolve the checkout regardless of the caller's working directory.
cd "$(dirname "${BASH_SOURCE[0]}")/.."

image_repository=${IMAGE_REPOSITORY:-localhost:6000/leslie2046/vllm-omni}
image="${image_repository}:${version}"
platform=${PLATFORM:-linux/amd64}
push=${PUSH:-1}

if [[ ! "$version" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}$ ]]; then
  echo "Invalid Docker tag: $version" >&2
  exit 2
fi
if [[ "$push" != 0 && "$push" != 1 ]]; then
  echo "PUSH must be 0 or 1" >&2
  exit 2
fi

build_args=(
  --platform "$platform"
  --progress=plain
  --pull=false
  --build-arg BUILDKIT_INLINE_CACHE=1
  --cache-from "$image"
  --tag "$image"
  --file docker/Dockerfile.aura-v2
)

echo "Building $image ($platform)"
DOCKER_BUILDKIT=1 docker build "${build_args[@]}" "$@" .

# Verify the packaged source without a GPU or model download.
docker run --rm --platform "$platform" --entrypoint python "$image" \
  -c 'import importlib.util; from pathlib import Path; root = Path(importlib.util.find_spec("vllm_omni").origin).parent; p = root / "model_executor/models/aura_omni/duplex/omniduplex_native_tts.py"; assert p.is_file(), p; compile(p.read_text(), str(p), "exec"); print("AURA v2 packaged source OK:", root)'

if [[ "$push" == 1 ]]; then
  echo "Pushing $image"
  docker push "$image"
fi

echo "Image ready: $image"
