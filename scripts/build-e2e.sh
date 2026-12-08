#!/usr/bin/env bash
set -Eeuo pipefail
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <e2e-version> [docker build options...]" >&2
  exit 2
fi
version=$1
shift
cd "$(dirname "${BASH_SOURCE[0]}")/.."
image_repository=${IMAGE_REPOSITORY:-localhost:6000/leslie2046/vllm-omni}
platform=${PLATFORM:-linux/amd64}
push=${PUSH:-1}
base_image=${VLLM_OMNI_BASE_IMAGE:-vllm/vllm-omni:v0.34.0}
if [[ ! "$version" =~ ^e2e-[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,123}$ ]]; then
  echo "Use an e2e-* tag to avoid overwriting AURA images" >&2
  exit 2
fi
if [[ "$push" != 0 && "$push" != 1 ]]; then
  echo "PUSH must be 0 or 1" >&2
  exit 2
fi
image="${image_repository}:${version}"
echo "Building $image ($platform)"
DOCKER_BUILDKIT=1 docker build \
  --platform "$platform" --progress=plain --pull=false \
  --build-arg "VLLM_OMNI_BASE_IMAGE=$base_image" \
  --build-arg BUILDKIT_INLINE_CACHE=1 --cache-from "$image" \
  --file docker/Dockerfile.e2e --tag "$image" "$@" .
# CPU-only packaging check; no GPU or model download needed.
docker run --rm --platform "$platform" --entrypoint python "$image" \
  -c 'import importlib.util; from pathlib import Path; import cosyvoice2; root = Path(importlib.util.find_spec("vllm_omni").origin).parent; assert (root / "deploy/minicpmo_4_5.yaml").is_file(); print("E2E runtime package OK:", root)'
if [[ "$push" == 1 ]]; then
  docker push "$image"
fi
echo "Image ready: $image"
