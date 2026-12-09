#!/bin/sh
# Build a pinned upstream source overlay on the existing CUDA release runtime.
set -eu
cd "$(dirname "$0")/.."
revision=081d2b5916f0170749e0ece6fa6e114de9b1e582
repository="${IMAGE_REPOSITORY:-localhost:6000/leslie2046/vllm-omni}"
image="$repository:${TTS_TAG:-tts-incremental-081d2b5-lite}"
base="${VLLM_OMNI_BASE_IMAGE:-vllm/vllm-omni:v0.34.0}"
dockerfile="$(pwd)/docker/Dockerfile.incremental-tts"
work="$(mktemp -d)"
cleanup() { rm -rf -- "$work"; }
trap cleanup EXIT
git -C "$work" init -q
git -C "$work" fetch --depth=1 https://github.com/vllm-project/vllm-omni.git "$revision"
git -C "$work" checkout --detach FETCH_HEAD
test "$(git -C "$work" rev-parse HEAD)" = "$revision"
DOCKER_BUILDKIT=1 docker build --progress=plain --file "$dockerfile" --build-arg "BASE_IMAGE=$base" --build-arg "SOURCE_REVISION=$revision" --tag "$image" "$work"
docker run --rm --entrypoint python "$image" -c 'from vllm_omni.entrypoints.openai.protocol.audio import StreamingSpeechSessionConfig as C; from vllm_omni.entrypoints.openai.serving_speech_stream import __file__ as p; assert "model_input_mode" in C.model_fields; c=C(model_input_mode="incremental",text_input_mode="commitment",response_format="pcm",stream_audio=True,language="Chinese"); assert c.model_input_mode=="incremental"; assert "_run_incremental_utterance" in open(p).read(); print("Native incremental TTS API OK")'
if [ "${PUSH:-1}" = 1 ]; then docker push "$image"; fi
echo "$image"
