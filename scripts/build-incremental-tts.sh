#!/bin/sh
# Build a separate, pinned upstream CUDA image; leave ASR/AURA/e2e images alone.
set -eu
cd "$(dirname "$0")/.."
revision=081d2b5916f0170749e0ece6fa6e114de9b1e582
repository="${IMAGE_REPOSITORY:-localhost:6000/leslie2046/vllm-omni}"
image="$repository:tts-incremental-081d2b5"
work="$(mktemp -d)"
cleanup() {
  git worktree remove --force "$work" >/dev/null 2>&1 || true
  rmdir "$work" 2>/dev/null || true
}
trap cleanup EXIT
git fetch https://github.com/vllm-project/vllm-omni.git "$revision"
git worktree add --detach "$work" "$revision"
test "$(git -C "$work" rev-parse HEAD)" = "$revision"
DOCKER_BUILDKIT=1 docker build --progress=plain --file "$work/docker/Dockerfile.cuda" --label "org.opencontainers.image.revision=$revision" --tag "$image" "$work"
docker run --rm --entrypoint python "$image" -c 'from vllm_omni.entrypoints.openai.protocol.audio import StreamingSpeechSessionConfig as C; from vllm_omni.entrypoints.openai.serving_speech_stream import __file__ as p; assert "model_input_mode" in C.model_fields; c=C(model_input_mode="incremental",text_input_mode="commitment",response_format="pcm",stream_audio=True,language="Chinese"); assert c.model_input_mode=="incremental"; assert "_run_incremental_utterance" in open(p).read(); print("Native incremental TTS API OK")'
if [ "${PUSH:-1}" = 1 ]; then docker push "$image"; fi
echo "$image"
