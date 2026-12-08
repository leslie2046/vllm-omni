# Native E2E runtime image

The `e2e` branch is based on upstream v0.34.0 (06a28821a7f72bdb436c3df656b10f67fded0846), not on the custom AURA branch.
The image overlays the branch's vLLM-Omni sources on the matching release runtime and installs the MiniCPM-o 4.5 Code2Wav dependency pinned in the release pyproject. Other native models can be added here independently; deployments live in OmniDuplex.

On the registry/build host:

```sh
git fetch origin e2e
git switch e2e
git pull --ff-only origin e2e
PUSH=1 IMAGE_REPOSITORY=localhost:6000/leslie2046/vllm-omni \
  bash scripts/build-e2e.sh e2e-v0.34.0
```

The build script checks the package and decoder import before pushing.
It does not download model weights, start inference or modify any AURA image.
Use a new e2e-* tag for subsequent changes; configure OmniDuplex E2E_IMAGE to match.
GPU runtime compatibility and native duplex behavior require testing on the inference server.
