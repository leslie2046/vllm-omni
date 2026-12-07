# Building the AURA v2 development image

This build overlays the fork's tracked Python sources on the pinned upstream
nightly runtime (ec4b3cb5021a84a44b9f28757136262b78b43d4f). It does not rebuild
CUDA, reinstall dependencies or download models. Build on a linux/amd64 Docker
host; a GPU is not required for the build or the lightweight package check.
This is not a full upstream source build; changes to dependencies, compiled
extensions or the upstream base require a separate review/build.

```bash
git clone -b aura-v2 --single-branch https://github.com/leslie2046/vllm-omni.git
cd vllm-omni
./scripts/build-aura-v2.sh aura-v2
```

Default destination: `localhost:6000/leslie2046/vllm-omni:aura-v2`.
The script pushes automatically after a successful build and packaged-source
check. Configure registry authentication and HTTP/insecure-registry trust on
the Docker daemon as needed; the script does not change daemon settings.

```bash
./scripts/build-aura-v2.sh 2026.12.07
./scripts/build-aura-v2.sh aura-v2 --no-cache
PUSH=0 ./scripts/build-aura-v2.sh aura-v2
IMAGE_REPOSITORY=192.168.0.188:6000/leslie2046/vllm-omni ./scripts/build-aura-v2.sh aura-v2
```

On a different inference machine, replace localhost with the registry host
address (localhost always means the local Docker host). For example:

```bash
docker pull REGISTRY_HOST:6000/leslie2046/vllm-omni:aura-v2
```

Set OmniDuplex's image to that address and recreate only the aura service after
checking the mounted YAML. The image enables experimental incremental TTS
by default; set AURA_NATIVE_TTS=0 in Compose to disable it. Do not apply the old
runtime source patches on top of this image.

The package check is not an inference or regression test. Validate the new
image on the L20 before replacing a working service. Native streaming ASR is
not implemented in this branch yet.
