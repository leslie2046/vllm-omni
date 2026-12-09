# OmniDuplex Pipecat Gateway image

CPU-only independent image, not a rebuild of vLLM-Omni. Gateway source and
configuration snapshot from leslie2046/OmniDuplex commit de25a6d1b3bb5d132a6c09780967556df0b8d822.
The model servers remain external. The build installs Pipecat 1.18.0 and
checks both local ONNX analyzers before producing an image.

```sh
git fetch origin
git switch pipecat
git pull --ff-only origin pipecat
PUSH=1 IMAGE_REPOSITORY=localhost:6000/leslie2046/pipecat-gateway sh scripts/build-pipecat.sh pipecat-v1.18.0-1
```

Optional: set PIP_INDEX_URL to a trusted package mirror during build.
Runtime does not install packages. Mount a deployment-specific configuration
at /config/pipecat.yaml; set PIPECAT_ROUTER_URL, PIPECAT_ASR_URL and
PIPECAT_TTS_URL to reachable services. The image exposes port 8094. /health
checks the process, /ready checks model endpoints. The source snapshot is
maintained here for reproducible packaging; future gateway changes must be
synced and published under a new image tag. This build has not yet been
executed on the registry host.
