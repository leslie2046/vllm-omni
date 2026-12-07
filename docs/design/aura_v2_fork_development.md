# AURA v2 development branch

Base: upstream ec4b3cb5021a84a44b9f28757136262b78b43d4f, matching OmniDuplex's pinned nightly.

Migrates the four existing OmniDuplex runtime patches into normal tracked Python source: typed user turns, bounded history, session generation parameters, and experimental native incremental TTS. L20 deployment overlay: vllm_omni/deploy/aura_omni_v2_l20.yaml. Set AURA_NATIVE_TTS=1 to opt in; default off. Native streaming ASR on the existing 1.7B Stage0 is not implemented; no external ASR service is included.

This is a development branch, not a qualified production image. Source anchors were checked against the pinned commit. GPU, Python integration, full regression and container build tests are outstanding. Do not deploy over the existing service until validated. OmniDuplex remains unchanged until an image is built and tested.
