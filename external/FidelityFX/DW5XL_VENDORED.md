# FidelityFX denoiser (vendored)

From AMD's FidelityFX SDK, tag v1.1.4 (https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/tree/v1.1.4),
downloaded 2026-12-16 with the owner's permission (issue 125), file by file from raw.githubusercontent.com. MIT licence:
`LICENSE.txt` (Copyright (C) 2024 Advanced Micro Devices, Inc.); every file keeps its own notice.

Only the shader source the Vulkan (GLSL) denoiser needs, paths as in the SDK:
- `sdk/include/FidelityFX/gpu/denoiser/`: the shadow denoiser (prepare, tile classification, filter, util, GLSL
  callbacks) and the reflection denoiser (prefilter, reproject, temporal resolve, common, config, GLSL callbacks),
  resources.
- `sdk/include/FidelityFX/gpu/`: the core GLSL headers they include.
Left out: the HLSL callbacks, the CPU-side SDK and its backends. Later SDK versions (2.x) ship the denoiser only as a
signed DirectX 12 library under another licence; they are not used.

Unchanged copies. The fork's own shaders (`native_denoise_*.comp`) include them and supply the callbacks' inputs.
