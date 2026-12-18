# Third-party code and notices

The maintained DW5XL port source and tools are distributed under the GNU General Public License version 3; see [LICENSE](LICENSE). Third-party material retains its applicable license and copyright notices. This license grants no rights to Dynasty Warriors game code, disc files, trademarks or assets. Generated translations and player-owned disc files are excluded from this source repository.

## PS2Recomp and runtime patches

- [PS2Recomp](https://github.com/ran-j/PS2Recomp), by ran-j and contributors: GPL-3.0. `external/PS2Recomp/` is a vendored, modified copy of the upstream runtime/recompiler with a runtime patch series and DW5XL modifications. The upstream base revision and a summary of the changes are recorded in `external/PS2Recomp/DW5XL_VENDORED.md`; later changes are recorded in this repository's Git history.
- Runtime patch series from [Voicedrew11/holyland](https://github.com/Voicedrew11/holyland), by Voicedrew11 and contributors. That repository's own tooling is MIT; its README identifies the PS2Recomp-derived `patches/` as GPL-3.0. Copies are retained in `vendor/runtime-patches/`; original patch headers and the source URLs in `list.txt` preserve provenance. Specific MIT portions are listed below.
- The vendored runtime is a modified version, not the unmodified upstream release.
- `tools/ghidra_scripts/ExportPS2Functions.java` is adapted from PS2Recomp's exporter. The other Ghidra helper scripts use Ghidra's scripting API; this repository does not vendor Ghidra itself.

## Notices for incorporated MIT portions

These notices are reproduced unchanged from the modified runtime and must accompany redistribution of the relevant portions:

- [RecompOne SPU notice](licenses/RecompOne-SPU.txt): copied Gaussian coefficients and adapted sound algorithms, including the original source path and revision. Incorporated through the runtime patch series' sound patch and the IOP runtime.
- [Verdite2 mouse indicator notice](licenses/Verdite2-mouse-indicator-LICENSE.txt): runtime mouse-capture indicator. Incorporated through the runtime patch series' indicator patch.

These notices also remain at their original locations inside the runtime and in the corresponding vendored patches.

## Other vendored code

- [xxHash](https://github.com/Cyan4973/xxHash) v0.8.2, by Yann Collet: BSD 2-Clause; the license text is at the top of `external/PS2Recomp/ps2xRuntime/src/lib/gs/third_party/xxhash.h`. Used to name textures the way PCSX2 does.
- [NVIDIA Image Scaling](https://github.com/NVIDIAGameWorks/NVIDIAImageScaling) v1.0.3, by NVIDIA CORPORATION & AFFILIATES: MIT; the license text is at `external/PS2Recomp/ps2xRuntime/src/lib/third_party/nis/LICENSE.txt`. `nis_present.h` ports its scaler (NIS_Scaler.h) and filter tables (NIS_Config.h) to a fragment shader for PC SETTINGS' UPSCALER; `tools/debug/nis_check.py` compares it with NVIDIA's shader.
- [Granite](https://github.com/Themaister/Granite), by Hans-Kristian Arntzen: MIT. Besides the Vulkan backend paraLLEl-GS builds on (a build dependency), `external/PS2Recomp/ps2xRuntime/src/lib/native/shaders/native_taa.comp` ports Granite's TAA resolve and history clamp (`assets/shaders/post/taa_resolve.frag`, `reprojection.h`, `reprojection_color_space.h`) for ANTI-ALIASING = TAA (issue 101 M3); the MIT notice is at the top of that shader.
- [FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK) v1.1.4, by Advanced Micro Devices: MIT (`external/FidelityFX/LICENSE.txt`). The shadow and reflection denoisers' GLSL shader source and the core GLSL headers they include, vendored unchanged in `external/FidelityFX/` (`DW5XL_VENDORED.md` lists them), for the ray-traced effects' denoiser (issue 125).
- [SMAA](https://github.com/iryoku/smaa), by Jorge Jimenez, Jose I. Echevarria, Belen Masia, Fernando Navarro and Diego Gutierrez: MIT (license text at the top of `SMAA.hlsl`, `AreaTex.h` and `SearchTex.h`). Taken from the copies in [Granite](https://github.com/Themaister/Granite) (MIT, part of the paraLLEl-GS checkout): the shader `assets/shaders/post/SMAA.hlsl` is compiled into the SPIR-V of `native_shaders.inc` (`native_smaa_*` wrappers, as Granite's own SMAA passes) and the tables `tools/smaa/AreaTex.h`, `SearchTex.h` are built into the runtime, for PC SETTINGS' SMAA (issue 101 M3).

- [tinyexr](https://github.com/syoyo/tinyexr) v1.0.9, by Syoyo Fujita and contributors: BSD 3-Clause (`external/tinyexr/LICENSE`), with its bundled [miniz](https://github.com/richgel999/miniz) by Rich Geldreich: MIT (`external/tinyexr/LICENSE.miniz`). Vendored unchanged (`tinyexr.h`, `miniz.c`, `miniz.h`; `external/tinyexr/DW5XL_VENDORED.md`) for `dw5xl_skyprep`, which reads the owner's EXR photo skies (issue 144).

## Compatibility notes

- `tools/shine_maps.py` (issue 108, starter shine maps) uses no third-party code: its island cutting follows the published graph-based segmentation of Felzenszwalb and Huttenlocher (2004), written for this tool. It reads other picture formats (DDS) through [Pillow](https://github.com/python-pillow/Pillow) (MIT-CMU licence) only when the user has installed it; nothing is shipped.
- Texture names follow [PCSX2](https://github.com/PCSX2/pcsx2)'s texture replacement naming (GPL-3.0) so PCSX2 texture packs can be used. The hashing in `gs_texture_replace.cpp` is written for this runtime; for region-clamped textures it follows PCSX2's `SourceRegion::Create` and `HashTextureLevel` (GPL-3.0, the same license) case for case, reimplemented over this runtime's memory shadow.

## Build dependencies

The build uses additional projects rather than vendoring their complete source into this top-level repository:

| Dependency | Source | License information |
| --- | --- | --- |
| raylib | [raysan5/raylib](https://github.com/raysan5/raylib) | zlib/libpng-style license; see the dependency's LICENSE. |
| Dear ImGui | [ocornut/imgui](https://github.com/ocornut/imgui) | MIT; see LICENSE.txt. |
| rlImGui | [raylib-extras/rlImGui](https://github.com/raylib-extras/rlImGui) | zlib-style license; see LICENSE. |
| SDL3 | [libsdl-org/SDL](https://github.com/libsdl-org/SDL), release 3.4.18 (issue 101 A3: the Vulkan window, keyboard and gamepads) | zlib license; see LICENSE.txt. |
| sse2neon, where enabled | [DLTcollab/sse2neon](https://github.com/DLTcollab/sse2neon) | Preserve the license notices in the exact dependency revision used. |
| FFmpeg | [FFmpeg](https://ffmpeg.org/legal.html) | Licensing depends on the configuration and components of the linked build; verify the actual libraries before redistributing them. |

The recompiler and dependencies can have additional transitive components; retain their upstream notices. This document records current source provenance, not a complete binary-release license manifest. Before distributing executables or dependency libraries, assemble the notices for the exact build and provide the corresponding source required by its licenses.
