# paraLLEl-GS is LGPL-3.0-or-later; Granite and submodules retain their licenses.
option(PS2X_ENABLE_VULKAN_GS "Build the Vulkan compute GS renderer" OFF)
set(PS2X_PARALLEL_GS_SOURCE_DIR "" CACHE PATH "Pinned paraLLEl-GS checkout with minimal submodules")
if(PS2X_ENABLE_VULKAN_GS)
    if(NOT EXISTS "${PS2X_PARALLEL_GS_SOURCE_DIR}/gs/gs_interface.cpp")
        message(FATAL_ERROR "Set PS2X_PARALLEL_GS_SOURCE_DIR to paraLLEl-GS cc6184af7e0c03da603045ca371ffa5dae9b0655 with Granite, volk and Vulkan-Headers initialized")
    endif()
    # DW5XL: the scanout output-scale / native SSAA resolve patch must be applied.
    file(READ "${PS2X_PARALLEL_GS_SOURCE_DIR}/gs/gs_interface.hpp" PS2X_PARALLEL_GS_INTERFACE)
    string(FIND "${PS2X_PARALLEL_GS_INTERFACE}" "high_resolution_scale_log2" PS2X_PARALLEL_GS_PATCHED)
    # DW5XL: and the native-width full-height field scanout patch (issue 009 v4).
    string(FIND "${PS2X_PARALLEL_GS_INTERFACE}" "high_resolution_vertical_only" PS2X_PARALLEL_GS_FIELDS_PATCHED)
    # DW5XL: and the sprite texel-edge rounding patch (terrain seams).
    file(READ "${PS2X_PARALLEL_GS_SOURCE_DIR}/gs/shaders/triangle_setup.comp" PS2X_PARALLEL_GS_TRIANGLE_SETUP)
    string(FIND "${PS2X_PARALLEL_GS_TRIANGLE_SETUP}" "samples exactly on texel edges" PS2X_PARALLEL_GS_SPRITE_PATCHED)
    # DW5XL: and the per-axis region clamp in the super-sampled fetch (issue 009 v4.3).
    file(READ "${PS2X_PARALLEL_GS_SOURCE_DIR}/gs/shaders/ubershader.comp" PS2X_PARALLEL_GS_UBERSHADER)
    string(FIND "${PS2X_PARALLEL_GS_UBERSHADER}" "issue 009 v4.3" PS2X_PARALLEL_GS_CLAMP_PATCHED)
    # DW5XL: and pictures at the output scale (issue 047).
    string(FIND "${PS2X_PARALLEL_GS_INTERFACE}" "set_smooth_sprites" PS2X_PARALLEL_GS_SMOOTH_PATCHED)
    # DW5XL: and the texture replacement hook (patch 0007; with the game's CLAMP since region textures).
    string(FIND "${PS2X_PARALLEL_GS_INTERFACE}" "uint64_t texa, uint64_t clamp" PS2X_PARALLEL_GS_REPLACE_PATCHED)
    # DW5XL: and the field-aware rendering switch (patch 0009).
    string(FIND "${PS2X_PARALLEL_GS_INTERFACE}" "disable_field_aware_rendering" PS2X_PARALLEL_GS_FIELD_SWITCH_PATCHED)
    # DW5XL: and copies of GS-drawn frames staying copies with smooth sprites (patch 0010).
    file(READ "${PS2X_PARALLEL_GS_SOURCE_DIR}/gs/gs_interface.cpp" PS2X_PARALLEL_GS_INTERFACE_CPP)
    string(FIND "${PS2X_PARALLEL_GS_INTERFACE_CPP}" "a source the GS drew itself" PS2X_PARALLEL_GS_COPY_PATCHED)
    # DW5XL: and replacements that are still loading (patch 0011).
    string(FIND "${PS2X_PARALLEL_GS_INTERFACE}" "uint64_t clamp, bool &pending" PS2X_PARALLEL_GS_PENDING_PATCHED)
    # DW5XL: and the native renderer's hook (patch 0012).
    string(FIND "${PS2X_PARALLEL_GS_INTERFACE}" "struct NativePass" PS2X_PARALLEL_GS_NATIVE_PATCHED)
    if(PS2X_PARALLEL_GS_PATCHED EQUAL -1 OR PS2X_PARALLEL_GS_SPRITE_PATCHED EQUAL -1 OR
       PS2X_PARALLEL_GS_FIELDS_PATCHED EQUAL -1 OR PS2X_PARALLEL_GS_CLAMP_PATCHED EQUAL -1 OR
       PS2X_PARALLEL_GS_SMOOTH_PATCHED EQUAL -1 OR PS2X_PARALLEL_GS_REPLACE_PATCHED EQUAL -1 OR
       PS2X_PARALLEL_GS_FIELD_SWITCH_PATCHED EQUAL -1 OR PS2X_PARALLEL_GS_COPY_PATCHED EQUAL -1 OR
       PS2X_PARALLEL_GS_PENDING_PATCHED EQUAL -1 OR PS2X_PARALLEL_GS_NATIVE_PATCHED EQUAL -1)
        message(FATAL_ERROR "paraLLEl-GS checkout lacks vendor/parallel-gs-patches; apply them with: git -C <checkout> apply <repo>/vendor/parallel-gs-patches/*.patch")
    endif()
    set(PARALLEL_GS_STANDALONE ON CACHE BOOL "" FORCE)
    set(GRANITE_TOOLS OFF CACHE BOOL "" FORCE)
    set(GRANITE_RENDERDOC_CAPTURE OFF CACHE BOOL "" FORCE)
    set(GRANITE_INSTALL_TARGETS OFF CACHE BOOL "" FORCE)
    # Issue 101 A3.5 (owner 2026-12-15): the SDL window presents through DXGI's flip model on Windows (VRR in a
    # borderless window, tearing with VSync off, a frame-latency wait); PS2X_DXGI=0 at run time keeps Vulkan's swapchain
    set(GRANITE_VULKAN_DXGI_INTEROP ON CACHE BOOL "" FORCE)
    if(MSVC)
        set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
    endif()
    add_subdirectory("${PS2X_PARALLEL_GS_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/parallel-gs" EXCLUDE_FROM_ALL)
    target_sources(ps2_runtime PRIVATE src/lib/gs/gs_vulkan_backend.cpp src/lib/gs/gs_native_renderer.cpp src/lib/gs/gs_native_taa.cpp src/lib/gs/gs_native_denoise.cpp src/lib/gs/gs_native_bloom.cpp src/lib/gs/gs_vulkan_scanout.cpp
        src/lib/gs/gs_texture_replace.cpp src/lib/gs/gs_texture_png.cpp src/lib/gs/gs_texture_dds.cpp src/lib/gs/gs_pack_flames.cpp
        src/lib/gs/gs_texture_mips.cpp src/lib/gs/gs_texture_pack.cpp src/lib/gs/vulkan_pipeline_hooks.cpp
        src/lib/gs/gs_ui_layer.cpp)
    target_link_libraries(ps2_runtime PRIVATE parallel-gs)
    # Issue 101 M3: SMAA's area and search tables (smaa/AreaTex.h, smaa/SearchTex.h; MIT, shipped with Granite)
    target_include_directories(ps2_runtime PRIVATE "${PS2X_PARALLEL_GS_SOURCE_DIR}/Granite/tools")
    target_compile_definitions(ps2_runtime PRIVATE PS2X_HAS_VULKAN_GS=1)

    # Issue 101 A3.2: the SDL3 window that Vulkan presents to (PS2X_WINDOW=sdl). SDL3 is zlib-licensed.
    option(PS2X_SDL_WINDOW "Build the SDL3 Vulkan window" ON)
    if(PS2X_SDL_WINDOW AND NOT PS2X_IS_ANDROID AND NOT PLATFORM_VITA)
        include(FetchContent)
        FetchContent_Declare(SDL3
            URL "https://github.com/libsdl-org/SDL/releases/download/release-3.4.18/SDL3-3.4.18.tar.gz"
            URL_HASH SHA256=9c75cf16330322c217dedd2e0609f1124f1b54b8633e763467b4684d0f4334a3)
        set(SDL_SHARED OFF CACHE BOOL "" FORCE)
        set(SDL_STATIC ON CACHE BOOL "" FORCE)
        set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
        set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(SDL_AUDIO OFF CACHE BOOL "" FORCE)        # sound stays on raylib's raudio
        set(SDL_RENDER OFF CACHE BOOL "" FORCE)
        set(SDL_GPU OFF CACHE BOOL "" FORCE)
        set(SDL_CAMERA OFF CACHE BOOL "" FORCE)
        set(SDL_X11_XSCRNSAVER OFF CACHE BOOL "" FORCE)   # optional X11 parts: a Linux build without their headers
        set(SDL_X11_XTEST OFF CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(SDL3)
        target_sources(ps2_runtime PRIVATE src/lib/host/host_window_sdl.cpp src/lib/host/sdl_presenter.cpp)
        target_link_libraries(ps2_runtime PRIVATE SDL3::SDL3-static)
        target_compile_definitions(ps2_runtime PRIVATE PS2X_HAS_SDL_WINDOW=1)
        # Issue 101 A3.4: ImGui in the SDL window (its SDL3 and Vulkan backends, MIT, from the ImGui checkout)
        if(TARGET imgui AND PS2X_IMGUI_SOURCE_DIR)
            target_sources(ps2_runtime PRIVATE "${PS2X_IMGUI_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp"
                                               "${PS2X_IMGUI_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp")
            target_include_directories(ps2_runtime PRIVATE "${PS2X_IMGUI_SOURCE_DIR}/backends")
            target_compile_definitions(ps2_runtime PRIVATE PS2X_HAS_IMGUI=1 IMGUI_IMPL_VULKAN_NO_PROTOTYPES=1)
        endif()
    endif()
endif()
