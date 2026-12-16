// SPDX-License-Identifier: GPL-3.0-only
#pragma once
// DW5XL fork, issue 125: the denoiser of the ray-traced sun shadows and occlusion (RAY TRACING). Each traced pass
// leaves one yes/no ray per pixel in the scratch buffer's plane 1; between its trace and apply steps, run() denoises it
// in place with AMD's FidelityFX shadow denoiser (native_denoise_shadows.comp: last frame's result reprojected through
// the depth and the camera's motion, blended over up to about 32 frames, then three edge-aware filter passes). One
// history per frame buffer and signal; the depth is kept for the next frame (save()).
// M4: the traced reflections, between their trace and apply steps, by runReflections() (FidelityFX's reflection
// denoiser, native_denoise_reflections.comp: reprojected at the surface and at the reflected hit, a spatial prefilter, a
// temporal resolve), with their own history.
#include "image.hpp"         // Vulkan::ImageHandle (Granite)
#include "buffer.hpp"        // Vulkan::BufferHandle
#include "query_pool.hpp"    // Vulkan::QueryPoolHandle

#include <cstdint>
#include <deque>
#include <unordered_map>

namespace Vulkan { class Device; class CommandBuffer; class Program; }

namespace ps2x::gs
{
class NativeDenoise
{
public:
    explicit NativeDenoise(Vulkan::Device &device);
    ~NativeDenoise();

    // Can this GPU run it (16-bit floats, subgroup votes and quads in compute shaders)?
    bool supported() const { return m_supported; }
    // On unless DW5XL-DEBUG PS2X_RT_DENOISE=0 (A/B: today's 4x4 average instead)
    static bool enabled();
    static void setEnabled(bool on);   // tests

    enum Signal : uint32_t { Shadows = 0, Occlusion = 1, SignalCount = 2 };

    // A frame's camera (native_apply_common.h): picture pixel X stands for GS position X / k; GS x = fx * x / z + cx
    // - ofx; Z = za + zb / z.
    struct Camera
    {
        bool valid = false;
        float fx = 0, fy = 0, cx = 0, cy = 0, za = 0, zb = 0, ofx = 0, ofy = 0, kx = 1, ky = 1;
    };

    // Starts a frame of buffer fbp (W x H picture pixels): motion maps this frame's view space to the last frame's
    // (rows), null when unknown (the history is then taken where it is, as TAA).
    void begin(uint32_t fbp, uint32_t W, uint32_t H, const Camera &camera, const float (*motion)[4]);
    // Denoises one signal's plane 1 (scratch: the effects' scratch buffer; planeOffset: W * H, in words) in place.
    void run(Vulkan::CommandBuffer &cmd, Signal signal, const Vulkan::ImageHandle &depth,
             const Vulkan::Buffer &scratch, uint32_t planeOffset);
    // Keeps this frame's depth (where plane 1 has a surface) for the next frame's shadows and occlusion.
    void save(Vulkan::CommandBuffer &cmd, const Vulkan::ImageHandle &depth, const Vulkan::Buffer &scratch,
              uint32_t planeOffset);
    // M4: denoises the reflections' plane 0 (what each shiny pixel's ray saw; plane 1: ray length and roughness) in place.
    void runReflections(Vulkan::CommandBuffer &cmd, const Vulkan::ImageHandle &depth, const Vulkan::Buffer &scratch,
                        uint32_t planeOffset);
    // Ends the frame: a signal that did not run in it starts again next time.
    void end();

    // DW5XL-DEBUG: GPU time of the passes, added to native::counters().gpuDenoiseNs when known
    void collectGpuTimes();

    // Tests: drop every history
    void reset() { m_buffers.clear(); }

private:
    struct History
    {
        Vulkan::ImageHandle moments[2], history, reprojection;
        uint32_t current = 0;
        bool valid = false, ranThisFrame = false;
    };
    // M4: the reflections' images; [2]: this frame's and the last frame's (cur), the others for one frame
    struct Reflections
    {
        Vulkan::ImageHandle depth[2], surface[2], radiance[2], variance[2], samples[2];
        Vulkan::ImageHandle reprojected, prefiltered, varianceTemp, prefilteredVariance, average;
        uint32_t cur = 0;
        bool valid = false, ranThisFrame = false, cleared = false;
    };
    struct Buffer
    {
        uint32_t W = 0, H = 0;
        Reflections reflections;
        Vulkan::ImageHandle prevDepth;
        Vulkan::BufferHandle mask, meta;
        History signals[SignalCount];
        Camera camera;          // the camera of the saved depth
        bool depthValid = false;
        bool cleared = false;   // its images were cleared once
    };
    struct Params
    {
        float projInv[16];      // column-major (GLSL mat4)
        float reproj[16];
        float size[4];
        uint32_t info[4];
        float misc[4];
    };
    struct ReflectParams
    {
        float invProj[16];      // column-major (GLSL mat4)
        float prevViewProj[16];
        float prevRot[16];
        float size[4];
        uint32_t info[4];
        float misc[4];
    };
    void dispatch(Vulkan::CommandBuffer &cmd, uint32_t step, uint32_t gx, uint32_t gy, const Params &p,
                  const Vulkan::ImageHandle &depth, const Vulkan::Buffer &scratch, Buffer &b, History *h,
                  const Vulkan::ImageHandle &filterInput, const Vulkan::ImageHandle &out);

    Vulkan::Device &m_device;
    bool m_supported = false;
    Vulkan::Program *m_programs[6] = {};
    Vulkan::Program *m_reflectPrograms[4] = {};
    ReflectParams m_reflectParams{};
    std::unordered_map<uint32_t, Buffer> m_buffers;
    Buffer *m_frame = nullptr;
    Params m_params{};
    Vulkan::ImageHandle m_blank;   // bound where a step reads nothing
    struct Marks { Vulkan::QueryPoolHandle a, b; float period = 1.0f; };
    std::deque<Marks> m_marks;
};
} // namespace ps2x::gs
