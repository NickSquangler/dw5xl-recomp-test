// SPDX-License-Identifier: GPL-3.0-only
#pragma once
// DW5XL fork, issue 101 M3 step 2: temporal anti-aliasing (ANTI-ALIASING = TAA) of the native renderer's pictures.
// Per frame buffer that had 3D drawn into it: the 3D draws of a frame are shifted by a sub-pixel jitter (Halton 2,3,
// 8 phases; the renderer adds it to its draws' offset), and at the anti-aliasing point (before the HUD, as SMAA) the
// picture is blended with its history, reprojected through the depth and the game camera (native_taa.comp). Off: no
// jitter, no pass (the picture as before).
#include "image.hpp"         // Vulkan::ImageHandle (Granite)
#include "query_pool.hpp"    // Vulkan::QueryPoolHandle

#include <cstdint>
#include <deque>
#include <unordered_map>

namespace Vulkan { class Device; class CommandBuffer; class Program; }

namespace ps2x::gs
{
class NativeTaa
{
public:
    explicit NativeTaa(Vulkan::Device &device);
    ~NativeTaa();

    // The jitter of phase `index` (in picture pixels, -0.5 .. 0.5): Halton(2, 3), 8 phases.
    static void jitter(uint32_t index, float &x, float &y);

    // A frame's camera: picture pixel X stands for GS position X / k; GS x = fx * x / z + cx - ofx, Z = za + zb / z.
    struct Camera
    {
        bool valid = false;
        float fx = 0, fy = 0, cx = 0, cy = 0, za = 0, zb = 0, ofx = 0, ofy = 0;
    };

    // Has this buffer been resolved before (its 3D draws are jittered from then on)? Its jitter phase for the frame
    // being drawn.
    bool active(uint32_t fbp) const { return m_buffers.count(fbp) != 0; }
    uint32_t phase(uint32_t fbp) const;

    // The depth as it is now, kept for this frame's resolve (DW5 resets Z where its alpha is set before the characters:
    // the resolve takes the nearer of both).
    void saveDepth(Vulkan::CommandBuffer &cmd, uint32_t fbp, const Vulkan::ImageHandle &depth);

    // Resolves the picture (color: RGBA8, storage; copy: a scratch image of the same size and format; depth: D32,
    // Z / 2^32) of buffer fbp. motion: rows mapping this frame's view space to the history's, or null (unknown: the
    // history is taken where it is). Returns false when there was no usable history (the picture is kept as drawn,
    // the history starts from it).
    bool resolve(Vulkan::CommandBuffer &cmd, uint32_t fbp, const Vulkan::ImageHandle &color,
                 const Vulkan::ImageHandle &copy, const Vulkan::ImageHandle &depth, float kx, float ky,
                 const Camera &camera, const float (*motion)[4]);

    // DW5XL-DEBUG issue 103 (perf): GPU time of the resolves, added to native::counters().gpuTaaNs when known
    void collectGpuTimes();
    static bool gpuTimes();

    // Tests: drop every history (the next frame of every buffer starts again)
    void reset() { m_buffers.clear(); }

private:
    struct Buffer
    {
        Vulkan::ImageHandle history[2];   // RGBA16F, the clamp's colour space; [current] is the newest
        Vulkan::ImageHandle savedDepth;
        uint32_t current = 0, phase = 0, W = 0, H = 0;
        float kx = 0, ky = 0;
        bool historyValid = false, savedValid = false;
        Camera camera;                    // the camera of the newest history
    };
    Vulkan::Device &m_device;
    Vulkan::Program *m_program = nullptr;
    std::unordered_map<uint32_t, Buffer> m_buffers;
    struct Marks { Vulkan::QueryPoolHandle a, b; float period = 1.0f; };
    std::deque<Marks> m_marks;
};
} // namespace ps2x::gs
