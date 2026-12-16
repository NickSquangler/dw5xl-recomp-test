// SPDX-License-Identifier: GPL-3.0-only
#pragma once
// DW5XL fork, issue 111: bloom for the game's light effects (BLOOM OFF/LOW/MEDIUM/HIGH), without HDR. Per frame
// buffer: at the first additive 2D draw after its 3D the picture is copied (capture); at the HUD's start the glow,
// max(picture - copy, 0), is blurred over 5 half-size levels and added to the picture (apply; native_bloom.comp).
// Off, or a frame without additive draws: no copy, no pass.
#include "image.hpp"         // Vulkan::ImageHandle (Granite)
#include "query_pool.hpp"    // Vulkan::QueryPoolHandle

#include <cstdint>
#include <deque>
#include <unordered_map>

namespace Vulkan { class Device; class CommandBuffer; class Program; }

namespace ps2x::gs
{
class NativeBloom
{
public:
    explicit NativeBloom(Vulkan::Device &device);
    ~NativeBloom();

    // BLOOM's strength per setting (0 OFF, 1 LOW, 2 MEDIUM, 3 HIGH)
    static float strength(int level);

    // The picture (RGBA8) of buffer fbp before the frame's additive draws.
    void capture(Vulkan::CommandBuffer &cmd, uint32_t fbp, const Vulkan::ImageHandle &color);
    bool captured(uint32_t fbp) const;
    // At the HUD's start, before occlusion and bounce light (their light is not glow): the glow taken from the picture
    // and blurred; the capture is used up. False without a capture.
    bool blur(Vulkan::CommandBuffer &cmd, uint32_t fbp, const Vulkan::ImageHandle &color);
    // After TAA, before SMAA and the HUD: the blurred glow added to the picture (storage RGBA8). False without a blur.
    bool add(Vulkan::CommandBuffer &cmd, uint32_t fbp, const Vulkan::ImageHandle &color, float strength);
    // Forget a capture (3D drawn after it: the next additive draw captures again)
    void drop(uint32_t fbp);

    void collectGpuTimes();   // GPU time of the passes into native::counters().gpuBloomNs (PS2X_STATS / PS2X_GPU_TIMES)

    static constexpr int kLevels = 5;

private:
    struct Buffer
    {
        Vulkan::ImageHandle before;
        Vulkan::ImageHandle down[kLevels], up[kLevels];   // RGBA16F, level 0 at half size
        uint32_t W = 0, H = 0;
        bool captured = false, blurred = false;
    };
    void dispatch(Vulkan::CommandBuffer &cmd, uint32_t mode, const Vulkan::ImageHandle &a, const Vulkan::ImageHandle &b,
                  const Vulkan::ImageHandle &out, const Vulkan::ImageHandle &picture, float strength);
    Vulkan::Device &m_device;
    Vulkan::Program *m_program = nullptr;
    std::unordered_map<uint32_t, Buffer> m_buffers;
    struct Marks { Vulkan::QueryPoolHandle a, b; float period = 1.0f; };
    std::deque<Marks> m_marks;
};
} // namespace ps2x::gs
