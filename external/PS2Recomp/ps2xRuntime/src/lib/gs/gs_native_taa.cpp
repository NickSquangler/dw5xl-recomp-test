// SPDX-License-Identifier: GPL-3.0-only
// DW5XL fork, issue 101 M3 step 2: see gs_native_taa.h.
#include "gs_native_taa.h"
#include "runtime/native/native_scene.h"

#include "device.hpp"
#include "command_buffer.hpp"

#include <cstdlib>
#include <cstring>

namespace
{
#include "../native/native_taa_shaders.inc"

using namespace Vulkan;

// native_taa.comp Params (std140)
struct TaaParams
{
    float size[4];
    float scale[4];
    float cam[4], cam2[4], prev[4], prev2[4];
    float motion[3][4];
    uint32_t flags[4];
};
static_assert(sizeof(TaaParams) == 160, "TaaParams must match native_taa.comp");

ResourceLayout taaLayout()
{
    ResourceLayout l{};
    l.sets[0].sampled_image_mask = 0x0Fu;   // the picture, its depth, the saved depth, the history
    l.sets[0].storage_image_mask = 0x30u;   // the picture (result), the new history
    l.sets[0].uniform_buffer_mask = 0x40u;
    l.sets[0].fp_mask = 0x3Fu;
    for (int i = 0; i < 7; ++i) l.sets[0].meta[i].array_size = 1;
    return l;
}

void barrierAll(CommandBuffer &cmd)
{
    cmd.barrier(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}

// the radical inverse of i in base b (Halton sequence)
float radicalInverse(uint32_t i, uint32_t b)
{
    float f = 1.0f, r = 0.0f;
    while (i)
    {
        f /= float(b);
        r += f * float(i % b);
        i /= b;
    }
    return r;
}
} // namespace

namespace ps2x::gs
{
NativeTaa::NativeTaa(Device &device) : m_device(device)
{
    ResourceLayout l = taaLayout();
    l.spec_constant_mask |= 1u;   // issue 148: constant 0, the picture holds linear light (no reflection here)
    m_program = device.request_program(device.request_shader(k_native_taa_comp, sizeof(k_native_taa_comp), &l));
}
NativeTaa::~NativeTaa() = default;

void NativeTaa::jitter(uint32_t index, float &x, float &y)
{
    // phases 1..8 of Halton(2, 3) (0 would be the corner 0, 0)
    const uint32_t i = (index % 8u) + 1u;
    x = radicalInverse(i, 2u) - 0.5f;
    y = radicalInverse(i, 3u) - 0.5f;
}

uint32_t NativeTaa::phase(uint32_t fbp) const
{
    const auto it = m_buffers.find(fbp);
    return it == m_buffers.end() ? 0u : it->second.phase;
}

bool NativeTaa::gpuTimes()
{
    static const bool on = [] {
        const char *a = std::getenv("PS2X_STATS"), *b = std::getenv("PS2X_GPU_TIMES");
        return (a && *a && *a != '0') || (b && *b && *b != '0');
    }();
    return on;
}

void NativeTaa::collectGpuTimes()
{
    while (!m_marks.empty())
    {
        const Marks &m = m_marks.front();
        if (!m.a->is_signalled() || !m.b->is_signalled())
        {
            if (m_marks.size() < 1024) break;
            m_marks.pop_front();   // never resolved: drop the oldest
            continue;
        }
        const uint64_t ta = m.a->get_timestamp_ticks(), tb = m.b->get_timestamp_ticks();
        if (tb > ta) native::counters().gpuTaaNs += uint64_t(double(tb - ta) * double(m.period));
        m_marks.pop_front();
    }
}

void NativeTaa::saveDepth(CommandBuffer &cmd, uint32_t fbp, const ImageHandle &depth)
{
    Buffer &b = m_buffers[fbp];
    if (!b.savedDepth || b.savedDepth->get_width() != depth->get_width() || b.savedDepth->get_height() != depth->get_height())
    {
        ImageCreateInfo info{};
        info.width = depth->get_width();
        info.height = depth->get_height();
        info.format = depth->get_format();
        info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        info.layout = ImageLayout::General;
        b.savedDepth = m_device.create_image(info);
    }
    barrierAll(cmd);
    cmd.copy_image(*b.savedDepth, *depth);
    barrierAll(cmd);
    b.savedValid = true;
    ++native::counters().taaDepthSaves;
}

bool NativeTaa::resolve(CommandBuffer &cmd, uint32_t fbp, const ImageHandle &color, const ImageHandle &copy,
                        const ImageHandle &depth, float kx, float ky, const Camera &camera, const float (*motion)[4])
{
    auto &n = native::counters();
    Buffer &b = m_buffers[fbp];
    const uint32_t W = color->get_width(), H = color->get_height();
    if (!b.history[0] || b.W != W || b.H != H || b.kx != kx || b.ky != ky)
    {
        ImageCreateInfo info{};
        info.width = W;
        info.height = H;
        info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        info.layout = ImageLayout::General;
        for (ImageHandle &h : b.history) h = m_device.create_image(info);
        b.W = W; b.H = H; b.kx = kx; b.ky = ky;
        b.historyValid = false;
    }
    Marks marks;
    if (gpuTimes()) marks.a = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    // the picture as drawn: read from a copy, the result written over it
    barrierAll(cmd);
    cmd.copy_image(*copy, *color);
    barrierAll(cmd);

    TaaParams p{};
    p.size[0] = float(W); p.size[1] = float(H); p.size[2] = 1.0f / float(W); p.size[3] = 1.0f / float(H);
    p.scale[0] = kx; p.scale[1] = ky;
    p.scale[2] = 1.0f / 16.0f;   // Granite's blend factors: 1/16 of the new frame when still, 3/16 when fast
    p.scale[3] = 3.0f / 16.0f;
    const Camera &h = b.camera;
    const bool reproject = motion && camera.valid && h.valid;
    p.cam[0] = camera.fx; p.cam[1] = camera.fy; p.cam[2] = camera.cx; p.cam[3] = camera.cy;
    p.cam2[0] = camera.za; p.cam2[1] = camera.zb; p.cam2[2] = camera.ofx; p.cam2[3] = camera.ofy;
    p.prev[0] = h.fx; p.prev[1] = h.fy; p.prev[2] = h.cx; p.prev[3] = h.cy;
    p.prev2[0] = h.za; p.prev2[1] = h.zb; p.prev2[2] = h.ofx; p.prev2[3] = h.ofy;
    if (reproject) std::memcpy(p.motion, motion, sizeof(p.motion));
    p.flags[0] = b.historyValid ? 1u : 0u;
    p.flags[1] = reproject ? 1u : 0u;
    if (!b.historyValid) ++n.taaNoHistory;

    const uint32_t next = b.current ^ 1u;
    cmd.set_program(m_program);
    cmd.enable_subgroup_size_control(false);
    cmd.set_subgroup_size_log2(false, 0, 0);
    cmd.set_specialization_constant_mask(1u);   // issue 148: constant 0, the picture holds linear light
    cmd.set_specialization_constant(0, ps2x::native::Scene::pictureMode());
    cmd.set_texture(0, 0, copy->get_view(), StockSampler::NearestClamp);
    cmd.set_texture(0, 1, depth->get_view(), StockSampler::NearestClamp);
    cmd.set_texture(0, 2, (b.savedValid ? b.savedDepth : depth)->get_view(), StockSampler::NearestClamp);
    cmd.set_texture(0, 3, b.history[b.current]->get_view(), StockSampler::LinearClamp);
    cmd.set_storage_texture(0, 4, color->get_view());
    cmd.set_storage_texture(0, 5, b.history[next]->get_view());
    std::memcpy(cmd.allocate_constant_data(0, 6, sizeof(p)), &p, sizeof(p));
    cmd.dispatch((W + 7u) / 8u, (H + 7u) / 8u, 1u);
    barrierAll(cmd);
    if (gpuTimes())
    {
        marks.b = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        marks.period = cmd.get_device().get_gpu_properties().limits.timestampPeriod;
        m_marks.push_back(std::move(marks));
    }

    const bool hadHistory = b.historyValid;
    b.current = next;
    b.historyValid = true;
    b.savedValid = false;
    b.camera = camera;
    ++b.phase;
    ++n.taaPasses;
    return hadHistory;
}
} // namespace ps2x::gs
