// SPDX-License-Identifier: GPL-3.0-only
// DW5XL fork, issue 111: see gs_native_bloom.h.
#include "gs_native_bloom.h"
#include "gs_native_taa.h"   // NativeTaa::gpuTimes (the same switches)
#include "runtime/native/native_scene.h"

#include "device.hpp"
#include "command_buffer.hpp"

#include <algorithm>
#include <cstring>

namespace
{
#include "../native/native_bloom_shaders.inc"

using namespace Vulkan;

struct BloomPush   // native_bloom.comp Registers
{
    uint32_t size[2];
    float invOut[2];
    float invIn[2];
    uint32_t mode;
    float strength;
};
static_assert(sizeof(BloomPush) == 32, "BloomPush must match native_bloom.comp");

ResourceLayout bloomLayout()
{
    ResourceLayout l{};
    l.sets[0].sampled_image_mask = 0x3u;
    l.sets[0].storage_image_mask = 0xCu;
    l.sets[0].fp_mask = 0xFu;
    for (int i = 0; i < 4; ++i) l.sets[0].meta[i].array_size = 1;
    l.push_constant_size = sizeof(BloomPush);
    return l;
}

void barrierAll(CommandBuffer &cmd)
{
    cmd.barrier(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}
} // namespace

namespace ps2x::gs
{
NativeBloom::NativeBloom(Device &device) : m_device(device)
{
    ResourceLayout l = bloomLayout();
    l.spec_constant_mask |= 1u;   // issue 148: constant 0, the picture holds linear light (no reflection here)
    m_program = device.request_program(device.request_shader(k_native_bloom_comp, sizeof(k_native_bloom_comp), &l));
}
NativeBloom::~NativeBloom() = default;

float NativeBloom::strength(int level)
{
    static const float k[4] = {0.0f, 0.4f, 0.8f, 1.4f};   // issue 111 spec: LOW, MEDIUM, HIGH (to be tuned by eye)
    return k[std::clamp(level, 0, 3)];
}

bool NativeBloom::captured(uint32_t fbp) const
{
    const auto it = m_buffers.find(fbp);
    return it != m_buffers.end() && it->second.captured;
}

void NativeBloom::drop(uint32_t fbp)
{
    if (auto it = m_buffers.find(fbp); it != m_buffers.end()) it->second.captured = it->second.blurred = false;
}

void NativeBloom::capture(CommandBuffer &cmd, uint32_t fbp, const ImageHandle &color)
{
    Buffer &b = m_buffers[fbp];
    const uint32_t W = color->get_width(), H = color->get_height();
    if (!b.before || b.W != W || b.H != H)
    {
        ImageCreateInfo info{};
        info.width = W;
        info.height = H;
        info.format = color->get_format();
        info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        info.layout = ImageLayout::General;
        b.before = m_device.create_image(info);
        ImageCreateInfo level{};
        level.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        level.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        level.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        level.layout = ImageLayout::General;
        uint32_t w = W, h = H;
        for (int i = 0; i < kLevels; ++i)
        {
            w = std::max(w / 2u, 1u);
            h = std::max(h / 2u, 1u);
            level.width = w;
            level.height = h;
            b.down[i] = m_device.create_image(level);
            b.up[i] = i + 1 < kLevels ? m_device.create_image(level) : ImageHandle{};
        }
        b.W = W; b.H = H;
    }
    barrierAll(cmd);
    cmd.copy_image(*b.before, *color);
    barrierAll(cmd);
    b.captured = true;
    ++native::counters().bloomCaptures;
}

void NativeBloom::dispatch(CommandBuffer &cmd, uint32_t mode, const ImageHandle &a, const ImageHandle &bImg,
                           const ImageHandle &out, const ImageHandle &picture, float strength)
{
    const ImageHandle &target = mode == 3u ? picture : out;
    BloomPush p{};
    p.size[0] = target->get_width();
    p.size[1] = target->get_height();
    p.invOut[0] = 1.0f / float(p.size[0]);
    p.invOut[1] = 1.0f / float(p.size[1]);
    p.invIn[0] = 1.0f / float(a->get_width());
    p.invIn[1] = 1.0f / float(a->get_height());
    p.mode = mode;
    p.strength = strength;
    cmd.set_program(m_program);
    cmd.enable_subgroup_size_control(false);
    cmd.set_subgroup_size_log2(false, 0, 0);
    cmd.set_specialization_constant_mask(1u);   // issue 148: constant 0, the picture holds linear light
    cmd.set_specialization_constant(0, ps2x::native::Scene::pictureMode());
    cmd.set_texture(0, 0, a->get_view(), mode == 0u ? StockSampler::NearestClamp : StockSampler::LinearClamp);
    cmd.set_texture(0, 1, bImg->get_view(), StockSampler::NearestClamp);
    cmd.set_storage_texture(0, 2, out->get_view());
    cmd.set_storage_texture(0, 3, picture->get_view());
    cmd.push_constants(&p, 0, sizeof(p));
    cmd.dispatch((p.size[0] + 7u) / 8u, (p.size[1] + 7u) / 8u, 1u);
    barrierAll(cmd);
}

bool NativeBloom::blur(CommandBuffer &cmd, uint32_t fbp, const ImageHandle &color)
{
    const auto it = m_buffers.find(fbp);
    if (it == m_buffers.end() || !it->second.captured) return false;
    Buffer &b = it->second;
    b.captured = false;
    b.blurred = false;
    if (b.W != color->get_width() || b.H != color->get_height()) return false;   // the picture changed size since
    Marks marks;
    const bool timed = NativeTaa::gpuTimes();
    if (timed) marks.a = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    barrierAll(cmd);
    // (unused bindings get images of the right kind: storage images stay the level / picture they are)
    dispatch(cmd, 0u, color, b.before, b.down[0], color, 0.0f);
    for (int i = 1; i < kLevels; ++i) dispatch(cmd, 1u, b.down[i - 1], b.down[i - 1], b.down[i], color, 0.0f);
    for (int i = kLevels - 2; i >= 0; --i)
        dispatch(cmd, 2u, i == kLevels - 2 ? b.down[kLevels - 1] : b.up[i + 1], b.down[i], b.up[i], color, 0.0f);
    if (timed)
    {
        marks.b = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        marks.period = cmd.get_device().get_gpu_properties().limits.timestampPeriod;
        m_marks.push_back(std::move(marks));
    }
    b.blurred = true;
    return true;
}

bool NativeBloom::add(CommandBuffer &cmd, uint32_t fbp, const ImageHandle &color, float strength)
{
    const auto it = m_buffers.find(fbp);
    if (it == m_buffers.end() || !it->second.blurred) return false;
    Buffer &b = it->second;
    b.blurred = false;
    if (b.W != color->get_width() || b.H != color->get_height()) return false;
    Marks marks;
    const bool timed = NativeTaa::gpuTimes();
    if (timed) marks.a = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    barrierAll(cmd);
    dispatch(cmd, 3u, b.up[0], b.up[0], b.down[0], color, strength / float(kLevels));
    if (timed)
    {
        marks.b = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        marks.period = cmd.get_device().get_gpu_properties().limits.timestampPeriod;
        m_marks.push_back(std::move(marks));
    }
    ++native::counters().bloomPasses;
    return true;
}

void NativeBloom::collectGpuTimes()
{
    while (!m_marks.empty())
    {
        const Marks &m = m_marks.front();
        if (!m.a->is_signalled() || !m.b->is_signalled())
        {
            if (m_marks.size() < 1024) break;
            m_marks.pop_front();
            continue;
        }
        const uint64_t ta = m.a->get_timestamp_ticks(), tb = m.b->get_timestamp_ticks();
        if (tb > ta) native::counters().gpuBloomNs += uint64_t(double(tb - ta) * double(m.period));
        m_marks.pop_front();
    }
}
} // namespace ps2x::gs
