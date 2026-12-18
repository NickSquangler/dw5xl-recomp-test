// SPDX-License-Identifier: GPL-3.0-only
// DW5XL fork, issue 103 step 4 (second half): the 2D layer (see gs_ui_layer.h).
#include "gs_ui_layer.h"

#include "device.hpp"
#include "command_buffer.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

namespace
{
#include "../native/native_ui_shaders.inc"

using namespace Vulkan;

std::atomic<int> g_mode{-1};   // -1: not chosen yet (PS2X_UI_LAYER decides)

struct Totals
{
    std::atomic<uint64_t> starts{0}, layerDraws{0}, endsBy3D{0}, ends{0};
    std::atomic<uint64_t> groups{0}, drawCalls{0}, composites{0}, notComposited{0}, shown{0};
};
Totals g_totals;

struct ComposePush
{
    uint32_t size[2];
    uint32_t mode;
};
static_assert(sizeof(ComposePush) == 12, "ComposePush must match native_ui_composite.comp");

ResourceLayout composeLayout()
{
    ResourceLayout l{};
    l.sets[0].sampled_image_mask = 3u;   // the 3D picture, the layer
    l.sets[0].storage_image_mask = 4u;   // the output
    l.sets[0].fp_mask = 7u;
    for (int i = 0; i < 3; ++i) l.sets[0].meta[i].array_size = 1;
    l.push_constant_size = sizeof(ComposePush);
    return l;
}

void barrierAll(CommandBuffer &cmd)
{
    cmd.barrier(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}

ImageHandle makeImage(Device &device, uint32_t w, uint32_t h, VkFormat format, VkImageUsageFlags usage)
{
    ImageCreateInfo info{};
    info.width = w;
    info.height = h;
    info.format = format;
    info.usage = usage;
    info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
    info.layout = ImageLayout::General;
    return device.create_image(info);
}
} // namespace

namespace ps2x::gs
{
int uiLayerMode()
{
    int mode = g_mode.load(std::memory_order_relaxed);
    if (mode < 0)
    {
        const char *v = std::getenv("PS2X_UI_LAYER");
        mode = v && (*v == '1' || *v == '2') ? *v - '0' : 0;
        g_mode.store(mode, std::memory_order_relaxed);
    }
    return mode;
}

void setUiLayerMode(int mode) { g_mode.store(mode == 1 || mode == 2 ? mode : 0, std::memory_order_relaxed); }

UiLayerBlend uiLayerBlend(bool blend, VkBlendFactor src, VkBlendFactor dst, VkBlendOp op)
{
    // The layer holds L (rgb) and T (a): the picture is L + T * scene. A draw blending its colour Cs with the
    // destination D = L + T * scene as src * Cs (op) dst * D gives (src * Cs (op) dst * L) + (dst * T) * scene: the
    // colour blends as on the frame buffer, the see-through share keeps dst's part of it (0 (op) dst * T). The
    // destination factors the renderer uses (ZERO, ONE, SRC_ALPHA, ONE_MINUS_SRC_ALPHA) never read the destination.
    // A draw that replaces the colour leaves no scene: L = Cs, T = 0.
    if (!blend) return {VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD};
    return {src, dst, VK_BLEND_FACTOR_ZERO, dst, op};
}

UiLayerTracker::Role UiLayerTracker::step(State &s, const DrawInfo &d)
{
    if (d.clears)   // a new frame: the buffer cleared
    {
        s = State{};
        return Role::Scene;
    }
    if (d.mesh || !d.fst)
    {
        // 3D after 2D: the 2D so far stays in the 3D picture (2D particles among the 3D effects, rec4: one-pixel
        // additive sprites before the additive strips), and the layer starts again at the next 2D draw. So the layer
        // is the 2D drawn after the frame's last 3D draw (the HUD, issue 101 work-b1.md).
        s.on = false;
        s.has3D = true;
        return Role::Scene;
    }
    if (s.on) return Role::Layer;
    if (s.has3D && d.changesColor)
    {
        s.on = true;
        return Role::Start;
    }
    return Role::Scene;   // 2D before any 3D (menus, movies), or 2D that leaves the colour as it is
}

UiLayerTracker::Role UiLayerTracker::commit(const DrawInfo &d)
{
    State &s = m_states[d.fbp];
    const bool wasOn = s.on;
    const Role r = step(s, d);
    if (wasOn && !s.on) ++(d.clears ? g_totals.ends : g_totals.endsBy3D);
    if (r == Role::Start) ++g_totals.starts;
    if (r != Role::Scene) ++g_totals.layerDraws;
    return r;
}

void UiLayerTracker::noteDraw(uint32_t dst, uint32_t src, bool identity, const int32_t rect[4])
{
    Copy &c = m_copies[dst];
    if (c.displayed) c = Copy{};   // a new round of drawing into the buffer
    c.pending = true;
    if (src == ~0u || !identity || (c.source != ~0u && c.source != src))
    {
        c.broken = true;
        return;
    }
    if (c.source == ~0u)
        std::memcpy(c.rect, rect, sizeof(c.rect));
    else
    {
        c.rect[0] = std::min(c.rect[0], rect[0]); c.rect[1] = std::min(c.rect[1], rect[1]);
        c.rect[2] = std::max(c.rect[2], rect[2]); c.rect[3] = std::max(c.rect[3], rect[3]);
    }
    c.source = src;
}

uint32_t UiLayerTracker::takeCopy(uint32_t dst, int32_t rect[4])
{
    const auto it = m_copies.find(dst);
    if (it == m_copies.end() || !it->second.pending) return ~0u;
    Copy &c = it->second;
    c.pending = false;
    if (c.broken || c.source == ~0u || !active(c.source)) return ~0u;
    std::memcpy(rect, c.rect, sizeof(c.rect));
    return c.source;
}

void UiLayerTracker::displayed(uint32_t dst)
{
    const auto it = m_copies.find(dst);
    if (it != m_copies.end()) it->second.displayed = true;
}

struct UiLayer::Impl
{
    Device &device;
    Program *compose = nullptr;
    struct Source   // a layered buffer
    {
        ImageHandle scene, layer, depth;
        float kx = 1.0f, ky = 1.0f;
        bool started = false;
    };
    struct Shown    // a buffer holding a copy of a layered one
    {
        ImageHandle picture;
        float kx = 1.0f, ky = 1.0f;
        int32_t rect[4] = {};
        bool valid = false;
    };
    std::unordered_map<uint32_t, Source> sources;
    std::unordered_map<uint32_t, Shown> shown;
    explicit Impl(Device &d) : device(d)
    {
        const ResourceLayout l = composeLayout();
        compose = device.request_program(device.request_shader(k_native_ui_composite_comp, sizeof(k_native_ui_composite_comp), &l));
    }
};

UiLayer::UiLayer(Device &device) : m_impl(std::make_unique<Impl>(device)) {}
UiLayer::~UiLayer() = default;

void UiLayer::beginGroup(CommandBuffer &cmd, uint32_t fbp, const Image &color, const Image &depth, float kx, float ky,
                         bool start)
{
    Impl::Source &s = m_impl->sources[fbp];
    const uint32_t w = color.get_width(), h = color.get_height();
    if (!s.layer || s.layer->get_width() != w || s.layer->get_height() != h)
    {
        const VkImageUsageFlags copyable = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        s.scene = makeImage(m_impl->device, w, h, color.get_format(), copyable);   // (issue 148: as the picture)
        // 16-bit floats: the see-through share and the added colour without 8-bit steps
        s.layer = makeImage(m_impl->device, w, h, VK_FORMAT_R16G16B16A16_SFLOAT, copyable | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
        s.depth = makeImage(m_impl->device, w, h, VK_FORMAT_D32_SFLOAT, copyable | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
        s.started = false;
    }
    barrierAll(cmd);
    if (start || !s.started)
    {
        cmd.copy_image(*s.scene, color);   // the 3D picture as the 2D part starts
        VkClearValue clear{};
        clear.color.float32[3] = 1.0f;     // nothing drawn: the 3D picture shows through whole
        cmd.clear_image(*s.layer, clear);
        s.started = true;
        s.kx = kx;
        s.ky = ky;
    }
    cmd.copy_image(*s.depth, depth);       // Z as the group starts (the layer's draws test and write it as the picture's)
    barrierAll(cmd);
    ++g_totals.groups;
}

const Image &UiLayer::layerImage(uint32_t fbp) const { return *m_impl->sources.at(fbp).layer; }
const Image &UiLayer::depthImage(uint32_t fbp) const { return *m_impl->sources.at(fbp).depth; }

void UiLayer::composeCopy(CommandBuffer &cmd, uint32_t dst)
{
    int32_t rect[4] = {};
    const uint32_t src = tracker.takeCopy(dst, rect);
    const auto it = src == ~0u ? m_impl->sources.end() : m_impl->sources.find(src);
    auto sh = m_impl->shown.find(dst);
    if (it == m_impl->sources.end() || !it->second.started)
    {
        if (sh != m_impl->shown.end() && sh->second.valid) ++g_totals.notComposited;
        if (sh != m_impl->shown.end()) sh->second.valid = false;
        return;
    }
    const Impl::Source &s = it->second;
    Impl::Shown &out = m_impl->shown[dst];
    const uint32_t w = s.layer->get_width(), h = s.layer->get_height();
    if (!out.picture || out.picture->get_width() != w || out.picture->get_height() != h)
        out.picture = makeImage(m_impl->device, w, h, s.scene->get_format(),   // (issue 148: as the picture)
                                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    barrierAll(cmd);
    cmd.set_program(m_impl->compose);
    cmd.enable_subgroup_size_control(false);
    cmd.set_subgroup_size_log2(false, 0, 0);
    cmd.set_specialization_constant_mask(0);
    cmd.set_texture(0, 0, s.scene->get_view(), StockSampler::LinearClamp);
    cmd.set_texture(0, 1, s.layer->get_view(), StockSampler::NearestClamp);
    cmd.set_storage_texture(0, 2, out.picture->get_view());
    const ComposePush push{{w, h}, uint32_t(uiLayerMode())};
    cmd.push_constants(&push, 0, sizeof(push));
    cmd.dispatch((w + 7u) / 8u, (h + 7u) / 8u, 1u);
    barrierAll(cmd);
    out.valid = true;
    out.kx = s.kx;
    out.ky = s.ky;
    std::memcpy(out.rect, rect, sizeof(rect));
    ++g_totals.composites;
}

ImageHandle UiLayer::shown(uint32_t dst, uint32_t width, uint32_t height, float &kx, float &ky)
{
    tracker.displayed(dst);
    const auto it = m_impl->shown.find(dst);
    if (it == m_impl->shown.end() || !it->second.valid) return {};
    const Impl::Shown &s = it->second;
    // the copies covered the whole displayed area
    if (s.rect[0] > 0 || s.rect[1] > 0 || s.rect[2] < int32_t(width) - 1 || s.rect[3] < int32_t(height) - 1) return {};
    if (float(width) * s.kx > float(s.picture->get_width()) + 0.5f || float(height) * s.ky > float(s.picture->get_height()) + 0.5f)
        return {};
    kx = s.kx;
    ky = s.ky;
    ++g_totals.shown;
    return s.picture;
}

UiLayerTotals uiLayerTotals()
{
    UiLayerTotals t;
    t.starts = g_totals.starts.load(); t.layerDraws = g_totals.layerDraws.load(); t.endsBy3D = g_totals.endsBy3D.load();
    t.ends = g_totals.ends.load(); t.groups = g_totals.groups.load(); t.drawCalls = g_totals.drawCalls.load();
    t.composites = g_totals.composites.load(); t.notComposited = g_totals.notComposited.load(); t.shown = g_totals.shown.load();
    return t;
}

void UiLayer::countDrawCall() { ++g_totals.drawCalls; }
} // namespace ps2x::gs
