// SPDX-License-Identifier: GPL-3.0-only
// DW5XL fork, issue 125: see gs_native_denoise.h.
#include "gs_native_denoise.h"
#include "runtime/native/native_scene.h"

#include "device.hpp"
#include "command_buffer.hpp"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace
{
#include "../native/native_denoise_shaders.inc"

using namespace Vulkan;

// native_denoise_shadows.comp's bindings, in set 1 (set 0 holds the ray-traced passes' scene, which must stay bound)
ResourceLayout denoiseLayout()
{
    ResourceLayout l{};
    l.sets[1].sampled_image_mask = (1u << 0) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7);
    l.sets[1].storage_buffer_mask = (1u << 1) | (1u << 2) | (1u << 3);
    l.sets[1].storage_image_mask = (1u << 8) | (1u << 9) | (1u << 10);
    l.sets[1].uniform_buffer_mask = 1u << 11;
    l.sets[1].fp_mask = (1u << 0) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7) | (1u << 8) | (1u << 9) | (1u << 10);
    for (int i = 0; i < 12; ++i) l.sets[1].meta[i].array_size = 1;
    return l;
}

// native_denoise_reflections.comp's bindings (set 1): samplers 0, 2..13, the scratch buffer 1, images 14..19, params 20
ResourceLayout reflectLayout()
{
    ResourceLayout l{};
    l.sets[1].sampled_image_mask = (1u << 0) | (0xFFFu << 2);
    l.sets[1].storage_buffer_mask = 1u << 1;
    l.sets[1].storage_image_mask = 0x3Fu << 14;
    l.sets[1].uniform_buffer_mask = 1u << 20;
    l.sets[1].fp_mask = (1u << 0) | (0xFFFu << 2) | (0x3Fu << 14);
    for (int i = 0; i < 21; ++i) l.sets[1].meta[i].array_size = 1;
    return l;
}

void barrierAll(CommandBuffer &cmd)
{
    cmd.barrier(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}

using Rows = float[4][4];
void multiply(const Rows a, const Rows b, Rows out)
{
    Rows r{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k) r[i][j] += a[i][k] * b[k][j];
    std::memcpy(out, r, sizeof(r));
}
// rows -> GLSL's column-major mat4
void toColumns(const Rows m, float *out)
{
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) out[c * 4 + r] = m[r][c];
}

ImageHandle makeImage(Device &device, uint32_t W, uint32_t H, VkFormat format)
{
    ImageCreateInfo info{};
    info.width = W;
    info.height = H;
    info.format = format;
    info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
    info.layout = ImageLayout::General;
    return device.create_image(info);
}

bool gpuTimes()
{
    static const bool on = [] {
        const char *a = std::getenv("PS2X_STATS"), *b = std::getenv("PS2X_GPU_TIMES");
        return (a && *a && *a != '0') || (b && *b && *b != '0');
    }();
    return on;
}
} // namespace

namespace ps2x::gs
{
NativeDenoise::NativeDenoise(Device &device) : m_device(device)
{
    const auto &f = device.get_device_features();
    const VkSubgroupFeatureFlags need = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT | VK_SUBGROUP_FEATURE_QUAD_BIT;
    m_supported = f.vk12_features.shaderFloat16 &&
                  (f.vk11_props.subgroupSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
                  (f.vk11_props.subgroupSupportedOperations & need) == need;
    if (!m_supported) return;
    const ResourceLayout l = denoiseLayout();
    const uint32_t *code[6] = {k_native_denoise_shadows_0, k_native_denoise_shadows_1, k_native_denoise_shadows_2,
                               k_native_denoise_shadows_3, k_native_denoise_shadows_4, k_native_denoise_shadows_5};
    const size_t sizes[6] = {sizeof(k_native_denoise_shadows_0), sizeof(k_native_denoise_shadows_1),
                             sizeof(k_native_denoise_shadows_2), sizeof(k_native_denoise_shadows_3),
                             sizeof(k_native_denoise_shadows_4), sizeof(k_native_denoise_shadows_5)};
    for (int i = 0; i < 6; ++i) m_programs[i] = device.request_program(device.request_shader(code[i], sizes[i], &l));
    const ResourceLayout rl = reflectLayout();
    const uint32_t *rcode[4] = {k_native_denoise_reflections_0, k_native_denoise_reflections_1,
                                k_native_denoise_reflections_2, k_native_denoise_reflections_3};
    const size_t rsizes[4] = {sizeof(k_native_denoise_reflections_0), sizeof(k_native_denoise_reflections_1),
                              sizeof(k_native_denoise_reflections_2), sizeof(k_native_denoise_reflections_3)};
    for (int i = 0; i < 4; ++i)
        m_reflectPrograms[i] = device.request_program(device.request_shader(rcode[i], rsizes[i], &rl));
    ImageCreateInfo info = ImageCreateInfo::immutable_2d_image(1, 1, VK_FORMAT_R16G16B16A16_SFLOAT);
    info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
    info.layout = ImageLayout::General;
    const uint16_t zero[4] = {};
    ImageInitialData init{zero, 0, 0};
    m_blank = device.create_image(info, &init);
}
NativeDenoise::~NativeDenoise() = default;

namespace
{
std::atomic<int> s_enabled{-1};   // -1: as PS2X_RT_DENOISE says
}
bool NativeDenoise::enabled()
{
    static const bool env = [] { const char *e = std::getenv("PS2X_RT_DENOISE"); return !(e && *e == '0'); }();
    const int v = s_enabled.load();
    return v < 0 ? env : v != 0;
}
void NativeDenoise::setEnabled(bool on) { s_enabled = on ? 1 : 0; }

void NativeDenoise::begin(uint32_t fbp, uint32_t W, uint32_t H, const Camera &camera, const float (*motion)[4])
{
    Buffer &b = m_buffers[fbp];
    if (b.W != W || b.H != H || !b.prevDepth || b.camera.kx != camera.kx || b.camera.ky != camera.ky)
    {
        b = Buffer{};
        b.W = W; b.H = H;
        b.prevDepth = makeImage(m_device, W, H, VK_FORMAT_R32_SFLOAT);
        BufferCreateInfo bi{};
        bi.domain = BufferDomain::Device;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bi.size = VkDeviceSize((W + 7u) / 8u) * ((H + 3u) / 4u) * 4u;
        b.mask = m_device.create_buffer(bi);
        bi.size = VkDeviceSize((W + 7u) / 8u) * ((H + 7u) / 8u) * 4u;
        b.meta = m_device.create_buffer(bi);
        for (History &h : b.signals)
        {
            h.moments[0] = makeImage(m_device, W, H, VK_FORMAT_R16G16B16A16_SFLOAT);
            h.moments[1] = makeImage(m_device, W, H, VK_FORMAT_R16G16B16A16_SFLOAT);
            h.history = makeImage(m_device, W, H, VK_FORMAT_R16G16_SFLOAT);
            h.reprojection = makeImage(m_device, W, H, VK_FORMAT_R16G16_SFLOAT);
        }
    }
    for (History &h : b.signals) h.ranThisFrame = false;
    b.reflections.ranThisFrame = false;
    m_frame = &b;

    // FidelityFX's clip space: ndc x right, y up (uv = (pixel + 0.5) / size), the depth texture's value d = Z / 2^32.
    // This frame: view x / z = A ndc.x + A + B (picture pixel X = GS x * k, GS x = view x / z * fx + cx - ofx), 1 / z
    // = (Z - za) / zb; as a homogeneous 4x4 (w = 1 / z).
    const float k32 = 4294967296.0f;
    const Camera &c = camera;
    const float A = float(W) / (2.0f * c.kx * c.fx), B = (c.ofx - c.cx - 0.5f / c.kx) / c.fx;
    const float Ay = float(H) / (2.0f * c.ky * c.fy), By = (c.ofy - c.cy - 0.5f / c.ky) / c.fy;
    const Rows projInv = {{A, 0, 0, A + B}, {0, -Ay, 0, Ay + By}, {0, 0, 0, 1}, {0, 0, k32 / c.zb, -c.za / c.zb}};
    // the last frame: its view space -> its clip space (its own camera)
    const Camera &q = b.depthValid && b.camera.valid ? b.camera : camera;
    const Rows prevProj = {
        {2.0f * c.kx * q.fx / float(W), 0, 2.0f * (c.kx * (q.cx - q.ofx) + 0.5f) / float(W) - 1.0f, 0},
        {0, -2.0f * c.ky * q.fy / float(H), 1.0f - 2.0f * (c.ky * (q.cy - q.ofy) + 0.5f) / float(H), 0},
        {0, 0, q.za / k32, q.zb / k32},
        {0, 0, 1, 0}};
    Rows move = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    if (motion)
        for (int r = 0; r < 3; ++r)
            for (int col = 0; col < 4; ++col) move[r][col] = motion[r][col];
    Rows t, reproj;
    multiply(move, projInv, t);
    multiply(prevProj, t, reproj);

    // M4: the reflections' matrices, in metres (S: view units / 100; FidelityFX's edge-stopping weights assume them):
    // clip -> this view (S projInv), this view -> the last frame's clip (prevProj move S^-1), and the last frame's
    // directions into this frame's (the transpose of the motion's rotation)
    {
        Rows S = {{0.01f, 0, 0, 0}, {0, 0.01f, 0, 0}, {0, 0, 0.01f, 0}, {0, 0, 0, 1}};
        Rows Si = {{100.0f, 0, 0, 0}, {0, 100.0f, 0, 0}, {0, 0, 100.0f, 0}, {0, 0, 0, 1}};
        Rows invProj, t2, prevViewProj;
        multiply(S, projInv, invProj);
        multiply(move, Si, t2);
        multiply(prevProj, t2, prevViewProj);
        Rows rot = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
        for (int r = 0; r < 3; ++r)
            for (int col = 0; col < 3; ++col) rot[r][col] = move[col][r];
        ReflectParams &rp = m_reflectParams;
        rp = ReflectParams{};
        toColumns(invProj, rp.invProj);
        toColumns(prevViewProj, rp.prevViewProj);
        toColumns(rot, rp.prevRot);
        rp.size[0] = float(W); rp.size[1] = float(H); rp.size[2] = 1.0f / float(W); rp.size[3] = 1.0f / float(H);
        rp.misc[0] = 0.7f;   // temporal stability (FidelityFX's sample's default)
        rp.misc[1] = 0.6f;   // roughness threshold: every shiny pixel (native_rt.comp writes 0.01 .. 0.5)
    }
    Params &p = m_params;
    p = Params{};
    toColumns(projInv, p.projInv);
    toColumns(reproj, p.reproj);
    p.size[0] = float(W); p.size[1] = float(H); p.size[2] = 1.0f / float(W); p.size[3] = 1.0f / float(H);
    static const float s_sigma = [] {   // DW5XL-DEBUG: the filter's depth similarity (view units; a soldier is ~180)
        const char *e = std::getenv("PS2X_RT_DENOISE_DEPTH");
        const float v = e ? float(std::atof(e)) : 16.0f;
        return v > 0.0f ? v : 16.0f;
    }();
    p.misc[0] = s_sigma;
    b.camera = camera;
    if (!motion) ++native::counters().rtDenoiseNoMotion;
}

void NativeDenoise::dispatch(CommandBuffer &cmd, uint32_t step, uint32_t gx, uint32_t gy, const Params &p,
                             const ImageHandle &depth, const Vulkan::Buffer &scratch, Buffer &b, History *h,
                             const ImageHandle &filterInput, const ImageHandle &out)
{
    cmd.set_program(m_programs[step]);
    cmd.enable_subgroup_size_control(false);
    cmd.set_subgroup_size_log2(false, 0, 0);
    cmd.set_specialization_constant_mask(0);
    cmd.set_texture(1, 0, depth->get_view(), StockSampler::NearestClamp);
    cmd.set_storage_buffer(1, 1, scratch);
    cmd.set_storage_buffer(1, 2, *b.mask);
    cmd.set_storage_buffer(1, 3, *b.meta);
    cmd.set_texture(1, 4, b.prevDepth->get_view(), StockSampler::NearestClamp);
    cmd.set_texture(1, 5, (h ? h->moments[h->current] : m_blank)->get_view(), StockSampler::NearestClamp);
    cmd.set_texture(1, 6, (h ? h->history : m_blank)->get_view(), StockSampler::LinearClamp);
    cmd.set_texture(1, 7, (filterInput ? filterInput : m_blank)->get_view(), StockSampler::NearestClamp);
    cmd.set_storage_texture(1, 8, (out ? out : h ? h->reprojection : b.signals[0].reprojection)->get_view());   // rg16f
    cmd.set_storage_texture(1, 9, (h ? h->moments[h->current ^ 1u] : m_blank)->get_view());
    cmd.set_storage_texture(1, 10, b.prevDepth->get_view());
    std::memcpy(cmd.allocate_constant_data(1, 11, sizeof(p)), &p, sizeof(p));
    cmd.dispatch(gx, gy, 1u);
    barrierAll(cmd);
}

void NativeDenoise::run(CommandBuffer &cmd, Signal signal, const ImageHandle &depth, const Vulkan::Buffer &scratch,
                        uint32_t planeOffset)
{
    if (!m_frame || !m_supported) return;
    Buffer &b = *m_frame;
    History &h = b.signals[signal];
    Marks marks;
    if (gpuTimes()) marks.a = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    if (!b.cleared)
    {
        // nothing undefined is ever read (FidelityFX reads the last frame's buffers where the depth matches)
        barrierAll(cmd);
        VkClearValue zero{};
        cmd.clear_image(*b.prevDepth, zero);
        for (History &s : b.signals)
            for (const ImageHandle *i : {&s.moments[0], &s.moments[1], &s.history, &s.reprojection})
                cmd.clear_image(**i, zero);
        cmd.fill_buffer(*b.mask, 0u);
        cmd.fill_buffer(*b.meta, 0u);
        barrierAll(cmd);
        b.cleared = true;
    }
    Params p = m_params;
    p.info[0] = h.valid && b.depthValid ? 0u : 1u;   // first frame: no history
    p.info[1] = planeOffset;
    const uint32_t W = b.W, H = b.H;
    const uint32_t tilesX = (W + 7u) / 8u, tilesY = (H + 3u) / 4u;
    const ImageHandle none;
    dispatch(cmd, 0u, (tilesX + 3u) / 4u, (tilesY + 3u) / 4u, p, depth, scratch, b, &h, none, none);
    dispatch(cmd, 1u, (W + 7u) / 8u, (H + 7u) / 8u, p, depth, scratch, b, &h, none, h.reprojection);
    dispatch(cmd, 2u, (W + 7u) / 8u, (H + 7u) / 8u, p, depth, scratch, b, &h, h.reprojection, h.history);
    dispatch(cmd, 3u, (W + 7u) / 8u, (H + 7u) / 8u, p, depth, scratch, b, &h, h.history, h.reprojection);
    dispatch(cmd, 4u, (W + 7u) / 8u, (H + 7u) / 8u, p, depth, scratch, b, &h, h.reprojection, h.reprojection);
    if (!h.valid || !b.depthValid) ++native::counters().rtDenoiseFresh;
    h.current ^= 1u;
    h.valid = true;
    h.ranThisFrame = true;
    ++native::counters().rtDenoisePasses[signal];
    if (gpuTimes())
    {
        marks.b = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        marks.period = cmd.get_device().get_gpu_properties().limits.timestampPeriod;
        m_marks.push_back(std::move(marks));
    }
}

void NativeDenoise::save(CommandBuffer &cmd, const ImageHandle &depth, const Vulkan::Buffer &scratch, uint32_t planeOffset)
{
    if (!m_frame || !m_supported) return;
    Buffer &b = *m_frame;
    Params p = m_params;
    p.info[1] = planeOffset;
    const ImageHandle none;
    dispatch(cmd, 5u, (b.W + 7u) / 8u, (b.H + 7u) / 8u, p, depth, scratch, b, nullptr, none, none);
    b.depthValid = true;
}

void NativeDenoise::end()
{
    if (!m_frame) return;
    Buffer &b = *m_frame;
    for (History &h : b.signals)
        if (!h.ranThisFrame) h.valid = false;   // a signal that skipped a frame starts again
    if (!b.reflections.ranThisFrame) b.reflections.valid = false;
    m_frame = nullptr;
}

void NativeDenoise::runReflections(CommandBuffer &cmd, const ImageHandle &depth, const Vulkan::Buffer &scratch,
                                   uint32_t planeOffset)
{
    if (!m_frame || !m_supported) return;
    Buffer &b = *m_frame;
    Reflections &r = b.reflections;
    const uint32_t W = b.W, H = b.H;
    Marks marks;
    if (gpuTimes()) marks.a = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    if (!r.depth[0])
    {
        for (int i = 0; i < 2; ++i)
        {
            r.depth[i] = makeImage(m_device, W, H, VK_FORMAT_R32_SFLOAT);
            r.surface[i] = makeImage(m_device, W, H, VK_FORMAT_R8G8B8A8_UNORM);
            r.radiance[i] = makeImage(m_device, W, H, VK_FORMAT_R16G16B16A16_SFLOAT);
            r.variance[i] = makeImage(m_device, W, H, VK_FORMAT_R16_SFLOAT);
            r.samples[i] = makeImage(m_device, W, H, VK_FORMAT_R16_SFLOAT);
        }
        r.reprojected = makeImage(m_device, W, H, VK_FORMAT_R16G16B16A16_SFLOAT);
        r.prefiltered = makeImage(m_device, W, H, VK_FORMAT_R16G16B16A16_SFLOAT);
        r.varianceTemp = makeImage(m_device, W, H, VK_FORMAT_R16_SFLOAT);
        r.prefilteredVariance = makeImage(m_device, W, H, VK_FORMAT_R16_SFLOAT);
        r.average = makeImage(m_device, (W + 7u) / 8u, (H + 7u) / 8u, VK_FORMAT_R16G16B16A16_SFLOAT);
    }
    if (!r.cleared)
    {
        barrierAll(cmd);   // nothing undefined is ever read (no NaN from an image never written)
        VkClearValue zero{};
        for (int i = 0; i < 2; ++i)
            for (const ImageHandle *im : {&r.depth[i], &r.surface[i], &r.radiance[i], &r.variance[i], &r.samples[i]})
                cmd.clear_image(**im, zero);
        for (const ImageHandle *im : {&r.reprojected, &r.prefiltered, &r.varianceTemp, &r.prefilteredVariance, &r.average})
            cmd.clear_image(**im, zero);
        barrierAll(cmd);
        r.cleared = true;
    }
    ReflectParams p = m_reflectParams;
    p.info[0] = r.valid ? 0u : 1u;
    p.info[1] = planeOffset;
    const uint32_t now = r.cur ^ 1u, before = r.cur;   // this frame writes the other half of each pair
    const uint32_t gx = (W + 7u) / 8u, gy = (H + 7u) / 8u;
    for (uint32_t step = 0; step < 4u; ++step)
    {
        cmd.set_program(m_reflectPrograms[step]);
        cmd.enable_subgroup_size_control(false);
        cmd.set_subgroup_size_log2(false, 0, 0);
        cmd.set_specialization_constant_mask(0);
        cmd.set_texture(1, 0, depth->get_view(), StockSampler::NearestClamp);
        cmd.set_storage_buffer(1, 1, scratch);
        cmd.set_texture(1, 2, r.depth[now]->get_view(), StockSampler::NearestClamp);
        cmd.set_texture(1, 3, r.surface[now]->get_view(), StockSampler::NearestClamp);
        cmd.set_texture(1, 4, r.depth[before]->get_view(), StockSampler::NearestClamp);
        cmd.set_texture(1, 5, r.surface[before]->get_view(), StockSampler::LinearClamp);
        cmd.set_texture(1, 6, r.radiance[before]->get_view(), StockSampler::LinearClamp);
        cmd.set_texture(1, 7, r.variance[before]->get_view(), StockSampler::LinearClamp);
        cmd.set_texture(1, 8, r.samples[before]->get_view(), StockSampler::LinearClamp);
        cmd.set_texture(1, 9, r.average->get_view(), StockSampler::LinearClamp);
        // per step: what it reads (10..13) and writes (14..19); unused ones get a harmless image
        const ImageHandle &inA = step == 3 ? r.prefiltered : r.varianceTemp;
        cmd.set_texture(1, 10, inA->get_view(), StockSampler::NearestClamp);
        cmd.set_texture(1, 11, r.prefilteredVariance->get_view(), StockSampler::NearestClamp);
        cmd.set_texture(1, 12, r.samples[now]->get_view(), StockSampler::NearestClamp);
        cmd.set_texture(1, 13, r.reprojected->get_view(), StockSampler::NearestClamp);
        const ImageHandle &o0 = step == 1 ? r.reprojected : step == 2 ? r.prefiltered : r.radiance[now];
        const ImageHandle &o1 = step == 1 ? r.varianceTemp : step == 2 ? r.prefilteredVariance : r.variance[now];
        cmd.set_storage_texture(1, 14, o0->get_view());
        cmd.set_storage_texture(1, 15, o1->get_view());
        cmd.set_storage_texture(1, 16, r.samples[now]->get_view());
        cmd.set_storage_texture(1, 17, r.average->get_view());
        cmd.set_storage_texture(1, 18, r.surface[now]->get_view());
        cmd.set_storage_texture(1, 19, r.depth[now]->get_view());
        std::memcpy(cmd.allocate_constant_data(1, 20, sizeof(p)), &p, sizeof(p));
        cmd.dispatch(gx, gy, 1u);
        barrierAll(cmd);
    }
    if (!r.valid) ++native::counters().rtDenoiseFresh;
    r.cur = now;
    r.valid = true;
    r.ranThisFrame = true;
    ++native::counters().rtDenoisePasses[2];
    if (gpuTimes())
    {
        marks.b = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        marks.period = cmd.get_device().get_gpu_properties().limits.timestampPeriod;
        m_marks.push_back(std::move(marks));
    }
}

void NativeDenoise::collectGpuTimes()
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
        if (tb > ta) native::counters().gpuDenoiseNs += uint64_t(double(tb - ta) * double(m.period));
        m_marks.pop_front();
    }
}
} // namespace ps2x::gs
