// SPDX-License-Identifier: GPL-3.0-only
// DW5XL fork, issue 101: see gs_native_renderer.h.
#include "gs_native_renderer.h"
#include "gs_texture_replace.h"
#include "runtime/native/native_scene.h"

#include "gs_interface.hpp"
#include "device.hpp"
#include "command_buffer.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace
{
#include "../native/native_shaders.inc"

using namespace Vulkan;

constexpr uint32_t kCT32 = 0x00, kCT24 = 0x01;
constexpr uint32_t kZ32 = 0x30, kZ24 = 0x31, kZ16 = 0x32, kZ16S = 0x3A;
constexpr uint32_t kMaxTall = 16384; // the samples stack vertically in one image

// The draw shaders' push constants (native_draw.vert/.frag Registers).
struct DrawPush
{
    float offset[2];
    float scale[2];
    uint32_t flags;
    uint32_t alphaRef;
    float fix;
    uint32_t fogColor;
    float texelScale[2];
    uint32_t pass;
    uint32_t pad0;
    float light[4];       // phase 2: per-pixel lighting
    float lightColor[4];
    float ambient[4];
    float maxColor[4];
};
static_assert(sizeof(DrawPush) == 112 && offsetof(DrawPush, light) == 48, "DrawPush must match native_draw.vert/.frag");

// The load/store shaders' push constants (native_common.h Registers).
struct VramPush
{
    int32_t base[2];
    uint32_t size[2];
    uint32_t fbp, fbw, fpsm, zbp, zpsm, numSamples, vramWords, writeColor, writeZ;
};
static_assert(sizeof(VramPush) == 52, "VramPush must match native_common.h");

ResourceLayout computeLayout()
{
    ResourceLayout l{};
    l.sets[0].storage_buffer_mask = 3u;
    l.sets[0].meta[0].array_size = 1;
    l.sets[0].meta[1].array_size = 1;
    l.push_constant_size = sizeof(VramPush);
    return l;
}
ResourceLayout vertexLayout()
{
    ResourceLayout l{};
    l.input_mask = 0x1Fu;
    l.push_constant_size = sizeof(DrawPush);
    return l;
}
// The ground shadow pass's push constants (native_shadow_apply.comp Registers).
struct ApplyPush
{
    int32_t base[2];
    uint32_t size[2];
    uint32_t fbp, fbw, fpsm, zbp, zpsm, numSamples, vramWords, xLog2, yLog2;
    float ofx, ofy, fx, fy, cx, cy, za, zb;
    float aoRadius, aoStrength;
    float giRadius, giStrength;
    uint32_t giStep;
};
static_assert(sizeof(ApplyPush) == 104, "ApplyPush must match native_apply_common.h");
// The shadow uniform block (native_draw.frag, native_shadow_apply.comp): rows, then strength, ground bias, texel,
// character bias.
struct ShadowBlock
{
    float rows[12];
    float params[4];
};
constexpr uint32_t kShadowSize = 2048;

ResourceLayout shadowApplyLayout()
{
    ResourceLayout l{};
    l.sets[0].storage_buffer_mask = 1u;
    l.sets[0].sampled_image_mask = 2u;
    l.sets[0].uniform_buffer_mask = 4u;
    l.sets[0].fp_mask = 2u;
    for (int i = 0; i < 3; ++i) l.sets[0].meta[i].array_size = 1;
    l.push_constant_size = sizeof(ApplyPush);
    return l;
}
ResourceLayout aoLayout()
{
    ResourceLayout l{};
    l.sets[0].storage_buffer_mask = 1u;
    l.sets[0].meta[0].array_size = 1;
    l.push_constant_size = sizeof(ApplyPush);
    return l;
}
ResourceLayout giLayout()
{
    ResourceLayout l{};
    l.sets[0].storage_buffer_mask = 3u;   // VRAM, the scratch buffer
    l.sets[0].meta[0].array_size = 1;
    l.sets[0].meta[1].array_size = 1;
    l.push_constant_size = sizeof(ApplyPush);
    return l;
}
ResourceLayout shadowVertexLayout()
{
    ResourceLayout l{};
    l.input_mask = 1u;
    l.push_constant_size = 48;
    return l;
}

ResourceLayout fragmentLayout()
{
    ResourceLayout l{};
    l.sets[0].sampled_image_mask = 3u;   // the texture, the shadow map
    l.sets[0].uniform_buffer_mask = 4u;  // the shadow block
    l.sets[0].fp_mask = 3u;
    for (int i = 0; i < 3; ++i) l.sets[0].meta[i].array_size = 1;
    l.output_mask = 1u;
    l.push_constant_size = sizeof(DrawPush);
    return l;
}

// PS2 ALPHA (A-B)*C + D as Vulkan blending of the first pass (colour; its alpha output carries C).
struct BlendSetup
{
    bool ok = false, blend = false, writeColor = true;
    VkBlendFactor src = VK_BLEND_FACTOR_ONE, dst = VK_BLEND_FACTOR_ZERO;
    VkBlendOp op = VK_BLEND_OP_ADD;
};
BlendSetup blendSetup(uint64_t alpha)
{
    const uint32_t a = alpha & 3u, b = (alpha >> 2) & 3u, c = (alpha >> 4) & 3u, d = (alpha >> 6) & 3u;
    BlendSetup r;
    if (c == 1u || c == 3u) return r; // destination alpha as the factor: not supported yet
    r.ok = true;
    // 0 = Cs, 1 = Cd, 2 = 0
    if (a == b) // (X - X) * C + D = D
    {
        if (d == 0u) return r;                    // Cs: no blending
        if (d == 1u) { r.writeColor = false; return r; }  // Cd: colour unchanged
        r.blend = true; r.src = VK_BLEND_FACTOR_ZERO; r.dst = VK_BLEND_FACTOR_ZERO; return r;   // 0
    }
    r.blend = true;
    const auto set = [&](VkBlendFactor s, VkBlendFactor t, VkBlendOp o) { r.src = s; r.dst = t; r.op = o; };
    if (a == 0u && b == 1u && d == 1u) set(VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD);
    else if (a == 0u && b == 2u && d == 1u) set(VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD);
    else if (a == 2u && b == 0u && d == 1u) set(VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_REVERSE_SUBTRACT);
    else if (a == 0u && b == 2u && d == 2u) set(VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD);
    else if (a == 0u && b == 1u && d == 2u) set(VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_OP_SUBTRACT);
    else if (a == 1u && b == 0u && d == 0u) set(VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_OP_ADD);
    else if (a == 1u && b == 2u && d == 0u) set(VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_OP_ADD);
    else if (a == 1u && b == 2u && d == 2u) set(VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_OP_ADD);
    else r.ok = false;
    return r;
}

uint64_t tex0Bits(const GSTex0Reg &t)
{
    return t.tbp0 | (uint64_t(t.tbw) << 14) | (uint64_t(t.psm) << 20) | (uint64_t(t.tw) << 26) | (uint64_t(t.th) << 30) |
           (uint64_t(t.tcc) << 34) | (uint64_t(t.tfx) << 35) | (uint64_t(t.cbp) << 37) | (uint64_t(t.cpsm) << 51) |
           (uint64_t(t.csm) << 55) | (uint64_t(t.csa) << 56);
}
uint64_t texaBits(const GSTexaReg &t) { return t.ta0 | (uint64_t(t.aem) << 15) | (uint64_t(t.ta1) << 32); }
} // namespace

namespace ps2x::gs
{
struct NativeRenderer::Draw
{
    std::vector<Vertex> vertices;
    Vulkan::ImageHandle texture;  // null without TME
    bool linear = false;
    BlendSetup blend;
    bool alphaPass = false;       // blended into a 32-bit frame buffer: alpha written by a second pass
    bool depthTest = false, depthWrite = false;
    VkCompareOp depthCompare = VK_COMPARE_OP_ALWAYS;
    int32_t scissor[4];           // x0, y0, x1, y1 inclusive
    DrawPush push{};
};

struct NativeRenderer::Impl
{
    Device &device;
    Program *load = nullptr, *store = nullptr, *draw = nullptr, *shadowDraw = nullptr, *shadowApply = nullptr, *ao = nullptr, *gi = nullptr;
    ImageHandle shadowMap;
    BufferHandle scratch;
    ImageHandle color, depth, blank;   // blank: bound when a draw has no texture (the binding must be valid)
    uint32_t imageWidth = 0, imageHeight = 0;

    // Textures: (TEX0, TEXA, memory generation) -> name -> image.
    struct KeyHash
    {
        size_t operator()(const std::array<uint64_t, 3> &k) const { return size_t(k[0] * 31u ^ k[1] * 131u ^ k[2]); }
    };
    std::unordered_map<std::array<uint64_t, 3>, TextureName, KeyHash> names;
    std::unordered_map<TextureName, ImageHandle, TextureNameHash> images;

    explicit Impl(Device &d) : device(d)
    {
        const ResourceLayout cl = computeLayout(), vl = vertexLayout(), fl = fragmentLayout();
        load = device.request_program(device.request_shader(k_native_load_comp, sizeof(k_native_load_comp), &cl));
        store = device.request_program(device.request_shader(k_native_store_comp, sizeof(k_native_store_comp), &cl));
        draw = device.request_program(device.request_shader(k_native_draw_vert, sizeof(k_native_draw_vert), &vl),
                                      device.request_shader(k_native_draw_frag, sizeof(k_native_draw_frag), &fl));
        const ResourceLayout sal = shadowApplyLayout(), svl = shadowVertexLayout(), sfl{}, aol = aoLayout();
        ao = device.request_program(device.request_shader(k_native_ao_comp, sizeof(k_native_ao_comp), &aol));
        const ResourceLayout gil = giLayout();
        gi = device.request_program(device.request_shader(k_native_gi_comp, sizeof(k_native_gi_comp), &gil));
        shadowApply = device.request_program(device.request_shader(k_native_shadow_apply_comp, sizeof(k_native_shadow_apply_comp), &sal));
        shadowDraw = device.request_program(device.request_shader(k_native_shadow_vert, sizeof(k_native_shadow_vert), &svl),
                                            device.request_shader(k_native_shadow_frag, sizeof(k_native_shadow_frag), &sfl));
        ImageCreateInfo sinfo{};
        sinfo.width = kShadowSize;
        sinfo.height = kShadowSize;
        sinfo.format = VK_FORMAT_D32_SFLOAT;
        sinfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        sinfo.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        sinfo.layout = ImageLayout::General;
        shadowMap = device.create_image(sinfo);
        const uint32_t white = ~0u;
        ImageInitialData init{&white, 0, 0};
        blank = device.create_image(ImageCreateInfo::immutable_2d_image(1, 1, VK_FORMAT_R8G8B8A8_UNORM), &init);
    }

    ImageHandle texture(GSTextureReplacer *textures, uint64_t tex0, uint64_t texa)
    {
        if (!textures) return {};
        const std::array<uint64_t, 3> key{tex0, texa, textures->memory().generation()};
        auto it = names.find(key);
        TextureName name;
        std::vector<uint32_t> rgba;
        bool decoded = false;
        if (it != names.end())
            name = it->second;
        else
        {
            if (!textures->name(tex0, texa, name, &rgba, 0)) return {};
            if (names.size() > 4096) names.clear();
            names.emplace(key, name);
            decoded = true;
        }
        const uint32_t w = 1u << ((tex0 >> 26) & 0xFu), h = 1u << ((tex0 >> 30) & 0xFu);
        bool pending = false;
        // An HD replacement when one is there (the same lookup paraLLEl-GS's textures use).
        if (ImageHandle hd = textures->lookup(device, tex0, texa, 0, 0, 0, w, h, pending)) return hd;
        auto found = images.find(name);
        if (found != images.end()) return found->second;
        if (!decoded && !textures->name(tex0, texa, name, &rgba, 0)) return {};
        if (rgba.size() != size_t(w) * h) return {};
        ImageCreateInfo info = ImageCreateInfo::immutable_2d_image(w, h, VK_FORMAT_R8G8B8A8_UNORM);
        ImageInitialData init{rgba.data(), 0, 0};
        ImageHandle image = device.create_image(info, &init);
        if (images.size() > 1024) images.clear();
        images.emplace(name, image);
        return image;
    }

    void ensureTargets(uint32_t w, uint32_t h, VkDeviceSize scratchBytes)
    {
        if (!scratch || scratch->get_create_info().size < scratchBytes)
        {
            BufferCreateInfo info{};
            info.size = std::max<VkDeviceSize>(scratchBytes, 4u << 20);
            info.domain = BufferDomain::Device;
            info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            scratch = device.create_buffer(info);
        }
        if (!color || imageWidth < w || imageHeight < h)
        {
            imageWidth = std::max(imageWidth, w);
            imageHeight = std::max(imageHeight, h);
            ImageCreateInfo info{};
            info.width = imageWidth;
            info.height = imageHeight;
            info.format = VK_FORMAT_R8G8B8A8_UNORM;
            info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
            info.layout = ImageLayout::General;
            color = device.create_image(info);
            info.format = VK_FORMAT_D32_SFLOAT;
            info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            depth = device.create_image(info);
        }
    }
};

NativeRenderer::NativeRenderer(Vulkan::Device &device) : m_impl(std::make_unique<Impl>(device)) {}
NativeRenderer::~NativeRenderer() = default;

bool NativeRenderer::usePs2Positions()
{
    static const bool on = [] {
        const char *v = std::getenv("PS2X_NATIVE_POSITIONS");
        return v && std::strcmp(v, "ps2") == 0;
    }();
    return on;
}

void NativeRenderer::samplePosition(uint32_t s, uint32_t xLog2, uint32_t yLog2, float &x, float &y)
{
    // ubershader get_tile_info: the sample index is the low bits of the lane, which place it in the high-res grid
    // (dimension 2^yLog2 per pixel): dense y = b0 + 2 b2, x = b1 + 2 b3; checkerboard (yLog2 - xLog2 == 1) doubles
    // x and adds y & 1; the sparse 4-pattern (== 2) puts sample s in row s with x from 0x78.
    const uint32_t dim = 1u << yLog2;
    uint32_t sx = 0, sy = 0;
    const uint32_t sparse = yLog2 - xLog2;
    if (sparse == 2u)
    {
        sy = s & 7u;
        sx = (s >> 3) << 2;
        sx += (0x78u >> ((sy & 3u) * 2u)) & 3u;
    }
    else
    {
        sy = (s & 1u) + ((s >> 2) & 1u) * 2u;
        sx = ((s >> 1) & 1u) + ((s >> 3) & 1u) * 2u;
        if (sparse == 1u)
            sx = (sx << 1) + (sy & 1u);
    }
    x = float(sx) / float(dim);
    y = float(sy) / float(dim);
}

// An orthographic view from the game's light over last frame's characters: rows map view space to the shadow
// map's x, y (-1..1) and depth (0..1 over the casters, nearest to the light first).
void NativeRenderer::buildShadowFrame(const GSContext &c, const native::Batch &mesh, bool shadows, bool ao, bool gi)
{
    // the frame: its rectangle and camera, for the ground passes (bounce light, ambient occlusion, shadows)
    if (!(mesh.camera.fx != 0.0f) || !(mesh.camera.zb != 0.0f) || !(shadows || ao || gi)) return;
    m_shadow.gi = gi;
    m_shadow.frame[0] = c.scissor.x0; m_shadow.frame[1] = c.scissor.y0;
    m_shadow.frame[2] = std::min<int32_t>(c.scissor.x1, int32_t(c.frame.fbw) * 64 - 1);
    m_shadow.frame[3] = c.scissor.y1;
    m_shadow.ofx = c.xyoffset.ofx / 16.0f;
    m_shadow.ofy = c.xyoffset.ofy / 16.0f;
    const float cam[6] = {mesh.camera.fx, mesh.camera.fy, mesh.camera.cx, mesh.camera.cy, mesh.camera.za, mesh.camera.zb};
    std::memcpy(m_shadow.camera, cam, sizeof(cam));
    m_shadow.ao = ao;
    m_shadow.groundPending = true;
    if (!shadows) return;
    float L[3] = {mesh.light[0], mesh.light[1], mesh.light[2]};
    const float ll = std::sqrt(L[0] * L[0] + L[1] * L[1] + L[2] * L[2]);
    if (!(ll > 1e-6f)) return;
    const float d[3] = {-L[0] / ll, -L[1] / ll, -L[2] / ll};   // the way the light travels
    const float a[3] = {std::fabs(d[1]) < 0.9f ? 0.0f : 1.0f, std::fabs(d[1]) < 0.9f ? 1.0f : 0.0f, 0.0f};
    float u[3] = {a[1] * d[2] - a[2] * d[1], a[2] * d[0] - a[0] * d[2], a[0] * d[1] - a[1] * d[0]};
    const float ul = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    for (float &x : u) x /= ul;
    const float v[3] = {d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]};
    // Phase 3: the casters near the characters (up to half as far again as the farthest of them) make the map, so
    // its resolution stays on what is around the soldiers; farther buildings and trees cast no shadow.
    const float reach = std::max(m_shadowCharactersFar * 1.5f, 1.0f);
    m_shadowDraw.clear();
    for (size_t i = 0; i + 12 <= m_shadowCasters.size(); i += 12)
    {
        const float *t = &m_shadowCasters[i];
        bool inReach = true;
        for (int k = 0; k < 3; ++k) inReach = inReach && t[4 * k + 2] > 1e-3f && t[4 * k + 2] <= reach;
        if (inReach) m_shadowDraw.insert(m_shadowDraw.end(), t, t + 12);
    }
    if (m_shadowDraw.empty()) return;
    float lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (size_t i = 0; i + 4 <= m_shadowDraw.size(); i += 4)
    {
        const float *p = &m_shadowDraw[i];
        const float q[3] = {u[0] * p[0] + u[1] * p[1] + u[2] * p[2], v[0] * p[0] + v[1] * p[1] + v[2] * p[2],
                            d[0] * p[0] + d[1] * p[1] + d[2] * p[2]};
        for (int k = 0; k < 3; ++k) { lo[k] = std::min(lo[k], q[k]); hi[k] = std::max(hi[k], q[k]); }
    }
    const float hu = std::max((hi[0] - lo[0]) * 0.51f, 1e-3f), hv = std::max((hi[1] - lo[1]) * 0.51f, 1e-3f);
    const float cu = (hi[0] + lo[0]) * 0.5f, cv = (hi[1] + lo[1]) * 0.5f;
    const float range = std::max(hi[2] - lo[2], 1e-3f) * 1.02f, d0 = lo[2] - range * 0.01f;
    const float rows[12] = {u[0] / hu, u[1] / hu, u[2] / hu, -cu / hu, v[0] / hv, v[1] / hv, v[2] / hv, -cv / hv,
                            d[0] / range, d[1] / range, d[2] / range, -d0 / range};
    std::memcpy(m_shadow.rows, rows, sizeof(rows));
    m_shadow.range = range;
    m_shadow.valid = true;
}

bool NativeRenderer::add(const GSNativeDraw &draw, GSTextureReplacer *textures)
{
    const auto refuse = [&](int line) {
        ++m_stats.refused;
        ++native::counters().refused;   // DW5XL-DEBUG issue 101: which check refused (source line)
        native::counters().refuseLine = uint32_t(line);
        return false;
    };
    if (!draw.mesh || draw.triangles.empty()) return refuse(__LINE__);
    const GSDrawState &s = draw.triangles.front().state;
    const GSContext &c = s.context;
    const auto sameContext = [](const GSContext &a, const GSContext &b) {   // field by field: padding may differ
        return a.frame.fbp == b.frame.fbp && a.frame.fbw == b.frame.fbw && a.frame.psm == b.frame.psm &&
               a.frame.fbmsk == b.frame.fbmsk && a.zbuf.zbp == b.zbuf.zbp && a.zbuf.psm == b.zbuf.psm &&
               a.zbuf.zmask == b.zbuf.zmask && a.scissor.x0 == b.scissor.x0 && a.scissor.x1 == b.scissor.x1 &&
               a.scissor.y0 == b.scissor.y0 && a.scissor.y1 == b.scissor.y1 && a.xyoffset.ofx == b.xyoffset.ofx &&
               a.xyoffset.ofy == b.xyoffset.ofy && tex0Bits(a.tex0) == tex0Bits(b.tex0) && a.tex1 == b.tex1 &&
               a.clamp == b.clamp && a.alpha == b.alpha && a.test == b.test && a.fba == b.fba;
    };
    for (const GSPrimitiveBatch &t : draw.triangles)   // one state for the whole batch
        if (!sameContext(t.state.context, c) || t.state.prim.tme != s.prim.tme ||
            t.state.prim.abe != s.prim.abe || t.state.prim.fge != s.prim.fge || t.state.prim.iip != s.prim.iip)
            return refuse(__LINE__);
    const uint32_t fpsm = c.frame.psm, zpsm = uint32_t(c.zbuf.psm & 15u) | 0x30u;
    if ((fpsm != kCT32 && fpsm != kCT24) || c.frame.fbmsk != 0 || !c.frame.fbw) return refuse(__LINE__);
    if (s.prim.aa1 || s.pabe || !s.colclamp || s.dthe) return refuse(__LINE__);
    const uint64_t test = c.test;
    const bool ate = test & 1u;
    const uint32_t atst = (test >> 1) & 7u, aref = (test >> 4) & 0xFFu, afail = (test >> 12) & 3u;
    const bool date = (test >> 14) & 1u, zte = (test >> 16) & 1u;
    const uint32_t ztst = (test >> 17) & 3u;
    if (date || (ate && atst != 1u && afail != 0u)) return refuse(__LINE__);
    const bool zUsed = zte && ztst != 1u;
    const bool zWrite = !c.zbuf.zmask;
    if ((zUsed || zWrite) && zpsm != kZ32 && zpsm != kZ24 && zpsm != kZ16 && zpsm != kZ16S) return refuse(__LINE__);
    if (zte && ztst == 0u) return true; // never passes: nothing to draw

    // Phase 2 shadows: a new frame (field) makes the last frame's characters this frame's shadow casters.
    const bool character = draw.mesh->kind == native::Kind::Character;
    if (draw.mesh->field != m_field)
    {
        m_field = draw.mesh->field;
        m_shadowCasters.swap(m_casters);
        m_casters.clear();
        m_shadowCharactersFar = m_charactersFar;
        m_charactersFar = 0;
        m_shadow = {};
        m_frameBuilt = false;
    }
    // The ground passes run before the frame's first character group, over what was drawn until then (phase 3:
    // the natively drawn terrain and buildings included); the characters' camera and light set them up.
    if (character && !m_frameBuilt)
    {
        m_frameBuilt = true;
        buildShadowFrame(draw.triangles.front().state.context, *draw.mesh,
                         native::Scene::shadows() && !m_shadowCasters.empty(), native::Scene::ambientOcclusion(),
                         native::Scene::globalIllumination());
        std::memcpy(m_light, draw.mesh->light, sizeof(m_light));
    }

    Draw d;
    d.blend = s.prim.abe ? blendSetup(c.alpha) : BlendSetup{true};
    if (!d.blend.ok) return refuse(__LINE__);
    d.alphaPass = s.prim.abe && fpsm == kCT32;
    d.depthTest = zUsed;
    d.depthWrite = zWrite;
    d.depthCompare = !zUsed ? VK_COMPARE_OP_ALWAYS : ztst == 2u ? VK_COMPARE_OP_GREATER_OR_EQUAL : VK_COMPARE_OP_GREATER;
    d.scissor[0] = c.scissor.x0; d.scissor[1] = c.scissor.y0;
    d.scissor[2] = std::min<int32_t>(c.scissor.x1, int32_t(c.frame.fbw) * 64 - 1);
    d.scissor[3] = c.scissor.y1;

    // Texture
    uint32_t flags = 0;
    if (s.prim.tme)
    {
        const uint32_t wms = c.clamp & 3u, wmt = (c.clamp >> 2) & 3u;
        if (wms > 1u || wmt > 1u) return refuse(__LINE__);   // region clamp/repeat: not yet
        d.texture = m_impl->texture(textures, tex0Bits(c.tex0), texaBits(s.texa));
        if (!d.texture) return refuse(__LINE__);
        const uint32_t mmag = (c.tex1 >> 5) & 1u, mmin = (c.tex1 >> 6) & 7u;
        d.linear = mmag != 0u || mmin == 1u || (mmin & 4u) != 0u;
        flags |= 1u | (uint32_t(c.tex0.tfx & 3u) << 1) | (uint32_t(c.tex0.tcc & 1u) << 3);
        if (s.prim.fst) flags |= 1u << 5;
        if (wms == 1u) flags |= 1u << 11;
        if (wmt == 1u) flags |= 1u << 12;
        d.push.texelScale[0] = 1.0f / float(1u << std::min<uint32_t>(c.tex0.tw, 10u)) / 16.0f;
        d.push.texelScale[1] = 1.0f / float(1u << std::min<uint32_t>(c.tex0.th, 10u)) / 16.0f;
    }
    if (s.prim.fge) flags |= 1u << 4;
    if (ate) flags |= (1u << 6) | (atst << 7);
    if (c.fba & 1u) flags |= 1u << 10;
    // Phase 2: per-pixel lighting with the program's own light (Gouraud draws only: flat ones keep one colour).
    // Phase 3: the world programs light the vertex's own colour (flag 18: that colour comes in place of the output).
    // Props (trees, fences) are not lit by their program: they keep their output colours.
    const bool lightable = draw.mesh->kind != native::Kind::Prop;
    const bool worldLight = native::Scene::perPixelLighting() && s.prim.iip && !character && lightable;
    if (native::Scene::perPixelLighting() && s.prim.iip && lightable)
    {
        const native::Batch &b = *draw.mesh;
        flags |= 1u << 16;
        if (worldLight) flags |= 1u << 18;
        for (int k = 0; k < 3; ++k)
        {
            d.push.light[k] = b.light[k];
            d.push.lightColor[k] = b.lightColor[k];
            d.push.ambient[k] = b.ambient[k];
            d.push.maxColor[k] = b.maxColor[k];
        }
    }
    const uint32_t csel = (c.alpha >> 4) & 3u;
    flags |= csel << 13;
    d.push.flags = flags;
    d.push.alphaRef = aref;
    d.push.fix = float((c.alpha >> 32) & 0xFFu) / 128.0f;
    d.push.fogColor = uint32_t(s.fogR) | (uint32_t(s.fogG) << 8) | (uint32_t(s.fogB) << 16);

    // Vertices: positions from the 3D mesh (the projection the program uses), everything else from its output.
    const native::Batch &mesh = *draw.mesh;
    const float ofx = c.xyoffset.ofx / 16.0f, ofy = c.xyoffset.ofy / 16.0f;
    const double zmax = zpsm == kZ24 ? 16777215.0 : (zpsm == kZ16 || zpsm == kZ16S) ? 65535.0 : 4294967295.0;
    const bool ps2 = usePs2Positions();
    d.vertices.reserve(draw.triangles.size() * 3u);
    int32_t lo[2] = {INT32_MAX, INT32_MAX}, hi[2] = {INT32_MIN, INT32_MIN};
    for (size_t t = 0; t < draw.triangles.size(); ++t)
    {
        const GSPrimitiveBatch &tri = draw.triangles[t];
        const GSVertex &flat = tri.vertices[2];
        for (int k = 0; k < 3; ++k)
        {
            const GSVertex &pv = tri.vertices[size_t(k)];
            const uint16_t mi = draw.meshIndex[t][size_t(k)];
            if (mi >= mesh.vertices.size()) return refuse(__LINE__);
            const native::Vertex &mv = mesh.vertices[mi];
            Vertex v{};
            double x, y, z;
            if (ps2)
            {
                x = pv.x - ofx;
                y = pv.y - ofy;
                z = pv.z;
            }
            else
            {
                if (!(mv.pos[2] > 1e-3f)) return refuse(__LINE__);
                x = double(mesh.camera.fx) * mv.pos[0] / mv.pos[2] + mesh.camera.cx - ofx;
                y = double(mesh.camera.fy) * mv.pos[1] / mv.pos[2] + mesh.camera.cy - ofy;
                z = double(mesh.camera.za) + double(mesh.camera.zb) / mv.pos[2];
            }
            z = std::clamp(z, 0.0, zmax);
            v.pos[0] = float(x);
            v.pos[1] = float(y);
            v.pos[2] = float(z / 4294967296.0);
            const GSVertex &col = s.prim.iip ? pv : flat;
            v.color[0] = col.r; v.color[1] = col.g; v.color[2] = col.b; v.color[3] = col.a;
            if (worldLight)
                for (int c = 0; c < 3; ++c) v.color[c] = uint8_t(std::lround(std::clamp(mv.color[c], 0.0f, 255.0f)));
            if (s.prim.fst) { v.stqf[0] = pv.u; v.stqf[1] = pv.v; v.stqf[2] = 1.0f; }
            else { v.stqf[0] = pv.s; v.stqf[1] = pv.t; v.stqf[2] = pv.q; }
            v.stqf[3] = pv.fog / 255.0f;
            std::memcpy(v.normal, mv.normal, sizeof(mv.normal));
            v.view[0] = mv.pos[0]; v.view[1] = mv.pos[1]; v.view[2] = mv.pos[2]; v.view[3] = 1.0f;
            lo[0] = std::min(lo[0], int32_t(std::floor(x))); lo[1] = std::min(lo[1], int32_t(std::floor(y)));
            hi[0] = std::max(hi[0], int32_t(std::ceil(x))); hi[1] = std::max(hi[1], int32_t(std::ceil(y)));
            d.vertices.push_back(v);
        }
    }
    const int32_t rect[4] = {std::max(lo[0], d.scissor[0]), std::max(lo[1], d.scissor[1]),
                             std::min(hi[0], d.scissor[2]), std::min(hi[1], d.scissor[3])};
    if (rect[0] > rect[2] || rect[1] > rect[3]) return true;   // off screen: nothing to draw

    const Target target{c.frame.fbp, c.frame.fbw, fpsm, (zUsed || zWrite) ? c.zbuf.zbp : ~0u, zpsm};
    if (!m_draws.empty() && !(target == m_target)) return refuse(__LINE__);   // the caller flushes and asks again
    if (m_draws.empty())
    {
        m_target = target;
        std::memcpy(m_rect, rect, sizeof(m_rect));
    }
    else
    {
        m_rect[0] = std::min(m_rect[0], rect[0]); m_rect[1] = std::min(m_rect[1], rect[1]);
        m_rect[2] = std::max(m_rect[2], rect[2]); m_rect[3] = std::max(m_rect[3], rect[3]);
    }
    m_stats.triangles += draw.triangles.size();
    ++m_stats.draws;
    // Shadows: characters, buildings, trees and fences cast them (the terrain only receives: the ground pass). Characters
    // receive them while drawn; the world drawn before the first character group gets them from the ground pass,
    // the world drawn after it (flag 19) as the ground does.
    if (native::Scene::shadows())
    {
        if (draw.mesh->kind != native::Kind::Terrain)
            for (const Vertex &v : d.vertices) m_casters.insert(m_casters.end(), v.view, v.view + 4);
        if (character)
            for (const Vertex &v : d.vertices) m_charactersFar = std::max(m_charactersFar, v.view[2]);
        if (m_shadow.valid && (character || m_frameBuilt)) d.push.flags |= (1u << 17) | (character ? 0u : 1u << 19);
    }
    m_draws.push_back(std::move(d));
    return true;
}

void NativeRenderer::flush(ParallelGS::GSInterface &gs)
{
    if (m_draws.empty()) return;
    ++m_stats.groups;
    const Target t = m_target;
    // the frame's first group with shadows: the whole frame (the ground gets its shadows first)
    const bool ground = m_shadow.groundPending && t.zbp != ~0u && m_shadow.frame[0] <= m_shadow.frame[2] &&
                        m_shadow.frame[1] <= m_shadow.frame[3];
    m_shadow.groundPending = false;
    if (ground)
    {
        m_rect[0] = std::min(m_rect[0], m_shadow.frame[0]); m_rect[1] = std::min(m_rect[1], m_shadow.frame[1]);
        m_rect[2] = std::max(m_rect[2], m_shadow.frame[2]); m_rect[3] = std::max(m_rect[3], m_shadow.frame[3]);
    }
    const uint32_t x0 = uint32_t(m_rect[0]), y0 = uint32_t(m_rect[1]);
    const uint32_t w = uint32_t(m_rect[2] - m_rect[0] + 1), h = uint32_t(m_rect[3] - m_rect[1] + 1);
    Impl &impl = *m_impl;
    gs.native_draw(t.fbp, t.fbw, t.fpsm, t.zbp, t.zpsm, x0, y0, uint32_t(m_rect[2]), uint32_t(m_rect[3]),
                   [&](const ParallelGS::GSInterface::NativePass &pass) {
        CommandBuffer &cmd = *pass.cmd;
        const uint32_t samples = 1u << (pass.sampling_rate_x_log2 + pass.sampling_rate_y_log2);
        const uint32_t tall = h * samples;
        if (tall > kMaxTall) return;   // (a frame buffer this tall never happens in DW5)
        const VkDeviceSize planeBytes = VkDeviceSize(w) * tall * 4u;
        impl.ensureTargets(w, tall, planeBytes * 2u);

        VramPush vp{};
        vp.base[0] = int32_t(x0); vp.base[1] = int32_t(y0);
        vp.size[0] = w; vp.size[1] = h;
        vp.fbp = t.fbp; vp.fbw = t.fbw; vp.fpsm = t.fpsm; vp.zbp = t.zbp; vp.zpsm = t.zpsm;
        vp.numSamples = samples;
        vp.vramWords = pass.vram_size / 4u;
        const auto fullBarrier = [&] {
            cmd.barrier(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        };

        // paraLLEl-GS leaves its own pipeline state (subgroup size control, specialization constants) set
        const auto computeState = [&](Program *program) {
            cmd.set_program(program);
            cmd.enable_subgroup_size_control(false);
            cmd.set_subgroup_size_log2(false, 0, 0);
            cmd.set_specialization_constant_mask(0);
        };
        ShadowBlock block{};
        std::memcpy(block.rows, m_shadow.rows, sizeof(block.rows));
        block.params[0] = 0.6f;                         // the ground keeps 60 % of its light in a shadow
        // depth biases (fractions of the casters' depth range): the phase 2 values, at most 2 and 6 view-space
        // units once buildings make the range large (phase 3)
        block.params[1] = std::min(0.004f, 2.0f / m_shadow.range);
        block.params[2] = 1.0f / float(kShadowSize);
        block.params[3] = std::min(0.015f, 6.0f / m_shadow.range);
        const auto bindShadow = [&] {
            cmd.set_texture(0, 1, (m_shadow.valid ? impl.shadowMap : impl.blank)->get_view(), StockSampler::NearestClamp);
            std::memcpy(cmd.allocate_constant_data(0, 2, sizeof(block)), &block, sizeof(block));
        };
        ApplyPush ap{};
        ap.base[0] = int32_t(x0); ap.base[1] = int32_t(y0);
        ap.size[0] = w; ap.size[1] = h;
        ap.fbp = t.fbp; ap.fbw = t.fbw; ap.fpsm = t.fpsm; ap.zbp = t.zbp; ap.zpsm = t.zpsm;
        ap.numSamples = samples;
        ap.vramWords = pass.vram_size / 4u;
        ap.xLog2 = pass.sampling_rate_x_log2; ap.yLog2 = pass.sampling_rate_y_log2;
        ap.ofx = m_shadow.ofx; ap.ofy = m_shadow.ofy;
        ap.fx = m_shadow.camera[0]; ap.fy = m_shadow.camera[1]; ap.cx = m_shadow.camera[2]; ap.cy = m_shadow.camera[3];
        ap.za = m_shadow.camera[4]; ap.zb = m_shadow.camera[5];
        // ambient occlusion: a radius of about a sixth of a soldier's height, at most 60 % darker
        ap.aoRadius = 30.0f;
        ap.aoStrength = 0.6f;
        // one bounce of light from what is up to about half a soldier's height away
        ap.giRadius = 80.0f;
        ap.giStrength = 0.6f;
        if (ground && m_shadow.gi && VkDeviceSize(w) * h * 4u <= impl.scratch->get_create_info().size)
        {
            // 0. bounce light: gathered into the scratch buffer first (colours stay as they are meanwhile), then added
            computeState(impl.gi);
            cmd.set_storage_buffer(0, 0, *pass.vram);
            cmd.set_storage_buffer(0, 1, *impl.scratch);
            ap.giStep = 0;
            cmd.push_constants(&ap, 0, sizeof(ap));
            cmd.dispatch((w + 7u) / 8u, (h + 7u) / 8u, 1u);
            fullBarrier();
            ap.giStep = 1;
            cmd.push_constants(&ap, 0, sizeof(ap));
            cmd.dispatch((w + 7u) / 8u, (h + 7u) / 8u, 1u);
            fullBarrier();
            ++m_stats.giFrames;
        }
        if (ground && m_shadow.ao)
        {
            // 0. ambient occlusion of the ground, from its Z (before the shadows: they darken it further)
            computeState(impl.ao);
            cmd.set_storage_buffer(0, 0, *pass.vram);
            cmd.push_constants(&ap, 0, sizeof(ap));
            cmd.dispatch((w + 7u) / 8u, (h + 7u) / 8u, 1u);
            fullBarrier();
            ++m_stats.aoFrames;
        }
        if (ground && m_shadow.valid)
        {
            // 0a. the shadow map: last frame's casters near the characters seen from the light
            const VkDeviceSize bytes = m_shadowDraw.size() * sizeof(float);
            BufferCreateInfo binfo{};
            binfo.size = bytes;
            binfo.domain = BufferDomain::Host;
            binfo.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
            BufferHandle casters = impl.device.create_buffer(binfo, m_shadowDraw.data());
            RenderPassInfo srp;
            srp.num_color_attachments = 0;
            srp.depth_stencil = &impl.shadowMap->get_view();
            srp.op_flags = RENDER_PASS_OP_CLEAR_DEPTH_STENCIL_BIT | RENDER_PASS_OP_STORE_DEPTH_STENCIL_BIT;
            srp.clear_depth_stencil = {1.0f, 0};
            srp.render_area = {{0, 0}, {kShadowSize, kShadowSize}};
            cmd.begin_render_pass(srp);
            cmd.set_opaque_state();
            cmd.set_specialization_constant_mask(0);
            cmd.set_program(impl.shadowDraw);
            cmd.set_cull_mode(VK_CULL_MODE_NONE);
            cmd.set_depth_test(true, true);
            cmd.set_depth_compare(VK_COMPARE_OP_LESS_OR_EQUAL);
            cmd.set_primitive_topology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
            cmd.set_vertex_binding(0, *casters, 0, 16);
            cmd.set_vertex_attrib(0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0);
            cmd.push_constants(m_shadow.rows, 0, sizeof(m_shadow.rows));
            cmd.draw(uint32_t(m_shadowDraw.size() / 4u));
            cmd.end_render_pass();
            fullBarrier();
            // 0b. the ground: every pixel drawn so far, through its Z, against the shadow map
            computeState(impl.shadowApply);
            cmd.set_storage_buffer(0, 0, *pass.vram);
            bindShadow();
            cmd.push_constants(&ap, 0, sizeof(ap));
            cmd.dispatch((w + 7u) / 8u, (h + 7u) / 8u, 1u);
            fullBarrier();
            ++m_stats.shadowFrames;
        }

        // 1. VRAM -> scratch (colour words, then depth floats; samples stacked) -> images
        computeState(impl.load);
        cmd.set_storage_buffer(0, 0, *pass.vram);
        cmd.set_storage_buffer(0, 1, *impl.scratch);
        cmd.push_constants(&vp, 0, sizeof(vp));
        cmd.dispatch((w + 7u) / 8u, (h + 7u) / 8u, 1u);
        fullBarrier();
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {w, tall, 1};
        cmd.copy_buffer_to_image(*impl.color, *impl.scratch, 1, &copy);
        copy.bufferOffset = planeBytes;
        copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        cmd.copy_buffer_to_image(*impl.depth, *impl.scratch, 1, &copy);
        fullBarrier();

        // 2. the draws, once per sample (one viewport per stacked sample)
        RenderPassInfo rp;
        rp.num_color_attachments = 1;
        rp.color_attachments[0] = &impl.color->get_view();
        rp.depth_stencil = &impl.depth->get_view();
        rp.load_attachments = 1u;
        rp.store_attachments = 1u;
        rp.op_flags = RENDER_PASS_OP_LOAD_DEPTH_STENCIL_BIT | RENDER_PASS_OP_STORE_DEPTH_STENCIL_BIT;
        rp.render_area = {{0, 0}, {w, tall}};
        cmd.begin_render_pass(rp);
        cmd.set_opaque_state();
        cmd.set_specialization_constant_mask(0);
        cmd.set_program(impl.draw);
        cmd.set_primitive_topology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
        cmd.set_vertex_attrib(0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Vertex, pos));
        cmd.set_vertex_attrib(1, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(Vertex, color));
        cmd.set_vertex_attrib(2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Vertex, stqf));
        cmd.set_vertex_attrib(3, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Vertex, normal));
        cmd.set_vertex_attrib(4, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Vertex, view));
        cmd.set_cull_mode(VK_CULL_MODE_NONE);
        for (const Draw &d : m_draws)
        {
            const VkDeviceSize bytes = d.vertices.size() * sizeof(Vertex);
            std::memcpy(cmd.allocate_vertex_data(0, bytes, sizeof(Vertex)), d.vertices.data(), bytes);
            bindShadow();
            cmd.set_texture(0, 0, (d.texture ? d.texture : impl.blank)->get_view(),
                            d.linear ? StockSampler::LinearWrap : StockSampler::NearestWrap);
            const int32_t sx0 = std::max(d.scissor[0], m_rect[0]) - m_rect[0], sy0 = std::max(d.scissor[1], m_rect[1]) - m_rect[1];
            const int32_t sx1 = std::min(d.scissor[2], m_rect[2]) - m_rect[0], sy1 = std::min(d.scissor[3], m_rect[3]) - m_rect[1];
            if (sx0 > sx1 || sy0 > sy1) continue;
            for (uint32_t s = 0; s < samples; ++s)
            {
                float ox, oy;
                samplePosition(s, pass.sampling_rate_x_log2, pass.sampling_rate_y_log2, ox, oy);
                DrawPush push = d.push;
                push.offset[0] = 0.5f - ox - float(m_rect[0]);
                push.offset[1] = 0.5f - oy - float(m_rect[1]);
                push.scale[0] = 2.0f / float(w);
                push.scale[1] = 2.0f / float(h);
                cmd.set_viewport({0.0f, float(s * h), float(w), float(h), 0.0f, 1.0f});
                cmd.set_scissor({{sx0, int32_t(s * h) + sy0}, {uint32_t(sx1 - sx0 + 1), uint32_t(sy1 - sy0 + 1)}});
                for (uint32_t passIndex = 1; passIndex <= (d.alphaPass ? 2u : 1u); ++passIndex)
                {
                    const bool second = passIndex == 2u;
                    push.pass = (d.blend.blend && !second) ? 1u : 0u;
                    cmd.push_constants(&push, 0, sizeof(push));
                    cmd.set_depth_test(d.depthTest || d.depthWrite, d.depthWrite && !second);
                    cmd.set_depth_compare(second && d.depthWrite ? VK_COMPARE_OP_GREATER_OR_EQUAL : d.depthCompare);
                    if (second)
                    {
                        cmd.set_blend_enable(false);
                        cmd.set_color_write_mask(VK_COLOR_COMPONENT_A_BIT);
                    }
                    else
                    {
                        cmd.set_blend_enable(d.blend.blend);
                        if (d.blend.blend)
                        {
                            cmd.set_blend_factors(d.blend.src, VK_BLEND_FACTOR_ZERO, d.blend.dst, VK_BLEND_FACTOR_ONE);
                            cmd.set_blend_op(d.blend.op, VK_BLEND_OP_ADD);
                        }
                        uint32_t mask = d.blend.writeColor ? (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT) : 0u;
                        if (!d.blend.blend && t.fpsm == kCT32) mask |= VK_COLOR_COMPONENT_A_BIT;   // unblended: alpha with colour
                        cmd.set_color_write_mask(mask);
                    }
                    cmd.draw(uint32_t(d.vertices.size()));
                }
            }
        }
        cmd.end_render_pass();
        fullBarrier();

        // 3. images -> scratch -> VRAM
        copy.bufferOffset = 0;
        copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        cmd.copy_image_to_buffer(*impl.scratch, *impl.color, 1, &copy);
        copy.bufferOffset = planeBytes;
        copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        cmd.copy_image_to_buffer(*impl.scratch, *impl.depth, 1, &copy);
        fullBarrier();
        vp.writeColor = 1u;
        vp.writeZ = t.zbp != ~0u ? 1u : 0u;
        computeState(impl.store);
        cmd.set_storage_buffer(0, 0, *pass.vram);
        cmd.set_storage_buffer(0, 1, *impl.scratch);
        cmd.push_constants(&vp, 0, sizeof(vp));
        cmd.dispatch((w + 7u) / 8u, (h + 7u) / 8u, 1u);
    });
    m_draws.clear();
}
} // namespace ps2x::gs
