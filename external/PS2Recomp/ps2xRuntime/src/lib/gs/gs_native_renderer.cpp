// SPDX-License-Identifier: GPL-3.0-only
// DW5XL fork, issue 101: see gs_native_renderer.h.
#include "ps2_runtime.h"   // issue 121: the game folder (sky_stages.txt); before Windows headers
#include "gs_replacement_memo.h"
#include "gs_pipeline_gate.h"   // issue 132
#include "gs_native_renderer.h"
#include "gs_scene_phase.h"
#include "runtime/wait_times.h"
#include "gs_native_taa.h"
#include "gs_native_denoise.h"
#include "gs_native_bloom.h"   // issue 111
#include "gs_texture_replace.h"
#include "gs_ui_layer.h"
#include "native_rt_scene.h"   // issue 127
#include "runtime/native/native_scene.h"

#include "gs_interface.hpp"
#include "device.hpp"
#include "command_buffer.hpp"

#include <algorithm>
#include <chrono>
#include <memory>
#include <thread>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <map>
#include <vector>
#include <sstream>
#include <fstream>
#include <filesystem>
#include <future>

namespace
{
#include "../native/native_shaders.inc"
#include "../native/native_rt_shaders.inc"   // issue 116: the ray-traced passes (Vulkan 1.2)
#include "../native/native_ground_shaders.inc"    // issue 138: the fine near ground
#include "../native/native_objects_shaders.inc"   // issue 136 M2: the stage objects' placement pass
// Issue 101 M3: SMAA's precomputed tables (Jimenez et al., MIT; Granite/tools/smaa)
#include "smaa/AreaTex.h"
#include "smaa/SearchTex.h"

using namespace Vulkan;

constexpr uint32_t kCT32 = 0x00, kCT24 = 0x01;
constexpr uint32_t kZ32 = 0x30, kZ24 = 0x31, kZ16 = 0x32, kZ16S = 0x3A;
constexpr uint32_t kMaxSide = 16384; // the high-resolution image's largest side (Vulkan's usual image limit)

// The draw shaders' push constants (native_draw.vert/.frag Registers).
struct DrawPush
{
    float offset[2];
    float scale[2];
    uint32_t pass;        // bit 0 blending pass, bit 1 the part that fails the alpha test
    uint32_t vramWords;
    uint32_t reflect;     // issue 116: bit 31 record shiny pixels for the traced reflections, bits 0-23 the frame
    uint32_t reflectWidth;
    float sunGain;        // issue 145 (SUNLIGHT): the sun part's gain (1 GAME)
    uint32_t sun;         // bit 31 record each lit pixel's sun share for the traced shadows, bits 0-22 the frame
    uint32_t sunBase;     // where those records start in the records buffer (uvec4s)
    uint32_t picFlags;    // issue 148: bit 0 the pictures hold linear light, bit 1 LIGHTING HDR
    float hdrSun[4];      // issue 148 (LIGHTING HDR): the sun part's and the shade part's colour scales
    float hdrSky[4];
};
// Issue 148: LIGHTING HDR's scales (linear light): the sun warm and strong, the shade lit by a bluish sky
// (DW5XL-DEBUG PS2X_HDR_SUN / PS2X_HDR_SKY multiply them, PS2X_HDR_EXPOSURE the tonemap's exposure)
void hdrScales(DrawPush &push)
{
    static const float sun = [] { const char *e = std::getenv("PS2X_HDR_SUN"); return e ? float(std::atof(e)) : 2.4f; }();
    static const float sky = [] { const char *e = std::getenv("PS2X_HDR_SKY"); return e ? float(std::atof(e)) : 0.8f; }();
    const bool hdr = ps2x::native::Scene::hdrLighting();
    if (hdr) push.picFlags |= 2u;
    const float sunTint[3] = {1.0f, 0.96f, 0.88f}, skyTint[3] = {0.80f, 0.93f, 1.18f};
    for (int k = 0; k < 3; ++k)
    {
        push.hdrSun[k] = sun * sunTint[k];
        push.hdrSky[k] = sky * skyTint[k];
    }
}
static_assert(sizeof(DrawPush) == 80, "DrawPush must match native_draw.vert/.frag");

// The load/store shaders' push constants (native_common.h Registers).
struct VramPush
{
    int32_t base[2];
    uint32_t size[2];
    uint32_t fbp, fbw, fpsm, zbp, zpsm, numSamples, vramWords, writeColor, writeZ;
    uint32_t xLog2, yLog2;          // issue 101 M1: paraLLEl-GS's sample grid
    float kx, ky;                   // high-resolution pixels per PS2 pixel
    uint32_t hiresW, hiresH;        // the high-resolution image
    float zA, zB;                   // issue 142 (one depth): the picture's depth is (Z - zA) / zB; zB 0: Z / 2^32
};
static_assert(sizeof(VramPush) == 84, "VramPush must match native_common.h");

// Issue 103 step 3: the texture cache's decode pass (native_texdecode.comp Registers).
struct DecodePush
{
    uint32_t tbp, tbw, psm, cbp, cpsm, texa, width, height, vramWords;
};
static_assert(sizeof(DecodePush) == 36, "DecodePush must match native_texdecode.comp");
// DW5XL-DEBUG issue 118: PS2X_SHINE_ID_VIEW=1 paints shine-mapped draws with their map's number (tests)
bool shineIdView()
{
    static const bool on = [] { const char *v = std::getenv("PS2X_SHINE_ID_VIEW"); return v && *v == '1'; }();
    return on;
}
ResourceLayout decodeLayout()
{
    ResourceLayout l{};
    l.sets[0].storage_buffer_mask = 1u;   // VRAM
    l.sets[0].storage_image_mask = 2u;    // the decoded image (one level)
    l.sets[0].fp_mask = 2u;
    l.sets[0].meta[0].array_size = 1;
    l.sets[0].meta[1].array_size = 1;
    l.push_constant_size = sizeof(DecodePush);
    return l;
}
// Issue 103 step 3: PS2X_TEXTURE_CACHE=1 decodes each texture once into a GPU image (0: every tap from VRAM, as
// before). Images kept up to kTextureCacheBytes, least recently used dropped first.
std::atomic<int> g_textureCache{-1};   // -1: not chosen yet (the environment decides)
bool textureCacheOn()
{
    int on = g_textureCache.load(std::memory_order_relaxed);
    if (on < 0)
    {
        const char *v = std::getenv("PS2X_TEXTURE_CACHE");
        on = v && *v == '1' ? 1 : 0;
        g_textureCache.store(on, std::memory_order_relaxed);
    }
    return on != 0;
}
constexpr VkDeviceSize kTextureCacheBytes = VkDeviceSize(256) << 20;

// Issue 101 M1: high-resolution pixels per PS2 pixel. DW5XL-DEBUG: PS2X_NATIVE_SCALE=<k> overrides it (experiments;
// the window still shows paraLLEl-GS's scanout until the present step).
float nativeScale(float base)
{
    static const float forced = [] {
        const char *v = std::getenv("PS2X_NATIVE_SCALE");
        const float k = v ? float(std::atof(v)) : 0.0f;
        return k > 0.0f && k <= 16.0f ? k : 0.0f;
    }();
    return forced > 0.0f ? forced : std::max(1.0f, base);
}

// Issue 136 M2: native_objects.comp: model vertices, model indices, jobs, output vertices, output indices
ResourceLayout objectsLayout()
{
    ResourceLayout l{};
    l.sets[0].storage_buffer_mask = 0x1Fu;
    for (int i = 0; i < 5; ++i) l.sets[0].meta[i].array_size = 1;
    return l;
}

// Issue 148: the picture format (RGBA16F with float pictures, else RGBA8)
// Issue 148: the effect passes' specialization constant 0 (kLinearPicture): float pictures hold linear light
Vulkan::ResourceLayout withPictureConstant(Vulkan::ResourceLayout l)
{
    l.spec_constant_mask |= 1u;
    return l;
}
void pictureConstants(Vulkan::CommandBuffer &cmd)
{
    cmd.set_specialization_constant_mask(1u);
    cmd.set_specialization_constant(0, ps2x::native::Scene::pictureMode());
}
VkFormat pictureFormat()
{
    return ps2x::native::Scene::floatPictures() ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
}
// Issue 148: native_picture_words.comp (a float picture to and from the PS2's colour words in the scratch plane)
struct WordsPush
{
    uint32_t size[2];
    uint32_t toPicture;
    uint32_t linear;   // the picture holds linear light
};
ResourceLayout wordsLayout()
{
    ResourceLayout l{};
    l.sets[0].storage_image_mask = 1u;
    l.sets[0].fp_mask = 1u;
    l.sets[0].storage_buffer_mask = 2u;
    l.sets[0].meta[0].array_size = 1;
    l.sets[0].meta[1].array_size = 1;
    l.push_constant_size = sizeof(WordsPush);
    return l;
}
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
    l.sets[0].storage_buffer_mask = 0x10u;   // issue 142: the draw states (the depth mapping)
    for (int i = 0; i < 9; ++i) l.sets[0].meta[i].array_size = 1;
    return l;
}
// The ground shadow pass's push constants (native_shadow_apply.comp Registers).
// The effect passes (shadows on the ground, occlusion, bounce light) over a picture (A1: native_apply_common.h).
// Issue 121: the sky panorama (native_sky_bake.comp): the upper half, baked in bands of rows over a battle's first frames
constexpr uint32_t kSkyPanoW = 4096u, kSkyPanoH = 1024u, kSkyBandRows = 64u;
struct ApplyPush
{
    uint32_t size[2];
    float kx, ky;
    float ofx, ofy, fx, fy, cx, cy, za, zb;
    float aoRadius, aoStrength;
    float giRadius, giStrength;
    uint32_t giStep;
    uint32_t view, viewStep;   // DW5XL-DEBUG issue 105: the effect debug view (0 off), native_ao.comp's step
    uint32_t aoStep;           // issue 113: 0 the occlusion factor into the scratch buffer, 1 smoothed and applied
    uint32_t lightCount, lightFlags;   // issue 112: effect lights in the scratch buffer; 1 light, 2 flame volumes, 4 shadows
    float time, lightStrength;         // issue 112: the flames' animation clock (s), unused
};
static_assert(sizeof(ApplyPush) == 96, "ApplyPush must match native_apply_common.h");
// DW5XL-DEBUG issue 105 (A1): the effect view's counters (native_apply_common.h kDepthMin ...), uints
enum ViewStat : uint32_t
{
    VDepthMin = 0, VDepthMax, VZMin, VZMax, VPixels, VWithDepth, VEqualX, VPairsX, VEqualY, VPairsY, VDegenerate,
    VNormalY, VNormalX, VNormalZ, VAoSamples, VAoNoDepth, VAoOccluded, VAoPixels, VAoSum, VAoBins,
    VGiSamples = 35, VGiHits, VGiInRange, VGiFacing, VGiPixels, VGiVisible, VGiMax, VGiSum, VGiBins,
    VGiChanged = 59, VAoChanged, VCount = 64
};
constexpr float kBounceViewScale = 16.0f;   // native_apply_common.h
// The shadow uniform block (native_shadow_cascades.h): rows, then strength, ground bias, texel, character bias; issue
// 106: the cascades (count, blend, fade; their depths; per cascade its rows, biases and texel, its tile of the atlas).
struct ShadowBlock
{
    float rows[12];
    float params[4];
    float cascades[92];
};
static_assert(sizeof(ShadowBlock) == 432, "ShadowBlock must match native_shadow_cascades.h");
constexpr uint32_t kShadowSize = 2048;

// The effect passes: 0 the picture (storage image), 1 its depth, 2 the shadow block, 3 the shadow map, 4 scratch,
// 5 the effect view's counters (issue 105), 6 the shadow cascades' atlas (issue 106, a depth comparison sampler).
ResourceLayout effectsLayout()
{
    ResourceLayout l{};
    l.sets[0].storage_image_mask = 1u;
    l.sets[0].sampled_image_mask = 2u | 8u | 64u;
    l.sets[0].uniform_buffer_mask = 4u;
    l.sets[0].storage_buffer_mask = 16u | 32u;
    l.sets[0].fp_mask = 1u | 2u | 8u | 64u;
    for (int i = 0; i < 7; ++i) l.sets[0].meta[i].array_size = 1;
    l.push_constant_size = sizeof(ApplyPush);
    return l;
}
// Issue 116: the ray-traced passes (native_rt.h): the effect passes' bindings, the scene (7), its triangles (8), their
// texel coordinates (9) and states (10), VRAM (11); push constants: ApplyPush, the sun (vec4) and rt_info (uvec4)
struct RtPush
{
    ApplyPush base;
    float light[4];      // towards the sun (view space), the sun's angular radius (tan)
    uint32_t info[4];    // VRAM words, frame number, rays per pixel, the pass
};
static_assert(sizeof(RtPush) == 128, "RtPush must match native_rt.h");
// Issue 118: the effect lights without ray tracing also read the shiny pixels' records (12, as in rtLayout)
ResourceLayout lightsLayout()
{
    ResourceLayout l = effectsLayout();
    l.sets[0].storage_buffer_mask |= 1u << 12;
    // issue 122: the pack's flame textures (13..15) and their colour gradient (16)
    l.sets[0].sampled_image_mask |= 0xFu << 13;
    l.sets[0].fp_mask |= 0xFu << 13;
    for (int i = 7; i < 17; ++i) l.sets[0].meta[i].array_size = 1;
    return l;
}
ResourceLayout rtLayout()
{
    ResourceLayout l = effectsLayout();
    l.sets[0].rtas_mask = 1u << 7;
    l.sets[0].storage_buffer_mask |= (1u << 8) | (1u << 9) | (1u << 10) | (1u << 11) | (1u << 12);
    for (int i = 7; i < 13; ++i) l.sets[0].meta[i].array_size = 1;
    l.push_constant_size = sizeof(RtPush);
    return l;
}
// issue 122: the traced effect lights also read the pack's flames (13..16, as lightsLayout)
ResourceLayout lightsRtLayout()
{
    ResourceLayout l = rtLayout();
    l.sets[0].sampled_image_mask |= 0xFu << 13;
    l.sets[0].fp_mask |= 0xFu << 13;
    for (int i = 13; i < 17; ++i) l.sets[0].meta[i].array_size = 1;
    return l;
}
// Issue 101 M3: the SMAA passes (native_smaa_*.vert/.frag): the picture's metrics as push constants, a full-picture
// triangle without vertex data, and `samplers` combined image samplers in the fragment shader
constexpr uint32_t kSmaaPush = 16;
ResourceLayout smaaVertexLayout()
{
    ResourceLayout l{};
    l.push_constant_size = kSmaaPush;
    return l;
}
ResourceLayout smaaFragmentLayout(uint32_t samplers)
{
    ResourceLayout l{};
    l.sets[0].sampled_image_mask = (1u << samplers) - 1u;
    l.sets[0].fp_mask = (1u << samplers) - 1u;
    for (uint32_t i = 0; i < samplers; ++i) l.sets[0].meta[i].array_size = 1;
    l.output_mask = 1u;
    l.push_constant_size = kSmaaPush;
    return l;
}

// Issue 110 step 1: the shadow maps' shaders: positions (w: the cut-out rule) and texel coordinates; the fragment
// shader reads VRAM (0) and the casters' states (1); push constants: the light's rows and the VRAM size in words
constexpr uint32_t kShadowPush = 52;
ResourceLayout shadowVertexLayout()
{
    ResourceLayout l{};
    l.input_mask = 3u;
    l.push_constant_size = kShadowPush;
    return l;
}
ResourceLayout shadowFragmentLayout()
{
    ResourceLayout l{};
    l.sets[0].storage_buffer_mask = 3u;
    for (int i = 0; i < 2; ++i) l.sets[0].meta[i].array_size = 1;
    l.push_constant_size = kShadowPush;
    return l;
}

ResourceLayout fragmentLayout()
{
    ResourceLayout l{};
    l.sets[0].sampler_mask = 0x21u;      // the HD replacements' sampler; 5: the shine maps' (trilinear)
    l.sets[0].sampled_image_mask = 2u | 0x40u;   // the shadow map; 6: the shadow cascades' atlas (issue 106)
    l.sets[0].uniform_buffer_mask = 4u;  // the shadow block
    l.sets[0].storage_buffer_mask = 0x18u | 0x80u | 0x100u;   // VRAM (texels, CLUTs), the draw states; 7: reflection records (116); 8: floor materials (131)
    l.sets[0].fp_mask = 3u | 0x40u;
    for (int i = 0; i < 9; ++i) l.sets[0].meta[i].array_size = 1;
    // set 1: every HD replacement a group uses, one array (bindless): a texture change does not split the draws
    l.sets[1].separate_image_mask = 1u;
    l.sets[1].fp_mask = 1u;
    l.sets[1].meta[0].array_size = DescriptorSetLayout::UNSIZED_ARRAY;
    l.bindless_set_mask = 2u;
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

// Issue 132: what of a draw decides the draw program's pipelines: the static state its passes set (the render pass
// is always RGBA8 + D32 and the program one), packed in 64 bits; the blend factors only where blending is on (the
// passes set fixed ones otherwise, so the pipelines do not depend on the draw before). With Z or not is the group's
// (known when it is drawn): both are built.
struct PipeKey
{
    bool blend = false, writeColor = true, alphaPass = false, depthTest = false, depthWrite = false, passPart = true, ct32 = false;
    VkBlendFactor src = VK_BLEND_FACTOR_ONE, dst = VK_BLEND_FACTOR_ZERO;
    VkBlendOp op = VK_BLEND_OP_ADD;
    VkCompareOp depthCompare = VK_COMPARE_OP_ALWAYS;
    uint8_t failMode = 0;

    static constexpr uint64_t kTag = uint64_t(0x84) << 56;   // (0: no key)
    uint64_t pack() const
    {
        uint64_t k = kTag | uint64_t(blend) | uint64_t(writeColor) << 1 | uint64_t(alphaPass) << 15 | uint64_t(depthTest) << 16 |
                     uint64_t(depthWrite) << 17 | uint64_t(passPart) << 18 | uint64_t(ct32) << 19 |
                     uint64_t(uint32_t(depthCompare) & 7u) << 20 | uint64_t(failMode & 3u) << 23;
        if (blend) k |= uint64_t(uint32_t(src) & 31u) << 2 | uint64_t(uint32_t(dst) & 31u) << 7 | uint64_t(uint32_t(op) & 7u) << 12;
        return k;
    }
    static bool unpack(uint64_t k, PipeKey &p)
    {
        if ((k & (uint64_t(0xFF) << 56)) != kTag || (k & ~((uint64_t(0xFF) << 56) | 0x1FFFFFFull)) != 0) return false;
        p.blend = k & 1u; p.writeColor = (k >> 1) & 1u; p.alphaPass = (k >> 15) & 1u; p.depthTest = (k >> 16) & 1u;
        p.depthWrite = (k >> 17) & 1u; p.passPart = (k >> 18) & 1u; p.ct32 = (k >> 19) & 1u;
        p.depthCompare = VkCompareOp((k >> 20) & 7u); p.failMode = uint8_t((k >> 23) & 3u);
        p.src = p.blend ? VkBlendFactor((k >> 2) & 31u) : VK_BLEND_FACTOR_ONE;
        p.dst = p.blend ? VkBlendFactor((k >> 7) & 31u) : VK_BLEND_FACTOR_ZERO;
        p.op = p.blend ? VkBlendOp((k >> 12) & 7u) : VK_BLEND_OP_ADD;
        return p.src <= VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA && p.dst <= VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA && p.op <= VK_BLEND_OP_MAX;
    }
};

// The parts of a draw (what passes the alpha test, then what fails it: FB_ONLY colour and alpha without Z, ZB_ONLY
// Z alone, RGB_ONLY colour alone), each with one or two passes (colour, then alpha where blending keeps it out of
// the first). fn(fail, writeRgb, writeAlpha, writeZ, second).
template <class Fn>
void forEachDrawPass(const PipeKey &k, Fn &&fn)
{
    const auto part = [&](bool fail, bool writeRgb, bool writeAlpha, bool writeZ) {
        for (uint32_t passIndex = 1; passIndex <= ((k.alphaPass && writeAlpha) ? 2u : 1u); ++passIndex)
            fn(fail, writeRgb, writeAlpha, writeZ, passIndex == 2u);
    };
    if (k.passPart) part(false, true, true, k.depthWrite);
    if (k.failMode == 1u) part(true, true, true, false);
    else if (k.failMode == 2u) part(true, false, false, k.depthWrite);
    else if (k.failMode == 3u) part(true, true, false, false);
}

// One pass's pipeline state; false: it writes nothing (not drawn).
bool setDrawPassState(CommandBuffer &cmd, const PipeKey &k, bool depth, bool writeRgb, bool writeAlpha, bool writeZ, bool second)
{
    const bool colour = writeRgb && k.writeColor;
    cmd.set_depth_test(depth && (k.depthTest || (writeZ && !second)), depth && writeZ && !second);
    cmd.set_depth_compare(second && writeZ ? VK_COMPARE_OP_GREATER_OR_EQUAL : k.depthCompare);
    const bool blend = !second && k.blend && colour;
    cmd.set_blend_enable(blend);
    if (blend)
    {
        cmd.set_blend_factors(k.src, VK_BLEND_FACTOR_ZERO, k.dst, VK_BLEND_FACTOR_ONE);
        cmd.set_blend_op(k.op, VK_BLEND_OP_ADD);
    }
    else   // issue 132: fixed (unused) factors: the pipeline does not depend on the draw before
    {
        cmd.set_blend_factors(VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE);
        cmd.set_blend_op(VK_BLEND_OP_ADD, VK_BLEND_OP_ADD);
    }
    uint32_t mask = 0;
    if (second)
        mask = VK_COLOR_COMPONENT_A_BIT;
    else
    {
        if (colour) mask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
        if (!k.blend && writeAlpha && k.ct32) mask |= VK_COLOR_COMPONENT_A_BIT;   // unblended: alpha with colour
    }
    if (!mask && !(writeZ && !second)) return false;   // nothing to write
    cmd.set_color_write_mask(mask);
    return true;
}

uint64_t tex0Bits(const GSTex0Reg &t)
{
    return t.tbp0 | (uint64_t(t.tbw) << 14) | (uint64_t(t.psm) << 20) | (uint64_t(t.tw) << 26) | (uint64_t(t.th) << 30) |
           (uint64_t(t.tcc) << 34) | (uint64_t(t.tfx) << 35) | (uint64_t(t.cbp) << 37) | (uint64_t(t.cpsm) << 51) |
           (uint64_t(t.csm) << 55) | (uint64_t(t.csa) << 56);
}
uint64_t texaBits(const GSTexaReg &t) { return t.ta0 | (uint64_t(t.aem) << 15) | (uint64_t(t.ta1) << 32); }
// DW5XL-DEBUG issue 103 A2: PS2X_WRITEBACK_TRACE=1 logs every picture written back ([writeback]: who asked, the
// picture, the record dw5xl_gsrender replays) and every draw whose texture asks for one ([writeback:texture])
bool writeBackTrace()
{
    static const bool on = [] { const char *v = std::getenv("PS2X_WRITEBACK_TRACE"); return v && *v && *v != '0'; }();
    return on;
}
} // namespace

namespace ps2x::gs
{
// One draw's GS state for the fragment shader (native_draw.frag DrawState).
struct NativeRenderer::State
{
    uint32_t flags;
    uint32_t alphaRef;
    float fix;
    uint32_t fogColor;
    float texelScale[2];
    uint32_t tex0, tex1, texa, regionU, regionV;
    uint32_t mip;         // M2 (texture filtering): MXL (3), fixed level (1, LCM), anisotropic taps log2 (3), K (12)
    uint32_t mipBase[6];  // M2: the game's levels 1-6: TBP (14), TBW (6)
    uint32_t pad[2];      // pad[0]: the HD replacement's index in the group's array (native_draw.frag pad2[0]);
                          // pad[1]: the shine map's index (16 bits) and the highlight's strength (16 bits, flag 26); issue 126: the height map's index and the relief's height x 256 (flag 15)
    float hdRect[4];      // the texels an HD replacement covers: x, y, width, height (a CLAMP region, else all)
    float light[4];       // phase 2: per-pixel lighting
    float lightColor[4];
    float ambient[4];
    float maxColor[4];
    float depthMap[4];    // issue 142: native_draw.vert: depth = Z / 2^32 * [0] + [1]
};
static_assert(sizeof(NativeRenderer::Vertex) == 68, "vertex layout");
// Issue 131: a floor draw's material for the fragment shader (native_draw.frag GroundInfo)
struct NativeRenderer::GroundInfo
{
    float world[3][4];    // view -> the stage's space
    float mean[4];        // the material's average colour (0..1) and height
    uint32_t albedo, normal;
    float invSize, depth;
    uint32_t flags;       // bit 0: an overlay layer; bit 1: tint set
    float tint[3];        // the game picture's average colour (0..1): the floor's colour is the material's, tinted to it
    uint32_t under;       // issue 137, flags bit 3 (a border quad): the m_grounds entry of the material under it
    float pad[3];
    static void sizeCheck() { static_assert(sizeof(GroundInfo) == 112, "native_draw.frag GroundInfo"); }
};
// (112 bytes, as the shader reads it: 3 + 1 vec4, 2 uints, 2 floats, 1 uint, 3 floats, 1 uint, 3 floats)

namespace
{
// the inverse of a model-to-view transform [A | t] (rows): view -> model (false: A does not invert)
bool invertRows(const float m[3][4], float out[3][4])
{
    const double det = double(m[0][0]) * (double(m[1][1]) * m[2][2] - double(m[1][2]) * m[2][1]) -
                       double(m[0][1]) * (double(m[1][0]) * m[2][2] - double(m[1][2]) * m[2][0]) +
                       double(m[0][2]) * (double(m[1][0]) * m[2][1] - double(m[1][1]) * m[2][0]);
    if (!(std::fabs(det) > 1e-12)) return false;
    double inv[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
        {
            const int i1 = (j + 1) % 3, i2 = (j + 2) % 3, j1 = (i + 1) % 3, j2 = (i + 2) % 3;
            inv[i][j] = (double(m[i1][j1]) * m[i2][j2] - double(m[i1][j2]) * m[i2][j1]) / det;
        }
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j) out[i][j] = float(inv[i][j]);
        out[i][3] = float(-(inv[i][0] * m[0][3] + inv[i][1] * m[1][3] + inv[i][2] * m[2][3]));
    }
    return true;
}
}

// A run of queued draws with the same pipeline state (their GS states differ per vertex).
struct NativeRenderer::Draw
{
    uint32_t first = 0, count = 0;   // issue 109 step 7: its vertices in m_vertices (before: a list of its own)
    uint32_t ifirst = 0, icount = 0; // issue 135: an indexed draw's indices in m_indices (icount 0: a triangle list)
    Vulkan::ImageHandle texture;  // an HD replacement, or null (texels read from VRAM); bound in the group's array
    bool linear = false;
    uint8_t anisotropy = 0;       // M2: an HD replacement sampled with its mip levels and up to this many taps (0: level 0)
    // the HD sampler: 0 nearest, 1 bilinear, else 2 + anisotropic taps (255: no HD replacement, any sampler will do)
    uint8_t samplerKind() const { return !texture ? 255u : anisotropy ? uint8_t(2u + anisotropy) : uint8_t(linear ? 1u : 0u); }
    BlendSetup blend;
    bool alphaPass = false;       // blended into a 32-bit frame buffer: alpha written by a second pass
    bool depthTest = false, depthWrite = false;
    VkCompareOp depthCompare = VK_COMPARE_OP_ALWAYS;
    bool passPart = true;         // false: ATST NEVER, nothing passes the alpha test
    uint8_t failMode = 0;         // what failing pixels still write: 0 nothing (KEEP), 1 FB_ONLY, 2 ZB_ONLY, 3 RGB_ONLY
    int32_t scissor[4];           // x0, y0, x1, y1 inclusive
    bool jitter = false;          // issue 101 M3 step 2: a 3D draw into a TAA buffer, shifted by the frame's jitter
    bool objects = false;         // issue 136 M2: first/count, ifirst/icount are in the flush's object output buffers

    PipeKey pipeKey(bool ct32) const   // issue 132
    {
        PipeKey k;
        k.blend = blend.blend; k.writeColor = blend.writeColor; k.src = blend.src; k.dst = blend.dst; k.op = blend.op;
        k.alphaPass = alphaPass; k.depthTest = depthTest; k.depthWrite = depthWrite; k.depthCompare = depthCompare;
        k.passPart = passPart; k.failMode = failMode; k.ct32 = ct32;
        return k;
    }

    bool sameRun(const Draw &o) const
    {
        const uint8_t a = samplerKind(), b = o.samplerKind();
        return !objects && !o.objects && (a == b || a == 255u || b == 255u) && jitter == o.jitter && blend.blend == o.blend.blend &&
               blend.writeColor == o.blend.writeColor && blend.src == o.blend.src && blend.dst == o.blend.dst &&
               blend.op == o.blend.op && alphaPass == o.alphaPass && depthTest == o.depthTest &&
               depthWrite == o.depthWrite && depthCompare == o.depthCompare && passPart == o.passPart &&
               failMode == o.failMode && (icount != 0u) == (o.icount != 0u) && std::memcmp(scissor, o.scissor, sizeof(scissor)) == 0;
    }
};

// issue 144: a photo sky as read from its file (loadSkyPhoto)
struct SkyPhotoFile
{
    int look = -1;
    bool ok = false;
    uint32_t w = 0, h = 0, flags = 0;   // flags: 1 mirrored, 2 keeps its own sun (moon)
    float top = 90.0f, bottom = -15.0f, sunAz = 0.0f, sunEl = 0.0f, horizon = 0.0f;
    double ms = 0.0;
    std::vector<uint32_t> texels;
    std::string file, error;
};

struct NativeRenderer::Impl
{
    Device &device;
    Program *words = nullptr, *tonemapProgram = nullptr;   // issue 148
    Program *load = nullptr, *store = nullptr, *draw = nullptr, *shadowDraw = nullptr, *shadowApply = nullptr, *ao = nullptr, *gi = nullptr, *lights = nullptr, *sky = nullptr, *sunFx = nullptr;
    Program *skyBake = nullptr;   // issue 121: the battle's sky panorama (native_sky_bake.comp)
    ImageHandle skyPano;          // issue 121: 4096 x 1024 rgba16f, the upper half of the sky (made on first use)
    void ensureSkyPano()
    {
        if (skyPano) return;
        ImageCreateInfo info{};
        info.width = kSkyPanoW;
        info.height = kSkyPanoH;
        info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;   // (copy: PS2X_SKY_DUMP)
        info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        info.layout = ImageLayout::General;
        skyPano = device.create_image(info);
    }
    // issue 144: the battle's photo sky (textures/sky/<look>.dw5xlsky, RGB9E5 texels), read on a thread once the look is
    // known; the bake waits for it (a look without a file bakes the computed sky)
    using SkyPhoto = SkyPhotoFile;
    ImageHandle skyPhoto;
    SkyPhoto skyPhotoInfo;        // the loaded one (texels released)
    int skyPhotoLook = -2;        // the look skyPhoto(Info) is for
    std::future<SkyPhoto> skyPhotoPending;
    Program *texDecode = nullptr;   // issue 103 step 3
    Program *groundJobs = nullptr;  // issue 138 (native_ground.comp)
    Program *groundRelief = nullptr; // (with a material's height map)
    Vulkan::BufferHandle outVertices, outIndices;   // issue 138: the GPU-made vertices and indices, kept between flushes
    VkDeviceSize outVerticesSize = 0, outIndicesSize = 0;
    Program *objects = nullptr;     // issue 136 M2 (native_objects.comp)
    uint64_t objectsId = 0;         // the stage objects whose models are uploaded (StageObjects::id)
    BufferHandle objectsVertices, objectsIndices;
    Program *rt = nullptr, *lightsRt = nullptr;   // issue 116: the ray-traced passes, the effect lights with traced shadows
    bool rtCapable = false;
    std::vector<RTASHandle> worldBlas;   // issue 123 steps 2-3: one per WorldCache model (index = model)
    Program *smaaEdge = nullptr, *smaaWeight = nullptr, *smaaBlend = nullptr;   // issue 101 M3
    ImageHandle smaaArea, smaaSearch, smaaEdges, smaaWeights;
    ImageHandle shadowMap;
    // issue 106: the shadow cascades' maps, side by side in one depth image (2 per row), and the sampler that
    // compares depths (lit where the receiver is no farther from the light than the caster); cascadeBlank: bound
    // while there are none
    ImageHandle cascadeAtlas, cascadeBlank;
    SamplerHandle cascadeCompare;
    uint32_t cascadeSize = 0, cascadeCols = 0, cascadeRows = 0;
    void ensureCascadeAtlas(uint32_t count, uint32_t size)
    {
        const uint32_t cols = count > 1u ? 2u : 1u, rows = (count + 1u) / 2u;
        if (cascadeAtlas && cascadeSize == size && cascadeCols == cols && cascadeRows == rows) return;
        ImageCreateInfo info{};
        info.width = cols * size;
        info.height = rows * size;
        info.format = VK_FORMAT_D32_SFLOAT;
        info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        info.layout = ImageLayout::General;
        cascadeAtlas = device.create_image(info);
        cascadeSize = size; cascadeCols = cols; cascadeRows = rows;
    }
    // Issue 135 step 9: long-lived buffers for the queue's vertices and indices. A flush takes the next free place
    // in the current chunk; a chunk is used again from its start only after the GPU has finished every frame context
    // that read it: the device's contexts are used in turn and one is begun only when its earlier work is done, so
    // that is once as many context changes were seen as the device has contexts (changes we do not see only make
    // us wait longer).
    struct FlushChunk
    {
        BufferHandle buffer;
        uint8_t *mapped = nullptr;
        VkDeviceSize size = 0, used = 0;
        uint64_t lastEpoch = 0;
    };
    std::vector<FlushChunk> flushChunks;
    int flushCurrent = -1;
    uint64_t flushEpoch = 0;
    unsigned flushContext = ~0u;
    bool flushChunksBroken = false;   // the memory could not be mapped: copies per run as before
    struct FlushPlace { const Buffer *buffer = nullptr; VkDeviceSize offset = 0; };
    static VkDeviceSize flushChunkBytes();
    FlushPlace flushPlace(const void *data, VkDeviceSize bytes)
    {
        const VkDeviceSize kChunk = flushChunkBytes();
        const unsigned context = device.get_current_frame_context();
        if (context != flushContext) { flushContext = context; ++flushEpoch; }
        const uint64_t contexts = device.get_num_frame_contexts();
        FlushChunk *c = flushCurrent >= 0 ? &flushChunks[size_t(flushCurrent)] : nullptr;
        if (c) c->used = (c->used + 15u) & ~VkDeviceSize(15u);
        if (!c || c->used + bytes > c->size)
        {
            c = nullptr;
            for (size_t i = 0; i < flushChunks.size() && !c; ++i)
                if (int(i) != flushCurrent && flushChunks[i].size >= bytes && flushChunks[i].lastEpoch + contexts <= flushEpoch)
                {
                    c = &flushChunks[i];
                    flushCurrent = int(i);
                    native::counters().flushChunks[2].fetch_add(1, std::memory_order_relaxed);
                }
            if (!c)
            {
                if (flushChunks.size() >= 64u)   // (a bound: let go of the ones the GPU is done with)
                {
                    const BufferHandle keep = flushCurrent >= 0 ? flushChunks[size_t(flushCurrent)].buffer : BufferHandle{};
                    flushChunks.erase(std::remove_if(flushChunks.begin(), flushChunks.end(), [&](const FlushChunk &f) {
                        return f.buffer.get() != keep.get() && f.lastEpoch + contexts <= flushEpoch; }), flushChunks.end());
                }
                FlushChunk made;
                BufferCreateInfo info{};
                info.size = std::max(kChunk, bytes);
                info.domain = BufferDomain::LinkedDeviceHost;   // (as Granite's vertex pools)
                info.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
                made.buffer = device.create_buffer(info, nullptr);
                made.mapped = made.buffer ? static_cast<uint8_t *>(device.map_host_buffer(*made.buffer, MEMORY_ACCESS_WRITE_BIT)) : nullptr;
                if (!made.mapped)
                {
                    flushChunksBroken = true;
                    return {};
                }
                made.size = info.size;
                flushChunks.push_back(std::move(made));
                flushCurrent = int(flushChunks.size()) - 1;
                c = &flushChunks.back();
                native::counters().flushChunks[0].fetch_add(1, std::memory_order_relaxed);
            }
            c->used = 0;
        }
        FlushPlace place{c->buffer.get(), c->used};
        std::memcpy(c->mapped + c->used, data, size_t(bytes));
        c->used += bytes;
        c->lastEpoch = flushEpoch;
        native::counters().flushChunks[1].fetch_add(1, std::memory_order_relaxed);
        return place;
    }
    BufferHandle scratch;
    BufferHandle reflect;   // issue 116: the shiny pixels' records (16 bytes per picture pixel)
    BufferHandle viewStats;   // DW5XL-DEBUG issue 105: the effect view's counters (bound to every effect pass)
    ImageHandle color, depth, blank;   // blank: bound when a draw has no texture (the binding must be valid)
    SamplerHandle filtered[5];         // M2: trilinear HD-texture samplers with 1, 2, 4, 8, 16 anisotropic taps

    // M1 step 2: a frame buffer's high-resolution picture, kept between groups.
    struct Surface
    {
        uint32_t fbp = 0, fbw = 0, fpsm = 0, zbp = ~0u, zpsm = 0;
        uint32_t pw = 0, ph = 0;      // the PS2 pixels it covers, from (0, 0)
        float kx = 1.0f, ky = 1.0f;   // high-resolution pixels per PS2 pixel, across and down
        uint32_t W = 0, H = 0;
        ImageHandle color, depth;
        ImageHandle copy;             // the picture as a group started, for draws that read the picture they draw into
        // Issue 103 (owner 2026-12-15, "sharper picture"): a buffer the game fills only by copying another picture
        // (the menus' 448-line picture copied down to the 224-line displayed buffer with a flicker filter, the
        // battle's present copy) is shown as that source picture, taken when the copy is drawn
        ImageHandle shown;
        bool shownValid = false;
        float shownKx = 1.0f, shownKy = 1.0f;   // shown pixels per source texel (the source picture's kx, ky)
        double shownSpanU = 0.0, shownSpanV = 0.0;   // the source texels the copies covered, from (0, 0)
        bool valid = false;           // holds VRAM's content (or newer)
        bool dirty = false;           // newer than VRAM
        std::bitset<512> pages;       // its colour and Z pages
    };
    std::vector<Surface> surfaces;

    // Issue 103 step 3: the texture cache. A texture (one level: its base, buffer width, format, the texels decoded,
    // and for palette formats the palette's place, format and TEXA) decoded once into an RGBA8 image; valid while
    // none of the VRAM pages it was decoded from (texels and palette) changed since. Every VRAM writer stamps its
    // pages (uploads, local copies, paraLLEl-GS's draws, pictures written back, resets): stampPages.
    struct TexKey
    {
        uint32_t tbp, tbw, psm, cbp, cpsm, texa, w, h;
        uint32_t mips = 1;        // M3: levels in the image (made from level 0 for hardware filtering), 1: level 0 alone
        uint32_t reserved = 0;
        bool operator==(const TexKey &o) const { return std::memcmp(this, &o, sizeof(*this)) == 0; }
    };
    struct TexKeyHash
    {
        size_t operator()(const TexKey &k) const
        {
            uint64_t h = 0xcbf29ce484222325ull;
            const uint32_t *w = &k.tbp;
            for (int i = 0; i < 10; ++i) h = (h ^ w[i]) * 0x100000001b3ull;
            return size_t(h);
        }
    };
    struct CachedTexture
    {
        ImageHandle image;
        std::vector<uint16_t> pages;   // the VRAM pages it was decoded from
        uint64_t stamp = 0;            // the page clock when it was (to be) decoded
        uint64_t lastUse = 0;          // the group that used it last
        bool decoded = false, queued = false;
    };
    std::unordered_map<TexKey, CachedTexture, TexKeyHash> texCache;
    std::vector<std::pair<TexKey, CachedTexture *>> texDecodes;   // decoded at this group's start
    std::array<uint64_t, 512> pageStamp{};
    uint64_t pageClock = 1, group = 0;
    VkDeviceSize texBytes = 0;
    void stampPages(const std::bitset<512> &pages)
    {
        if (texCache.empty() || pages.none()) return;
        ++pageClock;
        for (size_t i = 0; i < 512; ++i)
            if (pages.test(i)) pageStamp[i] = pageClock;
    }
    // The cached image's slot in the group's image array, or ~0u (not cached: the shader decodes VRAM as before).
    uint32_t cachedTexture(const TexKey &key, const std::bitset<512> &pages, ImageHandle *image = nullptr)
    {
        if (hdImages.size() >= 4095u) return ~0u;   // the slot must fit the state's 12 bits
        auto &n = native::counters();
        auto [it, fresh] = texCache.try_emplace(key);
        CachedTexture &e = it->second;
        bool valid = !fresh && (e.decoded || e.queued);
        for (size_t i = 0; valid && i < e.pages.size(); ++i) valid = pageStamp[e.pages[i]] <= e.stamp;
        if (fresh)
        {
            ImageCreateInfo info{};
            info.width = key.w;
            info.height = key.h;
            info.levels = key.mips;
            info.format = VK_FORMAT_R8G8B8A8_UNORM;
            info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
            info.layout = ImageLayout::General;
            e.image = device.create_image(info);
            if (!e.image) { texCache.erase(it); return ~0u; }
            for (size_t i = 0; i < 512; ++i)
                if (pages.test(i)) e.pages.push_back(uint16_t(i));
            texBytes += imageBytes(key);
            ++n.texMisses;
        }
        else if (!valid)
            ++n.texStale;
        else
            ++n.texHits;
        if (!valid)
        {
            e.stamp = pageClock;
            e.decoded = false;
            if (!e.queued)
            {
                e.queued = true;
                texDecodes.emplace_back(key, &e);
            }
        }
        e.lastUse = group;
        if (image) *image = e.image;
        return hdSlot(e.image);
    }
    static VkDeviceSize imageBytes(const TexKey &k)
    {
        VkDeviceSize bytes = 0;
        for (uint32_t l = 0; l < k.mips; ++l) bytes += VkDeviceSize(std::max(1u, k.w >> l)) * std::max(1u, k.h >> l) * 4u;
        return bytes;
    }
    // At the group's start: the textures queued for it, decoded from VRAM as it is now
    void decodeTextures(CommandBuffer &cmd, const ParallelGS::GSInterface::NativePass &pass)
    {
        if (texDecodes.empty()) return;
        barrierAll(cmd);   // what paraLLEl-GS wrote into VRAM just before (uploads, palettes) is visible to the decode
        computeProgram(cmd, texDecode);
        cmd.set_storage_buffer(0, 0, *pass.vram);
        bool mips = false;
        for (auto &[key, e] : texDecodes)
        {
            DecodePush dp{key.tbp, key.tbw, key.psm, key.cbp, key.cpsm, key.texa, key.w, key.h, pass.vram_size / 4u};
            cmd.set_storage_texture_level(0, 1, e->image->get_view(), 0);
            cmd.push_constants(&dp, 0, sizeof(dp));
            cmd.dispatch((key.w + 7u) / 8u, (key.h + 7u) / 8u, 1u);
            ++native::counters().texDecodes;
            mips = mips || key.mips > 1u;
            e->decoded = true;
        }
        barrierAll(cmd);
        if (!mips) return;
        // M3: each smaller level averaged from the one above (box filter)
        for (auto &[key, e] : texDecodes)
            for (uint32_t l = 1; l < key.mips; ++l)
            {
                const VkOffset3D src{int(std::max(1u, key.w >> (l - 1u))), int(std::max(1u, key.h >> (l - 1u))), 1};
                const VkOffset3D dst{int(std::max(1u, key.w >> l)), int(std::max(1u, key.h >> l)), 1};
                cmd.blit_image(*e->image, *e->image, {0, 0, 0}, dst, {0, 0, 0}, src, l, l - 1u);
                barrierAll(cmd);
            }
    }
    // After the group: nothing waits to be decoded any more; images over the budget dropped, least recently used first
    void endGroup()
    {
        for (auto &[key, e] : texDecodes) e->queued = false;
        texDecodes.clear();
        ++group;
        if (texBytes > kTextureCacheBytes)
        {
            std::vector<std::pair<uint64_t, TexKey>> old;
            for (const auto &[key, e] : texCache)
                if (e.lastUse + 1u < group) old.emplace_back(e.lastUse, key);
            std::sort(old.begin(), old.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
            for (const auto &[use, key] : old)
            {
                if (texBytes <= kTextureCacheBytes * 3u / 4u) break;
                texBytes -= imageBytes(key);
                texCache.erase(key);
                ++native::counters().texEvicted;
            }
        }
        native::counters().texEntries = texCache.size();
        native::counters().texBytes = texBytes;
    }

    static void computeProgram(CommandBuffer &cmd, Program *program)
    {
        // paraLLEl-GS leaves its own pipeline state (subgroup size control, specialization constants) set
        cmd.set_program(program);
        cmd.enable_subgroup_size_control(false);
        cmd.set_subgroup_size_log2(false, 0, 0);
        cmd.set_specialization_constant_mask(0);
    }
    static void barrierAll(CommandBuffer &cmd)
    {
        cmd.barrier(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    }
    void ensureScratch(VkDeviceSize bytes)
    {
        if (!scratch || scratch->get_create_info().size < bytes)
        {
            BufferCreateInfo info{};
            info.size = std::max<VkDeviceSize>(bytes, 4u << 20);
            info.domain = BufferDomain::Device;
            info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            scratch = device.create_buffer(info);
        }
    }
    // Issue 122: the pack's flame textures (13..15) and colour gradient (16) for native_lights.comp, uploaded once per
    // loaded pack (the blank image where a binding has none)
    const void *flamesKey = nullptr;
    ImageHandle flameImages[4];
    bool flamesReady = false;
    static ImageHandle uploadDds(Device &dev, const DdsImage &img)
    {
        VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
        switch (img.format)
        {
        case DdsFormat::RGBA8: break;
        case DdsFormat::BC1: format = VK_FORMAT_BC1_RGBA_UNORM_BLOCK; break;
        case DdsFormat::BC2: format = VK_FORMAT_BC2_UNORM_BLOCK; break;
        case DdsFormat::BC3: format = VK_FORMAT_BC3_UNORM_BLOCK; break;
        case DdsFormat::BC7: format = VK_FORMAT_BC7_UNORM_BLOCK; break;
        }
        if (!dev.image_format_is_supported(format, VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT)) return {};
        auto info = ImageCreateInfo::immutable_2d_image(img.width, img.height, format);
        info.levels = std::max(1u, img.levels);
        std::vector<ImageInitialData> initial(info.levels);
        size_t at = 0;
        for (uint32_t l = 0; l < info.levels; ++l)
        {
            initial[l].data = img.data.data() + at;
            at += ddsLevelBytes(img.format, ddsMipSide(img.width, l), ddsMipSide(img.height, l));
        }
        if (at > img.data.size()) return {};
        return dev.create_image(info, initial.data());
    }
    bool prepareFlames(const PackFlames *flames)
    {
        if (flames == flamesKey) return flamesReady;
        flamesKey = flames;
        flamesReady = false;
        for (auto &i : flameImages) i.reset();
        if (!flames) return false;
        for (size_t t = 0; t < flames->textures.size() && t < 3; ++t)
            flameImages[t] = uploadDds(device, flames->textures[t]);
        flameImages[3] = uploadDds(device, flames->gradient);
        flamesReady = flameImages[3] && std::all_of(flames->layers.begin(), flames->layers.end(),
                                                    [&](const PackFlames::Layer &l) { return l.texture < 3 && flameImages[l.texture]; });
        std::fprintf(stderr, "[native:lights] pack flames %s\n", flamesReady ? "on the GPU" : "could not be uploaded (BC7 not sampled?): noise volumes instead");
        return flamesReady;
    }
    void bindFlames(CommandBuffer &cmd)
    {
        for (uint32_t b = 0; b < 4; ++b)
        {
            const ImageHandle &img = flamesReady && flameImages[b] ? flameImages[b] : blank;
            cmd.set_texture(0, 13 + b, img->get_view(), b == 3 ? StockSampler::LinearClamp : StockSampler::TrilinearClamp);
        }
    }
    void ensureReflect(VkDeviceSize bytes)
    {
        if (!reflect || reflect->get_create_info().size < bytes)
        {
            BufferCreateInfo info{};
            info.size = std::max<VkDeviceSize>(bytes, 64u);
            info.domain = BufferDomain::Device;
            info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            info.misc = BUFFER_MISC_ZERO_INITIALIZE_BIT;
            reflect = device.create_buffer(info);
        }
    }
    void createImages(Surface &s)
    {
        ImageCreateInfo info{};
        info.width = s.W;
        info.height = s.H;
        info.format = pictureFormat();   // issue 148
        info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        info.layout = ImageLayout::General;
        s.color = device.create_image(info);
        s.copy = device.create_image(info);
        info.format = VK_FORMAT_D32_SFLOAT;
        info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;   // (sampled: the effect passes)
        s.depth = device.create_image(info);
    }
    VramPush surfacePush(const Surface &s, const ParallelGS::GSInterface::NativePass &pass) const
    {
        VramPush vp{};
        vp.size[0] = s.pw; vp.size[1] = s.ph;
        vp.fbp = s.fbp; vp.fbw = s.fbw; vp.fpsm = s.fpsm; vp.zbp = s.zbp; vp.zpsm = s.zpsm;
        vp.numSamples = 1u << (pass.sampling_rate_x_log2 + pass.sampling_rate_y_log2);
        vp.vramWords = pass.vram_size / 4u;
        vp.xLog2 = pass.sampling_rate_x_log2; vp.yLog2 = pass.sampling_rate_y_log2;
        vp.kx = s.kx; vp.ky = s.ky;
        vp.hiresW = s.W; vp.hiresH = s.H;
        if (native::Scene::oneDepth() && depthCam[1] > 0.0f) { vp.zA = depthCam[0]; vp.zB = depthCam[1]; }   // issue 142
        return vp;
    }
    float depthCam[2] = {0.0f, 0.0f};   // issue 142: the last decoded mesh's za, zb (its layer's camera); zb 0: none yet
    // Issue 148 (LIGHTING HDR): AgX over the picture (native_tonemap.comp)
    void tonemap(CommandBuffer &cmd, Surface &s)
    {
        static const float exposure = [] { const char *e = std::getenv("PS2X_HDR_EXPOSURE"); return e ? float(std::atof(e)) : 1.0f; }();
        // HDR BRIGHTNESS: the exposure on an SDR window; an HDR window's paper white instead (issue 148 M3)
        const float white = native::Scene::hdrHeadroom();
        static const float s_knee = [] { const char *e = std::getenv("PS2X_HDR_KNEE"); return e ? std::max(float(std::atof(e)), 0.02f) : 0.25f; }();   // DW5XL-DEBUG
        static const float s_from = [] { const char *e = std::getenv("PS2X_HDR_LIFT_FROM"); return e ? std::max(float(std::atof(e)), 0.0f) : 0.5f; }();   // DW5XL-DEBUG
        struct { uint32_t size[2]; float exposure; uint32_t linear; float white, scale, from; } tp{
            {s.W, s.H}, exposure * (white > 1.001f ? 1.0f : native::Scene::hdrBrightness()), native::Scene::linearPictures() ? 1u : 0u,
            white, s_knee, s_from};
        barrierAll(cmd);
        cmd.set_program(tonemapProgram);
        cmd.enable_subgroup_size_control(false);
        cmd.set_subgroup_size_log2(false, 0, 0);
        cmd.set_specialization_constant_mask(0);
        cmd.set_storage_texture(0, 0, s.color->get_view());
        cmd.push_constants(&tp, 0, sizeof(tp));
        cmd.dispatch((s.W + 7u) / 8u, (s.H + 7u) / 8u, 1u);
        barrierAll(cmd);
    }
    // Issue 148: a float picture to (toPicture) or from the colour words at the start of the scratch buffer
    void pictureWords(CommandBuffer &cmd, Surface &s, bool toPicture)
    {
        WordsPush wp{};
        wp.size[0] = s.W; wp.size[1] = s.H;
        wp.toPicture = toPicture ? 1u : 0u;
        wp.linear = native::Scene::linearPictures() ? 1u : 0u;
        cmd.set_program(words);
        cmd.enable_subgroup_size_control(false);
        cmd.set_storage_texture(0, 0, s.color->get_view());
        cmd.set_storage_buffer(0, 1, *scratch);
        cmd.push_constants(&wp, 0, sizeof(wp));
        cmd.dispatch((s.W + 7u) / 8u, (s.H + 7u) / 8u, 1u);
        barrierAll(cmd);
    }
    // VRAM -> the picture (each high-resolution pixel takes the sample nearest to it)
    void loadSurface(CommandBuffer &cmd, const ParallelGS::GSInterface::NativePass &pass, Surface &s)
    {
        const VkDeviceSize plane = VkDeviceSize(s.W) * s.H * 4u;
        ensureScratch(plane * 2u);
        VramPush vp = surfacePush(s, pass);
        computeProgram(cmd, load);
        cmd.set_storage_buffer(0, 0, *pass.vram);
        cmd.set_storage_buffer(0, 1, *scratch);
        cmd.push_constants(&vp, 0, sizeof(vp));
        cmd.dispatch((s.W + 7u) / 8u, (s.H + 7u) / 8u, 1u);
        barrierAll(cmd);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {s.W, s.H, 1};
        if (native::Scene::floatPictures())
            pictureWords(cmd, s, true);   // issue 148
        else
            cmd.copy_buffer_to_image(*s.color, *scratch, 1, &copy);
        copy.bufferOffset = plane;
        copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        cmd.copy_buffer_to_image(*s.depth, *scratch, 1, &copy);
        barrierAll(cmd);
        s.valid = true;
        s.dirty = false;
        ++native::counters().pictureLoads;
    }
    // the picture -> VRAM (every sample from the high-resolution pixel at its point, and the single-rate resolve)
    void storeSurface(CommandBuffer &cmd, const ParallelGS::GSInterface::NativePass &pass, Surface &s, uint32_t reason)
    {
        if (writeBackTrace())
            std::fprintf(stderr, "[writeback] reason=%s rec=%llu fb=%u/%u/%02x z=%d/%02x size=%ux%u\n",
                         native::kWriteBackNames[std::min<uint32_t>(reason, native::Counters::WbOther)],
                         (unsigned long long)native::counters().replayRecord.load(), s.fbp * 32u, s.fbw, s.fpsm,
                         s.zbp == ~0u ? -1 : int(s.zbp * 32u), s.zpsm, s.pw, s.ph);
        const VkDeviceSize plane = VkDeviceSize(s.W) * s.H * 4u;
        ensureScratch(plane * 2u);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {s.W, s.H, 1};
        if (native::Scene::floatPictures())
            pictureWords(cmd, s, false);   // issue 148
        else
            cmd.copy_image_to_buffer(*scratch, *s.color, 1, &copy);
        copy.bufferOffset = plane;
        copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        cmd.copy_image_to_buffer(*scratch, *s.depth, 1, &copy);
        barrierAll(cmd);
        VramPush vp = surfacePush(s, pass);
        vp.writeColor = 1u;
        vp.writeZ = s.zbp != ~0u ? 1u : 0u;
        computeProgram(cmd, store);
        cmd.set_storage_buffer(0, 0, *pass.vram);
        cmd.set_storage_buffer(0, 1, *scratch);
        cmd.push_constants(&vp, 0, sizeof(vp));
        cmd.dispatch((s.pw + 7u) / 8u, (s.ph + 7u) / 8u, 1u);
        barrierAll(cmd);
        s.dirty = false;
        stampPages(s.pages);   // issue 103: VRAM under the picture changed (cached textures there decode again)
        ++native::counters().pictureStores;
        ++native::counters().writeBacks[std::min<uint32_t>(reason, native::Counters::WbOther)];
    }
    // The HD replacements of the queued draws: one bindless array per group, a draw's state holds its index
    std::vector<ImageHandle> hdImages;
    std::unordered_map<const Image *, uint32_t> hdIndex;
    // issue 146: the current stage's weight map (its layers side by side), made at its first floor draw
    ImageHandle splatImage;
    std::shared_ptr<const native::StageGround> splatStage;
    const ImageHandle &splatMap(const std::shared_ptr<const native::StageGround> &stage)
    {
        if (splatStage == stage && splatImage) return splatImage;
        splatStage = stage;
        const uint32_t w = stage->weightW, h = stage->weightH, layers = stage->weightLayers;
        std::vector<uint8_t> atlas(size_t(w) * layers * h * 4u);
        for (uint32_t l = 0; l < layers; ++l)
            for (uint32_t y = 0; y < h; ++y)
                std::memcpy(&atlas[(size_t(y) * w * layers + size_t(l) * w) * 4u], &stage->weights[(size_t(l) * h + y) * w * 4u], size_t(w) * 4u);
        auto info = ImageCreateInfo::immutable_2d_image(w * layers, h, VK_FORMAT_R8G8B8A8_UNORM);
        ImageInitialData initial{};
        initial.data = atlas.data();
        splatImage = device.create_image(info, &initial);
        return splatImage;
    }
    BindlessAllocator bindless;
    uint32_t hdSlot(const ImageHandle &image)
    {
        const auto it = hdIndex.find(image.get());
        if (it != hdIndex.end()) return it->second;
        const uint32_t index = uint32_t(hdImages.size());
        hdImages.push_back(image);
        hdIndex.emplace(image.get(), index);
        return index;
    }

    const Sampler &filteredSampler(uint32_t taps)
    {
        uint32_t i = 0;
        while (i < 4u && (2u << i) <= taps) ++i;
        if (!filtered[i])
        {
            SamplerCreateInfo info{};
            info.mag_filter = VK_FILTER_LINEAR;
            info.min_filter = VK_FILTER_LINEAR;
            info.mipmap_mode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
            info.address_mode_u = info.address_mode_v = info.address_mode_w = VK_SAMPLER_ADDRESS_MODE_REPEAT;
            info.max_lod = VK_LOD_CLAMP_NONE;
            const float limit = device.get_gpu_properties().limits.maxSamplerAnisotropy;
            info.anisotropy_enable = i > 0u && device.get_device_features().enabled_features.samplerAnisotropy;
            info.max_anisotropy = std::min(float(1u << i), std::max(1.0f, limit));
            filtered[i] = device.create_sampler(info);
        }
        return *filtered[i];
    }
    uint32_t imageWidth = 0, imageHeight = 0;

    explicit Impl(Device &d) : device(d)
    {
        const ResourceLayout cl = computeLayout(), vl = vertexLayout(), fl = fragmentLayout();
        load = device.request_program(device.request_shader(k_native_load_comp, sizeof(k_native_load_comp), &cl));
        store = device.request_program(device.request_shader(k_native_store_comp, sizeof(k_native_store_comp), &cl));
        const ResourceLayout wl = wordsLayout();
        words = device.request_program(device.request_shader(k_native_picture_words_comp, sizeof(k_native_picture_words_comp), &wl));
        {
            ResourceLayout tl{};
            tl.sets[0].storage_image_mask = 1u;
            tl.sets[0].fp_mask = 1u;
            tl.sets[0].meta[0].array_size = 1;
            tl.push_constant_size = 28;
            tonemapProgram = device.request_program(device.request_shader(k_native_tonemap_comp, sizeof(k_native_tonemap_comp), &tl));
        }
        const ResourceLayout dl = decodeLayout();
        texDecode = device.request_program(device.request_shader(k_native_texdecode_comp, sizeof(k_native_texdecode_comp), &dl));
        ResourceLayout gl{};   // issue 138: jobs, output vertices, output indices
        gl.sets[0].storage_buffer_mask = 0x7u;
        gl.bindless_set_mask = 0;
        groundJobs = device.request_program(device.request_shader(k_native_ground_comp, sizeof(k_native_ground_comp), &gl));
        ResourceLayout grl = gl;   // + the height map
        grl.sets[0].sampled_image_mask = 8u;
        grl.sets[0].fp_mask = 8u;
        for (int i = 0; i < 4; ++i) grl.sets[0].meta[i].array_size = 1;
        groundRelief = device.request_program(device.request_shader(k_native_ground_relief_comp, sizeof(k_native_ground_relief_comp), &grl));
        const ResourceLayout ol = objectsLayout();
        objects = device.request_program(device.request_shader(k_native_objects_comp, sizeof(k_native_objects_comp), &ol));
        draw = device.request_program(device.request_shader(k_native_draw_vert, sizeof(k_native_draw_vert), &vl),
                                      device.request_shader(k_native_draw_frag, sizeof(k_native_draw_frag), &fl));
        // issue 148: hand-written layouts carry no reflection, so the picture's constant 0 (linear light) is named
        // here, else Granite leaves it at the shader's default
        const ResourceLayout el = withPictureConstant(effectsLayout()), svl = shadowVertexLayout(), sfl = shadowFragmentLayout();
        ao = device.request_program(device.request_shader(k_native_ao_comp, sizeof(k_native_ao_comp), &el));
        gi = device.request_program(device.request_shader(k_native_gi_comp, sizeof(k_native_gi_comp), &el));
        const ResourceLayout ll = withPictureConstant(lightsLayout());   // issue 118: with the shiny pixels' records
        lights = device.request_program(device.request_shader(k_native_lights_comp, sizeof(k_native_lights_comp), &ll));   // issue 112
        sky = device.request_program(device.request_shader(k_native_sky_comp, sizeof(k_native_sky_comp), &el));   // issue 114
        sunFx = device.request_program(device.request_shader(k_native_sunfx_comp, sizeof(k_native_sunfx_comp), &el));
        skyBake = device.request_program(device.request_shader(k_native_sky_bake_comp, sizeof(k_native_sky_bake_comp), &el));   // issue 121
        shadowApply = device.request_program(device.request_shader(k_native_shadow_apply_comp, sizeof(k_native_shadow_apply_comp), &el));
        {
            // issue 116: ray tracing where the GPU has ray queries and acceleration structures (PS2X_RT=0: never)
            const auto &f = device.get_device_features();
            const char *env = std::getenv("PS2X_RT");
            rtCapable = !(env && env[0] == '0') && f.rtas_features.accelerationStructure && f.ray_query_features.rayQuery &&
                        f.vk12_features.bufferDeviceAddress;
            if (rtCapable)
            {
                const ResourceLayout rl = withPictureConstant(rtLayout());
                rt = device.request_program(device.request_shader(k_native_rt_comp, sizeof(k_native_rt_comp), &rl));
                const ResourceLayout rll = withPictureConstant(lightsRtLayout());   // issue 122
                lightsRt = device.request_program(device.request_shader(k_native_lights_rt_comp, sizeof(k_native_lights_rt_comp), &rll));
                rtCapable = rt && lightsRt;
            }
            native::Scene::setRayTracingSupported(rtCapable);
            std::fprintf(stderr, "[native:rt] ray tracing %s\n", rtCapable ? "available (ray query)" : "not available on this GPU or driver");
        }
        shadowDraw = device.request_program(device.request_shader(k_native_shadow_vert, sizeof(k_native_shadow_vert), &svl),
                                            device.request_shader(k_native_shadow_frag, sizeof(k_native_shadow_frag), &sfl));
        {
            const ResourceLayout sv = smaaVertexLayout(), f1 = smaaFragmentLayout(1), f2 = smaaFragmentLayout(2),
                                 f3 = smaaFragmentLayout(3);
            smaaEdge = device.request_program(device.request_shader(k_native_smaa_edge_vert, sizeof(k_native_smaa_edge_vert), &sv),
                                              device.request_shader(k_native_smaa_edge_frag, sizeof(k_native_smaa_edge_frag), &f1));
            smaaWeight = device.request_program(device.request_shader(k_native_smaa_weight_vert, sizeof(k_native_smaa_weight_vert), &sv),
                                                device.request_shader(k_native_smaa_weight_frag, sizeof(k_native_smaa_weight_frag), &f3));
            smaaBlend = device.request_program(device.request_shader(k_native_smaa_blend_vert, sizeof(k_native_smaa_blend_vert), &sv),
                                               device.request_shader(k_native_smaa_blend_frag, sizeof(k_native_smaa_blend_frag), &f2));
        }
        ImageCreateInfo sinfo{};
        sinfo.width = kShadowSize;
        sinfo.height = kShadowSize;
        sinfo.format = VK_FORMAT_D32_SFLOAT;
        sinfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        sinfo.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        sinfo.layout = ImageLayout::General;
        shadowMap = device.create_image(sinfo);
        sinfo.width = sinfo.height = 1;
        cascadeBlank = device.create_image(sinfo);
        SamplerCreateInfo cinfo{};
        cinfo.mag_filter = cinfo.min_filter = VK_FILTER_NEAREST;
        cinfo.mipmap_mode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        cinfo.address_mode_u = cinfo.address_mode_v = cinfo.address_mode_w = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        cinfo.max_anisotropy = 1.0f;
        cinfo.compare_enable = VK_TRUE;
        cinfo.compare_op = VK_COMPARE_OP_LESS_OR_EQUAL;
        cinfo.max_lod = 0.0f;
        cascadeCompare = device.create_sampler(cinfo);
        const uint32_t white = ~0u;
        ImageInitialData init{&white, 0, 0};
        blank = device.create_image(ImageCreateInfo::immutable_2d_image(1, 1, VK_FORMAT_R8G8B8A8_UNORM), &init);
        {
            // DW5XL-DEBUG issue 105: the effect view's counters (bound to every effect pass, used only by the view)
            BufferCreateInfo info{};
            info.size = VCount * 4u;
            info.domain = BufferDomain::Device;
            info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            viewStats = device.create_buffer(info);
        }
        bindless.set_bindless_resource_type(BindlessResourceType::Image);
        bindless.reserve_max_resources_per_pool(64, 4096);
    }

    // An HD replacement for this texture when the pack has one (the same lookup paraLLEl-GS's textures use). Naming a
    // texture hashes its texels, so the answer is kept until the texture's own memory (or palette) changes.
    struct Replacement { uint64_t version = ~0ull; ImageHandle image; bool pbr = false; };
    struct PairHash
    {
        size_t operator()(const std::pair<uint64_t, uint64_t> &k) const { return size_t(k.first * 0x9E3779B97F4A7C15ull ^ k.second); }
    };
    std::unordered_map<std::pair<uint64_t, uint64_t>, Replacement, PairHash> replacements, shineMaps, pbrMaps, heightMaps;
    ReplacementMemo<ImageHandle> replacementMemo;   // issue 130 step 2: the last answer per kind while memory stays
    // clamp: the draw's CLAMP register. Region-clamped draws (menu text, icons, portraits) use replacements named after
    // their region, as PCSX2 names them; rect gets the texels the replacement covers. shine: the texture's shine map
    // (specular highlights) instead of its replacement.
    ImageHandle replacement(GSTextureReplacer *textures, uint64_t tex0, uint64_t texa, uint64_t clamp, uint32_t rect[4],
                            bool shine = false, bool wantPbr = false, bool *gotPbr = nullptr, bool height = false)
    {
        if (gotPbr) *gotPbr = false;
        if (!textures) return {};
        // issue 130 step 2: the same registers with no memory change since the last ask of this kind: the same answer
        using Memo = ReplacementMemo<ImageHandle>;
        const Memo::Kind kind = height ? Memo::Height : shine ? (wantPbr ? Memo::ShinePbr : Memo::Shine) : Memo::Plain;
        const uint64_t generation = textures->memory().generation();
        if (const Memo::Entry *m = replacementMemo.find(kind, textures, generation, tex0, texa, clamp))
        {
            std::memcpy(rect, m->rect, sizeof(m->rect));
            if (gotPbr) *gotPbr = m->pbr;
            return m->image;
        }
        const uint32_t psm = uint32_t((tex0 >> 20) & 0x3Fu), w = 1u << ((tex0 >> 26) & 0xFu), h = 1u << ((tex0 >> 30) & 0xFu);
        TextureRegion::fromClamp(tex0, clamp).rect(tex0, rect[0], rect[1], rect[2], rect[3]);
        const GSMemoryShadow &memory = textures->memory();
        const uint64_t version = memory.version(psm, uint32_t(tex0 & 0x3FFFu), uint32_t((tex0 >> 14) & 0x3Fu), w, h) +
                                 memory.version(uint32_t((tex0 >> 51) & 0xFu), uint32_t((tex0 >> 37) & 0x3FFFu), 1, 16, 16);
        auto &cache = height ? heightMaps : shine ? (wantPbr ? pbrMaps : shineMaps) : replacements;   // issue 118: pbrMaps: .pbr first; issue 126: heightMaps
        if (cache.size() > 8192) cache.clear();
        const uint64_t regionKey = (uint64_t(rect[0]) << 48) ^ (uint64_t(rect[1]) << 32) ^ (uint64_t(rect[2]) << 16) ^ rect[3];
        Replacement &r = cache[{tex0 ^ (regionKey * 0x9E3779B97F4A7C15ull), texa}];
        if (r.version == version)
        {
            if (gotPbr) *gotPbr = r.pbr;
            replacementMemo.store(kind, textures, generation, tex0, texa, clamp, rect, r.image, r.pbr);
            return r.image;
        }
        bool pending = false, isPbr = false;
        ImageHandle hd = height ? textures->lookupHeight(device, tex0, texa, clamp, rect[0], rect[1], rect[2], rect[3], pending)
                       : shine ? textures->lookupShine(device, tex0, texa, clamp, rect[0], rect[1], rect[2], rect[3], pending, wantPbr, &isPbr)
                               : textures->lookup(device, tex0, texa, clamp, rect[0], rect[1], rect[2], rect[3], pending);
        if (hd || !pending)   // while one is still loading, ask again
        {
            r.version = version;
            r.image = hd;
            r.pbr = isPbr && hd;
            replacementMemo.store(kind, textures, generation, tex0, texa, clamp, rect, hd, r.pbr);   // (not while loading)
        }
        if (gotPbr) *gotPbr = isPbr && hd;
        return hd;
    }

    // Issue 132: the draw program's pipelines built off the GS worker (gs_pipeline_gate.h). A key's first time: its
    // pipelines (with Z and without) are set on an empty command buffer over 1x1 stand-in images of the group's
    // formats (a compatible render pass), asked of the driver without compiling, and those it would have to compile
    // go to the gate's threads. The keys go to the keys file (pipeKeyFile; empty: none) for the next start.
    std::unique_ptr<ps2x::gs::PipelineGate> pipeGate;
    std::string pipeKeyFile;
    bool pipeWarmed = false;
    ImageHandle pipeColor, pipeDepth;
    static bool pipeTrace()   // DW5XL-DEBUG: [pipegate] lines (PS2X_STATS or PS2X_PIPELINE_TRACE=1)
    {
        static const bool on = [] {
            const char *a = std::getenv("PS2X_STATS"), *b = std::getenv("PS2X_PIPELINE_TRACE");
            return (a && *a && *a != '0') || (b && *b == '1');
        }();
        return on;
    }
    static bool pipeTraceMissing()   // DW5XL-DEBUG: PS2X_PIPELINE_TRACE=2
    {
        static const bool on = [] { const char *e = std::getenv("PS2X_PIPELINE_TRACE"); return e && *e == '2'; }();
        return on;
    }
    bool pipelinesReady(uint64_t key)
    {
        bool justNow = false;
        if (pipeGate && pipeGate->ready(key, &justNow))
        {
            if (justNow && pipeTrace())
            {
                const auto st = pipeGate->stats();
                std::fprintf(stderr, "[pipegate] key %016llx ready; built %llu of %llu, %.0f ms on the threads (longest %.0f), keys waiting %llu\n",
                             (unsigned long long)key, (unsigned long long)st.built, (unsigned long long)st.queued, double(st.buildNs) / 1e6,
                             double(st.maxNs) / 1e6, (unsigned long long)st.waiting);
            }
            return true;
        }
        if (!pipeWarmed)   // step 3: the keys met before, prepared at the first draw
        {
            pipeWarmed = true;
            if (!pipeKeyFile.empty())
            {
                const std::vector<uint64_t> keys = ps2x::gs::PipelineGate::readKeys(pipeKeyFile);
                size_t prepared = 0;
                for (uint64_t k : keys)
                    if (!(pipeGate && pipeGate->known(k)) && preparePipelines(k, false)) ++prepared;
                if (pipeTrace())
                {
                    const auto st = pipeGate ? pipeGate->stats() : ps2x::gs::PipelineGate::Stats{};
                    std::fprintf(stderr, "[pipegate] warm-up: %zu keys from %s, %llu ready at once, %llu pipelines to build\n",
                                 prepared, pipeKeyFile.c_str(), (unsigned long long)st.readyAtOnce, (unsigned long long)st.queued);
                }
            }
            if (pipeGate && pipeGate->ready(key)) return true;
        }
        if (pipeGate && pipeGate->known(key)) return false;   // still building
        preparePipelines(key, true);
        return pipeGate && pipeGate->ready(key);
    }
    bool preparePipelines(uint64_t key, bool remember)
    {
        PipeKey k;
        if (!PipeKey::unpack(key, k)) return false;
        if (!pipeGate)
        {
            const unsigned cores = std::max(1u, std::thread::hardware_concurrency());
            pipeGate = std::make_unique<ps2x::gs::PipelineGate>(std::clamp(cores / 4u, 1u, 4u));
        }
        if (!pipeColor)
        {
            ImageCreateInfo info = ImageCreateInfo::render_target(1, 1, pictureFormat());   // issue 148: as the pictures
            info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
            info.layout = ImageLayout::General;
            pipeColor = device.create_image(info);
            info = ImageCreateInfo::render_target(1, 1, VK_FORMAT_D32_SFLOAT);
            info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
            info.layout = ImageLayout::General;
            pipeDepth = device.create_image(info);
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<ps2x::gs::PipelineGate::Build> builds;
        CommandBufferHandle cmd = device.request_command_buffer();
        RenderPassInfo rp;
        rp.num_color_attachments = 1;
        rp.color_attachments[0] = &pipeColor->get_view();
        rp.depth_stencil = &pipeDepth->get_view();
        rp.render_area = {{0, 0}, {1, 1}};
        cmd->begin_render_pass(rp);
        // as the group's draws set it (flush)
        cmd->set_opaque_state();
        cmd->set_specialization_constant_mask(0);
        cmd->set_program(draw);
        cmd->set_primitive_topology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
        cmd->set_vertex_attrib(0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Vertex, pos));
        cmd->set_vertex_attrib(1, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(Vertex, color));
        cmd->set_vertex_attrib(2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Vertex, stqf));
        cmd->set_vertex_attrib(3, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Vertex, normal));
        cmd->set_vertex_attrib(4, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Vertex, view));
        cmd->set_cull_mode(VK_CULL_MODE_NONE);
        cmd->allocate_vertex_data(0, sizeof(Vertex), sizeof(Vertex));   // (the stride)
        Device *dev = &device;
        unsigned asked = 0;
        for (bool depth : {false, true})
            forEachDrawPass(k, [&](bool, bool writeRgb, bool writeAlpha, bool writeZ, bool second) {
                if (!setDrawPassState(*cmd, k, depth, writeRgb, writeAlpha, writeZ, second)) return;
                DeferredPipelineCompile compile;
                cmd->extract_pipeline_state(compile);
                ++asked;
                if (pipeTraceMissing())
                    std::fprintf(stderr, "[pipegate] prepare key %016llx depth %d rgb %d a %d z %d second %d hash %016llx\n", (unsigned long long)key,
                                 int(depth), int(writeRgb), int(writeAlpha), int(writeZ), int(second), (unsigned long long)compile.hash);
                if (compile.program->get_pipeline(compile.hash).pipeline != VK_NULL_HANDLE) return;
                for (const auto &b : builds) if (b.hash == compile.hash) return;
                // the driver's cache (no compile; on a miss nothing is built)
                if (CommandBuffer::build_graphics_pipeline(dev, compile, CommandBuffer::CompileMode::FailOnCompileRequired).pipeline != VK_NULL_HANDLE)
                    return;
                builds.push_back({compile.hash, [dev, compile] {
                    CommandBuffer::build_graphics_pipeline(dev, compile, CommandBuffer::CompileMode::AsyncThread);
                }});
            });
        cmd->end_render_pass();
        device.submit(cmd);
        const size_t queued = builds.size();
        pipeGate->begin(key, std::move(builds));
        if (remember) ps2x::gs::PipelineGate::appendKey(pipeKeyFile, key);
        if (pipeTrace())
            std::fprintf(stderr, "[pipegate] key %016llx: %u pipelines, %zu to build (%.2f ms here)\n", (unsigned long long)key,
                         asked, queued, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        return true;
    }

    // Issue 101 M3: SMAA over a picture (Granite's three passes: edges from luma, blending weights, neighbourhood
    // blending), at the picture's own resolution. The result goes to the picture's copy image, then back into the
    // picture; alpha and every pixel without blending weights keep their exact values (native_smaa_blend.frag).
    void smaa(CommandBuffer &cmd, Surface &s)
    {
        if (!smaaArea)
        {
            ImageInitialData area{areaTexBytes, 0, 0}, search{searchTexBytes, 0, 0};
            smaaArea = device.create_image(ImageCreateInfo::immutable_2d_image(AREATEX_WIDTH, AREATEX_HEIGHT, VK_FORMAT_R8G8_UNORM), &area);
            smaaSearch = device.create_image(ImageCreateInfo::immutable_2d_image(SEARCHTEX_WIDTH, SEARCHTEX_HEIGHT, VK_FORMAT_R8_UNORM), &search);
        }
        const auto target = [&](ImageHandle &image, VkFormat format) {
            if (image && image->get_width() == s.W && image->get_height() == s.H) return;
            ImageCreateInfo info{};
            info.width = s.W;
            info.height = s.H;
            info.format = format;
            info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
            info.layout = ImageLayout::General;
            image = device.create_image(info);
        };
        target(smaaEdges, VK_FORMAT_R8G8_UNORM);
        target(smaaWeights, VK_FORMAT_R8G8B8A8_UNORM);
        // (the edge and weight images have the picture's size: the shaders' coordinates are fractions of it)
        const float metrics[4] = {1.0f / float(s.W), 1.0f / float(s.H), float(s.W), float(s.H)};
        const auto pass = [&](const ImageView &out, Program *program, bool clear, const std::initializer_list<std::pair<const ImageView *, StockSampler>> &inputs) {
            RenderPassInfo rp;
            rp.num_color_attachments = 1;
            rp.color_attachments[0] = &out;
            rp.store_attachments = 1u;
            if (clear) rp.clear_attachments = 1u;
            else rp.load_attachments = 0u;
            rp.render_area = {{0, 0}, {s.W, s.H}};
            cmd.begin_render_pass(rp);
            cmd.set_opaque_state();
            cmd.set_specialization_constant_mask(0);
            cmd.set_program(program);
            cmd.set_cull_mode(VK_CULL_MODE_NONE);
            cmd.set_depth_test(false, false);
            cmd.set_primitive_topology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
            cmd.set_viewport({0.0f, 0.0f, float(s.W), float(s.H), 0.0f, 1.0f});
            cmd.set_scissor({{0, 0}, {s.W, s.H}});
            uint32_t binding = 0;
            for (const auto &[view, sampler] : inputs) cmd.set_texture(0, binding++, *view, sampler);
            cmd.push_constants(metrics, 0, sizeof(metrics));
            cmd.draw(3);
            cmd.end_render_pass();
            barrierAll(cmd);
        };
        barrierAll(cmd);
        pass(smaaEdges->get_view(), smaaEdge, true, {{&s.color->get_view(), StockSampler::LinearClamp}});
        pass(smaaWeights->get_view(), smaaWeight, true,
             {{&smaaEdges->get_view(), StockSampler::LinearClamp}, {&smaaArea->get_view(), StockSampler::LinearClamp},
              {&smaaSearch->get_view(), StockSampler::LinearClamp}});
        pass(s.copy->get_view(), smaaBlend, false,
             {{&s.color->get_view(), StockSampler::LinearClamp}, {&smaaWeights->get_view(), StockSampler::LinearClamp}});
        cmd.copy_image(*s.color, *s.copy);
        barrierAll(cmd);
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

NativeRenderer::NativeRenderer(Vulkan::Device &device)
    : m_impl(std::make_unique<Impl>(device)), m_taa(std::make_unique<NativeTaa>(device)),
      m_bloom(std::make_unique<NativeBloom>(device)), m_denoise(std::make_unique<NativeDenoise>(device))
{
}
void NativeRenderer::setPipelineKeyFile(const std::string &path) { m_impl->pipeKeyFile = path; }

NativeRenderer::~NativeRenderer()
{
    if (!m_viewReadbacks.empty()) collectViewStats(true);   // DW5XL-DEBUG issue 105: the last frames' counters
}

bool NativeRenderer::textureCache() { return textureCacheOn(); }
void NativeRenderer::setTextureCache(bool on) { g_textureCache.store(on ? 1 : 0, std::memory_order_relaxed); }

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

namespace
{
bool worldToViewFromScreen(const float screen[16], const native::Camera &cam, float out[3][4]);
// issue 123 steps 2-3: PS2X_WORLD_CACHE=0 leaves the world cache out (A/B: the ray-traced scene as before)
bool worldCacheOn()
{
    static const bool on = [] { const char *e = std::getenv("PS2X_WORLD_CACHE"); return !(e && e[0] == '0'); }();
    return on;
}
} // namespace

// Issue 123 step 1: the cameras the game's camera rebuild sent through the GS stream since the last shadow map. The
// newest is this frame's (the rebuild runs before the frame's draws); the one before it the last frame's, whose view
// the casters are in.
int NativeRenderer::takeFrameCameras(const native::Camera &cam, float motion[3][4])
{
    // The rebuild runs several times a frame, not always with the same matrix: the last one before the frame's first
    // character is the frame's camera; "before" is the one taken at the last frame's first character (the view the
    // casters were drawn in), never one of the rebuilds in between.
    native::Scene::FrameCamera fc;
    bool any = false;
    while (native::Scene::popFrameCamera(fc))
    {
        if (fc.camera != 0) continue;   // single player: camera 0 draws the battle
        if (std::memcmp(fc.screen, m_frameCameraScreen, sizeof(fc.screen)) == 0) continue;   // unchanged
        if (any) ++native::counters().cameraSkipped;   // changed again before the frame's first character
        std::memcpy(m_frameCameraScreen, fc.screen, sizeof(fc.screen));
        any = true;
    }
    if (!any)
    {
        if (!m_frameCameraValid) return -1;
        for (int r = 0; r < 3; ++r)   // the camera did not change: no motion
            for (int c = 0; c < 4; ++c) motion[r][c] = r == c ? 1.0f : 0.0f;
        return 0;
    }
    std::memcpy(m_frameCameraBefore, m_frameCamera, sizeof(m_frameCamera));
    m_frameCameraBeforeValid = m_frameCameraValid;
    m_frameCameraValid = worldToViewFromScreen(m_frameCameraScreen, cam, m_frameCamera);
    if (!m_frameCameraValid || !m_frameCameraBeforeValid || !viewMotion(m_frameCameraBefore, m_frameCamera, motion))
        return -1;
    return 1;
}

// Issue 123 step 3: shadow maps (RT shadows off): the ended frame's cached placements in range and out of its picture
// (buildings, trees, fences; not the ground, which casts nothing here either) join its casters in its view space, with
// their texels and cut-out rules, so a building or tree that left the picture keeps its shadow.
void NativeRenderer::addWorldCasters()
{
    if (!worldCacheOn() || !native::Scene::shadows() || native::Scene::rayTraced(native::Scene::RtShadows)) return;
    if (!m_frameCameraValid || m_frameCameraSeq != m_frameSeq || !(std::fabs(m_shadow.camera[0]) > 0.0f)) return;
    const uint64_t frame = m_frameSeq + 1u;
    if (m_worldPlacedFrame != frame) m_world.placeFrame(m_rtInstances, m_frameCamera, frame);
    m_worldPlacedFrame = frame;
    const float picture[4] = {m_shadow.camera[0], m_shadow.camera[1], m_shadow.camera[2] - m_shadow.ofx, m_shadow.camera[3] - m_shadow.ofy};
    const float rect[4] = {float(m_shadow.frame[0]), float(m_shadow.frame[1]), float(m_shadow.frame[2]), float(m_shadow.frame[3])};
    static const float s_range = [] { const char *e = std::getenv("PS2X_WORLD_RANGE"); return e ? float(std::atof(e)) : 9000.0f; }();
    std::vector<WorldCache::Instance> &unseen = m_rtWorldScratch;
    unseen.clear();
    m_world.unseen(m_frameCamera, picture, rect, s_range, frame, unseen);
    const std::vector<WorldCache::Model> &models = m_world.models();
    const std::vector<float> &arena = m_world.arenaVerts(), &arenaTexels = m_world.arenaTexels();
    const std::vector<WorldCache::State> &states = m_world.arenaStates();
    auto &n = native::counters();
    for (const WorldCache::Instance &in : unseen)
    {
        const WorldCache::Model &model = models[in.model];
        if (model.ground) continue;
        const size_t first = size_t(model.first) * 3u, count = size_t(model.triangles) * 3u;
        for (size_t v = first; v < first + count; ++v)
        {
            const float *p = &arena[v * 4u];
            float rule = 0.0f;
            const uint32_t state = uint32_t(p[3]);
            if (state != 0u)
            {
                CasterState cs;
                std::memcpy(&cs, states[state - 1u].words, sizeof(cs));
                if (!(cs.rule & 0x80000000u))   // a cut-out: its texture's alpha decides (as the drawn casters)
                {
                    if (m_casterStates.empty() || std::memcmp(&m_casterStates.back(), &cs, sizeof(cs)) != 0) m_casterStates.push_back(cs);
                    rule = float(m_casterStates.size());
                }
            }
            const float *m = &in.modelToView[0][0];
            m_casters.insert(m_casters.end(), {m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3], m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
                                               m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11], rule});
            m_casterTexels.insert(m_casterTexels.end(), {rule != 0.0f ? arenaTexels[v * 2u] : 0.0f, rule != 0.0f ? arenaTexels[v * 2u + 1u] : 0.0f});
        }
        n.worldCasterTriangles += model.triangles;
        ++n.worldCasterPieces;
    }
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
    m_shadow.view = int(native::Scene::effectView());
    m_shadow.groundPending = true;
    // Issue 123 step 1: this frame's camera from the game's camera rebuild, and its motion from the last frame's,
    // taken at every frame's first character whatever uses it (shadow maps here; the world cache later). Where
    // pieces of ground also give a motion, the two are compared (counters; not with the frame queue).
    {
        const int byCamera = takeFrameCameras(mesh.camera, m_cameraMotion);
        m_cameraMotionValid = byCamera >= 0;
        if (m_frameCameraValid) m_frameCameraSeq = m_frameSeq;   // issue 123 steps 2-3: this frame's camera is known
        auto &n = native::counters();
        if (byCamera >= 0)
        {
            ++(byCamera == 1 ? n.cameraUsed : n.cameraSame);
            float pieces[3][4];
            if (!m_shadowFromThisFrame && native::frameMotion(m_piecesBefore, m_pieces, pieces) == native::MotionResult::Found)
            {
                if (sameMotion(pieces, m_cameraMotion)) ++n.cameraAgree;
                else if (m_lastCameraMotionValid && sameMotion(pieces, m_lastCameraMotion)) ++n.cameraAgreeLag1;
                else ++n.cameraDisagree;
            }
            std::memcpy(m_lastCameraMotion, m_cameraMotion, sizeof(m_cameraMotion));
            m_lastCameraMotionValid = true;
        }
        else
        {
            ++n.cameraNone;
            m_lastCameraMotionValid = false;
        }
    }
    if (!shadows) return;
    if (gpuTimes()) noteShadowLight(mesh);   // DW5XL-DEBUG issue 110 step 0
    float L[3];
    shadowLight(mesh, L);   // issue 110 step 2
    const float ll = std::sqrt(L[0] * L[0] + L[1] * L[1] + L[2] * L[2]);
    if (!(ll > 1e-6f)) return;
    const float d[3] = {-L[0] / ll, -L[1] / ll, -L[2] / ll};   // the way the light travels
    const float a[3] = {std::fabs(d[1]) < 0.9f ? 0.0f : 1.0f, std::fabs(d[1]) < 0.9f ? 1.0f : 0.0f, 0.0f};
    float u[3] = {a[1] * d[2] - a[2] * d[1], a[2] * d[0] - a[0] * d[2], a[0] * d[1] - a[1] * d[0]};
    const float ul = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    for (float &x : u) x /= ul;
    const float v[3] = {d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]};
    // A2 step 2: the casters are the last frame's, in its view space. The camera moves between frames (the battle
    // camera follows the player all the time), so they are moved into this frame's view first; otherwise the shadows
    // sit where the soldiers were on the screen a frame ago and shake against the ground (owner, 2026-12-15).
    // Issue 103 step 1: a collected frame's casters are its own: nothing to move. Frames not collected whole (other
    // screens, or a collection ended early) keep the A2 step 2 correction.
    float motion[3][4] = {};
    bool moved = false;
    if (m_shadowFromThisFrame)
        ++native::counters().shadowsFromThisFrame;
    else
    {
        const native::MotionResult found = native::frameMotion(m_piecesBefore, m_pieces, motion);
        ++native::counters().shadowMotion[size_t(found)];
        moved = found == native::MotionResult::Found;
        // Issue 123 step 1: the camera's own motion (taken at the top), exact and present on every frame; the pieces
        // of ground need the same piece in both frames
        if (m_cameraMotionValid)
        {
            std::memcpy(motion, m_cameraMotion, sizeof(motion));
            moved = true;
        }
        if (moved)
        {
            for (size_t i = 0; i + 4 <= m_shadowCasters.size(); i += 4)
            {
                float *p = &m_shadowCasters[i];
                const float x = p[0], y = p[1], z = p[2];
                for (int r = 0; r < 3; ++r) p[r] = motion[r][0] * x + motion[r][1] * y + motion[r][2] * z + motion[r][3];
            }
            // the reach follows: the farthest character moved with the camera too (its depth changes by the
            // camera's move along the view direction at most)
            // (no local named "far": windows.h defines far and near as macros)
            m_shadowCharactersFar += std::fabs(motion[2][3]);
        }
    }
    // Issue 106: SHADOW QUALITY MEDIUM and up: cascades over the whole near view instead of one map near the
    // characters (gs_native_shadows.cpp); LOW: the single map below, unchanged
    updateShadowAnchor(moved, motion);
    const int quality = native::Scene::shadowQuality();
    if (quality >= 2)
    {
        buildCascades(mesh, quality);
        return;
    }
    // Phase 3: the casters near the characters (up to half as far again as the farthest of them) make the map, so
    // its resolution stays on what is around the soldiers; farther buildings and trees cast no shadow.
    const float reach = std::max(m_shadowCharactersFar * 1.5f, 1.0f);
    m_shadowDraw.clear();
    m_shadowDrawTexels.clear();
    for (size_t i = 0; i + 12 <= m_shadowCasters.size(); i += 12)
    {
        const float *t = &m_shadowCasters[i];
        bool inReach = true;
        for (int k = 0; k < 3; ++k) inReach = inReach && t[4 * k + 2] > 1e-3f && t[4 * k + 2] <= reach;
        if (inReach)
        {
            m_shadowDraw.insert(m_shadowDraw.end(), t, t + 12);
            const float *uv = m_shadowCasterTexels.data() + i / 2u;   // issue 110 step 1: 2 floats per vertex
            m_shadowDrawTexels.insert(m_shadowDrawTexels.end(), uv, uv + 6);
        }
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
    {
        // issue 106: [native:shadow] (LOW: one map; its texel in view units, casters drawn and left out)
        auto &n = native::counters();
        n.shadowLevel = 1u;
        n.shadowCascades = 1u;
        n.shadowTexel[0] = std::max(hu, hv) * 2.0f / float(kShadowSize);
        n.shadowCasters[0] = m_shadowDraw.size() / 12u;
        n.shadowLeftOut += (m_shadowCasters.size() - m_shadowDraw.size()) / 12u;
    }
}

// Issue 106: the space the cascades' texels snap in, fixed in the world (see the header)
void NativeRenderer::updateShadowAnchor(bool moved, const float motion[3][4])
{
    if (m_anchorValid && m_anchorSeq == m_frameSeq) return;   // set for this frame already
    const bool lastFrame = m_anchorValid && m_anchorSeq + 1u == m_frameSeq;
    if (m_shadowFromThisFrame && m_worldValid)
    {
        std::memcpy(m_anchorToView, m_worldToView, sizeof(m_anchorToView));
        m_anchorKind = 0;
    }
    else if (moved && lastFrame)
    {
        // last frame's view -> this frame's (the camera's motion) after the anchor -> last frame's view
        float a[3][4];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c)
                a[r][c] = motion[r][0] * m_anchorToView[0][c] + motion[r][1] * m_anchorToView[1][c] +
                          motion[r][2] * m_anchorToView[2][c] + (c == 3 ? motion[r][3] : 0.0f);
        std::memcpy(m_anchorToView, a, sizeof(a));
        m_anchorKind = 1;
    }
    else
    {
        // no record and no motion from the last frame: this frame's view becomes the fixed space (the frame queue off:
        // later frames carry it along by the camera's motion)
        std::memset(m_anchorToView, 0, sizeof(m_anchorToView));
        m_anchorToView[0][0] = m_anchorToView[1][1] = m_anchorToView[2][2] = 1.0f;
        m_anchorKind = 2;
    }
    m_anchorValid = true;
    m_anchorSeq = m_frameSeq;
}

void NativeRenderer::buildCascades(const native::Batch &mesh, int quality)
{
    shadows::Level level = shadows::level(quality);
    // the atlas holds 2 maps per row: never wider than the device allows
    const uint32_t most = m_impl->device.get_gpu_properties().limits.maxImageDimension2D;
    while (level.size > 512u && level.size * 2u > most) level.size /= 2u;
    shadows::Input in;
    in.casters = m_shadowCasters.data();
    in.floats = m_shadowCasters.size();
    shadowLight(mesh, in.light);   // issue 110 step 2
    in.view.fx = m_shadow.camera[0]; in.view.fy = m_shadow.camera[1];
    in.view.cx = m_shadow.camera[2]; in.view.cy = m_shadow.camera[3];
    in.view.ofx = m_shadow.ofx; in.view.ofy = m_shadow.ofy;
    in.view.x0 = float(m_shadow.frame[0]); in.view.y0 = float(m_shadow.frame[1]);
    in.view.x1 = float(m_shadow.frame[2] + 1); in.view.y1 = float(m_shadow.frame[3] + 1);
    in.anchorToView = m_anchorValid ? m_anchorToView : nullptr;
    in.countMissed = gpuTimes();   // the left-out count only feeds [native:shadow] (PS2X_STATS)
    if (gpuTimes()) noteShadowLight(mesh);
    // Issue 109 step 6: the build runs on a helper thread while this frame's draws are taken; the flush that draws the
    // maps takes its result (finishCascades). The draws queued meanwhile are told now that there are maps: the same
    // checks the build makes first. (When none of the casters falls in a map the build finds that later: before, the
    // frame then had no shadows at all; now its maps are empty, so everything reads as lit -- the same picture.)
    if (!shadows::canBuild(in, level)) return;
    m_cascadeQuality = quality;
    m_cascadeBuilder.start(std::move(m_shadowCasters), in, level);
    m_shadow.cascades = std::min(level.cascades, shadows::kMaxCascades);
    m_shadow.valid = true;
}

void NativeRenderer::finishCascades()
{
    if (!m_cascadeBuilder.pending()) return;
    ps2x::waittimes::PhaseScope wait(ps2x::waittimes::ShadowSetup);   // DW5XL-DEBUG issue 109: what the worker waits
    m_cascadeBuilder.finish(m_cascades, m_shadowCasters);
    auto &n = native::counters();
    const int quality = m_cascadeQuality;
    n.shadowLevel = uint32_t(quality);
    n.shadowCascades = uint32_t(m_cascades.count);
    for (int i = 0; i < m_cascades.count; ++i)
    {
        n.shadowTexel[i] = m_cascades.cascade[i].texel;
        n.shadowCasters[i] = m_cascades.cascade[i].triangles;
    }
    n.shadowLeftOut += m_cascades.leftOut;
    n.shadowBeyond += m_cascades.beyond;
    ++n.shadowSnap[m_anchorValid ? m_anchorKind : 2];
}

// Issue 110 step 1: the shadow maps' texel coordinates (vertex binding 1) and cut-out rules (storage, binding 1);
// never empty buffers
static void shadowCasterBuffers(Device &device, const std::vector<float> &texelList,
                                const std::vector<NativeRenderer::CasterState> &stateList, BufferHandle &texels, BufferHandle &states)
{
    BufferCreateInfo t{};
    t.size = std::max<size_t>(texelList.size(), 2u) * sizeof(float);
    t.domain = BufferDomain::Host;
    t.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    texels = device.create_buffer(t, texelList.empty() ? nullptr : texelList.data());
    BufferCreateInfo s{};
    s.size = std::max<size_t>(stateList.size(), 1u) * sizeof(NativeRenderer::CasterState);
    s.domain = BufferDomain::Host;
    s.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    states = device.create_buffer(s, stateList.empty() ? nullptr : stateList.data());
}

// Issue 106: the cascades' maps: every cascade's casters from the light into its tile of the atlas
void NativeRenderer::drawCascadeMaps(CommandBuffer &cmd, const void *nativePass)
{
    Impl &impl = *m_impl;
    const auto &pass = *static_cast<const ParallelGS::GSInterface::NativePass *>(nativePass);
    const uint32_t size = m_cascades.size;
    impl.ensureCascadeAtlas(uint32_t(m_cascades.count), size);
    // issue 109 step 6: every caster once, and each cascade's triangles as numbers into them
    BufferCreateInfo binfo{};
    binfo.size = std::max<size_t>(m_shadowCasters.size(), 4u) * sizeof(float);
    binfo.domain = BufferDomain::Host;
    binfo.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    BufferHandle casters = impl.device.create_buffer(binfo, m_shadowCasters.empty() ? nullptr : m_shadowCasters.data());
    BufferHandle texels, states;
    shadowCasterBuffers(impl.device, m_shadowCasterTexels, m_shadowCasterStates, texels, states);
    BufferCreateInfo iinfo{};
    iinfo.size = std::max<size_t>(m_cascades.indices.size(), 1u) * sizeof(uint32_t);
    iinfo.domain = BufferDomain::Host;
    iinfo.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    BufferHandle indices = impl.device.create_buffer(iinfo, m_cascades.indices.empty() ? nullptr : m_cascades.indices.data());
    RenderPassInfo rp;
    rp.num_color_attachments = 0;
    rp.depth_stencil = &impl.cascadeAtlas->get_view();
    rp.op_flags = RENDER_PASS_OP_CLEAR_DEPTH_STENCIL_BIT | RENDER_PASS_OP_STORE_DEPTH_STENCIL_BIT;
    rp.clear_depth_stencil = {1.0f, 0};
    rp.render_area = {{0, 0}, {impl.cascadeAtlas->get_width(), impl.cascadeAtlas->get_height()}};
    cmd.begin_render_pass(rp);
    cmd.set_opaque_state();
    cmd.set_specialization_constant_mask(0);
    cmd.set_program(impl.shadowDraw);
    cmd.set_cull_mode(VK_CULL_MODE_NONE);
    cmd.set_depth_test(true, true);
    cmd.set_depth_compare(VK_COMPARE_OP_LESS_OR_EQUAL);
    // slope-scaled bias (Granite's directional shadows: 4 and 3, here for depth increasing away from the light):
    // a surface facing the light at a slant does not shadow itself across the filter's width
    cmd.set_depth_bias(true);
    cmd.set_depth_bias(4.0f, 3.0f);
    cmd.set_primitive_topology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    cmd.set_vertex_binding(0, *casters, 0, 16);
    cmd.set_vertex_attrib(0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0);
    cmd.set_vertex_binding(1, *texels, 0, 8);   // issue 110 step 1
    cmd.set_vertex_attrib(1, 1, VK_FORMAT_R32G32_SFLOAT, 0);
    cmd.set_storage_buffer(0, 0, *pass.vram);
    cmd.set_storage_buffer(0, 1, *states);
    const uint32_t vramWords = uint32_t(pass.vram_size / 4u);
    cmd.push_constants(&vramWords, 48, 4);
    cmd.set_index_buffer(*indices, 0, VK_INDEX_TYPE_UINT32);
    for (int i = 0; i < m_cascades.count; ++i)
    {
        const shadows::Cascade &c = m_cascades.cascade[i];
        if (!c.triangles) continue;
        const float x = float((uint32_t(i) % 2u) * size), y = float((uint32_t(i) / 2u) * size);
        cmd.set_viewport({x, y, float(size), float(size), 0.0f, 1.0f});
        cmd.set_scissor({{int32_t(x), int32_t(y)}, {size, size}});
        cmd.push_constants(c.rows, 0, sizeof(c.rows));
        cmd.draw_indexed(c.triangles * 3u, 1u, c.first * 3u, 0, 0u);
    }
    cmd.end_render_pass();
    Impl::barrierAll(cmd);
    auto &n = native::counters();
    ++n.shadowMaps;
    const uint64_t tris = m_cascades.indices.size() / 3u;
    if (tris < n.shadowCastersMin.load()) n.shadowCastersMin = tris;
    if (tris > n.shadowCastersMax.load()) n.shadowCastersMax = tris;
}

// Issue 106: the cascades' part of the shadow block (native_shadow_cascades.h, after rows and params)
void NativeRenderer::cascadeBlock(float *b) const
{
    if (!m_shadow.valid || m_shadow.cascades <= 0) return;   // zeros: LOW's map (or none)
    const shadows::Result &r = m_cascades;
    const float cols = r.count > 1 ? 2.0f : 1.0f, rows = float((r.count + 1) / 2);
    b[0] = float(r.count);
    b[1] = shadows::kBlend;
    b[2] = shadows::kFade;
    float *start = b + 4, *end = b + 8, *crows = b + 12, *bias = b + 60, *tile = b + 76;
    for (int i = 0; i < r.count; ++i)
    {
        const shadows::Cascade &c = r.cascade[i];
        start[i] = c.start;
        end[i] = c.end;
        std::memcpy(crows + 12 * i, c.rows, sizeof(c.rows));
        // depth biases in view units, from the texel's size (a texel's slant); at least phase 3's 2 and 6 units
        bias[4 * i + 0] = std::max(2.0f, 1.0f * c.texel) / c.range;
        bias[4 * i + 1] = std::max(6.0f, 2.5f * c.texel) / c.range;
        bias[4 * i + 2] = 1.0f / (float(r.size) * std::max(cols, rows));   // one texel of the atlas in uv (square atlas)
        tile[4 * i + 0] = float(i % 2) / cols;
        tile[4 * i + 1] = float(i / 2) / rows;
        tile[4 * i + 2] = 1.0f / cols;
        tile[4 * i + 3] = 1.0f / rows;
    }
}

namespace
{
// Issue 103 step 1: world-to-view rows from the game's screen matrix (column-major, as the game keeps it: column c
// at [4c .. 4c+3]) and the batches' projection (screen X = fx x/z + cx, Y = fy y/z + cy, Z = za + zb/z): the screen
// matrix is that projection after a rigid view. false when it does not split so (not rigid, not that projection).
bool worldToViewFromScreen(const float screen[16], const native::Camera &cam, float out[3][4])
{
    if (!(std::fabs(cam.fx) > 1e-6f) || !(std::fabs(cam.fy) > 1e-6f) || !(std::fabs(cam.zb) > 1e-9f)) return false;
    float S[4][4];   // S[row][column]
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) S[r][c] = screen[4 * c + r];
    float check[4];
    for (int c = 0; c < 4; ++c)
    {
        const float z = S[3][c];
        out[0][c] = (S[0][c] - cam.cx * z) / cam.fx;
        out[1][c] = (S[1][c] - cam.cy * z) / cam.fy;
        out[2][c] = z;
        check[c] = (S[2][c] - cam.za * z) / cam.zb;   // the projection's w row: must be (0, 0, 0, 1)
    }
    const float size = std::max({std::fabs(out[0][3]), std::fabs(out[1][3]), std::fabs(out[2][3]), 1.0f});
    if (!(std::fabs(check[0]) < 1e-3f && std::fabs(check[1]) < 1e-3f && std::fabs(check[2]) < 1e-3f &&
          std::fabs(check[3] - 1.0f) < 1e-3f * size))
        return false;
    // rigid: rows orthogonal and of one length
    float n[3];
    for (int r = 0; r < 3; ++r) n[r] = std::sqrt(out[r][0] * out[r][0] + out[r][1] * out[r][1] + out[r][2] * out[r][2]);
    if (!(n[0] > 1e-6f)) return false;
    for (int r = 0; r < 3; ++r)
    {
        if (!(std::fabs(n[r] - n[0]) <= 1e-3f * n[0])) return false;
        const int q = (r + 1) % 3;
        const float dot = out[r][0] * out[q][0] + out[r][1] * out[q][1] + out[r][2] * out[q][2];
        if (!(std::fabs(dot) <= 1e-3f * n[r] * n[q])) return false;
    }
    return true;
}
} // namespace

bool worldToViewFromScreenForTest(const float screen[16], const native::Camera &cam, float out[3][4])
{
    return worldToViewFromScreen(screen, cam, out);
}

// Issue 110 step 2 (SHADOW ANGLE): the light the shadow maps are drawn from: the game's character light, raised to the
// setting's least angle above the ground (world up: -y, the game's y points down; issue 110 step 0) with its compass
// direction kept. Without the frame record's camera (or with GAME) the game's light as it is.
void NativeRenderer::shadowLight(const native::Batch &mesh, float out[3]) const
{
    for (int k = 0; k < 3; ++k) out[k] = mesh.light[k];
    const int degrees = native::Scene::shadowAngle();
    float rows[3][4];
    if (degrees <= 0 || !m_gameFrame.id || !worldToViewFromScreen(m_gameFrame.screen, mesh.camera, rows)) return;
    float up[3] = {-rows[0][1], -rows[1][1], -rows[2][1]};
    const float len = std::sqrt(up[0] * up[0] + up[1] * up[1] + up[2] * up[2]);
    if (!(len > 1e-9f)) return;
    for (float &v : up) v /= len;
    const float game[3] = {mesh.light[0], mesh.light[1], mesh.light[2]};
    shadows::steepenLight(game, up, float(degrees), out);
}

void NativeRenderer::sunLight(const native::Batch &mesh, float out[3]) const
{
    if (mesh.light[0] == 0.0f && mesh.light[1] == 0.0f && mesh.light[2] == 0.0f)
    {
        for (int k = 0; k < 3; ++k) out[k] = 0.0f;
        return;
    }
    const float key[9] = {mesh.light[0], mesh.light[1], mesh.light[2], mesh.camera.fx, mesh.camera.fy, mesh.camera.cx,
                          mesh.camera.cy, mesh.camera.za, mesh.camera.zb};
    if (std::memcmp(key, m_sunKey, sizeof(key)) != 0 || m_sunFrame != m_gameFrame.id)
    {
        shadowLight(mesh, m_sun);
        // the shading's N.L wants the game light's length (unit in practice): the raised one scaled to it
        const float g = std::sqrt(mesh.light[0] * mesh.light[0] + mesh.light[1] * mesh.light[1] + mesh.light[2] * mesh.light[2]);
        const float s = std::sqrt(m_sun[0] * m_sun[0] + m_sun[1] * m_sun[1] + m_sun[2] * m_sun[2]);
        if (s > 1e-9f) for (float &v : m_sun) v *= g / s;
        else for (int k = 0; k < 3; ++k) m_sun[k] = mesh.light[k];
        std::memcpy(m_sunKey, key, sizeof(key));
        m_sunFrame = m_gameFrame.id;
    }
    for (int k = 0; k < 3; ++k) out[k] = m_sun[k];
}

// DW5XL-DEBUG issue 110 step 0: the shadow light (view space, towards the light) in world coordinates, from the frame
// record's camera, for [native:shadow]
void NativeRenderer::noteShadowLight(const native::Batch &mesh)
{
    auto &n = native::counters();
    float rows[3][4];
    if (!m_gameFrame.id || !worldToViewFromScreen(m_gameFrame.screen, mesh.camera, rows))
    {
        n.shadowLightKnown = 0u;
        return;
    }
    float w[3] = {};
    for (int c = 0; c < 3; ++c)
        for (int r = 0; r < 3; ++r) w[c] += rows[r][c] * mesh.light[r];
    const float len = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    if (!(len > 1e-6f)) { n.shadowLightKnown = 0u; return; }
    for (int c = 0; c < 3; ++c) n.shadowLightWorld[c] = int32_t(std::lround(w[c] / len * 1000.0f));
    n.shadowLightKnown = 1u;
}

bool blendSetupForTest(uint64_t alpha, bool &blend, bool &writeColor, VkBlendFactor &src, VkBlendFactor &dst, VkBlendOp &op)
{
    const BlendSetup b = blendSetup(alpha);
    blend = b.blend; writeColor = b.writeColor; src = b.src; dst = b.dst; op = b.op;
    return b.ok;
}

void NativeRenderer::beginCollectedFrame(const GSGameFrame &frame, const std::vector<const GSNativeDraw *> &meshes)
{
    auto &n = native::counters();
    m_collected = true;
    m_collectedStart = true;
    // this frame's casters, as the queued draws would collect them (natively drawn batches other than the ground)
    m_frameCasters.clear();
    m_frameCasterTexels.clear();
    m_frameCharactersFar = 0;
    const native::Batch *first = nullptr;
    const native::Batch *ground = nullptr;
    for (const GSNativeDraw *draw : meshes)
    {
        const native::Batch *mesh = draw ? draw->mesh.get() : nullptr;
        if (!mesh || draw->meshIndex.size() != draw->triangles.size()) continue;
        if (!first && mesh->camera.fx != 0.0f) first = mesh;
        if (!ground && mesh->kind == native::Kind::Terrain && mesh->modelKey) ground = mesh;
        if (!native::Scene::shadows() || mesh->kind == native::Kind::Terrain) continue;
        for (const auto &tri : draw->meshIndex)
            for (uint16_t k : tri)
            {
                if (k >= mesh->vertices.size()) continue;
                const float *p = mesh->vertices[k].pos;
                m_frameCasters.insert(m_frameCasters.end(), {p[0], p[1], p[2], 0.0f});   // issue 110: solid (no texels here)
                m_frameCasterTexels.insert(m_frameCasterTexels.end(), {0.0f, 0.0f});
                if (mesh->kind == native::Kind::Character) m_frameCharactersFar = std::max(m_frameCharactersFar, p[2]);
            }
    }
    // the camera from the game's record: world-to-view, checked against the batches' projection; a piece of ground
    // drawn in world coordinates (its model-to-view equal to world-to-view) is counted too
    std::memcpy(m_previousWorldToView, m_worldToView, sizeof(m_worldToView));
    m_previousWorldValid = m_worldValid;
    m_worldValid = first && worldToViewFromScreen(frame.screen, first->camera, m_worldToView);
    ++(m_worldValid ? n.worldFromRecord : n.worldNotFromRecord);
    if (m_worldValid && ground)
    {
        bool same = true;
        for (int r = 0; r < 3 && same; ++r)
            for (int c = 0; c < 4 && same; ++c)
                same = std::fabs(ground->modelToView[r][c] - m_worldToView[r][c]) <=
                       1e-3f * std::max(1.0f, std::fabs(m_worldToView[r][c]));
        ++(same ? n.groundInWorld : n.groundNotInWorld);
    }
}

void NativeRenderer::endCollectedFrame()
{
    m_collected = false;
    m_collectedStart = false;
}

namespace
{
// The VRAM pages (8 KB each, 512 of them) a rectangle of a buffer covers. base in blocks (256 bytes), width in
// 64-pixel units, PS2 pixel format; conservative (a base inside a page also marks the page after each one).
void markPages(std::bitset<512> &pages, uint32_t base, uint32_t bw, uint32_t psm, uint32_t x0, uint32_t y0, uint32_t w, uint32_t h)
{
    uint32_t pw = 64, ph = 32;   // 32- and 24-bit formats
    switch (psm & 0x3Fu)
    {
    case 0x02: case 0x0A: case 0x32: case 0x3A: ph = 64; break;   // 16-bit
    case 0x13: pw = 128; ph = 64; break;                           // 8-bit
    case 0x14: pw = 128; ph = 128; break;                          // 4-bit
    default: break;
    }
    if (!w || !h) return;
    const uint32_t stride = std::max<uint32_t>(bw * 64u / pw, 1u);
    const uint32_t first = base / 32u, spill = (base % 32u) ? 1u : 0u;
    const uint32_t px0 = x0 / pw, px1 = std::min((x0 + w - 1u) / pw, stride - 1u), py0 = y0 / ph, py1 = (y0 + h - 1u) / ph;
    if (py1 - py0 >= 512u) { pages.set(); return; }
    for (uint32_t py = py0; py <= py1; ++py)
        for (uint32_t px = px0; px <= px1; ++px)
            for (uint32_t k = 0; k <= spill; ++k)
                pages.set((first + py * stride + px + k) & 511u);
}
} // namespace

// DW5XL-DEBUG issue 103 step 4: the census of draws that read back what was drawn (see the header).
namespace
{
// Issue 142 (one depth): a pass that reads the depth picture as Z = za + zb / depth is handed za 0, zb 2^32 (the
// picture holds 1 / depth, read as Z / 2^32)
void pictureDepthCamera(float &za, float &zb, bool known)
{
    if (native::Scene::oneDepth() && known) { za = 0.0f; zb = 4294967296.0f; }
}
int pictureReadTraceLevel()   // 1: draws that read back; 2: every draw too ([picread:draw])
{
    static const int level = [] { const char *v = std::getenv("PS2X_PICTURE_READ_TRACE"); return v && *v ? std::atoi(v) : 0; }();
    return level;
}
bool pictureReadTrace() { return pictureReadTraceLevel() > 0; }
const char *primName(GSPrimType t)
{
    switch (t)
    {
    case GS_PRIM_POINT: return "point";
    case GS_PRIM_LINE: case GS_PRIM_LINESTRIP: return "line";
    case GS_PRIM_TRIANGLE: return "tri";
    case GS_PRIM_TRISTRIP: return "strip";
    case GS_PRIM_TRIFAN: return "fan";
    case GS_PRIM_SPRITE: return "sprite";
    default: return "?";
    }
}
} // namespace

void NativeRenderer::traceDraw(const GSContext &c, const GSDrawState &s, const native::Batch *mesh,
                               const GSPrimitiveBatch *prims, size_t count, const std::bitset<512> &texPages, bool readsPicture, const int32_t rect[4], bool writesColor,
                               bool writesZ, uint32_t fpsm, uint32_t zpsm)
{
    if (!pictureReadTrace()) return;
    const uint32_t index = ++m_traceDraws;
    if (mesh)
    {
        m_traceLast3D = index;
        if (mesh->kind == native::Kind::Character && !m_traceFirstCharacter) m_traceFirstCharacter = index;
    }
    // the texture coordinates the draw spans (texels) and its first vertex's Z and colour, for both lines
    double u0 = 1e30, v0 = 1e30, u1 = -1e30, v1 = -1e30;
    if (s.prim.tme)
        for (size_t i = 0; i < count; ++i)
            for (uint32_t q = 0; q < prims[i].vertexCount; ++q)
            {
                const GSVertex &pv = prims[i].vertices[q];
                const double u = s.prim.fst ? pv.u / 16.0 : pv.q > 0.0f ? double(pv.s) / pv.q * (1u << c.tex0.tw) : 0.0;
                const double v = s.prim.fst ? pv.v / 16.0 : pv.q > 0.0f ? double(pv.t) / pv.q * (1u << c.tex0.th) : 0.0;
                u0 = std::min(u0, u); u1 = std::max(u1, u); v0 = std::min(v0, v); v1 = std::max(v1, v);
            }
    const GSVertex &first = prims[0].vertices[0];
    // DW5XL-DEBUG PS2X_PICTURE_READ_TRACE_EVERY=N: the per-draw lines of every Nth frame only (issue 142's census)
    static const uint64_t every = [] { const char *v = std::getenv("PS2X_PICTURE_READ_TRACE_EVERY"); return v && std::atoi(v) > 0 ? uint64_t(std::atoi(v)) : 1ull; }();
    if (pictureReadTraceLevel() >= 2 && m_traceFrame % every == 0u)
        std::fprintf(stderr, "[picread:draw] frame=%llu draw=%u kind=%d prim=%s n=%zu tme=%d tex=%u/%u/%02x fb=%u/%02x test=%llx z=%u "
                     "abe=%d alpha=%llx rect=%d,%d-%d,%d fst=%d vz=%u za=%.2f zb=%.1f layout=%d zbp=%u\n",
                     (unsigned long long)m_traceFrame, index, mesh ? int(mesh->kind) : -1, primName(s.prim.type), count,
                     int(s.prim.tme), c.tex0.tbp0, c.tex0.tbw, unsigned(c.tex0.psm & 0x3Fu), c.frame.fbp * 32u, fpsm,
                     (unsigned long long)c.test, writesZ ? c.zbuf.zbp * 32u : 0u, int(s.prim.abe),
                     (unsigned long long)(c.alpha & 0xFFull) | ((unsigned long long)((c.alpha >> 32) & 0xFFu) << 8),
                     rect[0], rect[1], rect[2], rect[3], int(s.prim.fst), unsigned(first.z), mesh ? mesh->camera.za : 0.0f,
                     mesh ? mesh->camera.zb : 0.0f, mesh ? int(mesh->groundLayout) : -1, c.zbuf.zbp * 32u);
    if (s.prim.tme)
    {
        // which buffers drawn before does the texture lie on? (Z before colour: a Z read is the rarer, decisive case)
        for (const TraceBuffer &b : m_traceBuffers)
        {
            if (!(b.pages & texPages).any()) continue;
            const bool thisFrame = b.frame == m_traceFrame;
            const uint32_t psm = c.tex0.psm & 0x3Fu, tw = 1u << c.tex0.tw, th = 1u << c.tex0.th;
            const char *kind = b.z ? "z" : b.base == m_sceneFbp * 32u ? "scene" : "offscreen";
            const bool full = rect[0] <= c.scissor.x0 && rect[1] <= c.scissor.y0 && rect[2] >= int32_t(c.scissor.x1) &&
                              rect[3] >= int32_t(c.scissor.y1);
            const char *where = !m_traceFirstCharacter ? "before-characters" : index > m_traceLast3D ? "after-3d" : "among-3d";
            ++m_traceReads;
            std::fprintf(stderr,
                         "[picread] frame=%llu draw=%u buf=%s:%u/%u/%02x %s tex=%u/%u/%02x %ux%u exact=%d native=%d "
                         "prim=%s n=%zu rect=%d,%d-%d,%d full=%d abe=%d alpha=%llx ate=%d/%u/%u fb=%u/%u/%02x z=%u writesScene=%d "
                         "writesZ=%d where=%s mesh=%d test=%llx vz=%u rgba=%u,%u,%u,%u uv=%.1f,%.1f-%.1f,%.1f fbmsk=%x y=%.2f..%.2f ofy=%.2f\n",
                         (unsigned long long)m_traceFrame, index, kind, b.base, b.fbw, b.psm, thisFrame ? "this-frame" : "earlier-frame",
                         c.tex0.tbp0, c.tex0.tbw, psm, tw, th, int(c.tex0.tbp0 == b.base && c.tex0.tbw == b.fbw),
                         int(readsPicture), primName(s.prim.type), count, rect[0], rect[1], rect[2], rect[3], int(full),
                         int(s.prim.abe), (unsigned long long)(c.alpha & 0xFFull) | ((unsigned long long)((c.alpha >> 32) & 0xFFu) << 8),
                         int(c.test & 1u), unsigned((c.test >> 1) & 7u), unsigned((c.test >> 4) & 0xFFu),
                         c.frame.fbp * 32u, c.frame.fbw, fpsm, unsigned(writesZ ? c.zbuf.zbp : 0u),
                         int(writesColor && c.frame.fbp == m_sceneFbp), int(writesZ), where, int(mesh != nullptr),
                         (unsigned long long)c.test, unsigned(first.z), unsigned(first.r), unsigned(first.g), unsigned(first.b),
                         unsigned(first.a), u0, v0, u1, v1, unsigned(c.frame.fbmsk), first.y,
                         prims[0].vertexCount > 1 ? prims[0].vertices[prims[0].vertexCount - 1].y : first.y, c.xyoffset.ofy / 16.0);
            break;   // one line per draw: the first buffer found
        }
    }
    // this draw's own outputs become buffers that later draws may read
    if (writesColor) traceNote(c.frame.fbp * 32u, c.frame.fbw, fpsm, false, rect, index);
    if (writesZ) traceNote(c.zbuf.zbp * 32u, c.frame.fbw, zpsm, true, rect, index);
}

void NativeRenderer::traceNote(uint32_t base, uint32_t fbw, uint32_t psm, bool z, const int32_t rect[4], uint32_t index)
{
    TraceBuffer *found = nullptr;
    for (TraceBuffer &b : m_traceBuffers)
        if (b.base == base && b.fbw == fbw && b.psm == psm && b.z == z) found = &b;
    if (!found)
    {
        m_traceBuffers.push_back({});
        found = &m_traceBuffers.back();
        found->base = base; found->fbw = fbw; found->psm = psm; found->z = z;
    }
    if (found->frame != m_traceFrame) { std::memcpy(found->rect, rect, sizeof(found->rect)); found->frame = m_traceFrame; }
    else
    {
        found->rect[0] = std::min(found->rect[0], rect[0]); found->rect[1] = std::min(found->rect[1], rect[1]);
        found->rect[2] = std::max(found->rect[2], rect[2]); found->rect[3] = std::max(found->rect[3], rect[3]);
    }
    found->lastDraw = index;
    const uint32_t rw = uint32_t(rect[2] - rect[0] + 1), rh = uint32_t(rect[3] - rect[1] + 1);
    markPages(found->pages, base, fbw, psm, uint32_t(rect[0]), uint32_t(rect[1]), rw, rh);
}

void NativeRenderer::traceTransfer(const GSTransferCommand &command)
{
    if (!pictureReadTrace()) return;
    if (command.direction == 2)
    {
        std::bitset<512> src;
        markPages(src, command.bitbltbuf.sbp, command.bitbltbuf.sbw, command.bitbltbuf.spsm, command.trxpos.ssax,
                  command.trxpos.ssay, command.trxreg.rrw, command.trxreg.rrh);
        for (const TraceBuffer &b : m_traceBuffers)
            if ((b.pages & src).any())
            {
                ++m_traceReads;
                std::fprintf(stderr, "[picread:copy] frame=%llu after-draw=%u buf=%s:%u/%u/%02x %s src=%u/%u/%02x %u,%u dst=%u/%u/%02x %u,%u %ux%u\n",
                             (unsigned long long)m_traceFrame, m_traceDraws, b.z ? "z" : b.base == m_sceneFbp * 32u ? "scene" : "offscreen",
                             b.base, b.fbw, b.psm, b.frame == m_traceFrame ? "this-frame" : "earlier-frame",
                             command.bitbltbuf.sbp, command.bitbltbuf.sbw, command.bitbltbuf.spsm, command.trxpos.ssax,
                             command.trxpos.ssay, command.bitbltbuf.dbp, command.bitbltbuf.dbw, command.bitbltbuf.dpsm,
                             command.trxpos.dsax, command.trxpos.dsay, command.trxreg.rrw, command.trxreg.rrh);
                break;
            }
    }
    // the destination is no longer something drawn: drop those pages (a copy's destination is noted as drawn)
    std::bitset<512> dst;
    markPages(dst, command.bitbltbuf.dbp, command.bitbltbuf.dbw, command.bitbltbuf.dpsm, command.trxpos.dsax,
              command.trxpos.dsay, command.trxreg.rrw, command.trxreg.rrh);
    for (TraceBuffer &b : m_traceBuffers) b.pages &= ~dst;
    if (command.direction == 2)
    {
        const int32_t rect[4] = {int32_t(command.trxpos.dsax), int32_t(command.trxpos.dsay),
                                 int32_t(command.trxpos.dsax + command.trxreg.rrw) - 1, int32_t(command.trxpos.dsay + command.trxreg.rrh) - 1};
        if (command.trxreg.rrw && command.trxreg.rrh)
            traceNote(command.bitbltbuf.dbp, command.bitbltbuf.dbw, command.bitbltbuf.dpsm, false, rect, m_traceDraws);
    }
}

void NativeRenderer::traceFrameEnd()
{
    if (!pictureReadTrace()) return;
    if (m_traceDraws)
    {
        std::fprintf(stderr, "[picread:frame] frame=%llu draws=%u firstCharacter=%u last3d=%u reads=%u scene=%u gameFrame=%llu\n",
                     (unsigned long long)m_traceFrame, m_traceDraws, m_traceFirstCharacter, m_traceLast3D, m_traceReads,
                     m_sceneFbp == ~0u ? 0u : m_sceneFbp * 32u, (unsigned long long)m_gameFrame.id);
        for (const TraceBuffer &b : m_traceBuffers)
            if (b.frame == m_traceFrame)
                std::fprintf(stderr, "[picread:buffer] frame=%llu %s=%u/%u/%02x rect=%d,%d-%d,%d lastDraw=%u\n",
                             (unsigned long long)m_traceFrame, b.z ? "z" : "color", b.base, b.fbw, b.psm, b.rect[0], b.rect[1],
                             b.rect[2], b.rect[3], b.lastDraw);
    }
    ++m_traceFrame;
    m_traceDraws = m_traceFirstCharacter = m_traceLast3D = m_traceReads = 0;
}

NativeRenderer::Add NativeRenderer::add(const GSNativeDraw &draw, GSTextureReplacer *textures)
{
    if (draw.compact && draw.mesh && !draw.mesh->gsTriangles.empty() && draw.mesh->gsVertices.size() == draw.mesh->vertices.size())
    {
        // Issue 135 step 1, second half: one state and the mesh's own GS vertices and triangles, no per-triangle copy
        if (!pictureReadTrace())   // (the trace reads whole triangles: it gets the expanded form below)
        {
            const size_t count = draw.triangleCount();   // (step 3: a draw may take a part of the mesh)
            if (count == 0u)
            {
                ++m_stats.refused;
                return Add::No;
            }
            return addPrims(draw.mesh.get(), nullptr, count, draw.mesh->gsTriangles.data() + draw.triFirst, textures, true,
                            &draw.state, draw.mesh->gsVertices.data(), draw.vtxFirst, draw.vtxCount, &draw);
        }
        GSNativeDraw whole = draw;
        whole.expand();
        return add(whole, textures);
    }
    if (!draw.mesh || draw.compact || draw.triangles.empty() || draw.meshIndex.size() != draw.triangles.size())
    {
        ++m_stats.refused;
        return Add::No;
    }
    return addPrims(draw.mesh.get(), draw.triangles.data(), draw.triangles.size(), draw.meshIndex.data(), textures, draw.oneState);
}

NativeRenderer::Add NativeRenderer::add(const GSPrimitiveBatch &prim, GSTextureReplacer *textures)
{
    return addPrims(nullptr, &prim, 1, nullptr, textures);
}

NativeRenderer::Add NativeRenderer::add(const GSPrimitiveBatch *prims, size_t count, GSTextureReplacer *textures, bool oneState)
{
    return addPrims(nullptr, prims, count, nullptr, textures, oneState);
}

bool NativeRenderer::readsTransferTarget(const GSTransferCommand &command) const
{
    if (m_draws.empty()) return false;
    std::bitset<512> pages, reads = m_texPages;
    // ... or pixels they draw into (the queue's frame and Z buffers)
    const uint32_t rw = uint32_t(m_rect[2] - m_rect[0] + 1), rh = uint32_t(m_rect[3] - m_rect[1] + 1);
    markPages(reads, m_target.fbp * 32u, m_target.fbw, m_target.fpsm, uint32_t(m_rect[0]), uint32_t(m_rect[1]), rw, rh);
    if (m_target.zbp != ~0u)
        markPages(reads, m_target.zbp * 32u, m_target.fbw, m_target.zpsm, uint32_t(m_rect[0]), uint32_t(m_rect[1]), rw, rh);
    markPages(pages, command.bitbltbuf.dbp, command.bitbltbuf.dbw, command.bitbltbuf.dpsm, command.trxpos.dsax,
              command.trxpos.dsay, command.trxreg.rrw, command.trxreg.rrh);
    return (pages & reads).any();
}

// Issue 101 (sharper 2D): sprites drawn texel-aligned above PS2 resolution (flag 27, native_draw.frag): FST
// sprites whose texels map exactly 1:1 onto PS2 pixels in both directions (the strip copies of a picture, HUD,
// fonts at their size). Bilinear ones only when their coordinates fall on texel centres (the GS reads single texels
// there too). PS2X_SPRITE_ALIGN=0 turns it off (A/B).
static bool spriteAligned(const GSPrimitiveBatch *prims, size_t count, bool linear)
{
    static const bool on = [] { const char *v = std::getenv("PS2X_SPRITE_ALIGN"); return !(v && *v == '0'); }();
    if (!on || !count) return false;
    const GSDrawState &s = prims[0].state;
    if (s.prim.type != GS_PRIM_SPRITE || !s.prim.tme || !s.prim.fst) return false;
    for (size_t i = 0; i < count; ++i)
    {
        const GSVertex &a = prims[i].vertices[0], &b = prims[i].vertices[1];
        const double dx = double(b.x) - double(a.x), dy = double(b.y) - double(a.y);
        const double du = (double(b.u) - double(a.u)) / 16.0, dv = (double(b.v) - double(a.v)) / 16.0;
        if (dx == 0.0 || dy == 0.0 || std::abs(du - dx) > 1e-4 || std::abs(dv - dy) > 1e-4) return false;
        if (linear)
        {
            // u - x and v - y (the same at every pixel) must end in half a texel: whole after the offset
            const double fu = double(a.u) / 16.0 - (double(a.x) - s.context.xyoffset.ofx / 16.0) - 0.5;
            const double fv = double(a.v) / 16.0 - (double(a.y) - s.context.xyoffset.ofy / 16.0) - 0.5;
            if (std::abs(fu - std::round(fu)) > 1e-4 || std::abs(fv - std::round(fv)) > 1e-4) return false;
        }
    }
    return true;
}

// Issue 135 step 2: consecutive decoded batches with one GS state and one light (a character's parts, soldiers of
// one kind) share what the intake works out from the state: the draw's pipeline state, its texture or replacement,
// its shader state and flags. The next batch with the same state takes them from here instead of working them out
// again; everything that depends on the batch's own vertices (its texels' pages, its rectangle, the order checks,
// casters, the traced scene, the queue) runs as before. PS2X_MESH_JOIN=0 turns it off (A/B).
struct NativeRenderer::JoinMemo
{
    bool valid = false;
    GSDrawState state;
    native::Kind kind = native::Kind::Character;
    float light[3], lightColor[3], ambient[3], maxColor[4];
    GSTextureReplacer *textures = nullptr;
    bool frameBuilt = false, shadowValid = false;
    Draw draw;
    State st;
    uint32_t flags = 0;
    int texMode = 0;   // 0 no texture, 1 a replacement (no VRAM pages), 2 texels from VRAM (pages per batch)
};
namespace
{
std::atomic<int> g_meshJoin{-1};   // -1: not chosen yet (the environment decides)
bool meshJoinOn()
{
    int on = g_meshJoin.load(std::memory_order_relaxed);
    if (on < 0)
    {
        const char *v = std::getenv("PS2X_MESH_JOIN");
        on = (v && *v == '0') ? 0 : 1;
        g_meshJoin.store(on, std::memory_order_relaxed);
    }
    return on != 0;
}
}
void NativeRenderer::setMeshJoin(bool on) { g_meshJoin.store(on ? 1 : 0, std::memory_order_relaxed); }
// Issue 135: a decoded mesh handed on compact is queued as its own vertices plus an index list (a strip's vertices
// once instead of once per triangle: about half the vertex data, out/135/census.log). PS2X_MESH_INDEXED=0: as a
// triangle list, as before.
namespace
{
std::atomic<int> g_meshIndexed{-1};
bool meshIndexedOn()
{
    int on = g_meshIndexed.load(std::memory_order_relaxed);
    if (on < 0)
    {
        const char *v = std::getenv("PS2X_MESH_INDEXED");
        on = (v && *v == '0') ? 0 : 1;
        g_meshIndexed.store(on, std::memory_order_relaxed);
    }
    return on != 0;
}
}
void NativeRenderer::setMeshIndexed(bool on) { g_meshIndexed.store(on ? 1 : 0, std::memory_order_relaxed); }

NativeRenderer::Add NativeRenderer::addPrims(const native::Batch *mesh, const GSPrimitiveBatch *prims, size_t count,
                                             const std::array<uint16_t, 3> *meshIndex, GSTextureReplacer *textures, bool oneState,
                                             const GSDrawState *compactState, const GSVertex *compactVertices,
                                             uint32_t vtxFirst, uint32_t vtxCount, const GSNativeDraw *part)
{
    static_assert(sizeof(Vertex) == sizeof(native::DrawVertex) && offsetof(Vertex, color) == offsetof(native::DrawVertex, color) &&
                  offsetof(Vertex, stqf) == offsetof(native::DrawVertex, stqf) && offsetof(Vertex, normal) == offsetof(native::DrawVertex, normal) &&
                  offsetof(Vertex, view) == offsetof(native::DrawVertex, view), "issue 135 step 5a: one vertex layout");
    // DW5XL-DEBUG PS2X_WORLD_KEY=1 (issue 131: what draws ground that is no floor mesh): prop meshes are not drawn,
    // building meshes are drawn without their texture; what keeps its texture is the floor or no decoded mesh
    static const bool worldKey = std::getenv("PS2X_WORLD_KEY") != nullptr;
    if (worldKey && mesh && mesh->kind == native::Kind::Prop) return Add::Ok;
    const bool keyUntextured = worldKey && mesh && mesh->kind == native::Kind::Building;
    const size_t vbase = compactVertices ? vtxFirst : 0u;   // issue 135 step 3: the mesh vertex its first vertex is
    // Issue 135: the compact form (prims null): every triangle has *compactState, triangle i's vertex k is
    // compactVertices[meshIndex[i][k]]; STQ triangles of a mesh only (the caller's part)
    const auto primVertexCount = [&](size_t i) -> uint32_t { return compactVertices ? 3u : prims[i].vertexCount; };
    const auto primVertex = [&](size_t i, size_t k) -> const GSVertex & {
        return compactVertices ? compactVertices[meshIndex[i][k]] : prims[i].vertices[k];
    };
    ps2x::waittimes::AddProbe probe;   // DW5XL-DEBUG issue 109: the intake's steps, sampled
    using R = native::Counters::Refusal;
    const auto refuse = [&](R reason, int line) {
        ++m_stats.refused;
        ++native::counters().refused;   // DW5XL-DEBUG issue 101: which check refused (source line)
        native::counters().refuseLine = uint32_t(line);
        ++native::counters().refusedBy[reason];   // issue 102 step 0
        return Add::No;
    };
    if (!count) return refuse(R::RefuseEmpty, __LINE__);
    if (compactVertices && (!mesh || !compactState || compactState->prim.fst)) return refuse(R::RefuseShape, __LINE__);
    const GSDrawState &s = compactVertices ? *compactState : prims[0].state;
    const GSContext &c = s.context;
    const bool sprite = s.prim.type == GS_PRIM_SPRITE;
    // Issue 101 (perf): lines and points are drawn here too (one PS2 pixel wide, as quads): before, each went to
    // paraLLEl-GS with a write-back of every picture (thousands a second at battle starts in the owner's log)
    const bool line = s.prim.type == GS_PRIM_LINE || s.prim.type == GS_PRIM_LINESTRIP;
    const bool point = s.prim.type == GS_PRIM_POINT;
    const bool quad = sprite || line || point;   // made of two triangles each
    const uint32_t primVertices = sprite || line ? 2u : point ? 1u : 3u;
    if (quad && mesh) return refuse(R::RefuseMesh, __LINE__);
    const auto sameContext = [](const GSContext &a, const GSContext &b) {   // field by field: padding may differ
        return a.frame.fbp == b.frame.fbp && a.frame.fbw == b.frame.fbw && a.frame.psm == b.frame.psm &&
               a.frame.fbmsk == b.frame.fbmsk && a.zbuf.zbp == b.zbuf.zbp && a.zbuf.psm == b.zbuf.psm &&
               a.zbuf.zmask == b.zbuf.zmask && a.scissor.x0 == b.scissor.x0 && a.scissor.x1 == b.scissor.x1 &&
               a.scissor.y0 == b.scissor.y0 && a.scissor.y1 == b.scissor.y1 && a.xyoffset.ofx == b.xyoffset.ofx &&
               a.xyoffset.ofy == b.xyoffset.ofy && tex0Bits(a.tex0) == tex0Bits(b.tex0) && a.tex1 == b.tex1 &&
               a.clamp == b.clamp && a.alpha == b.alpha && a.test == b.test && a.fba == b.fba &&
               a.miptbp1 == b.miptbp1 && a.miptbp2 == b.miptbp2;
    };
    // one state for the whole batch; issue 130 step 1: a caller that split its triangles by an exact comparison of
    // their states (oneState) has only the first's shape to check (the loop below cost per triangle on every draw)
    if (oneState && primVertexCount(0) != primVertices) return refuse(R::RefuseShape, __LINE__);
    for (size_t i = 0; i < (oneState ? 0u : count); ++i)
    {
        const GSPrimitiveBatch &t = prims[i];
        if (t.vertexCount != primVertices) return refuse(R::RefuseShape, __LINE__);
        if (i && (!sameContext(t.state.context, c) || t.state.prim.tme != s.prim.tme || t.state.prim.abe != s.prim.abe ||
                  t.state.prim.fge != s.prim.fge || t.state.prim.iip != s.prim.iip))
            return refuse(R::RefusePrim, __LINE__);
    }
    const uint32_t fpsm = c.frame.psm, zpsm = uint32_t(c.zbuf.psm & 15u) | 0x30u;
    if ((fpsm != kCT32 && fpsm != kCT24) || c.frame.fbmsk != 0 || !c.frame.fbw) return refuse(R::RefuseFrameFormat, __LINE__);
    if (s.prim.aa1 || s.pabe || !s.colclamp || s.dthe) return refuse(R::RefuseAaPabeDither, __LINE__);
    const uint64_t test = c.test;
    const uint32_t atst = (test >> 1) & 7u, aref = (test >> 4) & 0xFFu, afail = (test >> 12) & 3u;
    const bool ate = (test & 1u) && atst != 1u;   // ALWAYS: no test
    const bool date = (test >> 14) & 1u, zte = (test >> 16) & 1u;
    const uint32_t ztst = (test >> 17) & 3u;
    if (date) return refuse(R::RefuseDate, __LINE__);
    const bool zUsed = zte && ztst != 1u;
    const bool zWrite = !c.zbuf.zmask;
    // Issue 142 (one depth): the game's depth reset between its layers (sprites that write one Z above 0 everywhere,
    // Z test always, colour unchanged: blend (x - x) * C + Cd) is not drawn: the far layer keeps its depth.
    if (native::Scene::oneDepth() && m_impl->depthCam[1] > 0.0f && sprite && !mesh && zWrite && s.prim.abe &&
        ((test >> 16) & 1u) && ((test >> 17) & 3u) == 1u && (c.alpha & 3u) == ((c.alpha >> 2) & 3u) && ((c.alpha >> 6) & 3u) == 1u)
    {
        bool reset = prims[0].vertices[1].z > 0.0f;
        for (size_t i = 1; i < count && reset; ++i) reset = prims[i].vertices[1].z == prims[0].vertices[1].z;
        if (reset)
        {
            ++native::counters().depthResetsSkipped;
            return Add::Ok;
        }
    }
    if ((zUsed || zWrite) && zpsm != kZ32 && zpsm != kZ24 && zpsm != kZ16 && zpsm != kZ16S) return refuse(R::RefuseZFormat, __LINE__);
    if (zte && ztst == 0u) return Add::Ok; // never passes: nothing to draw
    // Issue 103 (owner 2026-12-15: "if dynamic shadows are on, that shadow circle shouldn't be drawn"): the game's own
    // round shadow under each character is an untextured triangle fan in black whose alpha fades from the centre to 0
    // at the rim, alpha-blended over the ground (rec4: 168 fan triangles a frame, centre alpha 0x60-0x80). With SHADOWS
    // on the shadow map darkens the ground under the characters instead, so these are left out
    // (PS2X_KEEP_BLOB_SHADOWS=1 keeps them).
    if (!mesh && s.prim.type == GS_PRIM_TRIFAN && !s.prim.tme && s.prim.abe && (c.alpha & 0xFFu) == 0x44u &&
        native::Scene::shadows() && !keepBlobShadows())
    {
        bool black = true, rim = false;
        for (size_t i = 0; i < count && black; ++i)
            for (uint32_t q = 0; q < prims[i].vertexCount; ++q)
            {
                const GSVertex &v = prims[i].vertices[q];
                black = black && v.r == 0 && v.g == 0 && v.b == 0;
                rim = rim || v.a == 0;
            }
        if (black && rim)
        {
            ++native::counters().blobShadowsSkipped;
            return Add::Ok;
        }
    }

    // Phase 2 shadows: a new frame makes the last frame's casters this frame's shadow casters. A frame starts where
    // the game clears the whole scene picture (an untextured, unblended sprite over the scene buffer's scissor), in
    // drawing order. The VU1 runs' field stamps cannot mark it: a frame's runs often straddle a vsync (owner's
    // recording, 2026-12-14: most frames carry two field numbers), and splitting a frame there rebuilt the shadow map
    // from part of the characters, so shadows came and went. Until the scene buffer has been seen cleared (or when
    // it is not cleared for 4 fields), a field change still starts a frame.
    const bool character = mesh && mesh->kind == native::Kind::Character;
    // issue 110 step 3: weapons are lit, shaded and receive shadows as the characters carrying them
    const bool characterLike = character || (mesh && mesh->kind == native::Kind::Weapon);
    probe.at(ps2x::waittimes::AddSetupFrame);   // DW5XL-DEBUG issue 130 step 1
    for (native::Scene::GameFrame record; native::Scene::popGameFrame(record);)   // A2: arrived in stream order
    {
        m_previousGameFrame = m_gameFrame;
        m_gameFrame = record;
        if (m_recordsThisFrame++ == 0 && !m_frameBuilt) ++native::counters().recordsBeforeCharacters;
    }
    bool clearsScene = false;
    if (sprite && !s.prim.tme && !s.prim.abe)
    {
        const float ofx = c.xyoffset.ofx / 16.0f, ofy = c.xyoffset.ofy / 16.0f;
        for (size_t i = 0; i < count && !clearsScene; ++i)
        {
            const GSVertex &a = prims[i].vertices[0], &b = prims[i].vertices[1];
            // a sprite covers pixel p when start <= p < end (the GS's top-left rule): interlaced fields sit half a
            // line up (DW5: rows -0.5 .. 223.5), which still covers rows 0 .. 223
            clearsScene = std::min(a.x, b.x) - ofx <= float(c.scissor.x0) && std::min(a.y, b.y) - ofy <= float(c.scissor.y0) &&
                          std::max(a.x, b.x) - ofx > float(c.scissor.x1) && std::max(a.y, b.y) - ofy > float(c.scissor.y1);
        }
    }
    // (issue 101 M3 step 2: a clear of any buffer starts that buffer's next TAA frame)
    const bool clearsBuffer = clearsScene;
    clearsScene = clearsScene && c.frame.fbp == m_sceneFbp;
    const bool fieldChanged = mesh && mesh->field != m_field;
    // Issue 103 step 1: a collected frame starts at its first draw and has no other start inside it
    const bool newFrame = m_collected ? m_collectedStart
                                      : clearsScene || (fieldChanged && (!m_sceneClears || mesh->field >= m_frameField + 4u));
    // issue 105 (A2): the last frame's occlusion and bounce light, if nothing ran them (no HUD, no read)
    if (newFrame && m_fx.armed)
    {
        m_fx.alone = true;
        m_fx.reason = native::Counters::EffectsAtFrameEnd;
        native::counters().endReason = 1u;
        return Add::Flush;
    }
    if (newFrame && !m_draws.empty())
    {
        // the previous frame's queued draws use its shadow map: drawn before the new frame replaces it
        native::counters().endReason = 1u;
        return Add::Flush;
    }
    if (mesh) m_field = mesh->field;
    if (clearsScene) m_sceneClears = true;
    if (newFrame)
    {
        // DW5XL-DEBUG issue 130 step 1: the frame start timed whole and by part
        struct FsTimer
        {
            unsigned part;
            std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
            ~FsTimer() { ps2x::waittimes::addFrameStart(part, uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count())); }
        } fsAll{ps2x::waittimes::FsAll};
        auto &n = native::counters();
        (m_recordsThisFrame == 0 ? n.framesWithoutRecord : m_recordsThisFrame == 1 ? n.framesWithOneRecord
                                                                                   : n.framesWithMoreRecords)++;
        m_recordsThisFrame = 0;
        traceFrameEnd();   // DW5XL-DEBUG issue 103 step 4
        { FsTimer t{ps2x::waittimes::FsCascades}; finishCascades(); }   // issue 109 step 6: the casters back from the helper before they are swapped
        m_frameField = m_field;
        if (m_collected)
        {
            // this frame's own casters (taken from its batches before its draws)
            m_collectedStart = false;
            m_shadowFromThisFrame = true;
            m_shadowCasters.swap(m_frameCasters);
            m_frameCasters.clear();
            m_shadowCasterTexels.swap(m_frameCasterTexels);
            m_frameCasterTexels.clear();
            m_shadowCasterStates.clear();
            m_shadowCharactersFar = m_frameCharactersFar;
        }
        else
        {
            m_shadowFromThisFrame = false;
            { FsTimer t{ps2x::waittimes::FsWorldCasters}; addWorldCasters(); }   // issue 123 step 3
            m_shadowCasters.swap(m_casters);
            m_shadowCasterTexels.swap(m_casterTexels);
            m_shadowCasterStates.swap(m_casterStates);
            m_shadowCharactersFar = m_charactersFar;
        }
        m_casters.clear();
        m_casterTexels.clear();
        m_casterStates.clear();
        // issue 116: the frame's ray-tracing triangles become the last frame's (passes run at the next frame's start)
        m_rtPrevVerts.swap(m_rtVerts); m_rtVerts.clear();
        m_rtPrevTexels.swap(m_rtTexels); m_rtTexels.clear();
        m_rtPrevStates.swap(m_rtStates); m_rtStates.clear();
        m_rtPrevGround.swap(m_rtGround); m_rtGround.clear();
        m_rtPrevGroundTexels.swap(m_rtGroundTexels); m_rtGroundTexels.clear();
        m_rtPrevBatches = m_rtBatches; m_rtBatches = 0;
        m_rtPrevInstances.swap(m_rtInstances); m_rtInstances.clear();   // issue 123
        m_worldLastMesh = nullptr;
        // issue 123: no battle camera for 10 s (another screen, another battle): the cached world goes
        if (m_frameSeq > m_frameCameraSeq + 600u && (!m_world.models().empty() || m_world.placements()))
        {
            m_world.clear();
            m_impl->worldBlas.clear();
        }
        m_piecesBefore.swap(m_pieces);
        m_pieces.clear();
        // DW5XL-DEBUG issue 123 step 0: the finished frame's static pieces placed in the world with its record
        static const bool s_rangeCensus = [] { const char *e = std::getenv("PS2X_RANGE_CENSUS"); return e && *e == '1'; }();   // issue 130: was PS2X_STATS (~125 ms/s of the GS worker)
        if (s_rangeCensus)
        {
            FsTimer censusTimer{ps2x::waittimes::FsCensus};
            float w2v[3][4];
            bool placed = false;
            if (m_range.hasCamera() && m_gameFrame.id != 0 && m_gameFrame.id != m_rangeRecord)
            {
                const float *k = m_range.camera();
                native::Camera cam;
                cam.fx = k[0]; cam.fy = k[1]; cam.cx = k[2]; cam.cy = k[3]; cam.za = k[4]; cam.zb = k[5];
                placed = worldToViewFromScreen(m_gameFrame.screen, cam, w2v);
                m_rangeRecord = m_gameFrame.id;
            }
            std::string line;
            if (m_range.endFrame(placed ? w2v : nullptr, std::chrono::steady_clock::now(), line))
            {
                const auto &n = native::counters();   // issue 123 step 1
                std::fprintf(stderr, "%s cameras pushed=%llu atStart/same/none/skipped=%llu/%llu/%llu/%llu agree/lag1/disagree=%llu/%llu/%llu\n",
                             line.c_str(), (unsigned long long)n.cameraPushed.load(), (unsigned long long)n.cameraUsed.load(),
                             (unsigned long long)n.cameraSame.load(), (unsigned long long)n.cameraNone.load(), (unsigned long long)n.cameraSkipped.load(),
                             (unsigned long long)n.cameraAgree.load(), (unsigned long long)n.cameraAgreeLag1.load(),
                             (unsigned long long)n.cameraDisagree.load());
                const WorldCache::Totals &w = m_world.totals();   // issue 123 steps 2-3 (totals since the start)
                std::fprintf(stderr, "[native:world] models=%zu arenaTris=%zu placements=%zu candidates=%llu admitted=%llu unstable=%llu "
                             "blas=%llu/%llu tris drawn/cached instances=%llu/%llu placements new/matched=%llu/%llu "
                             "dropped picture/old=%llu/%llu clears=%llu casters pieces/tris=%llu/%llu\n",
                             m_world.models().size(), m_world.arenaVerts().size() / 12u, m_world.placements(),
                             (unsigned long long)w.candidates, (unsigned long long)w.admitted, (unsigned long long)w.unstable,
                             (unsigned long long)n.worldBlasBuilt.load(), (unsigned long long)n.worldBlasTriangles.load(),
                             (unsigned long long)n.worldDrawnInstances.load(), (unsigned long long)n.worldCachedInstances.load(),
                             (unsigned long long)w.newPlacements, (unsigned long long)w.matchedPlacements,
                             (unsigned long long)w.droppedInPicture, (unsigned long long)w.droppedOld, (unsigned long long)w.clears,
                             (unsigned long long)n.worldCasterPieces.load(), (unsigned long long)n.worldCasterTriangles.load());
            }
        }
        m_charactersFar = 0;
        m_shadow = {};
        m_frameBuilt = false;
        ++m_frameSeq;   // issue 106
        for (auto &[fbp, state] : m_taaState)   // issue 101 M3 step 2: each TAA buffer resolves once per frame
            if (state == TaaResolved) state = TaaNone;
    }
    if (mesh && mesh->kind == native::Kind::Terrain && mesh->modelKey && m_pieces.size() < 4096u &&
        (m_pieces.empty() || m_pieces.back().key != mesh->modelKey))
    {
        native::WorldPiece piece{mesh->modelKey, {}};
        std::memcpy(piece.modelToView, mesh->modelToView, sizeof(piece.modelToView));
        m_pieces.push_back(piece);
    }
    // The ground passes (shadows, occlusion, bounce light) work on what is drawn before the frame's first
    // character: that part of the scene is drawn first, then they run, then the rest of the scene follows.
    probe.at(ps2x::waittimes::AddSetupChar);   // DW5XL-DEBUG issue 130 step 1
    if (character && !m_frameBuilt)
    {
        // issue 116: traced sun shadows run with the other effects, before the HUD (no ground pass, no maps)
        const bool rtShadows = native::Scene::shadows() && native::Scene::rayTraced(native::Scene::RtShadows);
        const bool shadows = native::Scene::shadows() && !rtShadows && !m_shadowCasters.empty();
        // DW5XL-DEBUG issue 105: an effect view runs the passes whatever their settings
        const bool view = native::Scene::effectView() != native::Scene::EffectView::Off;
        const bool ao = native::Scene::ambientOcclusion() || view, gi = native::Scene::globalIllumination() || view;
        const bool rtReflect = !view && native::Scene::specular() && native::Scene::rayTraced(native::Scene::RtReflections);
        // (issue 105 A2: occlusion and bounce light run later, after the whole 3D scene: only shadows need the group
        // to end here)
        if (!m_draws.empty() && shadows)
        {
            native::counters().endReason = 1u;
            return Add::Flush;
        }
        m_frameBuilt = true;
        if (m_sceneFbp != c.frame.fbp) m_sceneClears = false;   // another scene buffer: not yet seen cleared
        m_sceneFbp = c.frame.fbp;
        {
            ps2x::waittimes::PhaseScope shadowScope(ps2x::waittimes::ShadowSetup);   // DW5XL-DEBUG issue 109
            buildShadowFrame(c, *mesh, shadows, ao, gi);
        }
        // issue 105 (A2): armed with this frame's camera; the ground pass keeps the shadows only
        // issue 112: EFFECT LIGHTS and FIRE LOOK NEW use the same pass (the listed textures need the replacer)
        const bool effectList = textures && textures->hasEffectLights();
        const bool lights = effectList && native::Scene::effectLights(), fire = effectList && native::Scene::fireLook() == 1;
        const bool sun = native::Scene::skyMode() == 1;   // issue 114: shafts and flare
        if ((ao || gi || lights || fire || sun || rtShadows || rtReflect) && mesh->camera.fx != 0.0f && mesh->camera.zb != 0.0f)
        {
            m_fx = {};
            m_fx.armed = true;
            // issue 116: which of the frame's effects are traced (the debug views keep the screen-space passes)
            using S = native::Scene;
            m_fx.rt = (rtShadows ? uint32_t(S::RtShadows) : 0u) |
                      (!view && ao && S::rayTraced(S::RtOcclusion) ? uint32_t(S::RtOcclusion) : 0u) |
                      (!view && gi && S::rayTraced(S::RtBounce) ? uint32_t(S::RtBounce) : 0u) |
                      (lights && S::effectShadows() && S::rayTraced(S::RtLights) ? uint32_t(S::RtLights) : 0u) |
                      (!view && S::specular() && S::rayTraced(S::RtReflections) ? uint32_t(S::RtReflections) : 0u);
            shadowLight(*mesh, m_fx.shadowLight);
            for (int k = 0; k < 3; ++k) m_fx.ambient[k] = mesh->ambient[k] / 255.0f;
            m_fx.fbp = c.frame.fbp; m_fx.fbw = c.frame.fbw; m_fx.fpsm = c.frame.psm;
            m_fx.ao = ao; m_fx.gi = gi;
            m_fx.lights = lights; m_fx.fire = fire;
            m_fx.sun = sun;
            sunLight(*mesh, m_fx.light);   // issue 145: one sun
            for (int k = 0; k < 3; ++k) m_fx.lightColor[k] = mesh->lightColor[k] / 255.0f;
            m_fx.view = int(native::Scene::effectView());
            m_fx.ofx = c.xyoffset.ofx / 16.0f;
            m_fx.ofy = c.xyoffset.ofy / 16.0f;
            m_fx.frame[0] = c.scissor.x0; m_fx.frame[1] = c.scissor.y0;
            m_fx.frame[2] = std::min<int32_t>(c.scissor.x1, int32_t(c.frame.fbw) * 64 - 1);
            m_fx.frame[3] = c.scissor.y1;
            const float cam[6] = {mesh->camera.fx, mesh->camera.fy, mesh->camera.cx, mesh->camera.cy, mesh->camera.za, mesh->camera.zb};
            std::memcpy(m_fx.camera, cam, sizeof(cam));
        }
        m_shadow.ao = m_shadow.gi = false;
        m_shadow.view = 0;
        if (!shadows) m_shadow.groundPending = false;
        sunLight(*mesh, m_light);   // issue 145: one sun
        // issue 114: for the next frame's sky: this frame's camera, light, and the world's rotation (its first piece of
        // ground is drawn in world coordinates: its model-to-view is world-to-view; else the game's last record)
        if (mesh->camera.fx != 0.0f)
        {
            SkyView &v = m_skyView;
            v.valid = true;
            const float cam[6] = {mesh->camera.fx, mesh->camera.fy, mesh->camera.cx, mesh->camera.cy, mesh->camera.za, mesh->camera.zb};
            std::memcpy(v.camera, cam, sizeof(cam));
            sunLight(*mesh, v.light);   // issue 145: one sun (the sky's disc where the shadows' light is)
            for (int k = 0; k < 3; ++k) { v.lightColor[k] = mesh->lightColor[k] / 255.0f; v.ambient[k] = mesh->ambient[k] / 255.0f; }
            // the game's frame record (arrives with or without the frame queue) first, else a piece of ground
            float record[3][4];
            const bool fromRecord = m_gameFrame.id && worldToViewFromScreen(m_gameFrame.screen, mesh->camera, record);
            const float (*m)[4] = fromRecord ? record : !m_pieces.empty() ? m_pieces.front().modelToView : m_worldValid ? m_worldToView : nullptr;
            v.source = fromRecord ? 1 : !m_pieces.empty() ? 2 : m_worldValid ? 1 : 0;
            v.rotation = false;
            if (m)
            {
                bool ok = true;
                for (int r = 0; r < 3 && ok; ++r)
                {
                    const float len = std::sqrt(m[r][0] * m[r][0] + m[r][1] * m[r][1] + m[r][2] * m[r][2]);
                    ok = len > 1e-6f;
                    for (int k = 0; k < 3 && ok; ++k) v.viewToWorld[r * 3 + k] = m[r][k] / len;   // row r of world-to-view = column r
                }
                v.rotation = ok;
            }
        }
    }

    // Issue 135 step 2: the same state and light as the batch queued just before this one?
    if (!m_join) m_join = std::make_shared<JoinMemo>();
    JoinMemo &join = *m_join;
    const bool joinable = mesh && mesh->kind != native::Kind::Terrain && !quad && !s.prim.fst && meshJoinOn();
    const bool joined = joinable && join.valid && !m_draws.empty() && join.textures == textures && join.kind == mesh->kind &&
                        join.frameBuilt == m_frameBuilt && join.shadowValid == m_shadow.valid &&
                        std::memcmp(&join.state, &s, sizeof(s)) == 0;
    // (a batch's light is its own: most batches that follow one with their state have another light (each part of a
    // body carries its own: out/135/step2b.log), so the light is not part of the match and is set per batch below)
    const bool sameLight = joined && std::memcmp(join.light, mesh->light, sizeof(join.light)) == 0 &&
                           std::memcmp(join.lightColor, mesh->lightColor, sizeof(join.lightColor)) == 0 &&
                           std::memcmp(join.ambient, mesh->ambient, sizeof(join.ambient)) == 0 &&
                           std::memcmp(join.maxColor, mesh->maxColor, sizeof(join.maxColor)) == 0;
    if (joinable && !joined)
    {
        // DW5XL-DEBUG issue 135 step 2: why not (0 nothing to follow, 1 new group or other renderer state, 2 another
        // kind, 3 another texture (TEX0), 4 another state otherwise; 5 counts joined batches with another light)
        GSDrawState other = join.state;
        other.context.tex0 = s.context.tex0;
        other.textureWidth = s.textureWidth; other.textureHeight = s.textureHeight;
        const int why = !join.valid ? 0
                        : (m_draws.empty() || join.textures != textures || join.frameBuilt != m_frameBuilt || join.shadowValid != m_shadow.valid) ? 1
                        : join.kind != mesh->kind ? 2
                        : std::memcmp(&other, &s, sizeof(s)) == 0 ? 3 : 4;
        ++native::counters().meshJoinWhy[why];
    }
    join.valid = false;   // (set again below by a batch that can be followed)
    probe.at(ps2x::waittimes::AddTexture);
    Draw d;
    // issue 109 step 7: the draw's vertices are written straight to the end of the queue's store; every way out
    // before the draw is queued takes them back
    struct QueueVertices
    {
        std::vector<Vertex> &store;
        const size_t start;
        bool kept = false;
        ~QueueVertices() { if (!kept) store.resize(start); }
        void reserve(size_t n) { if (store.capacity() < start + n) store.reserve(std::max(start + n, store.capacity() * 2u)); }
        void push_back(const Vertex &v) { store.push_back(v); }
        void append(const Vertex *v, size_t n) { store.insert(store.end(), v, v + n); }
        size_t size() const { return store.size() - start; }
        Vertex *begin() { return store.data() + start; }
        Vertex *end() { return store.data() + store.size(); }
    } dv{m_vertices, m_vertices.size()};
    // Texture: texels straight from VRAM in the fragment shader (every format, CLUTs included), or an HD replacement
    State st{};
    uint32_t flags = 0;
    std::bitset<512> texPages;
    bool readsPicture = false, readsOwnPicture = false;
    uint32_t readPictureFbp = ~0u;   // issue 105: the picture's buffer
    uint32_t pictureSource = ~0u;   // issue 103: the picture a copy sprite reads, and its texel span
    double pictureSpan[4] = {};
    const bool lightable = mesh && mesh->kind != native::Kind::Prop;
    const bool worldLight = native::Scene::perPixelLighting() && s.prim.iip && !characterLike && lightable;
    const bool shadowsOn = mesh && native::Scene::shadows() && !native::Scene::rayTraced(native::Scene::RtShadows);
    // (issue 135 step 2: the pages a batch's VRAM texels live in, for a batch that works its state out and for one
    // that takes it from the batch before)
    const auto markVramPages = [&] {
        const uint32_t psm = c.tex0.psm & 0x3Fu;
        const bool pal = psm == 0x13 || psm == 0x14 || psm == 0x1B || psm == 0x24 || psm == 0x2C;
        const uint32_t wms = c.clamp & 3u, wmt = (c.clamp >> 2) & 3u;
        const uint32_t maxu = (c.clamp >> 14) & 0x3FFu, maxv = (c.clamp >> 34) & 0x3FFu;
        const uint32_t tw = 1u << c.tex0.tw, th = 1u << c.tex0.th;
        const uint32_t filterTaps = s.prim.fst ? 0u : uint32_t(native::Scene::textureFilter());
    // the pages its texels and palette live in: an upload into them, or drawing into them, needs the queue
    // drawn first
    // (the texels the vertices span, when they stay inside the texture; else all of it)
    double u0 = 1e30, v0 = 1e30, u1 = -1e30, v1 = -1e30;
    bool inside = true;
    for (size_t i = 0; i < count && inside; ++i)
        for (uint32_t k = 0; k < primVertexCount(i); ++k)
        {
            const GSVertex &pv = primVertex(i, k);
            double u, v;
            if (s.prim.fst) { u = pv.u / 16.0; v = pv.v / 16.0; }
            else if (pv.q > 0.0f) { u = double(pv.s) / pv.q * tw; v = double(pv.t) / pv.q * th; }
            else { inside = false; break; }
            u0 = std::min(u0, u); u1 = std::max(u1, u); v0 = std::min(v0, v); v1 = std::max(v1, v);
        }
    const double pad = d.linear ? 0.5 : 0.0;
    inside = inside && !filterTaps &&   // M2: anisotropic taps reach past the vertices' texels
              u0 - pad >= 0.0 && v0 - pad >= 0.0 && u1 + pad <= double(tw) && v1 + pad <= double(th);
    if (inside)
    {
        const uint32_t x0 = uint32_t(std::floor(u0 - pad)), y0 = uint32_t(std::floor(v0 - pad));
        const uint32_t x1 = std::max(x0, std::min(tw, uint32_t(std::ceil(u1 + pad))) - 1u);
        const uint32_t y1 = std::max(y0, std::min(th, uint32_t(std::ceil(v1 + pad))) - 1u);
        markPages(texPages, c.tex0.tbp0, c.tex0.tbw, psm, x0, y0, x1 - x0 + 1u, y1 - y0 + 1u);
    }
    else
        markPages(texPages, c.tex0.tbp0, c.tex0.tbw, psm, 0, 0, std::max(tw, wms >= 2u ? maxu + 1u : 0u),
                  std::max(th, wmt >= 2u ? maxv + 1u : 0u));
    if (pal) markPages(texPages, c.tex0.cbp, 1, c.tex0.cpsm, 0, 0, 16, 16);
    for (uint32_t l = 1; l <= (st.mip & 7u); ++l)   // M2: the game's smaller levels are read too
        markPages(texPages, st.mipBase[l - 1u] & 0x3FFFu, std::max(1u, st.mipBase[l - 1u] >> 14), psm, 0, 0,
                  std::max(1u, tw >> l), std::max(1u, th >> l));
    };
    if (!joined)
    {
    d.blend = s.prim.abe ? blendSetup(c.alpha) : BlendSetup{true};
    if (!d.blend.ok) return refuse(R::RefuseBlend, __LINE__);
    d.alphaPass = s.prim.abe && fpsm == kCT32;
    d.depthTest = zUsed;
    d.depthWrite = zWrite;
    d.depthCompare = !zUsed ? VK_COMPARE_OP_ALWAYS : ztst == 2u ? VK_COMPARE_OP_GREATER_OR_EQUAL : VK_COMPARE_OP_GREATER;
    d.passPart = !(ate && atst == 0u);
    d.failMode = ate ? uint8_t(afail) : uint8_t(0);
    // issue 132: the draw program's pipelines for this state not built yet (compiling off this thread): paraLLEl-GS
    if (!m_impl->pipelinesReady(d.pipeKey(fpsm == kCT32).pack())) return refuse(R::RefusePipeline, __LINE__);
    d.scissor[0] = c.scissor.x0; d.scissor[1] = c.scissor.y0;
    d.scissor[2] = std::min<int32_t>(c.scissor.x1, int32_t(c.frame.fbw) * 64 - 1);
    d.scissor[3] = c.scissor.y1;

    // Issue 131: draws that are no decoded mesh but use a floor texture (DW5XL-DEBUG: counted; PS2X_WORLD_KEY=2: none drawn)
    if (!mesh && s.prim.tme && textures && native::Scene::groundModern() && textures->hasGroundMaterials())
        if (const int known = textures->groundKnown(tex0Bits(c.tex0), texaBits(s.texa), c.clamp))
        {
            static uint64_t n[3], tris[3], fst[3];
            static const bool skip = [] { const char *e = std::getenv("PS2X_WORLD_KEY"); return e && std::atoi(e) == 2; }();
            ++n[known];
            tris[known] += count;
            if (s.prim.fst) ++fst[known];
            if ((n[1] + n[2]) % 20000 == 1)
                std::fprintf(stderr, "[ground:plain] draws with a floor texture and no mesh: numbered %llu (%llu triangles, fst %llu), fallback %llu (%llu triangles, fst %llu); this one tbp=%04x prim=%d abe=%d\n",
                             (unsigned long long)n[1], (unsigned long long)tris[1], (unsigned long long)fst[1], (unsigned long long)n[2],
                             (unsigned long long)tris[2], (unsigned long long)fst[2], unsigned(c.tex0.tbp0), int(s.prim.type), int(s.prim.abe));
            // owner 2026-12-17: with the full stage ground drawn, the game's own ground pieces that come as plain
            // triangles (clipped at the screen's edge by the game, so no decoded mesh) lie over it with the game's
            // texture: left out, as the decoded patches are
            if (skip || (known == 1 && native::Scene::stageGroundFull())) return Add::Ok;
        }
    if (s.prim.tme && !keyUntextured)
    {
        const uint32_t psm = c.tex0.psm & 0x3Fu;
        const bool pal = psm == 0x13 || psm == 0x14 || psm == 0x1B || psm == 0x24 || psm == 0x2C;
        if (!pal && psm != 0x00 && psm != 0x01 && psm != 0x02 && psm != 0x0A) return refuse(R::RefuseTexFormat, __LINE__);
        if (pal && c.tex0.csm != 0) return refuse(R::RefuseClutCsm2, __LINE__);   // CSM2 palettes
        if (c.tex0.tw > 10 || c.tex0.th > 10) return refuse(R::RefuseTexSize, __LINE__);
        const uint32_t wms = c.clamp & 3u, wmt = (c.clamp >> 2) & 3u;
        const uint32_t minu = (c.clamp >> 4) & 0x3FFu, maxu = (c.clamp >> 14) & 0x3FFu;
        const uint32_t minv = (c.clamp >> 24) & 0x3FFu, maxv = (c.clamp >> 34) & 0x3FFu;
        const uint32_t tw = 1u << c.tex0.tw, th = 1u << c.tex0.th;
        const uint32_t mmag = (c.tex1 >> 5) & 1u, mmin = (c.tex1 >> 6) & 7u;
        d.linear = mmag != 0u || mmin == 1u || (mmin & 4u) != 0u;
        flags |= 1u | (uint32_t(c.tex0.tfx & 3u) << 1) | (uint32_t(c.tex0.tcc & 1u) << 3) | (wms << 11) | (wmt << 22);
        if (s.prim.fst) flags |= 1u << 5;
        if (d.linear) flags |= 1u << 21;
        st.texelScale[0] = 1.0f / float(tw) / 16.0f;
        st.texelScale[1] = 1.0f / float(th) / 16.0f;
        st.tex0 = c.tex0.tbp0 | (uint32_t(c.tex0.tbw) << 14) | (psm << 20) | (uint32_t(c.tex0.tw) << 26);
        st.tex1 = uint32_t(c.tex0.th) | (uint32_t(c.tex0.cbp) << 4) | (uint32_t(c.tex0.cpsm & 15u) << 18) |
                  (uint32_t(s.texa.aem ? 1u : 0u) << 22);
        st.texa = uint32_t(s.texa.ta0) | (uint32_t(s.texa.ta1) << 8);
        st.regionU = minu | (maxu << 10);
        st.regionV = minv | (maxv << 10);
        // M2: texture filtering for 3D surfaces (perspective STQ, not 2D sprites at their texels): bilinear, the
        // texture's mip levels blended (trilinear) and anisotropic taps along the footprint's long axis
        const uint32_t filterTaps = s.prim.fst ? 0u : uint32_t(native::Scene::textureFilter());
        const uint32_t mxl = uint32_t(c.tex1 >> 2) & 7u;
        if (filterTaps)
        {
            uint32_t tapsLog2 = 0;
            while ((2u << tapsLog2) <= filterTaps) ++tapsLog2;
            const bool fixedLevel = (c.tex1 & 1u) != 0u;
            const uint32_t k = uint32_t(c.tex1 >> 32) & 0xFFFu;
            st.mip = std::min(mxl, 6u) | (uint32_t(fixedLevel) << 3) | (tapsLog2 << 4) | (k << 7);
            flags |= (1u << 24) | (1u << 21);   // filtering on, always bilinear
            // the game's levels: MIPTBP1/2, or (MTBA) packed after level 0 with half the buffer width each
            uint32_t base = c.tex0.tbp0, bw = c.tex0.tbw;
            const uint32_t bits = psm == 0x13 ? 8u : psm == 0x14 ? 4u : (psm == 0x02 || psm == 0x0A) ? 16u :
                                  (psm == 0x1B || psm == 0x24 || psm == 0x2C) ? 32u : 32u;
            const bool autoBase = ((c.tex1 >> 9) & 1u) != 0u && c.miptbp1 == 0u;
            for (uint32_t l = 1; l <= std::min(mxl, 6u); ++l)
            {
                uint32_t lb, lw;
                if (autoBase)
                {
                    const uint32_t pw = std::max(1u, tw >> (l - 1u)), ph = std::max(1u, th >> (l - 1u));
                    base += std::max(1u, pw * ph * bits / 8u / 256u);
                    bw = std::max(1u, bw / 2u);
                    lb = base; lw = bw;
                }
                else
                {
                    const uint64_t reg = l <= 3u ? c.miptbp1 : c.miptbp2;
                    const uint32_t shift = ((l - 1u) % 3u) * 20u;
                    lb = uint32_t(reg >> shift) & 0x3FFFu;
                    lw = uint32_t(reg >> (shift + 14u)) & 0x3Fu;
                }
                st.mipBase[l - 1u] = lb | (lw << 14);
            }
        }
        // M1 step 2b: a texture that is one of the pictures (the game reading what it drew: screen effects, the copy
        // to the displayed buffer) is read from the high-resolution picture, not from VRAM
        const Impl::Surface *pic = nullptr;
        pictureSource = ~0u;
        if (psm == kCT32)
            for (const Impl::Surface &sf : m_impl->surfaces)
                if (sf.color && sf.valid && sf.fpsm == kCT32 && c.tex0.tbp0 == sf.fbp * 32u && c.tex0.tbw == sf.fbw)
                    pic = &sf;
        uint32_t hdRect[4];
        if (pic)
        {
            readsPicture = true;
            readsOwnPicture = c.frame.fbp == pic->fbp;
            readPictureFbp = pic->fbp;
            d.texture = readsOwnPicture ? pic->copy : pic->color;
            flags |= (1u << 20) | (1u << 25);
            st.hdRect[0] = 0.0f; st.hdRect[1] = 0.0f; st.hdRect[2] = float(pic->pw); st.hdRect[3] = float(pic->ph);
            st.pad[0] = m_impl->hdSlot(d.texture);
            // the pages it samples (the queue's draws there come first): the texels its vertices span, else all
            double u0 = 1e30, v0 = 1e30, u1 = -1e30, v1 = -1e30;
            bool spanKnown = true;
            for (size_t i = 0; i < count && spanKnown; ++i)
                for (uint32_t q = 0; q < primVertexCount(i); ++q)
                {
                    const GSVertex &pv = primVertex(i, q);
                    double u, v;
                    if (s.prim.fst) { u = pv.u / 16.0; v = pv.v / 16.0; }
                    else if (pv.q > 0.0f) { u = double(pv.s) / pv.q * tw; v = double(pv.t) / pv.q * th; }
                    else { spanKnown = false; break; }
                    u0 = std::min(u0, u); u1 = std::max(u1, u); v0 = std::min(v0, v); v1 = std::max(v1, v);
                }
            const double padding = d.linear ? 1.0 : 0.5;
            pictureSource = pic->fbp;
            if (spanKnown && u1 >= u0 && v1 >= v0) { pictureSpan[0] = u0; pictureSpan[1] = v0; pictureSpan[2] = u1; pictureSpan[3] = v1; }
            else pictureSource = ~0u;
            if (spanKnown && u1 >= u0 && v1 >= v0)
            {
                const uint32_t x0 = uint32_t(std::clamp(std::floor(u0 - padding), 0.0, double(pic->pw - 1u)));
                const uint32_t y0 = uint32_t(std::clamp(std::floor(v0 - padding), 0.0, double(pic->ph - 1u)));
                const uint32_t x1 = uint32_t(std::clamp(std::ceil(u1 + padding), double(x0 + 1u), double(pic->pw)));
                const uint32_t y1 = uint32_t(std::clamp(std::ceil(v1 + padding), double(y0 + 1u), double(pic->ph)));
                markPages(texPages, c.tex0.tbp0, c.tex0.tbw, psm, x0, y0, x1 - x0, y1 - y0);
            }
            else
                markPages(texPages, c.tex0.tbp0, c.tex0.tbw, psm, 0, 0, pic->pw, pic->ph);
        }
        else if ((d.texture = m_impl->replacement(textures, tex0Bits(c.tex0), texaBits(s.texa), c.clamp, hdRect)))
        {
            flags |= 1u << 20;
            for (int k = 0; k < 4; ++k) st.hdRect[k] = float(hdRect[k]);
            d.anisotropy = uint8_t(filterTaps);
            st.pad[0] = m_impl->hdSlot(d.texture);   // its index in the group's HD array
        }
        else
        {
            markVramPages();
            // Issue 103 step 3: each level the shader reads, decoded once into an image of the texture cache. The
            // image covers every texel the wrap modes can reach (region modes: up to MIN|MAX), so the shader's own
            // wrapping and filtering stay as they are and only its fetch changes.
            if (textureCacheOn())
            {
                const bool clut16 = pal && (c.tex0.cpsm & 0xFu) != 0u;   // CT16/CT16S palettes use TEXA
                const bool usesTexa = clut16 || psm == 0x01 || psm == 0x02 || psm == 0x0A;
                const uint32_t texaKey = usesTexa ? (uint32_t(s.texa.ta0) | (uint32_t(s.texa.ta1) << 8) | (uint32_t(s.texa.aem ? 1u : 0u) << 16)) : 0u;
                const auto extent = [](uint32_t size, uint32_t mode, uint32_t lo, uint32_t hi, uint32_t level) {
                    uint32_t e = std::max(1u, size >> level);
                    if (mode >= 2u) e = std::max(e, ((lo | hi) >> level) + 1u);
                    return std::min(e, 1024u);
                };
                // M3: filtered 3D surfaces whose wrap modes a sampler can do (repeat, clamp): one image with mip levels
                // made from level 0 (box filter), sampled by the GPU's trilinear anisotropic filter. (The game's own
                // levels are not taken from the cache: decoded there they did not match what the draw reads from VRAM,
                // an open question in work-step3.md; the shader's taps read them from VRAM.)
                if (filterTaps && wms <= 1u && wmt <= 1u)
                {
                    uint32_t mips = 1;
                    while ((std::max(tw, th) >> (mips - 1u)) > 1u) ++mips;
                    std::bitset<512> pages;
                    markPages(pages, c.tex0.tbp0, c.tex0.tbw, psm, 0, 0, tw, th);
                    Impl::TexKey key{c.tex0.tbp0, c.tex0.tbw, psm, pal ? uint32_t(c.tex0.cbp) : 0u,
                                     pal ? uint32_t(c.tex0.cpsm & 0xFu) : 0u, texaKey, tw, th, mips, 0u};
                    if (pal) markPages(pages, key.cbp, 1, key.cpsm, 0, 0, 16, 16);
                    ImageHandle image;
                    const uint32_t slot = m_impl->cachedTexture(key, pages, &image);
                    if (slot != ~0u)
                    {
                        flags |= 1u << 29;
                        st.regionU |= slot << 20;
                        d.texture = image;   // (its sampler: the run's anisotropic one, as an HD replacement's)
                        d.anisotropy = uint8_t(filterTaps);
                        d.linear = true;
                    }
                }
                else
                {
                    // level 0 from the cache (flag 28); the game's smaller levels (M2's taps) from VRAM: slot 0xFFF
                    Impl::TexKey key{c.tex0.tbp0, c.tex0.tbw, psm, pal ? uint32_t(c.tex0.cbp) : 0u,
                                     pal ? uint32_t(c.tex0.cpsm & 0xFu) : 0u, texaKey,
                                     extent(tw, wms, minu, maxu, 0), extent(th, wmt, minv, maxv, 0)};
                    std::bitset<512> pages;
                    markPages(pages, key.tbp, key.tbw, psm, 0, 0, key.w, key.h);
                    if (pal) markPages(pages, key.cbp, 1, key.cpsm, 0, 0, 16, 16);
                    const uint32_t slot = m_impl->cachedTexture(key, pages);
                    if (slot != ~0u)
                    {
                        flags |= 1u << 28;
                        st.regionU |= slot << 20;
                        for (uint32_t l = 1; l <= (st.mip & 7u); ++l) st.mipBase[l - 1u] |= 0xFFFu << 20;
                    }
                }
            }
        }
    }
    probe.at(ps2x::waittimes::AddLight);
    if (s.prim.fge) flags |= 1u << 4;
    if (ate) flags |= (1u << 6) | (atst << 7);
    if (c.fba & 1u) flags |= 1u << 10;
    // Phase 2: per-pixel lighting with the program's own light (Gouraud draws only: flat ones keep one colour).
    // Phase 3: the world programs light the vertex's own colour (flag 18: that colour comes in place of the output).
    // Props (trees, fences) are not lit by their program: they keep their output colours.
    if (native::Scene::perPixelLighting() && s.prim.iip && lightable)
    {
        flags |= 1u << 16;
        if (worldLight) flags |= 1u << 18;
        sunLight(*mesh, st.light);   // issue 145: one sun
        for (int k = 0; k < 3; ++k)
        {
            st.lightColor[k] = mesh->lightColor[k];
            st.ambient[k] = mesh->ambient[k];
            st.maxColor[k] = mesh->maxColor[k];
        }
    }
    // Issue 108 step 0: the shine census (PS2X_SHINE_CENSUS) counts the textures characters are drawn with
    if ((flags & 1u) && character && !readsPicture && textures && textures->censusOn())
        textures->countCharacterDraw(tex0Bits(c.tex0), texaBits(s.texa), c.clamp);
    // Issue 126 step 0: and the world's into ground.tsv: decoded terrain, buildings, props, and plain 3D triangles
    // (STQ, not sprites: what no decoder took)
    if ((flags & 1u) && !character && !characterLike && !readsPicture && textures && textures->censusOn())
    {
        const char kind = !mesh ? (!s.prim.fst && s.prim.type != GS_PRIM_SPRITE ? 's' : 0)
                          : mesh->kind == native::Kind::Terrain  ? 't'
                          : mesh->kind == native::Kind::Building ? 'b'
                          : mesh->kind == native::Kind::Prop     ? 'p' : 0;
        if (kind) textures->countGroundDraw(tex0Bits(c.tex0), texaBits(s.texa), c.clamp, kind);
    }
    // Specular highlights: a character's texture with a shine map (textures/<serial>/replacements/<name>.spec.png)
    // gets a highlight from the program's light (flag 26; the map's index and the strength in pad[1])
    if ((flags & 1u) && (flags & (1u << 16)) && character && !readsPicture && native::Scene::specular() && textures &&
        textures->hasShineMaps())
    {
        uint32_t shineRect[4];
        // issue 118: SPECULAR PBR asks for the texture's .pbr map first (bit 31), and shades PBR (bit 30) with either
        const bool pbr = native::Scene::specularPbr();
        bool isPbr = false;
        if (ImageHandle map = m_impl->replacement(textures, tex0Bits(c.tex0), texaBits(s.texa), c.clamp, shineRect, true, pbr, &isPbr))
        {
            flags |= 1u << 26;
            if (!(flags & (1u << 20)))   // without an HD replacement the map covers the same texels one would
                for (int k = 0; k < 4; ++k) st.hdRect[k] = float(shineRect[k]);
            if (isPbr) flags |= (1u << 30) | (1u << 31);   // issue 118: PBR shading with the .pbr map (without one: as ON)
            uint32_t strength = uint32_t(std::lround(native::Scene::specularMax() * 65535.0f));
            // DW5XL-DEBUG issue 118 (PS2X_SHINE_ID_VIEW=1): the draw's pixels are painted with its map's number instead
            // (native_draw.frag; the number in place of the strength), one [shine:id] line per map: tests measure each
            // texture's pixels
            if (shineIdView())
            {
                static std::unordered_map<const void *, uint32_t> ids;
                auto it = ids.find(map.get());
                if (it == ids.end())
                {
                    it = ids.emplace(map.get(), uint32_t(ids.size() + 1u)).first;
                    gs::TextureName n;
                    const std::string name = textures->name(tex0Bits(c.tex0), texaBits(s.texa), n, nullptr, c.clamp)
                                                 ? gs::GSTextureReplacer::fileName(n) : std::string("?");
                    std::printf("[shine:id] id=%u pbr=%d texture=%s\n", it->second, isPbr ? 1 : 0, name.c_str());
                }
                strength = it->second & 0xFFFFu;
            }
            st.pad[1] = (m_impl->hdSlot(map) & 0xFFFFu) | (strength << 16);
            ++native::counters().shineDraws;
            if (isPbr) ++native::counters().pbrDraws;
        }
    }
    // Issue 126 (GROUND DEPTH): decoded terrain whose texture has a height map (<name>.height.png) gets parallax
    // occlusion mapping (flag 15; pad[1]: the map's index (16 bits) and the relief's height in 1/256 view units). The
    // floor's programs light nothing themselves (issue 129: light 0): the relief is shaded by the frame's sun (the
    // first character's light, as the sky takes it), in the light slot those draws leave unused.
    if ((flags & 1u) && mesh && mesh->kind == native::Kind::Terrain && !readsPicture && native::Scene::parallax() && textures &&
        textures->hasHeightMaps())
    {
        uint32_t heightRect[4];
        if (ImageHandle map = m_impl->replacement(textures, tex0Bits(c.tex0), texaBits(s.texa), c.clamp, heightRect, true, false, nullptr, true))
        {
            flags |= 1u << 15;
            if (!(flags & (1u << 20)))   // without an HD replacement the map covers the same texels one would
                for (int k = 0; k < 4; ++k) st.hdRect[k] = float(heightRect[k]);
            const uint32_t depth = uint32_t(std::lround(std::min(native::Scene::parallaxDepth(), 127.0f) * 256.0f));   // (bit 31: issue 131's materials)
            st.pad[1] = (m_impl->hdSlot(map) & 0xFFFFu) | (std::min(depth, 0xFFFFu) << 16);
            const bool unlit = mesh->light[0] == 0.0f && mesh->light[1] == 0.0f && mesh->light[2] == 0.0f;
            if (unlit) for (int k = 0; k < 3; ++k) st.light[k] = m_light[k];
            else sunLight(*mesh, st.light);   // issue 145: one sun
            ++native::counters().parallaxDraws;
        }
    }
    // Issue 131 (GROUND MODERN): decoded floor whose texture is in ground_materials.txt draws its material, placed by
    // the point's position in the stage (each ground run's model space is the stage's: its transform inverted), with
    // issue 126's relief; flag 15 with pad[1] bit 31 and the draw's index in m_grounds.
    // DW5XL-DEBUG (PS2X_GROUND_TRACE=1): why floor draws get or do not get a material, every 200000 terrain draws.
    static const bool groundTrace = std::getenv("PS2X_GROUND_TRACE") != nullptr;
    if (groundTrace && mesh && mesh->kind != native::Kind::Character && mesh->kind != native::Kind::Weapon && !mesh->vertices.empty())
    {
        // every world kind by texture: draws, vertices, how many lie flat (height range under 8 % of the width)
        struct KindCount { uint64_t draws = 0, vertices = 0, flat = 0, flatVertices = 0; };
        static std::map<std::array<uint64_t, 4>, KindCount> byKind;
        static uint64_t seen = 0;
        float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
        for (const native::Vertex &v : mesh->vertices)
            for (int k = 0; k < 3; ++k) { lo[k] = std::min(lo[k], v.pos[k]); hi[k] = std::max(hi[k], v.pos[k]); }
        const bool flat = (hi[1] - lo[1]) < 0.08f * std::max(hi[0] - lo[0], hi[2] - lo[2]);
        KindCount &kc = byKind[{uint64_t(mesh->kind), (flags & 1u) ? tex0Bits(c.tex0) & 0x3FFFu : 0xFFFFull, uint64_t(s.prim.abe ? 1 : 0), uint64_t(readsPicture ? 1 : 0)}];
        ++kc.draws;
        kc.vertices += mesh->vertices.size();
        if (flat) { ++kc.flat; kc.flatVertices += mesh->vertices.size(); }
        if (++seen % 400000 == 0)
            for (const auto &[key, k] : byKind)
                if (k.vertices > 20000)
                    std::fprintf(stderr, "[ground:trace:kind] kind=%llu tbp=%04llx blend=%llu readsPicture=%llu draws=%llu vertices=%llu flatDraws=%llu flatVertices=%llu\n",
                                 (unsigned long long)key[0], (unsigned long long)key[1], (unsigned long long)key[2], (unsigned long long)key[3],
                                 (unsigned long long)k.draws, (unsigned long long)k.vertices, (unsigned long long)k.flat, (unsigned long long)k.flatVertices);
    }
    if (groundTrace && mesh && mesh->kind == native::Kind::Terrain)
    {
        static uint64_t n[6];
        ++n[0];
        if (flags & 1u) ++n[1];
        if (readsPicture) ++n[2];
        if (native::Scene::groundModern()) ++n[3];
        if (textures && textures->hasGroundMaterials()) ++n[4];
        if ((flags & 1u) && textures && textures->groundFor(tex0Bits(c.tex0), texaBits(s.texa), c.clamp)) ++n[5];
        // per texture and ground layout: draws, triangles' worth of vertices, listed or not
        // issue 137 step 1: tris = strip triangles; noNormal = a corner without a normal; off30 = corner normal more than
        // 30 degrees from the triangle's own direction; tilt30/tilt60 = the triangle that far from level
        struct TexCount { uint64_t draws = 0, vertices = 0, tris = 0, noNormal = 0, off30 = 0, tilt30 = 0, tilt60 = 0; bool listed = false; };
        static std::map<std::pair<uint64_t, int>, TexCount> byTex;
        {
            TexCount &tc = byTex[{tex0Bits(c.tex0), int(mesh->groundLayout)}];
            ++tc.draws;
            tc.vertices += mesh->vertices.size();
            for (size_t i = 2; i < mesh->vertices.size(); ++i)
            {
                const native::Vertex &a = mesh->vertices[i - 2], &b2 = mesh->vertices[i - 1], &c2 = mesh->vertices[i];
                if (c2.noKick) continue;
                const float e1[3] = {b2.pos[0] - a.pos[0], b2.pos[1] - a.pos[1], b2.pos[2] - a.pos[2]};
                const float e2[3] = {c2.pos[0] - a.pos[0], c2.pos[1] - a.pos[1], c2.pos[2] - a.pos[2]};
                const float g[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
                const float gl = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
                if (gl < 1e-9f) continue;
                ++tc.tris;
                const float nl2 = std::sqrt(c2.normal[0] * c2.normal[0] + c2.normal[1] * c2.normal[1] + c2.normal[2] * c2.normal[2]);
                if (nl2 < 1e-6f) ++tc.noNormal;
                else if (std::fabs(g[0] * c2.normal[0] + g[1] * c2.normal[1] + g[2] * c2.normal[2]) / (gl * nl2) < 0.866f) ++tc.off30;
                // (positions are in view space: the tilt against the stage's up, the view matrix's second column)
                const float up[3] = {mesh->modelToView[0][1], mesh->modelToView[1][1], mesh->modelToView[2][1]};
                const float ul = std::sqrt(up[0] * up[0] + up[1] * up[1] + up[2] * up[2]);
                const float cosTilt = ul > 1e-9f ? std::fabs(g[0] * up[0] + g[1] * up[1] + g[2] * up[2]) / (gl * ul) : 1.0f;
                if (cosTilt < 0.866f) ++tc.tilt30;
                if (cosTilt < 0.5f) ++tc.tilt60;
            }
            tc.listed = (flags & 1u) && textures && textures->groundFor(tex0Bits(c.tex0), texaBits(s.texa), c.clamp);
        }
        if (n[0] % 200000 == 0)
            for (const auto &[key, tc] : byTex)
                std::fprintf(stderr, "[ground:trace:tex] tex0=%016llx tbp=%04x layout=%d draws=%llu vertices=%llu listed=%d tris=%llu noNormal=%llu off30=%llu tilt30=%llu tilt60=%llu\n", (unsigned long long)key.first,
                             unsigned(key.first & 0x3FFFu), key.second, (unsigned long long)tc.draws, (unsigned long long)tc.vertices, tc.listed ? 1 : 0, (unsigned long long)tc.tris, (unsigned long long)tc.noNormal,
                             (unsigned long long)tc.off30, (unsigned long long)tc.tilt30, (unsigned long long)tc.tilt60);
        if (n[0] % 200000 == 1)
        {
            TextureName tn;
            const bool named = textures && textures->name(tex0Bits(c.tex0), texaBits(s.texa), tn, nullptr, c.clamp);
            std::fprintf(stderr, "[ground:trace] terrain=%llu textured=%llu readsPicture=%llu modern=%llu listFile=%llu listed=%llu; this draw named=%d %016llx-%016llx-%08x region %ux%u\n",
                         (unsigned long long)n[0], (unsigned long long)n[1], (unsigned long long)n[2], (unsigned long long)n[3],
                         (unsigned long long)n[4], (unsigned long long)n[5], named ? 1 : 0, (unsigned long long)tn.tex0Hash,
                         (unsigned long long)tn.clutHash, unsigned(tn.bits), unsigned(tn.regionWidth), unsigned(tn.regionHeight));
        }
    }
    if ((flags & 1u) && mesh && mesh->kind == native::Kind::Terrain && !readsPicture && native::Scene::groundModern() &&
        textures && textures->hasGroundMaterials())
        if (const GSTextureReplacer::GroundEntry *ge = textures->groundFor(tex0Bits(c.tex0), texaBits(s.texa), c.clamp))
            if (const GSTextureReplacer::GroundMaterial *gm = textures->groundMaterial(m_impl->device, ge->material))
            {
                GroundInfo g{};
                if (invertRows(mesh->modelToView, g.world))
                {
                    std::memcpy(g.mean, gm->mean, sizeof(g.mean));
                    g.albedo = m_impl->hdSlot(gm->albedo);
                    g.normal = m_impl->hdSlot(gm->normal);
                    // DW5XL-DEBUG PS2X_GROUND_SIZE=<factor>: every material's repeat size times this (tuning)
                    static const float sizeFactor = [] { const char *e = std::getenv("PS2X_GROUND_SIZE"); const float v = e ? float(std::atof(e)) : 1.0f; return v > 0.0f ? v : 1.0f; }();
                    g.invSize = 1.0f / (gm->size * ge->scale * sizeFactor);
                    // owner 2026-12-17: no relief march for now (the surface must first be steady);
                    // DW5XL-DEBUG PS2X_GROUND_DEPTH=<factor> brings the materials' depth back (1: as material.txt)
                    static const float depthFactor = [] { const char *e = std::getenv("PS2X_GROUND_DEPTH"); return e ? float(std::atof(e)) : 0.0f; }();
                    g.depth = gm->depth * depthFactor;
                    g.flags = (ge->layer ? 1u : 0u) | (gm->regular ? 4u : 0u);   // 4: a pattern, repeated as it is
                    if (ge->tint[0] >= 0.0f)
                    {
                        g.flags |= 2u;
                        for (int k = 0; k < 3; ++k) g.tint[k] = ge->tint[k] / 255.0f;
                    }
                    // Issue 141: a cell of the full stage ground next to another material mixes that material in by
                    // its corners' shares (the vertex alpha) and both materials' heights: the other material's
                    // record goes first, this one points at it (flags bit 3; the draw's own alpha is then opaque).
                    // The builder asked groundMixable before; should the other be missing all the same, the
                    // material mixes with itself (the alpha is a share, never the draw's).
                    // Issue 146: the floor from the stage's weight map. The stage's floor textures' records lie in
                    // a row (one per texture number; a texture without a material takes this draw's), this draw's
                    // record names the row (under), the map (albedo), 1 / the stage's size (pad 0, 1) and the
                    // number of textures (pad 2); flags bit 4.
                    const std::shared_ptr<const native::StageGround> splatStage = mesh->groundSplat ? native::stageGround() : nullptr;
                    if (splatStage && !splatStage->weights.empty())
                    {
                        if (!m_splatValid || std::memcmp(m_splatWorld, g.world, sizeof(g.world)) != 0)
                        {
                            m_splatBase = uint32_t(m_grounds.size());
                            for (uint32_t t = 0; t < splatStage->weightTextures; ++t)
                            {
                                GroundInfo u = g;
                                const uint64_t tex0 = t < splatStage->textureTex0.size() ? splatStage->textureTex0[t] : 0;
                                if (tex0)
                                    if (const GSTextureReplacer::GroundEntry *ue = textures->groundFor(tex0, texaBits(s.texa), c.clamp))
                                        if (const GSTextureReplacer::GroundMaterial *um = textures->groundMaterial(m_impl->device, ue->material))
                                        {
                                            std::memcpy(u.mean, um->mean, sizeof(u.mean));
                                            u.albedo = m_impl->hdSlot(um->albedo);
                                            u.normal = m_impl->hdSlot(um->normal);
                                            u.invSize = 1.0f / (um->size * ue->scale * sizeFactor);
                                            u.depth = um->depth * depthFactor;
                                            u.flags = um->regular ? 4u : 0u;
                                            if (ue->tint[0] >= 0.0f)
                                            {
                                                u.flags |= 2u;
                                                for (int k = 0; k < 3; ++k) u.tint[k] = ue->tint[k] / 255.0f;
                                            }
                                        }
                                u.flags &= ~1u;
                                m_grounds.push_back(u);
                            }
                            std::memcpy(m_splatWorld, g.world, sizeof(g.world));
                            m_splatValid = true;
                        }
                        g.under = m_splatBase;
                        g.flags = (g.flags & ~1u) | 16u;
                        g.albedo = m_impl->hdSlot(m_impl->splatMap(splatStage));
                        g.pad[0] = 1.0f / (float(splatStage->gridW - 1u) * splatStage->spacing);
                        g.pad[1] = 1.0f / (float(splatStage->gridD - 1u) * splatStage->spacing);
                        g.pad[2] = float(splatStage->weightTextures);
                    }
                    else if (mesh->groundUnderTex0)
                    {
                        GroundInfo u = g;
                        if (const GSTextureReplacer::GroundEntry *ue = textures->groundFor(mesh->groundUnderTex0, texaBits(s.texa), c.clamp))
                            if (const GSTextureReplacer::GroundMaterial *um = textures->groundMaterial(m_impl->device, ue->material))
                            {
                                std::memcpy(u.mean, um->mean, sizeof(u.mean));
                                u.albedo = m_impl->hdSlot(um->albedo);
                                u.normal = m_impl->hdSlot(um->normal);
                                u.invSize = 1.0f / (um->size * ue->scale * sizeFactor);
                                u.flags = um->regular ? 4u : 0u;
                                if (ue->tint[0] >= 0.0f)
                                {
                                    u.flags |= 2u;
                                    for (int k = 0; k < 3; ++k) u.tint[k] = ue->tint[k] / 255.0f;
                                }
                            }
                        // DW5XL-DEBUG PS2X_GROUND_KEY=2: the other material's share painted magenta
                        static const bool mixKey = [] { const char *e = std::getenv("PS2X_GROUND_KEY"); return e && *e == '2'; }();
                        if (mixKey) { u.flags |= 2u; u.tint[0] = 1.0f; u.tint[1] = 0.0f; u.tint[2] = 1.0f; }
                        m_grounds.push_back(u);
                        g.under = uint32_t(m_grounds.size() - 1u);
                        g.flags |= 8u;
                    }
                    // DW5XL-DEBUG PS2X_GROUND_KEY=1: floor drawn with a material is painted green (what is not is the game's)
                    // (=2, issue 141: see above)
                    static const int groundKey = [] { const char *e = std::getenv("PS2X_GROUND_KEY"); return e ? (*e == '2' ? 2 : 1) : 0; }();
                    if (groundKey == 1) { g.flags |= 2u; g.tint[0] = 0.0f; g.tint[1] = 1.0f; g.tint[2] = 0.0f; }
                    if (m_grounds.empty() || std::memcmp(&m_grounds.back(), &g, sizeof(g)) != 0) m_grounds.push_back(g);
                    flags |= 1u << 15;
                    st.pad[1] = 0x80000000u | uint32_t(m_grounds.size() - 1u);
                    const bool unlit = mesh->light[0] == 0.0f && mesh->light[1] == 0.0f && mesh->light[2] == 0.0f;
                    if (unlit) for (int k = 0; k < 3; ++k) st.light[k] = m_light[k];
                    else sunLight(*mesh, st.light);   // issue 145: one sun
                    ++native::counters().groundMaterialDraws;
                }
            }
    const uint32_t csel = (c.alpha >> 4) & 3u;
    flags |= csel << 13;
    // Shadows: characters, their weapons, buildings, trees and fences cast them (the terrain only receives: the ground pass).
    // Characters receive them while drawn; the world drawn before the first character gets them from the ground
    // pass, the world drawn after it (flag 19) as the ground does.
    // issue 116: traced sun shadows replace the maps (no casters for them, nothing receives them)
    if (shadowsOn && m_shadow.valid && (character || m_frameBuilt)) flags |= (1u << 17) | (characterLike ? 0u : 1u << 19);
    if ((flags & 1u) && !(flags & (1u << 24)) && !compactVertices && spriteAligned(prims, count, d.linear)) flags |= 1u << 27;   // issue 101
    st.flags = flags;
    st.alphaRef = aref;
    st.fix = float((c.alpha >> 32) & 0xFFu) / 128.0f;
    st.fogColor = uint32_t(s.fogR) | (uint32_t(s.fogG) << 8) | (uint32_t(s.fogB) << 16);
    if (joinable && !readsPicture && !textureCacheOn() && !(textures && textures->censusOn()) && !shineIdView())
    {
        join.valid = true;
        join.state = s;
        join.kind = mesh->kind;
        std::memcpy(join.light, mesh->light, sizeof(join.light));
        std::memcpy(join.lightColor, mesh->lightColor, sizeof(join.lightColor));
        std::memcpy(join.ambient, mesh->ambient, sizeof(join.ambient));
        std::memcpy(join.maxColor, mesh->maxColor, sizeof(join.maxColor));
        join.textures = textures;
        join.frameBuilt = m_frameBuilt;
        join.shadowValid = m_shadow.valid;
        join.draw = d;
        join.st = st;
        join.flags = flags;
        join.texMode = !s.prim.tme ? 0 : (flags & (1u << 20)) ? 1 : 2;
    }
    if (joinable) ++native::counters().meshJoinMissed;
    }
    else
    {
        // the batch before had this state: its results; this batch's own texel pages; the counts a batch adds
        d = join.draw;
        st = join.st;
        flags = join.flags;
        if (join.texMode == 2) markVramPages();
        if (flags & (1u << 16))   // lit per pixel: this batch's own light (the non-terrain kinds set nothing else from it)
        {
            sunLight(*mesh, st.light);   // issue 145: one sun
            for (int k = 0; k < 3; ++k)
            {
                st.lightColor[k] = mesh->lightColor[k];
                st.ambient[k] = mesh->ambient[k];
                st.maxColor[k] = mesh->maxColor[k];
            }
        }
        if (!sameLight) ++native::counters().meshJoinWhy[5];   // DW5XL-DEBUG: joined with another light
        if (flags & (1u << 26))
        {
            ++native::counters().shineDraws;
            if (flags & (1u << 30)) ++native::counters().pbrDraws;
        }
        join.valid = true;
        ++native::counters().meshJoined;
    }

    probe.at(ps2x::waittimes::AddVertices);
    // Vertices: positions from the 3D mesh (the projection the program uses) or the GS's own, everything else from
    // the GS vertices.
    // M1: above PS2 resolution the picture is shown whole each field (no interlacing), so the half-line shift between
    // fields (DW5: ofy 1936.5 / 1936.0) is dropped -- it would make the picture bob by half a line per field.
    const float ofx = c.xyoffset.ofx / 16.0f;
    const float ofy = nativeScale(m_scaleY) > 1.0f ? std::floor(c.xyoffset.ofy / 16.0f) : c.xyoffset.ofy / 16.0f;
    const double zmax = zpsm == kZ24 ? 16777215.0 : (zpsm == kZ16 || zpsm == kZ16S) ? 65535.0 : 4294967295.0;
    // issue 142 (one depth): a mesh point beyond its layer's far plane keeps its depth (its GS Z below 0) instead of
    // lying on the far plane
    const double zmin = mesh && native::Scene::oneDepth() ? -zmax : 0.0;
    const bool ps2 = !mesh || usePs2Positions();
    dv.reserve(count * (quad ? 6u : 3u));
    int32_t lo[2] = {INT32_MAX, INT32_MAX}, hi[2] = {INT32_MIN, INT32_MIN};
    // (issue 135: floor and ceil without the library call, the same result: in the range an int holds the value is
    // truncated and stepped; outside it the library's, as before)
    const auto floorInt = [](double x) -> int32_t {
        if (!(x > -2.0e9 && x < 2.0e9)) return int32_t(std::floor(x));
        const int32_t i = int32_t(x);
        return i - int32_t(x < double(i));
    };
    const auto ceilInt = [](double x) -> int32_t {
        if (!(x > -2.0e9 && x < 2.0e9)) return int32_t(std::ceil(x));
        const int32_t i = int32_t(x);
        return i + int32_t(x > double(i));
    };
    const auto bound = [&](double x, double y) {
        lo[0] = std::min(lo[0], floorInt(x)); lo[1] = std::min(lo[1], floorInt(y));
        hi[0] = std::max(hi[0], ceilInt(x)); hi[1] = std::max(hi[1], ceilInt(y));
    };
    // Issue 135 (profile: the vertex loop was 14 % of the GS worker): a compact draw's vertices are worked out once
    // per mesh vertex (a strip uses each in up to three triangles), with the same arithmetic as before.
    struct UniqueBound { int32_t lo[2], hi[2]; bool bad; };
    thread_local std::vector<Vertex> unique;
    thread_local std::vector<UniqueBound> uniqueBound;
    size_t uniqueCount = 0;
    // (Gouraud only: a flat triangle takes its last vertex's colour, which a shared vertex cannot hold; not the
    // static world kinds, whose triangle lists the world cache reads)
    const bool indexed = compactVertices && count != 0u && s.prim.iip && meshIndexedOn() && mesh->kind != native::Kind::Terrain &&
                         mesh->kind != native::Kind::Building && mesh->kind != native::Kind::Prop;
    // Issue 135 step 5a: the mesh's draw vertices as the VU1 thread made them, when it made them for this draw's
    // frame buffer offset and Z format: copied, with the part's bounds; nothing is worked out per vertex here
    bool vertsCopied = false;
    if (indexed)
    {
        const uint64_t target = native::drawTargetKey(c.xyoffset.ofx, c.xyoffset.ofy, zpsm);
        auto &n = native::counters();
        if (part && part->hasBound && !part->boundBad && !worldLight && mesh->drawTarget == target &&
            mesh->drawVertices.size() == mesh->vertices.size() && mesh->gsVertices.size() == mesh->vertices.size() &&
            vbase < mesh->drawVertices.size() && part->boundLo[0] <= part->boundHi[0])
        {
            uniqueCount = std::min<size_t>(mesh->drawVertices.size() - vbase, vtxCount);
            dv.reserve(uniqueCount);
            dv.append(reinterpret_cast<const Vertex *>(mesh->drawVertices.data() + vbase), uniqueCount);
            for (int k = 0; k < 2; ++k) { lo[k] = part->boundLo[k]; hi[k] = part->boundHi[k]; }
            vertsCopied = true;
            ++n.meshVertsCopied;
        }
        else
        {
            ++(mesh->drawTarget && mesh->drawTarget != target ? n.meshVertsOtherTarget : n.meshVertsWorked);
            native::noteDrawTarget(c.xyoffset.ofx, c.xyoffset.ofy, zpsm);
        }
    }
    if (compactVertices && !vertsCopied)
    {
        uniqueCount = std::min(mesh->vertices.size(), mesh->gsVertices.size());
        uniqueCount = vbase >= uniqueCount ? 0u : std::min<size_t>(uniqueCount - vbase, vtxCount);
        if (indexed) dv.reserve(uniqueCount);
        else unique.resize(uniqueCount);
        uniqueBound.resize(uniqueCount);
        for (size_t mi = 0; mi < uniqueCount; ++mi)
        {
            const GSVertex &pv = compactVertices[vbase + mi];
            const native::Vertex &mv = mesh->vertices[vbase + mi];
            UniqueBound &ub = uniqueBound[mi];
            Vertex v{};
            double x, y, z;
            ub.bad = false;
            if (ps2)
            {
                x = pv.x - ofx;
                y = pv.y - ofy;
                z = pv.z;
            }
            else
            {
                if (!(mv.pos[2] > 1e-3f))
                {
                    ub.bad = true;
                    if (indexed) dv.push_back(Vertex{});   // (keeps its number; a triangle that uses it refuses the draw)
                    continue;
                }
                x = double(mesh->camera.fx) * mv.pos[0] / mv.pos[2] + mesh->camera.cx - ofx;
                y = double(mesh->camera.fy) * mv.pos[1] / mv.pos[2] + mesh->camera.cy - ofy;
                z = double(mesh->camera.za) + double(mesh->camera.zb) / mv.pos[2];
            }
            std::memcpy(v.normal, mv.normal, sizeof(mv.normal));
            v.view[0] = mv.pos[0]; v.view[1] = mv.pos[1]; v.view[2] = mv.pos[2]; v.view[3] = 1.0f;
            if (worldLight)
                for (int ch = 0; ch < 3; ++ch) v.color[ch] = uint8_t(std::lround(std::clamp(mv.color[ch], 0.0f, 255.0f)));
            z = std::clamp(z, zmin, zmax);
            v.pos[0] = float(x);
            v.pos[1] = float(y);
            v.pos[2] = float(z / 4294967296.0);
            if (!worldLight) { v.color[0] = pv.r; v.color[1] = pv.g; v.color[2] = pv.b; }
            v.color[3] = pv.a;
            v.stqf[0] = pv.s; v.stqf[1] = pv.t; v.stqf[2] = pv.q;
            v.stqf[3] = pv.fog / 255.0f;
            ub.lo[0] = floorInt(x); ub.lo[1] = floorInt(y);
            ub.hi[0] = ceilInt(x); ub.hi[1] = ceilInt(y);
            if (indexed) dv.push_back(v);
            else unique[mi] = v;
        }
    }
    for (size_t t = vertsCopied ? count : 0u; t < count; ++t)
    {
        if (compactVertices)
        {
            // Issue 135: the mesh's own vertices, each worked out once above; a triangle copies its three
            const std::array<uint16_t, 3> ix = {uint16_t(meshIndex[t][0] - vbase), uint16_t(meshIndex[t][1] - vbase), uint16_t(meshIndex[t][2] - vbase)};
            if (ix[0] >= uniqueCount || ix[1] >= uniqueCount || ix[2] >= uniqueCount) return refuse(R::RefuseMeshData, __LINE__);
            if (indexed)
            {
                for (int k = 0; k < 3; ++k)
                {
                    const UniqueBound &ub = uniqueBound[ix[size_t(k)]];
                    if (ub.bad) return refuse(R::RefuseMeshData, __LINE__);
                    lo[0] = std::min(lo[0], ub.lo[0]); lo[1] = std::min(lo[1], ub.lo[1]);
                    hi[0] = std::max(hi[0], ub.hi[0]); hi[1] = std::max(hi[1], ub.hi[1]);
                }
                continue;
            }
            const Vertex &flat = unique[ix[2]];
            for (int k = 0; k < 3; ++k)
            {
                const uint16_t mi = ix[size_t(k)];
                const UniqueBound &ub = uniqueBound[mi];
                if (ub.bad) return refuse(R::RefuseMeshData, __LINE__);
                if (s.prim.iip) dv.push_back(unique[mi]);
                else
                {
                    Vertex v = unique[mi];
                    if (!worldLight) { v.color[0] = flat.color[0]; v.color[1] = flat.color[1]; v.color[2] = flat.color[2]; }
                    v.color[3] = flat.color[3];
                    dv.push_back(v);
                }
                lo[0] = std::min(lo[0], ub.lo[0]); lo[1] = std::min(lo[1], ub.lo[1]);
                hi[0] = std::max(hi[0], ub.hi[0]); hi[1] = std::max(hi[1], ub.hi[1]);
            }
            continue;
        }
        const GSPrimitiveBatch &tri = prims[t];
        if (sprite)
        {
            // A sprite: the rectangle between its two vertices; colour, Z and fog of the second, coordinates across.
            const GSVertex &a = tri.vertices[0], &b = tri.vertices[1];
            const double z = std::clamp(b.z, 0.0, zmax);
            const int corner[6][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 0}, {1, 1}, {0, 1}};
            for (const auto &k : corner)
            {
                Vertex v{};
                const double x = double(k[0] ? b.x : a.x) - ofx, y = double(k[1] ? b.y : a.y) - ofy;
                v.pos[0] = float(x); v.pos[1] = float(y); v.pos[2] = float(z / 4294967296.0);
                v.color[0] = b.r; v.color[1] = b.g; v.color[2] = b.b; v.color[3] = b.a;
                if (s.prim.fst) { v.stqf[0] = k[0] ? b.u : a.u; v.stqf[1] = k[1] ? b.v : a.v; v.stqf[2] = 1.0f; }
                else { v.stqf[0] = k[0] ? b.s : a.s; v.stqf[1] = k[1] ? b.t : a.t; v.stqf[2] = b.q; }
                v.stqf[3] = b.fog / 255.0f;
                dv.push_back(v);
            }
            {
                // the pixels it covers (centres inside, top-left rule): exact, so that strips side by side stay apart
                const double x0 = std::min(a.x, b.x) - ofx, x1 = std::max(a.x, b.x) - ofx;
                const double y0 = std::min(a.y, b.y) - ofy, y1 = std::max(a.y, b.y) - ofy;
                lo[0] = std::min(lo[0], int32_t(std::ceil(x0 - 0.5))); lo[1] = std::min(lo[1], int32_t(std::ceil(y0 - 0.5)));
                hi[0] = std::max(hi[0], int32_t(std::ceil(x1 - 0.5)) - 1); hi[1] = std::max(hi[1], int32_t(std::ceil(y1 - 0.5)) - 1);
            }
            continue;
        }
        if (line || point)
        {
            // A line: a quad one pixel wide along it (colour along it with Gouraud, else the second vertex's); a
            // point: the pixel it lands on.
            // (pixel p spans p .. p+1 here, so the quad runs through pixel centres: +0.5)
            const GSVertex &a = tri.vertices[0], &b = line ? tri.vertices[1] : tri.vertices[0];
            double ax = a.x - ofx + 0.5, ay = a.y - ofy + 0.5, bx = b.x - ofx + 0.5, by = b.y - ofy + 0.5;
            double nx = 0.0, ny = 0.0;
            if (point)
            {
                ax = std::floor(ax - 0.5) + 0.5; bx = ax;   // the pixel it lands on, whole
                ay = std::floor(ay - 0.5); by = ay + 1.0;
                nx = 0.5; ny = 0.0;
            }
            else
            {
                // one pixel thick across its minor axis, as the GS steps it (one pixel per step along the major axis)
                const double dx = bx - ax, dy = by - ay;
                if (std::abs(dx) < 1e-6 && std::abs(dy) < 1e-6) continue;
                if (std::abs(dx) >= std::abs(dy)) { nx = 0.0; ny = 0.5; }
                else { nx = 0.5; ny = 0.0; }
            }
            const GSVertex &flatColor = b;   // flat shading: the last vertex's colour, as the GS does
            const GSVertex *ends[2] = {&a, &b};
            const double ex[2] = {ax, bx}, ey[2] = {ay, by};
            const int corner[6][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 0}, {1, 1}, {0, 1}};   // [end][side]
            for (const auto &k : corner)
            {
                const GSVertex &pv = *ends[k[0]];
                const GSVertex &col = s.prim.iip ? pv : flatColor;
                Vertex v{};
                const double side = k[1] ? 1.0 : -1.0;
                const double x = ex[k[0]] + nx * side, y = ey[k[0]] + ny * side;
                v.pos[0] = float(x); v.pos[1] = float(y);
                v.pos[2] = float(std::clamp(double(pv.z), 0.0, zmax) / 4294967296.0);
                v.color[0] = col.r; v.color[1] = col.g; v.color[2] = col.b; v.color[3] = col.a;
                if (s.prim.fst) { v.stqf[0] = pv.u; v.stqf[1] = pv.v; v.stqf[2] = 1.0f; }
                else { v.stqf[0] = pv.s; v.stqf[1] = pv.t; v.stqf[2] = pv.q; }
                v.stqf[3] = pv.fog / 255.0f;
                bound(x, y);
                dv.push_back(v);
            }
            continue;
        }
        const GSVertex &flat = tri.vertices[2];
        for (int k = 0; k < 3; ++k)
        {
            const GSVertex &pv = tri.vertices[size_t(k)];
            Vertex v{};
            double x = 0, y = 0, z = 0;
            if (ps2)
            {
                x = pv.x - ofx;
                y = pv.y - ofy;
                z = pv.z;
            }
            if (mesh)
            {
                const uint16_t mi = meshIndex[t][size_t(k)];
                if (mi >= mesh->vertices.size()) return refuse(R::RefuseMeshData, __LINE__);
                const native::Vertex &mv = mesh->vertices[mi];
                if (!ps2)
                {
                    if (!(mv.pos[2] > 1e-3f)) return refuse(R::RefuseMeshData, __LINE__);
                    x = double(mesh->camera.fx) * mv.pos[0] / mv.pos[2] + mesh->camera.cx - ofx;
                    y = double(mesh->camera.fy) * mv.pos[1] / mv.pos[2] + mesh->camera.cy - ofy;
                    z = double(mesh->camera.za) + double(mesh->camera.zb) / mv.pos[2];
                }
                std::memcpy(v.normal, mv.normal, sizeof(mv.normal));
                v.view[0] = mv.pos[0]; v.view[1] = mv.pos[1]; v.view[2] = mv.pos[2]; v.view[3] = 1.0f;
                if (worldLight)
                    for (int ch = 0; ch < 3; ++ch) v.color[ch] = uint8_t(std::lround(std::clamp(mv.color[ch], 0.0f, 255.0f)));
            }
            z = std::clamp(z, zmin, zmax);
            v.pos[0] = float(x);
            v.pos[1] = float(y);
            v.pos[2] = float(z / 4294967296.0);
            const GSVertex &col = s.prim.iip ? pv : flat;
            if (!worldLight) { v.color[0] = col.r; v.color[1] = col.g; v.color[2] = col.b; }
            v.color[3] = col.a;
            if (s.prim.fst) { v.stqf[0] = pv.u; v.stqf[1] = pv.v; v.stqf[2] = 1.0f; }
            else { v.stqf[0] = pv.s; v.stqf[1] = pv.t; v.stqf[2] = pv.q; }
            v.stqf[3] = pv.fog / 255.0f;
            bound(x, y);
            dv.push_back(v);
        }
    }
    const int32_t rect[4] = {std::max(lo[0], d.scissor[0]), std::max(lo[1], d.scissor[1]),
                             std::min(hi[0], d.scissor[2]), std::min(hi[1], d.scissor[3])};
    if (rect[0] > rect[2] || rect[1] > rect[3]) return Add::Ok;   // off screen: nothing to draw
    probe.at(ps2x::waittimes::AddOrder);

    // Issue 105 (A2): the 3D scene of the armed frame is over: its occlusion and bounce light run now. At the HUD's
    // first draw into it (gs_scene_phase.h): at the start of that draw's group, so the HUD goes over them; at a draw
    // (into another buffer) that reads its picture, e.g. the present copy: on their own, before it.
    if (m_fx.armed && !m_fx.atGroupStart)
    {
        const bool writesColor = d.blend.writeColor || d.alphaPass;
        const bool intoScene = c.frame.fbp == m_fx.fbp && c.frame.fbw == m_fx.fbw && fpsm == m_fx.fpsm;
        // the HUD's first draw is also where SMAA's pass and TAA's resolve start (the same startsHud): the effects run
        // just before them, in the same group, so they smooth the effects with the scene
        if (intoScene && startsHud(s, d.blend.writeColor))
        {
            if (!m_draws.empty())
            {
                native::counters().endReason = 1u;
                return Add::Flush;
            }
            m_fx.atGroupStart = true;
            m_fx.reason = native::Counters::EffectsAtHud;
        }
        else if (!intoScene && readPictureFbp == m_fx.fbp && writesColor)
        {
            m_fx.alone = true;
            m_fx.reason = native::Counters::EffectsAtRead;
            native::counters().endReason = 1u;
            return Add::Flush;
        }
    }

    // Does it read, as a texture, pixels the queued draws write (frame-buffer effects)? Then those come first.
    if (!m_draws.empty() && (m_writtenPages & texPages).any())
    {
        native::counters().endReason = 0u;
        return Add::Flush;
    }
    // ... or VRAM under a high-resolution picture that is newer? Then the picture is written back first.
    if (!readsPicture && (m_dirtyPages & texPages).any())
    {
        native::counters().endReason = 0u;
        m_writeBackPages |= m_dirtyPages & texPages;   // only the pictures this texture lies under
        if (writeBackTrace())   // DW5XL-DEBUG issue 103 A2
        {
            const std::bitset<512> under = m_dirtyPages & texPages;
            int first = -1, last = -1;
            for (int i = 0; i < 512; ++i) if (under[i]) { if (first < 0) first = i; last = i; }
            std::fprintf(stderr, "[writeback:texture] rec=%llu prim=%s fst=%d fb=%u/%u/%02x tex=%u/%u/%02x tw=%u th=%u "
                         "cbp=%u/%02x pages=%d..%d (%zu) rect=%d,%d-%d,%d\n",
                         (unsigned long long)native::counters().replayRecord.load(), primName(s.prim.type), int(s.prim.fst),
                         c.frame.fbp * 32u, c.frame.fbw, unsigned(c.frame.psm), c.tex0.tbp0, c.tex0.tbw,
                         unsigned(c.tex0.psm), 1u << c.tex0.tw, 1u << c.tex0.th, c.tex0.cbp, unsigned(c.tex0.cpsm),
                         first, last, under.count(), rect[0], rect[1], rect[2], rect[3]);
        }
        return Add::Flush;
    }
    // Issue 101 M3, the scene-done hook: the HUD starts at the first draw in 2D (texels addressed as such, FST) that
    // changes the colour of a buffer drawn into in 3D since its scene passes last ran, other than by adding light
    // (Cs * As + Cd: the battle's glows, drawn as 2D sprites among the scene's last effects, rec4). The scene before
    // it is drawn, then the scene passes (SMAA) run at the start of the HUD's group, then the HUD is drawn over the
    // result, sharp. Menus (2D only) never reach it.
    const auto sceneBuffer = std::find(m_sceneBuffers.begin(), m_sceneBuffers.end(), c.frame.fbp);
    // Issue 111 (bloom): the first additive draw (Cs * As + Cd, the battle's glows: mostly 3D triangles with a Z test,
    // some 2D sprites) into a buffer drawn in 3D (or this draw being 3D): its group starts with a copy of the picture;
    // at the HUD's start the glow is what was added since
    if (native::Scene::bloom() && addsLight(s) && d.blend.writeColor &&
        (sceneBuffer != m_sceneBuffers.end() || mesh || (!quad && !s.prim.fst)) &&
        !m_bloom->captured(c.frame.fbp) && m_bloomCaptureFbp != c.frame.fbp &&
        std::find(m_bloomClosed.begin(), m_bloomClosed.end(), c.frame.fbp) == m_bloomClosed.end())
    {
        if (!m_draws.empty()) return Add::Flush;
        m_bloomCaptureFbp = c.frame.fbp;
    }
    if (startsHud(s, d.blend.writeColor) && sceneBuffer != m_sceneBuffers.end() && sceneDonePasses())
    {
        if (!m_draws.empty()) return Add::Flush;
        m_sceneBuffers.erase(sceneBuffer);
        m_sceneDoneFbp = c.frame.fbp;
        if (native::Scene::bloom() &&   // issue 111: its glow is taken here; the HUD's additive draws are no glow
            std::find(m_bloomClosed.begin(), m_bloomClosed.end(), c.frame.fbp) == m_bloomClosed.end())
            m_bloomClosed.push_back(c.frame.fbp);
    }

    // ... or draws into VRAM under a newer picture of another buffer (other base, width or format over the same
    // pages)? Its own picture would load stale pixels from VRAM: the other picture is written back first (issue 103
    // A2: before, the window's per-frame write-back of every picture hid this case).
    if (m_dirtyPages.any())
    {
        std::bitset<512> drawPages;
        const uint32_t rw = uint32_t(rect[2] - rect[0] + 1), rh = uint32_t(rect[3] - rect[1] + 1);
        markPages(drawPages, c.frame.fbp * 32u, c.frame.fbw, fpsm, uint32_t(rect[0]), uint32_t(rect[1]), rw, rh);
        if (zUsed || zWrite)
            markPages(drawPages, c.zbuf.zbp * 32u, c.frame.fbw, zpsm, uint32_t(rect[0]), uint32_t(rect[1]), rw, rh);
        if ((m_dirtyPages & drawPages).any())
        {
            std::bitset<512> others;
            for (const Impl::Surface &o : m_impl->surfaces)
                if (o.dirty && !(o.fbp == c.frame.fbp && o.fbw == c.frame.fbw && o.fpsm == fpsm)) others |= o.pages;
            if ((others & drawPages).any())
            {
                native::counters().endReason = 0u;
                m_targetWriteBackPages |= others & drawPages;
                m_targetKeep = {c.frame.fbp, c.frame.fbw, fpsm, 0u, 0u};
                return Add::Flush;
            }
        }
    }

    // Issue 114 (SKY NEW): the game's sky, a textured (STQ) triangle of a 256x256 8-bit picture whose bounds cover the
    // whole scissor rectangle, before the frame's world: left out; the sky pass draws the sky there instead, at the
    // start of the group that draws next into this buffer (a group already collected is drawn first)
    // (only the first draw into the buffer after its scene clear: later full-screen draws, a stage's haze over the
    // finished scene, stay the game's)
    const bool firstAfterClear = m_afterClear && c.frame.fbp == m_clearFbp;
    if (clearsBuffer)
    {
        m_clearFbp = c.frame.fbp;
        m_afterClear = true;
        const GSVertex &cv = prims[0].vertices[0];
        m_clearColor[0] = cv.r / 255.0f; m_clearColor[1] = cv.g / 255.0f; m_clearColor[2] = cv.b / 255.0f;
    }
    else if (c.frame.fbp == m_clearFbp)
        m_afterClear = false;
    if (native::Scene::skyMode() == 1 && firstAfterClear && !mesh && s.prim.tme && !s.prim.fst && !sprite && (c.tex0.psm & 0x3Fu) == 0x13u &&
        c.tex0.tw == 8 && c.tex0.th == 8 && rect[0] <= int32_t(c.scissor.x0) && rect[1] <= int32_t(c.scissor.y0) &&
        rect[2] >= int32_t(c.scissor.x1) && rect[3] >= int32_t(c.scissor.y1) && m_skyView.valid)
    {
        if (!m_draws.empty() && !(m_skyDraw.pending && m_skyDraw.fbp == c.frame.fbp))
        {
            m_afterClear = true;   // this draw comes again after the flush
            native::counters().endReason = 4u;
            return Add::Flush;
        }
        m_skyDraw.pending = true;
        m_skyDraw.fbp = c.frame.fbp; m_skyDraw.fbw = c.frame.fbw; m_skyDraw.fpsm = fpsm;
        m_skyDraw.ofx = c.xyoffset.ofx / 16.0f; m_skyDraw.ofy = c.xyoffset.ofy / 16.0f;
        m_skyDraw.rect[0] = int32_t(c.scissor.x0); m_skyDraw.rect[1] = int32_t(c.scissor.y0);
        m_skyDraw.rect[2] = std::min<int32_t>(int32_t(c.scissor.x1), int32_t(c.frame.fbw) * 64 - 1); m_skyDraw.rect[3] = int32_t(c.scissor.y1);
        m_skyView.fogKnown = true;   // the clear before the sky: the stage's fog colour
        std::memcpy(m_skyView.fog, m_clearColor, sizeof(m_clearColor));
        ++native::counters().skyDraws;
        return Add::Ok;
    }
    const Target target{c.frame.fbp, c.frame.fbw, fpsm, (zUsed || zWrite) ? c.zbuf.zbp : ~0u, zpsm};
    if (!m_draws.empty() && !(target == m_target))
    {
        // the same colour buffer with and without Z stays one group
        const bool sameColor = target.fbp == m_target.fbp && target.fbw == m_target.fbw && target.fpsm == m_target.fpsm;
        const bool zJoins = sameColor && (target.zbp == ~0u || m_target.zbp == ~0u ||
                                          (target.zbp == m_target.zbp && target.zpsm == m_target.zpsm));
        if (!zJoins)
        {
            native::counters().endReason = 0u;
            return Add::Flush;
        }
        if (m_target.zbp == ~0u) m_target = target;
    }
    // Issue 101 M3 step 2: TAA (jitter, the resolve before the HUD)
    bool taaResolveHere = false;
    taaAdd(mesh, s, d, clearsBuffer, taaResolveHere);
    if (taaResolveHere && !m_draws.empty())
    {
        native::counters().endReason = 4u;
        return Add::Flush;   // the scene so far is drawn first; the resolve starts the HUD's group
    }
    if (taaResolveHere) taaStartResolve(c.frame.fbp);
    // Issue 103 step 4 (PS2X_UI_LAYER): the 2D part over a 3D frame is drawn into a layer of its own too; a group is
    // all layer draws or none, and the layer's start begins a group (the 3D picture is kept as it is there)
    UiLayerTracker::DrawInfo uiDraw{};
    if (uiLayerMode())
    {
        if (!m_ui) m_ui = std::make_unique<UiLayer>(m_impl->device);
        bool clears = sprite && !s.prim.tme && !s.prim.abe;
        for (size_t i = 0; i < count && clears; ++i)
        {
            const GSVertex &a = prims[i].vertices[0], &b = prims[i].vertices[1];
            const float x0 = c.xyoffset.ofx / 16.0f, y0 = c.xyoffset.ofy / 16.0f;
            clears = std::min(a.x, b.x) - x0 <= float(c.scissor.x0) && std::min(a.y, b.y) - y0 <= float(c.scissor.y0) &&
                     std::max(a.x, b.x) - x0 > float(c.scissor.x1) && std::max(a.y, b.y) - y0 > float(c.scissor.y1);
        }
        uiDraw = {c.frame.fbp, mesh != nullptr, bool(s.prim.fst),
                  d.blend.writeColor && (d.passPart || d.failMode == 1u || d.failMode == 3u), clears};
        const UiLayerTracker::Role role = m_ui->tracker.peek(uiDraw);
        if (!m_draws.empty() && ((role != UiLayerTracker::Role::Scene) != m_uiGroup || role == UiLayerTracker::Role::Start))
        {
            native::counters().endReason = 0u;
            return Add::Flush;
        }
    }
    // Issue 112: a draw with a listed effect texture (fire, hit spark, musou) into the armed frame's scene joins the
    // frame's lights; with FIRE LOOK NEW a fire draw is left out (its flame volume is drawn by the effects' pass)
    if (m_fx.armed && (m_fx.lights || m_fx.fire) && s.prim.tme && !mesh && c.frame.fbp == m_fx.fbp &&
        c.frame.fbw == m_fx.fbw && fpsm == m_fx.fpsm)
    {
        int kind = 0;
        if (noteEffectDraw(c, s, prims, count, sprite, textures, kind) && kind == 1 && m_fx.fire)
        {
            ++native::counters().fireDrawsSkipped;
            return Add::Ok;
        }
    }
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
    const size_t drawTriangles = indexed ? count : dv.size() / 3u;
    // a draw's vertices in triangle order, whichever way they are queued
    const auto eachTriangleVertex = [&](const auto &fn) {
        if (indexed)
        {
            const Vertex *base = dv.begin();
            for (size_t t = 0; t < count; ++t)
                for (size_t k = 0; k < 3u; ++k) fn(base[meshIndex[t][k] - vbase]);
        }
        else
            for (const Vertex &v : dv) fn(v);
    };
    m_stats.triangles += drawTriangles;
    ++m_stats.draws;
    probe.at(ps2x::waittimes::AddCensus);   // issue 128 step 0
    // DW5XL-DEBUG issue 123 step 0: every decoded batch into the range census (PS2X_RANGE_CENSUS=1, issue 130)
    static const bool s_rangeCensus = [] { const char *e = std::getenv("PS2X_RANGE_CENSUS"); return e && *e == '1'; }();   // issue 130: was PS2X_STATS (~125 ms/s of the GS worker)
    if (s_rangeCensus && mesh && !m_standIn && dv.size() != 0u)
    {
        static_assert(sizeof(Vertex) % sizeof(float) == 0, "vertex stride in floats");
        const int scissor[4] = {int(c.scissor.x0), int(c.scissor.y0), int(c.scissor.x1), int(c.scissor.y1)};
        const bool outside = RangeCensus::outsidePicture(&dv.begin()->view[0], dv.size(), sizeof(Vertex) / sizeof(float), &mesh->camera.fx,
                                                         c.xyoffset.ofx / 16.0f, c.xyoffset.ofy / 16.0f, scissor);
        const bool isStatic = mesh->kind == native::Kind::Terrain || mesh->kind == native::Kind::Building || mesh->kind == native::Kind::Prop;
        m_range.note(isStatic, mesh->modelKey, mesh->modelToView, uint32_t(drawTriangles), outside, &mesh->camera.fx);
    }
    probe.at(ps2x::waittimes::AddCasters);
    if (shadowsOn && !m_standIn)
    {
        if (mesh->kind != native::Kind::Terrain)
        {
            // issue 110 step 1: a textured caster whose texture alpha decides what is seen (an alpha test, or alpha
            // blending without one) keeps its texels and rule; others stay solid (w 0)
            float rule = 0.0f;
            const bool texAlpha = s.prim.tme && c.tex0.tcc;
            if (texAlpha && ((ate && atst != 0u) || s.prim.abe))
            {
                CasterState cs{};
                cs.tex0 = st.tex0; cs.tex1 = st.tex1; cs.texa = st.texa; cs.regionU = st.regionU & 0xFFFFFu; cs.regionV = st.regionV;
                cs.rule = (c.clamp & 3u) | (((c.clamp >> 2) & 3u) << 2) | (ate ? 16u | (atst << 5) | (aref << 8) : 0u);
                if (m_casterStates.empty() || std::memcmp(&m_casterStates.back(), &cs, sizeof(cs)) != 0) m_casterStates.push_back(cs);
                rule = float(m_casterStates.size());
            }
            const float tw = float(1u << c.tex0.tw), th = float(1u << c.tex0.th);
            eachTriangleVertex([&](const Vertex &v) {
                m_casters.insert(m_casters.end(), {v.view[0], v.view[1], v.view[2], rule});
                float u = 0.0f, w = 0.0f;
                if (rule != 0.0f)
                {
                    if (s.prim.fst) { u = v.stqf[0] / 16.0f; w = v.stqf[1] / 16.0f; }
                    else if (v.stqf[2] != 0.0f) { u = v.stqf[0] / v.stqf[2] * tw; w = v.stqf[1] / v.stqf[2] * th; }
                }
                m_casterTexels.insert(m_casterTexels.end(), {u, w});
            });
            ++native::counters().casterBatches;   // DW5XL-DEBUG issue 110 step 0
            if (rule != 0.0f) ++native::counters().casterCutout;
        }
        if (character)
            eachTriangleVertex([&](const Vertex &v) { m_charactersFar = std::max(m_charactersFar, v.view[2]); });
    }
    probe.at(ps2x::waittimes::AddWorld);   // issue 128 step 0
    // Issue 123 steps 2-3: the static pieces (terrain, buildings, trees, fences) go into the world cache while rays or
    // shadow maps use it; the ones out of the picture then stay in the traced scene and among the shadow casters.
    // A draw of an admitted model: worldModel >= 0 (the RT scene draws it as an instance).
    int worldModel = -1;
    if (mesh)
    {
        if (mesh != m_worldLastMesh)
        {
            m_worldLastMesh = mesh;
            m_worldOrdinal = 0;
        }
        else
            ++m_worldOrdinal;
    }
    const bool worldStatic = mesh && mesh->modelKey &&
                             (mesh->kind == native::Kind::Terrain || mesh->kind == native::Kind::Building || mesh->kind == native::Kind::Prop);
    if (worldStatic && worldCacheOn() && ((native::Scene::rayTraced(native::Scene::RtAll) && m_impl->rtCapable) || shadowsOn))
    {
        WorldCache::State ws{};
        const bool textured = s.prim.tme;
        if (textured)
        {
            const bool cutout = c.tex0.tcc && ((ate && atst != 0u) || s.prim.abe);
            CasterState cs{};
            cs.tex0 = st.tex0; cs.tex1 = st.tex1; cs.texa = st.texa; cs.regionU = st.regionU & 0xFFFFFu; cs.regionV = st.regionV;
            cs.rule = (c.clamp & 3u) | (((c.clamp >> 2) & 3u) << 2) | (ate ? 16u | (atst << 5) | (aref << 8) : 0u) |
                      (cutout ? 0u : 0x80000000u);
            static_assert(sizeof(cs) == sizeof(ws.words), "the cache keeps CasterStates");
            std::memcpy(ws.words, &cs, sizeof(cs));
        }
        const float tw = float(1u << c.tex0.tw), th = float(1u << c.tex0.th);
        std::vector<float> &uv = m_worldTexels;
        uv.clear();
        uv.reserve(dv.size() * 2u);
        for (const Vertex &v : dv)
        {
            float u = 0.0f, w = 0.0f;
            if (textured)
            {
                if (s.prim.fst) { u = v.stqf[0] / 16.0f; w = v.stqf[1] / 16.0f; }
                else if (v.stqf[2] != 0.0f) { u = v.stqf[0] / v.stqf[2] * tw; w = v.stqf[1] / v.stqf[2] * th; }
            }
            uv.insert(uv.end(), {u, w});
        }
        uint64_t key = mesh->modelKey * 0x9E3779B97F4A7C15ull ^ (uint64_t(m_worldOrdinal) << 48) ^ (uint64_t(dv.size()) << 20);
        for (uint32_t w : ws.words) key = (key ^ w) * 0x100000001B3ull;
        static_assert(sizeof(Vertex) % sizeof(float) == 0, "vertex stride in floats");
        worldModel = m_world.noteDraw(key, mesh->kind == native::Kind::Terrain, m_frameSeq + 1u, mesh->modelToView, &dv.begin()->view[0],
                                      dv.size(), sizeof(Vertex) / sizeof(float), uv.data(), textured ? &ws : nullptr);
        if (worldModel >= 0)
        {
            WorldCache::Instance in;   // this frame's drawn placements (the RT scene draws them as instances)
            in.model = uint32_t(worldModel);
            std::memcpy(in.modelToView, mesh->modelToView, sizeof(in.modelToView));
            m_rtInstances.push_back(in);
        }
    }
    probe.at(ps2x::waittimes::AddRtCopy);   // issue 128 step 0
    // DW5XL-DEBUG issue 116: PS2X_RT_SKIP=<kind mask> leaves kinds out of the scene (1 character, 2 terrain, 4 building, 8 prop, 16 weapon)
    static const uint32_t s_rtSkip = [] { const char *e = std::getenv("PS2X_RT_SKIP"); return e ? uint32_t(std::strtoul(e, nullptr, 0)) : 0u; }();
    if (mesh && !m_standIn && native::Scene::rayTraced(native::Scene::RtAll) && !(s_rtSkip & (1u << uint32_t(mesh->kind))))
    {
        // issue 116: every decoded triangle as drawn goes into the frame's ray-tracing scene (the ground too); a
        // textured draw keeps its texels: cut-outs for hits, colours for the bounce light
        float state = 0.0f;
        if (s.prim.tme)
        {
            const bool texAlpha = c.tex0.tcc;
            const bool cutout = texAlpha && ((ate && atst != 0u) || s.prim.abe);
            CasterState cs{};
            cs.tex0 = st.tex0; cs.tex1 = st.tex1; cs.texa = st.texa; cs.regionU = st.regionU & 0xFFFFFu; cs.regionV = st.regionV;
            cs.rule = (c.clamp & 3u) | (((c.clamp >> 2) & 3u) << 2) | (ate ? 16u | (atst << 5) | (aref << 8) : 0u) |
                      (cutout ? 0u : 0x80000000u);
            if (m_rtStates.empty() || std::memcmp(&m_rtStates.back(), &cs, sizeof(cs)) != 0) m_rtStates.push_back(cs);
            state = float(m_rtStates.size());
        }
        const float tw = float(1u << c.tex0.tw), th = float(1u << c.tex0.th);
        const bool ground = mesh->kind == native::Kind::Terrain;
        // issue 123 steps 2-3: a static piece of a model the world cache holds is an instance of the model's shape
        const bool asInstance = worldModel >= 0 && m_impl->rtCapable;   // (recorded in m_rtInstances above)
        std::vector<float> &vs = ground ? m_rtGround : m_rtVerts, &ts = ground ? m_rtGroundTexels : m_rtTexels;
        if (!asInstance && indexed && count != 0u)
            native_rt::appendTracedIndexed(vs, ts, dv.begin(), meshIndex, count, state, s.prim.fst, tw, th, vbase);
        else if (!asInstance && dv.size() != 0u)   // issue 128 step 1: grown once per draw, written in place (same values)
            native_rt::appendTraced(vs, ts, &*dv.begin(), dv.size(), state, s.prim.fst, tw, th);
        ++m_rtBatches;
    }
    if (mesh && mesh->traceOnly) return Add::Ok;   // issue 138: the fine near ground's plain triangles: traced only
    probe.at(ps2x::waittimes::AddQueue);
    traceDraw(c, s, mesh, prims, count, texPages, readsPicture, rect, d.blend.writeColor || d.alphaPass, zWrite, fpsm, zpsm);   // DW5XL-DEBUG 103
    // Issue 101 M3: 3D (a decoded mesh, or triangles with perspective texture coordinates) changing the colour
    if ((mesh || (!quad && !s.prim.fst)) && d.blend.writeColor &&
        std::find(m_sceneBuffers.begin(), m_sceneBuffers.end(), c.frame.fbp) == m_sceneBuffers.end())
        m_sceneBuffers.push_back(c.frame.fbp);
    // issue 111: solid 3D (writing Z, not adding light; nearly every DW5 draw has blending on) ...
    if (native::Scene::bloom() && (mesh || (!quad && !s.prim.fst)) && d.blend.writeColor && zWrite && !addsLight(s))
    {
        const auto closed = std::find(m_bloomClosed.begin(), m_bloomClosed.end(), c.frame.fbp);
        if (closed != m_bloomClosed.end())
            m_bloomClosed.erase(closed);   // ... after the buffer's HUD: the next frame's scene, open for glow again
                                           // (the HUD's own additive draws, DW5's minimap dots drawn as 3D, never glow)
        else if (m_bloom->captured(c.frame.fbp) || m_bloomCaptureFbp == c.frame.fbp)
        {
            // ... after the bloom's copy, before the HUD: it would count as glow where it is brighter: the copy is
            // dropped (the next additive draw copies again); blended effects among the glows stay
            m_bloom->drop(c.frame.fbp);
            if (m_bloomCaptureFbp == c.frame.fbp) m_bloomCaptureFbp = ~0u;
            ++native::counters().bloomDropped;
        }
    }
    m_texPages |= texPages;
    noteCopy(c.frame.fbp, sprite && readsPicture && !readsOwnPicture && !zWrite ? pictureSource : ~0u, pictureSpan);
    if (readsOwnPicture) m_copyTarget = true;
    if (m_ui && uiLayerMode())   // issue 103 step 4
    {
        const UiLayerTracker::Role role = m_ui->tracker.commit(uiDraw);
        if (m_draws.empty())
        {
            m_uiGroup = role != UiLayerTracker::Role::Scene;
            m_uiStart = role == UiLayerTracker::Role::Start;
        }
        // an opaque sprite copy of another picture that puts each texel on its own pixel (the battle's present copy:
        // u = x + 0.5): the buffer it fills can show the copied picture's 3D and layer
        bool identity = sprite && readsPicture && !readsOwnPicture && !zWrite && pictureSource != ~0u && s.prim.fst &&
                        !d.blend.blend && d.blend.writeColor && d.passPart && !s.prim.fge;
        for (size_t i = 0; i < count && identity; ++i)
            for (uint32_t q = 0; q < 2u && identity; ++q)
            {
                const GSVertex &pv = prims[i].vertices[q];
                const double du = pv.u / 16.0 - (pv.x - c.xyoffset.ofx / 16.0), dv = pv.v / 16.0 - (pv.y - c.xyoffset.ofy / 16.0);
                identity = d.linear ? std::abs(du - 0.5) < 0.01 && std::abs(dv - 0.5) < 0.01
                                    : du >= -0.001 && du < 0.999 && dv >= -0.001 && dv < 0.999;
                // the texel's colour unchanged: decal, or modulate by 128 (1.0)
                identity = identity && (c.tex0.tfx == 1u || (c.tex0.tfx == 0u && pv.r == 128u && pv.g == 128u && pv.b == 128u));
            }
        m_ui->tracker.noteDraw(c.frame.fbp, identity ? pictureSource : ~0u, identity, rect);
    }
    if (readsPicture) ++native::counters().pictureTextures;
    {
        // the pages this draw writes: colour where it changes it, Z where it writes it
        const uint32_t rw = uint32_t(rect[2] - rect[0] + 1), rh = uint32_t(rect[3] - rect[1] + 1);
        if (d.blend.writeColor || d.alphaPass)
            markPages(m_writtenPages, c.frame.fbp * 32u, c.frame.fbw, fpsm, uint32_t(rect[0]), uint32_t(rect[1]), rw, rh);
        if (zWrite)
            markPages(m_writtenPages, c.zbuf.zbp * 32u, c.frame.fbw, zpsm, uint32_t(rect[0]), uint32_t(rect[1]), rw, rh);
    }
    // Issue 142 (one depth): the draw's depth becomes 1 / view depth = (Z - za) / zb with its layer's camera: a
    // decoded mesh's own (which names its layer's camera for the plain draws after it), else the last mesh's. A
    // plain draw with Z 0 everywhere (the clears, the sky) stays 0: farther than everything.
    st.depthMap[0] = 1.0f; st.depthMap[1] = st.depthMap[2] = st.depthMap[3] = 0.0f;
    if (native::Scene::oneDepth())
    {
        float *cam = m_impl->depthCam;
        if (mesh && mesh->camera.zb > 0.0f) { cam[0] = mesh->camera.za; cam[1] = mesh->camera.zb; }
        bool zero = !mesh;
        for (size_t i = 0; i < count && zero; ++i)
            for (uint32_t q = 0; q < prims[i].vertexCount && zero; ++q) zero = prims[i].vertices[q].z == 0.0f;
        if (cam[1] > 0.0f && !zero)
        {
            st.depthMap[0] = 4294967296.0f / cam[1];
            st.depthMap[1] = -cam[0] / cam[1];
        }
    }
    // the draw's state: consecutive equal ones share an entry
    if (m_states.empty() || std::memcmp(&m_states.back(), &st, sizeof(st)) != 0) m_states.push_back(st);
    const float stateIndex = float(m_states.size() - 1u);
    for (Vertex &v : dv) v.pos[3] = stateIndex;
    dv.kept = true;
    d.first = uint32_t(dv.start);
    d.count = uint32_t(dv.size());
    d.ifirst = uint32_t(m_indices.size());
    d.icount = indexed ? uint32_t(count * 3u) : 0u;
    // (the vertices of the queue's draws lie one after the other in m_vertices: the last run ends where these start)
    const bool joinsRun = !m_standIn && !m_draws.empty() && m_draws.back().sameRun(d) && m_draws.back().first + m_draws.back().count == d.first &&
                          (!indexed || m_draws.back().ifirst + m_draws.back().icount == d.ifirst);
    if (indexed)
    {
        // its triangles, numbered from the run's first vertex
        const uint32_t base = (joinsRun ? d.first - m_draws.back().first : 0u) - uint32_t(vbase);
        const size_t at = m_indices.size();
        if (m_indices.capacity() < at + count * 3u) m_indices.reserve(std::max(at + count * 3u, m_indices.capacity() * 2u));
        m_indices.resize(at + count * 3u);
        uint32_t *out = m_indices.data() + at;
        for (size_t t = 0; t < count; ++t, out += 3)
        {
            out[0] = base + meshIndex[t][0]; out[1] = base + meshIndex[t][1]; out[2] = base + meshIndex[t][2];
        }
    }
    if (joinsRun)
    {
        Draw &run = m_draws.back();
        run.icount += d.icount;
        if (!run.texture && d.texture)   // the run's sampler: the first HD replacement's
        {
            run.texture = d.texture;
            run.linear = d.linear;
            run.anisotropy = d.anisotropy;
        }
        run.count += d.count;
    }
    else
        m_draws.push_back(std::move(d));
    return Add::Ok;
}

// Issue 136 M2: one texture's stage objects. The draw is set up as any decoded mesh's (state, texture, effects, the
// pages it writes) by a stand-in triangle over the whole scissor; its vertices and triangles are then the jobs' (made
// at the flush by native_objects.comp), not the stand-in's.
NativeRenderer::Add NativeRenderer::addObjects(const std::shared_ptr<const native::StageObjects> &objects, native::Kind kind,
                                               const native::Batch &look, const GSDrawState &state,
                                               std::vector<native::ObjectJob> &jobs, uint32_t vertices, uint32_t indices,
                                               GSTextureReplacer *textures)
{
    if (!objects || jobs.empty() || !vertices || !indices) return Add::Ok;
    if (m_objects.objects && m_objects.objects != objects) return Add::Flush;   // another stage's models: draw those first
    const GSContext &c = state.context;
    const native::Camera &cam = look.camera;
    if (!(cam.fx != 0.0f) || !(cam.fy != 0.0f)) return Add::Ok;
    // the stand-in: a triangle (absolute GS pixels) holding the scissor, 1000 units in front of the eye
    const float ofx = c.xyoffset.ofx / 16.0f, ofy = c.xyoffset.ofy / 16.0f;
    const float x0 = float(c.scissor.x0) + ofx, y0 = float(c.scissor.y0) + ofy;
    const float w = float(c.scissor.x1) - float(c.scissor.x0) + 1.0f, h = float(c.scissor.y1) - float(c.scissor.y0) + 1.0f;
    const float px[3] = {x0, x0 + 2.0f * w + 2.0f, x0}, py[3] = {y0, y0, y0 + 2.0f * h + 2.0f};
    thread_local native::Batch standIn;
    standIn.kind = kind;
    standIn.field = look.field;
    standIn.sequence = look.sequence;
    standIn.camera = cam;
    std::copy(std::begin(look.light), std::end(look.light), standIn.light);
    std::copy(std::begin(look.lightColor), std::end(look.lightColor), standIn.lightColor);
    std::copy(std::begin(look.ambient), std::end(look.ambient), standIn.ambient);
    std::copy(std::begin(look.maxColor), std::end(look.maxColor), standIn.maxColor);
    std::memcpy(standIn.modelToView, look.modelToView, sizeof(standIn.modelToView));
    standIn.modelKey = 0;   // (not a world-cache piece)
    standIn.groundLayout = 0;
    standIn.vertices.assign(3, native::Vertex{});
    GSPrimitiveBatch tri;
    tri.vertexCount = 3;
    tri.state = state;
    const float depth = 1000.0f;
    for (int k = 0; k < 3; ++k)
    {
        native::Vertex &mv = standIn.vertices[size_t(k)];
        mv.pos[0] = (px[k] - cam.cx) * depth / cam.fx;
        mv.pos[1] = (py[k] - cam.cy) * depth / cam.fy;
        mv.pos[2] = depth;
        mv.color[0] = mv.color[1] = mv.color[2] = mv.color[3] = 128.0f;
        GSVertex &g = tri.vertices[size_t(k)];
        g.x = px[k]; g.y = py[k];
        g.z = double(cam.za) + double(cam.zb) / depth;
        g.r = g.g = g.b = g.a = 128; g.q = 1.0f / depth; g.fog = 255;
    }
    static const std::array<uint16_t, 3> index = {0, 1, 2};
    const size_t before = m_draws.size();
    m_standIn = true;
    const Add r = addPrims(&standIn, &tri, 1, &index, textures, true);
    m_standIn = false;
    if (m_join) m_join->valid = false;   // (no later batch takes its worked-out state from the stand-in)
    if (r != Add::Ok || m_draws.size() == before) return r;   // (off screen: nothing to draw)
    Draw &d = m_draws.back();
    const float stateIndex = m_vertices[d.first].pos[3];
    uint32_t stateBits;
    std::memcpy(&stateBits, &stateIndex, 4);
    // the intake's offsets and Z limit (addPrims: M1 drops the half-line field shift above PS2 resolution)
    const float oy = nativeScale(m_scaleY) > 1.0f ? std::floor(ofy) : ofy;
    const uint32_t zpsm = uint32_t(c.zbuf.psm & 15u) | 0x30u;
    const float zmax = zpsm == kZ24 ? 16777215.0f : (zpsm == kZ16 || zpsm == kZ16S) ? 65535.0f : 4294967295.0f;
    for (native::ObjectJob &j : jobs)
    {
        j.dst[0] += m_objects.vertices;
        j.dst[1] += m_objects.indices;
        j.dst[3] = stateBits;
        j.cam1[2] = ofx;
        j.cam1[3] = oy;
        j.cam2[0] = zmax;
    }
    d.objects = true;
    d.first = m_objects.vertices;
    d.count = vertices;
    d.ifirst = m_objects.indices;
    d.icount = indices;
    m_objects.objects = objects;
    m_objects.jobs.insert(m_objects.jobs.end(), jobs.begin(), jobs.end());
    m_objects.vertices += vertices;
    m_objects.indices += indices;
    m_stats.triangles += indices / 3u;
    return Add::Ok;
}

// Issue 138: the fine near ground's cells of one draw state. Set up by a stand-in triangle as the stage objects are;
// its vertices and triangles are the jobs' (made at the flush by native_ground.comp, into the objects' output buffers).
// Issue 141: can a floor draw of texture `own` mix the material of `other` in: both have a floor material whose
// pictures are loaded (asked by the stage ground's builder before it makes a cell's alpha its share).
bool NativeRenderer::groundSplatState(GSTextureReplacer *textures, const native::StageGround &ground, const GSTexaReg &texa,
                                      native::StageGroundRegs &regs)
{
    if (!m_impl || !textures || !native::groundSplat() || !native::Scene::groundModern() || !textures->hasGroundMaterials()) return false;
    if (ground.weights.empty() || !ground.weightLayers || ground.weightTextures > 64u) return false;
    // the state of every floor draw: a chunk group's whose first texture has a material (its sampler state is the game's)
    for (const native::StageGroundChunk &ch : ground.chunks)
        for (const native::StageGroundGroup &g : ch.levels[0].groups)
            if (g.regs[0].tex0)
                if (const GSTextureReplacer::GroundEntry *e = textures->groundFor(g.regs[0].tex0, texaBits(texa), g.regs[0].clamp))
                    if (textures->groundMaterial(m_impl->device, e->material))
                    {
                        regs = g.regs[0];
                        return true;
                    }
    return false;
}

bool NativeRenderer::groundMixable(GSTextureReplacer *textures, uint64_t own, uint64_t ownClamp, uint64_t other, uint64_t otherClamp,
                                   const GSTexaReg &texa)
{
    if (!m_impl || !textures || !native::Scene::groundModern() || !textures->hasGroundMaterials()) return false;
    for (const auto &[tex0, clamp] : {std::pair<uint64_t, uint64_t>{own, ownClamp}, std::pair<uint64_t, uint64_t>{other, otherClamp}})
    {
        const GSTextureReplacer::GroundEntry *e = textures->groundFor(tex0, texaBits(texa), clamp);
        if (!e || !textures->groundMaterial(m_impl->device, e->material)) return false;
    }
    return true;
}

NativeRenderer::Add NativeRenderer::addGround(const native::Batch &look, const GSDrawState &state,
                                              const native::StageGroundRegs &base,
                                              std::vector<native::GroundJob> &jobs, uint32_t vertices, uint32_t indices,
                                              GSTextureReplacer *textures)
{
    if (jobs.empty() || !vertices || !indices) return Add::Ok;
    const GSContext &c = state.context;
    const native::Camera &cam = look.camera;
    if (!(cam.fx != 0.0f) || !(cam.fy != 0.0f)) return Add::Ok;
    const float ofx = c.xyoffset.ofx / 16.0f, ofy = c.xyoffset.ofy / 16.0f;
    const float x0 = float(c.scissor.x0) + ofx, y0 = float(c.scissor.y0) + ofy;
    const float w = float(c.scissor.x1) - float(c.scissor.x0) + 1.0f, h = float(c.scissor.y1) - float(c.scissor.y0) + 1.0f;
    const float px[3] = {x0, x0 + 2.0f * w + 2.0f, x0}, py[3] = {y0, y0, y0 + 2.0f * h + 2.0f};
    thread_local native::Batch standIn;
    standIn = look;
    standIn.traceOnly = false;
    standIn.vertices.assign(3, native::Vertex{});
    GSPrimitiveBatch tri;
    tri.vertexCount = 3;
    tri.state = state;
    const float depth = 1000.0f;
    for (int k = 0; k < 3; ++k)
    {
        native::Vertex &mv = standIn.vertices[size_t(k)];
        mv.pos[0] = (px[k] - cam.cx) * depth / cam.fx;
        mv.pos[1] = (py[k] - cam.cy) * depth / cam.fy;
        mv.pos[2] = depth;
        mv.color[0] = mv.color[1] = mv.color[2] = mv.color[3] = 128.0f;
        GSVertex &g = tri.vertices[size_t(k)];
        g.x = px[k]; g.y = py[k];
        g.z = double(cam.za) + double(cam.zb) / depth;
        g.r = g.g = g.b = g.a = 128; g.q = 1.0f / depth; g.fog = 255;
    }
    static const std::array<uint16_t, 3> index = {0, 1, 2};
    const size_t before = m_draws.size();
    m_standIn = true;
    const Add r = addPrims(&standIn, &tri, 1, &index, textures, true);
    m_standIn = false;
    if (m_join) m_join->valid = false;
    if (r != Add::Ok || m_draws.size() == before) return r;
    Draw &d = m_draws.back();
    const float stateIndex = m_vertices[d.first].pos[3];
    uint32_t stateBits;
    std::memcpy(&stateBits, &stateIndex, 4);
    const float oy = nativeScale(m_scaleY) > 1.0f ? std::floor(ofy) : ofy;
    const uint32_t zpsm = uint32_t(c.zbuf.psm & 15u) | 0x30u;
    const float zmax = zpsm == kZ24 ? 16777215.0f : (zpsm == kZ16 || zpsm == kZ16S) ? 65535.0f : 4294967295.0f;
    // M2: the relief comes from the material of the cells' first layer
    // (DW5XL-DEBUG PS2X_GROUND_RELIEF=<factor> of material.txt's depth, default 1; 0: the fine ground without relief)
    static const float reliefFactor = [] { const char *e = std::getenv("PS2X_GROUND_RELIEF"); return e ? float(std::atof(e)) : 1.0f; }();
    static const float sizeFactor = [] { const char *e = std::getenv("PS2X_GROUND_SIZE"); const float v = e ? float(std::atof(e)) : 1.0f; return v > 0.0f ? v : 1.0f; }();
    GroundSegment seg;
    float disp[4] = {};
    if (reliefFactor > 0.0f && native::Scene::groundModern() && textures && textures->hasGroundMaterials())
        if (const GSTextureReplacer::GroundEntry *ge = textures->groundFor(base.tex0, texaBits(state.texa), base.clamp))
            if (const GSTextureReplacer::GroundMaterial *gm = textures->groundMaterial(m_impl->device, ge->material))
                if (const float relief = gm->relief >= 0.0f ? gm->relief : gm->depth; gm->albedo && relief > 0.0f)
                {
                    seg.height = gm->albedo;
                    disp[0] = relief * reliefFactor;
                    disp[1] = gm->mean[3];
                    disp[2] = 1.0f / (gm->size * ge->scale * sizeFactor);
                    disp[3] = gm->regular ? 1.0f : 0.0f;
                }
    for (native::GroundJob &j : jobs)
    {
        j.dst[0] += m_objects.vertices;
        j.dst[1] += m_objects.indices;
        j.dst[3] = stateBits;
        j.cam1[2] = ofx;
        j.cam1[3] = oy;
        j.cam2[0] = zmax;
        std::memcpy(j.disp, disp, sizeof(disp));
    }
    seg.first = uint32_t(m_groundJobs.size());
    seg.count = uint32_t(jobs.size());
    m_groundSegments.push_back(seg);
    d.objects = true;
    d.first = m_objects.vertices;
    d.count = vertices;
    d.ifirst = m_objects.indices;
    d.icount = indices;
    m_groundJobs.insert(m_groundJobs.end(), jobs.begin(), jobs.end());
    m_objects.vertices += vertices;
    m_objects.indices += indices;
    m_stats.triangles += indices / 3u;
    return Add::Ok;
}

// DW5XL-DEBUG issue 103 (perf): GPU timestamps of the native passes, on with PS2X_STATS or PS2X_GPU_TIMES
bool NativeRenderer::gpuTimes()
{
    static const bool on = [] {
        const char *a = std::getenv("PS2X_STATS"), *b = std::getenv("PS2X_GPU_TIMES");
        return (a && *a && *a != '0') || (b && *b && *b != '0');
    }();
    return on;
}

void NativeRenderer::collectGpuTimes()
{
    // the results arrive when the device's frame context comes round again (Granite reads the query pools then)
    auto &n = native::counters();
    const auto ns = [](const GpuMarks &m, int a, int b) -> uint64_t {
        if (!m.t[a] || !m.t[b]) return 0;
        const uint64_t ta = m.t[a]->get_timestamp_ticks(), tb = m.t[b]->get_timestamp_ticks();
        return tb > ta ? uint64_t(double(tb - ta) * double(m.period)) : 0;
    };
    while (!m_gpuMarks.empty())
    {
        const GpuMarks &m = m_gpuMarks.front();
        bool ready = true;
        for (const auto &t : m.t) ready = ready && (!t || t->is_signalled());
        for (const auto &t : m.fx) ready = ready && (!t || t->is_signalled());
        if (!ready)
        {
            if (m_gpuMarks.size() < 4096) break;   // never resolved (no frame context change): drop the oldest
            m_gpuMarks.pop_front();
            continue;
        }
        // issue 105 (A2): occlusion and bounce light (in a group: part of its time before the draws)
        const auto fxNs = [&](int a, int b) -> uint64_t {
            if (!m.fx[a] || !m.fx[b]) return 0;
            const uint64_t ta = m.fx[a]->get_timestamp_ticks(), tb = m.fx[b]->get_timestamp_ticks();
            return tb > ta ? uint64_t(double(tb - ta) * double(m.period)) : 0;
        };
        const uint64_t giNs = fxNs(0, 1), aoNs = fxNs(2, 3), lightsNs = fxNs(4, 5);   // issue 112: the effect lights
        n.gpuGiNs += giNs;
        n.gpuAoNs += aoNs;
        n.gpuLightsNs += lightsNs;
        n.gpuRtBuildNs += fxNs(6, 7);   // issue 116
        n.gpuRtNs += fxNs(8, 9);
        n.gpuRtReflectNs += fxNs(10, 11);
        n.gpuSkyNs += fxNs(12, 13);   // issue 121
        n.gpuSkyBakeNs += fxNs(14, 15);
        if (m.effectsOnly)
        {
            m_gpuMarks.pop_front();
            continue;
        }
        if (m.writeBack)
        {
            n.gpuNs[4] += ns(m, 4, 5);
            m_gpuMarks.pop_front();
            continue;
        }
        const uint64_t load = ns(m, 0, 1), shadow = ns(m, 2, 3), before = ns(m, 1, 4), draws = ns(m, 4, 5);
        const uint64_t aa = ns(m, 8, 9);   // issue 101 M3: SMAA (before the draws, so inside "before")
        n.gpuNs[0] += load;
        n.gpuNs[1] += shadow;
        n.gpuNs[2] += before > shadow + giNs + aoNs + lightsNs + aa ? before - shadow - giNs - aoNs - lightsNs - aa : 0;   // shadows on the ground, copies (issue 105: occlusion and bounce light apart; SMAA apart)
        n.gpuAaNs += aa;
        n.gpuNs[3] += draws;
        n.gpuShadowApplyNs += ns(m, 6, 7);   // issue 106: the shadows on the ground (part of the effects)
        ++n.gpuGroups;
        m_gpuMarks.pop_front();
    }
}

// a picture written back to VRAM, timed (DW5XL-DEBUG issue 103 perf: the "write-back" share)
void NativeRenderer::storeTimed(const void *nativePass, void *surface, uint32_t reason)
{
    const auto &pass = *static_cast<const ParallelGS::GSInterface::NativePass *>(nativePass);
    GpuMarks marks{};
    if (gpuTimes()) marks.t[4] = pass.cmd->write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    m_impl->storeSurface(*pass.cmd, pass, *static_cast<Impl::Surface *>(surface), reason);
    if (!gpuTimes()) return;
    marks.t[5] = pass.cmd->write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    marks.period = pass.cmd->get_device().get_gpu_properties().limits.timestampPeriod;
    marks.writeBack = true;
    m_gpuMarks.push_back(std::move(marks));
}

namespace
{
// Issue 101 M3 step 2: the inverse of a 3x4 affine transform (rows); false when it does not invert
bool invertAffine(const float m[3][4], float out[3][4])
{
    const double a = m[0][0], b = m[0][1], c = m[0][2], d = m[1][0], e = m[1][1], f = m[1][2], g = m[2][0], h = m[2][1],
                 i = m[2][2];
    const double A = e * i - f * h, B = f * g - d * i, C = d * h - e * g;
    const double det = a * A + b * B + c * C;
    const double scale = std::fabs(a) + std::fabs(b) + std::fabs(c) + std::fabs(d) + std::fabs(e) + std::fabs(f) +
                         std::fabs(g) + std::fabs(h) + std::fabs(i);
    if (!(std::fabs(det) > 1e-12 * scale * scale * scale)) return false;
    const double r[3][3] = {{A / det, (c * h - b * i) / det, (b * f - c * e) / det},
                            {B / det, (a * i - c * g) / det, (c * d - a * f) / det},
                            {C / det, (b * g - a * h) / det, (a * e - b * d) / det}};
    for (int row = 0; row < 3; ++row)
    {
        for (int col = 0; col < 3; ++col) out[row][col] = float(r[row][col]);
        out[row][3] = float(-(r[row][0] * m[0][3] + r[row][1] * m[1][3] + r[row][2] * m[2][3]));
    }
    return true;
}
} // namespace

void NativeRenderer::taaAdd(const native::Batch *mesh, const GSDrawState &s, Draw &d, bool clears, bool &resolveHere)
{
    resolveHere = false;
    if (native::Scene::antiAliasing() != 2)
    {
        if (m_taaWasOn)   // switched off: the histories go (switched on again later, every buffer starts again)
        {
            m_taa->reset();
            m_taaState.clear();
            m_taaCameraFbp = ~0u;
            m_taaWasOn = false;
        }
        return;
    }
    m_taaWasOn = true;
    const GSContext &c = s.context;
    const uint32_t fbp = c.frame.fbp;
    const bool colour = d.blend.writeColor;
    uint8_t &state = m_taaState[fbp];
    if (clears && state == TaaResolved) state = TaaNone;   // the buffer's next frame
    if (!mesh && s.prim.fst)   // 2D (texel coordinates): the HUD, text, copies; never jittered
    {
        resolveHere = startsHud(s, colour) && state == Taa3D;   // the one HUD start (gs_scene_phase.h), as SMAA's and the effects'
        return;
    }
    // 3D after this frame's resolve (DW5: additive effects between a 2D glow and the HUD) is drawn as it is: it
    // would not reach the history, so a jitter would only make it shimmer
    if (state == TaaResolved) return;
    if (colour) state = Taa3D;
    d.jitter = m_taa->active(fbp);
    if (mesh && m_taaCameraFbp == ~0u && mesh->camera.fx != 0.0f && mesh->camera.fy != 0.0f && mesh->camera.zb != 0.0f)
    {
        // the camera of this frame's 3D (its first decoded batch), with the offset its vertices were placed with
        const float ofx = c.xyoffset.ofx / 16.0f;
        const float ofy = nativeScale(m_scaleY) > 1.0f ? std::floor(c.xyoffset.ofy / 16.0f) : c.xyoffset.ofy / 16.0f;
        const float cam[8] = {mesh->camera.fx, mesh->camera.fy, mesh->camera.cx, mesh->camera.cy, mesh->camera.za,
                              mesh->camera.zb, ofx, ofy};
        std::memcpy(m_taaCamera, cam, sizeof(cam));
        m_taaCameraFbp = fbp;
    }
}

void NativeRenderer::taaStartResolve(uint32_t fbp)
{
    auto &n = native::counters();
    m_taaState[fbp] = TaaResolved;
    m_taaResolveFbp = fbp;
    m_taaResolveCameraValid = m_taaCameraFbp == fbp;
    std::memcpy(m_taaResolveCamera, m_taaCamera, sizeof(m_taaCamera));
    m_taaCameraFbp = ~0u;
    // the camera's motion from this frame back to the last one: the game's records (a frame collected whole by the
    // frame queue), else pieces of ground seen in both frames (A2 step 2), else unknown
    m_taaMotionKnown = false;
    int source = 2;
    if (m_taaResolveCameraValid) m_taaMotionKnown = viewMotionBack(m_taaMotion, source);
    ++n.taaMotion[m_taaMotionKnown ? source : 2];
}

bool NativeRenderer::viewMotionBack(float out[3][4], int &source)
{
    float inverse[3][4];
    if (m_collected && m_worldValid && m_previousWorldValid && invertAffine(m_worldToView, inverse))
    {
        // view now -> world -> view before
        for (int r = 0; r < 3; ++r)
            for (int col = 0; col < 4; ++col)
            {
                float v = col == 3 ? m_previousWorldToView[r][3] : 0.0f;
                for (int k = 0; k < 3; ++k) v += m_previousWorldToView[r][k] * inverse[k][col];
                out[r][col] = v;
            }
        source = 0;
        return true;
    }
    float beforeToNow[3][4];
    if (native::frameMotion(m_piecesBefore, m_pieces, beforeToNow) == native::MotionResult::Found &&
        invertAffine(beforeToNow, out))
    {
        source = 1;
        return true;
    }
    return false;
}

// DW5XL-DEBUG issue 121: writes the baked sky panorama (PS2X_SKY_DUMP) as an 8-bit PPM at a quarter size, alpha ignored
void NativeRenderer::collectSkyDump()
{
    if (m_skyDump.done && !m_skyDump.done->is_signalled()) return;
    const auto *h = static_cast<const uint16_t *>(m_impl->device.map_host_buffer(*m_skyDump.buffer, MEMORY_ACCESS_READ_BIT));
    const char *path = std::getenv("PS2X_SKY_DUMP");
    if (h && path)
    {
        const auto half = [](uint16_t v) {
            const uint32_t e = (v >> 10) & 31u, m = v & 1023u;
            const float x = e == 0 ? float(m) / 1024.0f / 16384.0f : std::ldexp(1.0f + float(m) / 1024.0f, int(e) - 15);
            return (v & 0x8000u) ? -x : x;
        };
        const uint32_t W = kSkyPanoW / 4u, H = kSkyPanoH / 4u;
        if (FILE *f = std::fopen(path, "wb"))
        {
            std::fprintf(f, "P6\n%u %u\n255\n", W, H);
            for (uint32_t y = 0; y < H; ++y)
                for (uint32_t x = 0; x < W; ++x)
                {
                    const uint16_t *t = h + (size_t(y * 4u) * kSkyPanoW + x * 4u) * 4u;
                    unsigned char px[3];
                    for (int c = 0; c < 3; ++c) px[c] = (unsigned char)(std::clamp(half(t[c]), 0.0f, 1.0f) * 255.0f + 0.5f);
                    std::fwrite(px, 1, 3, f);
                }
            std::fclose(f);
            std::fprintf(stderr, "[sky:bake] panorama written to %s\n", path);
        }
    }
    m_skyDump.buffer.reset();
    m_skyDump.done.reset();
}

// DW5XL-DEBUG issue 105 (A1): prints the effect view's counters of the frames the GPU has finished (wait: all of them,
// after the device is idle). One line per frame for the first 8 frames, then every 50th.
void NativeRenderer::collectViewStats(bool wait)
{
    if (wait) m_impl->device.wait_idle();
    while (!m_viewReadbacks.empty())
    {
        ViewReadback &rb = m_viewReadbacks.front();
        if (!wait && rb.done && !rb.done->is_signalled())
        {
            if (m_viewReadbacks.size() < 64) break;   // never resolved: drop the oldest
            m_viewReadbacks.pop_front();
            continue;
        }
        const auto *v = static_cast<const uint32_t *>(m_impl->device.map_host_buffer(*rb.buffer, MEMORY_ACCESS_READ_BIT));
        uint32_t u[VCount] = {};
        if (v)
        {
            std::memcpy(u, v, sizeof(u));
            std::memcpy(m_lastViewStats.data(), u, sizeof(u));
        }
        if (v && (rb.frame < 8u || rb.frame % 50u == 0u))
        {
            const auto f = [](uint32_t bits) { float x; std::memcpy(&x, &bits, 4); return x; };
            const auto pct = [](uint64_t a, uint64_t b) { return b ? 100.0 * double(a) / double(b) : 0.0; };
            std::string aoBins, giBins;
            for (int i = 0; i < 16; ++i)
            {
                aoBins += (i ? "," : "") + std::to_string(u[VAoBins + i]);
                giBins += (i ? "," : "") + std::to_string(u[VGiBins + i]);
            }
            const uint32_t depth = u[VWithDepth], normals = u[VNormalX] + u[VNormalY] + u[VNormalZ];
            std::fprintf(stderr,
                "[effect:view] view=%s frame=%llu picture=%ux%u k=%.2fx%.2f pixels=%u depth=%u (%.1f %%) gsZ=%u..%u "
                "viewDepth=%.2f..%.2f (depth view: near black, far white) equalZ x=%.1f %% y=%.1f %% noNormal=%u "
                "normals up/down=%.1f %% sideways=%.1f %% facing=%.1f %%\n"
                "[effect:view]   ao: darkened=%u (%.1f %% of depth) changed8bit=%u mean=%.4f samples=%u noDepth=%.1f %% "
                "occluded=%.1f %% bins(log2,1/512..)=%s\n"
                "[effect:view]   gi: nonzero=%u pastCutoff=%u changed8bit=%u max=%.5f mean=%.5f samples=%u hits=%.1f %% "
                "inRange=%.1f %% facing=%.1f %% bins(log2,1/512..)=%s; gi view scale x%.0f\n",
                native::Scene::effectViewName(native::Scene::EffectView(rb.view)), (unsigned long long)rb.frame,
                rb.width, rb.height, rb.kx, rb.ky, u[VPixels], depth, pct(depth, u[VPixels]),
                depth ? u[VZMin] : 0u, u[VZMax], depth ? f(u[VDepthMin]) : 0.0f, f(u[VDepthMax]),
                pct(u[VEqualX], u[VPairsX]), pct(u[VEqualY], u[VPairsY]), u[VDegenerate],
                pct(u[VNormalY], normals), pct(u[VNormalX], normals), pct(u[VNormalZ], normals),
                u[VAoPixels], pct(u[VAoPixels], depth), u[VAoChanged], u[VAoPixels] ? double(u[VAoSum]) / 1e4 / u[VAoPixels] : 0.0,
                u[VAoSamples], pct(u[VAoNoDepth], u[VAoSamples]), pct(u[VAoOccluded], u[VAoSamples]), aoBins.c_str(),
                u[VGiPixels], u[VGiVisible], u[VGiChanged], double(f(u[VGiMax])),
                u[VGiPixels] ? double(u[VGiSum]) / 1e5 / u[VGiPixels] : 0.0, u[VGiSamples],
                pct(u[VGiHits], u[VGiSamples]), pct(u[VGiInRange], u[VGiSamples]), pct(u[VGiFacing], u[VGiSamples]),
                giBins.c_str(), double(kBounceViewScale));
        }
        if (v) m_impl->device.unmap_host_buffer(*rb.buffer, MEMORY_ACCESS_READ_BIT);
        m_viewReadbacks.pop_front();
    }
}

// Issue 112: a draw whose texture effect_lights.txt lists joins the frame's effects; draws of one effect (their screen
// boxes overlapping: a flame's two triangles, a burst of sparks) become one light
bool NativeRenderer::noteEffectDraw(const GSContext &c, const GSDrawState &s, const GSPrimitiveBatch *prims, size_t count,
                                    bool sprite, GSTextureReplacer *textures, int &kind)
{
    kind = 0;
    if (!textures || count == 0) return false;
    const GSTextureReplacer::EffectLightEntry *e = textures->effectLightFor(tex0Bits(c.tex0), texaBits(s.texa), c.clamp);
    if (!e) return false;
    kind = e->kind;
    if (kind == 1 && !m_fx.flames) m_fx.flames = textures->packFlames();   // issue 122
    EffectsFrame::EffectDraw d;
    d.kind = kind;
    d.strength = e->strength;
    d.box[0] = d.box[1] = 1e30f;
    d.box[2] = d.box[3] = -1e30f;
    const float ofx = c.xyoffset.ofx / 16.0f, ofy = c.xyoffset.ofy / 16.0f;
    const uint32_t type = uint32_t(s.prim.type);
    const size_t per = sprite ? 2u : type == 0u ? 1u : type <= 2u ? 2u : 3u;
    for (size_t i = 0; i < count; ++i)
        for (size_t k = 0; k < per; ++k)
        {
            const GSVertex &v = prims[i].vertices[k];
            const float x = v.x - ofx, y = v.y - ofy;
            d.box[0] = std::min(d.box[0], x); d.box[1] = std::min(d.box[1], y);
            d.box[2] = std::max(d.box[2], x); d.box[3] = std::max(d.box[3], y);
            d.zSum += v.z;
            ++d.vertices;
            for (int ch = 0; ch < 3; ++ch) d.color[ch] += e->color[ch] * float((&v.r)[ch]) / 128.0f;
            d.alpha = std::max(d.alpha, std::min(float(v.a) / 128.0f, 1.0f));
        }
    ++native::counters().effectDraws[std::clamp(kind, 0, 3)];
    // the same effect: overlapping boxes (with a quarter of the smaller size to spare)
    for (EffectsFrame::EffectDraw &o : m_fx.effects)
    {
        if (o.kind != kind) continue;
        const float mx = 0.25f * std::min(o.box[2] - o.box[0], d.box[2] - d.box[0]);
        const float my = 0.25f * std::min(o.box[3] - o.box[1], d.box[3] - d.box[1]);
        if (d.box[0] > o.box[2] + mx || o.box[0] > d.box[2] + mx || d.box[1] > o.box[3] + my || o.box[1] > d.box[3] + my)
            continue;
        o.box[0] = std::min(o.box[0], d.box[0]); o.box[1] = std::min(o.box[1], d.box[1]);
        o.box[2] = std::max(o.box[2], d.box[2]); o.box[3] = std::max(o.box[3], d.box[3]);
        o.zSum += d.zSum;
        o.vertices += d.vertices;
        for (int ch = 0; ch < 3; ++ch) o.color[ch] += d.color[ch];
        o.alpha = std::max(o.alpha, d.alpha);
        return true;
    }
    if (m_fx.effects.size() >= 512u)
    {
        ++native::counters().effectLightsCapped;
        return true;
    }
    m_fx.effects.push_back(d);
    return true;
}

// Issue 112: the frame's effects as the light pass reads them (native_lights.comp, 20 floats each), nearest first,
// at most kMaxEffectLights
namespace {
constexpr uint32_t kMaxEffectLights = 64, kEffectLightFloats = 20;
// issue 122: after the lights, the pack's flame layers (native_lights.comp): a head of 4 floats (layers, size, strength,
// -) and PackFlames::kLayerFloats per layer
constexpr uint32_t kPackFlameTableFloats = 4u + PackFlames::kMaxLayers * PackFlames::kLayerFloats;
// each kind's light radius per half height of the drawn effect (view units; a soldier is about 180 high), and limits
struct EffectKindLight { float perHalfHeight, minRadius, maxRadius; };
constexpr EffectKindLight kEffectKinds[4] = {{0, 0, 0}, {30.0f, 400.0f, 2000.0f}, {5.0f, 200.0f, 1000.0f}, {6.0f, 300.0f, 1800.0f}};
}

// Issue 122: the pack's particles are hashes of the fire's seed, so a seed that changes re-rolls every particle: issue
// 112's seed (from the fire's place in the view) changed with every camera move. Here a pack flame (2 + type in float
// 11) takes the seed of last frame's fire in nearly the same direction (within 0.05 in x/z and y/z, about 3 degrees)
// and at nearly the same depth (within 25 %), the nearest first; a fire with none gets a new seed (a counter spread
// by the golden ratio). Several passes in one frame match against the same frame before.
void NativeRenderer::keepFireSeeds(std::vector<float> &records, uint32_t n)
{
    if (m_fireSeedFrame != m_frameSeq)
    {
        m_fireSeedsBefore.swap(m_fireSeeds);
        m_fireSeeds.clear();
        m_fireSeedFrame = m_frameSeq;
    }
    std::vector<bool> taken(m_fireSeedsBefore.size(), false);
    std::vector<FireSeed> now;
    for (uint32_t i = 0; i < n; ++i)
    {
        float *f = records.data() + size_t(i) * kEffectLightFloats;
        if (f[11] < 2.5f || !(f[2] > 0.0f)) continue;
        FireSeed me{f[0] / f[2], f[1] / f[2], f[2], 0.0f};
        int best = -1;
        float bestD = 1e30f;
        for (size_t j = 0; j < m_fireSeedsBefore.size(); ++j)
        {
            const FireSeed &o = m_fireSeedsBefore[j];
            if (taken[j] || std::abs(o.sx - me.sx) > 0.05f || std::abs(o.sy - me.sy) > 0.05f ||
                std::abs(o.depth - me.depth) > 0.25f * me.depth) continue;
            const float d = (o.sx - me.sx) * (o.sx - me.sx) + (o.sy - me.sy) * (o.sy - me.sy);
            if (d < bestD) { bestD = d; best = int(j); }
        }
        if (best >= 0)
        {
            taken[size_t(best)] = true;
            me.seed = m_fireSeedsBefore[size_t(best)].seed;
        }
        else
        {
            // the same frame's earlier pass may have given this fire one already
            for (const FireSeed &o : m_fireSeeds)
                if (std::abs(o.sx - me.sx) < 1e-4f && std::abs(o.sy - me.sy) < 1e-4f && std::abs(o.depth - me.depth) < 1e-2f * me.depth)
                    { me.seed = o.seed; best = 0; break; }
            if (best < 0) me.seed = std::fmod(float(m_fireSeedNext++) * 0.6180339887f, 1.0f) * 97.0f;
        }
        f[10] = me.seed;
        now.push_back(me);
    }
    if (!now.empty() || m_fireSeeds.empty()) m_fireSeeds = std::move(now);
}

uint32_t NativeRenderer::buildEffectLights(const EffectsFrame &fx, std::vector<float> &out, uint32_t &volumes)
{
    struct L { float depth; std::array<float, kEffectLightFloats> f; };
    std::vector<L> lights;
    volumes = 0;
    const float fxc = fx.camera[0], fyc = fx.camera[1], cx = fx.camera[2], cy = fx.camera[3], za = fx.camera[4], zb = fx.camera[5];
    for (const auto &e : fx.effects)
    {
        if (e.vertices == 0 || e.kind < 1 || e.kind > 3) continue;
        const double z = e.zSum / e.vertices;
        if (!(z > za + 0.5)) continue;
        const float D = float(zb / (z - za));
        if (!(D > 1.0f) || !std::isfinite(D)) continue;
        const float px = 0.5f * (e.box[0] + e.box[2]), py = 0.5f * (e.box[1] + e.box[3]);
        const float hw = std::max(0.5f * (e.box[2] - e.box[0]) * D / std::abs(fxc), 1.0f);
        const float hh = std::max(0.5f * (e.box[3] - e.box[1]) * D / std::abs(fyc), 1.0f);
        const float down = fyc > 0.0f ? 1.0f : -1.0f;   // view y of screen-down
        const EffectKindLight &k = kEffectKinds[e.kind];
        const float radius = std::clamp(k.perHalfHeight * (e.kind == 1 ? hh : std::max(hw, hh)), k.minRadius, k.maxRadius);
        L l{D, {}};
        float *f = l.f.data();
        f[0] = (px + fx.ofx - cx) * D / fxc;
        f[1] = (py + fx.ofy - cy) * D / fyc + (e.kind == 1 ? 0.25f * hh * down : 0.0f);   // a flame lights from its lower part
        f[2] = D;
        f[3] = radius;
        const float intensity = e.strength * e.alpha * native::Scene::effectLightStrength();
        for (int ch = 0; ch < 3; ++ch) f[4 + ch] = e.color[ch] / float(e.vertices) * intensity;
        f[7] = float(e.kind);
        f[8] = hw; f[9] = hh;
        f[10] = std::fmod(std::abs(f[0] * 0.0137f + f[2] * 0.0071f), 1.0f) * 97.0f;   // the flame's own pattern
        f[11] = (fx.fire && e.kind == 1) ? 1.0f : 0.0f;
        const float mx = 0.35f * (e.box[2] - e.box[0]) + 1.0f, my = 0.35f * (e.box[3] - e.box[1]) + 1.0f;
        f[12] = e.box[0] - mx; f[13] = e.box[1] - my; f[14] = e.box[2] + mx; f[15] = e.box[3] + my;
        if (f[11] != 0.0f && fx.flames)
        {
            // issue 122: the pack's flame instead of the noise volume: a brazier (the game's drawn flame at least
            // kBrazierHalfHeight high: Guan Du's brazier 69, its torches 42 and 50) or a torch, else the type it has;
            // 2 + type in f[11]. Its box: the pack flame stands on the drawn flame's foot, up to kPackFlameReach
            // times the drawn height above it and as wide either side
            constexpr float kBrazierHalfHeight = 60.0f, kPackFlameReach = 2.5f;
            int type = hh >= kBrazierHalfHeight ? PackFlames::Brazier : PackFlames::Torch;
            if (!fx.flames->hasKind(type)) type = type == PackFlames::Brazier ? PackFlames::Torch : PackFlames::Brazier;
            if (fx.flames->hasKind(type))
            {
                f[11] = float(2 + type);
                const float h = e.box[3] - e.box[1], cxp = 0.5f * (e.box[0] + e.box[2]), reach = kPackFlameReach * h + 2.0f;
                const float foot = down > 0.0f ? e.box[3] : e.box[1];
                f[12] = std::min(f[12], cxp - reach); f[14] = std::max(f[14], cxp + reach);
                f[13] = std::min(f[13], foot - reach); f[15] = std::max(f[15], foot + reach);
            }
        }
        f[16] = e.alpha;
        f[17] = down;
        static const bool trace = std::getenv("PS2X_EFFECT_LIGHT_TRACE") != nullptr;   // DW5XL-DEBUG issue 112
        if (trace)
            std::fprintf(stderr, "[effect:light] kind=%d box=%.1f,%.1f-%.1f,%.1f gsz=%.1f za=%.1f zb=%.1f depth=%.1f "
                         "view=%.1f,%.1f hw=%.1f hh=%.1f radius=%.1f colour=%.2f,%.2f,%.2f alpha=%.2f\n", e.kind,
                         e.box[0], e.box[1], e.box[2], e.box[3], z, za, zb, D, f[0], f[1], hw, hh, radius,
                         e.color[0] / e.vertices, e.color[1] / e.vertices, e.color[2] / e.vertices, e.alpha);
        if (!fx.lights) { f[4] = f[5] = f[6] = 0.0f; }   // FIRE LOOK NEW without EFFECT LIGHTS: volumes only
        if (!fx.lights && f[11] == 0.0f) continue;
        lights.push_back(l);
    }
    std::sort(lights.begin(), lights.end(), [](const L &a, const L &b) { return a.depth < b.depth; });
    if (lights.size() > kMaxEffectLights)
    {
        native::counters().effectLightsCapped += lights.size() - kMaxEffectLights;
        lights.resize(kMaxEffectLights);
    }
    out.clear();
    for (const L &l : lights)
    {
        out.insert(out.end(), l.f.begin(), l.f.end());
        if (l.f[11] != 0.0f) ++volumes;
    }
    return uint32_t(lights.size());
}

// Issue 105 (A2): is this picture (an Impl::Surface) the armed frame's scene?
bool NativeRenderer::effectsSurface(const void *surface) const
{
    const auto &s = *static_cast<const Impl::Surface *>(surface);
    return m_fx.armed && s.fbp == m_fx.fbp && s.fbw == m_fx.fbw && s.fpsm == m_fx.fpsm && s.color && s.valid;
}

// Issue 105 (A2): occlusion and bounce light over the armed frame's finished 3D scene (its picture and the picture's
// own depth: the native draws' continuous Z; VRAM's Z only where the picture was loaded from VRAM), once. With an
// effect view (PS2X_EFFECT_VIEW) the picture gets one pass's own result instead (A1).
// DW5XL-DEBUG issue 114: PS2X_SKY_SUN=x,y,z puts the sun at that view-space direction (checks of shafts and flare)
// DW5XL-DEBUG issue 121: PS2X_SKY_SUN_WORLD=x,y,z (world, y down) a light fixed in the world, turned into the view
// by the sky's rotation each frame as the game's own light is (the disc check: a low sun the camera can see)
static bool skySunWorldOverride(const float *viewToWorld, float out[3])
{
    static const struct O { bool on = false; float v[3] = {}; } o = [] {
        O r;
        const char *e = std::getenv("PS2X_SKY_SUN_WORLD");
        r.on = e && std::sscanf(e, "%f,%f,%f", &r.v[0], &r.v[1], &r.v[2]) == 3;
        return r;
    }();
    if (!o.on) return false;
    for (int c = 0; c < 3; ++c)   // view_c = sum_i R[3c + i] * world_i (R's columns are the view axes in the world)
        out[c] = viewToWorld[3 * c] * o.v[0] + viewToWorld[3 * c + 1] * o.v[1] + viewToWorld[3 * c + 2] * o.v[2];
    return true;
}

static bool skySunOverride(float out[3])
{
    static const struct O { bool on = false; float v[3] = {}; } o = [] {
        O r;
        const char *e = std::getenv("PS2X_SKY_SUN");
        r.on = e && std::sscanf(e, "%f,%f,%f", &r.v[0], &r.v[1], &r.v[2]) == 3;
        return r;
    }();
    if (o.on) std::memcpy(out, o.v, sizeof(o.v));
    return o.on;
}

// Issue 116: the frame's ray-tracing scene: one bottom-level shape of all its decoded triangles as drawn (rebuilt each
// frame, built for speed: the characters move every frame), one top-level scene holding it; bound with the
// triangles, their texel coordinates and states and VRAM for the traced passes (native_rt.h bindings 7..11).
bool NativeRenderer::buildRtScene(void *command, const void *nativePass)
{
    Impl &impl = *m_impl;
    CommandBuffer &cmd = *static_cast<CommandBuffer *>(command);
    const auto &pass = *static_cast<const ParallelGS::GSInterface::NativePass *>(nativePass);
    // this frame's (the HUD is starting), else the last frame's (the passes run at the next frame's start); the
    // objects first, then the ground (a shape of its own)
    const bool own = !m_rtVerts.empty() || !m_rtGround.empty();
    const std::vector<float> &objects = own ? m_rtVerts : m_rtPrevVerts, &ground = own ? m_rtGround : m_rtPrevGround;
    const std::vector<float> &objectTexels = own ? m_rtTexels : m_rtPrevTexels, &groundTexels = own ? m_rtGroundTexels : m_rtPrevGroundTexels;
    const std::vector<CasterState> &frameStates = own ? m_rtStates : m_rtPrevStates;
    // Issue 123 steps 2-3: the world cache's models come first in the buffers (their triangles in model space, their
    // states first); this frame's static draws of them and the unseen placements in range are instances of them
    const std::vector<WorldCache::Instance> &drawn = own ? m_rtInstances : m_rtPrevInstances;
    std::vector<WorldCache::Instance> &unseen = m_rtWorldScratch;
    unseen.clear();
    if (own && m_frameCameraValid && m_frameCameraSeq == m_frameSeq && worldCacheOn())
    {
        if (m_worldPlacedFrame != m_frameSeq + 1u) m_world.placeFrame(drawn, m_frameCamera, m_frameSeq + 1u);
        m_worldPlacedFrame = m_frameSeq + 1u;
        const float picture[4] = {m_shadow.camera[0], m_shadow.camera[1], m_shadow.camera[2] - m_shadow.ofx, m_shadow.camera[3] - m_shadow.ofy};
        const float rect[4] = {float(m_shadow.frame[0]), float(m_shadow.frame[1]), float(m_shadow.frame[2]), float(m_shadow.frame[3])};
        static const float s_range = [] { const char *e = std::getenv("PS2X_WORLD_RANGE"); return e ? float(std::atof(e)) : 9000.0f; }();
        m_world.unseen(m_frameCamera, picture, rect, s_range, m_frameSeq + 1u, unseen);
    }
    const std::vector<float> &arena = m_world.arenaVerts();
    const std::vector<WorldCache::State> &arenaStates = m_world.arenaStates();
    const uint32_t arenaTriangles = uint32_t(arena.size() / 12u);
    const uint32_t objectTriangles = uint32_t(objects.size() / 12u), groundTriangles = uint32_t(ground.size() / 12u);
    const uint32_t triangles = objectTriangles + groundTriangles;
    auto &n = native::counters();
    if (!impl.rtCapable || (triangles == 0u && drawn.empty() && unseen.empty()))
    {
        ++n.rtEmpty;
        return false;
    }
    std::vector<float> &verts = m_rtScratch, &texels = m_rtScratchTexels;
    verts.assign(arena.begin(), arena.end());
    const float stateShift = float(arenaStates.size());   // the frame's states follow the arena's
    for (const std::vector<float> *part : {&objects, &ground})
    {
        const size_t at = verts.size();
        verts.insert(verts.end(), part->begin(), part->end());
        if (stateShift != 0.0f)
            for (size_t i = at + 3u; i < verts.size(); i += 4u)
                if (verts[i] != 0.0f) verts[i] += stateShift;
    }
    texels.assign(m_world.arenaTexels().begin(), m_world.arenaTexels().end());
    texels.insert(texels.end(), objectTexels.begin(), objectTexels.end());
    texels.insert(texels.end(), groundTexels.begin(), groundTexels.end());
    std::vector<CasterState> &states = m_rtScratchStates;
    states.resize(arenaStates.size());
    if (!arenaStates.empty()) std::memcpy(states.data(), arenaStates.data(), arenaStates.size() * sizeof(CasterState));
    states.insert(states.end(), frameStates.begin(), frameStates.end());
    static_assert(sizeof(WorldCache::State) == sizeof(CasterState), "the cache keeps CasterStates");
    Device &device = impl.device;
    BufferCreateInfo info{};
    info.domain = BufferDomain::Host;
    info.size = verts.size() * sizeof(float);
    info.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    BufferHandle vb = device.create_buffer(info, verts.data());
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    info.size = std::max<size_t>(texels.size(), 2u) * sizeof(float);
    BufferHandle tb = device.create_buffer(info, texels.empty() ? nullptr : texels.data());
    info.size = std::max<size_t>(states.size(), 1u) * sizeof(CasterState);
    BufferHandle sb = device.create_buffer(info, states.empty() ? nullptr : states.data());
    if (!vb || !tb || !sb)
    {
        ++n.rtEmpty;
        return false;
    }
    // one shape per part (objects: mask 1; the ground: mask 2), built for speed (rebuilt every frame); an instance's
    // custom index is its first triangle in the buffers (native_rt.h adds it to the hit's primitive)
    const uint32_t partTriangles[2] = {objectTriangles, groundTriangles};
    RTASHandle blas[2];
    std::vector<VkAccelerationStructureInstanceKHR> instances(2u + drawn.size() + unseen.size(), VkAccelerationStructureInstanceKHR{});
    std::vector<RTASInstance> ri(instances.size(), RTASInstance{});
    uint32_t count = 0;
    cmd.begin_rtas_batch();
    // issue 123: the models admitted since the last scene: built once (fast trace), kept until the cache is cleared
    const std::vector<WorldCache::Model> &models = m_world.models();
    if (impl.worldBlas.size() < models.size()) impl.worldBlas.resize(models.size());
    for (uint32_t m : m_world.takeNewModels())
    {
        BottomRTASGeometry geometry{};
        geometry.format = VK_FORMAT_R32G32B32_SFLOAT;
        geometry.vbo = vb->get_device_address() + VkDeviceAddress(models[m].first) * 48u;
        geometry.num_vertices = models[m].triangles * 3u;
        geometry.stride = 16;
        geometry.index_type = VK_INDEX_TYPE_NONE_KHR;
        geometry.num_primitives = models[m].triangles;
        BottomRTASCreateInfo binfo{};
        binfo.mode = BLASMode::Static;
        binfo.geometries = &geometry;
        binfo.count = 1;
        impl.worldBlas[m] = device.create_rtas(binfo, &cmd, nullptr);
        if (impl.worldBlas[m]) m_world.markBuilt(m);
        ++n.worldBlasBuilt;
        n.worldBlasTriangles += models[m].triangles;
    }
    for (uint32_t part = 0, first = arenaTriangles; part < 2; first += partTriangles[part], ++part)
    {
        if (!partTriangles[part]) continue;
        BottomRTASGeometry geometry{};
        geometry.format = VK_FORMAT_R32G32B32_SFLOAT;
        geometry.vbo = vb->get_device_address() + VkDeviceAddress(first) * 48u;
        geometry.num_vertices = partTriangles[part] * 3u;
        geometry.stride = 16;
        geometry.index_type = VK_INDEX_TYPE_NONE_KHR;
        geometry.num_primitives = partTriangles[part];
        BottomRTASCreateInfo binfo{};
        binfo.mode = BLASMode::Skinned;
        binfo.geometries = &geometry;
        binfo.count = 1;
        blas[part] = device.create_rtas(binfo, &cmd, nullptr);
        if (!blas[part]) continue;
        VkAccelerationStructureInstanceKHR &instance = instances[count];
        instance.transform.matrix[0][0] = instance.transform.matrix[1][1] = instance.transform.matrix[2][2] = 1.0f;
        instance.instanceCustomIndex = first;
        instance.mask = part == 0 ? 1u : 2u;
        instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        instance.accelerationStructureReference = blas[part]->get_device_address();
        ri[count].instance = &instance;
        ++count;
    }
    for (const std::vector<WorldCache::Instance> *list : {&drawn, static_cast<const std::vector<WorldCache::Instance> *>(&unseen)})
        for (const WorldCache::Instance &in : *list)
        {
            if (in.model >= impl.worldBlas.size() || !impl.worldBlas[in.model]) continue;
            const WorldCache::Model &model = models[in.model];
            VkAccelerationStructureInstanceKHR &instance = instances[count];
            std::memcpy(instance.transform.matrix, in.modelToView, sizeof(instance.transform.matrix));
            instance.instanceCustomIndex = model.first;
            instance.mask = model.ground ? 2u : 1u;
            instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            instance.accelerationStructureReference = impl.worldBlas[in.model]->get_device_address();
            ri[count].instance = &instance;
            ++count;
        }
    n.worldDrawnInstances += drawn.size();
    n.worldCachedInstances += unseen.size();
    cmd.end_rtas_batch();
    if (!count)
    {
        ++n.rtEmpty;
        return false;
    }
    cmd.barrier(VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    TopRTASCreateInfo tinfo{};
    tinfo.instances = ri.data();
    tinfo.count = count;
    cmd.begin_rtas_batch();
    RTASHandle tlas = device.create_rtas(tinfo, &cmd);
    cmd.end_rtas_batch();
    if (!tlas)
    {
        ++n.rtEmpty;
        return false;
    }
    cmd.barrier(VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT);
    cmd.set_rtas(0, 7, *tlas);
    cmd.set_storage_buffer(0, 8, *vb);
    cmd.set_storage_buffer(0, 9, *tb);
    cmd.set_storage_buffer(0, 10, *sb);
    cmd.set_storage_buffer(0, 11, *pass.vram);
    ++n.rtScenes;
    n.rtTriangles += triangles;
    n.rtBatches += own ? m_rtBatches : m_rtPrevBatches;
    return true;
}

void NativeRenderer::runEffects(const void *nativePass, void *surface, GpuMarks *group)
{
    const auto &pass = *static_cast<const ParallelGS::GSInterface::NativePass *>(nativePass);
    Impl::Surface &s = *static_cast<Impl::Surface *>(surface);
    Impl &impl = *m_impl;
    CommandBuffer &cmd = *pass.cmd;
    const EffectsFrame fx = m_fx;
    m_fx = {};
    ++native::counters().effectsAt[std::min<uint32_t>(fx.reason, native::Counters::EffectsAtCount - 1u)];
    if (!s.color || !s.depth) return;
    // the bounce light, then the occlusion factor (issue 113), then the effect lights (issue 112)
    impl.ensureScratch(VkDeviceSize(s.W) * s.H * 8u + (kMaxEffectLights * kEffectLightFloats + kPackFlameTableFloats) * 4u);
    ApplyPush ap{};
    ap.size[0] = s.W; ap.size[1] = s.H;
    ap.kx = s.kx; ap.ky = s.ky;
    ap.ofx = fx.ofx;
    ap.ofy = s.ky > 1.0f ? std::floor(fx.ofy) : fx.ofy;   // as the draws placed it
    ap.fx = fx.camera[0]; ap.fy = fx.camera[1]; ap.cx = fx.camera[2]; ap.cy = fx.camera[3];
    ap.za = fx.camera[4]; ap.zb = fx.camera[5];
    pictureDepthCamera(ap.za, ap.zb, impl.depthCam[1] > 0.0f);
    // ambient occlusion: a radius of about a sixth of a soldier's height, strength 1.2 by default
    ap.aoRadius = 30.0f;
    ap.aoStrength = native::Scene::aoStrength();
    // one bounce of light from what is up to about half a soldier's height away
    ap.giRadius = 80.0f;
    ap.giStrength = native::Scene::giStrength();
    ShadowBlock block{};   // bound (the layout's), not read by these passes
    const uint32_t gx = (s.W + 7u) / 8u, gy = (s.H + 7u) / 8u;
    const auto effect = [&](Program *program, bool pano = false) {
        cmd.set_program(program);
        cmd.enable_subgroup_size_control(false);
        cmd.set_subgroup_size_log2(false, 0, 0);
        pictureConstants(cmd);   // issue 148
        cmd.set_storage_texture(0, 0, s.color->get_view());
        cmd.set_texture(0, 1, s.depth->get_view(), StockSampler::NearestClamp);
        std::memcpy(cmd.allocate_constant_data(0, 2, sizeof(block)), &block, sizeof(block));
        if (pano)   // issue 121: the sky panorama (the sun effects read the clouds over the disc)
            cmd.set_texture(0, 3, impl.skyPano->get_view(), StockSampler::LinearWrap);
        else
            cmd.set_texture(0, 3, impl.blank->get_view(), StockSampler::NearestClamp);
        cmd.set_storage_buffer(0, 4, *impl.scratch);
        cmd.set_storage_buffer(0, 5, *impl.viewStats);
        cmd.push_constants(&ap, 0, sizeof(ap));
        cmd.dispatch(gx, gy, 1u);
        Impl::barrierAll(cmd);
    };
    Impl::barrierAll(cmd);
    GpuMarks own{};
    GpuMarks *marks = group ? group : gpuTimes() ? &own : nullptr;
    const auto mark = [&](int i) {
        if (marks) marks->fx[i] = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    };
    // Issue 116 (RAY TRACING): the frame's scene, built once, then the traced passes in place of the screen-space ones
    uint32_t rt = 0;
    if (fx.rt != 0u && fx.view == 0 && impl.rtCapable)
    {
        mark(6);
        const bool built = buildRtScene(&cmd, nativePass);
        mark(7);
        if (built) rt = fx.rt;
    }
    const auto rtPass = [&](Program *program, uint32_t step, uint32_t rays, const ApplyPush &base, bool pano = false) {
        RtPush rp{};
        rp.base = base;
        const float *L = fx.shadowLight;
        const float len = std::sqrt(L[0] * L[0] + L[1] * L[1] + L[2] * L[2]);
        for (int k = 0; k < 3; ++k) rp.light[k] = len > 1e-6f ? L[k] / len : 0.0f;
        static const float s_sun = [] {   // DW5XL-DEBUG issue 116: the sun's angular radius (tan) for the shadows' softness
            const char *e = std::getenv("PS2X_RT_SUN_SIZE");
            const float v = e ? float(std::atof(e)) : 0.02f;
            return v > 0.0f && v < 0.5f ? v : 0.02f;
        }();
        rp.light[3] = s_sun;
        rp.info[0] = uint32_t(pass.vram_size / 4u);
        rp.info[1] = uint32_t(m_frameSeq);
        rp.info[2] = rays;
        rp.info[3] = step;
        cmd.set_program(program);
        cmd.enable_subgroup_size_control(false);
        cmd.set_subgroup_size_log2(false, 0, 0);
        pictureConstants(cmd);   // issue 148
        cmd.set_storage_texture(0, 0, s.color->get_view());
        cmd.set_texture(0, 1, s.depth->get_view(), StockSampler::NearestClamp);
        std::memcpy(cmd.allocate_constant_data(0, 2, sizeof(block)), &block, sizeof(block));
        if (pano)   // issue 121: the sky panorama (reflections that leave the scene)
            cmd.set_texture(0, 3, impl.skyPano->get_view(), StockSampler::LinearWrap);
        else
            cmd.set_texture(0, 3, impl.blank->get_view(), StockSampler::NearestClamp);
        cmd.set_storage_buffer(0, 4, *impl.scratch);
        cmd.set_storage_buffer(0, 5, *impl.viewStats);
        impl.ensureReflect(64u);
        cmd.set_storage_buffer(0, 12, *impl.reflect);
        cmd.push_constants(&rp, 0, sizeof(rp));
        cmd.dispatch(gx, gy, 1u);
        Impl::barrierAll(cmd);
    };
    // Issue 125: the traced shadows and occlusion trace one ray per pixel and are denoised over frames (FidelityFX's
    // shadow denoiser, gs_native_denoise.cpp) between their trace and apply steps, where the GPU can run it;
    // DW5XL-DEBUG PS2X_RT_DENOISE=0: today's rays and 4x4 average instead
    const bool aoTraced = fx.ao && (rt & native::Scene::RtOcclusion) != 0;
    // M4: and the reflections (FidelityFX's reflection denoiser) between their trace and apply steps
    const bool denoise = ((rt & (native::Scene::RtShadows | native::Scene::RtReflections)) != 0 || aoTraced) &&
                         NativeDenoise::enabled() && m_denoise->supported();
    const uint32_t planeOffset = s.W * s.H;
    if (denoise)
    {
        NativeDenoise::Camera cam;
        cam.valid = true;
        cam.fx = ap.fx; cam.fy = ap.fy; cam.cx = ap.cx; cam.cy = ap.cy; cam.za = ap.za; cam.zb = ap.zb;
        cam.ofx = ap.ofx; cam.ofy = ap.ofy; cam.kx = ap.kx; cam.ky = ap.ky;
        float motion[3][4];
        int source = 2;
        const bool known = viewMotionBack(motion, source);
        m_denoise->begin(s.fbp, s.W, s.H, cam, known ? motion : nullptr);
    }
    if (rt & native::Scene::RtShadows)
    {
        // the sun's shadows: rays per pixel by SHADOW QUALITY (LOW 1 .. ULTRA 4); the ground keeps 60 % of its light
        // (issue 125: denoised, one ray per pixel; flag 0x400 = the apply step takes the denoised value as it is)
        mark(8);
        ApplyPush sp = ap;
        sp.lightStrength = 0.6f;
        // DW5XL-DEBUG issue 116: PS2X_RT_VIEW=shadows writes what the rays found instead (native_rt.comp)
        static const bool s_view = [] { const char *e = std::getenv("PS2X_RT_VIEW"); return e && std::strcmp(e, "shadows") == 0; }();
        static const bool s_trace = std::getenv("PS2X_RT_TRACE") != nullptr;
        if (s_trace)
            std::fprintf(stderr, "[rt] shadow light=%.3f,%.3f,%.3f game=%.3f,%.3f,%.3f triangles=%zu prev=%zu states=%zu\n",
                         fx.shadowLight[0], fx.shadowLight[1], fx.shadowLight[2], fx.light[0], fx.light[1], fx.light[2],
                         m_rtVerts.size() / 12u, m_rtPrevVerts.size() / 12u, m_rtStates.size());
        // issue 145: 0x800 = the lit pixels' sun shares are recorded: the shadow takes the sun part only
        const uint32_t rays = (denoise ? 0x401u : uint32_t(std::clamp(native::Scene::shadowQuality(), 1, 4))) |
                              (s_view ? 0x100u : 0u) | (native::Scene::sunlightGain() > 1.0f || native::Scene::hdrLighting() ? 0x800u : 0u) |
                              (native::Scene::hdrLighting() ? 0x4000u : 0u);   // issue 148: the sun part in linear light
        rtPass(impl.rt, 0u, rays, sp);
        if (denoise)
        {
            m_denoise->run(cmd, NativeDenoise::Shadows, s.depth, *impl.scratch, planeOffset);
            if (!aoTraced) m_denoise->save(cmd, s.depth, *impl.scratch, planeOffset);
        }
        rtPass(impl.rt, 1u, rays, sp);
        mark(9);
        ++native::counters().rtPasses[0];
    }
    if (fx.view != 0)
    {
        // DW5XL-DEBUG issue 105 (A1, PS2X_EFFECT_VIEW): the picture gets one pass's own result instead of the
        // passes: counters cleared (minima at their largest), occlusion measured, the bounce light gathered, then
        // the view written; the counters are copied out and printed when the GPU has them ([effect:view])
        cmd.fill_buffer(*impl.viewStats, 0u);
        cmd.fill_buffer(*impl.viewStats, 0x7F800000u, VDepthMin * 4u, 4u);   // +infinity
        cmd.fill_buffer(*impl.viewStats, ~0u, VZMin * 4u, 4u);
        Impl::barrierAll(cmd);
        ap.view = uint32_t(fx.view);
        ap.viewStep = 0;
        effect(impl.ao);
        ap.giStep = 0;
        effect(impl.gi);
        ap.viewStep = 1;
        if (fx.view == int(native::Scene::EffectView::Bounce))
        {
            ap.giStep = 1;
            effect(impl.gi);
        }
        else if (fx.view == int(native::Scene::EffectView::Occlusion) || fx.view == int(native::Scene::EffectView::Rim))
        {
            ap.aoStep = 1;   // the smoothed factor (issue 113)
            effect(impl.ao);
        }
        else
            effect(impl.ao);
        BufferCreateInfo rinfo{};
        rinfo.size = VCount * 4u;
        rinfo.domain = BufferDomain::CachedHost;
        rinfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        ViewReadback rb;
        rb.buffer = impl.device.create_buffer(rinfo);
        cmd.copy_buffer(*rb.buffer, *impl.viewStats);
        cmd.barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
        rb.done = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        rb.view = fx.view;
        rb.width = s.W; rb.height = s.H; rb.kx = s.kx; rb.ky = s.ky;
        rb.frame = m_viewFrames++;
        m_viewReadbacks.push_back(std::move(rb));
        return;
    }
    if (fx.lights || fx.fire)
    {
        // issue 112: the frame's fire, spark and musou lights over the scene, and the flames drawn as volumes; before
        // the bounce light and occlusion, so walls the fire lights tint the people near them (owner 2026-12-16)
        std::vector<float> data;
        uint32_t volumes = 0;
        const uint32_t n = buildEffectLights(fx, data, volumes);
        keepFireSeeds(data, n);   // issue 122
        native::counters().effectLights += n;
        for (uint32_t i = 0; i < n; ++i)   // issue 122: noise volumes (1) and the pack's flames (2 + type)
        {
            const float v = data[size_t(i) * kEffectLightFloats + 11u];
            if (v == 1.0f) ++native::counters().fireVolumes;
            else if (v == 3.0f || v == 4.0f) ++native::counters().packFlames[int(v) - 2];
        }
        if (n != 0)
        {
            const VkDeviceSize base = VkDeviceSize(s.W) * s.H * 8u, bytes = data.size() * sizeof(float);
            std::memcpy(cmd.update_buffer(*impl.scratch, base, bytes), data.data(), size_t(bytes));
            // issue 122: the pack's flame layers after the lights (only when a fire draws one: 2 + type in f[11])
            bool packed = false;
            for (uint32_t i = 0; i < n && !packed; ++i) packed = data[size_t(i) * kEffectLightFloats + 11u] >= 3.0f;
            if (packed && impl.prepareFlames(fx.flames))
            {
                std::vector<float> table(kPackFlameTableFloats, 0.0f);
                const size_t layers = std::min<size_t>(fx.flames->layers.size(), PackFlames::kMaxLayers);
                table[0] = float(layers);
                static const float sizeMul = [] { const char *e = std::getenv("PS2X_PACK_FLAME_SIZE"); const float v = e ? float(std::atof(e)) : 1.0f; return v > 0.0f ? v : 1.0f; }();   // DW5XL-DEBUG
                static const float strength = [] { const char *e = std::getenv("PS2X_PACK_FLAME_STRENGTH"); const float v = e ? float(std::atof(e)) : 1.0f; return v >= 0.0f ? v : 1.0f; }();   // DW5XL-DEBUG
                table[1] = sizeMul;
                table[2] = strength;
                static const bool view = std::getenv("PS2X_PACK_FLAME_VIEW") != nullptr;   // DW5XL-DEBUG issue 122: plain squares
                table[3] = view ? 1.0f : 0.0f;
                for (size_t l = 0; l < layers; ++l)
                {
                    const auto r = fx.flames->record(l);
                    std::copy(r.begin(), r.end(), table.begin() + 4 + l * PackFlames::kLayerFloats);
                }
                std::memcpy(cmd.update_buffer(*impl.scratch, base + VkDeviceSize(kMaxEffectLights) * kEffectLightFloats * 4u,
                                              table.size() * sizeof(float)), table.data(), table.size() * sizeof(float));
            }
            else if (packed)
            {
                // the textures could not be uploaded: those fires get the noise volume
                for (uint32_t i = 0; i < n; ++i)
                {
                    float &v = data[size_t(i) * kEffectLightFloats + 11u];
                    if (v >= 3.0f) v = 1.0f;
                }
                std::memcpy(cmd.update_buffer(*impl.scratch, base, bytes), data.data(), size_t(bytes));
            }
            impl.bindFlames(cmd);
            Impl::barrierAll(cmd);
            ap.lightCount = n;
            ap.lightFlags = (fx.lights ? 1u : 0u) | (volumes ? 2u : 0u) | (fx.lights && native::Scene::effectShadows() ? 4u : 0u);
            ap.time = float(m_frameSeq) / 30.0f;
            ap.lightStrength = 1.0f;
            if (native::Scene::specular() && native::Scene::specularPbr())   // issue 118: highlights from the records
                ap.lightFlags |= 8u | ((uint32_t(m_frameSeq) & 0x7FFFFFu) << 9);
            impl.ensureReflect(VkDeviceSize(s.W) * s.H * 16u + (VkDeviceSize(s.W) * s.H + 1u) / 2u * 16u);
            cmd.set_storage_buffer(0, 12, *impl.reflect);
            mark(4);
            if (rt & native::Scene::RtLights)
            {
                rtPass(impl.lightsRt, 0u, 1u, ap);   // issue 116: their shadows traced through the scene
                ++native::counters().rtPasses[2];
            }
            else
                effect(impl.lights);
            mark(5);
            ++native::counters().effectLightPasses;
        }
    }
    if (fx.gi)
    {
        // bounce light: gathered into the scratch buffer first (colours stay as they are meanwhile), then added
        mark(0);
        if (rt & native::Scene::RtBounce)
        {
            // issue 116: one ray per pixel out to about one and a half soldiers' height; the hit's light needs the
            // game's light colour and ambient (after the two planes)
            float la[6] = {fx.lightColor[0], fx.lightColor[1], fx.lightColor[2], fx.ambient[0], fx.ambient[1], fx.ambient[2]};
            std::memcpy(cmd.update_buffer(*impl.scratch, VkDeviceSize(s.W) * s.H * 8u, sizeof(la)), la, sizeof(la));
            Impl::barrierAll(cmd);
            ApplyPush bp = ap;
            bp.giRadius = 240.0f;
            bp.giStrength = ap.giStrength * 0.15f;
            {
                rtPass(impl.rt, 4u, 1u, bp);
                rtPass(impl.rt, 5u, 1u, bp);
            }
            ++native::counters().rtPasses[3];
        }
        else
        {
            ap.giStep = 0;
            effect(impl.gi);
            ap.giStep = 1;
            effect(impl.gi);
        }
        mark(1);
        ++m_stats.giFrames;
    }
    if (fx.ao)
    {
        // ambient occlusion, from the depth
        mark(2);
        if (rt & native::Scene::RtOcclusion)
        {
            // issue 116: two rays per pixel over the hemisphere, out to about a third of a soldier's height
            ApplyPush op = ap;
            op.aoRadius = 60.0f;
            const uint32_t rays = denoise ? 0x401u : 2u;   // issue 125: one ray, denoised
            rtPass(impl.rt, 2u, rays, op);
            if (denoise)
            {
                m_denoise->run(cmd, NativeDenoise::Occlusion, s.depth, *impl.scratch, planeOffset);
                m_denoise->save(cmd, s.depth, *impl.scratch, planeOffset);
            }
            rtPass(impl.rt, 3u, rays, op);
            ++native::counters().rtPasses[1];
        }
        else
        {
            ap.aoStep = 0;
            effect(impl.ao);
            ap.aoStep = 1;   // issue 113: smoothed, then applied
            effect(impl.ao);
        }
        mark(3);
        ++m_stats.aoFrames;
    }
    if (rt & native::Scene::RtReflections)
    {
        // issue 116: the shiny pixels the draws recorded (shine maps) reflect what one ray along their mirror direction
        // hits (the hit's light as the bounce light's: the game's light colour and ambient after the two planes)
        mark(10);
        // issue 121: then the sky's rotation (9) and the panorama's share (0: no sky; SKY NEW drew one this frame)
        float la[16] = {fx.lightColor[0], fx.lightColor[1], fx.lightColor[2], fx.ambient[0], fx.ambient[1], fx.ambient[2]};
        const bool skyInReflections = m_skySun.valid && m_skySun.share > 0.0f && impl.skyPano;
        if (skyInReflections)
        {
            std::memcpy(la + 6, m_skySun.viewToWorld, sizeof(m_skySun.viewToWorld));
            la[15] = m_skySun.share;
        }
        std::memcpy(cmd.update_buffer(*impl.scratch, VkDeviceSize(s.W) * s.H * 8u, sizeof(la)), la, sizeof(la));
        Impl::barrierAll(cmd);
        static const float s_strength = [] {   // PS2X_REFLECT_STRENGTH: at most this share of the reflected light
            const char *e = std::getenv("PS2X_REFLECT_STRENGTH");
            const float v = e ? float(std::atof(e)) : 0.6f;
            return v >= 0.0f && v <= 4.0f ? v : 0.6f;
        }();
        ApplyPush rp = ap;
        rp.giRadius = 3000.0f;
        rp.giStrength = s_strength;
        static const bool s_view = [] { const char *e = std::getenv("PS2X_RT_VIEW"); return e && std::strcmp(e, "reflections") == 0; }();
        rtPass(impl.rt, 6u, 1u, rp, skyInReflections);
        if (denoise)
            m_denoise->runReflections(cmd, s.depth, *impl.scratch, planeOffset);   // issue 125 M4
        rtPass(impl.rt, 7u, 1u | (s_view ? 0x200u : 0u), rp);   // DW5XL-DEBUG PS2X_RT_VIEW=reflections
        mark(11);
        ++native::counters().rtPasses[4];
    }
    if (denoise)
        m_denoise->end();   // issue 125: a denoised signal that did not run this frame starts again
    if (fx.sun && fx.view == 0)
    {
        // issue 114: light shafts and the lens flare, from the sun at the game's light direction (view space); issue 121:
        // from the disc the sky drew this frame, dimmed by the clouds over it
        float sunDir[3] = {fx.light[0], fx.light[1], fx.light[2]};
        skySunOverride(sunDir);
        const SkySun disc = m_skySun;
        m_skySun.valid = false;
        float game[2] = {-1.0f, -1.0f};   // DW5XL-DEBUG issue 121: the game's light on the picture (trace, the disc check)
        if (disc.valid)
            skySunWorldOverride(disc.viewToWorld, sunDir);
        if (sunDir[2] > 1e-6f)
        {
            game[0] = (fx.camera[0] * sunDir[0] / sunDir[2] + fx.camera[2] - fx.ofx) * s.kx;
            game[1] = (fx.camera[1] * sunDir[1] / sunDir[2] + fx.camera[3] - ap.ofy) * s.ky;
        }
        if (disc.valid)
            std::memcpy(sunDir, disc.view, sizeof(sunDir));
        const float lx = sunDir[0], ly = sunDir[1], lz = sunDir[2];
        const float len = std::sqrt(lx * lx + ly * ly + lz * lz);
        float p[17] = {};   // issue 121: 13..16 the disc (up space) and the panorama share
        if (len > 1e-6f && lz / len > 0.05f)
        {
            p[0] = (fx.camera[0] * lx / lz + fx.camera[2] - fx.ofx) * s.kx;
            p[1] = (fx.camera[1] * ly / lz + fx.camera[3] - ap.ofy) * s.ky;
            p[2] = 1.0f;
        }
        const float lum = 0.3f * fx.lightColor[0] + 0.59f * fx.lightColor[1] + 0.11f * fx.lightColor[2];
        const float night = std::clamp((0.33f - lum) / 0.15f, 0.0f, 1.0f);
        const float top = std::max({fx.lightColor[0], fx.lightColor[1], fx.lightColor[2], 1e-3f});
        for (int k = 0; k < 3; ++k) p[3 + k] = 0.5f * (1.0f + fx.lightColor[k] / top) * (night > 0.5f ? 0.8f : 1.0f);
        p[6] = 0.35f * (1.0f - 0.7f * night);
        p[7] = 1.0f - night;
        p[8] = std::fabs(fx.camera[0]) * 0.01f * s.kx;   // a little over the drawn disc (issue 121: 0.3 degrees, 0.00524 rad)
        const bool pano = disc.valid && disc.share > 0.0f && impl.skyPano;
        if (pano)
        {
            std::memcpy(p + 13, disc.up, sizeof(disc.up));
            p[16] = disc.share;
        }
        p[9] = std::floor(float(fx.frame[0]) * s.kx); p[10] = std::floor(float(fx.frame[1]) * s.ky);
        p[11] = std::ceil(float(fx.frame[2] + 1) * s.kx) - 1.0f; p[12] = std::ceil(float(fx.frame[3] + 1) * s.ky) - 1.0f;
        static const bool s_trace = std::getenv("PS2X_SKY_TRACE") != nullptr;   // DW5XL-DEBUG issue 114
        if (s_trace)
            std::fprintf(stderr, "[sky:sun] front=%d at=%.1f,%.1f picture=%ux%u one_degree=%.2f px disc=%d share=%.2f game=%.1f,%.1f\n", int(p[2]), p[0], p[1], s.W, s.H,
                         std::fabs(fx.camera[0]) * 0.0174533f * s.kx, int(disc.valid), double(p[16]), game[0], game[1]);
        if (p[2] > 0.5f)
        {
            std::memcpy(cmd.update_buffer(*impl.scratch, 0, sizeof(p)), p, sizeof(p));
            Impl::barrierAll(cmd);
            effect(impl.sunFx, pano);
            ++native::counters().sunPasses;
        }
    }
    if (marks == &own)
    {
        own.effectsOnly = true;
        own.period = cmd.get_device().get_gpu_properties().limits.timestampPeriod;
        m_gpuMarks.push_back(std::move(own));
    }
}

// Issue 144: a look's photo, textures/sky/<name>.dw5xlsky (written by dw5xl_skyprep; overcast: the day photo, greyed by
// the look): a 68-byte header, then RGB9E5 texels row by row from the top row
namespace {
SkyPhotoFile loadSkyPhoto(int look)
{
    SkyPhotoFile ph;
    ph.look = look;
    const auto t0 = std::chrono::steady_clock::now();
    namespace fs = std::filesystem;
    static const char *files[5] = {"day", "day", "dusk", "dawn", "night"};
    const char *root = std::getenv("PS2X_TEXTURES");
    const fs::path file = ((root && *root) ? fs::path(root) : PS2Runtime::getIoPaths().elfDirectory / "textures") / "sky" /
                          (std::string(files[std::clamp(look, 0, 4)]) + ".dw5xlsky");
    ph.file = file.string();
    std::ifstream in(file, std::ios::binary);
    if (!in) { ph.error = "no file"; return ph; }
    char head[68] = {};
    uint32_t u[17] = {};
    if (!in.read(head, sizeof(head)) || std::memcmp(head, "DW5XLSKY", 8) != 0) { ph.error = "not a .dw5xlsky file"; return ph; }
    std::memcpy(u, head + 8, 60);
    float f[6];
    std::memcpy(f, &u[3], sizeof(f));
    if (u[0] != 1u || u[1] == 0 || u[2] == 0 || u[1] > 16384u || u[2] > 16384u) { ph.error = "bad header"; return ph; }
    ph.w = u[1]; ph.h = u[2];
    ph.top = f[0]; ph.bottom = f[1]; ph.sunAz = f[2]; ph.sunEl = f[3]; ph.horizon = f[5]; ph.flags = u[9];
    ph.texels.resize(size_t(ph.w) * ph.h);
    if (!in.read(reinterpret_cast<char *>(ph.texels.data()), std::streamsize(ph.texels.size() * 4u))) { ph.error = "short file"; ph.texels.clear(); return ph; }
    ph.ok = ph.horizon > 0.0f;
    if (!ph.ok) ph.error = "no horizon brightness";
    ph.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return ph;
}
} // namespace

// Issue 114 (SKY NEW): the sky over the game's sky quad's rectangle (native_sky.comp), with the last frame's camera
// Issue 121: textures/<serial>/sky_stages.txt: "<stage> dawn|day|overcast|dusk|night" per line (# comments), read once;
// the look a stage is listed with, or -1
namespace {
int skyStageLook(int stage)
{
    static const std::vector<int> table = [] {
        std::vector<int> t(256, -1);
        namespace fs = std::filesystem;
        const auto &io = PS2Runtime::getIoPaths();
        std::string serial = fs::path(io.elfPath).filename().string();
        for (char &c : serial) c = char(std::toupper(static_cast<unsigned char>(c)));
        serial.erase(std::remove(serial.begin(), serial.end(), '.'), serial.end());
        std::replace(serial.begin(), serial.end(), '_', '-');
        const char *root = std::getenv("PS2X_TEXTURES");
        const fs::path file = ((root && *root) ? fs::path(root) : io.elfDirectory / "textures") / serial / "sky_stages.txt";
        std::ifstream in(file);
        std::string line;
        int listed = 0;
        while (std::getline(in, line))
        {
            if (const size_t hash = line.find('#'); hash != std::string::npos) line.erase(hash);
            std::istringstream words(line);
            int id = -1; std::string name;
            if (!(words >> id >> name) || id < 0 || id > 255) continue;
            const char *names[5] = {"day", "overcast", "dusk", "dawn", "night"};
            for (int k = 0; k < 5; ++k) if (name == names[k]) { t[size_t(id)] = k; ++listed; }
        }
        if (listed) std::fprintf(stderr, "[sky] %s: %d stages listed\n", file.string().c_str(), listed);
        return t;
    }();
    return stage >= 0 && stage < 256 ? table[size_t(stage)] : -1;
}
} // namespace

void NativeRenderer::runSky(void *command, void *surface)
{
    CommandBuffer &cmd = *static_cast<CommandBuffer *>(command);
    Impl::Surface &s = *static_cast<Impl::Surface *>(surface);
    Impl &impl = *m_impl;
    const SkyDraw sky = m_skyDraw;
    m_skyDraw.pending = false;
    if (!s.color || !s.depth || !m_skyView.valid) return;
    SkyView v = m_skyView;
    skySunOverride(v.light);
    // the world's rotation: last frame's first piece of ground (drawn in world coordinates), else the game's record
    if (!v.rotation)
    {
        const float (*m)[4] = !m_pieces.empty() ? m_pieces.front().modelToView : m_worldValid ? m_worldToView : nullptr;
        v.source = !m_pieces.empty() ? 2 : m_worldValid ? 1 : 0;
        bool ok = m != nullptr;
        for (int r = 0; r < 3 && ok; ++r)
        {
            const float len = std::sqrt(m[r][0] * m[r][0] + m[r][1] * m[r][1] + m[r][2] * m[r][2]);
            ok = len > 1e-6f;
            for (int k = 0; k < 3 && ok; ++k) v.viewToWorld[r * 3 + k] = m[r][k] / len;
        }
        v.rotation = ok;
    }
    // Issue 117: settle the sky once per battle: the sun is pinned in the world at the battle start; the rotation keeps
    // the battle's first source (the game's record or a piece of ground) and the last good rotation when that source
    // is missing for a frame. Issue 144: the battle starts when the game sets its cameras up (or the stage changes);
    // the mood (light colour, ambient, fog) follows the game for its first second and is then fixed (gs_sky_lock.h).
    SkySettle &st = m_skySettle;
    const uint64_t field = m_field == ~0ull ? 0 : m_field;
    float in[10];
    std::memcpy(in, v.lightColor, 12); std::memcpy(in + 3, v.ambient, 12); std::memcpy(in + 6, v.fog, 12);
    in[9] = v.fogKnown ? 1.0f : 0.0f;
    const bool newBattle = st.lock.update(field, native::Scene::skyBattle(), native::Scene::skyStage(), in);
    if (newBattle)
    {
        st.sunHave = false; st.lastRotation = false; st.source = 0;
    }
    const float *cur = st.lock.mood;
    std::memcpy(v.lightColor, cur, 12); std::memcpy(v.ambient, cur + 3, 12); std::memcpy(v.fog, cur + 6, 12);
    v.fogKnown = cur[9] > 0.5f;
    const char *rotationFrom = "none";
    if (v.rotation && st.source == 0) st.source = v.source;
    if (v.rotation && v.source == st.source)
    {
        std::memcpy(st.lastViewToWorld, v.viewToWorld, sizeof(st.lastViewToWorld)); st.lastRotation = true;
        rotationFrom = v.source == 2 ? "pieces" : "record";
    }
    else if (st.lastRotation)
    {
        std::memcpy(v.viewToWorld, st.lastViewToWorld, sizeof(st.lastViewToWorld)); v.rotation = true;
        rotationFrom = "kept"; ++st.rotationKept;
    }
    else if (v.rotation)
        rotationFrom = v.source == 2 ? "pieces" : "record";
    if (v.rotation)
    {
        const float *R = v.viewToWorld;   // world_i = sum_c R[3c + i] * view_c
        skySunWorldOverride(R, v.light);   // DW5XL-DEBUG issue 121
        if (!st.sunHave)
        {
            const float len = std::sqrt(v.light[0] * v.light[0] + v.light[1] * v.light[1] + v.light[2] * v.light[2]);
            if (len > 1e-6f)
            {
                for (int i = 0; i < 3; ++i)
                    st.sunWorld[i] = (R[i] * v.light[0] + R[3 + i] * v.light[1] + R[6 + i] * v.light[2]) / len;
                st.sunHave = true;
            }
        }
        if (st.sunHave)
            for (int c = 0; c < 3; ++c)
                v.light[c] = R[3 * c] * st.sunWorld[0] + R[3 * c + 1] * st.sunWorld[1] + R[3 * c + 2] * st.sunWorld[2];
    }
    impl.ensureScratch(VkDeviceSize(s.W) * s.H * 8u + (kMaxEffectLights * kEffectLightFloats + kPackFlameTableFloats) * 4u);
    float p[40] = {};
    GpuMarks own;   // issue 121: GPU time of the sky pass ([native:gpu] sky=) and of its bake (skyBake=)
    std::memcpy(p, v.viewToWorld, sizeof(v.viewToWorld));
    // DW5XL-DEBUG issue 114: PS2X_SKY_KEY=1 the sky in magenta (test mask); issue 121: =2 the sun disc alone, white on black
    static const float s_key = [] { const char *e = std::getenv("PS2X_SKY_KEY"); return e ? (e[0] == '2' ? 2.0f : 1.0f) : 0.0f; }();
    p[32] = s_key;
    p[9] = v.rotation ? 1.0f : 0.0f;
    std::memcpy(p + 10, v.light, sizeof(v.light));
    // issue 117: the sky's time in seconds from the PS2's fields (59.94 a second), not from frames drawn
    p[13] = float(std::fmod(double(field), 59.94 * 3600.0 * 4.0) / 59.94);
    static const float s_wind = [] { const char *e = std::getenv("PS2X_SKY_WIND"); return e ? float(std::atof(e)) : 1.0f; }();   // DW5XL-DEBUG issue 117
    p[33] = 0.25f * s_wind;   // cloud drift: a quarter of issue 114's
    std::memcpy(p + 14, v.lightColor, sizeof(v.lightColor));
    // night: a dim light (the game's night stages light their scene with a low, bluish light)
    const float lum = 0.3f * v.lightColor[0] + 0.59f * v.lightColor[1] + 0.11f * v.lightColor[2];
    p[17] = std::clamp((0.33f - lum) / 0.15f, 0.0f, 1.0f);
    // the stage's fog colour (its scene clear): the horizon's haze, and a very dark one means night
    if (v.fogKnown)
    {
        std::memcpy(p + 27, v.fog, sizeof(v.fog));
        p[30] = 1.0f;
        const float fogLum = 0.3f * v.fog[0] + 0.59f * v.fog[1] + 0.11f * v.fog[2];
        p[17] = std::max(p[17], std::clamp((0.1f - fogLum) / 0.06f, 0.0f, 1.0f));
    }
    std::memcpy(p + 18, v.ambient, sizeof(v.ambient));
    // the stage's mood from its light: bright stages get a clear blue sky, dim ones a grey overcast one
    const float mood = std::clamp((lum - 0.25f) / 0.45f, 0.0f, 1.0f);
    p[31] = mood;
    p[21] = 0.75f - 0.35f * mood;   // cloud cover
    p[22] = std::floor(float(sky.rect[0]) * s.kx); p[23] = std::floor(float(sky.rect[1]) * s.ky);
    p[24] = std::ceil(float(sky.rect[2] + 1) * s.kx) - 1.0f; p[25] = std::ceil(float(sky.rect[3] + 1) * s.ky) - 1.0f;
    static const float s_alpha = [] { const char *e = std::getenv("PS2X_SKY_ALPHA"); return e ? float(std::atof(e)) : 128.0f; }();   // DW5XL-DEBUG
    p[26] = s_alpha / 255.0f;   // the alpha the game's quad leaves (vertex alpha 0x80)
    // Issue 121: the battle's look (time of day) and its sky panorama, baked in bands of rows once the sun is known
    {
        // issue 144: the look is decided once a battle, when the stage's list names it or the mood is fixed
        if (newBattle)
        {
            st.bakeLook = -1; st.stage = st.lock.stage; st.bakeRow = 0; st.bakeDone = false;
            st.bakeSun[0] = st.bakeSun[1] = st.bakeSun[2] = 0.0f;
        }
        if (st.stage < 0) st.stage = st.lock.stage;
        if (st.bakeLook < 0)
        {
            const int listed = skyStageLook(st.stage);
            if (listed >= 0 || st.lock.frozen)
            {
                int look = p[17] > 0.5f ? 4 : 0;
                const float sunUp = st.sunHave ? -st.sunWorld[1] : 0.5f;
                if (look == 0 && v.lightColor[0] > 1.25f * v.lightColor[2] && sunUp < 0.26f) look = 2;   // warm and low: dusk
                else if (look == 0 && mood < 0.35f) look = 1;                                             // dim: overcast
                const char *how = "auto";
                if (listed >= 0) { look = listed; how = "listed"; }
                st.bakeLook = look;
                static const char *names[5] = {"day", "overcast", "dusk", "dawn", "night"};
                std::fprintf(stderr, "[sky] battle %llu (set-up %u) stage %d look %s (%s) field=%llu\n",
                             (unsigned long long)st.lock.battles, st.lock.battle, st.stage, names[look], how,
                             (unsigned long long)field);
            }
        }
        {
            // issue 144: the lock's state every 600 fields (cheap; criterion 1 reads it)
            static uint64_t s_nextReport = 0;
            if (field >= s_nextReport || s_nextReport > field + 600u)
            {
                s_nextReport = field + 600u;
                std::fprintf(stderr, "[sky:lock] battle=%llu set-up=%u stage=%d look=%d frozen=%d ignored=%llu lateFog=%llu keptSetUps=%llu bakes=%llu field=%llu\n",
                             (unsigned long long)st.lock.battles, st.lock.battle, st.stage, st.bakeLook, int(st.lock.frozen),
                             (unsigned long long)st.lock.ignored, (unsigned long long)st.lock.lateFog,
                             (unsigned long long)st.lock.kept, (unsigned long long)st.bakes, (unsigned long long)field);
            }
        }
        // issue 144: the look's photo, read on a thread; the bake waits for it
        if (st.bakeLook >= 0 && impl.skyPhotoLook != st.bakeLook && !impl.skyPhotoPending.valid())
            impl.skyPhotoPending = std::async(std::launch::async, loadSkyPhoto, st.bakeLook);
        if (impl.skyPhotoPending.valid() && impl.skyPhotoPending.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
        {
            Impl::SkyPhoto ph = impl.skyPhotoPending.get();
            impl.skyPhoto.reset();
            if (ph.ok && impl.device.image_format_is_supported(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT))
            {
                auto info = ImageCreateInfo::immutable_2d_image(ph.w, ph.h, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32);
                ImageInitialData initial{};
                initial.data = ph.texels.data();
                impl.skyPhoto = impl.device.create_image(info, &initial);
                std::fprintf(stderr, "[sky:photo] look %d: %s %ux%u rows %.0f..%.0f deg, sun az %.1f el %.1f%s, horizon %.4g, read in %.0f ms\n",
                             ph.look, ph.file.c_str(), ph.w, ph.h, ph.top, ph.bottom, ph.sunAz, ph.sunEl,
                             (ph.flags & 2u) ? " (kept)" : "", ph.horizon, ph.ms);
            }
            else
                std::fprintf(stderr, "[sky:photo] look %d: %s: %s - the computed sky\n", ph.look, ph.file.c_str(),
                             ph.ok ? "RGB9E5 not filterable" : ph.error.c_str());
            ph.texels.clear();
            ph.texels.shrink_to_fit();
            impl.skyPhotoLook = ph.look;
            impl.skyPhotoInfo = std::move(ph);
        }
        const bool photoReady = impl.skyPhotoLook == st.bakeLook;
        if (st.bakeLook >= 0 && !st.bakeDone && st.sunHave && impl.skyBake && photoReady)
        {
            if (st.bakeRow == 0)
            {
                // towards the sun in up space (the world's y points down); a light from below the horizon just above it
                float u[3] = {st.sunWorld[0], std::max(-st.sunWorld[1], 0.02f), st.sunWorld[2]};
                const float len = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
                for (int k = 0; k < 3; ++k) st.bakeSun[k] = u[k] / len;
                // issue 144: the photo's brightness: its horizon as bright as the stage's fog colour (sky_tone's curve);
                // turned so its sun's side faces the game's light
                st.bakePhoto[0] = impl.skyPhoto ? 1.0f : 0.0f;
                st.bakePhoto[1] = st.bakePhoto[2] = 0.0f;
                if (impl.skyPhoto)
                {
                    static const float defaults[5] = {0.72f, 0.6f, 0.55f, 0.55f, 0.12f};
                    float target = defaults[std::clamp(st.bakeLook, 0, 4)];
                    if (p[30] > 0.5f) target = std::clamp(0.3f * p[27] + 0.59f * p[28] + 0.11f * p[29], 0.06f, 0.8f);
                    st.bakePhoto[1] = -std::log(1.0f - target) / impl.skyPhotoInfo.horizon;
                    st.bakePhoto[2] = impl.skyPhotoInfo.sunAz * 0.01745329f - std::atan2(st.bakeSun[0], st.bakeSun[2]);
                    std::fprintf(stderr, "[sky:photo] bake: horizon target %.3f (%s), scale %.3f, turn %.1f deg\n", target,
                                 p[30] > 0.5f ? "fog" : "default", st.bakePhoto[1], st.bakePhoto[2] * 57.29578f);
                }
            }
            impl.ensureSkyPano();
            static const float s_steps = [] { const char *e = std::getenv("PS2X_SKY_CLOUD_STEPS"); return e ? float(std::atof(e)) : 64.0f; }();   // DW5XL-DEBUG
            const float b[12] = {st.bakeSun[0], st.bakeSun[1], st.bakeSun[2], float(st.bakeLook), s_steps,
                                 st.bakePhoto[0], st.bakePhoto[1], st.bakePhoto[2], impl.skyPhotoInfo.top, impl.skyPhotoInfo.bottom,
                                 float(impl.skyPhotoInfo.h), 0.0f};
            if (gpuTimes()) own.fx[14] = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
            std::memcpy(cmd.update_buffer(*impl.scratch, 0, sizeof(b)), b, sizeof(b));
            Impl::barrierAll(cmd);
            const uint32_t rows = std::min(kSkyBandRows, kSkyPanoH - st.bakeRow);
            ApplyPush bp{};
            bp.size[0] = kSkyPanoW; bp.size[1] = kSkyPanoH;
            bp.lightCount = st.bakeRow; bp.lightFlags = rows;
            ShadowBlock bakeBlock{};
            cmd.set_program(impl.skyBake);
            cmd.enable_subgroup_size_control(false);
            cmd.set_subgroup_size_log2(false, 0, 0);
            cmd.set_specialization_constant_mask(0);
            cmd.set_storage_texture(0, 0, impl.skyPano->get_view());
            cmd.set_texture(0, 1, s.depth->get_view(), StockSampler::NearestClamp);
            std::memcpy(cmd.allocate_constant_data(0, 2, sizeof(bakeBlock)), &bakeBlock, sizeof(bakeBlock));
            if (impl.skyPhoto && st.bakePhoto[0] > 0.5f)   // issue 144: the photo (longitude wraps)
                cmd.set_texture(0, 3, impl.skyPhoto->get_view(), StockSampler::LinearWrap);
            else
                cmd.set_texture(0, 3, impl.blank->get_view(), StockSampler::NearestClamp);
            cmd.set_storage_buffer(0, 4, *impl.scratch);
            cmd.set_storage_buffer(0, 5, *impl.viewStats);
            cmd.push_constants(&bp, 0, sizeof(bp));
            cmd.dispatch(kSkyPanoW / 8u, (rows + 7u) / 8u, 1u);
            Impl::barrierAll(cmd);
            if (gpuTimes()) own.fx[15] = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
            ++native::counters().skyBakeBands;
            st.bakeRow += rows;
            if (st.bakeRow >= kSkyPanoH)
            {
                st.bakeDone = true; st.bakeDoneField = field; ++st.bakes;
                ++native::counters().skyBakes;
                static const char *s_dump = std::getenv("PS2X_SKY_DUMP");   // DW5XL-DEBUG issue 121
                if (s_dump && *s_dump && !m_skyDump.buffer && m_skyDump.frame == 0)
                {
                    BufferCreateInfo rinfo{};
                    rinfo.size = VkDeviceSize(kSkyPanoW) * kSkyPanoH * 8u;
                    rinfo.domain = BufferDomain::CachedHost;
                    rinfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                    m_skyDump.buffer = impl.device.create_buffer(rinfo);
                    VkBufferImageCopy copy{};
                    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    copy.imageExtent = {kSkyPanoW, kSkyPanoH, 1};
                    cmd.copy_image_to_buffer(*m_skyDump.buffer, *impl.skyPano, 1, &copy);
                    cmd.barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
                    m_skyDump.done = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
                    m_skyDump.frame = 1;
                }
                std::fprintf(stderr, "[sky:bake] done look=%d stage=%d sun(up)=%.3f,%.3f,%.3f photo=%d field=%llu bakes=%llu\n", st.bakeLook, st.stage,
                             st.bakeSun[0], st.bakeSun[1], st.bakeSun[2], int(st.bakePhoto[0]), (unsigned long long)field, (unsigned long long)st.bakes);
            }
        }
        p[34] = st.bakeDone ? std::clamp(float(int64_t(field - st.bakeDoneField)) / 30.0f, 0.0f, 1.0f) : 0.0f;   // fades in over 0.5 s
        p[35] = float(st.bakeLook);
        // issue 148 M3 (LIGHTING HDR): the sky's and the sun disc's scene light (DW5XL-DEBUG PS2X_HDR_SKY_GAIN, PS2X_HDR_DISC_GAIN)
        static const float s_skyGain = [] { const char *e = std::getenv("PS2X_HDR_SKY_GAIN"); return e ? float(std::atof(e)) : 1.4f; }();
        static const float s_discGain = [] { const char *e = std::getenv("PS2X_HDR_DISC_GAIN"); return e ? float(std::atof(e)) : 6.0f; }();
        p[37] = s_skyGain;
        p[38] = s_discGain;
        // issue 144: the photo keeps its own moon (the night photo): no disc of ours over it
        p[36] = (st.bakeDone && st.bakePhoto[0] > 0.5f && (impl.skyPhotoInfo.flags & 2u)) ? 1.0f : 0.0f;
    }
    // issue 121: the disc as native_sky.comp draws it (the pinned sun, lifted to at least 0.02 above the horizon in up
    // space), for the shafts and the flare; without the world's rotation the sky has no up space: they keep the light
    m_skySun.valid = false;
    if (v.rotation && st.sunHave)
    {
        const float *R = v.viewToWorld;
        float up[3] = {st.sunWorld[0], std::max(-st.sunWorld[1], 0.02f), st.sunWorld[2]};
        const float len = std::sqrt(up[0] * up[0] + up[1] * up[1] + up[2] * up[2]);
        for (float &c : up) c /= len;
        const float world[3] = {up[0], -up[1], up[2]};
        for (int c = 0; c < 3; ++c)
        {
            m_skySun.view[c] = R[3 * c] * world[0] + R[3 * c + 1] * world[1] + R[3 * c + 2] * world[2];
            m_skySun.up[c] = up[c];
        }
        m_skySun.share = impl.skyPano ? p[34] : 0.0f;
        std::memcpy(m_skySun.viewToWorld, v.viewToWorld, sizeof(v.viewToWorld));
        m_skySun.valid = true;
    }
    static const bool s_trace = std::getenv("PS2X_SKY_TRACE") != nullptr;   // DW5XL-DEBUG issue 114
    if (s_trace)
        std::fprintf(stderr, "[sky] rect=%.0f,%.0f..%.0f,%.0f rotation=%d (pieces %zu, record %d) light=%.3f,%.3f,%.3f colour=%.3f,%.3f,%.3f "
                     "ambient=%.3f,%.3f,%.3f night=%.2f up(view)=%.3f,%.3f,%.3f fog=%.3f,%.3f,%.3f(%d) field=%llu time=%.3f battle=%llu "
                     "from=%s sun(world)=%.4f,%.4f,%.4f raw=%.3f,%.3f,%.3f frozen=%d ignored=%llu kept=%llu look=%d stage=%d share=%.2f bakeRow=%u bakes=%llu\n", p[22], p[23], p[24], p[25], int(v.rotation), m_pieces.size(),
                     int(m_worldValid), v.light[0], v.light[1], v.light[2], v.lightColor[0], v.lightColor[1], v.lightColor[2],
                     v.ambient[0], v.ambient[1], v.ambient[2], p[17], v.viewToWorld[1], v.viewToWorld[4], v.viewToWorld[7],
                     v.fog[0], v.fog[1], v.fog[2], int(v.fogKnown), (unsigned long long)field, p[13], (unsigned long long)st.lock.start,
                     rotationFrom, st.sunWorld[0], st.sunWorld[1], st.sunWorld[2], in[0], in[1], in[2],
                     int(st.lock.frozen), (unsigned long long)st.lock.ignored, (unsigned long long)st.rotationKept, st.bakeLook, st.stage, p[34], st.bakeRow,
                     (unsigned long long)st.bakes);
    std::memcpy(cmd.update_buffer(*impl.scratch, 0, sizeof(p)), p, sizeof(p));
    Impl::barrierAll(cmd);
    ApplyPush ap{};
    ap.size[0] = s.W; ap.size[1] = s.H;
    ap.kx = s.kx; ap.ky = s.ky;
    ap.ofx = sky.ofx;
    ap.ofy = s.ky > 1.0f ? std::floor(sky.ofy) : sky.ofy;
    ap.fx = v.camera[0]; ap.fy = v.camera[1]; ap.cx = v.camera[2]; ap.cy = v.camera[3];
    ap.za = v.camera[4]; ap.zb = v.camera[5];
    pictureDepthCamera(ap.za, ap.zb, m_impl->depthCam[1] > 0.0f);
    ShadowBlock block{};
    if (gpuTimes()) own.fx[12] = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    cmd.set_program(impl.sky);
    cmd.enable_subgroup_size_control(false);
    cmd.set_subgroup_size_log2(false, 0, 0);
    pictureConstants(cmd);   // issue 148
    cmd.set_storage_texture(0, 0, s.color->get_view());
    cmd.set_texture(0, 1, s.depth->get_view(), StockSampler::NearestClamp);
    std::memcpy(cmd.allocate_constant_data(0, 2, sizeof(block)), &block, sizeof(block));
    if (impl.skyPano && p[34] > 0.0f)   // issue 121: the panorama (longitude wraps)
        cmd.set_texture(0, 3, impl.skyPano->get_view(), StockSampler::LinearWrap);
    else
        cmd.set_texture(0, 3, impl.blank->get_view(), StockSampler::NearestClamp);
    cmd.set_storage_buffer(0, 4, *impl.scratch);
    cmd.set_storage_buffer(0, 5, *impl.viewStats);
    cmd.push_constants(&ap, 0, sizeof(ap));
    cmd.dispatch((s.W + 7u) / 8u, (s.H + 7u) / 8u, 1u);
    Impl::barrierAll(cmd);
    if (gpuTimes())
    {
        own.fx[13] = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        own.effectsOnly = true;
        own.period = cmd.get_device().get_gpu_properties().limits.timestampPeriod;
        m_gpuMarks.push_back(std::move(own));
    }
    ++native::counters().skyPasses;
    if (v.rotation) ++native::counters().skyWithRotation;
}

// Issue 105 (A2): the passes on their own (a draw reads the scene picture, the next frame starts): on the picture as
// it is, in a pass of its own
void NativeRenderer::runEffectsAlone(ParallelGS::GSInterface &gs)
{
    m_fx.alone = false;
    Impl::Surface *found = nullptr;
    for (Impl::Surface &c : m_impl->surfaces)
        if (effectsSurface(&c)) found = &c;
    if (!found)
    {
        m_fx = {};   // the picture is gone (written back and dropped): nothing to run on
        return;
    }
    Impl::Surface &s = *found;
    gs.native_draw(s.fbp, s.fbw, s.fpsm, s.zbp, s.zpsm, 0, 0, s.pw - 1u, s.ph - 1u,
                   [&](const ParallelGS::GSInterface::NativePass &pass) {
        runEffects(&pass, &s, nullptr);
        s.dirty = true;
    });
    updateDirtyPages();
}

void NativeRenderer::flush(ParallelGS::GSInterface &gs)
{
    if (gpuTimes()) collectGpuTimes();
    if (NativeTaa::gpuTimes())
    {
        m_taa->collectGpuTimes();
        m_denoise->collectGpuTimes();
    }
    if (NativeTaa::gpuTimes()) m_bloom->collectGpuTimes();   // issue 111
    if (!m_viewReadbacks.empty()) collectViewStats(false);
    if (m_skyDump.buffer) collectSkyDump();   // DW5XL-DEBUG issue 121
    static_assert(sizeof(State) == 176, "State must match native_draw.frag DrawState");
    if (m_draws.empty())
    {
        if (m_fx.alone) runEffectsAlone(gs);   // issue 105 (A2)
        writeBackAsked(gs);   // a draw waits for a picture to reach VRAM
        return;
    }
    ++m_stats.groups;
    ++native::counters().groups;
    ++native::counters().ended[std::min<uint32_t>(native::counters().endReason.exchange(4u), 4u)];
    const uint64_t callsBefore = m_stats.drawCalls;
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
    // issue 105 (A2): while the scene's effects are to come, its picture covers the whole scene (as the ground pass)
    if (m_fx.armed && t.fbp == m_fx.fbp && t.fbw == m_fx.fbw && t.fpsm == m_fx.fpsm && m_fx.frame[0] <= m_fx.frame[2] &&
        m_fx.frame[1] <= m_fx.frame[3])
    {
        m_rect[0] = std::min(m_rect[0], m_fx.frame[0]); m_rect[1] = std::min(m_rect[1], m_fx.frame[1]);
        m_rect[2] = std::max(m_rect[2], m_fx.frame[2]); m_rect[3] = std::max(m_rect[3], m_fx.frame[3]);
    }
    const uint32_t x0 = uint32_t(m_rect[0]), y0 = uint32_t(m_rect[1]);
    const uint32_t w = uint32_t(m_rect[2] - m_rect[0] + 1), h = uint32_t(m_rect[3] - m_rect[1] + 1);
    Impl &impl = *m_impl;
    // M1 step 2: the frame buffer's high-resolution picture, from (0, 0): its width, and the rows drawn so far
    const float kxSetting = nativeScale(m_scaleX), kySetting = nativeScale(m_scaleY);
    const uint32_t pw = t.fbw * 64u;
    uint32_t ph = std::min<uint32_t>((uint32_t(m_rect[3]) + 16u) & ~15u, 2048u);
    Impl::Surface *found = nullptr;
    for (Impl::Surface &c : impl.surfaces)
        if (c.fbp == t.fbp && c.fbw == t.fbw && c.fpsm == t.fpsm) found = &c;
    // Issue 109: a picture keeps the rows it had, except when its Z buffer moves to another address: it is made anew
    // then (below), and its height is the rows drawn now. (DW5's menus draw 448 rows, its battle 224 with Z directly
    // after them: a picture that kept 448 rows lay over the battle's textures, and each draw using them asked for a
    // write-back.) That one pass still tells paraLLEl-GS about the old rows, which the old picture is written back to.
    uint32_t passPh = ph;
    if (found)
    {
        const bool zMoved = t.zbp != ~0u && found->zbp != ~0u && (t.zbp != found->zbp || t.zpsm != found->zpsm);
        passPh = std::max(ph, found->ph);
        if (!zMoved) ph = passPh;
    }
    if (!found)
    {
        impl.surfaces.emplace_back();
        found = &impl.surfaces.back();
        found->fbp = t.fbp; found->fbw = t.fbw; found->fpsm = t.fpsm;
    }
    Impl::Surface &s = *found;
    gs.native_draw(t.fbp, t.fbw, t.fpsm, t.zbp, t.zpsm, 0, 0, pw - 1u, passPh - 1u,
                   [&](const ParallelGS::GSInterface::NativePass &pass) {
        CommandBuffer &cmd = *pass.cmd;
        const uint32_t samples = 1u << (pass.sampling_rate_x_log2 + pass.sampling_rate_y_log2);
        // M1: the draws go once into the frame buffer's high-resolution picture (k x k pixels per PS2 pixel), kept
        // between groups. A picture of another size or scale, or with another Z buffer, is written back first. It is
        // never coarser than paraLLEl-GS's sample grid, whose samples it is written back to.
        m_grid = std::max(m_grid, 1u << pass.sampling_rate_y_log2);   // (paraLLEl-GS's grid varies per pass: its largest)
        const float kx = std::max(kxSetting, float(m_grid)), ky = std::max(kySetting, float(m_grid));
        const uint32_t W = uint32_t(std::ceil(float(pw) * kx)), H = uint32_t(std::ceil(float(ph) * ky));
        if (W > kMaxSide || H > kMaxSide) return;
        const uint32_t zbp = t.zbp != ~0u ? t.zbp : s.zbp, zpsm = t.zbp != ~0u ? t.zpsm : s.zpsm;
        if (s.color && (s.W != W || s.H != H || s.kx != kx || s.ky != ky || s.zbp != zbp || s.zpsm != zpsm))
        {
            if (s.dirty) impl.storeSurface(cmd, pass, s, native::Counters::WbResize);
            s.valid = false;
        }
        if (!s.color || s.W != W || s.H != H)
        {
            s.W = W; s.H = H;
            impl.createImages(s);
            s.valid = false;
        }
        s.pw = pw; s.ph = ph; s.kx = kx; s.ky = ky; s.zbp = zbp; s.zpsm = zpsm;
        const auto fullBarrier = [&] { Impl::barrierAll(cmd); };

        // paraLLEl-GS leaves its own pipeline state (subgroup size control, specialization constants) set
        const auto computeState = [&](Program *program) {
            cmd.set_program(program);
            cmd.enable_subgroup_size_control(false);
            cmd.set_subgroup_size_log2(false, 0, 0);
            pictureConstants(cmd);   // issue 148 (the shadow pass reads and writes the picture)
        };
        finishCascades();   // issue 109 step 6: the helper's cascades (waits only if it has not finished)
        ShadowBlock block{};
        std::memcpy(block.rows, m_shadow.rows, sizeof(block.rows));
        block.params[0] = 0.6f;                         // the ground keeps 60 % of its light in a shadow
        // depth biases (fractions of the casters' depth range): the phase 2 values, at most 2 and 6 view-space
        // units once buildings make the range large (phase 3)
        block.params[1] = std::min(0.004f, 2.0f / m_shadow.range);
        block.params[2] = 1.0f / float(kShadowSize);
        block.params[3] = std::min(0.015f, 6.0f / m_shadow.range);
        cascadeBlock(block.cascades);   // issue 106
        const bool cascades = m_shadow.valid && m_shadow.cascades > 0;
        // (asked when bound: the ground group draws the atlas first, and may make it)
        const auto cascadeMaps = [&]() -> const ImageHandle & { return cascades && impl.cascadeAtlas ? impl.cascadeAtlas : impl.cascadeBlank; };
        const auto bindShadow = [&] {
            cmd.set_texture(0, 1, (m_shadow.valid && !cascades ? impl.shadowMap : impl.blank)->get_view(), StockSampler::NearestClamp);
            std::memcpy(cmd.allocate_constant_data(0, 2, sizeof(block)), &block, sizeof(block));
            cmd.set_texture(0, 6, cascadeMaps()->get_view(), *impl.cascadeCompare);
        };
        // DW5XL-DEBUG issue 103 (perf): GPU time per pass (PS2X_STATS / PS2X_GPU_TIMES): start, after the load (with
        // the texture cache's decodes),
        // around the shadow map, before and after the draws
        GpuMarks marks{};
        if (gpuTimes()) marks.t[0] = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        // issue 103 step 3: the group's textures not yet in the cache (or changed), decoded from VRAM as it is now
        impl.decodeTextures(cmd, pass);
        // 1. the picture holds VRAM's content: loaded only when it does not (first use, an upload into it, ...)
        if (!s.valid) impl.loadSurface(cmd, pass, s);
        if (gpuTimes()) marks.t[1] = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        // issue 114: the sky where the game's sky quad was, before the group's draws
        if (m_skyDraw.pending && t.fbp == m_skyDraw.fbp && t.fbw == m_skyDraw.fbw && t.fpsm == m_skyDraw.fpsm)
            runSky(&cmd, &s);

        // A1: the ground's shadows over the picture as it is so far this frame (the ground, walls), at its own resolution
        ApplyPush ap{};
        ap.size[0] = s.W; ap.size[1] = s.H;
        ap.kx = s.kx; ap.ky = s.ky;
        ap.ofx = m_shadow.ofx;
        ap.ofy = s.ky > 1.0f ? std::floor(m_shadow.ofy) : m_shadow.ofy;   // as the draws placed it
        ap.fx = m_shadow.camera[0]; ap.fy = m_shadow.camera[1]; ap.cx = m_shadow.camera[2]; ap.cy = m_shadow.camera[3];
        ap.za = m_shadow.camera[4]; ap.zb = m_shadow.camera[5];
        pictureDepthCamera(ap.za, ap.zb, impl.depthCam[1] > 0.0f);
        // (occlusion and bounce light: runEffects, issue 105 A2)
        const uint32_t gx = (s.W + 7u) / 8u, gy = (s.H + 7u) / 8u;
        const auto effect = [&](Program *program) {
            computeState(program);
            cmd.set_storage_texture(0, 0, s.color->get_view());
            cmd.set_texture(0, 1, s.depth->get_view(), StockSampler::NearestClamp);
            std::memcpy(cmd.allocate_constant_data(0, 2, sizeof(block)), &block, sizeof(block));
            cmd.set_texture(0, 3, (m_shadow.valid && !cascades ? impl.shadowMap : impl.blank)->get_view(), StockSampler::NearestClamp);
            cmd.set_storage_buffer(0, 4, *impl.scratch);
            cmd.set_storage_buffer(0, 5, *impl.viewStats);
            cmd.set_texture(0, 6, cascadeMaps()->get_view(), *impl.cascadeCompare);
            cmd.push_constants(&ap, 0, sizeof(ap));
            cmd.dispatch(gx, gy, 1u);
            fullBarrier();
        };
        if (ground) impl.ensureScratch(VkDeviceSize(s.W) * s.H * 4u);
        // issue 111: the HUD's group: the bloom's glow taken (before occlusion and bounce light change the picture)
        if (m_sceneDoneFbp == t.fbp && native::Scene::bloom()) m_bloom->blur(cmd, t.fbp, s.color);
        // issue 105 (A2): the HUD's group: occlusion and bounce light over the finished 3D scene first
        if (m_fx.atGroupStart && t.fbp == m_fx.fbp && t.fbw == m_fx.fbw && t.fpsm == m_fx.fpsm)
            runEffects(&pass, &s, gpuTimes() ? &marks : nullptr);
        // issue 148 (LIGHTING HDR): the finished 3D scene tonemapped (AgX) before the HUD draws over it
        if (m_sceneDoneFbp == t.fbp && native::Scene::hdrLighting())
        {
            impl.tonemap(cmd, s);
            ++native::counters().hdrTonemaps;
        }
        if (ground && cascades)
        {
            // issue 106: the cascades' maps, then the ground against them
            if (gpuTimes()) marks.t[2] = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
            drawCascadeMaps(cmd, &pass);
            if (gpuTimes()) marks.t[3] = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
            if (gpuTimes()) marks.t[6] = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
            effect(impl.shadowApply);
            if (gpuTimes()) marks.t[7] = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
            ++m_stats.shadowFrames;
        }
        else if (ground && m_shadow.valid)
        {
            // 0a. the shadow map: last frame's casters near the characters seen from the light
            const VkDeviceSize bytes = m_shadowDraw.size() * sizeof(float);
            BufferCreateInfo binfo{};
            binfo.size = bytes;
            binfo.domain = BufferDomain::Host;
            binfo.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
            BufferHandle casters = impl.device.create_buffer(binfo, m_shadowDraw.data());
            BufferHandle texels, states;   // issue 110 step 1
            shadowCasterBuffers(impl.device, m_shadowDrawTexels, m_shadowCasterStates, texels, states);
            RenderPassInfo srp;
            srp.num_color_attachments = 0;
            srp.depth_stencil = &impl.shadowMap->get_view();
            srp.op_flags = RENDER_PASS_OP_CLEAR_DEPTH_STENCIL_BIT | RENDER_PASS_OP_STORE_DEPTH_STENCIL_BIT;
            srp.clear_depth_stencil = {1.0f, 0};
            srp.render_area = {{0, 0}, {kShadowSize, kShadowSize}};
            if (gpuTimes()) marks.t[2] = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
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
            cmd.set_vertex_binding(1, *texels, 0, 8);
            cmd.set_vertex_attrib(1, 1, VK_FORMAT_R32G32_SFLOAT, 0);
            cmd.set_storage_buffer(0, 0, *pass.vram);
            cmd.set_storage_buffer(0, 1, *states);
            cmd.push_constants(m_shadow.rows, 0, sizeof(m_shadow.rows));
            const uint32_t vramWords = uint32_t(pass.vram_size / 4u);
            cmd.push_constants(&vramWords, 48, 4);
            cmd.draw(uint32_t(m_shadowDraw.size() / 4u));
            cmd.end_render_pass();
            fullBarrier();
            if (gpuTimes()) marks.t[3] = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
            // 0b. the ground: every pixel drawn so far, through its depth, against the shadow map
            if (gpuTimes()) marks.t[6] = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
            effect(impl.shadowApply);
            if (gpuTimes()) marks.t[7] = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
            ++m_stats.shadowFrames;
            {
                auto &n = native::counters();
                const uint64_t tris = m_shadowDraw.size() / 12u;
                ++n.shadowMaps;
                if (tris < n.shadowCastersMin.load()) n.shadowCastersMin = tris;
                if (tris > n.shadowCastersMax.load()) n.shadowCastersMax = tris;
            }
        }

        // Issue 101 M3 step 2 (TAA): the frame's 3D is drawn; blended with its history before the HUD's draws. A group
        // that reads its own picture (DW5's mid-frame Z reset reads the scene) keeps the depth before it for the resolve.
        if (m_taaResolveFbp == t.fbp)
        {
            NativeTaa::Camera cam;
            cam.valid = m_taaResolveCameraValid;
            cam.fx = m_taaResolveCamera[0]; cam.fy = m_taaResolveCamera[1]; cam.cx = m_taaResolveCamera[2];
            cam.cy = m_taaResolveCamera[3]; cam.za = m_taaResolveCamera[4]; cam.zb = m_taaResolveCamera[5];
            pictureDepthCamera(cam.za, cam.zb, impl.depthCam[1] > 0.0f);
            cam.ofx = m_taaResolveCamera[6]; cam.ofy = m_taaResolveCamera[7];
            m_taa->resolve(cmd, t.fbp, s.color, s.copy, s.depth, s.kx, s.ky, cam, m_taaMotionKnown ? m_taaMotion : nullptr);
        }
        else if (m_copyTarget && m_taa->active(t.fbp) && native::Scene::antiAliasing() == 2)
            m_taa->saveDepth(cmd, t.fbp, s.depth);
        float jitterX = 0.0f, jitterY = 0.0f;   // (read after the resolve: this group's 3D belongs to the next frame)
        if (m_taa->active(t.fbp)) NativeTaa::jitter(m_taa->phase(t.fbp), jitterX, jitterY);

        // issue 103: a buffer filled only by copies of another picture keeps that picture, as it is now
        if (auto it = m_copies.find(t.fbp); it != m_copies.end())
        {
            CopyState &cs = it->second;
            const Impl::Surface *src = nullptr;
            if (cs.source != ~0u && !cs.broken && showCopySource())
                for (const Impl::Surface &sf : impl.surfaces)
                    if (sf.color && sf.valid && sf.fbp == cs.source && sf.fpsm == kCT32) src = &sf;
            if (src && cs.pending && cs.span[0] <= 1.0 && cs.span[1] <= 1.0)
            {
                if (!s.shown || s.shown->get_width() != src->W || s.shown->get_height() != src->H)
                {
                    ImageCreateInfo info = ImageCreateInfo::immutable_2d_image(src->W, src->H, pictureFormat());   // issue 148
                    info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
                    info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
                    info.layout = ImageLayout::General;
                    info.misc = 0;
                    s.shown = cmd.get_device().create_image(info);
                }
                fullBarrier();
                cmd.copy_image(*s.shown, *src->color);
                fullBarrier();
                s.shownValid = true;
                s.shownKx = src->kx; s.shownKy = src->ky;
                s.shownSpanU = cs.span[2] - cs.span[0]; s.shownSpanV = cs.span[3] - cs.span[1];   // texel centres: the texels covered
                ++native::counters().shownCopies;
            }
            else if (cs.broken || !src || cs.span[0] > 1.0 || cs.span[1] > 1.0)
                s.shownValid = false;
            cs.pending = false;
        }

        // issue 111: the glow added (after TAA, before SMAA: SMAA sees the final edges; the HUD is drawn over it)
        if (m_sceneDoneFbp == t.fbp && native::Scene::bloom())
            m_bloom->add(cmd, t.fbp, s.color, NativeBloom::strength(native::Scene::bloom()));
        // issue 111: this group starts with the frame's first additive draw: the picture before it
        if (m_bloomCaptureFbp == t.fbp && native::Scene::bloom()) m_bloom->capture(cmd, t.fbp, s.color);
        // Issue 101 M3, the scene-done hook: passes over the finished 3D scene, before this group's draws (the HUD)
        if (m_sceneDoneFbp == t.fbp && native::Scene::antiAliasing() == 1)
        {
            if (gpuTimes()) marks.t[8] = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
            impl.smaa(cmd, s);
            if (gpuTimes()) marks.t[9] = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
            ++native::counters().aaPasses;
        }
        // issue 103 step 4 (PS2X_UI_LAYER): a buffer holding a copy of a layered picture gets the composite now (its source
        // may be drawn into before the window shows it); a group of layer draws starts or continues the layer
        const bool uiPass = m_ui && uiLayerMode() && m_uiGroup;
        if (m_ui && uiLayerMode()) m_ui->composeCopy(cmd, t.fbp);
        if (uiPass) m_ui->beginGroup(cmd, t.fbp, *s.color, *s.depth, s.kx, s.ky, m_uiStart);

        if (m_copyTarget)   // draws that read the picture they draw into read it as the group started
        {
            cmd.copy_image(*s.copy, *s.color);
            fullBarrier();
            ++native::counters().pictureCopies;
        }

        // Issue 136 M2: the stage objects' vertices and triangles, made by the GPU before the draws read them
        BufferHandle objectVertices, objectIndices;
        const bool objectJobs = !m_objects.jobs.empty() && m_objects.objects;
        if ((objectJobs || !m_groundJobs.empty()) && m_objects.vertices && m_objects.indices)
        {
            static const native::StageObjects noObjects;
            const native::StageObjects &so = objectJobs ? *m_objects.objects : noObjects;
            if (objectJobs && (impl.objectsId != so.id || !impl.objectsVertices))
            {
                BufferCreateInfo mi{};
                mi.domain = BufferDomain::Device;
                mi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
                mi.size = std::max<VkDeviceSize>(so.vertices.size() * sizeof(float), 16u);
                impl.objectsVertices = impl.device.create_buffer(mi, so.vertices.data());
                mi.size = std::max<VkDeviceSize>(so.indices.size() * sizeof(uint32_t), 16u);
                impl.objectsIndices = impl.device.create_buffer(mi, so.indices.data());
                impl.objectsId = so.id;
                ++native::counters().objectUploads;
            }
            BufferCreateInfo ji{};
            ji.domain = BufferDomain::Host;
            ji.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            ji.size = std::max<size_t>(m_objects.jobs.size(), 1u) * sizeof(native::ObjectJob);
            BufferHandle jobs = objectJobs ? impl.device.create_buffer(ji, m_objects.jobs.data()) : BufferHandle{};
            BufferCreateInfo oi{};
            oi.domain = BufferDomain::Device;
            oi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
            // (issue 138: kept and used again while they are large enough: a new 20 MB buffer a frame showed as slow frames)
            oi.size = VkDeviceSize(m_objects.vertices) * sizeof(Vertex);
            if (!impl.outVertices || impl.outVerticesSize < oi.size)
            {
                oi.size += oi.size / 2u;
                impl.outVertices = impl.device.create_buffer(oi);
                impl.outVerticesSize = oi.size;
            }
            objectVertices = impl.outVertices;
            oi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
            oi.size = VkDeviceSize(m_objects.indices) * 4u;
            if (!impl.outIndices || impl.outIndicesSize < oi.size)
            {
                oi.size += oi.size / 2u;
                impl.outIndices = impl.device.create_buffer(oi);
                impl.outIndicesSize = oi.size;
            }
            objectIndices = impl.outIndices;
            // the draws of the flush before read them: written only after those
            cmd.barrier(VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT, VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            if (!m_groundJobs.empty())   // issue 138: the fine near ground's cells
            {
                for (const GroundSegment &seg : m_groundSegments)
                for (size_t at = seg.first; at < size_t(seg.first) + seg.count; at += 65535u)
                {
                    cmd.set_program(seg.height ? impl.groundRelief : impl.groundJobs);
                    cmd.enable_subgroup_size_control(false);
                    cmd.set_subgroup_size_log2(false, 0, 0);
                    cmd.set_specialization_constant_mask(0);
                    cmd.set_storage_buffer(0, 1, *objectVertices);
                    cmd.set_storage_buffer(0, 2, *objectIndices);
                    if (seg.height) cmd.set_texture(0, 3, seg.height->get_view(), StockSampler::TrilinearWrap);
                    const uint32_t n = uint32_t(std::min<size_t>(size_t(seg.first) + seg.count - at, 65535u));
                    BufferCreateInfo gi{};
                    gi.domain = BufferDomain::Host;
                    gi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
                    gi.size = n * sizeof(native::GroundJob);
                    BufferHandle gj = impl.device.create_buffer(gi, m_groundJobs.data() + at);
                    cmd.set_storage_buffer(0, 0, *gj);
                    cmd.dispatch(n, 1u, 1u);
                }
            }
            if (objectJobs)
            {
            cmd.set_program(impl.objects);
            cmd.enable_subgroup_size_control(false);
            cmd.set_subgroup_size_log2(false, 0, 0);
            cmd.set_specialization_constant_mask(0);
            cmd.set_storage_buffer(0, 0, *impl.objectsVertices);
            cmd.set_storage_buffer(0, 1, *impl.objectsIndices);
            cmd.set_storage_buffer(0, 2, *jobs);
            cmd.set_storage_buffer(0, 3, *objectVertices);
            cmd.set_storage_buffer(0, 4, *objectIndices);
            for (size_t at = 0; at < m_objects.jobs.size(); at += 65535u)   // (the dispatch's group limit; jobs read by group id)
            {
                const uint32_t n = uint32_t(std::min<size_t>(m_objects.jobs.size() - at, 65535u));
                if (at)
                {
                    ji.size = n * sizeof(native::ObjectJob);
                    jobs = impl.device.create_buffer(ji, m_objects.jobs.data() + at);
                    cmd.set_storage_buffer(0, 2, *jobs);
                }
                cmd.dispatch(n, 1u, 1u);
            }
            }
            cmd.barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT, VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT);
            native::Counters &oc = native::counters();
            oc.objectJobs += m_objects.jobs.size();
            oc.objectVertices += m_objects.vertices;
            oc.objectTriangles += m_objects.indices / 3u;
        }
        if (gpuTimes()) marks.t[4] = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        // 2. the draws, once, at the high resolution
        RenderPassInfo rp;
        rp.num_color_attachments = 1;
        rp.color_attachments[0] = &s.color->get_view();
        rp.depth_stencil = &s.depth->get_view();
        rp.load_attachments = 1u;
        rp.store_attachments = 1u;
        rp.op_flags = RENDER_PASS_OP_LOAD_DEPTH_STENCIL_BIT | RENDER_PASS_OP_STORE_DEPTH_STENCIL_BIT;
        rp.render_area = {{0, 0}, {s.W, s.H}};
        // issue 116: shine-mapped draws record their pixels when the reflections are traced
        // (issue 145: then the lit pixels' sun shares, two in 16 bytes)
        impl.ensureReflect(VkDeviceSize(s.W) * s.H * 16u + (VkDeviceSize(s.W) * s.H + 1u) / 2u * 16u);
        const bool hdrLit = native::Scene::hdrLighting();   // issue 148: also records the sun shares
        const float sunGain = hdrLit ? 1.0f : native::Scene::sunlightGain();
        const uint32_t sunBits = (sunGain > 1.0f || hdrLit) && impl.rtCapable && native::Scene::rayTraced(native::Scene::RtShadows)
                                     ? 0x80000000u | (uint32_t(m_frameSeq) & 0x7FFFFFu) : 0u;
        // (issue 118: also for SPECULAR PBR, whose effect lights take their highlights from the records)
        const uint32_t reflectBits = native::Scene::specular() && ((impl.rtCapable && native::Scene::rayTraced(native::Scene::RtReflections)) ||
                                                                   native::Scene::specularPbr())
                                         ? 0x80000000u | (uint32_t(m_frameSeq) & 0xFFFFFFu) : 0u;
        const uint32_t idViewBit = shineIdView() ? 0x40000000u : 0u;   // DW5XL-DEBUG issue 118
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
        // the draws' GS states, and VRAM for their texels
        const auto b0 = waittimes::fastNow();   // DW5XL-DEBUG issue 135 step 9
        BufferCreateInfo sinfo{};
        sinfo.size = m_states.size() * sizeof(State);
        sinfo.domain = BufferDomain::Host;
        sinfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        BufferHandle states = impl.device.create_buffer(sinfo, m_states.data());
        // issue 131: floor materials are read with 16 anisotropic taps (flat ground seen at a low angle); without
        // them the shine maps keep their plain trilinear sampler
        const uint32_t shineTaps = m_grounds.empty() ? 1u : 16u;
        if (m_grounds.empty()) m_grounds.emplace_back();   // issue 131 (the binding wants a buffer)
        sinfo.size = m_grounds.size() * sizeof(GroundInfo);
        BufferHandle grounds = impl.device.create_buffer(sinfo, m_grounds.data());
        {
            native::Counters &fc = native::counters();
            fc.flushNs[1].fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(waittimes::fastNow() - b0).count()), std::memory_order_relaxed);
            fc.flushCount.fetch_add(1, std::memory_order_relaxed);
            fc.flushBuffers.fetch_add(2, std::memory_order_relaxed);
            fc.flushBytes[2].fetch_add(m_states.size() * sizeof(State) + m_grounds.size() * sizeof(GroundInfo), std::memory_order_relaxed);
        }
        // Issue 135 step 9: the queue's vertices and indices, once, into the long-lived buffers
        Impl::FlushPlace vplace, iplace;
        if (flushBuffers() && !impl.flushChunksBroken && !m_vertices.empty())
        {
            const auto c0 = waittimes::fastNow();
            vplace = impl.flushPlace(m_vertices.data(), VkDeviceSize(m_vertices.size()) * sizeof(Vertex));
            if (vplace.buffer && !m_indices.empty())
            {
                iplace = impl.flushPlace(m_indices.data(), VkDeviceSize(m_indices.size()) * 4u);
                if (!iplace.buffer) vplace = {};
            }
            if (vplace.buffer)
            {
                native::Counters &fc = native::counters();
                fc.flushNs[0].fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(waittimes::fastNow() - c0).count()), std::memory_order_relaxed);
                fc.flushBytes[0].fetch_add(m_vertices.size() * sizeof(Vertex), std::memory_order_relaxed);
                fc.flushBytes[1].fetch_add(m_indices.size() * 4u, std::memory_order_relaxed);
            }
        }
        // every HD replacement of the group in one array (an unused blank when there is none)
        impl.bindless.begin();
        for (const ImageHandle &image : impl.hdImages) impl.bindless.push(image->get_view());
        if (impl.hdImages.empty()) impl.bindless.push(impl.blank->get_view());
        const BindlessDescriptorSet hdSet = impl.bindless.commit(impl.device);
        for (const Draw &d : m_draws)
        {
            // (the picture starts at PS2 pixel 0, 0)
            const int32_t sx0 = std::max(d.scissor[0], m_rect[0]), sy0 = std::max(d.scissor[1], m_rect[1]);
            const int32_t sx1 = std::min(d.scissor[2], m_rect[2]), sy1 = std::min(d.scissor[3], m_rect[3]);
            if (sx0 > sx1 || sy0 > sy1) continue;
            const VkDeviceSize bytes = VkDeviceSize(d.count) * sizeof(Vertex);
            if (d.objects)   // issue 136 M2
            {
                if (!objectVertices) continue;
                cmd.set_vertex_binding(0, *objectVertices, VkDeviceSize(d.first) * sizeof(Vertex), sizeof(Vertex));
                cmd.set_index_buffer(*objectIndices, VkDeviceSize(d.ifirst) * 4u, VK_INDEX_TYPE_UINT32);
            }
            else if (vplace.buffer)
            {
                cmd.set_vertex_binding(0, *vplace.buffer, vplace.offset + VkDeviceSize(d.first) * sizeof(Vertex), sizeof(Vertex));
                if (d.icount) cmd.set_index_buffer(*iplace.buffer, iplace.offset + VkDeviceSize(d.ifirst) * 4u, VK_INDEX_TYPE_UINT32);
            }
            else
            {
                const auto c0 = waittimes::fastNow();   // DW5XL-DEBUG issue 135 step 9
                std::memcpy(cmd.allocate_vertex_data(0, bytes, sizeof(Vertex)), m_vertices.data() + d.first, bytes);
                if (d.icount)   // issue 135
                    std::memcpy(cmd.allocate_index_data(VkDeviceSize(d.icount) * 4u, VK_INDEX_TYPE_UINT32), m_indices.data() + d.ifirst, size_t(d.icount) * 4u);
                native::Counters &fc = native::counters();
                fc.flushNs[0].fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(waittimes::fastNow() - c0).count()), std::memory_order_relaxed);
                fc.flushRuns[bytes > 4096u ? 1 : 0].fetch_add(1, std::memory_order_relaxed);
                fc.flushBytes[0].fetch_add(bytes, std::memory_order_relaxed);
                if (d.icount)
                {
                    fc.flushRuns[d.icount * 4u > 4096u ? 3 : 2].fetch_add(1, std::memory_order_relaxed);
                    fc.flushBytes[1].fetch_add(uint64_t(d.icount) * 4u, std::memory_order_relaxed);
                }
            }
            bindShadow();
            if (d.texture && d.anisotropy)
                cmd.set_sampler(0, 0, impl.filteredSampler(d.anisotropy));
            else
                cmd.set_sampler(0, 0, d.linear ? StockSampler::LinearWrap : StockSampler::NearestWrap);
            cmd.set_sampler(0, 5, impl.filteredSampler(shineTaps));   // shine maps: trilinear, no anisotropic taps
            cmd.set_bindless(1, hdSet);
            cmd.set_storage_buffer(0, 3, *pass.vram);
            cmd.set_storage_buffer(0, 4, *states);
            cmd.set_storage_buffer(0, 7, *impl.reflect);
            cmd.set_storage_buffer(0, 8, *grounds);
            ++m_stats.runs;
            const bool depth = t.zbp != ~0u;
            // The run's passes: colour (blended or not), then alpha where blending keeps it out of the first pass.
            // fail: the pixels that fail the alpha test (they still write what AFAIL keeps). Issue 132: the state
            // set as the pipeline warm-up sets it (setDrawPassState).
            const PipeKey key = d.pipeKey(t.fpsm == kCT32);
            {
                // A high-resolution pixel X covers PS2 x in [X/k, (X+1)/k): its centre is the point X/k + 0.5/k,
                // which for k = the sample grid is exactly a paraLLEl-GS sample's point.
                DrawPush push{};
                push.offset[0] = 0.5f / kx;
                push.offset[1] = 0.5f / ky;
                if (d.jitter)   // issue 101 M3 step 2: TAA's sub-pixel shift (picture pixels)
                {
                    push.offset[0] += jitterX / kx;
                    push.offset[1] += jitterY / ky;
                }
                push.scale[0] = 2.0f / float(pw);
                push.scale[1] = 2.0f / float(ph);
                push.vramWords = pass.vram_size / 4u;
                push.reflect = reflectBits | idViewBit;
                push.reflectWidth = s.W;
                push.sunGain = sunGain;   // issue 145
                push.sun = sunBits;
                push.sunBase = s.W * s.H;
                push.picFlags = native::Scene::linearPictures() ? 1u : 0u;   // issue 148
                hdrScales(push);
                cmd.set_viewport({0.0f, 0.0f, float(W), float(H), 0.0f, 1.0f});
                const int32_t X0 = int32_t(std::ceil(float(sx0) * kx)), Y0 = int32_t(std::ceil(float(sy0) * ky));
                const int32_t X1 = std::min(int32_t(W), int32_t(std::ceil(float(sx1 + 1) * kx)));
                const int32_t Y1 = std::min(int32_t(H), int32_t(std::ceil(float(sy1 + 1) * ky)));
                if (X0 >= X1 || Y0 >= Y1) continue;
                cmd.set_scissor({{X0, Y0}, {uint32_t(X1 - X0), uint32_t(Y1 - Y0)}});
                // What passes the alpha test first (it writes Z), then what fails it (forEachDrawPass)
                forEachDrawPass(key, [&](bool fail, bool writeRgb, bool writeAlpha, bool writeZ, bool second) {
                    push.pass = ((d.blend.blend && !second) ? 1u : 0u) | (fail ? 2u : 0u);
                    cmd.push_constants(&push, 0, sizeof(push));
                    if (!setDrawPassState(cmd, key, depth, writeRgb, writeAlpha, writeZ, second)) return;
                    if (Impl::pipeTraceMissing())   // DW5XL-DEBUG issue 132: a pipeline the warm-up did not build
                    {
                        DeferredPipelineCompile compile;
                        cmd.extract_pipeline_state(compile);
                        if (compile.program->get_pipeline(compile.hash).pipeline == VK_NULL_HANDLE)
                            std::fprintf(stderr, "[pipegate] missing at draw: key %016llx depth %d fail %d rgb %d a %d z %d second %d hash %016llx\n",
                                         (unsigned long long)key.pack(), int(depth), int(fail), int(writeRgb), int(writeAlpha), int(writeZ),
                                         int(second), (unsigned long long)compile.hash);
                    }
                    if (d.icount) cmd.draw_indexed(d.icount);
                    else cmd.draw(d.count);
                    ++m_stats.drawCalls;
                });
            }
        }
        cmd.end_render_pass();
        fullBarrier();
        if (uiPass)
        {
            // Issue 103 step 4: the same draws into the 2D layer (the colour they add, and how much of the 3D picture
            // still shows through: gs_ui_layer.h), against the layer's copy of Z as the group started, so each passes
            // and fails the Z test as above; alpha is not kept there (the window shows colour only)
            RenderPassInfo lp;
            lp.num_color_attachments = 1;
            lp.color_attachments[0] = &m_ui->layerImage(t.fbp).get_view();
            lp.depth_stencil = &m_ui->depthImage(t.fbp).get_view();
            lp.load_attachments = 1u;
            lp.store_attachments = 1u;
            lp.op_flags = RENDER_PASS_OP_LOAD_DEPTH_STENCIL_BIT | RENDER_PASS_OP_STORE_DEPTH_STENCIL_BIT;
            lp.render_area = {{0, 0}, {s.W, s.H}};
            cmd.begin_render_pass(lp);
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
            const bool depth = t.zbp != ~0u;
            for (const Draw &d : m_draws)
            {
                const int32_t sx0 = std::max(d.scissor[0], m_rect[0]), sy0 = std::max(d.scissor[1], m_rect[1]);
                const int32_t sx1 = std::min(d.scissor[2], m_rect[2]), sy1 = std::min(d.scissor[3], m_rect[3]);
                const int32_t X0 = int32_t(std::ceil(float(sx0) * kx)), Y0 = int32_t(std::ceil(float(sy0) * ky));
                const int32_t X1 = std::min(int32_t(W), int32_t(std::ceil(float(sx1 + 1) * kx)));
                const int32_t Y1 = std::min(int32_t(H), int32_t(std::ceil(float(sy1 + 1) * ky)));
                if (sx0 > sx1 || sy0 > sy1 || X0 >= X1 || Y0 >= Y1) continue;
                const VkDeviceSize bytes = VkDeviceSize(d.count) * sizeof(Vertex);
                if (d.objects)   // issue 136 M2
                {
                    if (!objectVertices) continue;
                    cmd.set_vertex_binding(0, *objectVertices, VkDeviceSize(d.first) * sizeof(Vertex), sizeof(Vertex));
                    cmd.set_index_buffer(*objectIndices, VkDeviceSize(d.ifirst) * 4u, VK_INDEX_TYPE_UINT32);
                }
                else if (vplace.buffer)   // issue 135 step 9
                {
                    cmd.set_vertex_binding(0, *vplace.buffer, vplace.offset + VkDeviceSize(d.first) * sizeof(Vertex), sizeof(Vertex));
                    if (d.icount) cmd.set_index_buffer(*iplace.buffer, iplace.offset + VkDeviceSize(d.ifirst) * 4u, VK_INDEX_TYPE_UINT32);
                }
                else
                {
                std::memcpy(cmd.allocate_vertex_data(0, bytes, sizeof(Vertex)), m_vertices.data() + d.first, bytes);
                if (d.icount)   // issue 135
                    std::memcpy(cmd.allocate_index_data(VkDeviceSize(d.icount) * 4u, VK_INDEX_TYPE_UINT32), m_indices.data() + d.ifirst, size_t(d.icount) * 4u);
                }
                bindShadow();
                if (d.texture && d.anisotropy)
                    cmd.set_sampler(0, 0, impl.filteredSampler(d.anisotropy));
                else
                    cmd.set_sampler(0, 0, d.linear ? StockSampler::LinearWrap : StockSampler::NearestWrap);
                cmd.set_sampler(0, 5, impl.filteredSampler(shineTaps));
                cmd.set_bindless(1, hdSet);
                cmd.set_storage_buffer(0, 3, *pass.vram);
                cmd.set_storage_buffer(0, 4, *states);
                cmd.set_storage_buffer(0, 7, *impl.reflect);
                cmd.set_storage_buffer(0, 8, *grounds);
                DrawPush push{};
                push.offset[0] = 0.5f / kx;
                push.offset[1] = 0.5f / ky;
                push.scale[0] = 2.0f / float(pw);
                push.scale[1] = 2.0f / float(ph);
                push.vramWords = pass.vram_size / 4u;
                push.picFlags = native::Scene::linearPictures() ? 1u : 0u;   // issue 148 (the layer in linear light too)
                hdrScales(push);
                cmd.set_viewport({0.0f, 0.0f, float(W), float(H), 0.0f, 1.0f});
                cmd.set_scissor({{X0, Y0}, {uint32_t(X1 - X0), uint32_t(Y1 - Y0)}});
                const UiLayerBlend lb = uiLayerBlend(d.blend.blend, d.blend.src, d.blend.dst, d.blend.op);
                // the colour pass of each part (as above, without the alpha pass): what passes the alpha test, then
                // what fails it
                const auto part = [&](bool fail, bool writeRgb, bool writeZ) {
                    const bool colour = writeRgb && d.blend.writeColor;
                    if (!colour && !writeZ) return;
                    push.pass = (d.blend.blend ? 1u : 0u) | (fail ? 2u : 0u);
                    cmd.push_constants(&push, 0, sizeof(push));
                    cmd.set_depth_test(depth && (d.depthTest || writeZ), depth && writeZ);
                    cmd.set_depth_compare(d.depthCompare);
                    cmd.set_blend_enable(colour);
                    if (colour)
                    {
                        cmd.set_blend_factors(lb.srcColor, lb.srcAlpha, lb.dstColor, lb.dstAlpha);
                        cmd.set_blend_op(lb.op, lb.op);
                    }
                    cmd.set_color_write_mask(colour ? 0xFu : 0u);
                    if (d.icount) cmd.draw_indexed(d.icount);
                    else cmd.draw(d.count);
                    UiLayer::countDrawCall();
                };
                if (d.passPart) part(false, true, d.depthWrite);
                if (d.failMode == 1u) part(true, true, false);
                else if (d.failMode == 2u) part(true, false, d.depthWrite);
                else if (d.failMode == 3u) part(true, true, false);
            }
            cmd.end_render_pass();
            fullBarrier();
        }
        if (gpuTimes())
        {
            marks.t[5] = cmd.write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
            marks.period = cmd.get_device().get_gpu_properties().limits.timestampPeriod;
            m_gpuMarks.push_back(std::move(marks));
        }

        // 3. the picture is now newer than VRAM: it stays here until something else reads VRAM (writeBack)
        s.dirty = true;
    });
    native::counters().drawCalls += m_stats.drawCalls - callsBefore;
    m_taaResolveFbp = ~0u;
    updateDirtyPages();
    m_draws.clear();
    m_groundJobs.clear();     // issue 138
    m_groundSegments.clear();
    m_objects.jobs.clear();   // issue 136 M2 (the stage's models stay uploaded)
    m_objects.vertices = m_objects.indices = 0;
    m_objects.objects.reset();
    if (m_join) m_join->valid = false;   // issue 135 step 2: a new group: slots and states start again
    m_vertices.clear();   // issue 109 step 7 (keeps its size)
    m_indices.clear();
    m_states.clear();
    m_grounds.clear();
    m_splatValid = false;
    m_texPages.reset();
    m_writtenPages.reset();
    m_impl->hdImages.clear();
    m_impl->hdIndex.clear();
    m_impl->endGroup();   // issue 103 step 3
    m_copyTarget = false;
    m_sceneDoneFbp = ~0u;
    m_bloomCaptureFbp = ~0u;   // issue 111
    if (m_fx.alone) runEffectsAlone(gs);   // issue 105 (A2): after the queue, before the draw that asked
    writeBackAsked(gs);   // a draw waits for a picture to reach VRAM (the queue is empty now)
}

void NativeRenderer::writeBackAsked(ParallelGS::GSInterface &gs)
{
    if (m_writeBackPages.any())   // a texture under these pictures
    {
        const std::bitset<512> pages = m_writeBackPages;
        m_writeBackPages.reset();
        writeBackPages(gs, pages, native::Counters::WbTexture);
    }
    if (m_targetWriteBackPages.any())   // a draw into another buffer over these pictures (not its own picture)
    {
        const std::bitset<512> pages = m_targetWriteBackPages;
        m_targetWriteBackPages.reset();
        writeBackOverlapping(gs, pages, &m_targetKeep, native::Counters::WbTarget);
    }
}

Vulkan::ImageHandle NativeRenderer::displayPicture(uint32_t fbp, uint32_t fbw, uint32_t psm, uint32_t width,
                                                   uint32_t height, float &kx, float &ky)
{
    for (const Impl::Surface &s : m_impl->surfaces)
        if (s.color && s.valid && s.fbp == fbp && s.fbw == fbw && (s.fpsm & 0xFu) == (psm & 0xFu) && width <= s.pw &&
            height <= s.ph)
        {
            m_shownFbp = fbp;
            auto it = m_copies.find(fbp);
            if (it != m_copies.end()) it->second.displayed = true;   // the next draw into it starts a new round
            if (m_ui && uiLayerMode())   // issue 103 step 4: the 3D picture with the 2D layer over it
                if (Vulkan::ImageHandle composite = m_ui->shown(fbp, width, height, kx, ky)) return composite;
            // issue 103: shown as the picture it was copied from (the source texels the copies covered fill the
            // displayed area: the menus' 448 lines in 224 displayed rows)
            // Only copies that shrink the picture (the menus: 448 lines into 224): a 1:1 copy (the battle's present
            // copy) shows the same pixels anyway, and keeps the PS2's placement (its half-line offset)
            if (s.shownValid && s.shown && showCopySource() && s.shownSpanU >= 1.0 && s.shownSpanV >= 1.0 &&
                (s.shownSpanU > 1.5 * double(width) || s.shownSpanV > 1.5 * double(height)) &&
                s.shownSpanU * s.shownKx <= double(s.shown->get_width()) + 1.0 &&
                s.shownSpanV * s.shownKy <= double(s.shown->get_height()) + 1.0)
            {
                kx = float(double(s.shownKx) * s.shownSpanU / double(width));
                ky = float(double(s.shownKy) * s.shownSpanV / double(height));
                ++native::counters().shownFromSource;
                return s.shown;
            }
            kx = s.kx;
            ky = s.ky;
            return s.color;
        }
    m_shownFbp = ~0u;
    return {};
}

bool NativeRenderer::sceneDonePasses()
{
    return native::Scene::antiAliasing() == 1 ||   // issue 101 M3: SMAA (other passes over the finished scene: add here)
           native::Scene::bloom() != 0;             // issue 111: bloom
}

bool NativeRenderer::keepBlobShadows()
{
    static const bool keep = [] { const char *v = std::getenv("PS2X_KEEP_BLOB_SHADOWS"); return v && *v == '1'; }();
    return keep;
}

bool NativeRenderer::showCopySource()
{
    // DW5XL-DEBUG issue 103: PS2X_SHOW_COPY_SOURCE=0 shows the copied-into buffer as the PS2 does (A/B)
    static const bool on = [] { const char *v = std::getenv("PS2X_SHOW_COPY_SOURCE"); return !(v && v[0] == '0'); }();
    return on;
}

void NativeRenderer::noteCopy(uint32_t fbp, uint32_t source, const double span[4])
{
    CopyState &cs = m_copies[fbp];
    if (cs.displayed) cs = CopyState{};   // a new round of drawing into the buffer
    // anything but a copy of one picture drawn into the buffer breaks the round (the copies, often in strips,
    // must together start at the source's corner (0, 0): checked when the picture is taken)
    if (source == ~0u || (cs.source != ~0u && cs.source != source))
    {
        cs.broken = true;
        return;
    }
    if (cs.source == ~0u) { cs.span[0] = span[0]; cs.span[1] = span[1]; }
    cs.source = source;
    cs.span[0] = std::min(cs.span[0], span[0]);
    cs.span[1] = std::min(cs.span[1], span[1]);
    cs.span[2] = std::max(cs.span[2], span[2]);
    cs.span[3] = std::max(cs.span[3], span[3]);
    cs.pending = true;
}

void NativeRenderer::updateDirtyPages()
{
    m_dirtyPages.reset();
    for (Impl::Surface &s : m_impl->surfaces)
    {
        if (!s.dirty) continue;
        s.pages.reset();
        markPages(s.pages, s.fbp * 32u, s.fbw, s.fpsm, 0, 0, s.pw, s.ph);
        if (s.zbp != ~0u) markPages(s.pages, s.zbp * 32u, s.fbw, s.zpsm, 0, 0, s.pw, s.ph);
        m_dirtyPages |= s.pages;
    }
}

void NativeRenderer::writeBack(ParallelGS::GSInterface &gs, bool keepShown, uint32_t reason)
{
    flush(gs);   // queued draws first (they may make more pictures newer)
    Impl &impl = *m_impl;
    for (Impl::Surface &s : impl.surfaces)
    {
        if (!s.dirty || (keepShown && s.fbp == m_shownFbp)) continue;
        gs.native_draw(s.fbp, s.fbw, s.fpsm, s.zbp, s.zpsm, 0, 0, s.pw - 1u, s.ph - 1u,
                       [&](const ParallelGS::GSInterface::NativePass &pass) {
            if (effectsSurface(&s))   // issue 105 (A2): the scene is read: its occlusion and bounce light first
            {
                m_fx.reason = native::Counters::EffectsAtWriteBack;
                runEffects(&pass, &s, nullptr);
            }
            storeTimed(&pass, &s, reason);
        });
    }
    updateDirtyPages();
}

void NativeRenderer::writeBackPages(ParallelGS::GSInterface &gs, const std::bitset<512> &pages, uint32_t reason)
{
    writeBackOverlapping(gs, pages, nullptr, reason);
}

void NativeRenderer::writeBackOverlapping(ParallelGS::GSInterface &gs, const std::bitset<512> &pages, const Target *keep,
                                          uint32_t reason)
{
    flush(gs);
    Impl &impl = *m_impl;
    bool any = false;
    for (Impl::Surface &s : impl.surfaces)
    {
        if (!s.dirty || !(s.pages & pages).any()) continue;
        if (keep && s.fbp == keep->fbp && s.fbw == keep->fbw && s.fpsm == keep->fpsm) continue;
        gs.native_draw(s.fbp, s.fbw, s.fpsm, s.zbp, s.zpsm, 0, 0, s.pw - 1u, s.ph - 1u,
                       [&](const ParallelGS::GSInterface::NativePass &pass) {
            if (effectsSurface(&s))   // issue 105 (A2): the scene is read: its occlusion and bounce light first
            {
                m_fx.reason = native::Counters::EffectsAtWriteBack;
                runEffects(&pass, &s, nullptr);
            }
            storeTimed(&pass, &s, reason);
        });
        any = true;
    }
    if (any) updateDirtyPages();
}

void NativeRenderer::writeBackDisplay(ParallelGS::GSInterface &gs, uint32_t fbp, uint32_t fbw, uint32_t psm,
                                      uint32_t width, uint32_t height)
{
    std::bitset<512> pages;
    markPages(pages, fbp * 32u, fbw, psm, 0, 0, width, height);
    if ((m_dirtyPages & pages).any() || !m_draws.empty())
        writeBackPages(gs, pages, native::Counters::WbDisplay);
}

void NativeRenderer::invalidatePages(const std::bitset<512> &pages)
{
    m_impl->stampPages(pages);   // issue 103: cached textures there decode again
    for (Impl::Surface &s : m_impl->surfaces)
    {
        std::bitset<512> own;
        markPages(own, s.fbp * 32u, s.fbw, s.fpsm, 0, 0, s.pw, s.ph);
        if (s.zbp != ~0u) markPages(own, s.zbp * 32u, s.fbw, s.zpsm, 0, 0, s.pw, s.ph);
        if ((own & pages).any()) { s.valid = false; s.shownValid = false; }   // issue 103: no longer a copy only
    }
}

void NativeRenderer::drawnElsewhere(const GSPrimitiveBatch &batch)
{
    const GSContext &c = batch.state.context;
    if (pictureReadTrace())   // DW5XL-DEBUG issue 103 step 4: a draw paraLLEl-GS made counts as drawn too
    {
        const int32_t rect[4] = {int32_t(c.scissor.x0), int32_t(c.scissor.y0), int32_t(c.scissor.x1), int32_t(c.scissor.y1)};
        if (!c.frame.fbmsk || c.frame.fbmsk != 0xFFFFFFFFu) traceNote(c.frame.fbp * 32u, c.frame.fbw, c.frame.psm, false, rect, m_traceDraws);
        std::fprintf(stderr, "[picread:fallback] frame=%llu after-draw=%u fb=%u/%u/%02x tme=%d tex=%u/%u/%02x\n",
                     (unsigned long long)m_traceFrame, m_traceDraws, c.frame.fbp * 32u, c.frame.fbw, unsigned(c.frame.psm),
                     int(batch.state.prim.tme), c.tex0.tbp0, c.tex0.tbw, unsigned(c.tex0.psm));
    }
    if (m_impl->surfaces.empty() && m_impl->texCache.empty()) return;
    const uint32_t w = uint32_t(std::max(0, int32_t(c.scissor.x1) - int32_t(c.scissor.x0) + 1));
    const uint32_t h = uint32_t(std::max(0, int32_t(c.scissor.y1) - int32_t(c.scissor.y0) + 1));
    std::bitset<512> pages;
    markPages(pages, c.frame.fbp * 32u, c.frame.fbw, c.frame.psm, c.scissor.x0, c.scissor.y0, w, h);
    markPages(pages, c.zbuf.zbp * 32u, c.frame.fbw, uint32_t(c.zbuf.psm & 15u) | 0x30u, c.scissor.x0, c.scissor.y0, w, h);
    invalidatePages(pages);
}

namespace
{
std::atomic<int> g_uploadFlush{-1};
std::atomic<int> g_flushBuffers{-1};
}
void NativeRenderer::setFlushBuffers(bool on) { g_flushBuffers.store(on ? 1 : 0); }
static std::atomic<uint64_t> g_flushChunkBytes{0};
void NativeRenderer::setFlushChunkBytes(uint64_t bytes) { g_flushChunkBytes.store(bytes); }
VkDeviceSize NativeRenderer::Impl::flushChunkBytes()
{
    const uint64_t forced = g_flushChunkBytes.load(std::memory_order_relaxed);
    return forced ? VkDeviceSize(forced) : VkDeviceSize(8u << 20);
}
bool NativeRenderer::flushBuffers()
{
    static const bool env = [] { const char *e = std::getenv("PS2X_FLUSH_BUFFERS"); return !(e && *e == '0'); }();
    const int forced = g_flushBuffers.load(std::memory_order_relaxed);
    return forced < 0 ? env : forced != 0;
}
void NativeRenderer::setUploadFlush(bool asBefore) { g_uploadFlush.store(asBefore ? 1 : 0); }
bool NativeRenderer::uploadFlushAsBefore()
{
    // (2026-12-17: the step halved the groups but gave no CPU or GPU gain, out/135/s6.log, and its replay comparison
    // is not done: as before unless PS2X_UPLOAD_FLUSH=0)
    static const bool env = [] { const char *e = std::getenv("PS2X_UPLOAD_FLUSH"); return !(e && *e == '0'); }();
    const int forced = g_uploadFlush.load(std::memory_order_relaxed);
    return forced < 0 ? env : forced != 0;
}

void NativeRenderer::uploadInto(ParallelGS::GSInterface &gs, const GSTransferCommand &command)
{
    traceTransfer(command);   // DW5XL-DEBUG issue 103 step 4
    std::bitset<512> pages;
    markPages(pages, command.bitbltbuf.dbp, command.bitbltbuf.dbw, command.bitbltbuf.dpsm, command.trxpos.dsax,
              command.trxpos.dsay, command.trxreg.rrw, command.trxreg.rrh);
    m_impl->stampPages(pages);   // issue 103: cached textures there decode again
    // Issue 135 step 6: a record that holds nothing (not valid, not newer than VRAM) has nothing to save before the
    // upload: it is no reason to draw the queue (before: every overlapped record was; one stale record over all of
    // VRAM then cut the queue at every upload). The queue's own target counts as holding something.
    const bool asBefore = uploadFlushAsBefore();
    bool any = false;
    for (Impl::Surface &s : m_impl->surfaces)
    {
        std::bitset<512> own;
        markPages(own, s.fbp * 32u, s.fbw, s.fpsm, 0, 0, s.pw, s.ph);
        if (s.zbp != ~0u) markPages(own, s.zbp * 32u, s.fbw, s.zpsm, 0, 0, s.pw, s.ph);
        if (!(own & pages).any()) continue;
        const bool target = !m_draws.empty() && s.fbp == m_target.fbp && s.fbw == m_target.fbw && s.fpsm == m_target.fpsm;
        if (asBefore || s.valid || s.dirty || target) any = true;
    }
    {   // DW5XL-DEBUG issue 135 (fact-finding): what this upload overlaps
        auto &n = native::counters();
        int worst = 0;
        const Impl::Surface *seen = nullptr;
        for (Impl::Surface &s : m_impl->surfaces)
        {
            std::bitset<512> own;
            markPages(own, s.fbp * 32u, s.fbw, s.fpsm, 0, 0, s.pw, s.ph);
            if (s.zbp != ~0u) markPages(own, s.zbp * 32u, s.fbw, s.zpsm, 0, 0, s.pw, s.ph);
            if (!(own & pages).any()) continue;
            const bool target = !m_draws.empty() && s.fbp == m_target.fbp && s.fbw == m_target.fbw && s.fpsm == m_target.fpsm;
            const int kind = target ? 4 : s.dirty ? 3 : s.valid ? 2 : 1;
            if (kind > worst) { worst = kind; seen = &s; }
        }
        ++n.uploadOverlap[worst];
        if (any && !m_draws.empty()) { ++n.uploadOverlap[5]; n.uploadOverlap[6] += m_draws.size(); }
        static std::atomic<uint32_t> shown[5] = {};
        static const bool stats = [] { const char *e = std::getenv("PS2X_STATS"); return e && *e && *e != '0'; }();
        if (seen && stats && shown[worst].fetch_add(1u) % 20000u < 3u)
            std::fprintf(stderr, "[native:uploads] kind=%d upload dbp=%u dbw=%u psm=%02x at %u,%u size %ux%u | picture fbp=%u fbw=%u psm=%02x zbp=%d %ux%u valid=%d dirty=%d | queue draws=%zu target fbp=%u\n",
                         worst, unsigned(command.bitbltbuf.dbp), unsigned(command.bitbltbuf.dbw), unsigned(command.bitbltbuf.dpsm),
                         unsigned(command.trxpos.dsax), unsigned(command.trxpos.dsay), unsigned(command.trxreg.rrw), unsigned(command.trxreg.rrh),
                         seen->fbp, seen->fbw, seen->fpsm, int(seen->zbp), seen->pw, seen->ph, int(seen->valid), int(seen->dirty),
                         m_draws.size(), m_target.fbp);
    }
    if (!any)
    {
        if (!asBefore)   // (the empty records it overlaps: as below, without the queue drawn)
            for (Impl::Surface &s : m_impl->surfaces)
                if (s.shownValid)
                {
                    std::bitset<512> own;
                    markPages(own, s.fbp * 32u, s.fbw, s.fpsm, 0, 0, s.pw, s.ph);
                    if (s.zbp != ~0u) markPages(own, s.zbp * 32u, s.fbw, s.zpsm, 0, 0, s.pw, s.ph);
                    if ((own & pages).any()) s.shownValid = false;
                }
        return;
    }
    writeBackPages(gs, pages, native::Counters::WbUpload);   // the rest of those pictures reaches VRAM before the upload changes part of it
    for (Impl::Surface &s : m_impl->surfaces)
    {
        std::bitset<512> own;
        markPages(own, s.fbp * 32u, s.fbw, s.fpsm, 0, 0, s.pw, s.ph);
        if (s.zbp != ~0u) markPages(own, s.zbp * 32u, s.fbw, s.zpsm, 0, 0, s.pw, s.ph);
        if ((own & pages).any()) { s.valid = false; s.shownValid = false; }   // read again from VRAM when next drawn into
    }
}
} // namespace ps2x::gs
