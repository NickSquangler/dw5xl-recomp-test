// DW5XL fork, issue 101 (modern renderer), phase 1 step 2: natively drawn VU1 batches.
// 1. GS frontend (no GPU): a native PATH1 packet reaches the backend as one GSNativeDraw whose triangles are the ones
//    the PS2 path draws, each vertex tied to its mesh vertex; a backend that refuses gets them drawn as before.
// 2. Vulkan (skipped without a Vulkan device): the same triangles drawn natively into one frame buffer and by
//    paraLLEl-GS into another, over the same background, every super sample included; the frame buffers and Z
//    buffers must match.
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_vulkan_backend.h"
#include "runtime/native/native_scene.h"
#include "runtime/native/native_stage_ground.h"
#include "runtime/native/native_far_ground.h"
#include "ps2_runtime.h"
#include "gs/gs_record_format.h"
#include "gs/gs_native_renderer.h"
#include "runtime/gs/gs_frame_queue.h"
#include "runtime/gs/vulkan_pipeline_stats.h"
#include <string>
#include "gs_util.hpp"   // paraLLEl-GS: VRAM addresses (swizzle_PS2)
#include "gs/gs_texture_png.h"
#include "gs/gs_texture_replace.h"
#include "gs/gs_native_renderer.h"   // issue 103 step 3: the texture cache switch
#include "gs/gs_native_shadows.h"    // issue 106: shadow cascades
#include "gs/gs_ui_layer.h"          // issue 103 step 4: the 2D layer
#include "gs/gs_native_denoise.h"     // issue 125: the traced shadows' denoiser

#include <array>
#include <map>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <functional>
#include <thread>
#include <cstdio>
#include <random>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#ifdef _WIN32
// windows.h (through the Vulkan headers) defines near and far as empty macros; the checks below use both as names
#undef near
#undef far
#endif

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

namespace
{
struct Recorder final : GSRasterBackend
{
    std::vector<GSPrimitiveBatch> submitted;
    std::vector<GSNativeDraw> natives;
    bool accept = true;
    void Initialize(uint8_t *, uint32_t) override {}
    void Reset() override {}
    void Submit(const GSPrimitiveBatch &b) override { submitted.push_back(b); }
    bool SubmitNative(const GSNativeDraw &d) override { natives.push_back(d); return accept; }
    void LoadClut(const GSTex0Reg &, const GSTexClutReg &) override {}
    void BeginTransfer(const GSTransferCommand &) override {}
    void UploadImage(const uint8_t *, uint32_t) override {}
    void Flush() override {}
    void TextureFlush() override {}
    void Sync(GSSyncReason) override {}
    PresentationFrame Present(const GSPresentationRequest &) override { return {}; }
    bool ClearFramebuffer(const GSContext &, uint32_t) override { return false; }
    uint32_t ConsumeLocalToHostBytes(uint8_t *, uint32_t) override { return 0; }
    uint32_t ReadVram(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) const override { return 0; }
    void WriteVram(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) override {}
    void SnapshotVram(std::vector<uint8_t> &) const override {}
    GSTransferSnapshot GetTransferSnapshot() const override { return {}; }
};

void put64(std::vector<uint8_t> &p, uint64_t v) { const auto *b = reinterpret_cast<const uint8_t *>(&v); p.insert(p.end(), b, b + 8); }

// A+D register writes, then a PACKED strip: RGBAQ, ST, XYZF2 per vertex (the character program's packet shape).
// Phase 3: the game draws battles with a 16-bit Z buffer; vulkanChecks runs once with it (Z values / 16)
uint32_t g_zpsm = 1u, g_zdiv = 1u;   // zbuf.psm: 1 Z24, 2 Z16

struct StripVertex { float px, py; uint32_t z; uint8_t r, g, b, a; float s, t, q; uint8_t fog; bool adc; };
std::vector<uint8_t> packet(const std::vector<std::pair<uint8_t, uint64_t>> &regs, uint64_t prim, const std::vector<StripVertex> &v)
{
    std::vector<uint8_t> p;
    put64(p, regs.size() | (1ull << 60));       // NLOOP, NREG 1, A+D
    put64(p, 0xEull);
    for (auto &r : regs) { put64(p, r.second); put64(p, r.first); }
    put64(p, v.size() | (1ull << 15) | (1ull << 46) | (prim << 47) | (3ull << 60));   // EOP, PRE, PRIM, NREG 3
    put64(p, 0x1ull | (0x2ull << 4) | (0x4ull << 8));                                // RGBAQ, ST, XYZF2
    for (const StripVertex &x : v)
    {
        uint32_t w[4] = {x.r, x.g, x.b, x.a};
        p.insert(p.end(), reinterpret_cast<uint8_t *>(w), reinterpret_cast<uint8_t *>(w) + 16);
        float st[4] = {x.s, x.t, x.q, 0.0f};
        p.insert(p.end(), reinterpret_cast<uint8_t *>(st), reinterpret_cast<uint8_t *>(st) + 16);
        uint32_t xyz[4] = {uint32_t(std::lround((x.px + 2048.0f) * 16.0f)), uint32_t(std::lround((x.py + 2048.0f) * 16.0f)),
                           x.z << 4, (uint32_t(x.fog) << 4) | (x.adc ? 0x8000u : 0u)};
        p.insert(p.end(), reinterpret_cast<uint8_t *>(xyz), reinterpret_cast<uint8_t *>(xyz) + 16);
    }
    return p;
}

// A mesh whose projection lands exactly on the strip's GS positions (camera fx = fy = 1000, centre 2048, za = 0).
std::shared_ptr<const ps2x::native::Batch> meshFor(const std::vector<StripVertex> &v)
{
    auto b = std::make_shared<ps2x::native::Batch>();
    b->camera = {1000.0f, 1000.0f, 2048.0f, 2048.0f, 0.0f, 8.0e6f};
    for (const StripVertex &x : v)
    {
        ps2x::native::Vertex m{};
        const float depth = b->camera.zb / float(x.z / g_zdiv);
        m.pos[0] = x.px * depth / 1000.0f;
        m.pos[1] = x.py * depth / 1000.0f;
        m.pos[2] = depth;
        m.normal[2] = -1.0f;
        m.noKick = x.adc;
        b->vertices.push_back(m);
    }
    return b;
}

std::vector<StripVertex> strip()
{
    // a lit, fading strip with one ADC vertex, crossing the background's depth
    return {
        {40.f, 30.f, 900000u, 250, 20, 20, 128, 0, 0, 1, 255, false},
        {60.f, 120.f, 600000u, 20, 250, 20, 100, 0, 0, 1, 200, false},
        {110.f, 25.f, 400000u, 20, 20, 250, 60, 0, 0, 1, 150, false},
        {130.f, 140.f, 300000u, 200, 200, 20, 128, 0, 0, 1, 255, true},
        {170.f, 40.f, 800000u, 20, 200, 200, 90, 0, 0, 1, 100, false},
        {190.f, 150.f, 700000u, 230, 120, 40, 128, 0, 0, 1, 230, false},
        {230.f, 60.f, 200000u, 90, 90, 230, 128, 0, 0, 1, 40, false},
    };
}

void frontendChecks()
{
    std::vector<uint8_t> vram(4u << 20);
    const auto v = strip();
    const uint64_t prim = 4u | (1u << 3);   // TRISTRIP, Gouraud
    const auto pk = packet({}, prim, v);
    GS reference;
    reference.init(vram.data(), uint32_t(vram.size()));
    auto *ref = new Recorder;
    reference.setRasterBackend(std::unique_ptr<GSRasterBackend>(ref));
    reference.processGIFPacket(pk.data(), uint32_t(pk.size()));

    GS gs;
    gs.init(vram.data(), uint32_t(vram.size()));
    auto *rec = new Recorder;
    gs.setRasterBackend(std::unique_ptr<GSRasterBackend>(rec));
    gs.processNativeGIFPacket(pk.data(), uint32_t(pk.size()), meshFor(v));
    CHECK(rec->natives.size() == 1u);
    CHECK(rec->submitted.empty());
    CHECK(ref->submitted.size() == 4u);   // 7 kicks, the 4th without drawing: triangles end at kicks 2, 4, 5, 6
    if (rec->natives.size() == 1u)
    {
        const GSNativeDraw &d = rec->natives[0];
        CHECK(d.triangles.size() == ref->submitted.size());
        const uint16_t ends[] = {2, 4, 5, 6};
        for (size_t t = 0; t < d.triangles.size() && t < 4u; ++t)
        {
            CHECK(std::memcmp(&d.triangles[t].vertices, &ref->submitted[t].vertices, sizeof(d.triangles[t].vertices)) == 0);
            CHECK(d.meshIndex[t][0] == ends[t] - 2u && d.meshIndex[t][1] == ends[t] - 1u && d.meshIndex[t][2] == ends[t]);
        }
    }
    // GS recordings keep natively drawn batches whole (issue 101 step 3: replayed both ways by dw5xl_gsrender).
    if (rec->natives.size() == 1u)
    {
        std::vector<uint8_t> bytes;
        GSRecord::Writer w{bytes};
        GSRecord::putNative(w, rec->natives[0]);
        GSNativeDraw back;
        GSRecord::Reader r{bytes.data(), bytes.data() + bytes.size()};
        GSRecord::getNative(r, back);
        CHECK(r.cur == r.end);
        CHECK(back.triangles.size() == rec->natives[0].triangles.size() && back.meshIndex == rec->natives[0].meshIndex);
        CHECK(back.mesh && back.mesh->vertices.size() == v.size());
        if (back.mesh && back.mesh->vertices.size() == v.size())
            for (size_t i = 0; i < v.size(); ++i)
                CHECK(std::memcmp(back.mesh->vertices[i].pos, rec->natives[0].mesh->vertices[i].pos, 12) == 0 &&
                      back.mesh->vertices[i].noKick == rec->natives[0].mesh->vertices[i].noKick);
        CHECK(back.mesh && back.mesh->camera.zb == rec->natives[0].mesh->camera.zb);
        std::vector<uint8_t> again;
        GSRecord::Writer w2{again};
        GSRecord::putNative(w2, back);
        CHECK(again == bytes);
    }
    // A backend that refuses: the same triangles go through Submit, in order.
    GS fallback;
    fallback.init(vram.data(), uint32_t(vram.size()));
    auto *fb = new Recorder;
    fb->accept = false;
    fallback.setRasterBackend(std::unique_ptr<GSRasterBackend>(fb));
    fallback.processNativeGIFPacket(pk.data(), uint32_t(pk.size()), meshFor(v));
    CHECK(fb->submitted.size() == ref->submitted.size());
    // A mesh that does not fit the packet (vertex counts differ): drawn as before, never natively.
    GS mismatch;
    mismatch.init(vram.data(), uint32_t(vram.size()));
    auto *mm = new Recorder;
    mismatch.setRasterBackend(std::unique_ptr<GSRasterBackend>(mm));
    auto shortMesh = std::make_shared<ps2x::native::Batch>(*meshFor(v));
    shortMesh->vertices.pop_back();
    mismatch.processNativeGIFPacket(pk.data(), uint32_t(pk.size()), shortMesh);
    CHECK(mm->natives.empty() && mm->submitted.size() == ref->submitted.size());
}

GSDrawState drawState(uint32_t fbp, uint32_t zbp)
{
    GSDrawState s{};
    s.context.frame = {fbp, 4u, 0u, 0u};            // 256 wide, CT32
    s.context.zbuf = {zbp, uint8_t(g_zpsm), false};  // Z24 (Z16 in the 16-bit check)
    s.context.scissor = {0, 255, 0, 191};
    s.context.xyoffset = {uint16_t(2048u * 16u), uint16_t(2048u * 16u)};
    s.context.test = (1ull << 16) | (2ull << 17);    // ZTE, GEQUAL
    s.context.alpha = 0u | (1u << 2) | (0u << 4) | (1u << 6);   // (Cs - Cd) * As + Cd
    s.prim.type = GS_PRIM_TRISTRIP;
    s.prim.iip = true;
    s.colclamp = 1;
    s.fogR = 30; s.fogG = 60; s.fogB = 90;
    return s;
}

GSVertex gsVertex(const StripVertex &x)
{
    GSVertex v;
    v.x = x.px + 2048.0f; v.y = x.py + 2048.0f; v.z = x.z / g_zdiv;
    v.r = x.r; v.g = x.g; v.b = x.b; v.a = x.a; v.s = x.s; v.t = x.t; v.q = x.q; v.fog = x.fog;
    return v;
}

// The reference: a draw through paraLLEl-GS, as before the scene pass (issue 101 phase 3: with the new renderer on,
// plain Submits are drawn natively too).
void oldSubmit(GSVulkanBackend &b, const GSPrimitiveBatch &p)
{
    ps2x::native::Scene::setDrawNative(false);
    b.Submit(p);
    ps2x::native::Scene::setDrawNative(true);
}

// texture: 0 none, 1 nearest, 2 bilinear; lit: phase 2 per-pixel lighting with one normal and light for the whole
// strip, the vertex colours being what the program's formula gives (so both paths must agree)
// wrongColors: the vertex colours are not the formula's: per-pixel lighting must replace them (the paths differ)
// world (phase 3): a terrain batch, lit the world programs' way (the vertex's own colour times the light)
// prop: a trees/fences batch, which its program does not light: per-pixel lighting must keep its colours
// change (issue 103 step 3, the texture cache): the texture is drawn natively once first (the cache keeps it), then
// changed: 1 uploaded again, 2 drawn into by paraLLEl-GS, 3 drawn into natively; the strip must show the new texels
bool vulkanChecks(bool blend, bool fog, int texture = 0, bool lit = false, bool wrongColors = false, bool world = false, bool prop = false,
                  int change = 0)
{
    ps2x::native::Scene::setPerPixelLighting(lit);
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &e) { std::printf("SKIP Vulkan part: %s\n", e.what()); return false; }
    const uint32_t fbA = 0, fbB = 50, zA = 100, zB = 150;   // pages
    const uint32_t tbp = 200u * 32u;                           // texture: 64x64 CT32 at page 200
    if (texture)
    {
        GSTransferCommand c{};
        c.bitbltbuf.dbp = tbp; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
        c.trxreg.rrw = 64; c.trxreg.rrh = 64; c.direction = 0;
        b.BeginTransfer(c);
        std::vector<uint32_t> texels(64 * 64);
        for (uint32_t y = 0; y < 64; ++y)
            for (uint32_t x = 0; x < 64; ++x)
                texels[y * 64 + x] = (((x / 8 + y / 8) & 1) ? 0x802080F0u : 0x40F0A010u) ^ (x * 3u) ^ (y << 9);   // PS2 alpha: 0x80 = 1
        b.UploadImage(reinterpret_cast<const uint8_t *>(texels.data()), uint32_t(texels.size() * 4u));
    }
    const auto textured = [&](GSPrimitiveBatch &p) {
        p.state.prim.tme = true;
        p.state.context.tex0.tbp0 = tbp; p.state.context.tex0.tbw = 1; p.state.context.tex0.psm = 0;
        p.state.context.tex0.tw = 6; p.state.context.tex0.th = 6; p.state.context.tex0.tcc = 1;
        p.state.context.tex1 = texture == 2 ? (1ull << 5) | (1ull << 6) : 0;
        p.state.textureWidth = 64; p.state.textureHeight = 64;
    };
    if (texture && change)
    {
        // the strip with this texture, natively into another buffer: the texture cache now holds it
        const auto v0 = strip();
        GSNativeDraw prime;
        prime.mesh = meshFor(v0);
        for (uint16_t e : {uint16_t(2), uint16_t(4), uint16_t(5), uint16_t(6)})
        {
            GSPrimitiveBatch p{};
            p.state = drawState(60, 170);
            textured(p);
            p.vertexCount = 3;
            for (int i = 0; i < 3; ++i)
            {
                p.vertices[size_t(i)] = gsVertex(v0[e - 2 + i]);
                p.vertices[size_t(i)].s = v0[e - 2 + i].px / 160.0f;
                p.vertices[size_t(i)].t = v0[e - 2 + i].py / 96.0f;
            }
            prime.triangles.push_back(p);
            prime.meshIndex.push_back({uint16_t(e - 2), uint16_t(e - 1), e});
        }
        CHECK(b.SubmitNative(prime));
        b.Flush();
        if (change == 1)   // new texels uploaded over it
        {
            GSTransferCommand c{};
            c.bitbltbuf.dbp = tbp; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
            c.trxreg.rrw = 64; c.trxreg.rrh = 64; c.direction = 0;
            b.BeginTransfer(c);
            std::vector<uint32_t> texels(64 * 64);
            for (uint32_t y = 0; y < 64; ++y)
                for (uint32_t x = 0; x < 64; ++x)
                    texels[y * 64 + x] = ((x / 4) & 1) ? 0x8010F010u : 0x80F01010u;
            b.UploadImage(reinterpret_cast<const uint8_t *>(texels.data()), uint32_t(texels.size() * 4u));
        }
        else   // drawn into: a sprite over the left half of the texture
        {
            GSPrimitiveBatch q{};
            q.state = drawState(tbp / 32u, 230);
            q.state.context.frame.fbw = 1;
            q.state.context.scissor = {0, 63, 0, 63};
            q.state.context.test = 0;
            q.state.context.zbuf.zmask = true;
            q.state.prim.type = GS_PRIM_SPRITE;
            q.state.prim.iip = false;
            q.vertexCount = 2;
            q.vertices[0] = gsVertex({0.f, 0.f, 1000u, 20, 200, 60, 128});
            q.vertices[1] = gsVertex({32.f, 64.f, 1000u, 20, 200, 60, 128});
            if (change == 2)
                oldSubmit(b, q);
            else
                b.Submit(q);
        }
    }
    // background: a slanted quad over both buffers
    for (uint32_t k = 0; k < 2; ++k)
    {
        GSDrawState s = drawState(k ? fbB : fbA, k ? zB : zA);
        s.context.test = (1ull << 16) | (1ull << 17);   // ZTE, ZTST always
        s.prim.type = GS_PRIM_TRIANGLE;
        const StripVertex q[4] = {{0, 0, 500000u, 40, 40, 80, 128}, {256, 0, 700000u, 80, 40, 40, 128},
                                  {0, 192, 300000u, 40, 80, 40, 128}, {256, 192, 500000u, 80, 80, 80, 128}};
        const int tris[2][3] = {{0, 1, 2}, {1, 3, 2}};
        for (auto &t : tris)
        {
            GSPrimitiveBatch p{};
            p.state = s;
            p.vertexCount = 3;
            for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gsVertex(q[t[i]]);
            oldSubmit(b, p);
        }
    }
    // the strip: paraLLEl-GS into A, natively into B
    auto v = strip();
    // world: base colours 100/90/80 (and 140/120/60 at odd vertices), light 0.5/0.6/0.7 * N.L 1 + ambient 0.48/0.5/0.53
    const float worldLight[3] = {0.5f, 0.6f, 0.7f}, worldAmbient[3] = {0.48f, 0.5f, 0.53f};
    const float worldBase[2][3] = {{100.0f, 90.0f, 80.0f}, {140.0f, 120.0f, 60.0f}};
    if (lit)
        for (size_t i = 0; i < v.size(); ++i)   // characters: light 100/80/60 * N.L 1 + ambient 50
        {
            StripVertex &x = v[i];
            uint8_t *c[3] = {&x.r, &x.g, &x.b};
            for (int k = 0; k < 3; ++k)
                *c[k] = wrongColors ? 20 : world ? uint8_t(std::min(std::floor(worldBase[i & 1][k] * (worldAmbient[k] + worldLight[k])), 255.0f))
                                                 : uint8_t(150 - 20 * k);
        }
    auto litMesh = std::make_shared<ps2x::native::Batch>(*meshFor(v));
    const float lightColor[3] = {100.0f, 80.0f, 60.0f};
    for (int k = 0; k < 3; ++k)
    {
        litMesh->light[k] = k == 2 ? -1.0f : 0.0f;
        litMesh->lightColor[k] = world ? worldLight[k] : lightColor[k];
        litMesh->ambient[k] = world ? worldAmbient[k] : 50.0f;
        litMesh->maxColor[k] = 255.0f;
    }
    if (world) litMesh->kind = ps2x::native::Kind::Terrain;
    if (prop) litMesh->kind = ps2x::native::Kind::Prop;
    for (size_t i = 0; i < litMesh->vertices.size(); ++i)
    {
        auto &mv = litMesh->vertices[i];
        mv.normal[0] = 0.0f; mv.normal[1] = 0.0f; mv.normal[2] = -1.0f;
        for (int k = 0; k < 3; ++k) mv.color[k] = worldBase[i & 1][k];
    }
    const std::shared_ptr<const ps2x::native::Batch> mesh = litMesh;
    GSNativeDraw draw;
    draw.mesh = mesh;
    const uint16_t ends[] = {2, 4, 5, 6};
    for (uint16_t e : ends)
    {
        GSPrimitiveBatch p{};
        p.state = drawState(fbA, zA);
        p.state.prim.abe = blend;
        p.state.prim.fge = fog;
        if (texture) textured(p);
        p.vertexCount = 3;
        for (int i = 0; i < 3; ++i)
        {
            p.vertices[size_t(i)] = gsVertex(v[e - 2 + i]);
            p.vertices[size_t(i)].s = v[e - 2 + i].px / 160.0f;   // the texture repeats across the strip
            p.vertices[size_t(i)].t = v[e - 2 + i].py / 96.0f;
        }
        oldSubmit(b, p);
        p.state.context.frame.fbp = fbB;
        p.state.context.zbuf.zbp = zB;
        draw.triangles.push_back(p);
        draw.meshIndex.push_back({uint16_t(e - 2), uint16_t(e - 1), e});
    }
    const uint64_t drawsBefore = b.NativeDrawCount();   // (a change draws natively first)
    CHECK(b.SubmitNative(draw));
    b.Flush();
    CHECK(b.NativeDrawCount() == drawsBefore + 1u);
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    const auto word = [&](uint32_t page, uint32_t psm, uint32_t x, uint32_t y) {
        uint32_t w;
        std::memcpy(&w, mem.data() + 4u * ParallelGS::swizzle_PS2(x, y, page * 32u, 4u, psm, uint32_t(mem.size()) - 1u), 4);
        return w;
    };
    uint32_t pixels = 0, colorOff = 0, zOff = 0, maxDiff = 0;
    for (uint32_t y = 0; y < 192; ++y)
        for (uint32_t x = 0; x < 256; ++x)
        {
            const uint32_t ca = word(fbA, 0x00, x, y), cb = word(fbB, 0x00, x, y);
            const auto zword = [&](uint32_t page) {
                if (g_zpsm == 1u) return word(page, 0x31, x, y) & 0xFFFFFFu;
                uint16_t h;
                std::memcpy(&h, mem.data() + 2u * ParallelGS::swizzle_PS2(x, y, page * 32u, 4u, 0x32, uint32_t(mem.size()) - 1u), 2);
                return uint32_t(h);
            };
            const uint32_t za = zword(zA), zb = zword(zB);
            uint32_t d = 0;
            for (int c = 0; c < 32; c += 8)
                d = std::max<uint32_t>(d, uint32_t(std::abs(int((ca >> c) & 0xFF) - int((cb >> c) & 0xFF))));
            maxDiff = std::max(maxDiff, d);
            ++pixels;
            colorOff += d > 2u;
            zOff += (za > zb ? za - zb : zb - za) > 2u;
        }
    std::printf("vulkan (blend %d, fog %d, texture %d%s, lit %d%s%s%s): %u pixels, colour off by more than 2: %u (max %u), Z off: %u\n", int(blend),
                int(fog), texture,
                change == 1 ? ", then uploaded again" : change == 2 ? ", then drawn into by paraLLEl-GS" : change == 3 ? ", then drawn into natively" : "",
                int(lit), wrongColors ? (prop ? ", game colours kept (prop)" : ", game colours replaced") : "", world ? ", world" : "", g_zpsm == 2u ? ", Z16" : "", pixels, colorOff, maxDiff, zOff);
    // Edges may round differently (positions in float instead of 12.4); at most 1 % of pixels.
    if (wrongColors && !prop)
        CHECK(colorOff * 10u > pixels);   // the strip covers about a quarter of the picture
    else
        CHECK(colorOff * 100u <= pixels);
    CHECK(zOff * 100u <= pixels);
    return true;
}
// Phase 2 shadows: frame 1 draws a floating quad natively (it becomes the caster); frame 2 draws a flat ground with
// the GS, then the quad again: the ground behind the quad, along the light, must darken (only with SHADOWS on).
// building (phase 3): the quad is a building; a small character in the top right corner starts the ground pass
// (issue 106: SHADOW QUALITY LOW, the single map these cases were made for; the cascades are fitted to the game's
// scale, cascadeChecks)
// Issue 110 step 1: texture 1: the quad carries a 64x64 texture whose left half has alpha 0 and right half alpha 0x80,
// drawn with an alpha test (GEQUAL 0x40): only its right half is seen, so only it casts; 2: the same texture without
// its alpha (TCC 0) and no test: the whole quad casts, as an untextured one
std::vector<uint32_t> shadowFrame(bool on, bool building = false, int texture = 0)
{
    ps2x::native::Scene::setShadowQuality(on ? 1 : 0);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    ps2x::native::Scene::setPerPixelLighting(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &) { return {}; }
    const uint32_t fb = 0, zb = 100;
    const uint32_t cutTbp = 200u * 32u;   // issue 110 step 1: the cut-out texture at page 200
    if (texture)
    {
        GSTransferCommand c{};
        c.bitbltbuf.dbp = cutTbp; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
        c.trxreg.rrw = 64; c.trxreg.rrh = 64; c.direction = 0;
        b.BeginTransfer(c);
        std::vector<uint32_t> texels(64 * 64);
        for (uint32_t y = 0; y < 64; ++y)
            for (uint32_t x = 0; x < 64; ++x)
                texels[y * 64 + x] = x < 32 ? 0x00406080u : 0x80406080u;
        b.UploadImage(reinterpret_cast<const uint8_t *>(texels.data()), uint32_t(texels.size() * 4u));
    }
    const std::vector<StripVertex> quad = {{100.f, 60.f, 900000u, 200, 60, 60, 128, 0, 0, 1, 255, false},
                                           {100.f, 120.f, 900000u, 200, 60, 60, 128, 0, 0, 1, 255, false},
                                           {160.f, 60.f, 900000u, 200, 60, 60, 128, 0, 0, 1, 255, false},
                                           {160.f, 120.f, 900000u, 200, 60, 60, 128, 0, 0, 1, 255, false}};
    for (uint64_t field = 1; field <= 2; ++field)
    {
        if (field == 2)   // the ground: one Z everywhere (view depth 16), drawn by paraLLEl-GS
        {
            GSDrawState s = drawState(fb, zb);
            s.context.test = (1ull << 16) | (1ull << 17);   // ZTE, ZTST always
            s.prim.type = GS_PRIM_TRIANGLE;
            const StripVertex g[4] = {{0, 0, 500000u, 120, 120, 120, 128}, {256, 0, 500000u, 120, 120, 120, 128},
                                      {0, 192, 500000u, 120, 120, 120, 128}, {256, 192, 500000u, 120, 120, 120, 128}};
            const int tris[2][3] = {{0, 1, 2}, {1, 3, 2}};
            for (auto &t : tris)
            {
                GSPrimitiveBatch p{};
                p.state = s;
                p.vertexCount = 3;
                for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gsVertex(g[t[i]]);
                oldSubmit(b, p);
            }
        }
        const std::vector<StripVertex> smallQuad = {{240.f, 5.f, 900000u, 60, 200, 60, 128, 0, 0, 1, 255, false},
                                                {240.f, 12.f, 900000u, 60, 200, 60, 128, 0, 0, 1, 255, false},
                                                {247.f, 5.f, 900000u, 60, 200, 60, 128, 0, 0, 1, 255, false},
                                                {247.f, 12.f, 900000u, 60, 200, 60, 128, 0, 0, 1, 255, false}};
        for (int part = 0; part < (building ? 2 : 1); ++part)
        {
            const std::vector<StripVertex> &shape = part == 0 ? quad : smallQuad;
            auto mesh = std::make_shared<ps2x::native::Batch>(*meshFor(shape));
            mesh->field = field;
            if (building && part == 0) mesh->kind = ps2x::native::Kind::Building;
            mesh->light[0] = 0.05f; mesh->light[1] = 0.0f; mesh->light[2] = -0.99875f;   // towards the light: right of the camera
            GSNativeDraw draw;
            draw.mesh = mesh;
            const uint16_t ends[] = {2, 3};
            for (uint16_t e : ends)
            {
                GSPrimitiveBatch p{};
                p.state = drawState(fb, zb);
                p.vertexCount = 3;
                for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gsVertex(shape[e - 2 + i]);
                if (texture && part == 0)   // issue 110 step 1: textured across the quad (s, t 0..1)
                {
                    p.state.prim.tme = true;
                    p.state.context.tex0.tbp0 = cutTbp; p.state.context.tex0.tbw = 1; p.state.context.tex0.psm = 0;
                    p.state.context.tex0.tw = 6; p.state.context.tex0.th = 6; p.state.context.tex0.tfx = 1;
                    p.state.context.tex0.tcc = texture == 1 ? 1 : 0;
                    p.state.textureWidth = 64; p.state.textureHeight = 64;
                    if (texture == 1) p.state.context.test |= 1ull | (5ull << 1) | (0x40ull << 4);   // ATE, GEQUAL 0x40
                    for (int i = 0; i < 3; ++i)
                    {
                        p.vertices[size_t(i)].s = (shape[e - 2 + i].px - 100.0f) / 60.0f;
                        p.vertices[size_t(i)].t = (shape[e - 2 + i].py - 60.0f) / 60.0f;
                        p.vertices[size_t(i)].q = 1.0f;
                    }
                }
                draw.triangles.push_back(p);
                draw.meshIndex.push_back({uint16_t(e - 2), uint16_t(e - 1), e});
            }
            CHECK(b.SubmitNative(draw));
        }
        b.Flush();
    }
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    std::vector<uint32_t> out(256u * 192u);
    for (uint32_t y = 0; y < 192; ++y)
        for (uint32_t x = 0; x < 256; ++x)
            std::memcpy(&out[y * 256u + x], mem.data() + 4u * ParallelGS::swizzle_PS2(x, y, fb * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
    return out;
}

// Phase 2 ambient occlusion: a GS-drawn floor (view depth 1000, 1 px = 1 unit) with a box 20 units nearer at
// x 120..200; one native draw starts the frame's ground passes. The floor right next to the box darkens; open floor
// and the box's flat top stay as they are.
// (also bounce light: gi with a red box)
// Issue 105 (A1): view: the effect debug view (PS2X_EFFECT_VIEW) for this frame only
using EffectView = ps2x::native::Scene::EffectView;
// Issue 116: nativeBox: the box is a decoded mesh (the native quad) instead of GS triangles, so rays can hit it
std::vector<uint32_t> occlusionFrame(bool on, bool gi = false, EffectView view = EffectView::Off, bool nativeBox = false)
{
    struct ViewOff { ~ViewOff() { ps2x::native::Scene::setEffectView(EffectView::Off); } } viewOff;
    ps2x::native::Scene::setEffectView(view);
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(on && !gi);
    ps2x::native::Scene::setGlobalIllumination(on && gi);
    ps2x::native::Scene::setPerPixelLighting(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &) { return {}; }
    const uint32_t fb = 0, zb = 100, floorZ = 8000u, boxZ = 8163u;   // depth 8e6 / Z: 1000 and 980
    GSDrawState s = drawState(fb, zb);
    s.context.test = (1ull << 16) | (2ull << 17);   // GEQUAL: the box covers the floor
    s.prim.type = GS_PRIM_TRIANGLE;
    const auto rect = [&](float x0, float y0, float x1, float y1, uint32_t z, uint8_t shade, uint8_t g = 0) {
        const uint8_t r = shade, gg = g ? g : shade, bb = g ? g : shade;
        const StripVertex q[4] = {{x0, y0, z, r, gg, bb, 128}, {x1, y0, z, r, gg, bb, 128},
                                  {x0, y1, z, r, gg, bb, 128}, {x1, y1, z, r, gg, bb, 128}};
        const int tris[2][3] = {{0, 1, 2}, {1, 3, 2}};
        for (auto &t : tris)
        {
            GSPrimitiveBatch p{};
            p.state = s;
            p.vertexCount = 3;
            for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gsVertex(q[t[i]]);
            oldSubmit(b, p);
        }
    };
    rect(0, 0, 256, 192, floorZ, gi ? 90 : 120);
    if (nativeBox) {}
    else if (gi) rect(120, 40, 200, 150, boxZ, 230, 30);   // a bright red box
    else rect(120, 40, 200, 150, boxZ, 160);
    // the camera of the test meshes is fx 1000, zb 8e6; a small native quad in a corner arms the effects (issue 105
    // A2: they run after it is drawn, so it lies between the box and the floor, view depth 988: the box stays the
    // nearest, as effectViewChecks expects)
    std::vector<StripVertex> quad = {{230.f, 5.f, 8100u, 200, 60, 60, 128, 0, 0, 1, 255, false},
                                     {230.f, 15.f, 8100u, 200, 60, 60, 128, 0, 0, 1, 255, false},
                                     {250.f, 5.f, 8100u, 200, 60, 60, 128, 0, 0, 1, 255, false},
                                     {250.f, 15.f, 8100u, 200, 60, 60, 128, 0, 0, 1, 255, false}};
    if (nativeBox)
    {
        const uint8_t r = gi ? 230 : 160, g = gi ? 30 : 160;
        quad = {{120.f, 40.f, boxZ, r, g, g, 128, 0, 0, 1, 255, false}, {120.f, 150.f, boxZ, r, g, g, 128, 0, 0, 1, 255, false},
                {200.f, 40.f, boxZ, r, g, g, 128, 0, 0, 1, 255, false}, {200.f, 150.f, boxZ, r, g, g, 128, 0, 0, 1, 255, false}};
    }
    auto mesh = std::make_shared<ps2x::native::Batch>(*meshFor(quad));
    mesh->field = 1;
    GSNativeDraw draw;
    draw.mesh = mesh;
    for (uint16_t e : {uint16_t(2), uint16_t(3)})
    {
        GSPrimitiveBatch p{};
        p.state = drawState(fb, zb);
        p.vertexCount = 3;
        for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gsVertex(quad[e - 2 + i]);
        draw.triangles.push_back(p);
        draw.meshIndex.push_back({uint16_t(e - 2), uint16_t(e - 1), e});
    }
    CHECK(b.SubmitNative(draw));
    b.Flush();
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    std::vector<uint32_t> out(256u * 192u);
    for (uint32_t y = 0; y < 192; ++y)
        for (uint32_t x = 0; x < 256; ++x)
            std::memcpy(&out[y * 256u + x], mem.data() + 4u * ParallelGS::swizzle_PS2(x, y, fb * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
    return out;
}

void bounceChecks(bool nativeBox = false)
{
    const std::vector<uint32_t> off = occlusionFrame(false, true, EffectView::Off, nativeBox),
                                on = occlusionFrame(true, true, EffectView::Off, nativeBox);
    if (off.empty() || on.empty()) return;
    uint32_t reddened = 0, count = 0, openChanged = 0, topChanged = 0, openCount = 0;
    int nearRed = 0, openRed = 0;
    for (uint32_t y = 0; y < 192; ++y)
        for (uint32_t x = 0; x < 256; ++x)
        {
            const uint32_t a = off[y * 256u + x], c = on[y * 256u + x];
            const int dr = int(c & 0xFFu) - int(a & 0xFFu), dg = int((c >> 8) & 0xFFu) - int((a >> 8) & 0xFFu);
            if (x >= 100 && x <= 117 && y >= 70 && y <= 120) { ++count; reddened += dr >= 4 && dr > dg; nearRed += dr; }
            if (x <= 40 && y >= 40 && y <= 150) { openChanged += c != a; ++openCount; openRed += dr; }
            if (x >= 150 && x <= 170 && y >= 80 && y <= 110) topChanged += c != a;
        }
    std::printf("bounce light%s: %u/%u floor pixels beside the red box turned redder, %u changed on open floor, %u on the box top"
                " (mean red +%.2f beside, +%.2f open)\n", nativeBox ? " (box decoded)" : "", reddened, count, openChanged, topChanged,
                double(nearRed) / count, double(openRed) / std::max(openCount, 1u));
    CHECK(reddened * 10u >= count * 9u);
    CHECK(topChanged == 0u);
    // the screen-space pass reaches 60 px; the traced one 240 units, the whole floor here: it fades with distance
    if (nativeBox && ps2x::native::Scene::rayTraced(ps2x::native::Scene::RtBounce))
        CHECK(openRed * 4 * int(count) < nearRed * int(openCount));   // open floor's mean under a quarter of beside
    else
        CHECK(openChanged == 0u);
}

// Issue 105 (A1): the effect debug view on the floor-and-box scene above (floor at view depth 1000, the box's front
// at 980, both facing the camera). depth: the frame's range 980..1000 near black to far white: the floor white, the
// box black; normal: (0, 0, -1) everywhere flat, shown as 0.5 + 0.5 * n = (128, 128, 0); ao: the occlusion factor,
// white on open floor and on the box top, darker at the box's foot; gi (red box): the gathered bounce times 16, black
// on open floor, red beside the box. With the view off the picture is the passes' as before (the same frame before
// and after a view, the checks of occlusionChecks and bounceChecks unchanged). Column 0 is left out: its left
// neighbour is clamped to itself, so the passes find no normal there (red marker in the views; no effect today either).
// Issue 105 (A2, owner's option 1): occlusion and bounce light run after the whole 3D scene, before the HUD, so they
// see the characters. A GS-drawn floor (view depth 1000), then a character (a native batch, a box 20 units nearer at
// x 120..200, grey or red) drawn after it, then the HUD's first draw (a 2D sprite, FST, in a corner). The floor right
// beside the character darkens (occlusion) or turns redder (bounce light from a red character); open floor stays.
// Before the change the passes ran at the character's group start, before it was drawn: nothing beside it changed.

// red: a red character on a darker floor (the bounce light scene)
std::vector<uint32_t> characterFrame(bool ao, bool gi, bool red, bool hud = true, float strength = -1.0f)
{
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(ao);
    ps2x::native::Scene::setGlobalIllumination(gi);
    ps2x::native::Scene::setPerPixelLighting(false);
    const float aoDefault = ps2x::native::Scene::aoStrength(), giDefault = ps2x::native::Scene::giStrength();
    struct Restore { float a, g; ~Restore() { ps2x::native::Scene::setEffectStrength(a, g); } } restore{aoDefault, giDefault};
    if (strength >= 0.0f) ps2x::native::Scene::setEffectStrength(ao ? strength : aoDefault, gi ? strength : giDefault);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &) { return {}; }
    const uint32_t fb = 0, zb = 100, floorZ = 8000u, boxZ = 8163u;   // depth 8e6 / Z: 1000 and 980
    GSDrawState s = drawState(fb, zb);
    s.context.test = (1ull << 16) | (2ull << 17);
    s.prim.type = GS_PRIM_TRIANGLE;
    const uint8_t floorShade = red ? 90 : 120;
    const StripVertex q[4] = {{0, 0, floorZ, floorShade, floorShade, floorShade, 128}, {256, 0, floorZ, floorShade, floorShade, floorShade, 128},
                              {0, 192, floorZ, floorShade, floorShade, floorShade, 128}, {256, 192, floorZ, floorShade, floorShade, floorShade, 128}};
    for (const auto &t : {std::array<int, 3>{0, 1, 2}, std::array<int, 3>{1, 3, 2}})
    {
        GSPrimitiveBatch p{};
        p.state = s;
        p.vertexCount = 3;
        for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gsVertex(q[t[size_t(i)]]);
        oldSubmit(b, p);
    }
    // the character, after the floor
    const uint8_t r = red ? 230 : 160, g = red ? 30 : 160;
    const std::vector<StripVertex> box = {{120.f, 40.f, boxZ, r, g, g, 128, 0, 0, 1, 255, false},
                                          {120.f, 150.f, boxZ, r, g, g, 128, 0, 0, 1, 255, false},
                                          {200.f, 40.f, boxZ, r, g, g, 128, 0, 0, 1, 255, false},
                                          {200.f, 150.f, boxZ, r, g, g, 128, 0, 0, 1, 255, false}};
    auto mesh = std::make_shared<ps2x::native::Batch>(*meshFor(box));
    mesh->field = 1;
    GSNativeDraw draw;
    draw.mesh = mesh;
    for (uint16_t e : {uint16_t(2), uint16_t(3)})
    {
        GSPrimitiveBatch p{};
        p.state = drawState(fb, zb);
        p.vertexCount = 3;
        for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gsVertex(box[e - 2 + i]);
        draw.triangles.push_back(p);
        draw.meshIndex.push_back({uint16_t(e - 2), uint16_t(e - 1), e});
    }
    CHECK(b.SubmitNative(draw));
    if (hud)
    {
        // the HUD's first draw: a 2D sprite (FST), no Z, in the bottom right corner
        GSPrimitiveBatch p{};
        p.state = drawState(fb, zb);
        p.state.prim.type = GS_PRIM_SPRITE;
        p.state.prim.fst = true;
        p.state.prim.iip = false;
        p.state.context.test = 0;
        p.state.context.zbuf.zmask = true;
        p.vertexCount = 2;
        p.vertices[0] = gsVertex({230.f, 170.f, 0u, 250, 250, 250, 128});
        p.vertices[1] = gsVertex({250.f, 185.f, 0u, 250, 250, 250, 128});
        b.Submit(p);
    }
    b.Flush();
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    std::vector<uint32_t> out(256u * 192u);
    for (uint32_t y = 0; y < 192; ++y)
        for (uint32_t x = 0; x < 256; ++x)
            std::memcpy(&out[y * 256u + x], mem.data() + 4u * ParallelGS::swizzle_PS2(x, y, fb * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
    return out;
}

void effectsAfterSceneChecks()
{
    for (bool hud : {true, false})   // without a HUD: when the picture is read
    {
        const std::vector<uint32_t> off = characterFrame(false, false, false, hud), ao = characterFrame(true, false, false, hud);
        const std::vector<uint32_t> redOff = characterFrame(false, false, true, hud), gi = characterFrame(false, true, true, hud);
        if (off.empty() || ao.empty() || redOff.empty() || gi.empty()) return;
        uint32_t darkened = 0, reddened = 0, count = 0, aoOpen = 0, giOpen = 0;
        for (uint32_t y = 70; y <= 120; ++y)
            for (uint32_t x = 106; x <= 117; ++x)
            {
                const uint32_t a = off[y * 256u + x], c = ao[y * 256u + x];
                const uint32_t ra = redOff[y * 256u + x], rc = gi[y * 256u + x];
                const int dr = int(rc & 0xFFu) - int(ra & 0xFFu), dg = int((rc >> 8) & 0xFFu) - int((ra >> 8) & 0xFFu);
                ++count;
                darkened += (c & 0xFFu) + 2u <= (a & 0xFFu);
                reddened += dr >= 4 && dr > dg;
            }
        for (uint32_t y = 40; y <= 150; ++y)
            for (uint32_t x = 1; x <= 60; ++x)
            {
                aoOpen += ao[y * 256u + x] != off[y * 256u + x];
                giOpen += x <= 40 && gi[y * 256u + x] != redOff[y * 256u + x];   // (bounce reaches 80 units: as bounceChecks)
            }
        std::printf("effects after the scene (%s): occlusion darkened %u/%u floor pixels beside the character (open floor "
                    "changed %u); bounce light reddened %u/%u (open floor changed %u)\n", hud ? "at the HUD" : "no HUD, at the read",
                    darkened, count, aoOpen, reddened, count, giOpen);
        CHECK(darkened * 10u >= count * 9u);
        CHECK(reddened * 10u >= count * 9u);
        CHECK(aoOpen == 0u && giOpen == 0u);
    }
    // a stronger occlusion darkens more (the strength setting reaches the pass)
    const std::vector<uint32_t> weak = characterFrame(true, false, false, true, 0.6f), strong = characterFrame(true, false, false, true, 1.5f);
    if (weak.empty() || strong.empty()) return;
    uint32_t darker = 0, count = 0;
    for (uint32_t y = 70; y <= 120; ++y)
        for (uint32_t x = 106; x <= 117; ++x) { ++count; darker += (strong[y * 256u + x] & 0xFFu) < (weak[y * 256u + x] & 0xFFu); }
    std::printf("occlusion strength 1.5 vs 0.6: %u/%u pixels beside the character darker\n", darker, count);
    CHECK(darker * 10u >= count * 9u);
}

void effectViewChecks()
{
    const auto rgb = [](uint32_t c, int i) { return int((c >> (8 * i)) & 0xFFu); };
    const auto near = [&](uint32_t c, int r, int g, int b) {
        return std::abs(rgb(c, 0) - r) <= 1 && std::abs(rgb(c, 1) - g) <= 1 && std::abs(rgb(c, 2) - b) <= 1;
    };
    const auto region = [](const std::vector<uint32_t> &p, uint32_t x0, uint32_t x1, uint32_t y0, uint32_t y1, auto pred) {
        uint32_t good = 0, all = 0;
        for (uint32_t y = y0; y <= y1; ++y)
            for (uint32_t x = x0; x <= x1; ++x) { ++all; good += pred(p[y * 256u + x]) ? 1u : 0u; }
        return std::pair<uint32_t, uint32_t>(good, all);
    };
    // the views' expected values were set with strengths 0.6; the defaults are the owner's picks (1.2, 4), which saturate
    // the gi view (x16) beside the red box, so this check names its strengths (criteria unchanged)
    struct Restore { float a, g; ~Restore() { ps2x::native::Scene::setEffectStrength(a, g); } } restoreStrength{ps2x::native::Scene::aoStrength(), ps2x::native::Scene::giStrength()};
    ps2x::native::Scene::setEffectStrength(0.6f, 0.6f);
    const std::vector<uint32_t> aoBefore = occlusionFrame(true), giBefore = occlusionFrame(true, true);
    if (aoBefore.empty() || giBefore.empty()) return;
    for (uint32_t zpsm : {1u, 2u})   // Z24 and the game's 16-bit Z (the same Z values fit both)
    {
        g_zpsm = zpsm;
        const std::vector<uint32_t> depth = occlusionFrame(true, false, EffectView::Depth);
        const auto floorWhite = region(depth, 1, 60, 40, 150, [&](uint32_t c) { return near(c, 255, 255, 255); });
        const auto boxBlack = region(depth, 130, 190, 50, 140, [&](uint32_t c) { return near(c, 0, 0, 0); });
        std::printf("effect view depth (Z%s): floor white %u/%u, box black %u/%u\n", zpsm == 2u ? "16" : "24",
                    floorWhite.first, floorWhite.second, boxBlack.first, boxBlack.second);
        CHECK(floorWhite.first == floorWhite.second);
        CHECK(boxBlack.first == boxBlack.second);
        const std::vector<uint32_t> normal = occlusionFrame(true, false, EffectView::Normal);
        const auto flatFloor = region(normal, 1, 60, 40, 150, [&](uint32_t c) { return near(c, 128, 128, 0); });
        const auto flatBox = region(normal, 130, 190, 50, 140, [&](uint32_t c) { return near(c, 128, 128, 0); });
        std::printf("effect view normal (Z%s): floor facing the camera %u/%u, box %u/%u\n", zpsm == 2u ? "16" : "24",
                    flatFloor.first, flatFloor.second, flatBox.first, flatBox.second);
        CHECK(flatFloor.first == flatFloor.second);
        CHECK(flatBox.first == flatBox.second);
    }
    g_zpsm = 1u;
    const std::vector<uint32_t> ao = occlusionFrame(true, false, EffectView::Occlusion);
    const auto open = region(ao, 1, 60, 40, 150, [&](uint32_t c) { return near(c, 255, 255, 255); });
    const auto top = region(ao, 150, 170, 80, 110, [&](uint32_t c) { return near(c, 255, 255, 255); });
    const auto foot = region(ao, 106, 117, 70, 120, [&](uint32_t c) {
        return rgb(c, 0) == rgb(c, 1) && rgb(c, 1) == rgb(c, 2) && rgb(c, 0) < 242; });   // grey, > 5 % occluded
    std::printf("effect view ao: open floor white %u/%u, box top white %u/%u, box foot grey and darker %u/%u\n",
                open.first, open.second, top.first, top.second, foot.first, foot.second);
    CHECK(open.first == open.second && top.first == top.second);
    CHECK(foot.first * 10u >= foot.second * 9u);
    const std::vector<uint32_t> gi = occlusionFrame(true, true, EffectView::Bounce);
    const auto dark = region(gi, 1, 40, 40, 150, [&](uint32_t c) { return near(c, 0, 0, 0); });
    const auto red = region(gi, 100, 117, 70, 120, [&](uint32_t c) { return rgb(c, 0) >= 8 && rgb(c, 0) > 2 * rgb(c, 1); });
    std::printf("effect view gi: open floor black %u/%u, beside the red box red %u/%u\n", dark.first, dark.second, red.first, red.second);
    CHECK(dark.first == dark.second);
    CHECK(red.first * 10u >= red.second * 9u);
    // the view off again: the same pictures as before any view
    CHECK(occlusionFrame(true) == aoBefore);
    CHECK(occlusionFrame(true, true) == giBefore);
    CHECK(ps2x::native::Scene::parseEffectView("ao") == EffectView::Occlusion &&
          ps2x::native::Scene::parseEffectView("gi") == EffectView::Bounce &&
          ps2x::native::Scene::parseEffectView("depth") == EffectView::Depth &&
          ps2x::native::Scene::parseEffectView("normal") == EffectView::Normal &&
          ps2x::native::Scene::parseEffectView(nullptr) == EffectView::Off &&
          ps2x::native::Scene::parseEffectView("x") == EffectView::Off);
}

void occlusionChecks(bool nativeBox = false)
{
    const std::vector<uint32_t> off = occlusionFrame(false, false, EffectView::Off, nativeBox),
                                on = occlusionFrame(true, false, EffectView::Off, nativeBox);
    if (off.empty() || on.empty()) return;
    uint32_t nearBox = 0, nearCount = 0, openChanged = 0, topChanged = 0;
    for (uint32_t y = 0; y < 192; ++y)
        for (uint32_t x = 0; x < 256; ++x)
        {
            const uint32_t a = off[y * 256u + x] & 0xFFu, c = on[y * 256u + x] & 0xFFu;
            if (x >= 106 && x <= 117 && y >= 70 && y <= 120) { ++nearCount; nearBox += c * 100u < a * 95u; }   // > 5 % darker
            if (x <= 60 && y >= 40 && y <= 150) openChanged += c != a;
            if (x >= 150 && x <= 170 && y >= 80 && y <= 110) topChanged += c != a;
        }
    std::printf("occlusion: %u/%u floor pixels beside the box darkened, %u changed on open floor, %u on the box top\n",
                nearBox, nearCount, openChanged, topChanged);
    CHECK(nearBox * 10u >= nearCount * 9u);
    CHECK(openChanged == 0u && topChanged == 0u);
}

void shadowChecks(bool building = false)
{
    const std::vector<uint32_t> off = shadowFrame(false, building), on = shadowFrame(true, building);
    if (off.empty() || on.empty()) return;
    // the quad (x 0.89..1.42, y 0.53..1.07 units at depth 8.9) sits 7.1 units in front of the ground (depth 16); the
    // light leans 0.05 to the right, so its shadow covers x and y 0.53..1.07 units on the ground: 33..67 px
    uint32_t shadowed = 0, region = 0, changedFar = 0;
    for (uint32_t y = 0; y < 192; ++y)
        for (uint32_t x = 0; x < 256; ++x)
        {
            const uint32_t a = off[y * 256u + x] & 0xFFu, c = on[y * 256u + x] & 0xFFu;
            if (y >= 38 && y <= 62 && x >= 38 && x <= 62)
            {
                ++region;
                shadowed += c * 10u < a * 8u;   // more than 20 % darker
            }
            if (x >= 200 || y >= 160)
                changedFar += c != a;
        }
    std::printf("shadows%s: %u/%u ground pixels behind the quad darkened, %u changed far from it\n", building ? " (the quad a building)" : "",
                shadowed, region, changedFar);
    CHECK(shadowed * 10u >= region * 9u);
    CHECK(changedFar == 0u);
}
// Issue 110 step 1: a cut-out caster shadows only its visible part. The quad's shadow covers ground x 33..67 px (see
// shadowChecks); its texture's left half (alpha 0, failing the test) lands on x 33..50, its right half on 50..67.
void cutoutShadowChecks()
{
    const std::vector<uint32_t> off = shadowFrame(false, false, 1), cut = shadowFrame(true, false, 1),
                                plain = shadowFrame(true), noAlpha = shadowFrame(true, false, 2);
    if (off.empty() || cut.empty() || plain.empty() || noAlpha.empty()) return;
    uint32_t leftDark = 0, left = 0, rightDark = 0, right = 0, plainLeftDark = 0, noAlphaSame = 0;
    for (uint32_t y = 40; y <= 60; ++y)
        for (uint32_t x = 36; x <= 64; ++x)
        {
            const uint32_t a = off[y * 256u + x] & 0xFFu, c = cut[y * 256u + x] & 0xFFu;
            if (x <= 46) { ++left; leftDark += c * 100u < a * 98u; plainLeftDark += (plain[y * 256u + x] & 0xFFu) * 10u < a * 8u; }
            if (x >= 54) { ++right; rightDark += c * 10u < a * 8u; }
        }
    uint32_t shadowArea = 0;   // the ground under the shadow (the quad itself looks different when textured)
    for (uint32_t y = 28; y <= 72; ++y)
        for (uint32_t x = 28; x <= 72; ++x, ++shadowArea) noAlphaSame += plain[y * 256u + x] == noAlpha[y * 256u + x];
    std::printf("cut-out shadows: under the clear half %u/%u darkened (untextured quad: %u), under the seen half %u/%u; "
                "texture without alpha: %u/%u shadow pixels as the untextured quad\n", leftDark, left, plainLeftDark, rightDark, right,
                noAlphaSame, shadowArea);
    CHECK(plainLeftDark * 10u >= left * 9u);   // the case is real: a solid quad shadows the left part
    CHECK(leftDark == 0u);
    CHECK(rightDark * 10u > right * 9u);
    CHECK(noAlphaSame == shadowArea);
}

// Issue 106 (shadow cascades): a scene at the game's scale (view units about 1 cm; the test camera fx 1000 on a
// 256 x 192 frame): a GS-drawn ground at view depth 5000, a building quad at depth 3000 in front of it, and one small
// character at depth 900 in a corner. Today's single map (LOW) reaches only 1.5 x the farthest character (1350), so the
// building casts no shadow; with cascades (MEDIUM up to 7000) it must. quality: SHADOW QUALITY (0 OFF .. 4 ULTRA).
void setShadowQuality(int quality) { ps2x::native::Scene::setShadowQuality(quality); }
std::vector<uint32_t> cascadeFrame(int quality)
{
    setShadowQuality(quality);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    ps2x::native::Scene::setPerPixelLighting(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &) { return {}; }
    const uint32_t fb = 0, zb = 100;
    const auto quadAt = [](float x0, float y0, float x1, float y1, uint32_t z) {
        return std::vector<StripVertex>{{x0, y0, z, 200, 60, 60, 128, 0, 0, 1, 255, false}, {x0, y1, z, 200, 60, 60, 128, 0, 0, 1, 255, false},
                                        {x1, y0, z, 200, 60, 60, 128, 0, 0, 1, 255, false}, {x1, y1, z, 200, 60, 60, 128, 0, 0, 1, 255, false}};
    };
    const auto building = quadAt(100.f, 60.f, 160.f, 120.f, 2667u);   // depth 8e6 / Z: 3000
    const auto character = quadAt(240.f, 5.f, 247.f, 12.f, 8889u);    // 900
    for (uint64_t field = 1; field <= 2; ++field)
    {
        GSDrawState s = drawState(fb, zb);   // the ground: view depth 5000 everywhere, drawn by paraLLEl-GS
        s.context.test = (1ull << 16) | (1ull << 17);
        s.prim.type = GS_PRIM_TRIANGLE;
        const StripVertex g[4] = {{-128, -96, 1600u, 120, 120, 120, 128}, {256, -96, 1600u, 120, 120, 120, 128},
                                  {-128, 192, 1600u, 120, 120, 120, 128}, {256, 192, 1600u, 120, 120, 120, 128}};
        const int tris[2][3] = {{0, 1, 2}, {1, 3, 2}};
        for (auto &t : tris)
        {
            GSPrimitiveBatch p{};
            p.state = s;
            p.vertexCount = 3;
            for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gsVertex(g[t[i]]);
            oldSubmit(b, p);
        }
        for (int part = 0; part < 2; ++part)
        {
            const std::vector<StripVertex> &shape = part == 0 ? building : character;
            auto mesh = std::make_shared<ps2x::native::Batch>(*meshFor(shape));
            mesh->field = field;
            mesh->kind = part == 0 ? ps2x::native::Kind::Building : ps2x::native::Kind::Character;
            mesh->light[0] = 0.05f; mesh->light[1] = 0.0f; mesh->light[2] = -0.99875f;
            GSNativeDraw draw;
            draw.mesh = mesh;
            for (uint16_t e : {uint16_t(2), uint16_t(3)})
            {
                GSPrimitiveBatch p{};
                p.state = drawState(fb, zb);
                p.vertexCount = 3;
                for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gsVertex(shape[e - 2 + i]);
                draw.triangles.push_back(p);
                draw.meshIndex.push_back({uint16_t(e - 2), uint16_t(e - 1), e});
            }
            CHECK(b.SubmitNative(draw));
        }
        b.Flush();
    }
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    std::vector<uint32_t> out(256u * 192u);
    for (uint32_t y = 0; y < 192; ++y)
        for (uint32_t x = 0; x < 256; ++x)
            std::memcpy(&out[y * 256u + x], mem.data() + 4u * ParallelGS::swizzle_PS2(x, y, fb * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
    return out;
}

// Issue 106, the cascades' fitting (no GPU): the battle camera (fx 413.2 for the 512-pixel field, 224 lines), the rec4
// light, a soldier at depth 1000 and one far away at 4844 (rec4's farthest). The nearest cascade's texel must be at
// most 1 view unit (MEDIUM, HIGH) or half that (ULTRA) whatever the far soldier does, every caster in the view must be
// drawn, and the texels must stay where they are in the world when the camera moves or turns a little.
void cascadeFitChecks()
{
    namespace sh = ps2x::gs::shadows;
    struct M { double r[3][3]; double t[3]; };
    const auto turn = [](double yaw, const double t[3]) {
        M m{};
        m.r[0][0] = std::cos(yaw); m.r[0][2] = -std::sin(yaw); m.r[1][1] = 1.0; m.r[2][0] = std::sin(yaw); m.r[2][2] = std::cos(yaw);
        for (int i = 0; i < 3; ++i) m.t[i] = t[i];
        return m;
    };
    const auto toView = [](const M &m, const double w[3], float out[3]) {
        for (int i = 0; i < 3; ++i) out[i] = float(m.r[i][0] * w[0] + m.r[i][1] * w[1] + m.r[i][2] * w[2] + m.t[i]);
    };
    // world: the soldiers stand around (0, 0, 0); the camera's view puts the near one at depth 1000
    const double lightWorld[3] = {-0.428, 0.498, 0.754};
    const auto soldier = [&](const M &m, double x, double z, std::vector<float> &out) {   // a 60 x 200 quad (2 triangles)
        const double c[4][3] = {{x - 30, -200, z}, {x + 30, -200, z}, {x - 30, 0, z}, {x + 30, 0, z}};
        const int tris[2][3] = {{0, 1, 2}, {1, 3, 2}};
        for (auto &t : tris)
            for (int k : t) { float v[3]; toView(m, c[k], v); out.insert(out.end(), {v[0], v[1], v[2], 1.0f}); }
    };
    const auto fit = [&](const M &m, int quality, bool far, sh::Result &r) {
        std::vector<float> casters;
        soldier(m, 0, 0, casters);
        if (far) soldier(m, 900, 3844, casters);
        sh::Input in;
        in.casters = casters.data();
        in.floats = casters.size();
        M rot = m;
        for (double &x : rot.t) x = 0;
        toView(rot, lightWorld, in.light);   // the light turns with the view
        in.view = {413.2f, 206.6f, 256.0f, 112.0f, 0.0f, 0.0f, 0.0f, 0.0f, 512.0f, 224.0f};
        float a[3][4];
        for (int i = 0; i < 3; ++i) { for (int j = 0; j < 3; ++j) a[i][j] = float(m.r[i][j]); a[i][3] = float(m.t[i]); }
        in.anchorToView = a;
        return sh::build(in, sh::level(quality), r);
    };
    const double t0[3] = {0, 100, 1000};
    const M camera = turn(0.0, t0);
    for (int quality = 2; quality <= 4; ++quality)
    {
        sh::Result nearOnly, both;
        CHECK(fit(camera, quality, false, nearOnly));
        CHECK(fit(camera, quality, true, both));
        const float limit = quality == 4 ? 0.5f : 1.0f;
        uint64_t drawn = 0;
        for (int i = 0; i < both.count; ++i) drawn += both.cascade[i].triangles;
        std::printf("shadow cascades, quality %d: %d maps of %u, near texel %.3f units (%.3f with a far soldier), farthest "
                    "%.3f; %llu caster triangles drawn %llu times into the maps, left out %llu\n", quality, both.count, both.size,
                    double(nearOnly.cascade[0].texel), double(both.cascade[0].texel), double(both.cascade[both.count - 1].texel),
                    (unsigned long long)both.casters, (unsigned long long)drawn, (unsigned long long)both.leftOut);
        CHECK(both.count == (quality == 2 ? 3 : 4));
        CHECK(both.cascade[0].texel <= limit);
        CHECK(nearOnly.cascade[0].texel == both.cascade[0].texel);   // the same in every scene
        CHECK(both.leftOut == 0u && drawn >= 4u);   // both soldiers are drawn into some map
        CHECK(both.snapped);
    }
    // the texels stay put in the world: a world point's place in the nearest map, in texels, keeps its fraction when
    // the camera moves by less than a texel and turns by 2 degrees
    const double t1[3] = {0.37, 100.11, 999.47};
    const M moved = turn(2.0 * 3.14159265358979 / 180.0, t1);
    sh::Result a, b;
    CHECK(fit(camera, 3, true, a) && fit(moved, 3, true, b));
    double worst = 0;
    const double points[3][3] = {{10, -50, 20}, {-120, 0, 300}, {200, -150, -100}};
    for (const auto &w : points)
        for (int axis = 0; axis < 2; ++axis)
        {
            float pa[3], pb[3];
            toView(camera, w, pa);
            toView(moved, w, pb);
            const float *ra = a.cascade[0].rows + 4 * axis, *rb = b.cascade[0].rows + 4 * axis;
            const double xa = (double(ra[0]) * pa[0] + double(ra[1]) * pa[1] + double(ra[2]) * pa[2] + ra[3]) * 0.5 * a.size;
            const double xb = (double(rb[0]) * pb[0] + double(rb[1]) * pb[1] + double(rb[2]) * pb[2] + rb[3]) * 0.5 * b.size;
            const double d = (xa - std::floor(xa)) - (xb - std::floor(xb));
            worst = std::max(worst, std::fabs(d - std::round(d)));
        }
    std::printf("shadow cascades: texel grid in the world after a move and a 2 degree turn: off by %.4f texels at most\n", worst);
    CHECK(worst < 0.02);
}

void cascadeChecks()
{
    const std::vector<uint32_t> off = cascadeFrame(0);
    if (off.empty()) return;
    // the building (x 300..480, y 180..360 units at depth 3000) is 2000 units in front of the ground; the light leans
    // 0.05 to the right, so its shadow lies 100 units to the left: x 200..380, y 180..360 at depth 5000 = px 40..76, 36..72
    for (int quality = 1; quality <= 4; ++quality)
    {
        const std::vector<uint32_t> on = cascadeFrame(quality);
        if (on.empty()) return;
        uint32_t shadowed = 0, region = 0, partial = 0, changedFar = 0;
        for (uint32_t y = 0; y < 192; ++y)
            for (uint32_t x = 0; x < 256; ++x)
            {
                const uint32_t a = off[y * 256u + x] & 0xFFu, c = on[y * 256u + x] & 0xFFu;
                if (y >= 40 && y <= 68 && x >= 44 && x <= 72)
                {
                    ++region;
                    shadowed += c * 10u < a * 8u;   // more than 20 % darker (a full shadow: 40 %)
                }
                // soft edges: across the shadow's left edge (px 40) some pixels are only partly darkened
                if (y >= 40 && y <= 68 && x >= 36 && x <= 44) partial += c * 100u < a * 97u && c * 100u > a * 63u;
                if ((x >= 200 || y >= 160) && !(x >= 236 && y <= 16))
                    changedFar += c != a;
            }
        std::printf("shadow quality %d: %u/%u ground pixels behind the far building darkened, %u partly darkened at its "
                    "edge, %u changed far from it\n", quality, shadowed, region, partial, changedFar);
        CHECK(changedFar == 0u);
        if (quality == 1) continue;   // LOW is today's map: the building is beyond its reach
        CHECK(shadowed * 10u >= region * 9u);
        CHECK(partial > 0u);
    }
}

// Issue 101 (perf): lines and points drawn natively (before, each went to paraLLEl-GS and wrote back every picture).
// The same lines and points through paraLLEl-GS into A and natively into B, over a black buffer. Lines along an axis
// and points must light the GS's pixels (a line's end may differ by one pixel: the GS leaves its last pixel out).
// A slanted line is a smooth quad one pixel thick, not the GS's one-pixel staircase: it must cover every pixel the
// GS lit and, where it crosses between rows, at most the neighbour too (and its ends, as above).

// Issue 103 step 1: the frame queue holds a game frame's calls until its record, then hands them over whole (record,
// the frame's batches, the calls in order, end); reads and pictures shown from pages it writes end it early.
struct LogBackend final : GSRasterBackend
{
    std::vector<std::string> log;
    bool acceptNative = true;
    void Initialize(uint8_t *, uint32_t) override { log.push_back("init"); }
    void Reset() override { log.push_back("reset"); }
    void Submit(const GSPrimitiveBatch &b) override { log.push_back("submit" + std::to_string(b.state.context.frame.fbp)); }
    bool SubmitNative(const GSNativeDraw &) override { log.push_back(acceptNative ? "native" : "native-refused"); return acceptNative; }
    void EndGameFrame(const GSGameFrame &f) override { log.push_back("record" + std::to_string(f.id)); }
    void BeginCollectedFrame(const GSGameFrame &f, const std::vector<const GSNativeDraw *> &m) override
    {
        log.push_back("begin" + std::to_string(f.id) + "/" + std::to_string(m.size()));
    }
    void EndCollectedFrame() override { log.push_back("end"); }
    void LoadClut(const GSTex0Reg &, const GSTexClutReg &) override { log.push_back("clut"); }
    void BeginTransfer(const GSTransferCommand &) override { log.push_back("transfer"); }
    void UploadImage(const uint8_t *, uint32_t n) override { log.push_back("upload" + std::to_string(n)); }
    void Flush() override { log.push_back("flush"); }
    void TextureFlush() override { log.push_back("texflush"); }
    void Sync(GSSyncReason) override { log.push_back("sync"); }
    PresentationFrame Present(const GSPresentationRequest &) override { log.push_back("present"); return {}; }
    bool SubmitFieldScanout(const GSPresentationRequest &r) override
    {
        log.push_back("scanout" + std::to_string(r.vsyncTick) + (r.fieldTarget >= 0 ? "f" + std::to_string(r.fieldTarget) : ""));
        return true;
    }
    bool ClearFramebuffer(const GSContext &, uint32_t) override { log.push_back("clear"); return true; }
    uint32_t ConsumeLocalToHostBytes(uint8_t *, uint32_t) override { log.push_back("consume"); return 0; }
    uint32_t ReadVram(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) const override { const_cast<LogBackend *>(this)->log.push_back("read"); return 0; }
    void WriteVram(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) override { log.push_back("write"); }
    void SnapshotVram(std::vector<uint8_t> &) const override {}
    GSTransferSnapshot GetTransferSnapshot() const override { return {}; }
};

std::string joined(const std::vector<std::string> &v)
{
    std::string out;
    for (const auto &s : v) out += (out.empty() ? "" : ",") + s;
    return out;
}

void frameQueueChecks()
{
    auto inner = std::make_unique<LogBackend>();
    LogBackend *log = inner.get();
    auto queue = makeFrameQueueBackend(std::move(inner), false);   // held frames drawn inline: the log in call order
    const auto batch = [](uint32_t fbp) {
        GSPrimitiveBatch b{};
        b.state.context.frame.fbp = fbp;
        b.state.context.frame.fbw = 8;
        b.state.context.scissor = {0, 511, 0, 223};
        b.vertexCount = 3;
        return b;
    };
    GSGameFrame record;
    // no record yet: straight through
    queue->Submit(batch(0));
    CHECK(joined(log->log) == "submit0");
    log->log.clear();
    // the first record goes through; then the frame is held until the next record
    record.id = 1;
    queue->EndGameFrame(record);
    queue->Submit(batch(0x80));
    GSNativeDraw draw;
    draw.triangles.push_back(batch(0x80));
    draw.meshIndex.push_back({0, 1, 2});
    log->acceptNative = false;   // refused at replay: its triangles drawn then
    queue->SubmitNative(draw);
    const uint8_t bytes[16] = {};
    queue->UploadImage(bytes, sizeof(bytes));
    CHECK(joined(log->log) == "record1");
    record.id = 2;
    queue->EndGameFrame(record);
    CHECK(joined(log->log) == "record1,record2,begin2/1,submit128,native-refused,submit128,upload16,end");
    std::printf("frame queue: %s\n", joined(log->log).c_str());
    log->log.clear();
    log->acceptNative = true;
    // a picture shown from another buffer: shown at once, the frame stays held
    GSPresentationRequest show{};
    show.pmode = 1;                                        // circuit 1
    show.dispfb1 = (uint64_t(8) << 9);                     // FBP 0, FBW 8, CT32
    show.display1 = (uint64_t(2559) << 32) | (uint64_t(447) << 44) | (uint64_t(4) << 23);
    show.vsyncTick = 1;
    queue->Submit(batch(0x80));
    PresentationFrame out;
    queue->PresentInto(show, out);
    CHECK(joined(log->log) == "present");
    // ... from the buffer the held frame draws into: also at once (issue 103 A1 option 1: the window shows the last
    // finished picture; the frame stays held until its record), then a read: the held work first
    show.dispfb1 = (uint64_t(8) << 9) | 0x80u;
    queue->PresentInto(show, out);
    CHECK(joined(log->log) == "present,present");
    queue->Submit(batch(0x40));
    (void)queue->ReadVram(0, 0, 8, 0, 0);
    CHECK(joined(log->log) == "present,present,submit128,submit64,read");
    log->log.clear();
    // a read: the held work first
    queue->Submit(batch(0x40));
    (void)queue->ReadVram(0, 0, 8, 0, 0);
    CHECK(joined(log->log) == "submit64,read");
    log->log.clear();
    // fields pass without a record: collecting stops, calls go straight through again
    queue->Submit(batch(0x40));
    show.dispfb1 = (uint64_t(8) << 9);
    show.vsyncTick = 10;
    queue->PresentInto(show, out);
    queue->Submit(batch(0x40));
    CHECK(joined(log->log) == "submit64,present,submit64");
    std::printf("frame queue checks done\n");
}

// Issue 103 Addendum A1 option 1 (RT64-style): pictures pass straight through while a frame is collected (the
// window keeps the last finished picture); the frame's draws reach the renderer only after its record, on the
// queue's render thread; a picture waits only for a handed-over frame's writes to the shown buffer; a read releases
// everything in order. The stream as DW5 sends it: draws into a work buffer, the record, the copy into the shown
// buffer, the next frame's draws; a field's picture between any of them.
void frameQueueDisplayChecks(bool renderThread)
{
    std::printf("frame queue display checks, %s\n", renderThread ? "render thread" : "inline");
    auto inner = std::make_unique<LogBackend>();
    LogBackend *log = inner.get();
    auto queue = makeFrameQueueBackend(std::move(inner), renderThread);
    const auto batch = [](uint32_t fbp) {
        GSPrimitiveBatch b{};
        b.state.context.frame.fbp = fbp;
        b.state.context.frame.fbw = 8;
        b.state.context.scissor = {0, 511, 0, 223};
        b.vertexCount = 3;
        return b;
    };
    GSPresentationRequest show{};
    show.pmode = 1;                                        // circuit 1: FBP 0, FBW 8, CT32, 512 x 224
    show.dispfb1 = (uint64_t(8) << 9);
    show.display1 = (uint64_t(2559) << 32) | (uint64_t(447) << 44) | (uint64_t(4) << 23);
    PresentationFrame out;
    GSGameFrame record;
    record.id = 1;
    queue->EndGameFrame(record);                           // the first record: collecting from here
    queue->Submit(batch(0x80));                            // frame 2's draws (work buffer)
    show.vsyncTick = 1;
    queue->SubmitFieldScanout(show);                       // a field ends: its picture at once
    CHECK(joined(log->log) == "record1,scanout1");
    queue->Submit(batch(0));                               // the copy of frame 1 into the shown buffer
    show.vsyncTick = 2;
    show.fieldTarget = 1;                                  // the front end's stamp: the newest (held) copy's field
    show.fieldTargetAtRecord = 0;                          // ... and as of the last record
    queue->SubmitFieldScanout(show);                       // still at once: the held copy is not drawn early
    show.fieldTargetAtRecord = -1;
    show.fieldTarget = -1;
    queue->Submit(batch(0x80));
    show.vsyncTick = 3;
    queue->PresentInto(show, out);
    // every picture forwarded at once and in order, none of the held draws; the field of what the renderer has
    CHECK(joined(log->log) == "record1,scanout1,scanout2f0,present");
    std::printf("frame queue (display): before the record: %s\n", joined(log->log).c_str());
    record.id = 2;
    queue->EndGameFrame(record);                           // frame 2 handed over whole
    show.vsyncTick = 4;
    queue->SubmitFieldScanout(show);                       // must not show the shown buffer before the copy is drawn
    queue->Submit(batch(0x40));                            // frame 3, held
    (void)queue->ReadVram(0, 0, 8, 0, 0);                  // a read: everything first, in order
    std::vector<std::string> rest;
    size_t scanout = SIZE_MAX, copy = SIZE_MAX;
    for (size_t i = 0; i < log->log.size(); ++i)
    {
        if (log->log[i] == "scanout4") { scanout = i; continue; }
        if (log->log[i] == "submit0") copy = i;
        rest.push_back(log->log[i]);
    }
    std::printf("frame queue (display): after the record and a read: %s\n", joined(log->log).c_str());
    CHECK(joined(rest) == "record1,scanout1,scanout2f0,present,record2,begin2/0,submit128,submit0,submit128,end,submit64,read");
    CHECK(scanout != SIZE_MAX && copy != SIZE_MAX && scanout > copy);
    std::printf("frame queue display checks done\n");
}

// Issue 103 step 1: world-to-view from the game's screen matrix and a batch's projection
void worldFromRecordChecks()
{
    ps2x::native::Camera cam{420.0f, 210.0f, 2048.0f, 2048.0f, 16777215.0f, -2.5e8f};
    const float yaw = 0.3f, c = std::cos(yaw), sn = std::sin(yaw);
    const float V[3][4] = {{c, 0, -sn, 120.0f}, {0, 1, 0, -40.0f}, {sn, 0, c, 900.0f}};
    // screen rows: x = fx*Vx + cx*Vz, y = fy*Vy + cy*Vz, z = za*Vz + zb*w, w = Vz; column-major storage
    float rows[4][4];
    for (int k = 0; k < 4; ++k)
    {
        const float w = k == 3 ? 1.0f : 0.0f;
        rows[0][k] = cam.fx * V[0][k] + cam.cx * V[2][k];
        rows[1][k] = cam.fy * V[1][k] + cam.cy * V[2][k];
        rows[2][k] = cam.za * V[2][k] + cam.zb * w;
        rows[3][k] = V[2][k];
    }
    float screen[16];
    for (int col = 0; col < 4; ++col)
        for (int r = 0; r < 4; ++r) screen[4 * col + r] = rows[r][col];
    float out[3][4];
    CHECK(ps2x::gs::worldToViewFromScreenForTest(screen, cam, out));
    for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 4; ++k) CHECK(std::fabs(out[r][k] - V[r][k]) < 1e-2f * std::max(1.0f, std::fabs(V[r][k])));
    screen[0] *= 1.5f;   // a stretched view: not rigid
    CHECK(!ps2x::gs::worldToViewFromScreenForTest(screen, cam, out));
    std::printf("world from record checks done\n");
}
// A2 step 2: the camera's motion between two frames from pieces of ground seen in both
void motionChecks()
{
    using ps2x::native::WorldPiece;
    using ps2x::native::MotionResult;
    // a camera: view = R(yaw) * (world - eye); pieces at their own world offsets (model = translation)
    const auto camera = [](float yaw, float ex, float ey, float ez, float ox, float oy, float oz, uint64_t key) {
        const float c = std::cos(yaw), s = std::sin(yaw);
        const float R[3][3] = {{c, 0, -s}, {0, 1, 0}, {s, 0, c}};
        WorldPiece p{key, {}};
        const float o[3] = {ox - ex, oy - ey, oz - ez};
        for (int r = 0; r < 3; ++r)
        {
            for (int k = 0; k < 3; ++k) p.modelToView[r][k] = R[r][k] * 2.0f;   // the model's own scale: cancels
            p.modelToView[r][3] = R[r][0] * o[0] + R[r][1] * o[1] + R[r][2] * o[2];
        }
        return p;
    };
    // one world point, seen from both cameras
    const auto view = [](float yaw, float ex, float ey, float ez, const float w[3], float out[3]) {
        const float c = std::cos(yaw), s = std::sin(yaw), d[3] = {w[0] - ex, w[1] - ey, w[2] - ez};
        out[0] = c * d[0] - s * d[2]; out[1] = d[1]; out[2] = s * d[0] + c * d[2];
    };
    std::vector<WorldPiece> before{camera(0.10f, 100, -20, 300, 2000, 0, 4000, 11), camera(0.10f, 100, -20, 300, 2500, 0, 4100, 12)};
    std::vector<WorldPiece> now{camera(0.13f, 140, -20, 310, 2500, 0, 4100, 12), camera(0.13f, 140, -20, 310, 2000, 0, 4000, 11),
                                camera(0.13f, 140, -20, 310, 900, 0, 900, 13)};
    float m[3][4];
    CHECK(ps2x::native::frameMotion(before, now, m) == MotionResult::Found);
    const float w[3] = {2600.0f, -50.0f, 4300.0f};
    float a[3], b[3];
    view(0.10f, 100, -20, 300, w, a);
    view(0.13f, 140, -20, 310, w, b);
    for (int r = 0; r < 3; ++r)
    {
        const float moved = m[r][0] * a[0] + m[r][1] * a[1] + m[r][2] * a[2] + m[r][3];
        CHECK(std::fabs(moved - b[r]) < 0.05f);
    }
    // no piece in both frames; a piece that moved on its own (pieces disagree)
    CHECK(ps2x::native::frameMotion(before, {camera(0.13f, 140, -20, 310, 900, 0, 900, 13)}, m) == MotionResult::NoSharedPiece);
    std::vector<WorldPiece> moved = now;
    moved[1] = camera(0.13f, 140, -20, 310, 2050, 0, 4000, 11);
    CHECK(ps2x::native::frameMotion(before, moved, m) == MotionResult::Disagree);
    std::printf("motion checks done\n");
}

void lineChecks()
{
    ps2x::native::Scene::setPerPixelLighting(false);
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &) { return; }
    const uint32_t fbA = 0, fbB = 50;
    const auto prims = [&](uint32_t fb, bool native) {
        GSDrawState s = drawState(fb, 100);
        s.context.test = 0;   // no Z
        s.prim.iip = true;
        const auto submit = [&](GSPrimType type, std::initializer_list<StripVertex> v) {
            GSPrimitiveBatch p{};
            p.state = s;
            p.state.prim.type = type;
            p.vertexCount = uint8_t(v.size());
            size_t i = 0;
            for (const StripVertex &x : v) p.vertices[i++] = gsVertex(x);
            if (native) b.Submit(p); else oldSubmit(b, p);
        };
        submit(GS_PRIM_LINE, {{20, 30, 0, 200, 40, 40, 128}, {180, 30, 0, 200, 40, 40, 128}});      // across
        submit(GS_PRIM_LINE, {{40, 60, 0, 40, 200, 40, 128}, {40, 150, 0, 40, 200, 40, 128}});      // down
        submit(GS_PRIM_LINE, {{80, 60, 0, 40, 40, 200, 128}, {200, 170, 0, 200, 200, 40, 128}});    // slanted, two colours
        for (int k = 0; k < 5; ++k) submit(GS_PRIM_POINT, {{float(100 + 7 * k), 120.0f, 0, 255, 255, 255, 128}});
    };
    prims(fbA, false);
    prims(fbB, true);
    b.Flush();
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    const auto lit = [&](uint32_t page, uint32_t x, uint32_t y) {
        uint32_t w;
        std::memcpy(&w, mem.data() + 4u * ParallelGS::swizzle_PS2(x, y, page * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
        return (w & 0xFFFFFFu) != 0u;
    };
    // the slanted line's box: x 78..202, y 58..172 (the others lie outside it)
    const auto slanted = [](uint32_t x, uint32_t y) { return x >= 78 && x <= 202 && y >= 58 && y <= 172 && x > 45; };
    uint32_t axisA = 0, axisB = 0, axisBoth = 0, slantA = 0, slantB = 0, slantMissed = 0, slantFar = 0;
    for (uint32_t y = 0; y < 192; ++y)
        for (uint32_t x = 0; x < 256; ++x)
        {
            const bool a = lit(fbA, x, y), nb = lit(fbB, x, y);
            if (slanted(x, y))
            {
                slantA += a; slantB += nb; slantMissed += a && !nb;
                if (nb && !a && !(y > 0 && lit(fbA, x, y - 1)) && !lit(fbA, x, y + 1)) ++slantFar;
            }
            else { axisA += a; axisB += nb; axisBoth += a && nb; }
        }
    std::printf("lines and points: along an axis and points: paraLLEl-GS %u pixels, native %u, both %u; slanted: GS %u, "
                "native %u, GS pixels missed %u, native pixels not next to a GS pixel %u\n",
                axisA, axisB, axisBoth, slantA, slantB, slantMissed, slantFar);
    CHECK(axisA > 200u && slantA > 100u);
    CHECK(axisBoth == axisA);           // every pixel the GS lit
    CHECK(axisB <= axisA + 3u);         // and at most one more at each line's end
    CHECK(slantMissed == 0u);
    CHECK(slantFar <= 2u);              // only at its ends (the GS leaves its last pixel out)
}

// Issue 135 step 1, second half: a character run handed over in the compact form (one state, the mesh's own GS
// vertices and triangles) gives the same memory, colour and Z, as the same run as whole triangles.
void compactChecks()
{
    ps2x::native::Scene::setPerPixelLighting(false);
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &) { return; }
    const uint32_t fb[2] = {0u, 50u}, zb[2] = {100u, 150u};
    size_t triangles = 0;
    for (const bool list : {false, true})   // a strip, then separate triangles (the character program sends both)
    {
        std::vector<StripVertex> sv = strip();
        if (list) sv.pop_back();   // 6 vertices: two triangles
        for (StripVertex &x : sv) { x.a = 128; x.py += list ? 20.0f : 0.0f; }
        auto mesh = std::make_shared<ps2x::native::Batch>(*meshFor(sv));
        const float one = 1.0f;
        std::memcpy(&mesh->sentQ, &one, 4);
        mesh->sentAlpha = 128u;
        for (size_t i = 0; i < sv.size(); ++i)
        {
            const StripVertex &x = sv[i];
            ps2x::native::Batch::Sent sent{};
            std::memcpy(&sent.st[0], &x.s, 4);
            std::memcpy(&sent.st[1], &x.t, 4);
            sent.rgb[0] = x.r; sent.rgb[1] = x.g; sent.rgb[2] = x.b;
            sent.xyz[0] = uint32_t(std::lround((x.px + 2048.0f) * 16.0f));
            sent.xyz[1] = uint32_t(std::lround((x.py + 2048.0f) * 16.0f));
            sent.xyz[2] = (x.z / g_zdiv) << 4;
            sent.flags = uint16_t((uint32_t(x.fog) << 4) | (x.adc ? 0x8000u : 0u));
            mesh->sent.push_back(sent);
        }
        const uint64_t prim = (list ? 3u : 4u) | (1u << 3);   // Gouraud
        mesh->header[6] = uint64_t(sv.size()) | (1ull << 15) | (1ull << 46) | (prim << 47) | (3ull << 60);
        mesh->header[7] = 0x412ull;
        ps2x::native::prepareSent(*mesh);
        CHECK(mesh->gsVertices.size() == sv.size() && mesh->gsTriangles.size() == (list ? 2u : 4u));
        triangles += mesh->gsTriangles.size();
        for (int k = 0; k < 2; ++k)
        {
            GSNativeDraw draw;
            draw.mesh = mesh;
            draw.compact = true;
            draw.oneState = true;
            draw.state = drawState(fb[k], zb[k]);
            draw.state.prim.type = list ? GS_PRIM_TRIANGLE : GS_PRIM_TRISTRIP;
            if (k == 0) draw.expand();   // the whole triangles, as before
            CHECK(draw.compact == (k == 1) && draw.triangleCount() == mesh->gsTriangles.size());
            CHECK(b.SubmitNative(draw));
        }
    }
    b.Flush();
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    const auto word = [&](uint32_t page, uint32_t x, uint32_t y) {
        uint32_t w;
        std::memcpy(&w, mem.data() + 4u * ParallelGS::swizzle_PS2(x, y, page * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
        return w;
    };
    uint32_t drawn = 0, colourDiffers = 0, zDiffers = 0;
    for (uint32_t y = 0; y < 192; ++y)
        for (uint32_t x = 0; x < 256; ++x)
        {
            drawn += (word(fb[1], x, y) & 0xFFFFFFu) != 0u;
            colourDiffers += word(fb[0], x, y) != word(fb[1], x, y);
            zDiffers += word(zb[0], x, y) != word(zb[1], x, y);
        }
    std::printf("compact draws: %zu triangles, %u pixels drawn, colour differs in %u, Z in %u\n", triangles, drawn, colourDiffers, zDiffers);
    CHECK(drawn > 3000u);
    CHECK(colourDiffers == 0u && zDiffers == 0u);
}

// Issue 135 step 2: batches that follow one another with the same state and light take the first one's worked-out
// state (the join): the same memory as with the join off (PS2X_MESH_JOIN=0), untextured, with texels from VRAM, and
// lit per pixel with a change of light in the middle (those batches join too and keep their own light).
void joinChecks()
{
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    auto &n = ps2x::native::counters();
    for (int mode = 0; mode < 3; ++mode)   // 0 plain, 1 texels from VRAM, 2 lit per pixel
    {
        ps2x::native::Scene::setPerPixelLighting(mode == 2);
        GSVulkanBackend b;
        std::vector<uint8_t> vram(4u << 20);
        try { b.Initialize(vram.data(), uint32_t(vram.size())); }
        catch (const std::exception &) { return; }
        const uint32_t fb[2] = {0u, 50u}, zb[2] = {100u, 150u};
        const uint32_t tbp = 200u * 32u;
        if (mode == 1)
        {
            GSTransferCommand c{};
            c.bitbltbuf.dbp = tbp; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
            c.trxreg.rrw = 64; c.trxreg.rrh = 64; c.direction = 0;
            b.BeginTransfer(c);
            std::vector<uint32_t> texels(64 * 64);
            for (uint32_t y = 0; y < 64; ++y)
                for (uint32_t x = 0; x < 64; ++x)
                    texels[y * 64 + x] = (((x / 8 + y / 8) & 1) ? 0x802080F0u : 0x40F0A010u) ^ (x * 3u) ^ (y << 9);
            b.UploadImage(reinterpret_cast<const uint8_t *>(texels.data()), uint32_t(texels.size() * 4u));
        }
        // 6 batches of the strip, each a little lower; batches 3-5 with another light
        std::vector<std::shared_ptr<ps2x::native::Batch>> meshes;
        for (int k = 0; k < 6; ++k)
        {
            std::vector<StripVertex> sv = strip();
            for (StripVertex &x : sv) { x.a = 128; x.py += 6.0f * float(k); x.px += 3.0f * float(k); x.s = x.px / 160.0f; x.t = x.py / 96.0f; }
            auto mesh = std::make_shared<ps2x::native::Batch>(*meshFor(sv));
            mesh->light[0] = k < 3 ? 0.0f : 0.6f; mesh->light[1] = 0.0f; mesh->light[2] = k < 3 ? -1.0f : -0.8f;
            for (int ch = 0; ch < 3; ++ch) { mesh->lightColor[ch] = 150.0f; mesh->ambient[ch] = 60.0f; mesh->maxColor[ch] = 255.0f; }
            mesh->maxColor[3] = 128.0f;
            const float one = 1.0f;
            std::memcpy(&mesh->sentQ, &one, 4);
            mesh->sentAlpha = 128u;
            for (const StripVertex &x : sv)
            {
                ps2x::native::Batch::Sent sent{};
                std::memcpy(&sent.st[0], &x.s, 4);
                std::memcpy(&sent.st[1], &x.t, 4);
                sent.rgb[0] = x.r; sent.rgb[1] = x.g; sent.rgb[2] = x.b;
                sent.xyz[0] = uint32_t(std::lround((x.px + 2048.0f) * 16.0f));
                sent.xyz[1] = uint32_t(std::lround((x.py + 2048.0f) * 16.0f));
                sent.xyz[2] = (x.z / g_zdiv) << 4;
                sent.flags = uint16_t((uint32_t(x.fog) << 4) | (x.adc ? 0x8000u : 0u));
                mesh->sent.push_back(sent);
            }
            mesh->header[6] = uint64_t(sv.size()) | (1ull << 15) | (1ull << 46) | (uint64_t(4u | (1u << 3)) << 47) | (3ull << 60);
            mesh->header[7] = 0x412ull;
            ps2x::native::prepareSent(*mesh);
            meshes.push_back(mesh);
        }
        uint64_t joinedBy[2] = {};
        for (int k = 0; k < 2; ++k)   // buffer 0: join off; buffer 1: join on
        {
            ps2x::gs::NativeRenderer::setMeshJoin(k == 1);
            const uint64_t before = n.meshJoined.load();
            for (const auto &mesh : meshes)
            {
                GSNativeDraw draw;
                draw.mesh = mesh;
                draw.compact = true;
                draw.oneState = true;
                GSPrimitiveBatch p{};
                p.state = drawState(fb[k], zb[k]);
                if (mode == 1)
                {
                    p.state.prim.tme = true;
                    p.state.context.tex0.tbp0 = tbp; p.state.context.tex0.tbw = 1; p.state.context.tex0.psm = 0;
                    p.state.context.tex0.tw = 6; p.state.context.tex0.th = 6; p.state.context.tex0.tcc = 1;
                    p.state.textureWidth = 64; p.state.textureHeight = 64;
                }
                draw.state = p.state;
                CHECK(b.SubmitNative(draw));
            }
            joinedBy[k] = n.meshJoined.load() - before;
        }
        ps2x::gs::NativeRenderer::setMeshJoin(true);
        b.Flush();
        std::vector<uint8_t> mem;
        b.SnapshotVram(mem);
        const auto word = [&](uint32_t page, uint32_t x, uint32_t y) {
            uint32_t w;
            std::memcpy(&w, mem.data() + 4u * ParallelGS::swizzle_PS2(x, y, page * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
            return w;
        };
        uint32_t drawn = 0, colourDiffers = 0, zDiffers = 0;
        for (uint32_t y = 0; y < 192; ++y)
            for (uint32_t x = 0; x < 256; ++x)
            {
                drawn += (word(fb[1], x, y) & 0xFFFFFFu) != 0u;
                colourDiffers += word(fb[0], x, y) != word(fb[1], x, y);
                zDiffers += word(zb[0], x, y) != word(zb[1], x, y);
            }
        std::printf("joined batches (mode %d): %llu of 6 joined (off: %llu), %u pixels drawn, colour differs in %u, Z in %u\n", mode,
                    (unsigned long long)joinedBy[1], (unsigned long long)joinedBy[0], drawn, colourDiffers, zDiffers);
        CHECK(joinedBy[0] == 0u);
        CHECK(joinedBy[1] == 5u);   // every batch after the first (batch 3 has another light: it joins and keeps its own)
        CHECK(drawn > 3000u);
        CHECK(colourDiffers == 0u && zDiffers == 0u);
    }
    ps2x::native::Scene::setPerPixelLighting(false);
}

// Issue 135 step 5a: the draw vertices made with the batch (buildDrawVertices, on the VU1 thread in the game) and
// copied by the intake give the pixels of the vertices the intake works out itself.
void drawVertexChecks()
{
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    auto &n = ps2x::native::counters();
    for (int mode = 0; mode < 3; ++mode)   // 0 plain, 1 texels from VRAM, 2 lit per pixel
    {
        ps2x::native::Scene::setPerPixelLighting(mode == 2);
        GSVulkanBackend b;
        std::vector<uint8_t> vram(4u << 20);
        try { b.Initialize(vram.data(), uint32_t(vram.size())); }
        catch (const std::exception &) { return; }
        const uint32_t fb[2] = {0u, 50u}, zb[2] = {100u, 150u};
        const uint32_t tbp = 200u * 32u;
        if (mode == 1)
        {
            GSTransferCommand c{};
            c.bitbltbuf.dbp = tbp; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
            c.trxreg.rrw = 64; c.trxreg.rrh = 64; c.direction = 0;
            b.BeginTransfer(c);
            std::vector<uint32_t> texels(64 * 64);
            for (uint32_t y = 0; y < 64; ++y)
                for (uint32_t x = 0; x < 64; ++x)
                    texels[y * 64 + x] = (((x / 8 + y / 8) & 1) ? 0x802080F0u : 0x40F0A010u) ^ (x * 3u) ^ (y << 9);
            b.UploadImage(reinterpret_cast<const uint8_t *>(texels.data()), uint32_t(texels.size() * 4u));
        }
        // 6 batches of the strip, each a little lower; batches 3-5 with another light
        std::vector<std::shared_ptr<ps2x::native::Batch>> meshes;
        for (int k = 0; k < 6; ++k)
        {
            std::vector<StripVertex> sv = strip();
            for (StripVertex &x : sv) { x.a = 128; x.py += 6.0f * float(k); x.px += 3.0f * float(k); x.s = x.px / 160.0f; x.t = x.py / 96.0f; }
            auto mesh = std::make_shared<ps2x::native::Batch>(*meshFor(sv));
            mesh->light[0] = k < 3 ? 0.0f : 0.6f; mesh->light[1] = 0.0f; mesh->light[2] = k < 3 ? -1.0f : -0.8f;
            for (int ch = 0; ch < 3; ++ch) { mesh->lightColor[ch] = 150.0f; mesh->ambient[ch] = 60.0f; mesh->maxColor[ch] = 255.0f; }
            mesh->maxColor[3] = 128.0f;
            const float one = 1.0f;
            std::memcpy(&mesh->sentQ, &one, 4);
            mesh->sentAlpha = 128u;
            for (const StripVertex &x : sv)
            {
                ps2x::native::Batch::Sent sent{};
                std::memcpy(&sent.st[0], &x.s, 4);
                std::memcpy(&sent.st[1], &x.t, 4);
                sent.rgb[0] = x.r; sent.rgb[1] = x.g; sent.rgb[2] = x.b;
                sent.xyz[0] = uint32_t(std::lround((x.px + 2048.0f) * 16.0f));
                sent.xyz[1] = uint32_t(std::lround((x.py + 2048.0f) * 16.0f));
                sent.xyz[2] = (x.z / g_zdiv) << 4;
                sent.flags = uint16_t((uint32_t(x.fog) << 4) | (x.adc ? 0x8000u : 0u));
                mesh->sent.push_back(sent);
            }
            mesh->header[6] = uint64_t(sv.size()) | (1ull << 15) | (1ull << 46) | (uint64_t(4u | (1u << 3)) << 47) | (3ull << 60);
            mesh->header[7] = 0x412ull;
            ps2x::native::prepareSent(*mesh);
            meshes.push_back(mesh);
        }
        uint64_t copiedBy[2] = {};
        for (int k = 0; k < 2; ++k)   // buffer 0: worked out by the intake; buffer 1: copied
        {
            const uint64_t before = n.meshVertsCopied.load();
            for (const auto &mesh : meshes)
            {
                GSNativeDraw draw;
                draw.compact = true;
                draw.oneState = true;
                GSPrimitiveBatch p{};
                p.state = drawState(fb[k], zb[k]);
                if (mode == 1)
                {
                    p.state.prim.tme = true;
                    p.state.context.tex0.tbp0 = tbp; p.state.context.tex0.tbw = 1; p.state.context.tex0.psm = 0;
                    p.state.context.tex0.tw = 6; p.state.context.tex0.th = 6; p.state.context.tex0.tcc = 1;
                    p.state.textureWidth = 64; p.state.textureHeight = 64;
                }
                draw.state = p.state;
                auto own = std::make_shared<ps2x::native::Batch>(*mesh);
                own->drawVertices.clear();
                own->drawTarget = 0;
                if (k == 1)
                {
                    ps2x::native::noteDrawTarget(p.state.context.xyoffset.ofx, p.state.context.xyoffset.ofy, uint32_t(p.state.context.zbuf.psm & 15u) | 0x30u);
                    ps2x::native::forceDrawVertices(1);
                    ps2x::native::buildDrawVertices(*own);
                    ps2x::native::forceDrawVertices(-1);
                    CHECK(own->drawTarget != 0u && own->drawVertices.size() == own->vertices.size() && !own->drawBad);
                    draw.hasBound = true;
                    for (int a = 0; a < 2; ++a) { draw.boundLo[a] = own->drawLo[a]; draw.boundHi[a] = own->drawHi[a]; }
                }
                draw.mesh = own;
                CHECK(b.SubmitNative(draw));
            }
            copiedBy[k] = n.meshVertsCopied.load() - before;
        }
        ps2x::gs::NativeRenderer::setMeshJoin(true);
        b.Flush();
        std::vector<uint8_t> mem;
        b.SnapshotVram(mem);
        const auto word = [&](uint32_t page, uint32_t x, uint32_t y) {
            uint32_t w;
            std::memcpy(&w, mem.data() + 4u * ParallelGS::swizzle_PS2(x, y, page * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
            return w;
        };
        uint32_t drawn = 0, colourDiffers = 0, zDiffers = 0;
        for (uint32_t y = 0; y < 192; ++y)
            for (uint32_t x = 0; x < 256; ++x)
            {
                drawn += (word(fb[1], x, y) & 0xFFFFFFu) != 0u;
                colourDiffers += word(fb[0], x, y) != word(fb[1], x, y);
                zDiffers += word(zb[0], x, y) != word(zb[1], x, y);
            }
        std::printf("batch-made draw vertices (mode %d): %llu of 6 copied (without them: %llu), %u pixels drawn, colour differs in %u, Z in %u\n", mode,
                    (unsigned long long)copiedBy[1], (unsigned long long)copiedBy[0], drawn, colourDiffers, zDiffers);
        CHECK(copiedBy[0] == 0u);
        CHECK(copiedBy[1] >= 6u);   // (a draw taken again after the queue was drawn counts twice)
        CHECK(drawn > 3000u);
        CHECK(colourDiffers == 0u && zDiffers == 0u);
    }
    ps2x::native::Scene::setPerPixelLighting(false);
}

// Issue 135 step 3: a compact draw may take a part of its mesh (GSNativeDraw::triFirst/triCount, vtxFirst/vtxCount: a
// run of a packet's vertex tags). A mesh drawn in two parts gives the pixels of the mesh drawn whole, as a character
// (indexed) and as ground (whole triangles).
void partChecks()
{
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    for (int mode = 0; mode < 5; ++mode)   // 0 plain, 1 texels from VRAM, 2 lit per pixel; 3, 4: 0 and 1 as ground (lit ground takes
                                           // its colours from the mesh, which this fixture leaves empty)
    {
        ps2x::native::Scene::setPerPixelLighting(mode % 3 == 2);
        GSVulkanBackend b;
        std::vector<uint8_t> vram(4u << 20);
        try { b.Initialize(vram.data(), uint32_t(vram.size())); }
        catch (const std::exception &) { return; }
        const uint32_t fb[2] = {0u, 50u}, zb[2] = {100u, 150u};
        const uint32_t tbp = 200u * 32u;
        if (mode % 3 == 1)
        {
            GSTransferCommand c{};
            c.bitbltbuf.dbp = tbp; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
            c.trxreg.rrw = 64; c.trxreg.rrh = 64; c.direction = 0;
            b.BeginTransfer(c);
            std::vector<uint32_t> texels(64 * 64);
            for (uint32_t y = 0; y < 64; ++y)
                for (uint32_t x = 0; x < 64; ++x)
                    texels[y * 64 + x] = (((x / 8 + y / 8) & 1) ? 0x802080F0u : 0x40F0A010u) ^ (x * 3u) ^ (y << 9);
            b.UploadImage(reinterpret_cast<const uint8_t *>(texels.data()), uint32_t(texels.size() * 4u));
        }
        // 6 batches of the strip, each a little lower; batches 3-5 with another light
        std::vector<std::shared_ptr<ps2x::native::Batch>> meshes;
        for (int k = 0; k < 6; ++k)
        {
            std::vector<StripVertex> sv = strip();
            for (StripVertex &x : sv) { x.a = 128; x.py += 6.0f * float(k); x.px += 3.0f * float(k); x.s = x.px / 160.0f; x.t = x.py / 96.0f; }
            auto mesh = std::make_shared<ps2x::native::Batch>(*meshFor(sv));
            mesh->light[0] = k < 3 ? 0.0f : 0.6f; mesh->light[1] = 0.0f; mesh->light[2] = k < 3 ? -1.0f : -0.8f;
            for (int ch = 0; ch < 3; ++ch) { mesh->lightColor[ch] = 150.0f; mesh->ambient[ch] = 60.0f; mesh->maxColor[ch] = 255.0f; }
            mesh->maxColor[3] = 128.0f;
            const float one = 1.0f;
            std::memcpy(&mesh->sentQ, &one, 4);
            mesh->sentAlpha = 128u;
            for (const StripVertex &x : sv)
            {
                ps2x::native::Batch::Sent sent{};
                std::memcpy(&sent.st[0], &x.s, 4);
                std::memcpy(&sent.st[1], &x.t, 4);
                sent.rgb[0] = x.r; sent.rgb[1] = x.g; sent.rgb[2] = x.b;
                sent.xyz[0] = uint32_t(std::lround((x.px + 2048.0f) * 16.0f));
                sent.xyz[1] = uint32_t(std::lround((x.py + 2048.0f) * 16.0f));
                sent.xyz[2] = (x.z / g_zdiv) << 4;
                sent.flags = uint16_t((uint32_t(x.fog) << 4) | (x.adc ? 0x8000u : 0u));
                mesh->sent.push_back(sent);
            }
            mesh->header[6] = uint64_t(sv.size()) | (1ull << 15) | (1ull << 46) | (uint64_t(4u | (1u << 3)) << 47) | (3ull << 60);
            mesh->header[7] = 0x412ull;
            ps2x::native::prepareSent(*mesh);
            if (mode >= 3) mesh->kind = ps2x::native::Kind::Terrain;
            meshes.push_back(mesh);
        }
        size_t partDraws = 0;
        for (int k = 0; k < 2; ++k)   // buffer 0: whole; buffer 1: in two parts
        {
            for (const auto &mesh : meshes)
            {
                GSPrimitiveBatch p{};
                p.state = drawState(fb[k], zb[k]);
                if (mode % 3 == 1)
                {
                    p.state.prim.tme = true;
                    p.state.context.tex0.tbp0 = tbp; p.state.context.tex0.tbw = 1; p.state.context.tex0.psm = 0;
                    p.state.context.tex0.tw = 6; p.state.context.tex0.th = 6; p.state.context.tex0.tcc = 1;
                    p.state.textureWidth = 64; p.state.textureHeight = 64;
                }
                const size_t tris = mesh->gsTriangles.size(), half = tris / 2u;
                CHECK(tris >= 4u);
                for (int part = 0; part < (k ? 2 : 1); ++part)
                {
                    GSNativeDraw draw;
                    draw.mesh = mesh;
                    draw.compact = true;
                    draw.oneState = true;
                    draw.state = p.state;
                    if (k)
                    {
                        draw.triFirst = uint32_t(part ? half : 0u);
                        draw.triCount = uint32_t(part ? tris - half : half);
                        uint32_t lo = 0xFFFFu, hi = 0u;
                        for (size_t t = 0; t < draw.triCount; ++t)
                            for (uint16_t v : mesh->gsTriangles[draw.triFirst + t]) { lo = std::min<uint32_t>(lo, v); hi = std::max<uint32_t>(hi, v); }
                        draw.vtxFirst = lo;
                        draw.vtxCount = hi - lo + 1u;
                        CHECK(draw.triangleCount() == draw.triCount);
                        ++partDraws;
                    }
                    CHECK(b.SubmitNative(draw));
                }
            }
        }
        ps2x::gs::NativeRenderer::setMeshJoin(true);
        b.Flush();
        std::vector<uint8_t> mem;
        b.SnapshotVram(mem);
        const auto word = [&](uint32_t page, uint32_t x, uint32_t y) {
            uint32_t w;
            std::memcpy(&w, mem.data() + 4u * ParallelGS::swizzle_PS2(x, y, page * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
            return w;
        };
        uint32_t drawn = 0, colourDiffers = 0, zDiffers = 0;
        for (uint32_t y = 0; y < 192; ++y)
            for (uint32_t x = 0; x < 256; ++x)
            {
                drawn += (word(fb[1], x, y) & 0xFFFFFFu) != 0u;
                colourDiffers += word(fb[0], x, y) != word(fb[1], x, y);
                zDiffers += word(zb[0], x, y) != word(zb[1], x, y);
            }
        std::printf("meshes in parts (mode %d): %zu part draws, %u pixels drawn, colour differs in %u, Z in %u\n", mode, partDraws, drawn,
                    colourDiffers, zDiffers);
        CHECK(partDraws == 12u);
        CHECK(drawn > 3000u);
        CHECK(colourDiffers == 0u && zDiffers == 0u);
    }
    ps2x::native::Scene::setPerPixelLighting(false);
}

// Issue 135 step 9: the queue's vertices and indices uploaded once per flush into the renderer's long-lived buffers
// (NativeRenderer::setFlushBuffers(true)) give the same memory as a copy per run into Granite's pools (false): 300
// flushes (places are used again after the GPU finished with them), runs below and above the pools' 4 KB block
// (60 vertices), indexed (characters) and not (ground), drawn over each other with blending.
void flushBufferChecks()
{
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    ps2x::native::Scene::setPerPixelLighting(false);
    std::vector<uint8_t> result[2];
    uint64_t chunks[2] = {}, uploads[2] = {}, reused = 0;
    ps2x::gs::NativeRenderer::setFlushChunkBytes(64u << 10);   // small chunks: they fill and are used again often
    const uint64_t reused0 = ps2x::native::counters().flushChunks[2].load();
    for (int on = 0; on < 2; ++on)
    {
        ps2x::gs::NativeRenderer::setFlushBuffers(on == 1);
        const uint64_t chunks0 = ps2x::native::counters().flushChunks[0].load(), uploads0 = ps2x::native::counters().flushChunks[1].load();
        GSVulkanBackend b;
        std::vector<uint8_t> vram(4u << 20);
        try { b.Initialize(vram.data(), uint32_t(vram.size())); }
        catch (const std::exception &) { ps2x::gs::NativeRenderer::setFlushBuffers(true); ps2x::gs::NativeRenderer::setFlushChunkBytes(0); return; }
        const uint32_t fb = 0u, zb = 100u;
        const auto meshOf = [&](uint32_t count, int round, bool ground) {
            // a zigzag strip of `count` vertices across the picture, moved a little every round
            std::vector<StripVertex> sv;
            for (uint32_t i = 0; i < count; ++i)
            {
                StripVertex x{};
                x.px = 8.0f + 236.0f * float(i) / float(count) + float(round % 7);
                x.py = (i & 1u) ? 150.0f - float(round % 11) : 20.0f + float((i * 5u + uint32_t(round)) % 40u);
                x.z = 200000u + ((i * 7919u + uint32_t(round) * 131u) % 700000u);
                x.r = uint8_t(40 + (i * 37u + uint32_t(round) * 3u) % 200u); x.g = uint8_t(30 + (i * 11u) % 220u); x.b = uint8_t(20 + (i * 53u) % 230u);
                x.a = 100; x.q = 1; x.fog = 255; x.adc = i % 23u == 22u;
                sv.push_back(x);
            }
            auto mesh = std::make_shared<ps2x::native::Batch>(*meshFor(sv));
            mesh->light[2] = -1.0f;
            for (int ch = 0; ch < 3; ++ch) { mesh->lightColor[ch] = 150.0f; mesh->ambient[ch] = 60.0f; mesh->maxColor[ch] = 255.0f; }
            mesh->maxColor[3] = 128.0f;
            const float one = 1.0f;
            std::memcpy(&mesh->sentQ, &one, 4);
            mesh->sentAlpha = 100u;
            for (const StripVertex &x : sv)
            {
                ps2x::native::Batch::Sent sent{};
                std::memcpy(&sent.st[0], &x.s, 4);
                std::memcpy(&sent.st[1], &x.t, 4);
                sent.rgb[0] = x.r; sent.rgb[1] = x.g; sent.rgb[2] = x.b;
                sent.xyz[0] = uint32_t(std::lround((x.px + 2048.0f) * 16.0f));
                sent.xyz[1] = uint32_t(std::lround((x.py + 2048.0f) * 16.0f));
                sent.xyz[2] = (x.z / g_zdiv) << 4;
                sent.flags = uint16_t((uint32_t(x.fog) << 4) | (x.adc ? 0x8000u : 0u));
                mesh->sent.push_back(sent);
            }
            mesh->header[6] = uint64_t(sv.size()) | (1ull << 15) | (1ull << 46) | (uint64_t(4u | (1u << 3)) << 47) | (3ull << 60);
            mesh->header[7] = 0x412ull;
            ps2x::native::prepareSent(*mesh);
            if (ground) mesh->kind = ps2x::native::Kind::Terrain;
            return mesh;
        };
        const uint32_t sizes[6] = {7u, 59u, 61u, 150u, 30u, 240u};
        for (int round = 0; round < 300; ++round)
        {
            const int draws = 1 + round % 4;
            for (int k = 0; k < draws; ++k)
            {
                const auto mesh = meshOf(sizes[(round + k) % 6], round * 4 + k, (round + k) % 3 == 2);
                GSNativeDraw draw;
                draw.mesh = mesh;
                draw.compact = true;
                draw.oneState = true;
                draw.state = drawState(fb, zb);
                if (k == 2) draw.state.context.test = (1ull << 16) | (1ull << 17);   // ZTE, ZTST always   // (another pipeline state: another run in the same flush)
                CHECK(b.SubmitNative(draw));
            }
            b.Flush();
        }
        b.SnapshotVram(result[on]);
        chunks[on] = ps2x::native::counters().flushChunks[0].load() - chunks0;
        uploads[on] = ps2x::native::counters().flushChunks[1].load() - uploads0;
    }
    ps2x::gs::NativeRenderer::setFlushBuffers(true);
    ps2x::gs::NativeRenderer::setFlushChunkBytes(0);
    reused = ps2x::native::counters().flushChunks[2].load() - reused0;
    if (result[0].empty() || result[1].empty()) return;
    uint32_t drawn = 0, differs = 0;
    for (size_t i = 0; i + 4u <= result[0].size(); i += 4u)
    {
        uint32_t a, c;
        std::memcpy(&a, &result[0][i], 4);
        std::memcpy(&c, &result[1][i], 4);
        drawn += a != 0u;
        differs += a != c;
    }
    std::printf("flush buffers: 300 flushes, %u words drawn, %u differ; uploads %llu into %llu chunks, used again %llu times (per-run copies: %llu uploads)\n", drawn,
                differs, (unsigned long long)uploads[1], (unsigned long long)chunks[1], (unsigned long long)reused, (unsigned long long)uploads[0]);
    CHECK(drawn > 20000u);
    CHECK(differs == 0u);
    CHECK(uploads[0] == 0u && uploads[1] >= 300u);   // the long-lived buffers were used, and only when switched on
    CHECK(chunks[1] >= 2u && reused >= 20u);         // chunks filled and were used again from their start
}

// Issue 109 step 4b: plain triangles handed to the native renderer in runs give the same memory as one by one, with an
// upload into the frame buffer and state changes between them (each must end the run before it).
void plainRunChecks()
{
    ps2x::native::Scene::setPerPixelLighting(false);
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    const auto draw = [&](bool runs, std::vector<uint8_t> &mem, uint64_t &handed) {
        GSVulkanBackend::SetPlainRuns(runs);
        GSVulkanBackend b;
        std::vector<uint8_t> vram(4u << 20);
        try { b.Initialize(vram.data(), uint32_t(vram.size())); }
        catch (const std::exception &) { return false; }
        const uint64_t before = ps2x::native::counters().plainRuns.load();
        std::mt19937 rng(1094);
        GSDrawState s = drawState(0, 100);   // Z test GEQUAL with Z writes: the order shows
        s.prim.type = GS_PRIM_TRIANGLE;
        const auto tri = [&](const GSDrawState &st) {
            GSPrimitiveBatch p{};
            p.state = st;
            p.vertexCount = 3;
            for (int k = 0; k < 3; ++k)
                p.vertices[k] = gsVertex({float(rng() % 250u), float(rng() % 190u), uint32_t(rng() % 60000u),
                                          uint8_t(rng()), uint8_t(rng()), uint8_t(rng()), 128, 0, 0, 1, 0, false});
            b.Submit(p);
        };
        for (int i = 0; i < 200; ++i) tri(s);
        GSTransferCommand c{};   // an upload into the frame buffer between triangles
        c.direction = 0;
        c.bitbltbuf.dbp = 0; c.bitbltbuf.dbw = 4; c.bitbltbuf.dpsm = 0;
        c.trxpos.dsax = 60; c.trxpos.dsay = 40;
        c.trxreg.rrw = 64; c.trxreg.rrh = 32;
        b.BeginTransfer(c);
        std::vector<uint8_t> image(64u * 32u * 4u);
        for (uint8_t &x : image) x = uint8_t(rng());
        b.UploadImage(image.data(), uint32_t(image.size()));
        for (int i = 0; i < 200; ++i) tri(s);
        GSDrawState flat = s;   // another state
        flat.prim.iip = false;
        for (int i = 0; i < 150; ++i) tri(flat);
        for (int i = 0; i < 50; ++i) tri(s);
        b.Flush();
        b.SnapshotVram(mem);
        handed = ps2x::native::counters().plainRuns.load() - before;
        return true;
    };
    std::vector<uint8_t> single, runs;
    uint64_t handedSingle = 0, handedRuns = 0;
    const bool ok = draw(false, single, handedSingle) && draw(true, runs, handedRuns);
    GSVulkanBackend::SetPlainRuns(true);
    if (!ok) return;
    size_t differing = 0;
    for (size_t i = 0; i < single.size() && i < runs.size(); ++i) differing += single[i] != runs[i];
    std::printf("plain runs: 600 triangles, an upload and a state change: runs handed over %llu (one by one: %llu), "
                "bytes differing %zu\n", (unsigned long long)handedRuns, (unsigned long long)handedSingle, differing);
    CHECK(single.size() == runs.size() && differing == 0u);
    CHECK(handedSingle == 0u);
    CHECK(handedRuns >= 4u);   // before the upload, after it, the other state, the first state again
}

// Issue 135 step 6: an upload that overlaps only a picture record holding nothing (not valid, not newer than VRAM)
// does not have the queue drawn; an upload into a texture the waiting draws read still does. Memory as before
// (NativeRenderer::setUploadFlush(true): every overlapped record has the queue drawn, as before step 6).
void uploadQueueChecks()
{
    ps2x::native::Scene::setPerPixelLighting(false);
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    auto &n = ps2x::native::counters();
    const uint32_t emptyFb = 300u, emptyZ = 350u, tbp = 300u * 32u;
    const auto run = [&](bool asBefore, bool readsUpload, std::vector<uint8_t> &mem, uint64_t &queueDrawn, uint64_t &groups) {
        ps2x::gs::NativeRenderer::setUploadFlush(asBefore);
        GSVulkanBackend b;
        std::vector<uint8_t> vram(4u << 20);
        try { b.Initialize(vram.data(), uint32_t(vram.size())); }
        catch (const std::exception &) { return false; }
        std::mt19937 rng(1356);
        const auto upload = [&] {
            GSTransferCommand c{};
            c.direction = 0;
            c.bitbltbuf.dbp = tbp; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
            c.trxreg.rrw = 64; c.trxreg.rrh = 64;
            b.BeginTransfer(c);
            std::vector<uint8_t> image(64u * 64u * 4u);
            for (uint8_t &x : image) x = uint8_t(rng());
            b.UploadImage(image.data(), uint32_t(image.size()));
        };
        const auto tri = [&](const GSDrawState &st) {
            GSPrimitiveBatch p{};
            p.state = st;
            p.vertexCount = 3;
            for (int k = 0; k < 3; ++k)
                p.vertices[k] = gsVertex({float(rng() % 250u), float(rng() % 190u), uint32_t(rng() % 60000u),
                                          uint8_t(rng()), uint8_t(rng()), uint8_t(rng()), 128, float(rng() % 100u) / 100.0f,
                                          float(rng() % 100u) / 100.0f, 1, 0, false});
            b.Submit(p);
        };
        // a picture record over the texture's memory, then emptied by an upload into it (written back, read again
        // from VRAM when next drawn into: it holds nothing)
        GSDrawState other = drawState(emptyFb, emptyZ);
        other.prim.type = GS_PRIM_TRIANGLE;
        for (int i = 0; i < 5; ++i) tri(other);
        b.Flush();
        upload();
        GSDrawState st = drawState(0, 100);
        st.prim.type = GS_PRIM_TRIANGLE;
        if (readsUpload)
        {
            st.prim.tme = true;
            st.context.tex0.tbp0 = tbp; st.context.tex0.tbw = 1; st.context.tex0.psm = 0;
            st.context.tex0.tw = 6; st.context.tex0.th = 6; st.context.tex0.tcc = 1;
            st.textureWidth = 64; st.textureHeight = 64;
        }
        const uint64_t drawn0 = n.uploadOverlap[5].load(), groups0 = n.groups.load();
        for (int k = 0; k < 10; ++k)
        {
            for (int i = 0; i < 20; ++i) tri(st);
            upload();
        }
        for (int i = 0; i < 20; ++i) tri(st);
        b.Flush();
        queueDrawn = n.uploadOverlap[5].load() - drawn0;
        groups = n.groups.load() - groups0;
        b.SnapshotVram(mem);
        return true;
    };
    for (int reads = 0; reads < 2; ++reads)
    {
        std::vector<uint8_t> before, now;
        uint64_t drawnBefore = 0, drawnNow = 0, groupsBefore = 0, groupsNow = 0;
        const bool ok = run(true, reads != 0, before, drawnBefore, groupsBefore) && run(false, reads != 0, now, drawnNow, groupsNow);
        ps2x::gs::NativeRenderer::setUploadFlush(true);   // (the default for the checks after this one)
        if (!ok) return;
        size_t differing = 0;
        for (size_t i = 0; i < before.size() && i < now.size(); ++i) differing += before[i] != now[i];
        std::printf("uploads over an empty picture record (%s): queue drawn by an upload %llu times (as before: %llu), groups %llu (%llu), "
                    "bytes differing %zu\n", reads ? "into the texture the waiting draws read" : "elsewhere",
                    (unsigned long long)drawnNow, (unsigned long long)drawnBefore, (unsigned long long)groupsNow,
                    (unsigned long long)groupsBefore, differing);
        CHECK(before.size() == now.size() && differing == 0u);
        if (!reads)
        {
            CHECK(drawnBefore == 10u);
            CHECK(drawnNow == 0u);            // nothing there to save: the queue goes on
            CHECK(groupsNow < groupsBefore);
        }
        else
            CHECK(groupsNow >= 10u);          // the texture changes under the waiting draws: each upload ends the queue
    }
}

// Issue 103: the game's round blob shadow (black untextured fan, alpha fading to 0 at the rim, blended) is left out
// with SHADOWS on and drawn with SHADOWS off; a fan with colour, or without a transparent rim, is always drawn.
void blobShadowChecks()
{
    ps2x::native::Scene::setPerPixelLighting(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &) { return; }
    // white backgrounds, then the fans over them
    const auto fans = [&](uint32_t fb, bool shadows) {
        ps2x::native::Scene::setShadows(shadows);
        GSDrawState s = drawState(fb, 100);
        s.context.test = 0;
        s.prim.iip = true;
        GSPrimitiveBatch bg{};
        bg.state = s;
        bg.state.prim.type = GS_PRIM_SPRITE;
        bg.vertexCount = 2;
        bg.vertices[0] = gsVertex({0, 0, 0, 255, 255, 255, 128});
        bg.vertices[1] = gsVertex({256, 192, 0, 255, 255, 255, 128});
        b.Submit(bg);
        const auto fan = [&](float cx, uint8_t rgb, uint8_t rimAlpha) {
            GSPrimitiveBatch p{};
            p.state = s;
            p.state.prim.type = GS_PRIM_TRIFAN;
            p.state.prim.abe = true;
            p.state.context.alpha = 0x44;   // (Cs - Cd) * As + Cd
            p.vertexCount = 3;
            p.vertices[0] = gsVertex({cx, 96, 0, rgb, rgb, rgb, 100});
            p.vertices[1] = gsVertex({cx - 30, 80, 0, rgb, rgb, rgb, rimAlpha});
            p.vertices[2] = gsVertex({cx + 30, 80, 0, rgb, rgb, rgb, rimAlpha});
            b.Submit(p);
        };
        fan(50, 0, 0);      // the game's blob shadow
        fan(130, 90, 0);    // coloured: not a shadow
        fan(210, 0, 100);   // no transparent rim: not a shadow
    };
    fans(0, true);
    fans(50, false);
    b.Flush();
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    const auto dark = [&](uint32_t page, uint32_t x, uint32_t y) {
        uint32_t w;
        std::memcpy(&w, mem.data() + 4u * ParallelGS::swizzle_PS2(x, y, page * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
        return (w & 0xFFu) < 250u;
    };
    const auto darkIn = [&](uint32_t page, uint32_t x0, uint32_t x1) {
        uint32_t n = 0;
        for (uint32_t y = 80; y < 96; ++y)
            for (uint32_t x = x0; x < x1; ++x) n += dark(page, x, y);
        return n;
    };
    const uint32_t blobOn = darkIn(0, 20, 80), blobOff = darkIn(50, 20, 80);
    const uint32_t colourOn = darkIn(0, 100, 160), rimOn = darkIn(0, 180, 240);
    std::printf("blob shadows: SHADOWS on %u dark pixels, off %u; coloured fan %u, fan without a clear rim %u\n",
                blobOn, blobOff, colourOn, rimOn);
    CHECK(blobOn == 0u);
    CHECK(blobOff > 100u);
    CHECK(colourOn > 100u);
    CHECK(rimOn > 100u);
    ps2x::native::Scene::setShadows(false);
}

// Issue 142 (one depth): the game draws a far layer with its own camera, resets the depth (sprites that write Z 1
// everywhere, colour unchanged) and draws the near layer over it. With one depth a far-layer quad that is nearer
// than a near-layer quad stays in front; without, the near layer always wins (the game's picture). A plain draw
// (no decoded mesh) of the near layer takes the near layer's camera; the HUD (FST, the largest Z) is over all.
void oneDepthChecks()
{
    namespace n = ps2x::native;
    n::Scene::setPerPixelLighting(false);
    n::Scene::setAmbientOcclusion(false);
    n::Scene::setGlobalIllumination(false);
    n::Scene::setShadows(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &) { return; }
    const float farCam[2] = {-80.0f, 80.0f * 70000.0f}, nearCam[2] = {-250.0f, 250.0f * 17000.0f};
    // farDepth, nearDepth: the two layers' quads (green x 20..150, red x 100..230); plainDepth: a blue plain strip
    // of the near layer over x 60..120 (0: none)
    const auto frame = [&](uint32_t fb, float farDepth, float nearDepth, float plainDepth) {
        const uint32_t zbp = fb + 24u;
        GSDrawState s = drawState(fb, zbp);
        s.prim.iip = false;
        s.context.alpha = 0u;
        const auto sprite = [&](GSDrawState st, uint32_t z, uint8_t r, uint8_t g, uint8_t bl, float x0 = 0, float y0 = 0, float x1 = 256, float y1 = 192) {
            GSPrimitiveBatch p{};
            p.state = st;
            p.state.prim.type = GS_PRIM_SPRITE;
            p.vertexCount = 2;
            p.vertices[0] = gsVertex({x0, y0, z * g_zdiv, r, g, bl, 128});
            p.vertices[1] = gsVertex({x1, y1, z * g_zdiv, r, g, bl, 128});
            if (st.prim.fst) { p.vertices[0].u = x0 * 16.0f; p.vertices[0].v = y0 * 16.0f; p.vertices[1].u = x1 * 16.0f; p.vertices[1].v = y1 * 16.0f; }
            b.Submit(p);
        };
        GSDrawState always = s;
        always.context.test = (1ull << 16) | (1ull << 17);   // ZTE, ALWAYS
        sprite(always, 0u, 0, 0, 0);                         // the frame's clear
        const auto quad = [&](const float cam[2], float depth, float x0, float x1, uint8_t r, uint8_t g, uint8_t bl) {
            auto m = std::make_shared<n::Batch>();
            m->camera = {1000.0f, 1000.0f, 2048.0f, 2048.0f, cam[0], cam[1]};
            const float px[4] = {x0, x0, x1, x1}, py[4] = {40.0f, 150.0f, 40.0f, 150.0f};
            GSNativeDraw draw;
            GSVertex gv[4];
            for (int i = 0; i < 4; ++i)
            {
                n::Vertex mv{};
                mv.pos[0] = px[i] * depth / 1000.0f; mv.pos[1] = py[i] * depth / 1000.0f; mv.pos[2] = depth;
                mv.normal[2] = -1.0f;
                m->vertices.push_back(mv);
                gv[i] = gsVertex({px[i], py[i], 0u, r, g, bl, 128});
                gv[i].z = float(std::max(0.0, double(cam[0]) + double(cam[1]) / depth));
            }
            draw.mesh = m;
            const uint16_t tri[2][3] = {{0, 1, 2}, {2, 1, 3}};
            for (const auto &t : tri)
            {
                GSPrimitiveBatch p{};
                p.state = s;
                p.state.prim.type = GS_PRIM_TRIANGLE;
                p.vertexCount = 3;
                for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gv[t[i]];
                draw.triangles.push_back(p);
                draw.meshIndex.push_back({t[0], t[1], t[2]});
            }
            CHECK(b.SubmitNative(draw));
        };
        quad(farCam, farDepth, 20.0f, 150.0f, 0, 200, 0);
        {   // the reset: Z 1 everywhere, colour unchanged (blend 0x4a = Cd), the texture the picture itself
            GSDrawState r = always;
            r.prim.abe = true;
            r.prim.tme = true;
            r.prim.fst = true;
            r.context.alpha = 0x4a;
            r.context.tex0.tbp0 = fb * 32u; r.context.tex0.tbw = 4; r.context.tex0.psm = 0; r.context.tex0.tw = 8; r.context.tex0.th = 8;
            r.context.tex0.tcc = 1;
            for (int k = 0; k < 4; ++k) sprite(r, 1u, 128, 128, 128, 64.0f * float(k), 0, 64.0f * float(k + 1), 192);
        }
        quad(nearCam, nearDepth, 100.0f, 230.0f, 200, 0, 0);
        if (plainDepth > 0.0f)
        {
            GSPrimitiveBatch p{};
            p.state = s;
            p.state.prim.type = GS_PRIM_TRIANGLE;
            p.vertexCount = 3;
            const float px[4] = {60.0f, 60.0f, 120.0f, 120.0f}, py[4] = {60.0f, 130.0f, 60.0f, 130.0f};
            const uint16_t tri[2][3] = {{0, 1, 2}, {2, 1, 3}};
            for (const auto &t : tri)
            {
                for (int i = 0; i < 3; ++i)
                {
                    p.vertices[size_t(i)] = gsVertex({px[t[i]], py[t[i]], 0u, 0, 0, 200, 128});
                    p.vertices[size_t(i)].z = float(double(nearCam[0]) + double(nearCam[1]) / plainDepth);
                }
                b.Submit(p);
            }
        }
        GSDrawState hud = s;
        hud.prim.fst = true;
        sprite(hud, 60000u / g_zdiv, 250, 250, 250, 120.0f, 90.0f, 130.0f, 100.0f);   // the HUD: the largest Z
    };
    // (buffers 50 pages apart: colour 24 pages, then Z)
    n::Scene::setOneDepth(false);
    frame(0, 3000.0f, 6000.0f, 0.0f);       // the game's picture: the near layer over the far one
    n::Scene::setOneDepth(true);
    frame(50, 3000.0f, 6000.0f, 0.0f);      // the far quad is nearer: it stays in front
    frame(100, 8000.0f, 6000.0f, 0.0f);      // the near quad is nearer
    frame(150, 3000.0f, 6000.0f, 2000.0f);   // a plain near-layer draw in front of both
    frame(200, 3000.0f, 6000.0f, 5000.0f);  // ... between them: behind the far quad, in front of the near one
    frame(250, 30000.0f, 6000.0f, 0.0f);    // a far quad beyond the near layer's far plane (17000), behind the near quad
    n::Scene::setOneDepth(true);    // (the default since M3)
    b.Flush();
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    const auto at = [&](uint32_t page, uint32_t x, uint32_t y) {
        uint32_t w;
        std::memcpy(&w, mem.data() + 4u * ParallelGS::swizzle_PS2(x, y, page * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
        return w & 0xFFFFFFu;
    };
    const uint32_t green = 200u << 8, red = 200u, blue = 200u << 16, white = 250u | (250u << 8) | (250u << 16);
    std::printf("one depth: overlap pixel off %06x, far nearer %06x, near nearer %06x; plain in front %06x / %06x, between %06x / %06x; "
                "far beyond the near far plane %06x / %06x; hud %06x\n",
                at(0, 110, 60), at(50, 110, 60), at(100, 110, 60), at(150, 80, 100), at(150, 110, 100), at(200, 80, 100), at(200, 140, 100),
                at(250, 60, 60), at(250, 125, 60), at(50, 125, 95));
    CHECK(at(0, 110, 60) == red);                                    // off: the game's order
    CHECK(at(50, 110, 60) == green && at(50, 200, 60) == red && at(50, 60, 60) == green);
    CHECK(at(100, 110, 60) == red && at(100, 60, 60) == green);
    CHECK(at(150, 80, 100) == blue && at(150, 110, 100) == blue);
    CHECK(at(200, 80, 100) == green && at(200, 110, 100) == green);  // (x 60..120 lies on the far quad: hidden)
    CHECK(at(250, 60, 60) == green && at(250, 125, 60) == red);
    CHECK(at(50, 125, 95) == white && at(0, 125, 95) == white);
}

// Issue 101 M3 (SMAA): a white 3D triangle (STQ, so the 3D scene) with long shallow edges on black, then the HUD:
// a 2D (FST) box and a 2D triangle; before the HUD an additive 2D sprite (an effect of the scene, not the HUD's
// start). The native picture is drawn at paraLLEl-GS's sample grid (at least 2x2 per PS2
// pixel) and averaged when written back, so with it OFF an edge pixel holds one of the 4-sample steps (0, 1/4, 1/2,
// 3/4, 1). With ANTI-ALIASING SMAA the 3D edges get values between those steps (long gradients along the stair
// steps), only next to the edges; the HUD drawn after the scene, alpha, and a buffer with only 2D draws (a menu) stay
// exactly as with it OFF. OFF is also checked against the same draws with the HUD in a group of its own (the split
// that SMAA makes changes no pixel by itself).
// Issue 111 (bloom): frame A: a dark scene in 3D, an additive 2D sprite (Cs*As+Cd, grey 230, as the battle's glows)
// and the HUD (a white 2D box); frame B: the scene with a bright 3D quad (grey 230), no additive draw, and the HUD.
// With BLOOM MEDIUM, A's pixels 8 PS2 pixels outside the additive sprite get brighter (the glow), the HUD box is the
// same, B is the same as with OFF (bright 3D does not glow); OFF runs no bloom pass.
void bloomChecks()
{
    ps2x::native::Scene::setPerPixelLighting(false);
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    ps2x::native::Scene::setAntiAliasing(0);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &) { return; }
    const uint32_t aOff = 0, aOn = 50, bOff = 100, bOn = 150;   // (Z at page 200, unused)
    const auto frame = [&](uint32_t fb, int bloom, bool additive) {
        ps2x::native::Scene::setBloom(bloom);
        GSDrawState s = drawState(fb, 200);
        s.context.test = 0;   // no Z
        s.prim.iip = true;
        const auto submit = [&](GSPrimType type, bool fst, std::initializer_list<StripVertex> v) {
            GSPrimitiveBatch p{};
            p.state = s;
            p.state.prim.type = type;
            p.state.prim.fst = fst;
            p.vertexCount = uint8_t(v.size());
            size_t i = 0;
            for (const StripVertex &x : v) p.vertices[i++] = gsVertex(x);
            b.Submit(p);
        };
        submit(GS_PRIM_SPRITE, false, {{0, 0, 0, 40, 40, 40, 128}, {256, 192, 0, 40, 40, 40, 128}});   // the background
        // the scene in 3D (STQ): a dark triangle on the left
        submit(GS_PRIM_TRIANGLE, false, {{10, 10, 0, 60, 60, 60, 128}, {120, 30, 0, 60, 60, 60, 128}, {10, 130, 0, 60, 60, 60, 128}});
        if (!additive)   // a bright 3D quad (two triangles), x 150..170, y 80..100
        {
            submit(GS_PRIM_TRIANGLE, false, {{150, 80, 0, 230, 230, 230, 128}, {170, 80, 0, 230, 230, 230, 128}, {150, 100, 0, 230, 230, 230, 128}});
            submit(GS_PRIM_TRIANGLE, false, {{170, 80, 0, 230, 230, 230, 128}, {170, 100, 0, 230, 230, 230, 128}, {150, 100, 0, 230, 230, 230, 128}});
        }
        else   // the effect: an additive FST sprite at the same place
        {
            GSDrawState e = s;
            s.prim.abe = true;
            s.context.alpha = 0u | (2u << 2) | (0u << 4) | (1u << 6);
            submit(GS_PRIM_SPRITE, true, {{150, 80, 0, 230, 230, 230, 128}, {170, 100, 0, 230, 230, 230, 128}});
            s = e;
        }
        // the HUD (2D): a white box, away from the effect
        submit(GS_PRIM_SPRITE, true, {{200, 150, 0, 255, 255, 255, 128}, {240, 180, 0, 255, 255, 255, 128}});
        if (additive)   // after the HUD started: an additive 3D triangle (DW5's minimap dots): no glow
        {
            GSDrawState e = s;
            s.prim.abe = true;
            s.context.alpha = 0u | (2u << 2) | (0u << 4) | (1u << 6);
            submit(GS_PRIM_TRIANGLE, false, {{20, 150, 0, 230, 230, 230, 128}, {60, 150, 0, 230, 230, 230, 128}, {20, 185, 0, 230, 230, 230, 128}});
            s = e;
        }
    };
    const uint64_t passes0 = ps2x::native::counters().bloomPasses.load();
    frame(aOff, 0, true);
    frame(bOff, 0, false);
    b.Flush();
    const uint64_t passesOff = ps2x::native::counters().bloomPasses.load();
    frame(aOn, 2, true);
    b.Flush();
    const uint64_t passesA = ps2x::native::counters().bloomPasses.load();
    frame(bOn, 2, false);
    b.Flush();
    const uint64_t passesB = ps2x::native::counters().bloomPasses.load();
    ps2x::native::Scene::setBloom(0);
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    const auto px = [&](uint32_t page, int x, int y) {
        uint32_t w;
        std::memcpy(&w, mem.data() + 4u * ParallelGS::swizzle_PS2(uint32_t(x), uint32_t(y), page * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
        return w;
    };
    // 8 PS2 pixels outside the sprite (x 150..169, y 80..99), on each side
    const int ring[4][2] = {{141, 90}, {177, 90}, {160, 71}, {160, 107}};
    uint32_t brighter = 0;
    int glowMin = 255;
    for (const auto &q : ring)
    {
        const int g = int(px(aOn, q[0], q[1]) & 0xFFu) - int(px(aOff, q[0], q[1]) & 0xFFu);
        brighter += g > 0;
        glowMin = std::min(glowMin, g);
    }
    uint32_t afterHudChanged = 0;   // around the additive triangle drawn after the HUD
    for (const auto &q : {std::array<int, 2>{12, 160}, std::array<int, 2>{30, 142}, std::array<int, 2>{40, 175}})
        afterHudChanged += px(aOn, q[0], q[1]) != px(aOff, q[0], q[1]);
    uint32_t hudChanged = 0, bChanged = 0, alphaChanged = 0;
    for (int y = 0; y < 192; ++y)
        for (int x = 0; x < 256; ++x)
        {
            if (x >= 200 && x < 240 && y >= 150 && y < 180) hudChanged += px(aOn, x, y) != px(aOff, x, y);
            bChanged += px(bOn, x, y) != px(bOff, x, y);
            alphaChanged += (px(aOn, x, y) >> 24) != (px(aOff, x, y) >> 24);
        }
    std::printf("bloom: 8 px outside the additive sprite %u/4 brighter (least %+d); HUD box %u pixels changed; around "
                "additive 3D after the HUD %u/3 changed; bright 3D without an additive draw %u pixels changed; alpha %u "
                "changed; passes OFF %llu, with the effect %llu, without %llu\n", brighter, glowMin, hudChanged,
                afterHudChanged, bChanged, alphaChanged,
                (unsigned long long)(passesOff - passes0), (unsigned long long)(passesA - passesOff),
                (unsigned long long)(passesB - passesA));
    CHECK(brighter == 4u);
    CHECK(hudChanged == 0u);
    CHECK(afterHudChanged == 0u);
    CHECK(bChanged == 0u);
    CHECK(alphaChanged == 0u);
    CHECK(passesOff == passes0);
    CHECK(passesA - passesOff == 1u);
    CHECK(passesB == passesA);
}

void smaaChecks()
{
    ps2x::native::Scene::setPerPixelLighting(false);
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &) { return; }
    const uint32_t fbOff = 0, fbOn = 50, fbSplit = 100, fb2D = 150, fb2DOff = 250, fbTaa = 300;   // (Z at page 200, unused)
    const auto frame = [&](uint32_t fb, int aa, bool split, bool scene3D) {
        ps2x::native::Scene::setAntiAliasing(aa);
        GSDrawState s = drawState(fb, 200);
        s.context.test = 0;   // no Z
        s.prim.iip = true;
        const auto submit = [&](GSPrimType type, bool fst, std::initializer_list<StripVertex> v) {
            GSPrimitiveBatch p{};
            p.state = s;
            p.state.prim.type = type;
            p.state.prim.fst = fst;
            p.vertexCount = uint8_t(v.size());
            size_t i = 0;
            for (const StripVertex &x : v) p.vertices[i++] = gsVertex(x);
            b.Submit(p);
        };
        submit(GS_PRIM_SPRITE, false, {{0, 0, 0, 0, 0, 0, 128}, {256, 192, 0, 0, 0, 0, 128}});   // the background
        // the scene: shallow edges (long stair steps), 3D (STQ) or, for the menu buffer, 2D (FST)
        submit(GS_PRIM_TRIANGLE, !scene3D, {{20, 20, 0, 255, 255, 255, 128}, {240, 60, 0, 255, 255, 255, 128},
                                            {20, 170, 0, 255, 255, 255, 128}});
        // an effect of the scene in 2D: an additive (Cs * As + Cd) FST sprite, as the battle's glows before the HUD
        {
            GSDrawState e = s;
            s.prim.abe = true;
            s.context.alpha = 0u | (2u << 2) | (0u << 4) | (1u << 6);
            submit(GS_PRIM_SPRITE, true, {{200, 100, 0, 64, 64, 64, 128}, {216, 116, 0, 64, 64, 64, 128}});
            s = e;
        }
        if (split) b.Flush();
        // the HUD over it (2D): a box and a triangle, away from the scene's edges
        submit(GS_PRIM_SPRITE, true, {{200, 150, 0, 255, 255, 255, 128}, {240, 180, 0, 255, 255, 255, 128}});
        submit(GS_PRIM_TRIANGLE, true, {{120, 160, 0, 255, 255, 255, 128}, {195, 166, 0, 255, 255, 255, 128},
                                        {120, 190, 0, 255, 255, 255, 128}});
    };
    const uint64_t passesBefore = ps2x::native::counters().aaPasses.load();
    frame(fbOff, 0, false, true);
    frame(fbSplit, 0, true, true);
    frame(fb2DOff, 0, false, false);
    b.Flush();
    const uint64_t passesOff = ps2x::native::counters().aaPasses.load();
    frame(fbOn, 1, false, true);
    frame(fb2D, 1, false, false);
    b.Flush();
    // TAA (value 2) fires at the same point: once for the frame, not at the additive 2D sprite before the HUD
    const uint64_t taaBefore = ps2x::native::counters().taaPasses.load();
    frame(fbTaa, 2, false, true);
    b.Flush();
    const uint64_t taaRuns = ps2x::native::counters().taaPasses.load() - taaBefore;
    ps2x::native::Scene::setAntiAliasing(0);
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    const auto px = [&](uint32_t page, int x, int y) {
        uint32_t w;
        std::memcpy(&w, mem.data() + 4u * ParallelGS::swizzle_PS2(uint32_t(x), uint32_t(y), page * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
        return w;
    };
    // a red value more than 8 away from every 4-sample step
    const auto between = [](uint32_t w) {
        const int r = int(w & 0xFFu);
        for (int step : {0, 64, 128, 191, 255})
            if (std::abs(r - step) <= 8) return false;
        return true;
    };
    // the OFF picture's edges: pixels with a 4-neighbour of another value
    const auto nearEdge = [&](int x, int y) {
        for (int dy = -2; dy <= 2; ++dy)
            for (int dx = -2; dx <= 2; ++dx)
            {
                const int ex = x + dx, ey = y + dy;
                if (ex < 1 || ey < 1 || ex > 254 || ey > 190) continue;
                const uint32_t c = px(fbOff, ex, ey) & 0xFFFFFFu;
                if ((px(fbOff, ex + 1, ey) & 0xFFFFFFu) != c || (px(fbOff, ex, ey + 1) & 0xFFFFFFu) != c) return true;
            }
        return false;
    };
    uint32_t splitDiff = 0, offBetween = 0, onBetween = 0, onChanged = 0, onFar = 0, hudChanged = 0, alphaChanged = 0,
             menuChanged = 0;
    for (int y = 0; y < 192; ++y)
        for (int x = 0; x < 256; ++x)
        {
            const uint32_t off = px(fbOff, x, y), on = px(fbOn, x, y);
            splitDiff += off != px(fbSplit, x, y);
            offBetween += between(off);
            onBetween += between(on);
            menuChanged += px(fb2D, x, y) != px(fb2DOff, x, y);
            alphaChanged += (on >> 24) != (off >> 24);
            if (on != off)
            {
                ++onChanged;
                if (y >= 145 && x >= 115) ++hudChanged;   // the HUD's area (the scene's edge there ends at x 70)
                else if (!nearEdge(x, y)) ++onFar;
            }
        }
    const uint64_t passes = ps2x::native::counters().aaPasses.load();
    std::printf("smaa: OFF vs OFF with the HUD in its own group: %u pixels differ; values between the 4-sample steps: "
                "OFF %u, SMAA %u; SMAA changed %u pixels (far from an edge %u, in the HUD %u, alpha %u); 2D-only buffer "
                "changed %u; passes OFF %llu, SMAA %llu\n",
                splitDiff, offBetween, onBetween, onChanged, onFar, hudChanged, alphaChanged, menuChanged,
                (unsigned long long)(passesOff - passesBefore), (unsigned long long)(passes - passesOff));
    CHECK(splitDiff == 0u);
    CHECK(offBetween == 0u);
    CHECK(onBetween >= 100u);       // both long edges smoothed
    CHECK(onFar == 0u);
    CHECK(hudChanged == 0u);
    CHECK(alphaChanged == 0u);
    CHECK(menuChanged == 0u);
    CHECK(passesOff == passesBefore);
    CHECK(taaRuns == 1u);              // TAA: once, at the HUD
    CHECK(passes - passesOff == 1u);   // once, before the HUD (not at the additive effect); not for the 2D-only buffer
}
// Issue 101 M3 step 2 (TAA): frames of a grey 3D background (an STQ sprite), a white 3D triangle with long shallow
// edges and a 2D (FST) HUD box. With ANTI-ALIASING TAA:
// - a still scene converges: after 24 frames its edges are closer to the triangle's true coverage of each pixel than
//   the OFF picture's (mean difference over the pixels near its edges, each at the pixel placement that suits it best:
//   the test's pictures are drawn at 2x2 per PS2 pixel and averaged, so OFF is smoothed already),
//   one frame differs from the one before by at most a sixteenth of the edge's contrast (the blend factor) plus
//   rounding, and away from the edges (more than 2 pixels) and in the HUD the picture is exactly the OFF one;
// - an edge moving 3 pixels a frame (no motion known: the clamp alone) leaves no trail: more than 2 pixels from the
//   OFF picture's edges the picture equals the OFF one within 2;
// - alpha is never changed; one resolve per frame, before the HUD. OFF draws exactly the same picture before and
//   after TAA was on, and runs no resolve.
void taaChecks()
{
    ps2x::native::Scene::setPerPixelLighting(false);
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &) { return; }
    const uint32_t fbOffFirst = 0, fbOff = 50, fbStill = 100, fbMove = 150, fbMoveOff = 200;
    const float tri[3][2] = {{20, 20}, {120, 60}, {20, 170}};
    const auto frame = [&](uint32_t fb, int aa, float dx) {
        ps2x::native::Scene::setAntiAliasing(aa);
        GSDrawState s = drawState(fb, 300);
        s.context.test = 0;   // no Z
        s.prim.iip = true;
        const auto submit = [&](GSPrimType type, bool fst, std::initializer_list<StripVertex> v) {
            GSPrimitiveBatch p{};
            p.state = s;
            p.state.prim.type = type;
            p.state.prim.fst = fst;
            p.vertexCount = uint8_t(v.size());
            size_t i = 0;
            for (const StripVertex &x : v) p.vertices[i++] = gsVertex(x);
            b.Submit(p);
        };
        submit(GS_PRIM_SPRITE, false, {{0, 0, 0, 40, 40, 40, 128}, {256, 192, 0, 40, 40, 40, 128}});
        submit(GS_PRIM_TRIANGLE, false, {{tri[0][0] + dx, tri[0][1], 0, 255, 255, 255, 128},
                                         {tri[1][0] + dx, tri[1][1], 0, 255, 255, 255, 128},
                                         {tri[2][0] + dx, tri[2][1], 0, 255, 255, 255, 128}});
        submit(GS_PRIM_SPRITE, true, {{200, 150, 0, 255, 200, 0, 128}, {240, 180, 0, 255, 200, 0, 128}});   // the HUD
        b.Flush();
    };
    std::vector<uint8_t> mem;
    const auto picture = [&](uint32_t page) {
        b.SnapshotVram(mem);
        std::vector<uint32_t> out(256u * 192u);
        for (uint32_t y = 0; y < 192; ++y)
            for (uint32_t x = 0; x < 256; ++x)
                std::memcpy(&out[y * 256u + x], mem.data() + 4u * ParallelGS::swizzle_PS2(x, y, page * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
        return out;
    };
    const auto channelDiff = [](uint32_t a, uint32_t c) {
        int d = 0;
        for (int k = 0; k < 24; k += 8) d = std::max(d, std::abs(int((a >> k) & 0xFFu) - int((c >> k) & 0xFFu)));
        return d;
    };
    // within 2 pixels (either way) of a pixel whose right or lower neighbour differs in the given picture
    const auto nearEdge = [](const std::vector<uint32_t> &p, int x, int y) {
        for (int ey = std::max(0, y - 2); ey <= std::min(190, y + 2); ++ey)
            for (int ex = std::max(0, x - 2); ex <= std::min(254, x + 2); ++ex)
            {
                const uint32_t c = p[size_t(ey) * 256u + size_t(ex)] & 0xFFFFFFu;
                if ((p[size_t(ey) * 256u + size_t(ex) + 1u] & 0xFFFFFFu) != c || (p[size_t(ey + 1) * 256u + size_t(ex)] & 0xFFFFFFu) != c)
                    return true;
            }
        return false;
    };
    auto &n = ps2x::native::counters();

    const uint64_t passes0 = n.taaPasses.load();
    frame(fbOffFirst, 0, 0.0f);   // OFF before TAA was ever on
    const std::vector<uint32_t> offFirst = picture(fbOffFirst);
    // a still scene, 24 frames
    const uint64_t passes1 = n.taaPasses.load();
    std::vector<uint32_t> stillBefore;
    for (int f = 0; f < 24; ++f)
    {
        frame(fbStill, 2, 0.0f);
        if (f == 22) stillBefore = picture(fbStill);
    }
    const std::vector<uint32_t> still = picture(fbStill);
    const uint64_t passesStill = n.taaPasses.load() - passes1;
    // a moving edge, 16 frames of 3 pixels
    for (int f = 0; f < 16; ++f) frame(fbMove, 2, float(3 * f));
    const std::vector<uint32_t> moving = picture(fbMove);
    // OFF after TAA was on: the still frame and the moving one's last frame
    const uint64_t passes2 = n.taaPasses.load();
    frame(fbOff, 0, 0.0f);
    frame(fbOff, 0, 0.0f);
    frame(fbMoveOff, 0, 45.0f);
    const uint64_t passesOff = (n.taaPasses.load() - passes2) + (passes1 - passes0);
    const std::vector<uint32_t> off = picture(fbOff), moveOff = picture(fbMoveOff);

    // the triangle's true coverage of the pixel box centred at (x + ox, y + oy) (16 x 16 points), as 40 .. 255
    const auto inside = [&](float px, float py) {
        float sgn = 0.0f;
        for (int k = 0; k < 3; ++k)
        {
            const float *a = tri[k], *c = tri[(k + 1) % 3];
            const float e = (c[0] - a[0]) * (py - a[1]) - (c[1] - a[1]) * (px - a[0]);
            if (e != 0.0f && sgn != 0.0f && (e > 0.0f) != (sgn > 0.0f)) return false;
            if (e != 0.0f) sgn = e;
        }
        return true;
    };
    const auto ideal = [&](int x, int y, float ox, float oy) {
        int hits = 0;
        for (int j = 0; j < 16; ++j)
            for (int i = 0; i < 16; ++i)
                hits += inside(float(x) + ox - 0.5f + (float(i) + 0.5f) / 16.0f, float(y) + oy - 0.5f + (float(j) + 0.5f) / 16.0f);
        return 40.0f + 215.0f * float(hits) / 256.0f;
    };
    std::vector<std::pair<int, int>> edge;   // the triangle's edge pixels (near an OFF edge, not the HUD's)
    for (int y = 0; y < 192; ++y)
        for (int x = 0; x < 150; ++x)
            if (nearEdge(off, x, y)) edge.emplace_back(x, y);
    // each picture at the pixel placement (eighths of a pixel) that suits it best
    const auto coverageError = [&](const std::vector<uint32_t> &p, double &bestOx, double &bestOy) {
        double best = 1e30;
        for (int oy = -4; oy <= 4; ++oy)
            for (int ox = -4; ox <= 4; ++ox)
            {
                double e = 0.0;
                for (const auto &[x, y] : edge) e += std::fabs(double(p[size_t(y) * 256u + size_t(x)] & 0xFFu) - ideal(x, y, ox / 8.0f, oy / 8.0f));
                e /= double(std::max<size_t>(edge.size(), 1));
                if (e < best) { best = e; bestOx = ox / 8.0; bestOy = oy / 8.0; }
            }
        return best;
    };
    double offOx = 0, offOy = 0, taaOx = 0, taaOy = 0;
    const double offError = coverageError(off, offOx, offOy), taaError = coverageError(still, taaOx, taaOy);

    uint32_t offChanged = 0, stillFar = 0, stillHud = 0, alphaChanged = 0, moveFar = 0;
    int stillStep = 0, moveFarMax = 0;
    for (int y = 0; y < 192; ++y)
        for (int x = 0; x < 256; ++x)
        {
            const size_t i = size_t(y) * 256u + size_t(x);
            offChanged += off[i] != offFirst[i];
            stillStep = std::max(stillStep, channelDiff(still[i], stillBefore[i]));
            alphaChanged += (still[i] >> 24) != (off[i] >> 24) || (moving[i] >> 24) != (moveOff[i] >> 24);
            const bool hud = x >= 200 && x < 240 && y >= 150 && y < 180;
            if (hud) stillHud += still[i] != off[i];
            else if (!nearEdge(off, x, y)) stillFar += still[i] != off[i];
            if (!nearEdge(moveOff, x, y))
            {
                const int d = channelDiff(moving[i], moveOff[i]);
                moveFarMax = std::max(moveFarMax, d);
                moveFar += d > 2;
            }
        }
    std::printf("taa: OFF before and after TAA differs at %u pixels; still scene: edge pixels %zu, mean difference from the true "
                "coverage OFF %.2f (pixel placement %.3f, %.3f), TAA %.2f (%.3f, %.3f); largest change in the last frame %d, changed far "
                "from an edge %u, HUD pixels changed %u; moving edge: pixels more than 2 from an edge off by more than 2: %u "
                "(largest %d); alpha changed %u; resolves still %llu, OFF %llu\n",
                offChanged, edge.size(), offError, offOx, offOy, taaError, taaOx, taaOy, stillStep, stillFar, stillHud, moveFar, moveFarMax,
                alphaChanged, (unsigned long long)passesStill, (unsigned long long)passesOff);
    CHECK(offChanged == 0u);
    CHECK(edge.size() >= 200u);
    CHECK(taaError < offError);            // smoother: nearer the true coverage than without TAA
    CHECK(stillStep <= 215 / 16 + 3);      // converged: a sixteenth of the contrast (255 - 40) and rounding
    CHECK(stillFar == 0u);
    CHECK(stillHud == 0u);
    CHECK(moveFar == 0u);
    CHECK(alphaChanged == 0u);
    CHECK(passesStill == 24u);
    CHECK(passesOff == 0u);
}

// Issue 103 step 4 (the 2D layer, gs_ui_layer.h), without the GPU:
// 1. every blend the renderer takes, done on the layer (colour as on the frame buffer, the see-through share by
//    uiLayerBlend), gives L + T * scene = what the PS2 formula gives on the scene, for any scene colour (three draws in
//    a row, values that never clamp);
// 2. the tracker: the layer starts at the first colour-changing 2D draw after 3D, holds every draw after it, and ends
//    at a clear or a decoded mesh; a buffer filled only by identity copies of a layered one shows it.
void uiLayerLogicChecks()
{
    using ps2x::gs::UiLayerTracker;
    const auto factor = [](VkBlendFactor f, double alpha) {
        switch (f)
        {
        case VK_BLEND_FACTOR_ZERO: return 0.0;
        case VK_BLEND_FACTOR_ONE: return 1.0;
        case VK_BLEND_FACTOR_SRC_ALPHA: return alpha;
        case VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA: return 1.0 - alpha;
        default: return -1000.0;   // (not expected: fails the comparison)
        }
    };
    const auto apply = [](VkBlendOp op, double s, double d) {
        return op == VK_BLEND_OP_ADD ? s + d : op == VK_BLEND_OP_SUBTRACT ? s - d : d - s;   // REVERSE_SUBTRACT
    };
    uint32_t taken = 0, exact = 0;
    for (uint32_t a = 0; a < 3; ++a)
        for (uint32_t b = 0; b < 3; ++b)
            for (uint32_t c : {0u, 2u})
                for (uint32_t d = 0; d < 3; ++d)
                {
                    const uint64_t alpha = a | (b << 2) | (c << 4) | (d << 6) | (uint64_t(0x30) << 32);   // FIX 0x30
                    bool blend = false, writeColor = false;
                    VkBlendFactor src{}, dst{};
                    VkBlendOp op{};
                    if (!ps2x::gs::blendSetupForTest(alpha, blend, writeColor, src, dst, op)) continue;
                    ++taken;
                    const ps2x::gs::UiLayerBlend lb = ps2x::gs::uiLayerBlend(blend, src, dst, op);
                    bool ok = true;
                    for (double scene : {0.15, 0.6})
                    {
                        double ps2 = scene, L = 0.0, T = 1.0;
                        const double cs[3] = {0.5, 0.25, 0.375}, as[3] = {0.25, 0.75, 0.5};
                        for (int k = 0; k < 3; ++k)
                        {
                            const double C = c == 2u ? 0x30 / 128.0 : as[k];
                            const double v[3] = {cs[k], ps2, 0.0};   // Cs, Cd, 0
                            ps2 = (v[a] - v[b]) * C + v[d];
                            if (!writeColor) continue;
                            if (!blend) { L = cs[k]; T = 0.0; continue; }   // (the layer's colour replaced, nothing seen through)
                            // the shader's blending pass: colour Cs, alpha the factor C
                            L = apply(lb.op, factor(lb.srcColor, C) * cs[k], factor(lb.dstColor, C) * L);
                            T = apply(lb.op, factor(lb.srcAlpha, C) * 1.0, factor(lb.dstAlpha, C) * T);
                        }
                        ok = ok && std::abs(L + T * scene - ps2) < 1e-9;
                    }
                    exact += ok;
                    if (!ok) std::printf("ui layer: ALPHA %llx not exact on the layer\n", (unsigned long long)alpha);
                }
    std::printf("ui layer: %u blends taken by the renderer, %u exact on the layer\n", taken, exact);
    CHECK(taken >= 9u && exact == taken);

    UiLayerTracker t;
    using R = UiLayerTracker::Role;
    const auto draw = [](uint32_t fbp, bool mesh, bool fst, bool colour, bool clears) {
        UiLayerTracker::DrawInfo d;
        d.fbp = fbp; d.mesh = mesh; d.fst = fst; d.changesColor = colour; d.clears = clears;
        return d;
    };
    const uint32_t P = 56, D = 0;
    CHECK(t.commit(draw(P, false, false, true, true)) == R::Scene);    // the clear
    CHECK(t.commit(draw(P, false, true, true, false)) == R::Scene);    // 2D before 3D (a menu)
    CHECK(t.commit(draw(P, true, false, true, false)) == R::Scene);    // the world
    CHECK(t.commit(draw(P, false, true, false, false)) == R::Scene);   // 2D that keeps the colour (the Z reset)
    CHECK(t.peek(draw(P, false, true, true, false)) == R::Start);      // peek changes nothing:
    CHECK(t.commit(draw(P, false, true, true, false)) == R::Start);    // the HUD starts
    CHECK(t.active(P));
    CHECK(t.commit(draw(P, false, true, false, false)) == R::Layer);
    CHECK(t.commit(draw(P, false, false, true, false)) == R::Scene);   // 3D after it (particles among effects):
    CHECK(!t.active(P));                                               // the layer ends,
    CHECK(t.commit(draw(P, false, true, true, false)) == R::Start);    // and starts again at the next 2D draw
    CHECK(t.commit(draw(D, false, true, true, false)) == R::Scene);    // another buffer: its own state
    const int32_t full[4] = {0, 0, 255, 191}, half[4] = {0, 0, 127, 191}, rest[4] = {128, 0, 255, 191};
    int32_t rect[4] = {};
    t.noteDraw(D, P, true, half);
    t.noteDraw(D, P, true, rest);
    CHECK(t.takeCopy(D, rect) == P && rect[0] == 0 && rect[2] == 255 && rect[3] == 191);
    CHECK(t.takeCopy(D, rect) == ~0u);                                 // nothing new since
    t.displayed(D);
    t.noteDraw(D, P, true, full);
    t.noteDraw(D, ~0u, false, full);                                   // something else drawn over the copy
    CHECK(t.takeCopy(D, rect) == ~0u);
    t.displayed(D);
    t.noteDraw(D, P, false, full);                                     // a copy that moves the picture
    CHECK(t.takeCopy(D, rect) == ~0u);
    CHECK(t.commit(draw(P, true, false, true, false)) == R::Scene);    // the next frame's world: the layer ends
    CHECK(!t.active(P));
    t.displayed(D);
    t.noteDraw(D, P, true, full);
    CHECK(t.takeCopy(D, rect) == ~0u);                                 // a copy of a picture without a layer
    std::printf("ui layer tracker checks done\n");
}

// Issue 103 step 4, on the GPU: a frame drawn as a battle frame is (clear, 3D, a HUD of 2D draws: blended, opaque,
// additive, a Z clip written without colour, a 2D draw behind the 3D; then the copy into the displayed buffer). With
// the layer (PS2X_UI_LAYER=1) the window's picture must be the PS2's within 2 levels per channel; with mode 2 (the 3D
// picture alone) exactly the frame drawn without its HUD; a copy that moves the picture by a texel is shown as drawn
// (no composite) in both modes.
std::vector<uint8_t> uiFrame(GSVulkanBackend &b, int mode, bool hud, bool shiftedCopy, uint64_t &tick, uint32_t &w, uint32_t &h,
                             std::vector<uint8_t> *drawn = nullptr)
{
    ps2x::gs::setUiLayerMode(mode);
    const uint32_t P = 50, D = 0, Z = 100;
    const auto sprite = [&](GSDrawState s, float x0, float y0, float x1, float y1, uint32_t z, uint8_t r, uint8_t g, uint8_t bl,
                            uint8_t a) {
        GSPrimitiveBatch p{};
        p.state = s;
        p.state.prim.type = GS_PRIM_SPRITE;
        p.vertexCount = 2;
        p.vertices[0] = gsVertex({x0, y0, z, r, g, bl, a});
        p.vertices[1] = gsVertex({x1, y1, z, r, g, bl, a});
        b.Submit(p);
    };
    GSDrawState s = drawState(P, Z);
    s.prim.iip = false;
    GSDrawState clear = s;
    clear.context.test = (1ull << 16) | (1ull << 17);   // Z ALWAYS: Z 0 everywhere
    sprite(clear, 0, 0, 256, 192, 0, 20, 40, 60, 128);
    GSDrawState tri = s;                                // 3D: perspective (STQ) Gouraud triangles at Z 1000
    tri.prim.type = GS_PRIM_TRIANGLE;
    tri.prim.iip = true;
    for (int k = 0; k < 2; ++k)
    {
        GSPrimitiveBatch p{};
        p.state = tri;
        p.vertexCount = 3;
        const StripVertex v[2][3] = {{{20, 20, 1000, 200, 120, 40, 128}, {230, 20, 1000, 40, 160, 200, 128}, {20, 170, 1000, 90, 200, 90, 128}},
                                     {{230, 20, 1000, 40, 160, 200, 128}, {230, 170, 1000, 220, 220, 220, 128}, {20, 170, 1000, 90, 200, 90, 128}}};
        for (int i = 0; i < 3; ++i) p.vertices[i] = gsVertex(v[k][i]);
        b.Submit(p);
    }
    if (hud)
    {
        GSDrawState h2 = s;                             // 2D (FST), Z test GEQUAL, Z written
        h2.prim.fst = true;
        GSDrawState blended = h2;
        blended.prim.abe = true;
        blended.context.alpha = 0x44;                   // (Cs - Cd) * As + Cd
        sprite(blended, 30, 30, 130, 90, 2000, 250, 30, 30, 64);
        GSDrawState opaque = h2;
        sprite(opaque, 150, 100, 220, 160, 2000, 10, 200, 10, 128);
        GSDrawState additive = blended;
        additive.context.alpha = 0x48;                  // Cs * As + Cd
        sprite(additive, 60, 70, 200, 110, 2000, 60, 50, 40, 128);
        // a Z clip: colour kept (Cd), Z 3000 written, then a sprite at Z 2500 hidden where the clip is
        GSDrawState clip = blended;
        clip.context.alpha = 0x4A;
        sprite(clip, 100, 20, 140, 180, 3000, 0, 0, 0, 128);
        sprite(blended, 80, 40, 180, 60, 2500, 30, 30, 250, 100);
        sprite(blended, 0, 160, 256, 182, 500, 250, 250, 30, 100);   // behind the 3D: only where the clear is
    }
    GSDrawState copy = drawState(D, Z);                 // the present copy: P's texels 1:1 into D, no Z
    copy.context.test = 0;
    copy.context.zbuf.zmask = true;
    copy.prim.tme = true;
    copy.prim.fst = true;
    copy.prim.iip = false;
    copy.context.tex0.tbp0 = P * 32u;
    copy.context.tex0.tbw = 4;
    copy.context.tex0.psm = 0;
    copy.context.tex0.tw = 8;
    copy.context.tex0.th = 8;
    copy.context.tex0.tcc = 1;
    copy.context.tex0.tfx = 1;                          // decal
    for (int k = 0; k < 4; ++k)
    {
        GSPrimitiveBatch p{};
        p.state = copy;
        p.state.prim.type = GS_PRIM_SPRITE;
        p.vertexCount = 2;
        const float x0 = 64.0f * float(k), x1 = x0 + 64.0f;
        const float du = shiftedCopy ? 1.5f : 0.5f;
        p.vertices[0] = gsVertex({x0, 0, 0, 128, 128, 128, 128});
        p.vertices[1] = gsVertex({x1, 192, 0, 128, 128, 128, 128});
        p.vertices[0].u = uint16_t((x0 + du) * 16.0f); p.vertices[0].v = uint16_t(0.5f * 16.0f);
        p.vertices[1].u = uint16_t((x1 + du) * 16.0f); p.vertices[1].v = uint16_t(192.5f * 16.0f);
        b.Submit(p);
    }
    b.Flush();
    const auto present = [&](uint32_t fbp) {
        GSPresentationRequest show{};
        show.pmode = 1;                                              // circuit 1
        show.dispfb1 = (uint64_t(4) << 9) | fbp;                     // FBW 4 (256), CT32
        show.display1 = (uint64_t(1023) << 32) | (uint64_t(191) << 44) | (uint64_t(3) << 23);   // 256 x 192
        PresentationFrame f;
        for (int i = 0; i < 4; ++i)   // (pictures come back a few presents later)
        {
            show.vsyncTick = ++tick;
            f = b.Present(show);
        }
        w = f.width;
        h = f.height;
        std::vector<uint8_t> out;
        const uint32_t stride = f.strideBytes ? f.strideBytes : f.width * 4u;
        for (uint32_t y = 0; y < f.height && !f.pixels.empty(); ++y)
            for (uint32_t x = 0; x < f.width; ++x)
                for (int ch = 0; ch < 3; ++ch) out.push_back(f.pixels[size_t(y) * stride + x * 4u + ch]);
        return out;
    };
    // the frame buffer's own picture (the reference: the present copy itself is drawn half a PS2 pixel off at high
    // resolution, issue 104), then the displayed buffer
    if (drawn) *drawn = present(P);
    return present(D);
}

void uiLayerChecks()
{
    ps2x::native::Scene::setPerPixelLighting(false);
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &) { return; }
    uint64_t tick = 0;
    uint32_t w[6] = {}, h[6] = {};
    uiFrame(b, 0, true, false, tick, w[0], h[0]);   // (the first present sets the pictures' resolution: drawn again)
    std::vector<uint8_t> ps2, noHud;   // the frame buffer's pictures (with and without the HUD)
    const std::vector<uint8_t> copied = uiFrame(b, 0, true, false, tick, w[0], h[0], &ps2);
    const auto before = ps2x::gs::uiLayerTotals();
    const std::vector<uint8_t> layered = uiFrame(b, 1, true, false, tick, w[1], h[1]);
    const auto after = ps2x::gs::uiLayerTotals();
    const std::vector<uint8_t> sceneOnly = uiFrame(b, 2, true, false, tick, w[2], h[2]);
    uiFrame(b, 0, false, false, tick, w[3], h[3], &noHud);
    const std::vector<uint8_t> shifted = uiFrame(b, 0, true, true, tick, w[4], h[4]);
    const std::vector<uint8_t> shiftedLayered = uiFrame(b, 1, true, true, tick, w[5], h[5]);
    ps2x::gs::setUiLayerMode(0);
    bool sizes = !ps2.empty() && ps2.size() == copied.size() && ps2.size() == noHud.size();
    for (int i = 1; i < 6; ++i) sizes = sizes && w[i] == w[0] && h[i] == h[0];
    if (!sizes)
        for (int i = 0; i < 6; ++i) std::printf("ui layer: picture %d: %ux%u\n", i, w[i], h[i]);
    std::printf("ui layer: pictures %ux%u; composites %llu, shown %llu, layer draws %llu, layer draw calls %llu\n", w[0], h[0],
                (unsigned long long)(after.composites - before.composites), (unsigned long long)(after.shown - before.shown),
                (unsigned long long)(after.layerDraws - before.layerDraws), (unsigned long long)(after.drawCalls - before.drawCalls));
    CHECK(sizes);
    if (!sizes) return;
    const auto compare = [](const std::vector<uint8_t> &a, const std::vector<uint8_t> &c, uint32_t &differ) {
        uint32_t worst = 0;
        differ = 0;
        for (size_t i = 0; i < a.size(); i += 3)
        {
            uint32_t m = 0;
            for (int ch = 0; ch < 3; ++ch) m = std::max<uint32_t>(m, uint32_t(std::abs(int(a[i + ch]) - int(c[i + ch]))));
            worst = std::max(worst, m);
            differ += m != 0;
        }
        return worst;
    };
    uint32_t dLayer = 0, dScene = 0, dHud = 0, dShift = 0, dCopy = 0;
    const uint32_t worstCopy = compare(ps2, copied, dCopy);
    const uint32_t worstLayer = compare(ps2, layered, dLayer);
    const uint32_t worstScene = compare(sceneOnly, noHud, dScene);
    const uint32_t worstHud = compare(ps2, noHud, dHud);
    const uint32_t worstShift = compare(shifted, shiftedLayered, dShift);
    std::printf("ui layer: layered vs PS2 picture worst %u (%u pixels differ); 3D alone vs the frame without HUD worst %u (%u); "
                "the HUD changes %u pixels; moved copy with/without the layer worst %u (%u); (without the layer the "
                "displayed copy differs from the frame buffer's picture: worst %u, %u pixels)\n",
                worstLayer, dLayer, worstScene, dScene, dHud, worstShift, dShift, worstCopy, dCopy);
    CHECK(after.composites > before.composites && after.shown > before.shown);
    CHECK(worstLayer <= 2u);
    CHECK(dHud > 1000u);                 // the HUD is there
    CHECK(worstScene == 0u);             // the layer holds all of it, and only it
    CHECK(worstShift == 0u);             // not a copy of the picture as it is: shown as drawn
}
} // namespace

// Issue 103 A2: every picture written back to VRAM is counted by who asked for it (one synthetic case each). A
// picture is drawn natively into buffer A, then one reader comes; only its reason may count, and the reasons together
// must be pictureStores. Calls that read no VRAM (the window collecting field scanouts, transfer status, the bytes
// of a read already made) must write nothing back (before the fix the window's collect wrote every picture back).
void writeBackReasonChecks()
{
    using C = ps2x::native::Counters;
    ps2x::native::Scene::setPerPixelLighting(false);
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &) { return; }
    const uint32_t fbA = 0, fbB = 50, fbC = 100, zA = 150, zA2 = 200;   // pages
    const auto sprite = [&](uint32_t fb, uint32_t zbp, uint8_t grey) {
        GSPrimitiveBatch p{};
        p.state = drawState(fb, zbp);
        p.state.prim.type = GS_PRIM_SPRITE;
        p.vertexCount = 2;
        p.vertices[0] = gsVertex({0, 0, 0, grey, grey, grey, 128});
        p.vertices[1] = gsVertex({128, 96, 0, grey, grey, grey, 128});
        return p;
    };
    const auto drawA = [&](uint32_t zbp = zA) { b.Submit(sprite(fbA, zbp, 200)); };
    const auto clean = [&] { std::vector<uint8_t> mem; b.SnapshotVram(mem); };   // every picture written back
    GSTransferCommand t{};
    t.bitbltbuf.sbp = fbA * 32u; t.bitbltbuf.sbw = 4; t.bitbltbuf.spsm = 0;
    t.bitbltbuf.dbp = fbA * 32u; t.bitbltbuf.dbw = 4; t.bitbltbuf.dpsm = 0;
    t.trxpos.dsax = 4; t.trxpos.dsay = 4;
    t.trxreg.rrw = 8; t.trxreg.rrh = 8;
    std::vector<uint8_t> pixels(8u * 8u * 4u, 0x55);
    struct Case { uint32_t reason; std::function<void()> read; bool none = false; };
    const std::vector<Case> cases = {
        // a texture at A's pages, but not A's picture (another buffer width): A reaches VRAM first
        {C::WbTexture, [&] {
             GSPrimitiveBatch p = sprite(fbB, zA2, 128);
             p.state.prim.tme = true;
             p.state.prim.fst = true;
             p.state.context.tex0.tbp0 = fbA * 32u; p.state.context.tex0.tbw = 2; p.state.context.tex0.psm = 0;
             p.state.context.tex0.tw = 7; p.state.context.tex0.th = 7; p.state.context.tex0.tfx = 1;
             p.vertices[0].u = 0; p.vertices[0].v = 0; p.vertices[1].u = 128 * 16; p.vertices[1].v = 96 * 16;
             b.Submit(p);
             b.Flush();
         }},
        {C::WbGsDraw, [&] { oldSubmit(b, sprite(fbC, zA2, 50)); }},
        {C::WbTransferRead, [&] {
             GSTransferCommand r = t; r.direction = 1;
             b.BeginTransfer(r);
         }},
        // the bytes of a read already made: nothing more (A was drawn again after the read began)
        {C::WbOther, [&] {
             std::vector<uint8_t> out(pixels.size());
             b.ConsumeLocalToHostBytes(out.data(), uint32_t(out.size()));
         }, true},
        {C::WbLocalCopy, [&] { GSTransferCommand r = t; r.direction = 2; r.bitbltbuf.dbp = fbC * 32u; b.BeginTransfer(r); }},
        {C::WbUpload, [&] {
             GSTransferCommand r = t; r.direction = 0;
             b.BeginTransfer(r);
             b.UploadImage(pixels.data(), uint32_t(pixels.size()));
         }},
        // A shown as a 16-bit buffer: no picture of it to show, the scanout reads VRAM
        {C::WbDisplay, [&] {
             GSPresentationRequest show{};
             show.pmode = 1;
             show.dispfb1 = (uint64_t(4) << 9) | (uint64_t(0x02) << 15);   // FBP 0, FBW 4, CT16
             show.display1 = (uint64_t(2559) << 32) | (uint64_t(191) << 44) | (uint64_t(9) << 23);   // 256 x 192
             show.vsyncTick = 1;
             PresentationFrame out;
             b.PresentInto(show, out);
         }},
        {C::WbCpuRead, [&] { (void)b.ReadVram(0, fbA * 32u, 4, 1, 1); }},
        {C::WbOther, [&] { PresentationFrame out; b.CollectFieldScanouts(out, UINT64_MAX, UINT64_MAX); }, true},
        {C::WbOther, [&] { (void)b.GetTransferSnapshot(); }, true},
        // A drawn again with another Z buffer: its picture is made anew (the old one reaches VRAM first)
        {C::WbResize, [&] { drawA(zA2); b.Flush(); }},
        // a draw into buffer D at A's base with another width: A's picture reaches VRAM before D's loads from it
        {C::WbTarget, [&] {
             GSPrimitiveBatch p = sprite(fbA, zA2, 90);
             p.state.context.frame.fbw = 2;
             p.vertices[1] = gsVertex({32, 32, 0, 90, 90, 90, 128});
             b.Submit(p);
             b.Flush();
         }},
        {C::WbOther, [&] { b.SetResolutionScale(b.GetResolutionScale()); }},   // settings
    };
    auto &n = ps2x::native::counters();
    for (const Case &k : cases)
    {
        clean();
        drawA();
        b.Flush();   // drawn; the picture stays on the GPU (a flush reads no VRAM)
        uint64_t before[C::WbCount];
        for (uint32_t r = 0; r < C::WbCount; ++r) before[r] = n.writeBacks[r].load();
        const uint64_t storesBefore = n.pictureStores.load();
        k.read();
        uint64_t sum = 0, own = 0, others = 0;
        for (uint32_t r = 0; r < C::WbCount; ++r)
        {
            const uint64_t d = n.writeBacks[r].load() - before[r];
            sum += d;
            (r == k.reason ? own : others) += d;
        }
        std::printf("write-back reason %s%s: %llu pictures written back (others %llu, pictureStores %llu)\n",
                    ps2x::native::kWriteBackNames[k.reason], k.none ? " (a call that reads no VRAM)" : "",
                    (unsigned long long)own, (unsigned long long)others,
                    (unsigned long long)(n.pictureStores.load() - storesBefore));
        CHECK(k.none ? own == 0u : own >= 1u);
        CHECK(others == 0u);
        CHECK(sum == n.pictureStores.load() - storesBefore);
    }
}

// Issue 109 step 1: a picture's height follows what the game draws. DW5's menus draw 448 rows into the main buffer
// (Z after them); the battle draws 224 rows with its Z buffer directly after those and its textures after that. The
// picture made anew for the battle's Z address must not keep the menus' height: its lower half would lie over the
// textures, and every draw using them would ask for a write-back (1754 in the run of 2026-12-15). Here: 128 rows
// with Z at page 16, then 64 rows with Z at page 8 (directly after them), then a sprite textured from page 20, which
// is after the 64-row picture (pages 0..15) but inside a 128-row one (colour 0..15, Z 8..23). No picture may be
// written back for the texture, and the texels and the rest of the picture must be exact.
void pictureHeightChecks()
{
    using C = ps2x::native::Counters;
    ps2x::native::Scene::setPerPixelLighting(false);
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &) { return; }
    const uint32_t fb = 0, zMenu = 16, zBattle = 8, texPage = 20;   // pages
    const auto sprite = [&](uint32_t zbp, float x0, float y0, float x1, float y1, uint8_t grey) {
        GSPrimitiveBatch p{};
        p.state = drawState(fb, zbp);
        p.state.context.test = (1ull << 16) | (1ull << 17);   // Z test on, always passes (the Z buffer moves)
        p.state.prim.type = GS_PRIM_SPRITE;
        p.vertexCount = 2;
        p.vertices[0] = gsVertex({x0, y0, 0, grey, grey, grey, 128});
        p.vertices[1] = gsVertex({x1, y1, 0, grey, grey, grey, 128});
        return p;
    };
    // the menus: 128 rows
    b.Submit(sprite(zMenu, 0, 0, 256, 128, 200));
    b.Flush();
    // the battle's texture is loaded (64x64 CT32 at page 20; the menus' picture reaches VRAM first: it lies over it)
    std::vector<uint32_t> texels(64 * 64);
    for (uint32_t y = 0; y < 64; ++y)
        for (uint32_t x = 0; x < 64; ++x)
            texels[y * 64 + x] = 0x80000000u | ((x * 4u) & 0xFFu) | (((y * 4u) & 0xFFu) << 8) | (0x40u << 16);
    GSTransferCommand c{};
    c.bitbltbuf.dbp = texPage * 32u; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
    c.trxreg.rrw = 64; c.trxreg.rrh = 64; c.direction = 0;
    b.BeginTransfer(c);
    b.UploadImage(reinterpret_cast<const uint8_t *>(texels.data()), uint32_t(texels.size() * 4u));
    // the battle: 64 rows, Z directly after them
    b.Submit(sprite(zBattle, 0, 0, 256, 64, 100));
    b.Flush();
    auto &n = ps2x::native::counters();
    const uint64_t textureBefore = n.writeBacks[C::WbTexture].load(), storesBefore = n.pictureStores.load();
    // a draw of the battle with its texture, 1:1
    GSPrimitiveBatch p = sprite(zBattle, 32, 0, 96, 64, 128);
    p.state.prim.tme = true;
    p.state.prim.fst = true;
    p.state.context.tex0.tbp0 = texPage * 32u; p.state.context.tex0.tbw = 1; p.state.context.tex0.psm = 0;
    p.state.context.tex0.tw = 6; p.state.context.tex0.th = 6; p.state.context.tex0.tfx = 1;
    p.vertices[0].u = 0; p.vertices[0].v = 0; p.vertices[1].u = 64 * 16; p.vertices[1].v = 64 * 16;
    b.Submit(p);
    b.Flush();
    const uint64_t asked = n.writeBacks[C::WbTexture].load() - textureBefore;
    const uint64_t stores = n.pictureStores.load() - storesBefore;
    uint32_t texelsOff = 0, restOff = 0;
    for (uint32_t y = 0; y < 64; y += 3)
        for (uint32_t x = 0; x < 256; x += 3)
        {
            const uint32_t got = b.ReadVram(0, fb * 32u, 4, x, y) & 0xFFFFFFu;
            const bool inside = x >= 32u && x < 96u;
            const uint32_t want = inside ? texels[y * 64u + (x - 32u)] & 0xFFFFFFu : 0x646464u;
            if (got != want) ++(inside ? texelsOff : restOff);
        }
    std::printf("picture height (issue 109): a texture after the rows drawn asked for %llu write-backs "
                "(%llu pictures written back); %u texels and %u other pixels differ\n",
                (unsigned long long)asked, (unsigned long long)stores, texelsOff, restOff);
    CHECK(asked == 0u);
    CHECK(stores == 0u);
    CHECK(texelsOff == 0u);
    CHECK(restOff == 0u);
}

// Specular highlights: a character with a flat grey texture (every texel 128: modulate keeps the lit colour) and a
// shine map. The light is placed so that at one pixel the half vector is the normal (N.H = 1): there the highlight
// must add specularMax * map * N.L * light colour / 128 (within 1); a map of 0, SPECULAR off, or a light behind the
// surface (N.L = 0, as in a shadow) must leave the frame exactly as without a map.
struct SpecFrame { bool specular; uint32_t texPage; float light[3]; bool pbr = false; };   // pbr: issue 118
uint64_t specTex0(uint32_t page)   // TEX0 as the renderer names it (tex0Bits): CT32 64x64, TCC, modulate
{
    return uint64_t(page * 32u) | (1ull << 14) | (6ull << 26) | (6ull << 30) | (1ull << 34);
}
void specularChecks()
{
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "dw5xl_native_specular_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    const fs::path folder = root / "NATIVE-DRAW-TESTELF" / "replacements";   // the serial made from the test's elf name
    fs::create_directories(folder, ec);
#ifdef _WIN32
    _putenv_s("PS2X_TEXTURES", root.string().c_str());
    _putenv_s("PS2X_TEXTURE_PACK", "0");
#else
    setenv("PS2X_TEXTURES", root.string().c_str(), 1);
    setenv("PS2X_TEXTURE_PACK", "0", 1);
#endif
    // frame slot k: frame buffer at page 24 k, Z at 170 + 24 k (256x192: 24 pages each; slots 0-6); textures above
    const uint32_t texPages[2] = {400u, 410u};   // texture 0: a full shine map; texture 1: a map of 0
    const uint32_t texels[2] = {0x80808080u, 0x7F808080u};   // grey 128 (alpha differs: two names)
    {
        auto namer = ps2x::gs::GSTextureReplacer::createForTest();
        for (int t = 0; t < 2; ++t)
        {
            GSTransferCommand c{};
            c.bitbltbuf.dbp = texPages[t] * 32u; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
            c.trxreg.rrw = 64; c.trxreg.rrh = 64; c.direction = 0;
            namer->memory().beginTransfer(c);
            std::vector<uint32_t> img(64 * 64, texels[t]);
            namer->memory().upload(reinterpret_cast<const uint8_t *>(img.data()), uint32_t(img.size() * 4u));
            ps2x::gs::TextureName n;
            CHECK(namer->name(specTex0(texPages[t]), 0, n));
            n.shine = true;
            std::vector<uint32_t> map(4 * 4, t == 0 ? 0xFFFFFFFFu : 0xFF000000u);
            CHECK(ps2x::gs::savePngRgba8((folder / ps2x::gs::GSTextureReplacer::fileName(n)).string(), map.data(), 4, 4));
        }
        // issue 118: PBR maps (roughness, metalness, normal x, y). Texture 1 (grey): rough, not metal, every normal
        // tilted along u (x 200: about 35 degrees); texture 2 (red, page 420): metal, roughness 0.7, flat
        {
            GSTransferCommand c{};
            c.bitbltbuf.dbp = 420u * 32u; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
            c.trxreg.rrw = 64; c.trxreg.rrh = 64; c.direction = 0;
            namer->memory().beginTransfer(c);
            std::vector<uint32_t> img(64 * 64, 0x80202080u);
            namer->memory().upload(reinterpret_cast<const uint8_t *>(img.data()), uint32_t(img.size() * 4u));
        }
        const uint32_t pbrPages[2] = {texPages[1], 420u}, pbrTexels[2] = {0x80C800FFu, 0x8080FFB3u};
        for (int t = 0; t < 2; ++t)
        {
            ps2x::gs::TextureName n;
            CHECK(namer->name(specTex0(pbrPages[t]), 0, n));
            n.shine = true;
            n.pbr = true;
            std::vector<uint32_t> map(4 * 4, pbrTexels[t]);
            CHECK(ps2x::gs::savePngRgba8((folder / ps2x::gs::GSTextureReplacer::fileName(n)).string(), map.data(), 4, 4));
        }
    }
    ps2x::native::Scene::setPerPixelLighting(true);
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &e) { std::printf("SKIP specular: %s\n", e.what()); return; }
    for (int t = 0; t < 3; ++t)
    {
        GSTransferCommand c{};
        c.bitbltbuf.dbp = (t < 2 ? texPages[t] : 420u) * 32u; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
        c.trxreg.rrw = 64; c.trxreg.rrh = 64; c.direction = 0;
        b.BeginTransfer(c);
        std::vector<uint32_t> img(64 * 64, t < 2 ? texels[t] : 0x80202080u);
        b.UploadImage(reinterpret_cast<const uint8_t *>(img.data()), uint32_t(img.size() * 4u));
    }
    // the pixel where N.H = 1: (70, 58), inside the strip's first triangle; its view position on that triangle
    const auto v = strip();
    const auto mesh0 = meshFor(v);
    const float px = 70.5f / 1000.0f, py = 58.5f / 1000.0f;
    const auto &A = mesh0->vertices[0].pos, &B = mesh0->vertices[1].pos, &C = mesh0->vertices[2].pos;
    const double ab[3] = {B[0] - A[0], B[1] - A[1], B[2] - A[2]}, ac[3] = {C[0] - A[0], C[1] - A[1], C[2] - A[2]};
    const double np[3] = {ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]};
    const double tRay = (np[0] * A[0] + np[1] * A[1] + np[2] * A[2]) / (np[0] * px + np[1] * py + np[2]);
    const double pos[3] = {px * tRay, py * tRay, tRay};
    const double r = std::sqrt(pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2]);
    const float toward[3] = {float(pos[0] / r), float(pos[1] / r), float(-pos[2] / r)};   // L + V along N = (0, 0, -1)
    const float nl = float(pos[2] / r);
    const float lightColor[3] = {100.0f, 80.0f, 60.0f};
    const auto drawFrame = [&](uint32_t slot, const SpecFrame &f) {
        ps2x::native::Scene::setSpecular(f.specular);
        ps2x::native::Scene::setSpecularPbr(f.pbr);
        auto m = std::make_shared<ps2x::native::Batch>(*meshFor(v));
        for (int k = 0; k < 3; ++k)
        {
            m->light[k] = f.light[k];
            m->lightColor[k] = lightColor[k];
            m->ambient[k] = 50.0f;
            m->maxColor[k] = 255.0f;
        }
        for (auto &mv : m->vertices) { mv.normal[0] = 0.0f; mv.normal[1] = 0.0f; mv.normal[2] = -1.0f; }
        GSNativeDraw draw;
        draw.mesh = m;
        const uint16_t ends[] = {2, 4, 5, 6};
        for (uint16_t e : ends)
        {
            GSPrimitiveBatch p{};
            p.state = drawState(slot * 24u, 170u + slot * 24u);
            p.state.prim.tme = true;
            p.state.context.tex0.tbp0 = f.texPage * 32u; p.state.context.tex0.tbw = 1; p.state.context.tex0.psm = 0;
            p.state.context.tex0.tw = 6; p.state.context.tex0.th = 6; p.state.context.tex0.tcc = 1;
            p.state.textureWidth = 64; p.state.textureHeight = 64;
            p.vertexCount = 3;
            for (int i = 0; i < 3; ++i)
            {
                p.vertices[size_t(i)] = gsVertex(v[e - 2 + i]);
                p.vertices[size_t(i)].s = v[e - 2 + i].px / 160.0f;
                p.vertices[size_t(i)].t = v[e - 2 + i].py / 96.0f;
            }
            draw.triangles.push_back(p);
            draw.meshIndex.push_back({uint16_t(e - 2), uint16_t(e - 1), e});
        }
        CHECK(b.SubmitNative(draw));
        b.Flush();
    };
    // the shine maps are read in the background: draw until both are on the GPU (each lookup asks again)
    const SpecFrame warm[2] = {{true, texPages[0], {toward[0], toward[1], toward[2]}}, {true, texPages[1], {toward[0], toward[1], toward[2]}}};
    uint64_t found[2] = {0, 0};
    for (int tries = 0; tries < 300 && !(found[0] && found[0] == found[1]); ++tries)
    {
        for (int t = 0; t < 2; ++t)
        {
            const uint64_t before = ps2x::native::counters().shineDraws.load();
            drawFrame(6, warm[t]);
            found[t] = ps2x::native::counters().shineDraws.load() - before;
        }
        if (!(found[0] && found[0] == found[1])) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(found[0] && found[0] == found[1]);   // both textures' draws found their maps
    const SpecFrame frames[6] = {
        {false, texPages[0], {toward[0], toward[1], toward[2]}},   // 0: SPECULAR off
        {true, texPages[0], {toward[0], toward[1], toward[2]}},    // 1: on, full map
        {false, texPages[1], {toward[0], toward[1], toward[2]}},   // 2: off, the other texture
        {true, texPages[1], {toward[0], toward[1], toward[2]}},    // 3: on, map of 0
        {false, texPages[0], {0.0f, 0.0f, 1.0f}},                  // 4: off, light behind the surface
        {true, texPages[0], {0.0f, 0.0f, 1.0f}},                   // 5: on, light behind the surface
    };
    for (uint32_t i = 0; i < 6; ++i) drawFrame(i, frames[i]);
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    const auto word = [&](uint32_t slot, uint32_t x, uint32_t y) {
        uint32_t w;
        std::memcpy(&w, mem.data() + 4u * ParallelGS::swizzle_PS2(x, y, slot * 24u * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
        return w;
    };
    uint32_t brighter = 0, darker = 0, map0Diff = 0, behindDiff = 0;
    for (uint32_t y = 0; y < 192; ++y)
        for (uint32_t x = 0; x < 256; ++x)
        {
            const uint32_t off = word(0, x, y), on = word(1, x, y);
            for (int c = 0; c < 24; c += 8)
            {
                const int d = int((on >> c) & 0xFF) - int((off >> c) & 0xFF);
                brighter += d > 0;
                darker += d < 0;
            }
            map0Diff += word(2, x, y) != word(3, x, y);
            behindDiff += word(4, x, y) != word(5, x, y);
        }
    const uint32_t off = word(0, 70, 58), on = word(1, 70, 58);
    int worst = 0;
    for (int k = 0; k < 3; ++k)
    {
        const float base = float((off >> (8 * k)) & 0xFF);
        const float expect = std::floor(std::min(base + ps2x::native::Scene::specularMax() * 255.0f * nl * lightColor[k] / 128.0f, 255.0f));
        worst = std::max(worst, std::abs(int((on >> (8 * k)) & 0xFF) - int(expect)));
    }
    std::printf("specular: %u channels brighter, %u darker; at N.H = 1: off %06x on %06x (N.L %.3f, off by %d); map 0: %u "
                "pixels changed; light behind: %u\n", brighter, darker, off & 0xFFFFFFu, on & 0xFFFFFFu, nl, worst,
                map0Diff, behindDiff);
    CHECK(brighter > 1000u && darker == 0u);
    CHECK(worst <= 1);
    CHECK(map0Diff == 0u);
    CHECK(behindDiff == 0u);

    // Issue 118 (SPECULAR PBR): the .pbr maps are found; the tilted normals light the rough grey surface less when
    // the light comes straight on (N.L about 0.82 instead of 1); the red metal's highlight is red (metal reflects its
    // own colour: more red added than green, and some green: Fresnel)
    {
        const float headOn[3] = {0.0f, 0.0f, -1.0f};
        uint64_t pbrFound[2] = {0, 0};
        const uint32_t pbrPages[2] = {texPages[1], 420u};
        for (int tries = 0; tries < 300 && !(pbrFound[0] && pbrFound[1]); ++tries)
        {
            for (int t = 0; t < 2; ++t)
            {
                const uint64_t before = ps2x::native::counters().pbrDraws.load();
                drawFrame(6, SpecFrame{true, pbrPages[t], {toward[0], toward[1], toward[2]}, true});
                pbrFound[t] = ps2x::native::counters().pbrDraws.load() - before;
            }
            if (!(pbrFound[0] && pbrFound[1])) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(pbrFound[0] && pbrFound[1]);
        drawFrame(0, SpecFrame{false, pbrPages[0], {headOn[0], headOn[1], headOn[2]}});
        drawFrame(1, SpecFrame{true, pbrPages[0], {headOn[0], headOn[1], headOn[2]}, true});
        drawFrame(2, SpecFrame{false, pbrPages[1], {toward[0], toward[1], toward[2]}});
        drawFrame(3, SpecFrame{true, pbrPages[1], {toward[0], toward[1], toward[2]}, true});
        // criterion 2: a texture with a shine map and no .pbr map looks in PBR as in ON
        drawFrame(4, SpecFrame{true, texPages[0], {toward[0], toward[1], toward[2]}});
        drawFrame(5, SpecFrame{true, texPages[0], {toward[0], toward[1], toward[2]}, true});
        b.SnapshotVram(mem);
        uint32_t noMapDiff = 0;
        for (uint32_t y = 0; y < 192; ++y)
            for (uint32_t x = 0; x < 256; ++x)
                noMapDiff += word(4, x, y) != word(5, x, y);
        uint32_t drawn = 0, darkerTilt = 0, changed = 0;
        long sumDelta = 0;
        for (uint32_t y = 0; y < 192; y += 2)
            for (uint32_t x = 0; x < 256; x += 2)
            {
                const uint32_t a = word(0, x, y), p = word(1, x, y);
                if (a == word(0, 255, 191)) continue;   // the background
                ++drawn;
                darkerTilt += int(p & 0xFF) <= int(a & 0xFF) - 8;
                changed += p != a;
                sumDelta += int(p & 0xFF) - int(a & 0xFF);
            }
        const uint32_t mo = word(2, 70, 58), mp = word(3, 70, 58);
        const int dr = int(mp & 0xFF) - int(mo & 0xFF), dg = int((mp >> 8) & 0xFF) - int((mo >> 8) & 0xFF);
        std::printf("specular pbr: maps found %llu/%llu; tilted normals, light head-on: %u of %u pixels darker by 8+ (%u changed, red %+.1f on average, off %06x at 70,58); "
                    "red metal at N.H = 1: off %06x pbr %06x (red +%d, green +%d); "
                    "no .pbr map: %u pixels differ from ON\n", (unsigned long long)pbrFound[0],
                    (unsigned long long)pbrFound[1], darkerTilt, drawn, changed, double(sumDelta) / std::max(drawn, 1u),
                    word(0, 70, 58) & 0xFFFFFFu, mo & 0xFFFFFFu, mp & 0xFFFFFFu, dr, dg, noMapDiff);
        CHECK(drawn > 100u && darkerTilt * 10u >= drawn * 9u);
        CHECK(dr > 2 * dg && dg > 0);
        CHECK(noMapDiff == 0u);
        ps2x::native::Scene::setSpecularPbr(false);
    }
    ps2x::native::Scene::setSpecular(true);
#ifdef _WIN32
    _putenv_s("PS2X_TEXTURES", "");
#else
    unsetenv("PS2X_TEXTURES");
    unsetenv("PS2X_TEXTURE_PACK");
#endif
    fs::remove_all(root, ec);
}

// Issue 126 (GROUND DEPTH): parallax on a flat decoded terrain quad whose 64x64 texture has a height map: a raised
// square of 16 texels (map 255, red in the texture), the rest 128 (the surface, grey). One texel is one view unit, the
// quad 500 units from the eye. Criterion 2: seen at 60 degrees from the vertical, the square's far edge moves on screen to
// where its top (the relief's height above the plane) projects, +-1 pixel; seen straight down, by less than 0.5 pixel.
// Criterion 3: lit from the left (45 degrees up), the ground just right of the square gets at least 20 % less light than
// without parallax, the ground just left of it is not darker. Criterion 1 (the shader path): a texture without a height
// map draws exactly as with GROUND DEPTH off.
// Issue 133 M2 (STAGE GROUND): with GAME the picture is the same whether a stage ground is known or not and the game's
// ground draws stay; with FULL the first grid ground patch of a game frame draws the stage's ground in its place
// (with its camera and state), the frame's other ground draws are left out, and without a known ground nothing changes.
void stageGroundChecks()
{
    namespace n = ps2x::native;
    n::Scene::setPerPixelLighting(false);
    n::Scene::setShadows(false);
    n::Scene::setAmbientOcclusion(false);
    n::Scene::setGlobalIllumination(false);
    n::Scene::setParallax(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &e) { std::printf("SKIP stage ground: %s\n", e.what()); return; }
    // the stage: one flat chunk at view depth 500 covering the whole 256x192 picture (model-to-view = identity), red
    auto ground = std::make_shared<n::StageGround>();
    ground->entry = 1;
    const float corners[4][2] = {{-10, -10}, {-10, 110}, {140, -10}, {140, 110}};
    for (const auto &c : corners)
    {
        n::StageGroundVertex v;
        v.pos[0] = c[0]; v.pos[1] = c[1]; v.pos[2] = 500.0f;
        v.normal[2] = -1.0f;
        v.rgba[0] = 200; v.rgba[1] = 40; v.rgba[2] = 40; v.rgba[3] = 128;
        ground->vertices.push_back(v);
    }
    ground->indices = {0, 1, 2, 2, 1, 3};
    n::StageGroundChunk ch;
    ch.lo[0] = -10; ch.lo[1] = -10; ch.lo[2] = 499; ch.hi[0] = 140; ch.hi[1] = 110; ch.hi[2] = 501;
    for (auto &L : ch.levels) { L.vertexCount = 4; L.groups.push_back({{}, 1, 0, 6}); }
    ground->chunks.push_back(ch);
    // the game's patch: a grey square on screen 112..144 x 80..112
    const auto patch = [&](uint32_t slot) {
        auto m = std::make_shared<n::Batch>();
        m->kind = n::Kind::Terrain;
        m->groundLayout = 1;
        m->camera = {1000.0f, 1000.0f, 2048.0f, 2048.0f, 0.0f, 8.0e6f};
        m->modelToView[0][0] = m->modelToView[1][1] = m->modelToView[2][2] = 1.0f;
        const float q[4][2] = {{56, 40}, {56, 56}, {72, 40}, {72, 56}};
        std::array<GSVertex, 4> gv{};
        for (int i = 0; i < 4; ++i)
        {
            n::Vertex mv{};
            mv.pos[0] = q[i][0]; mv.pos[1] = q[i][1]; mv.pos[2] = 500.0f; mv.normal[2] = -1.0f;
            mv.color[0] = mv.color[1] = mv.color[2] = 100.0f;
            m->vertices.push_back(mv);
            GSVertex &g = gv[size_t(i)];
            g.x = 2.0f * q[i][0] + 2048.0f; g.y = 2.0f * q[i][1] + 2048.0f; g.z = 8.0e6 / 500.0;
            g.r = g.g = g.b = 100; g.a = 128; g.q = 1.0f;
        }
        GSNativeDraw draw;
        draw.mesh = m;
        for (uint16_t e : {uint16_t(2), uint16_t(3)})
        {
            GSPrimitiveBatch p{};
            p.state = drawState(slot * 24u, 170u + slot * 24u);
            p.state.prim.type = GS_PRIM_TRIANGLE;
            p.vertexCount = 3;
            for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gv[size_t(e - 2 + i)];
            draw.triangles.push_back(p);
            draw.meshIndex.push_back({uint16_t(e - 2), uint16_t(e - 1), e});
        }
        CHECK(b.SubmitNative(draw));
        b.Flush();
    };
    auto &c = n::counters();
    n::Scene::setStageGroundFull(false);
    n::setStageGround(ground);
    n::noteGameFrameEnd();
    const uint64_t left0 = c.stageGroundLeftOut.load(), frames0 = c.stageGroundFrames.load();
    patch(0);                                     // GAME, ground known
    n::setStageGround(nullptr);
    patch(1);                                     // GAME, none known
    n::Scene::setStageGroundFull(true);
    patch(2);                                     // FULL, none known: the game's
    CHECK(c.stageGroundLeftOut.load() == left0 && c.stageGroundFrames.load() == frames0);
    n::setStageGround(ground);
    n::noteGameFrameEnd();
    patch(3);                                     // FULL: the stage's ground instead
    CHECK(c.stageGroundLeftOut.load() == left0 + 1 && c.stageGroundFrames.load() == frames0 + 1);
    patch(3);                                     // the same frame's next patch: left out, nothing drawn again
    CHECK(c.stageGroundLeftOut.load() == left0 + 2 && c.stageGroundFrames.load() == frames0 + 1);
    n::Scene::setStageGroundFull(false);
    n::setStageGround(nullptr);
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    const auto word = [&](uint32_t slot, int x, int y) {
        uint32_t w;
        std::memcpy(&w, mem.data() + 4u * ParallelGS::swizzle_PS2(uint32_t(x), uint32_t(y), slot * 24u * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
        return w & 0xFFFFFFu;
    };
    bool same = true;
    for (int y = 0; y < 192; ++y)
        for (int x = 0; x < 256; ++x)
            same &= word(0, x, y) == word(1, x, y) && word(0, x, y) == word(2, x, y);
    CHECK(same);                                  // GAME (and FULL without a ground): unchanged
    CHECK(word(0, 128, 96) == 0x646464u && word(0, 20, 20) == 0u);
    const uint32_t red = word(3, 128, 96), corner = word(3, 20, 20);
    CHECK((red & 0xFF) > 150u && ((red >> 8) & 0xFF) < 80u);   // the ground replaced the grey patch ...
    CHECK(corner == red);                                       // ... and covers the whole picture
    std::printf("stage ground: GAME same=%d, FULL centre %06x corner %06x\n", int(same), red, corner);
}

// Issue 142 M2/M3: the stage ground to the stage's edge. A floor (green) from view depth 4000 to 44000 under a
// near camera whose far plane is 17000; the game's far terrain run (magenta, the far camera, its key in
// FarGround::runKeys[0]) lies on the same floor. One depth on: the run is left out and the floor is ours all the
// way (no magenta, no hole). Off (the old path): our floor stops at the far plane and the game's run shows beyond.
void farGroundChecks()
{
    namespace n = ps2x::native;
    n::Scene::setPerPixelLighting(false);
    n::Scene::setShadows(false);
    n::Scene::setAmbientOcclusion(false);
    n::Scene::setGlobalIllumination(false);
    n::Scene::setParallax(false);
    n::setGroundNear(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &e) { std::printf("SKIP far ground: %s\n", e.what()); return; }
    const float fx = 1000.0f, fy = 20000.0f, floorY = 50.0f;
    const float nearCam[2] = {-250.0f, 250.0f * 17000.0f}, farCam[2] = {-80.0f, 80.0f * 70000.0f};
    auto ground = std::make_shared<n::StageGround>();
    ground->entry = 7;
    for (int k = 0; k < 10; ++k)   // ten chunks along the view, 4000 deep each
    {
        const float z0 = 4000.0f + 4000.0f * float(k), z1 = z0 + 4000.0f;
        const float corners[4][2] = {{-200, z0}, {-200, z1}, {13000, z0}, {13000, z1}};
        const uint32_t first = uint32_t(ground->vertices.size());
        for (const auto &c : corners)
        {
            n::StageGroundVertex v;
            v.pos[0] = c[0]; v.pos[1] = floorY; v.pos[2] = c[1];
            v.normal[1] = -1.0f;
            v.rgba[0] = 40; v.rgba[1] = 200; v.rgba[2] = 40; v.rgba[3] = 128;
            ground->vertices.push_back(v);
        }
        const uint32_t firstIndex = uint32_t(ground->indices.size());
        for (uint32_t i : {0u, 1u, 2u, 2u, 1u, 3u}) ground->indices.push_back(first + i);
        n::StageGroundChunk ch;
        ch.ix = 0; ch.iz = k;
        ch.lo[0] = -200; ch.lo[1] = floorY - 1; ch.lo[2] = z0; ch.hi[0] = 13000; ch.hi[1] = floorY + 1; ch.hi[2] = z1;
        for (auto &L : ch.levels) { L.firstVertex = first; L.vertexCount = 4; L.groups.push_back({{}, 1, firstIndex, 6}); }
        ground->chunks.push_back(ch);
    }
    auto farGround = std::make_shared<n::FarGround>();
    farGround->entry = 452; farGround->stageFile = 7; farGround->id = 1;
    farGround->runKeys[0] = {0x1234u};
    // a quad on the floor from depth z0 to z1 over the picture's width, as a decoded terrain run
    const auto run = [&](uint32_t fb, const float cam[2], uint8_t layout, uint64_t key, float z0, float z1, uint8_t r, uint8_t g, uint8_t bl) {
        auto m = std::make_shared<n::Batch>();
        m->kind = n::Kind::Terrain;
        m->groundLayout = layout;
        m->modelKey = key;
        m->camera = {fx, fy, 2048.0f, 2048.0f, cam[0], cam[1]};
        m->modelToView[0][0] = m->modelToView[1][1] = m->modelToView[2][2] = 1.0f;
        const float q[4][2] = {{-200, z0}, {-200, z1}, {13000, z0}, {13000, z1}};
        GSVertex gv[4];
        for (int i = 0; i < 4; ++i)
        {
            n::Vertex mv{};
            mv.pos[0] = q[i][0]; mv.pos[1] = floorY; mv.pos[2] = q[i][1]; mv.normal[1] = -1.0f;
            mv.color[0] = r; mv.color[1] = g; mv.color[2] = bl;
            m->vertices.push_back(mv);
            gv[i] = gsVertex({fx * q[i][0] / q[i][1], fy * floorY / q[i][1], 0u, r, g, bl, 128});
            gv[i].z = float(std::max(0.0, double(cam[0]) + double(cam[1]) / double(q[i][1])));
        }
        GSNativeDraw draw;
        draw.mesh = m;
        const uint16_t tri[2][3] = {{0, 1, 2}, {2, 1, 3}};
        for (const auto &t : tri)
        {
            GSPrimitiveBatch p{};
            p.state = drawState(fb, fb + 24u);
            p.state.prim.type = GS_PRIM_TRIANGLE;
            p.vertexCount = 3;
            for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gv[t[i]];
            draw.triangles.push_back(p);
            draw.meshIndex.push_back({t[0], t[1], t[2]});
        }
        CHECK(b.SubmitNative(draw));
    };
    auto &c = n::counters();
    n::Scene::setStageGroundFull(true);
    n::setStageGround(ground);
    n::setStageFarGround(farGround);
    const auto frame = [&](uint32_t fb) {
        n::noteGameFrameEnd();
        run(fb, farCam, 0, 0x1234u, 5000.0f, 44000.0f, 200, 0, 200);   // the game's far terrain
        {   // the game's depth reset between its layers: Z 1 everywhere, colour unchanged (not drawn with one depth)
            GSDrawState r = drawState(fb, fb + 24u);
            r.prim.iip = false;
            r.context.test = (1ull << 16) | (1ull << 17);   // ZTE, ALWAYS
            r.prim.abe = true; r.prim.tme = true; r.prim.fst = true;
            r.context.alpha = 0x4a;
            r.context.tex0.tbp0 = fb * 32u; r.context.tex0.tbw = 4; r.context.tex0.psm = 0; r.context.tex0.tw = 8; r.context.tex0.th = 8;
            r.context.tex0.tcc = 1;
            for (int k = 0; k < 4; ++k)
            {
                GSPrimitiveBatch p{};
                p.state = r;
                p.state.prim.type = GS_PRIM_SPRITE;
                p.vertexCount = 2;
                p.vertices[0] = gsVertex({64.0f * float(k), 0.0f, 1u * g_zdiv, 128, 128, 128, 128});
                p.vertices[1] = gsVertex({64.0f * float(k + 1), 192.0f, 1u * g_zdiv, 128, 128, 128, 128});
                p.vertices[0].u = 64.0f * float(k) * 16.0f; p.vertices[0].v = 0.0f;
                p.vertices[1].u = 64.0f * float(k + 1) * 16.0f; p.vertices[1].v = 192.0f * 16.0f;
                b.Submit(p);
            }
        }
        run(fb, nearCam, 1, 0x77u, 5000.0f, 9000.0f, 100, 100, 100);   // a near ground patch: our ground takes its place
        b.Flush();
    };
    n::Scene::setOneDepth(false);
    const uint64_t left0 = c.farTerrainLeftOut.load();
    frame(0);
    CHECK(c.farTerrainLeftOut.load() == left0);
    n::Scene::setOneDepth(true);
    frame(50);
    CHECK(c.farTerrainLeftOut.load() == left0 + 1);
    n::Scene::setStageGroundFull(false);
    n::setStageGround(nullptr);
    n::setStageFarGround(nullptr);
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    // the floor's rows: depth 44000 is row 22.7, depth 5300 row 188.7; the far plane (17000) is row 58.8
    const auto count = [&](uint32_t fb, int y0, int y1, int &magenta, int &hole, int &green) {
        magenta = hole = green = 0;
        for (int y = y0; y < y1; ++y)
            for (int x = 0; x < 256; ++x)
            {
                uint32_t w;
                std::memcpy(&w, mem.data() + 4u * ParallelGS::swizzle_PS2(uint32_t(x), uint32_t(y), fb * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
                const uint32_t r = w & 0xFFu, g = (w >> 8) & 0xFFu, bl = (w >> 16) & 0xFFu;
                if (r > 120u && bl > 120u && g < 80u) ++magenta;
                else if (g > 120u && r < 80u && bl < 80u) ++green;
                else if (r < 20u && g < 20u && bl < 20u) ++hole;
            }
    };
    int mOff[2], hOff[2], gOff[2], mOn[2], hOn[2], gOn[2];
    count(0, 24, 57, mOff[0], hOff[0], gOff[0]);     // beyond the near layer's far plane
    count(0, 61, 186, mOff[1], hOff[1], gOff[1]);    // inside it
    count(50, 24, 57, mOn[0], hOn[0], gOn[0]);
    count(50, 57, 186, mOn[1], hOn[1], gOn[1]);      // (with the rows at the far plane)
    std::printf("far ground: off beyond the far plane magenta %d green %d hole %d, inside magenta %d green %d hole %d; "
                "one depth beyond magenta %d green %d hole %d, inside magenta %d green %d hole %d\n",
                mOff[0], gOff[0], hOff[0], mOff[1], gOff[1], hOff[1], mOn[0], gOn[0], hOn[0], mOn[1], gOn[1], hOn[1]);
    CHECK(mOff[0] > 20 * 256 && hOff[0] == 0);       // the old path: the game's far terrain beyond the far plane (our
    //                                                  chunk across the plane reaches a few rows past it)
    CHECK(gOff[1] == 125 * 256);                     // ... and our floor inside it
    CHECK(mOn[0] == 0 && hOn[0] == 0 && gOn[0] == 33 * 256);     // one depth: our floor to the stage's edge
    CHECK(mOn[1] == 0 && hOn[1] == 0 && gOn[1] == 129 * 256);
}

// Issue 138 criterion 1: the fine near ground without displacement draws the same picture as the coarse mesh. A
// tilted stage of 2 x 2 cells with corner heights that bend every cell along its diagonal, corner colours that
// differ, seen at a slant; the same frame drawn coarse (slot 0) and fine (slot 1): colour within 1/255 and Z equal
// (24-bit Z within 2 steps: the fine points lie on the coarse triangles, up to float rounding).
// uniform: every corner the same colour (the coarse mesh blends colours along the screen as the GS does, the fine
// one along the ground; they can only agree where the colour does not change)
void displacementChecks(bool uniform)
{
    namespace n = ps2x::native;
    n::Scene::setPerPixelLighting(false);
    n::Scene::setShadows(false);
    n::Scene::setAmbientOcclusion(false);
    n::Scene::setGlobalIllumination(false);
    n::Scene::setParallax(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &e) { std::printf("SKIP displacement: %s\n", e.what()); return; }
    // stage space: x right, z into the screen, y down; 2 x 2 cells of 500 units, heights by a small table
    auto ground = std::make_shared<n::StageGround>();
    ground->entry = 1;
    const float heights[3][3] = {{0, 40, 10}, {30, -20, 50}, {5, 25, -10}};
    const uint8_t shadeTable[3][3] = {{200, 120, 60}, {90, 180, 140}, {220, 70, 160}};
    uint8_t shade[3][3];
    for (int i = 0; i < 9; ++i) shade[i / 3][i % 3] = uniform ? uint8_t(150) : shadeTable[i / 3][i % 3];
    n::StageGroundChunk ch;
    ch.lo[0] = 0; ch.lo[1] = -20; ch.lo[2] = 0; ch.hi[0] = 1000; ch.hi[1] = 50; ch.hi[2] = 1000;
    for (int cz = 0; cz < 2; ++cz)
        for (int cx = 0; cx < 2; ++cx)
        {
            const uint32_t base = uint32_t(ground->vertices.size());
            const int px[4] = {cx, cx, cx + 1, cx + 1}, pz[4] = {cz, cz + 1, cz, cz + 1};
            for (int q = 0; q < 4; ++q)
            {
                n::StageGroundVertex v;
                v.pos[0] = 500.0f * float(px[q]); v.pos[1] = heights[pz[q]][px[q]]; v.pos[2] = 500.0f * float(pz[q]);
                v.normal[1] = -1.0f;
                v.rgba[0] = shade[pz[q]][px[q]]; v.rgba[1] = uint8_t(255 - shade[pz[q]][px[q]]); v.rgba[2] = 80; v.rgba[3] = 128;
                ground->vertices.push_back(v);
            }
            for (uint32_t k : {0u, 1u, 2u, 2u, 1u, 3u}) ground->indices.push_back(base + k);
        }
    for (auto &L : ch.levels) { L.vertexCount = 16; L.groups.push_back({{}, 1, 0, 24}); }
    ground->chunks.push_back(ch);
    // the camera: 300 above the stage's near edge, looking along +z and 25 degrees down (view y down, z forward)
    float M[3][4] = {};
    const float ca = std::cos(0.436f), sa = std::sin(0.436f);
    M[0][0] = 1.0f; M[0][3] = -500.0f;
    M[1][1] = ca; M[1][2] = -sa; M[1][3] = 300.0f * ca - (-100.0f) * -sa;
    M[2][1] = sa; M[2][2] = ca; M[2][3] = 300.0f * sa - (-100.0f) * ca;
    const auto patch = [&](uint32_t slot) {
        auto m = std::make_shared<n::Batch>();
        m->kind = n::Kind::Terrain;
        m->groundLayout = 1;
        m->camera = {300.0f, 300.0f, 2048.0f + 128.0f, 2048.0f + 96.0f, 0.0f, 8.0e6f};
        std::memcpy(m->modelToView, M, sizeof(M));
        const float q[4][2] = {{-8, -8}, {-8, 8}, {8, -8}, {8, 8}};
        std::array<GSVertex, 4> gv{};
        for (int i = 0; i < 4; ++i)
        {
            n::Vertex mv{};
            mv.pos[0] = q[i][0]; mv.pos[1] = q[i][1]; mv.pos[2] = 500.0f; mv.normal[2] = -1.0f;
            mv.color[0] = mv.color[1] = mv.color[2] = 100.0f;
            m->vertices.push_back(mv);
            GSVertex &g = gv[size_t(i)];
            g.x = 300.0f * q[i][0] / 500.0f + 2048.0f + 128.0f; g.y = 300.0f * q[i][1] / 500.0f + 2048.0f + 96.0f; g.z = 8.0e6 / 500.0;
            g.r = g.g = g.b = 100; g.a = 128; g.q = 1.0f / 500.0f;
        }
        GSNativeDraw draw;
        draw.mesh = m;
        for (uint16_t e : {uint16_t(2), uint16_t(3)})
        {
            GSPrimitiveBatch p{};
            p.state = drawState(slot * 24u, 170u + slot * 24u);
            p.state.prim.type = GS_PRIM_TRIANGLE;
            p.state.prim.iip = 1;
            p.vertexCount = 3;
            for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gv[size_t(e - 2 + i)];
            draw.triangles.push_back(p);
            draw.meshIndex.push_back({uint16_t(e - 2), uint16_t(e - 1), e});
        }
        CHECK(b.SubmitNative(draw));
        b.Flush();
    };
    auto &c = n::counters();
    n::Scene::setStageGroundFull(true);
    n::setStageGround(ground);
    n::setGroundNear(false);
    n::noteGameFrameEnd();
    patch(0);
    const uint64_t cells0 = c.groundNearCells.load();
    n::setGroundNear(true);
    n::noteGameFrameEnd();
    patch(1);
    const uint64_t cells = c.groundNearCells.load() - cells0, tris = c.groundNearTriangles.load();
    n::setGroundNear(false);
    n::Scene::setStageGroundFull(false);
    n::setStageGround(nullptr);
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    const auto wordAs = [&](uint32_t base, int x, int y, uint32_t psm) {
        uint32_t w;
        std::memcpy(&w, mem.data() + 4u * ParallelGS::swizzle_PS2(uint32_t(x), uint32_t(y), base * 32u, 4u, psm, uint32_t(mem.size()) - 1u), 4);
        return w;
    };
    const uint32_t zpsm = 0x30u | (uint32_t(g_zpsm) & 15u);   // (the Z formats' own block order)
    const auto word = [&](uint32_t base, int x, int y) { return wordAs(base, x, y, base >= 170u ? zpsm : 0x00u); };
    uint32_t covered = 0, missing = 0, extra = 0, colourOff = 0, depthOff = 0, worstColour = 0, worstDepth = 0;
    for (int y = 0; y < 192; ++y)
        for (int x = 0; x < 256; ++x)
        {
            const uint32_t a = word(0u, x, y) & 0xFFFFFFu, f = word(24u, x, y) & 0xFFFFFFu;
            const uint32_t za = word(170u, x, y) & 0xFFFFFFu, zf = word(170u + 24u, x, y) & 0xFFFFFFu;
            if (!a && !f) continue;
            if (a && !f) { ++missing; continue; }
            if (!a && f) { ++extra; continue; }
            ++covered;
            uint32_t dc = 0;
            for (int ch3 = 0; ch3 < 3; ++ch3)
                dc = std::max(dc, uint32_t(std::abs(int((a >> (8 * ch3)) & 255u) - int((f >> (8 * ch3)) & 255u))));
            const uint32_t dz = za > zf ? za - zf : zf - za;
            worstColour = std::max(worstColour, dc);
            worstDepth = std::max(worstDepth, dz);
            colourOff += dc > 1u;
            depthOff += dz > 2u;
        }
    std::printf("near ground (%s colours): %llu cells, %llu triangles; pixels covered by both %u, coarse only %u, fine only %u; "
                "colour off by more than 1: %u (worst %u); Z off by more than 2: %u (worst %u)\n",
                uniform ? "one" : "differing", (unsigned long long)cells, (unsigned long long)tris, covered, missing, extra, colourOff, worstColour, depthOff, worstDepth);
    CHECK(cells == 4);
    CHECK(covered > 5000u);
    CHECK(missing == 0u && extra == 0u);
    CHECK(depthOff == 0u);
    CHECK(colourOff == 0u);
}

// Issue 136 M2: a stage object drawn by the GPU pass (STAGE OBJECTS FULL) gives the same picture as the game's own
// run of it through the intake: a quad placed at (30, 20, 500) in view space, unlit, colour (100, 60, 30).
void stageObjectsChecks()
{
    namespace n = ps2x::native;
    n::Scene::setPerPixelLighting(false);
    n::Scene::setShadows(false);
    n::Scene::setAmbientOcclusion(false);
    n::Scene::setGlobalIllumination(false);
    n::Scene::setStageGroundFull(false);
    n::setStageGround(nullptr);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &e) { std::printf("SKIP stage objects: %s\n", e.what()); return; }
    const float quad[4][2] = {{0, 0}, {20, 0}, {0, 20}, {20, 20}};
    const float place[3] = {30.0f, 20.0f, 500.0f};
    const uint64_t runKey = 0x136136136ull | 1u;
    auto objects = std::make_shared<n::StageObjects>();
    objects->entry = 1;
    objects->id = 0x1360001;
    for (const auto &q : quad)
        objects->vertices.insert(objects->vertices.end(), {q[0], q[1], 0.0f, 0.0f, 0.0f, 100.0f, 60.0f, 30.0f, 128.0f, 0.0f, 0.0f, 0.0f});
    objects->indices = {0, 1, 2, 2, 1, 3};
    objects->pieces.push_back({0, 4, 0, 6, 0});
    n::StageObjectGroup grp;
    grp.known = true;
    objects->groups.push_back(grp);
    n::StageObjectModel model;
    model.pieces[0] = {0};
    model.center[0] = model.center[1] = 10.0f;
    model.radius = 15.0f;
    objects->models.push_back(model);
    n::StageObjectInstance in;
    in.m[0][0] = in.m[1][1] = in.m[2][2] = 1.0f;
    for (int r = 0; r < 3; ++r) in.m[r][3] = place[r];
    in.center[0] = place[0] + 10.0f; in.center[1] = place[1] + 10.0f; in.center[2] = place[2];
    in.radius = 15.0f;
    objects->instances.push_back(in);
    objects->runKeys = {runKey};
    const n::Camera cam{1000.0f, 1000.0f, 2048.0f, 2048.0f, 0.0f, 8.0e6f};
    // the game's run of the quad (a Prop batch: view-space vertices, the program's colours)
    const auto run = [&](uint32_t slot) {
        auto m = std::make_shared<n::Batch>();
        m->kind = n::Kind::Prop;
        m->camera = cam;
        m->modelKey = runKey;
        m->ambient[0] = m->ambient[1] = m->ambient[2] = 1.0f;
        m->modelToView[0][0] = m->modelToView[1][1] = m->modelToView[2][2] = 1.0f;
        for (int r = 0; r < 3; ++r) m->modelToView[r][3] = place[r];
        std::array<GSVertex, 4> gv{};
        for (int i = 0; i < 4; ++i)
        {
            n::Vertex mv{};
            mv.pos[0] = quad[i][0] + place[0]; mv.pos[1] = quad[i][1] + place[1]; mv.pos[2] = place[2];
            mv.color[0] = 100.0f; mv.color[1] = 60.0f; mv.color[2] = 30.0f; mv.color[3] = 128.0f;
            m->vertices.push_back(mv);
            GSVertex &g = gv[size_t(i)];
            g.x = 2.0f * mv.pos[0] + 2048.0f; g.y = 2.0f * mv.pos[1] + 2048.0f; g.z = 8.0e6 / 500.0;
            g.r = 100; g.g = 60; g.b = 30; g.a = 128; g.q = 1.0f / 500.0f; g.fog = 255;
        }
        GSNativeDraw draw;
        draw.mesh = m;
        for (uint16_t e : {uint16_t(2), uint16_t(3)})
        {
            GSPrimitiveBatch p{};
            p.state = drawState(slot * 24u, 170u + slot * 24u);
            p.state.prim.type = GS_PRIM_TRIANGLE;
            p.state.prim.iip = true;
            p.vertexCount = 3;
            const uint16_t ix[3] = {e == 2 ? uint16_t(0) : uint16_t(2), uint16_t(1), e == 2 ? uint16_t(2) : uint16_t(3)};
            for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gv[ix[i]];
            draw.triangles.push_back(p);
            draw.meshIndex.push_back({ix[0], ix[1], ix[2]});
        }
        CHECK(b.SubmitNative(draw));
    };
    // the frame's ground patch (layout 1): a grey square on screen 112..144 x 80..112, away from the quad
    const auto patch = [&](uint32_t slot) {
        auto m = std::make_shared<n::Batch>();
        m->kind = n::Kind::Terrain;
        m->groundLayout = 1;
        m->camera = cam;
        m->modelToView[0][0] = m->modelToView[1][1] = m->modelToView[2][2] = 1.0f;
        const float q[4][2] = {{56, 40}, {56, 56}, {72, 40}, {72, 56}};
        std::array<GSVertex, 4> gv{};
        for (int i = 0; i < 4; ++i)
        {
            n::Vertex mv{};
            mv.pos[0] = q[i][0]; mv.pos[1] = q[i][1]; mv.pos[2] = 500.0f; mv.normal[2] = -1.0f;
            mv.color[0] = mv.color[1] = mv.color[2] = 100.0f;
            m->vertices.push_back(mv);
            GSVertex &g = gv[size_t(i)];
            g.x = 2.0f * q[i][0] + 2048.0f; g.y = 2.0f * q[i][1] + 2048.0f; g.z = 8.0e6 / 500.0;
            g.r = g.g = g.b = 100; g.a = 128; g.q = 1.0f;
        }
        GSNativeDraw draw;
        draw.mesh = m;
        for (uint16_t e : {uint16_t(2), uint16_t(3)})
        {
            GSPrimitiveBatch p{};
            p.state = drawState(slot * 24u, 170u + slot * 24u);
            p.state.prim.type = GS_PRIM_TRIANGLE;
            p.vertexCount = 3;
            for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gv[size_t(e - 2 + i)];
            draw.triangles.push_back(p);
            draw.meshIndex.push_back({uint16_t(e - 2), uint16_t(e - 1), e});
        }
        CHECK(b.SubmitNative(draw));
    };
    auto &c = n::counters();
    const uint64_t left0 = c.objectLeftOut.load(), frames0 = c.objectFrames.load(), jobs0 = c.objectJobs.load();
    n::setStageObjects(objects);
    n::Scene::setStageObjectsFull(false);
    n::noteGameFrameEnd();
    run(0);                                       // GAME: the game's run
    patch(0);
    b.Flush();
    CHECK(c.objectLeftOut.load() == left0 && c.objectFrames.load() == frames0);
    n::Scene::setStageObjectsFull(true);
    n::noteGameFrameEnd();
    run(1);                                       // FULL: the run is left out (its look kept) ...
    patch(1);                                     // ... and the stage's objects drawn after the frame's patch
    b.Flush();
    CHECK(c.objectLeftOut.load() == left0 + 1 && c.objectFrames.load() == frames0 + 1);
    CHECK(c.objectJobs.load() == jobs0 + 1);
    n::Scene::setStageObjectsFull(false);
    n::setStageObjects(nullptr);
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    const auto word = [&](uint32_t slot, int x, int y) {
        uint32_t w;
        std::memcpy(&w, mem.data() + 4u * ParallelGS::swizzle_PS2(uint32_t(x), uint32_t(y), slot * 24u * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
        return w & 0xFFFFFFu;
    };
    uint32_t differ = 0, quadPixels = 0;
    for (int y = 0; y < 192; ++y)
        for (int x = 0; x < 256; ++x)
        {
            differ += word(0, x, y) != word(1, x, y);
            quadPixels += word(0, x, y) == 0x1E3C64u;
        }
    std::printf("stage objects: quad pixels %u (the game's run), pixels that differ with the GPU pass %u, centre %06x / %06x\n",
                quadPixels, differ, word(0, 80, 60), word(1, 80, 60));
    CHECK(quadPixels > 1000u);
    CHECK(differ == 0u);
}

void parallaxChecks()
{
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "dw5xl_native_parallax_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    const fs::path folder = root / "NATIVE-DRAW-TESTELF" / "replacements";
    fs::create_directories(folder, ec);
#ifdef _WIN32
    _putenv_s("PS2X_TEXTURES", root.string().c_str());
    _putenv_s("PS2X_TEXTURE_PACK", "0");
#else
    setenv("PS2X_TEXTURES", root.string().c_str(), 1);
    setenv("PS2X_TEXTURE_PACK", "0", 1);
#endif
    const uint32_t page = 430u, plainPage = 440u;   // with a height map; without
    const auto inside = [](uint32_t x, uint32_t y) { return x >= 24u && x < 40u && y >= 24u && y < 40u; };
    std::vector<uint32_t> img(64 * 64);
    for (uint32_t y = 0; y < 64; ++y)
        for (uint32_t x = 0; x < 64; ++x) img[y * 64 + x] = inside(x, y) ? 0x80202080u : 0x80808080u;
    {
        auto namer = ps2x::gs::GSTextureReplacer::createForTest();
        GSTransferCommand c{};
        c.bitbltbuf.dbp = page * 32u; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
        c.trxreg.rrw = 64; c.trxreg.rrh = 64; c.direction = 0;
        namer->memory().beginTransfer(c);
        namer->memory().upload(reinterpret_cast<const uint8_t *>(img.data()), uint32_t(img.size() * 4u));
        ps2x::gs::TextureName n;
        CHECK(namer->name(specTex0(page), 0, n));
        n.shine = true;
        n.height = true;
        std::vector<uint32_t> map(64 * 64);
        for (uint32_t y = 0; y < 64; ++y)
            for (uint32_t x = 0; x < 64; ++x)
            {
                const uint32_t v = inside(x, y) ? 255u : 128u;
                map[y * 64 + x] = v | (v << 8) | (v << 16) | 0xFF000000u;
            }
        CHECK(ps2x::gs::savePngRgba8((folder / ps2x::gs::GSTextureReplacer::fileName(n)).string(), map.data(), 64, 64));
    }
    ps2x::native::Scene::setPerPixelLighting(false);
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &e) { std::printf("SKIP parallax: %s\n", e.what()); return; }
    std::vector<uint32_t> plainImg = img;   // other texels: another name, so no height map
    for (uint32_t &w : plainImg) if (w == 0x80808080u) w = 0x80828080u;
    for (uint32_t tp : {page, plainPage})
    {
        GSTransferCommand c{};
        c.bitbltbuf.dbp = tp * 32u; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
        c.trxreg.rrw = 64; c.trxreg.rrh = 64; c.direction = 0;
        b.BeginTransfer(c);
        const auto &src = tp == page ? img : plainImg;
        b.UploadImage(reinterpret_cast<const uint8_t *>(src.data()), uint32_t(src.size() * 4u));
    }
    using V3 = std::array<double, 3>;
    const auto add = [](V3 a, V3 b2, double k = 1.0) { return V3{a[0] + b2[0] * k, a[1] + b2[1] * k, a[2] + b2[2] * k}; };
    const auto dot = [](V3 a, V3 b2) { return a[0] * b2[0] + a[1] * b2[1] + a[2] * b2[2]; };
    const auto cross = [](V3 a, V3 b2) { return V3{a[1] * b2[2] - a[2] * b2[1], a[2] * b2[0] - a[0] * b2[2], a[0] * b2[1] - a[1] * b2[0]}; };
    const auto unit = [&](V3 a) { const double l = std::sqrt(dot(a, a)); return V3{a[0] / l, a[1] / l, a[2] / l}; };
    const V3 C{64.0, 48.0, 500.0};   // the quad's centre: on screen at (128, 96)
    struct Plane { V3 n, e1, e2; };
    const auto plane = [&](double tiltDegrees) {
        const V3 v = unit(V3{-C[0], -C[1], -C[2]});   // towards the eye
        const V3 up{0.0, 1.0, 0.0};
        const V3 axis = unit(add(up, v, -dot(up, v)));   // about a nearly vertical axis: the tilt moves things sideways
        const double a = tiltDegrees * 3.14159265358979 / 180.0;
        Plane p;
        p.n = add(V3{v[0] * std::cos(a), v[1] * std::cos(a), v[2] * std::cos(a)}, cross(axis, v), std::sin(a));
        p.e1 = unit(cross(up, p.n));
        p.e2 = cross(p.n, p.e1);
        return p;
    };
    const auto point = [&](const Plane &p, double u, double v, double h) { return add(add(add(C, p.e1, u - 32.0), p.e2, v - 32.0), p.n, h); };
    const auto proj = [](V3 P) { return std::array<double, 2>{1000.0 * P[0] / P[2], 1000.0 * P[1] / P[2]}; };
    const Plane tilted = plane(60.0), down = plane(0.0);
    const V3 lightLeft = unit(add(V3{down.n[0] * 0.7071, down.n[1] * 0.7071, down.n[2] * 0.7071}, down.e1, -0.7071));
    const auto drawFrame = [&](uint32_t slot, const Plane &pl, uint32_t texPage, V3 light) {
        auto m = std::make_shared<ps2x::native::Batch>();
        m->kind = ps2x::native::Kind::Terrain;
        m->camera = {1000.0f, 1000.0f, 2048.0f, 2048.0f, 0.0f, 8.0e6f};
        for (int k = 0; k < 3; ++k) { m->light[k] = float(light[size_t(k)]); m->ambient[k] = 1.0f; m->maxColor[k] = 255.0f; }
        const double corners[4][2] = {{0, 0}, {0, 64}, {64, 0}, {64, 64}};
        std::array<GSVertex, 4> gv{};
        for (int i = 0; i < 4; ++i)
        {
            const V3 P = point(pl, corners[i][0], corners[i][1], 0.0);
            ps2x::native::Vertex mv{};
            for (int k = 0; k < 3; ++k) { mv.pos[k] = float(P[size_t(k)]); mv.normal[k] = float(pl.n[size_t(k)]); }
            m->vertices.push_back(mv);
            const auto s2 = proj(P);
            GSVertex &g = gv[size_t(i)];
            g.x = float(s2[0]) + 2048.0f; g.y = float(s2[1]) + 2048.0f; g.z = uint32_t(8.0e6 / P[2]);
            g.r = g.g = g.b = g.a = 128;
            g.q = float(1000.0 / P[2]);
            g.s = float(corners[i][0] / 64.0) * g.q;
            g.t = float(corners[i][1] / 64.0) * g.q;
        }
        GSNativeDraw draw;
        draw.mesh = m;
        for (uint16_t e : {uint16_t(2), uint16_t(3)})
        {
            GSPrimitiveBatch p{};
            p.state = drawState(slot * 24u, 170u + slot * 24u);
            p.state.prim.tme = true;
            p.state.context.tex0.tbp0 = texPage * 32u; p.state.context.tex0.tbw = 1; p.state.context.tex0.psm = 0;
            p.state.context.tex0.tw = 6; p.state.context.tex0.th = 6; p.state.context.tex0.tcc = 1;
            p.state.textureWidth = 64; p.state.textureHeight = 64;
            p.vertexCount = 3;
            for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gv[size_t(e - 2 + i)];
            draw.triangles.push_back(p);
            draw.meshIndex.push_back({uint16_t(e - 2), uint16_t(e - 1), e});
        }
        CHECK(b.SubmitNative(draw));
        b.Flush();
    };
    // the height map is read in the background: draw until it is on the GPU
    ps2x::native::Scene::setParallax(true);
    uint64_t found = 0;
    for (int tries = 0; tries < 300 && !found; ++tries)
    {
        const uint64_t before = ps2x::native::counters().parallaxDraws.load();
        drawFrame(6, tilted, page, V3{0, 0, 0});
        found = ps2x::native::counters().parallaxDraws.load() - before;
        if (!found) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(found != 0);
    const V3 none{0, 0, 0};
    ps2x::native::Scene::setParallax(false); drawFrame(0, tilted, page, none);
    ps2x::native::Scene::setParallax(true);  drawFrame(1, tilted, page, none);
    ps2x::native::Scene::setParallax(false); drawFrame(2, down, page, none);
    ps2x::native::Scene::setParallax(true);  drawFrame(3, down, page, none);
    drawFrame(4, down, page, lightLeft);
    drawFrame(5, tilted, plainPage, lightLeft);
    ps2x::native::Scene::setParallax(false); drawFrame(6, tilted, plainPage, lightLeft);
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    const auto word = [&](uint32_t slot, int x, int y) {
        uint32_t w;
        std::memcpy(&w, mem.data() + 4u * ParallelGS::swizzle_PS2(uint32_t(x), uint32_t(y), slot * 24u * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
        return w;
    };
    const auto isRed = [](uint32_t w) { return int(w & 0xFF) > int((w >> 8) & 0xFF) + 40; };
    const double D = ps2x::native::Scene::parallaxDepth();
    // the square's far edge (the one its top moves outward from): measured boundary minus the projected one, averaged
    // over 13 rows; returns the mean measured and the mean expected boundary
    const auto edge = [&](uint32_t slot, const Plane &pl, double h, int farEdge, double &measured, double &expected) {
        const double ue = farEdge > 0 ? 40.0 : 24.0;
        const auto a = proj(point(pl, ue, 26.0, h)), bb = proj(point(pl, ue, 38.0, h)), c0 = proj(point(pl, 32.0, 32.0, h));
        const int yc = int(std::lround(proj(point(pl, ue, 32.0, h))[1]));
        double sumM = 0.0, sumE = 0.0;
        int rows = 0;
        for (int y = yc - 6; y <= yc + 6; ++y)
        {
            const double yy = y + 0.5;
            const double xe = a[0] + (bb[0] - a[0]) * (yy - a[1]) / (bb[1] - a[1]);
            const int dir = xe > c0[0] ? 1 : -1;
            int x = int(std::lround(c0[0]));
            if (!isRed(word(slot, x, y))) continue;
            while (x > 0 && x < 255 && isRed(word(slot, x + dir, y))) x += dir;
            sumM += dir > 0 ? x + 1 : x;
            sumE += xe;
            ++rows;
        }
        measured = rows ? sumM / rows : -1e9;
        expected = rows ? sumE / rows : 1e9;
        return rows;
    };
    // which edge is far: the one the top moves outward from
    const double shift40 = proj(point(tilted, 40, 32, D))[0] - proj(point(tilted, 40, 32, 0))[0];
    const double side40 = proj(point(tilted, 40, 32, 0))[0] - proj(point(tilted, 32, 32, 0))[0];
    const int farEdge = shift40 * side40 > 0 ? 1 : -1;
    double offM, offE, onM, onE, downOffM, downOffE, downOnM, downOnE;
    const int r0 = edge(0, tilted, 0.0, farEdge, offM, offE), r1 = edge(1, tilted, D, farEdge, onM, onE);
    const int r2 = edge(2, down, 0.0, 1, downOffM, downOffE), r3 = edge(3, down, 0.0, 1, downOnM, downOnE);
    // criterion 3: the ground beside the square, straight down, lit from the left (u: along e1, from the ray's hit)
    double rightOn = 0, rightOff = 0, leftOn = 0, leftOff = 0;
    for (int y = 0; y < 192; ++y)
        for (int x = 0; x < 256; ++x)
        {
            const V3 d{(x + 0.5) / 1000.0, (y + 0.5) / 1000.0, 1.0};
            const double t = dot(C, down.n) / dot(d, down.n);
            const V3 P{d[0] * t, d[1] * t, d[2] * t};
            const double u = dot(add(P, C, -1.0), down.e1) + 32.0, v = dot(add(P, C, -1.0), down.e2) + 32.0;
            if (v < 28.0 || v > 36.0) continue;
            const double on = double((word(4, x, y) >> 8) & 0xFF), off = double((word(2, x, y) >> 8) & 0xFF);
            if (u > 40.3 && u < 41.3) { rightOn += on; rightOff += off; }
            if (u > 22.7 && u < 23.7) { leftOn += on; leftOff += off; }
        }
    uint32_t plainDiff = 0;
    for (int y = 0; y < 192; ++y)
        for (int x = 0; x < 256; ++x) plainDiff += word(5, x, y) != word(6, x, y);
    const double moved = onM - offM, movedExpected = onE - offE;
    std::printf("parallax: map found %llu; 60 degrees: far edge (u %d) off %.2f (expected %.2f, %d rows), on %.2f (expected %.2f, %d rows), "
                "moved %.2f px (expected %.2f, relief %.1f units); straight down: moved %.2f px (%d/%d rows); lit from the left: "
                "right of the square %.2f of the light, left %.2f; no height map: %u pixels differ from OFF\n",
                (unsigned long long)found, farEdge > 0 ? 40 : 24, offM, offE, r0, onM, onE, r1, moved, movedExpected, D,
                downOnM - downOffM, r2, r3, rightOff > 0 ? rightOn / rightOff : -1.0, leftOff > 0 ? leftOn / leftOff : -1.0, plainDiff);
    CHECK(r0 > 8 && r1 > 8 && r2 > 8 && r3 > 8);
    CHECK(std::fabs(offM - offE) <= 1.0 && std::fabs(onM - onE) <= 1.0);   // each where its geometry puts it
    CHECK(std::fabs(movedExpected) > 3.0 && std::fabs(moved - movedExpected) <= 1.0);   // criterion 2
    CHECK(std::fabs(downOnM - downOffM) < 0.5);
    CHECK(rightOff > 0 && rightOn <= 0.8 * rightOff);   // criterion 3
    CHECK(leftOff > 0 && leftOn >= 0.99 * leftOff);
    CHECK(plainDiff == 0u);   // criterion 1 (shader path)
    ps2x::native::Scene::setParallax(false);
    ps2x::native::Scene::setPerPixelLighting(true);
#ifdef _WIN32
    _putenv_s("PS2X_TEXTURES", "");
#else
    unsetenv("PS2X_TEXTURES");
    unsetenv("PS2X_TEXTURE_PACK");
#endif
    fs::remove_all(root, ec);
}

// Issue 131 (GROUND MODERN): decoded floor quads whose textures are mapped to materials (ground_materials.txt, materials
// folder), drawn through the backend. Criterion 1: GROUND GAME, or a texture not in the list, draws exactly as before.
// Criterion 2: the same point of the stage shows the same material colour from two cameras (moved and turned; +-1 per
// channel at 20 points). Criterion 3: a material with one marked texel, seen from above over 16x16 repeats: no two
// repeats show the mark at the same offset; the picture's average colour within 2 % of the material's. Criterion 4: a
// dark-red game texture with a grey material: 8x8-pixel block averages within 6 % of GROUND GAME's.
namespace ground131
{
using V3 = std::array<double, 3>;
V3 add(V3 a, V3 b, double k = 1.0) { return {a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k}; }
double dot(V3 a, V3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 cross(V3 a, V3 b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
V3 unit(V3 a) { const double l = std::sqrt(dot(a, a)); return {a[0] / l, a[1] / l, a[2] / l}; }
struct Camera { double R[3][3]; V3 t; };
// a camera looking along `forward` (stage space; y is the floor's normal), the point C at picture pixel (128, 96), Z 500
Camera look(V3 forward, V3 C, V3 upHint = {0.0, 1.0, 0.0})
{
    const V3 f = unit(forward), r = unit(cross(f, upHint)), d = cross(f, r);
    Camera c;
    for (int k = 0; k < 3; ++k) { c.R[0][k] = r[size_t(k)]; c.R[1][k] = d[size_t(k)]; c.R[2][k] = f[size_t(k)]; }
    const V3 want{0.128 * 500.0, 0.096 * 500.0, 500.0};
    V3 rc{};
    for (int i = 0; i < 3; ++i) rc[size_t(i)] = c.R[i][0] * C[0] + c.R[i][1] * C[1] + c.R[i][2] * C[2];
    c.t = add(want, rc, -1.0);
    return c;
}
V3 toView(const Camera &c, V3 P)
{
    V3 v{};
    for (int i = 0; i < 3; ++i) v[size_t(i)] = c.R[i][0] * P[0] + c.R[i][1] * P[1] + c.R[i][2] * P[2] + c.t[size_t(i)];
    return v;
}
// the floor (stage y = 0) under picture pixel (x, y) (pixel units, centres at .5)
V3 floorAt(const Camera &c, double x, double y)
{
    const V3 d{x / 1000.0, y / 1000.0, 1.0};
    const V3 n{c.R[0][1], c.R[1][1], c.R[2][1]};   // the stage's y axis in view space: the floor is dot(n, v) = dot(n, t)
    const double k = dot(n, c.t) / dot(d, n);
    const V3 rel = add(V3{d[0] * k, d[1] * k, d[2] * k}, c.t, -1.0);
    return {c.R[0][0] * rel[0] + c.R[1][0] * rel[1] + c.R[2][0] * rel[2], c.R[0][1] * rel[0] + c.R[1][1] * rel[1] + c.R[2][1] * rel[2],
            c.R[0][2] * rel[0] + c.R[1][2] * rel[1] + c.R[2][2] * rel[2]};
}
}

// Issue 137 criterion 1: a material keeps its grain on a slope. A square tilted about the stage's z axis, seen square
// on; the grid material (one wave per 16 units, repeated as it is) is measured along the slope: the distance between
// the picture row's crossings of its mean. Flat: 16 units. `upNormals`: the mesh's normals point straight up although
// the triangle is tilted (measured on the hills: a fifth of their triangles are more than 30 degrees off).
void slopeChecks(uint32_t page, const std::vector<uint32_t> &img)
{
    using namespace ground131;
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &e) { std::printf("SKIP ground slopes: %s\n", e.what()); return; }
    {
        GSTransferCommand c{};
        c.bitbltbuf.dbp = page * 32u; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
        c.trxreg.rrw = 64; c.trxreg.rrh = 64; c.direction = 0;
        b.BeginTransfer(c);
        b.UploadImage(reinterpret_cast<const uint8_t *>(img.data()), uint32_t(64 * 64 * 4));
    }
    const double kPi = 3.14159265358979;
    const V3 C{100.0, 0.0, 200.0};
    const auto drawSlope = [&](uint32_t slot, double tiltDegrees, bool upNormals) {
        const double th = tiltDegrees * kPi / 180.0;
        const V3 along{std::cos(th), -std::sin(th), 0.0}, across{0.0, 0.0, 1.0};
        const V3 normal{std::sin(th), std::cos(th), 0.0};
        const Camera cam = look(normal, C, across);   // square on: the slope's direction is the picture's x
        auto m = std::make_shared<ps2x::native::Batch>();
        m->kind = ps2x::native::Kind::Terrain;
        m->camera = {1000.0f, 1000.0f, 2048.0f, 2048.0f, 0.0f, 8.0e6f};
        for (int r = 0; r < 3; ++r)
        {
            for (int k = 0; k < 3; ++k) m->modelToView[r][k] = float(cam.R[r][k]);
            m->modelToView[r][3] = float(cam.t[size_t(r)]);
            m->ambient[r] = 1.0f;
            m->maxColor[r] = 255.0f;
        }
        const double corners[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
        std::array<GSVertex, 4> gv{};
        for (int i = 0; i < 4; ++i)
        {
            const V3 P = add(add(C, along, (corners[i][0] - 0.5) * 110.0), across, (corners[i][1] - 0.5) * 110.0);
            const V3 v = toView(cam, P);
            const V3 n = upNormals ? V3{0.0, 1.0, 0.0} : normal;
            ps2x::native::Vertex mv{};
            for (int k = 0; k < 3; ++k)
            {
                mv.pos[k] = float(v[size_t(k)]);
                mv.normal[k] = float(cam.R[k][0] * n[0] + cam.R[k][1] * n[1] + cam.R[k][2] * n[2]);
            }
            m->vertices.push_back(mv);
            GSVertex &g = gv[size_t(i)];
            g.x = float(1000.0 * v[0] / v[2]) + 2048.0f; g.y = float(1000.0 * v[1] / v[2]) + 2048.0f; g.z = uint32_t(8.0e6 / v[2]);
            g.r = g.g = g.b = g.a = 128;
            g.q = float(1000.0 / v[2]);
            g.s = float(corners[i][0]) * g.q;
            g.t = float(corners[i][1]) * g.q;
        }
        GSNativeDraw draw;
        draw.mesh = m;
        for (uint16_t e : {uint16_t(2), uint16_t(3)})
        {
            GSPrimitiveBatch p{};
            p.state = drawState(slot * 24u, 170u + slot * 24u);
            p.state.prim.tme = true;
            p.state.context.tex0.tbp0 = page * 32u; p.state.context.tex0.tbw = 1; p.state.context.tex0.psm = 0;
            p.state.context.tex0.tw = 6; p.state.context.tex0.th = 6; p.state.context.tex0.tcc = 1;
            p.state.textureWidth = 64; p.state.textureHeight = 64;
            p.vertexCount = 3;
            for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gv[size_t(e - 2 + i)];
            draw.triangles.push_back(p);
            draw.meshIndex.push_back({uint16_t(e - 2), uint16_t(e - 1), e});
        }
        CHECK(b.SubmitNative(draw));
        b.Flush();
    };
    ps2x::native::Scene::setGroundModern(true);
    uint64_t found = 0;
    for (int tries = 0; tries < 50 && !found; ++tries)   // (the material's images load in the background)
    {
        const uint64_t before = ps2x::native::counters().groundMaterialDraws.load();
        drawSlope(5, 0.0, false);
        found = ps2x::native::counters().groundMaterialDraws.load() - before;
    }
    CHECK(found != 0);
    drawSlope(0, 0.0, false);
    drawSlope(1, 60.0, false);
    drawSlope(2, 60.0, true);
    drawSlope(3, 45.0, false);
    drawSlope(4, 80.0, true);
    ps2x::native::Scene::setGroundModern(false);
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    // the wave's length along picture row 96, in stage units (2 pixels a unit at the square's depth)
    const auto period = [&](uint32_t slot) {
        std::vector<double> v;
        for (int x = 40; x < 216; ++x)
        {
            uint32_t w;
            std::memcpy(&w, mem.data() + 4u * ParallelGS::swizzle_PS2(uint32_t(x), 96u, slot * 24u * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
            v.push_back(double(w & 0xFFu));
        }
        double mean = 0.0;
        for (double x : v) mean += x;
        mean /= double(v.size());
        std::vector<double> crossings;
        for (size_t i = 1; i < v.size(); ++i)
            if ((v[i - 1] - mean) * (v[i] - mean) < 0.0) crossings.push_back(double(i - 1) + (mean - v[i - 1]) / (v[i] - v[i - 1]));
        return crossings.size() >= 2 ? (crossings.back() - crossings.front()) / double(crossings.size() - 1) : 0.0;   // half a wave, pixels = units
    };
    const double flat = period(0), s60 = period(1), s60up = period(2), s45 = period(3), s80up = period(4);
    std::printf("ground slopes: wave along the slope (stage units; flat %.2f): 60 degrees %.2f (%.1f %% off), 60 degrees with "
                "level normals %.2f (%.1f %% off), 45 degrees %.2f, 80 degrees with level normals %.2f\n",
                flat, s60, flat > 0 ? (s60 / flat - 1.0) * 100.0 : 0.0, s60up, flat > 0 ? (s60up / flat - 1.0) * 100.0 : 0.0, s45, s80up);
    CHECK(flat > 15.0 && flat < 17.0);
    CHECK(s60 > 0.0 && std::fabs(s60 / flat - 1.0) <= 0.15);       // criterion 1 as approved
    CHECK(s60up > 0.0 && std::fabs(s60up / flat - 1.0) <= 0.15);   // the same with the normals the hills really have
}

// Issue 138 criteria 2 and 3: the fine near ground follows the material's height map. A level stage of 2 x 2 cells
// seen from 400 units straight above (one picture pixel = 0.3 of the finest grid step = 2.34375 units), view depth
// read back from Z. Band material (relief 20, the left half of each 400-unit repeat high): the high band's middle
// is 10 nearer and the low band's 10 farther (+-10 %); a material with a level height map stays level; the camera
// moved by one pixel's worth: every pixel has the depth its neighbour had (within 1 % of the relief).
void reliefChecks(uint32_t bandPage, const std::vector<uint32_t> &bandImg, uint32_t flatPage, const std::vector<uint32_t> &flatImg)
{
    namespace n = ps2x::native;
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &e) { std::printf("SKIP ground relief: %s\n", e.what()); return; }
    const auto upload = [&](uint32_t page, const std::vector<uint32_t> &img) {
        GSTransferCommand c{};
        c.bitbltbuf.dbp = page * 32u; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
        c.trxreg.rrw = 64; c.trxreg.rrh = 64; c.direction = 0;
        b.BeginTransfer(c);
        b.UploadImage(reinterpret_cast<const uint8_t *>(img.data()), uint32_t(64 * 64 * 4));
    };
    upload(bandPage, bandImg);
    upload(flatPage, flatImg);
    const auto stage = [&](uint32_t page) {
        auto ground = std::make_shared<n::StageGround>();
        ground->entry = int(page);
        n::StageGroundChunk ch;
        ch.lo[0] = 0; ch.lo[1] = -1; ch.lo[2] = 0; ch.hi[0] = 1000; ch.hi[1] = 1; ch.hi[2] = 1000;
        for (int cz = 0; cz < 2; ++cz)
            for (int cx = 0; cx < 2; ++cx)
            {
                const uint32_t base = uint32_t(ground->vertices.size());
                const int px[4] = {cx, cx, cx + 1, cx + 1}, pz[4] = {cz, cz + 1, cz, cz + 1};
                for (int q = 0; q < 4; ++q)
                {
                    n::StageGroundVertex v;
                    v.pos[0] = 500.0f * float(px[q]); v.pos[2] = 500.0f * float(pz[q]);
                    v.normal[1] = -1.0f;
                    v.uv[0][0] = float(px[q]); v.uv[0][1] = float(pz[q]);
                    v.rgba[0] = v.rgba[1] = v.rgba[2] = v.rgba[3] = 128;
                    ground->vertices.push_back(v);
                }
                for (uint32_t k : {0u, 1u, 2u, 2u, 1u, 3u}) ground->indices.push_back(base + k);
            }
        n::StageGroundGroup g;
        g.regs[0].tex0 = specTex0(page);
        g.indexCount = 24;
        for (auto &L : ch.levels) { L.vertexCount = 16; L.groups.push_back(g); }
        ground->chunks.push_back(ch);
        return ground;
    };
    const float unitsPerPixel = 500.0f / 64.0f * 0.3f, fx = 400.0f / unitsPerPixel;
    // a picture's buffers: slots 0-6 24 pages apart (colour from page 0, Z from page 170), slots 7 and 8 behind them
    const auto fbpOf = [](uint32_t slot) { return slot < 7u ? slot * 24u : 338u + (slot - 7u) * 24u; };
    const auto zbpOf = [](uint32_t slot) { return slot < 7u ? 170u + slot * 24u : 386u + (slot - 7u) * 24u; };
    const auto frame = [&](uint32_t slot, uint32_t page, float camX, const float (*mv)[4] = nullptr, bool blend = false) {
        auto m = std::make_shared<n::Batch>();
        m->kind = n::Kind::Terrain;
        m->groundLayout = 1;
        m->camera = {fx, fx, 2048.0f + 128.0f, 2048.0f + 96.0f, 0.0f, 8.0e7f};
        // straight above (camX, 500): view x = stage x, view y = stage z, view depth = stage y + 400 (y is down)
        m->modelToView[0][0] = 1.0f; m->modelToView[0][3] = -camX;
        m->modelToView[1][2] = 1.0f; m->modelToView[1][3] = -500.0f;
        m->modelToView[2][1] = 1.0f; m->modelToView[2][3] = 400.0f;
        if (mv)
            for (int r = 0; r < 3; ++r) for (int c = 0; c < 4; ++c) m->modelToView[r][c] = mv[r][c];
        for (int r = 0; r < 3; ++r) { m->ambient[r] = 1.0f; m->maxColor[r] = 255.0f; }
        const float q[4][2] = {{-8, -8}, {-8, 8}, {8, -8}, {8, 8}};
        std::array<GSVertex, 4> gv{};
        for (int i = 0; i < 4; ++i)
        {
            n::Vertex mv{};
            mv.pos[0] = q[i][0]; mv.pos[1] = q[i][1]; mv.pos[2] = 400.0f; mv.normal[2] = -1.0f;
            mv.color[0] = mv.color[1] = mv.color[2] = 128.0f;
            m->vertices.push_back(mv);
            GSVertex &g = gv[size_t(i)];
            g.x = fx * q[i][0] / 400.0f + 2048.0f + 128.0f; g.y = fx * q[i][1] / 400.0f + 2048.0f + 96.0f; g.z = 8.0e7 / 400.0;
            g.r = g.g = g.b = g.a = 128; g.q = 1.0f / 400.0f;
        }
        GSNativeDraw draw;
        draw.mesh = m;
        for (uint16_t e : {uint16_t(2), uint16_t(3)})
        {
            GSPrimitiveBatch p{};
            p.state = drawState(fbpOf(slot), zbpOf(slot));
            p.state.prim.type = GS_PRIM_TRIANGLE;
            p.state.prim.tme = true;
            p.state.prim.abe = blend;
            p.state.context.tex0.tbp0 = page * 32u; p.state.context.tex0.tbw = 1; p.state.context.tex0.psm = 0;
            p.state.context.tex0.tw = 6; p.state.context.tex0.th = 6; p.state.context.tex0.tcc = 1;
            p.state.textureWidth = 64; p.state.textureHeight = 64;
            p.vertexCount = 3;
            for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gv[size_t(e - 2 + i)];
            draw.triangles.push_back(p);
            draw.meshIndex.push_back({uint16_t(e - 2), uint16_t(e - 1), e});
        }
        n::noteGameFrameEnd();
        CHECK(b.SubmitNative(draw));
        b.Flush();
    };
    n::Scene::setGroundModern(true);
    n::Scene::setStageGroundFull(true);
    const auto bandStage = stage(bandPage), flatStage = stage(flatPage);
    // Issue 141 (materials mixed where they meet): a level stage of 2 x 2 cells seen from above, one column (or row)
    // one floor texture (red) and the other another (blue). Each cell names the other texture and its corners carry
    // that texture's share: a half on the line, nothing on the far side.
    const uint32_t redPage = 450u, bluePage = 460u;
    upload(redPage, flatImg);    // (opaque texels: the draws take the texture's alpha)
    upload(bluePage, flatImg);
    const auto twoStage = [&](int entry, bool mixed, bool alongZ) {
        auto ground = std::make_shared<n::StageGround>();
        ground->entry = entry;
        ground->textureTex0 = {specTex0(redPage), specTex0(bluePage)};
        n::StageGroundChunk ch;
        ch.lo[0] = 0; ch.lo[1] = -1; ch.lo[2] = 0; ch.hi[0] = 1000; ch.hi[1] = 1; ch.hi[2] = 1000;
        std::vector<n::StageGroundGroup> groups;
        for (int side = 0; side < 2; ++side)
        {
            n::StageGroundGroup g;
            g.regs[0].tex0 = specTex0(side ? bluePage : redPage);
            if (mixed) g.other.tex0 = specTex0(side ? redPage : bluePage);
            g.firstIndex = uint32_t(ground->indices.size());
            for (int along = 0; along < 2; ++along)
            {
                const int cx = alongZ ? along : side, cz = alongZ ? side : along;
                const uint32_t base = uint32_t(ground->vertices.size());
                const int px[4] = {cx, cx, cx + 1, cx + 1}, pz[4] = {cz, cz + 1, cz, cz + 1};
                for (int q = 0; q < 4; ++q)
                {
                    n::StageGroundVertex v;
                    v.pos[0] = 500.0f * float(px[q]); v.pos[2] = 500.0f * float(pz[q]);
                    v.normal[1] = -1.0f;
                    v.uv[0][0] = float(px[q]); v.uv[0][1] = float(pz[q]);
                    v.rgba[0] = v.rgba[1] = v.rgba[2] = v.rgba[3] = 128;
                    v.share = (alongZ ? pz[q] : px[q]) == 1 ? 0.5f : 0.0f;
                    ground->vertices.push_back(v);
                }
                for (uint32_t k : {0u, 1u, 2u, 2u, 1u, 3u}) ground->indices.push_back(base + k);
            }
            g.indexCount = 12;
            groups.push_back(g);
        }
        for (auto &L : ch.levels) { L.vertexCount = uint32_t(ground->vertices.size()); L.groups = groups; }
        ground->chunks.push_back(ch);
        return ground;
    };
    n::setGroundNear(false);
    n::setGroundMix(true);
    {
        const auto show = [&](uint32_t slot, const std::shared_ptr<n::StageGround> &g, bool fine) {
            n::setGroundNear(fine);
            n::setStageGround(g);
            uint64_t got = 0;
            for (int tries = 0; tries < 50 && !got; ++tries)   // (the material's files are read in the background)
            {
                const uint64_t before = n::counters().groundMaterialDraws.load();
                frame(slot, redPage, 500.0f, nullptr, true);
                got = n::counters().groundMaterialDraws.load() - before;
            }
            CHECK(got != 0);
            for (int tries = 0; tries < 3; ++tries) frame(slot, redPage, 500.0f, nullptr, true);
        };
        show(4, twoStage(1370, true, false), false);    // mixed, coarse cells
        show(5, twoStage(1371, true, true), false);     // heights decide: the band material (red, z < 500) against the level one
        show(6, twoStage(1370, true, false), true);     // mixed, fine cells
        // one material: the same picture with the mixing on and off
        show(7, flatStage, false);
        n::setGroundMix(false);
        show(8, flatStage, false);
        n::setGroundMix(true);
        n::setGroundNear(false);
        n::setStageGround(nullptr);
    }
    n::setGroundNear(true);
    n::setStageGround(bandStage);
    uint64_t found = 0;
    for (int tries = 0; tries < 50 && !found; ++tries)   // (the material's files are read in the background)
    {
        const uint64_t before = n::counters().groundMaterialDraws.load();
        frame(0, bandPage, 500.0f);
        found = n::counters().groundMaterialDraws.load() - before;
    }
    CHECK(found != 0);
    frame(0, bandPage, 500.0f);
    frame(1, bandPage, 500.0f + unitsPerPixel);
    n::setStageGround(flatStage);
    for (int tries = 0; tries < 3; ++tries) frame(2, flatPage, 500.0f);
    // Criterion 4 (M3): no gaps. A level stage of 2 x 8 cells, the left column the band material and the right the
    // level one, seen low along its length (300 above, 20 degrees down), so its cells are made with 64, 32 and 16
    // steps: every pixel whose ray meets the stage (40 units inside its outline) is covered.
    const float cs = std::cos(20.0f * 3.14159265f / 180.0f), sn = std::sin(20.0f * 3.14159265f / 180.0f);
    const float eye[3] = {500.0f, -300.0f, -100.0f};
    float lowView[3][4] = {{1.0f, 0.0f, 0.0f, 0.0f}, {0.0f, -cs, sn, 0.0f}, {0.0f, sn, cs, 0.0f}};
    for (int r = 0; r < 3; ++r) lowView[r][3] = -(lowView[r][0] * eye[0] + lowView[r][1] * eye[1] + lowView[r][2] * eye[2]);
    {
        auto ground = std::make_shared<n::StageGround>();
        ground->entry = 1380;
        n::StageGroundChunk ch;
        ch.lo[0] = 0; ch.lo[1] = -1; ch.lo[2] = 0; ch.hi[0] = 1000; ch.hi[1] = 1; ch.hi[2] = 4000;
        for (int cx = 0; cx < 2; ++cx)        // (a column after the other: each is one group)
            for (int cz = 0; cz < 8; ++cz)
            {
                const uint32_t base = uint32_t(ground->vertices.size());
                const int px[4] = {cx, cx, cx + 1, cx + 1}, pz[4] = {cz, cz + 1, cz, cz + 1};
                for (int q = 0; q < 4; ++q)
                {
                    n::StageGroundVertex v;
                    v.pos[0] = 500.0f * float(px[q]); v.pos[2] = 500.0f * float(pz[q]);
                    v.normal[1] = -1.0f;
                    v.uv[0][0] = float(px[q]); v.uv[0][1] = float(pz[q]);
                    v.rgba[0] = v.rgba[1] = v.rgba[2] = v.rgba[3] = 128;
                    ground->vertices.push_back(v);
                }
                for (uint32_t k : {0u, 1u, 2u, 2u, 1u, 3u}) ground->indices.push_back(base + k);
            }
        n::StageGroundGroup g0, g1;
        g0.regs[0].tex0 = specTex0(bandPage); g0.firstIndex = 0; g0.indexCount = 48;
        g1.regs[0].tex0 = specTex0(flatPage); g1.firstIndex = 48; g1.indexCount = 48;
        for (auto &L : ch.levels) { L.vertexCount = 64; L.groups.push_back(g0); L.groups.push_back(g1); }
        ground->chunks.push_back(ch);
        n::setStageGround(ground);
        for (int tries = 0; tries < 3; ++tries) frame(3, bandPage, 0.0f, lowView);
    }
    n::setGroundNear(false);
    n::Scene::setStageGroundFull(false);
    n::setStageGround(nullptr);
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    const auto depth = [&](uint32_t slot, int x, int y) {
        uint32_t w;
        std::memcpy(&w, mem.data() + 4u * ParallelGS::swizzle_PS2(uint32_t(x), uint32_t(y), (170u + slot * 24u) * 32u, 4u, 0x30u | (uint32_t(g_zpsm) & 15u), uint32_t(mem.size()) - 1u), 4);   // (the Z formats' own block order)
        w &= 0xFFFFFFu;
        return w ? 8.0e7 / double(w) : 0.0;
    };
    // stage x at pixel centre px: 500 + (px + 0.5 - 128) * unitsPerPixel; the high band's middle is x = 500 (and 100,
    // 900), the low band's x = 300 and 700
    const auto pixelOf = [&](double x) { return int(std::lround(128.0 + (x - 500.0) / unitsPerPixel - 0.5)); };
    const double high = depth(0, pixelOf(500.0), 96), low = depth(0, pixelOf(300.0), 96), low2 = depth(0, pixelOf(700.0), 60);
    double flatWorst = 0.0, moveWorst = 0.0;
    uint32_t holes = 0, moved = 0;
    for (int y = 0; y < 192; ++y)
        for (int x = 0; x < 256; ++x)
        {
            const double a = depth(0, x, y), f = depth(2, x, y);
            holes += a == 0.0 || f == 0.0;
            flatWorst = std::max(flatWorst, std::fabs(f - 400.0));
            if (x >= 1)   // the camera one pixel to the right: the ground one pixel to the left
            {
                const double d = std::fabs(depth(1, x - 1, y) - a);
                moveWorst = std::max(moveWorst, d);
                moved += d > 0.2;
            }
        }
    std::printf("ground relief: high band %.2f, low band %.2f / %.2f (level 400, relief 20); level material worst %.3f off; "
                "holes %u; camera moved by 0.3 of a step: %u pixels changed by more than 0.2, worst %.3f\n",
                high, low, low2, flatWorst, holes, moved, moveWorst);
    CHECK(std::fabs((400.0 - high) - 10.0) <= 1.0);
    CHECK(std::fabs((low - 400.0) - 10.0) <= 1.0 && std::fabs((low2 - 400.0) - 10.0) <= 1.0);
    CHECK(flatWorst <= 0.05);
    CHECK(holes == 0u);
    CHECK(moved == 0u);
    {
        const auto rb = [&](uint32_t slot, int x, int y) {
            uint32_t w;
            std::memcpy(&w, mem.data() + 4u * ParallelGS::swizzle_PS2(uint32_t(x), uint32_t(y), fbpOf(slot) * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
            return std::array<double, 2>{double(w & 255u), double((w >> 16) & 255u)};
        };
        // how blue a pixel is between the red side (0) and the blue side (1), from the two channels' ratio
        const auto blueOf = [](const std::array<double, 2> &c) { return c[1] / std::max(c[0] + c[1], 1.0); };
        const auto pr = rb(4, 0, 96), pb = rb(4, 255, 96);   // 300 units either side of the line: each side's own material
        const double red = blueOf(pr), blue = blueOf(pb);
        const auto share = [&](uint32_t slot, int x, int y) { return (blueOf(rb(slot, x, y)) - red) / std::max(blue - red, 1e-6); };
        CHECK(pr[0] > pr[1] + 40.0 && pb[1] > pb[0] + 40.0);                                  // the two sides are red and blue
        for (const uint32_t slot : {4u, 6u})   // criterion 1, coarse and fine cells
        {
            double first = share(slot, 0, 96), last = share(slot, 255, 96), back = 0.0, step = 0.0, prev = first;
            for (int x = 1; x < 256; ++x)
            {
                const double v = share(slot, x, 96);
                back = std::max(back, prev - v);
                step = std::max(step, std::fabs(v - prev));
                prev = v;
            }
            std::printf("ground mix (%s cells): blue share %.2f at the left edge, %.2f at the line, %.2f at the right edge; "
                        "largest step back %.3f, largest step %.3f\n", slot == 4u ? "coarse" : "fine", first, share(slot, 128, 96), last, back, step);
            CHECK(first <= 0.05 && last >= 0.95);
            CHECK(back <= 0.02);
            CHECK(step <= 0.1);
        }
        // criterion 2: at the line (rows 95 and 96: z just under and over 500) the band material's high band
        // (x 400..600: pixel 128) shows it (red), its low band (x 300: pixel 43) shows the other (blue)
        std::printf("ground mix (heights): blue share at the line, high band %.2f / %.2f, low band %.2f / %.2f\n",
                    share(5, 128, 95), share(5, 128, 96), share(5, 43, 95), share(5, 43, 96));
        CHECK(share(5, 128, 95) <= 0.2 && share(5, 128, 96) <= 0.2);
        CHECK(share(5, 43, 95) >= 0.8 && share(5, 43, 96) >= 0.8);
        // criterion 3: one material: the same bytes with the mixing on and off
        uint32_t differ = 0;
        for (int y = 0; y < 192; ++y)
            for (int x = 0; x < 256; ++x)
            {
                const auto a = rb(7, x, y), c = rb(8, x, y);
                differ += a[0] != c[0] || a[1] != c[1];
            }
        std::printf("ground mix (one material): pixels that differ with the mixing off %u\n", differ);
        CHECK(differ == 0u);
    }
    uint32_t inside = 0, gaps = 0;
    for (int y = 0; y < 192; ++y)
        for (int x = 0; x < 256; ++x)
        {
            const float dx = (float(x) + 0.5f - 128.0f) / fx, dy = (float(y) + 0.5f - 96.0f) / fx;
            float dir[3];
            for (int c = 0; c < 3; ++c) dir[c] = lowView[0][c] * dx + lowView[1][c] * dy + lowView[2][c];
            if (dir[1] <= 1e-4f) continue;
            const float t = -eye[1] / dir[1], hx = eye[0] + t * dir[0], hz = eye[2] + t * dir[2];
            if (hx < 40.0f || hx > 960.0f || hz < 40.0f || hz > 3960.0f) continue;
            ++inside;
            gaps += depth(3, x, y) == 0.0;
        }
    std::printf("ground gaps: 2 x 8 cells of two materials seen low (64, 32 and 16 steps): pixels inside the stage %u, not covered %u\n", inside, gaps);
    CHECK(inside > 3000u);
    CHECK(gaps == 0u);
    // Issue 146 (the floor from the stage's weight map): the two columns of twoStage without shares, with a weight map
    // (16 x 16 texels over the 2 x 2 cells): red left of texel 6, blue from texel 10 on, even steps between. Drawn
    // into slots 4 (coarse cells), 6 (fine cells) and 5 (the switch off: the per-cell path, a hard line), which
    // were read above. The two materials flow into each other over the map's ramp.
    {
        const auto rbOf = [&](const std::vector<uint8_t> &m, uint32_t slot, int x, int y) {
            uint32_t w;
            std::memcpy(&w, m.data() + 4u * ParallelGS::swizzle_PS2(uint32_t(x), uint32_t(y), fbpOf(slot) * 32u, 4u, 0x00, uint32_t(m.size()) - 1u), 4);
            return std::array<double, 2>{double(w & 255u), double((w >> 16) & 255u)};
        };
        const auto blueOf = [](const std::array<double, 2> &c) { return c[1] / std::max(c[0] + c[1], 1.0); };
        const double red = blueOf(rbOf(mem, 4, 0, 96)), blue = blueOf(rbOf(mem, 4, 255, 96));   // each side's own material
        const auto mapped = [&](int entry) {
            auto g = twoStage(entry, false, false);
            g->gridW = g->gridD = 3;
            g->spacing = 500.0f;
            g->weightW = g->weightH = 16;
            g->weightLayers = 1;
            g->weightTextures = 2;
            g->weights.resize(16u * 16u * 4u, 0);
            for (uint32_t z = 0; z < 16u; ++z)
                for (uint32_t x = 0; x < 16u; ++x)
                {
                    const int bl = x < 6u ? 0 : x >= 10u ? 255 : int(x - 5u) * 51;
                    g->weights[(z * 16u + x) * 4u + 0u] = uint8_t(255 - bl);
                    g->weights[(z * 16u + x) * 4u + 1u] = uint8_t(bl);
                }
            return g;
        };
        const auto show = [&](uint32_t slot, const std::shared_ptr<n::StageGround> &g, bool fine) {
            n::setGroundNear(fine);
            n::setStageGround(g);
            for (int tries = 0; tries < 4; ++tries) frame(slot, redPage, 500.0f, nullptr, true);
        };
        n::Scene::setStageGroundFull(true);
        n::setGroundSplat(true);
        show(4, mapped(1370), false);
        show(6, mapped(1370), true);
        n::setGroundSplat(false);
        show(5, mapped(1370), false);
        n::setGroundSplat(true);
        n::setGroundNear(false);
        n::Scene::setStageGroundFull(false);
        n::setStageGround(nullptr);
        std::vector<uint8_t> mem2;
        b.SnapshotVram(mem2);
        const auto share = [&](uint32_t slot, int x, int y) { return (blueOf(rbOf(mem2, slot, x, y)) - red) / std::max(blue - red, 1e-6); };
        double hard = 0.0;
        for (int x = 1; x < 256; ++x) hard = std::max(hard, std::fabs(share(5, x, 96) - share(5, x - 1, 96)));
        for (const uint32_t slot : {4u, 6u})
        {
            double first = share(slot, 0, 96), last = share(slot, 255, 96), back = 0.0, step = 0.0, prev = first;
            for (int x = 1; x < 256; ++x)
            {
                const double v = share(slot, x, 96);
                back = std::max(back, prev - v);
                step = std::max(step, std::fabs(v - prev));
                prev = v;
            }
            std::printf("ground weight map (%s cells): blue share %.2f at the left edge, %.2f at the line, %.2f at the right edge; "
                        "largest step back %.3f, largest step %.3f (per-cell path: %.3f)\n", slot == 4u ? "coarse" : "fine", first,
                        share(slot, 128, 96), last, back, step, hard);
            CHECK(first <= 0.05 && last >= 0.95);
            CHECK(back <= 0.02);
            CHECK(step <= 0.1);
            CHECK(share(slot, 128, 96) >= 0.2 && share(slot, 128, 96) <= 0.8);
        }
        CHECK(hard >= 0.5);
    }
}

void groundMaterialChecks()
{
    using namespace ground131;
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "dw5xl_native_ground_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    const fs::path serial = root / "NATIVE-DRAW-TESTELF";
    fs::create_directories(serial / "replacements", ec);
#ifdef _WIN32
    _putenv_s("PS2X_TEXTURES", root.string().c_str());
    _putenv_s("PS2X_TEXTURE_PACK", "0");
#else
    setenv("PS2X_TEXTURES", root.string().c_str(), 1);
    setenv("PS2X_TEXTURE_PACK", "0", 1);
#endif
    // game textures (64x64 CT32): 0 grey (smooth material), 1 grey (marked material), 2 two reds in 16-texel blocks
    // (noisy grey material), 3 grey with other texels (not in the list)
    const uint32_t pages[6] = {450u, 460u, 470u, 480u, 490u, 500u};   // 4: issue 137 (grey, the grid material); 5: issue 138 (band)
    std::vector<std::vector<uint32_t>> imgs(6, std::vector<uint32_t>(64 * 64, 0x80808080u));
    for (uint32_t &w : imgs[5]) w = 0x80848080u;
    for (uint32_t &w : imgs[4]) w = 0x80838080u;
    for (uint32_t &w : imgs[1]) w = 0x80818080u;
    for (uint32_t y = 0; y < 64; ++y)
        for (uint32_t x = 0; x < 64; ++x) imgs[2][y * 64 + x] = ((x / 16 + y / 16) & 1) ? 0x80201C78u : 0x80141050u;
    for (uint32_t &w : imgs[3]) w = 0x80828080u;
    // materials: smooth (one soft wave per repeat), mark (16x16 grey, one red texel), noise (grey 128 +- 40)
    const auto writeMaterial = [&](const char *name, uint32_t side, float size, const std::function<uint32_t(uint32_t, uint32_t)> &albedo) {
        const fs::path f = root / "materials" / name;
        fs::create_directories(f, ec);
        std::vector<uint32_t> a(side * side), n(side * side, 0xFF80FFFFu & 0xFF8080FFu);
        for (uint32_t y = 0; y < side; ++y)
            for (uint32_t x = 0; x < side; ++x) a[y * side + x] = albedo(x, y);
        for (uint32_t &v : n) v = 0xFF808080u;   // flat normal, roughness 128
        CHECK(ps2x::gs::savePngRgba8((f / "albedo.png").string(), a.data(), int(side), int(side)));
        CHECK(ps2x::gs::savePngRgba8((f / "normal.png").string(), n.data(), int(side), int(side)));
        std::FILE *t = std::fopen((f / "material.txt").string().c_str(), "w");
        if (t) { std::fprintf(t, "size %g\ndepth 0\n", size); std::fclose(t); }
    };
    const double kPi = 3.14159265358979;
    writeMaterial("smooth", 64, 64.0f, [&](uint32_t x, uint32_t y) {
        const uint32_t v = uint32_t(std::lround(128.0 + 50.0 * std::sin(2.0 * kPi * x / 64.0) * std::cos(2.0 * kPi * y / 64.0)));
        return 0x80000000u | (v << 16) | (v << 8) | v;
    });
    writeMaterial("mark", 16, 6.0f, [](uint32_t x, uint32_t y) { return x == 5 && y == 9 ? 0x800000FFu : 0x80808080u; });
    writeMaterial("noise", 64, 32.0f, [](uint32_t x, uint32_t y) {
        const uint32_t h = (x * 73856093u) ^ (y * 19349663u);
        const uint32_t v = 88u + (((h >> 7) ^ (h >> 13)) % 81u);
        return 0x80000000u | (v << 16) | (v << 8) | v;
    });
    // issue 137: a pattern repeated as it is, one wave per 16 stage units along both of its directions
    writeMaterial("grid", 64, 16.0f, [&](uint32_t x, uint32_t y) {
        const uint32_t v = uint32_t(std::lround(128.0 + 50.0 * std::sin(2.0 * kPi * x / 64.0) + 50.0 * std::sin(2.0 * kPi * y / 64.0)));
        return 0x80000000u | (v << 16) | (v << 8) | v;
    });
    if (std::FILE *t = std::fopen((root / "materials" / "grid" / "material.txt").string().c_str(), "a")) { std::fputs("tiling regular\ndepth 20\n", t); std::fclose(t); }
    // issue 138: a height map of one raised band per repeat (the left half high, the right half low), 400 units a
    // repeat, relief 20 units, repeated as it is
    // issue 141: a level material of middle height, the same everywhere
    writeMaterial("half", 64, 400.0f, [](uint32_t, uint32_t) { return 0x80808080u; });
    if (std::FILE *t = std::fopen((root / "materials" / "half" / "material.txt").string().c_str(), "a")) { std::fputs("tiling regular\n", t); std::fclose(t); }
    writeMaterial("band", 64, 400.0f, [](uint32_t x, uint32_t) { return (x < 32u ? 0xFF000000u : 0x00000000u) | 0x808080u; });
    if (std::FILE *t = std::fopen((root / "materials" / "band" / "material.txt").string().c_str(), "a")) { std::fputs("tiling regular\ndepth 20\n", t); std::fclose(t); }
    {
        auto namer = ps2x::gs::GSTextureReplacer::createForTest();
        std::FILE *list = std::fopen((serial / "ground_materials.txt").string().c_str(), "w");
        // issue 137 borderChecks: a stage's two floor textures by number, the same level material in red and in blue
        if (list) std::fputs("stage 1370 0 half tint 200 40 40\nstage 1370 1 half tint 40 40 200\n"
                             "stage 1371 0 band tint 200 40 40\nstage 1371 1 half tint 40 40 200\n", list);
        const char *mats[6] = {"smooth", "mark", "noise", nullptr, "grid", "band"};
        for (int i = 0; i < 6; ++i)
        {
            GSTransferCommand c{};
            c.bitbltbuf.dbp = pages[i] * 32u; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
            c.trxreg.rrw = 64; c.trxreg.rrh = 64; c.direction = 0;
            namer->memory().beginTransfer(c);
            namer->memory().upload(reinterpret_cast<const uint8_t *>(imgs[size_t(i)].data()), uint32_t(64 * 64 * 4));
            ps2x::gs::TextureName n;
            CHECK(namer->name(specTex0(pages[i]), 0, n));
            if (mats[i] && list) std::fprintf(list, "%s %s\n", ps2x::gs::GSTextureReplacer::fileName(n).c_str(), mats[i]);
        }
        if (list) std::fclose(list);
    }
    ps2x::native::Scene::setPerPixelLighting(false);
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    ps2x::native::Scene::setParallax(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &e) { std::printf("SKIP ground materials: %s\n", e.what()); return; }
    for (int i = 0; i < 4; ++i)
    {
        GSTransferCommand c{};
        c.bitbltbuf.dbp = pages[i] * 32u; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
        c.trxreg.rrw = 64; c.trxreg.rrh = 64; c.direction = 0;
        b.BeginTransfer(c);
        b.UploadImage(reinterpret_cast<const uint8_t *>(imgs[size_t(i)].data()), uint32_t(64 * 64 * 4));
    }
    // a floor square of side S at stage point C (stage y = 0), game texture coordinates 0..1 across it
    const auto drawFloor = [&](uint32_t slot, const Camera &cam, V3 C, double S, uint32_t page) {
        auto m = std::make_shared<ps2x::native::Batch>();
        m->kind = ps2x::native::Kind::Terrain;
        m->camera = {1000.0f, 1000.0f, 2048.0f, 2048.0f, 0.0f, 8.0e6f};
        for (int r = 0; r < 3; ++r)
        {
            for (int k = 0; k < 3; ++k) m->modelToView[r][k] = float(cam.R[r][k]);
            m->modelToView[r][3] = float(cam.t[size_t(r)]);
            m->ambient[r] = 1.0f;
            m->maxColor[r] = 255.0f;
        }
        const double corners[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
        std::array<GSVertex, 4> gv{};
        for (int i = 0; i < 4; ++i)
        {
            const V3 P{C[0] + (corners[i][0] - 0.5) * S, 0.0, C[2] + (corners[i][1] - 0.5) * S};
            const V3 v = toView(cam, P);
            ps2x::native::Vertex mv{};
            for (int k = 0; k < 3; ++k) { mv.pos[k] = float(v[size_t(k)]); mv.normal[k] = float(cam.R[k][1]); }
            m->vertices.push_back(mv);
            GSVertex &g = gv[size_t(i)];
            g.x = float(1000.0 * v[0] / v[2]) + 2048.0f; g.y = float(1000.0 * v[1] / v[2]) + 2048.0f; g.z = uint32_t(8.0e6 / v[2]);
            g.r = g.g = g.b = g.a = 128;
            g.q = float(1000.0 / v[2]);
            g.s = float(corners[i][0]) * g.q;
            g.t = float(corners[i][1]) * g.q;
        }
        GSNativeDraw draw;
        draw.mesh = m;
        for (uint16_t e : {uint16_t(2), uint16_t(3)})
        {
            GSPrimitiveBatch p{};
            p.state = drawState(slot * 24u, 170u + slot * 24u);
            p.state.prim.tme = true;
            p.state.context.tex0.tbp0 = page * 32u; p.state.context.tex0.tbw = 1; p.state.context.tex0.psm = 0;
            p.state.context.tex0.tw = 6; p.state.context.tex0.th = 6; p.state.context.tex0.tcc = 1;
            p.state.textureWidth = 64; p.state.textureHeight = 64;
            p.vertexCount = 3;
            for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gv[size_t(e - 2 + i)];
            draw.triangles.push_back(p);
            draw.meshIndex.push_back({uint16_t(e - 2), uint16_t(e - 1), e});
        }
        CHECK(b.SubmitNative(draw));
        b.Flush();
    };
    const V3 C{100.0, 0.0, 200.0};
    const Camera camA = look({0.3, -1.0, 0.9}, C), camB = look({-0.6, -1.0, 0.5}, add(C, {0.0, 0.0, 0.0}));
    const Camera above = look({0.0, -1.0, 0.0}, C, {0.0, 0.0, 1.0});
    ps2x::native::Scene::setGroundModern(true);
    uint64_t found = 0;
    for (int tries = 0; tries < 50 && !found; ++tries)
    {
        const uint64_t before = ps2x::native::counters().groundMaterialDraws.load();
        drawFloor(6, camA, C, 300.0, pages[0]);
        found = ps2x::native::counters().groundMaterialDraws.load() - before;
    }
    CHECK(found != 0);
    drawFloor(0, camA, C, 300.0, pages[0]);          // criterion 2
    drawFloor(1, camB, C, 300.0, pages[0]);
    drawFloor(2, above, C, 96.0, pages[1]);          // criterion 3 (16 repeats of 6 units)
    drawFloor(3, camA, C, 300.0, pages[2]);          // criterion 4, MODERN
    drawFloor(4, camA, C, 300.0, pages[3]);          // criterion 1: not in the list, MODERN on
    ps2x::native::Scene::setGroundModern(false);
    drawFloor(5, camA, C, 300.0, pages[2]);          // criterion 4, GAME
    drawFloor(6, camA, C, 300.0, pages[3]);          // criterion 1: GAME
    uint64_t plainOn = ps2x::native::counters().groundMaterialDraws.load();
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    const auto word = [&](uint32_t slot, int x, int y) {
        uint32_t w;
        std::memcpy(&w, mem.data() + 4u * ParallelGS::swizzle_PS2(uint32_t(x), uint32_t(y), slot * 24u * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
        return w;
    };
    const auto chan = [&](uint32_t slot, int x, int y, int k) { return double((word(slot, x, y) >> (8 * k)) & 0xFF); };
    // criterion 1
    uint32_t diff1 = 0;
    for (int y = 0; y < 192; ++y)
        for (int x = 0; x < 256; ++x) diff1 += word(4, x, y) != word(6, x, y);
    // criterion 2: 20 pixels of camera A, the same stage points in camera B's picture (bilinear between its pixels)
    int worst2 = 0, points = 0;
    for (int i = 0; i < 40 && points < 20; ++i)
    {
        const double px = 60.0 + (i % 8) * 18.0 + 0.5, py = 50.0 + (i / 8) * 20.0 + 0.5;
        const V3 P = floorAt(camA, px, py);
        if (std::fabs(P[0] - C[0]) > 120.0 || std::fabs(P[2] - C[2]) > 120.0) continue;
        const V3 vb = toView(camB, P);
        const double bx = 1000.0 * vb[0] / vb[2] - 0.5, by = 1000.0 * vb[1] / vb[2] - 0.5;
        if (bx < 1 || by < 1 || bx > 254 || by > 190) continue;
        const int x0 = int(std::floor(bx)), y0 = int(std::floor(by));
        const double fx = bx - x0, fy = by - y0;
        ++points;
        for (int k = 0; k < 3; ++k)
        {
            const double vbv = (chan(1, x0, y0, k) * (1 - fx) + chan(1, x0 + 1, y0, k) * fx) * (1 - fy) +
                               (chan(1, x0, y0 + 1, k) * (1 - fx) + chan(1, x0 + 1, y0 + 1, k) * fx) * fy;
            worst2 = std::max(worst2, int(std::lround(std::fabs(vbv - chan(0, int(px), int(py), k)))));
        }
    }
    // criterion 3: the 16x16 repeats under the square seen from above; per repeat the reddest pixel's offset
    const auto corner = [&](double u, double v) {
        const V3 vv = toView(above, {C[0] + u, 0.0, C[2] + v});
        return std::array<double, 2>{1000.0 * vv[0] / vv[2], 1000.0 * vv[1] / vv[2]};
    };
    const auto o = corner(-48.0, -48.0), e1 = corner(-42.0, -48.0), e2 = corner(-48.0, -42.0);
    std::map<std::pair<int, int>, int> offsets;
    int cells = 0, shared = 0;
    double sum3[3] = {}, n3 = 0;
    for (int j = 0; j < 16; ++j)
        for (int i = 0; i < 16; ++i)
        {
            double best = -1e9;
            std::pair<int, int> at{0, 0};
            for (int b2 = 0; b2 < 12; ++b2)
                for (int a2 = 0; a2 < 12; ++a2)
                {
                    const double fu = (i + (a2 + 0.5) / 12.0), fv = (j + (b2 + 0.5) / 12.0);
                    const int x = int(std::floor(o[0] + (e1[0] - o[0]) * fu + (e2[0] - o[0]) * fv));
                    const int y = int(std::floor(o[1] + (e1[1] - o[1]) * fu + (e2[1] - o[1]) * fv));
                    if (x < 0 || y < 0 || x > 255 || y > 191) continue;
                    const double red = chan(2, x, y, 0) - chan(2, x, y, 1);
                    for (int k = 0; k < 3; ++k) sum3[k] += chan(2, x, y, k);
                    n3 += 1;
                    if (red > best) { best = red; at = {a2, b2}; }
                }
            ++cells;
            ++offsets[at];
        }
    int most = 0;
    for (const auto &[off, count] : offsets) { if (count > 1) shared += count; most = std::max(most, count); }
    // the average: the game texel (grey 128, blue 129) times the material's detail, which averages to 1
    const double plain[3] = {128.0, 128.0, 129.0};
    double worst3 = 0;
    for (int k = 0; k < 3; ++k) worst3 = std::max(worst3, std::fabs(sum3[k] / std::max(n3, 1.0) - plain[k]) / plain[k]);
    // criterion 4: 8x8 blocks over the square
    double worst4 = 0;
    int blocks = 0;
    for (int by = 0; by + 8 <= 192; by += 8)
        for (int bx = 0; bx + 8 <= 256; bx += 8)
        {
            double sm[3] = {}, sg[3] = {};
            bool inside = true;
            for (int y = by; y < by + 8 && inside; ++y)
                for (int x = bx; x < bx + 8; ++x)
                {
                    const V3 P = floorAt(camA, x + 0.5, y + 0.5);
                    if (std::fabs(P[0] - C[0]) > 140.0 || std::fabs(P[2] - C[2]) > 140.0) { inside = false; break; }
                    for (int k = 0; k < 3; ++k) { sm[k] += chan(3, x, y, k); sg[k] += chan(5, x, y, k); }
                }
            if (!inside) continue;
            ++blocks;
            for (int k = 0; k < 3; ++k)
                if (sg[k] > 64.0 * 8.0) worst4 = std::max(worst4, std::fabs(sm[k] - sg[k]) / sg[k]);
        }
    std::printf("ground materials: drawn %llu; not listed or GAME: %u pixels differ; two cameras: %d points, worst %d; "
                "from above: %d repeats, %d share their mark's offset with another, most at one offset %d, %zu offsets, "
                "average off by %.2f %%; colour match: %d blocks, worst %.2f %%\n",
                (unsigned long long)plainOn, diff1, points, worst2, cells, shared, most, offsets.size(), worst3 * 100.0, blocks,
                worst4 * 100.0);
    CHECK(found != 0);
    CHECK(diff1 == 0u);                         // criterion 1
    CHECK(points >= 20 && worst2 <= 1);         // criterion 2
    CHECK(cells == 256 && shared == 0);         // criterion 3 (as written: no two repeats at the same offset)
    CHECK(worst3 <= 0.02);
    CHECK(blocks > 50 && worst4 <= 0.06);       // criterion 4
    slopeChecks(pages[4], imgs[4]);
    reliefChecks(pages[5], imgs[5], pages[4], imgs[4]);   // issue 138 M2   // issue 137 (the same textures folder)
    ps2x::native::Scene::setPerPixelLighting(true);
#ifdef _WIN32
    _putenv_s("PS2X_TEXTURES", "");
#else
    unsetenv("PS2X_TEXTURES");
    unsetenv("PS2X_TEXTURE_PACK");
#endif
    fs::remove_all(root, ec);
}

// Issue 103 (A4): pipelines built during play are counted where they are built. The first draw of a new state builds
// the renderer's pipelines on the drawing thread (counted for the renderer, timed); the same draw again builds none.
// With a pipeline cache file (PS2X_PIPELINE_CACHE_DIR), a second device's same draw is counted again, and every build
// is sorted into cache hit, miss or unknown.
static void setEnv(const char *name, const char *value)
{
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1); else unsetenv(name);
#endif
}
void pipelineChecks()
{
    using namespace ps2x::vkpipe;
    ps2x::native::Scene::setPerPixelLighting(false);
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    const auto cacheDir = std::filesystem::temp_directory_path() / "dw5xl_native_draw_pipelines";
    std::error_code ec;
    std::filesystem::remove_all(cacheDir, ec);
    std::filesystem::create_directories(cacheDir, ec);
    setEnv("PS2X_PIPELINE_CACHE_DIR", cacheDir.string().c_str());
    Counts firstRun[2], secondDraw[2];
    for (int run = 0; run < 2; ++run)   // run 1: a new device, the cache file run 0 saved
    {
        GSVulkanBackend b;
        std::vector<uint8_t> vram(4u << 20);
        try { b.Initialize(vram.data(), uint32_t(vram.size())); }
        catch (const std::exception &) { setEnv("PS2X_PIPELINE_CACHE_DIR", nullptr); return; }
        const auto draw = [&] {
            GSPrimitiveBatch p{};
            p.state = drawState(0, 100);
            p.state.context.test = 0;
            p.state.prim.type = GS_PRIM_TRIANGLE;
            p.state.prim.iip = true;
            p.vertexCount = 3;
            p.vertices[0] = gsVertex({20, 20, 0, 200, 40, 40, 128});
            p.vertices[1] = gsVertex({180, 30, 0, 40, 200, 40, 128});
            p.vertices[2] = gsVertex({60, 150, 0, 40, 40, 200, 128});
            b.Submit(p);
            b.Flush();
            std::vector<uint8_t> mem;
            b.SnapshotVram(mem);   // the draw has run
        };
        const Report r0 = totals();
        draw();
        const Report r1 = totals();
        draw();
        const Report r2 = totals();
        const auto delta = [](const Counts &a, const Counts &b) {
            Counts d;
            d.built = b.built - a.built; d.hits = b.hits - a.hits; d.misses = b.misses - a.misses;
            d.unknown = b.unknown - a.unknown; d.ns = b.ns - a.ns; d.maxNs = b.maxNs;
            return d;
        };
        firstRun[run] = delta(r0.by[Renderer], r1.by[Renderer]);
        secondDraw[run] = delta(r1.by[Renderer], r2.by[Renderer]);
        std::printf("pipelines (run %d, cache file %s): first draw built %llu (hit/miss/unknown %llu/%llu/%llu, %.2f ms), "
                    "same draw again %llu; other threads %llu\n", run, run ? "saved by run 0" : "new",
                    (unsigned long long)firstRun[run].built, (unsigned long long)firstRun[run].hits,
                    (unsigned long long)firstRun[run].misses, (unsigned long long)firstRun[run].unknown,
                    firstRun[run].ns / 1e6, (unsigned long long)secondDraw[run].built,
                    (unsigned long long)(r2.by[Other].built - r0.by[Other].built));
        CHECK(firstRun[run].built > 0u);                       // the new state's pipelines, counted for the renderer
        CHECK(firstRun[run].ns > 0u && r1.by[Renderer].maxNs > 0u);
        CHECK(firstRun[run].hits + firstRun[run].misses + firstRun[run].unknown == firstRun[run].built);
        CHECK(secondDraw[run].built == 0u);                    // nothing new: no pipeline built
        CHECK(r2.by[Other].built == r0.by[Other].built);       // this thread is the renderer's
    }
    CHECK(firstRun[1].built == firstRun[0].built);   // a new device builds the same pipelines again (from the cache)
    CHECK(std::filesystem::exists(cacheDir / "vulkan-pipelines-renderer.bin"));
    setEnv("PS2X_PIPELINE_CACHE_DIR", nullptr);
    std::filesystem::remove_all(cacheDir, ec);
}

// Issue 101 (sharper 2D): sprites whose texels map 1:1 onto PS2 pixels, drawn above PS2 resolution. The GS samples
// a pixel at its corner, so with coordinates at texel centres (x0 + 0.5 ...) pixel x0 + i reads texel i exactly.
// Above PS2 resolution each high-resolution pixel must read the texel under its centre, the texels lying exactly
// over the PS2 pixels the GS gives them: a picture copied 1:1 is copied exactly (no shift, no repeated columns at a
// strip's region clamp: the owner's vertical seams), and a texture's PS2 texel stays one crisp block.
struct ShownPicture
{
    uint32_t w = 0, h = 0, stride = 0;
    std::vector<uint8_t> px;
    uint32_t rgb(uint32_t x, uint32_t y) const
    {
        uint32_t v;
        std::memcpy(&v, px.data() + size_t(y) * stride + size_t(x) * 4u, 4);
        return v & 0xFFFFFFu;
    }
};
// The displayed buffer's picture as the window gets it (256x192 PS2 pixels, the native renderer's picture)
ShownPicture showBuffer(GSVulkanBackend &b, uint32_t fbp)
{
    GSPresentationRequest r{};
    r.pmode = 1;                                         // circuit 1
    r.dispfb1 = uint64_t(fbp) | (4ull << 9);             // FBW 4 (256), CT32
    r.display1 = (255ull << 32) | (191ull << 44);        // DW 255, DH 191, MAGH = MAGV = 0
    const PresentationFrame f = b.Present(r);
    ShownPicture p;
    if (!f || f.pixels.empty()) return p;
    p.w = f.width; p.h = f.height; p.stride = f.strideBytes ? f.strideBytes : f.width * 4u;
    p.px = f.pixels;
    return p;
}

// k: the RESOLUTION setting's high-resolution pixels per PS2 pixel (window picture of 256 k x 192 k); hd: also a 4x HD
// replacement on a 1:1 sprite (its texels must land the same way)
void spriteAlignChecks(float k, bool hd = false)
{
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "dw5xl_native_align_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    const uint32_t hudPage = 420u, hdPage = 430u;   // 64x64 CT32 textures
    const auto hudTexel = [](uint32_t x, uint32_t y) { return 0x80000000u | ((x * 4u) & 0xFFu) | (((y * 4u) & 0xFFu) << 8) | (200u << 16); };
    if (hd)
    {
        const fs::path folder = root / "NATIVE-DRAW-TESTELF" / "replacements";
        fs::create_directories(folder, ec);
#ifdef _WIN32
        _putenv_s("PS2X_TEXTURES", root.string().c_str());
        _putenv_s("PS2X_TEXTURE_PACK", "0");
#else
        setenv("PS2X_TEXTURES", root.string().c_str(), 1);
        setenv("PS2X_TEXTURE_PACK", "0", 1);
#endif
        auto namer = ps2x::gs::GSTextureReplacer::createForTest();
        GSTransferCommand c{};
        c.bitbltbuf.dbp = hdPage * 32u; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
        c.trxreg.rrw = 64; c.trxreg.rrh = 64; c.direction = 0;
        namer->memory().beginTransfer(c);
        std::vector<uint32_t> img(64 * 64, 0x80102030u);
        namer->memory().upload(reinterpret_cast<const uint8_t *>(img.data()), uint32_t(img.size() * 4u));
        ps2x::gs::TextureName n;
        CHECK(namer->name(specTex0(hdPage), 0, n));
        std::vector<uint32_t> map(256 * 256);   // 4 HD texels per PS2 texel, every one different
        for (uint32_t y = 0; y < 256; ++y)
            for (uint32_t x = 0; x < 256; ++x) map[y * 256 + x] = 0xFF000000u | x | (y << 8) | (7u << 16);
        CHECK(ps2x::gs::savePngRgba8((folder / ps2x::gs::GSTextureReplacer::fileName(n)).string(), map.data(), 256, 256));
    }
    ps2x::native::Scene::setPerPixelLighting(false);
    ps2x::native::Scene::setShadows(false);
    ps2x::native::Scene::setAmbientOcclusion(false);
    ps2x::native::Scene::setGlobalIllumination(false);
    const int resolutionBefore = ps2x::native::Scene::resolution();
    ps2x::native::Scene::setResolution(0);                    // NATIVE: the window's picture size
    ps2x::native::Scene::setWindowPicture(256.0f * k, 192.0f * k);
    const auto restore = [&] {
        ps2x::native::Scene::setResolution(resolutionBefore);
        ps2x::native::Scene::setWindowPicture(0.0f, 0.0f);
        if (!hd) return;
#ifdef _WIN32
        _putenv_s("PS2X_TEXTURES", "");
#else
        unsetenv("PS2X_TEXTURES");
        unsetenv("PS2X_TEXTURE_PACK");
#endif
        fs::remove_all(root, ec);
    };
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &e) { std::printf("SKIP sprite alignment: %s\n", e.what()); restore(); return; }
    for (uint32_t page : {hudPage, hdPage})
    {
        GSTransferCommand c{};
        c.bitbltbuf.dbp = page * 32u; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
        c.trxreg.rrw = 64; c.trxreg.rrh = 64; c.direction = 0;
        b.BeginTransfer(c);
        std::vector<uint32_t> img(64 * 64, 0x80102030u);
        if (page == hudPage)
            for (uint32_t y = 0; y < 64; ++y)
                for (uint32_t x = 0; x < 64; ++x) img[y * 64 + x] = hudTexel(x, y);
        b.UploadImage(reinterpret_cast<const uint8_t *>(img.data()), uint32_t(img.size() * 4u));
    }
    const uint32_t fbS = 0, fbD = 24, fbH = 48;   // the source picture, its copy, the HUD sprites (24 pages each)
    GSDrawState base = drawState(fbS, 300);
    base.context.test = 0;                          // no Z
    base.context.zbuf.zmask = true;
    {
        // the window's size reaches the renderer with a picture shown once it exists (made by its first draw; a
        // picture covers the rows drawn into it: the whole display)
        GSPrimitiveBatch p{};
        p.state = base;
        p.state.context.frame.fbp = 72;
        p.state.prim.type = GS_PRIM_SPRITE;
        p.vertexCount = 2;
        p.vertices[0] = gsVertex({0.f, 0.f, 0, 0, 0, 0, 128});
        p.vertices[1] = gsVertex({256.f, 192.f, 0, 0, 0, 0, 128});
        b.Submit(p);
        (void)showBuffer(b, 72);
    }
    // 1. the source: a colour ramp in every 64x64 cell (red across, green down), so that high-resolution columns and
    //    rows differ inside a PS2 pixel (Gouraud colour is taken at each high-resolution pixel)
    for (uint32_t cy = 0; cy < 3; ++cy)
        for (uint32_t cx = 0; cx < 4; ++cx)
        {
            const float x0 = float(cx * 64u), y0 = float(cy * 64u);
            const uint8_t blue = uint8_t((40u * (cy * 4u + cx)) & 0xFFu);
            const StripVertex q[4] = {{x0, y0, 0, 0, 0, blue, 128}, {x0 + 64.f, y0, 0, 255, 0, blue, 128},
                                      {x0, y0 + 64.f, 0, 0, 255, blue, 128}, {x0 + 64.f, y0 + 64.f, 0, 255, 255, blue, 128}};
            const int tris[2][3] = {{0, 1, 2}, {1, 3, 2}};
            for (auto &t : tris)
            {
                GSPrimitiveBatch p{};
                p.state = base;
                p.state.prim.type = GS_PRIM_TRIANGLE;
                p.vertexCount = 3;
                for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gsVertex(q[t[i]]);
                b.Submit(p);
            }
        }
    // 2. the copy, as DW5 presents its battle frame: strips 64 pixels wide, coordinates x0 + 0.5 .. x0 + 64.5,
    //    REGION_CLAMP x0 .. x0 + 63 (and the whole texture down)
    for (uint32_t i = 0; i < 4; ++i)
    {
        GSPrimitiveBatch p{};
        p.state = base;
        p.state.context.frame.fbp = fbD;
        p.state.prim.type = GS_PRIM_SPRITE;
        p.state.prim.iip = false;
        p.state.prim.tme = true;
        p.state.prim.fst = true;
        p.state.context.tex0.tbp0 = fbS * 32u; p.state.context.tex0.tbw = 4; p.state.context.tex0.psm = 0;
        p.state.context.tex0.tw = 8; p.state.context.tex0.th = 8; p.state.context.tex0.tcc = 1; p.state.context.tex0.tfx = 1;
        p.state.textureWidth = 256; p.state.textureHeight = 256;
        const uint64_t x0 = 64u * i;
        p.state.context.clamp = 2ull | (1ull << 2) | (x0 << 4) | ((x0 + 63u) << 14);
        p.vertexCount = 2;
        p.vertices[0] = gsVertex({float(x0), 0.f, 0, 128, 128, 128, 128});
        p.vertices[1] = gsVertex({float(x0 + 64u), 192.f, 0, 128, 128, 128, 128});
        p.vertices[0].u = uint16_t((x0 * 2u + 1u) * 8u); p.vertices[0].v = 8;
        p.vertices[1].u = uint16_t((x0 * 2u + 129u) * 8u); p.vertices[1].v = uint16_t(385u * 8u);
        b.Submit(p);
    }
    // 3. HUD-style sprites with an ordinary texture, 64x64 at (x0, y0): coordinates at texel centres (nearest, then
    //    bilinear, which the GS then reads as single texels too), at texel corners (nearest), and the HD-replaced one
    struct Hud { float x0, y0; uint32_t page; bool bilinear; uint32_t start; };   // start: u, v at x0, y0 (1/16 texels)
    const Hud huds[4] = {{8, 8, hudPage, false, 8}, {96, 8, hudPage, true, 8}, {184, 8, hudPage, false, 0}, {8, 100, hdPage, false, 8}};
    const auto drawHuds = [&] {
        {
            GSPrimitiveBatch p{};   // the HUD buffer cleared (its picture then covers the whole display)
            p.state = base;
            p.state.context.frame.fbp = fbH;
            p.state.prim.type = GS_PRIM_SPRITE;
            p.vertexCount = 2;
            p.vertices[0] = gsVertex({0.f, 0.f, 0, 0, 0, 0, 128});
            p.vertices[1] = gsVertex({256.f, 192.f, 0, 0, 0, 0, 128});
            b.Submit(p);
        }
        for (const Hud &h : huds)
        {
            if (h.page == hdPage && !hd) continue;
            GSPrimitiveBatch p{};
            p.state = base;
            p.state.context.frame.fbp = fbH;
            p.state.prim.type = GS_PRIM_SPRITE;
            p.state.prim.iip = false;
            p.state.prim.tme = true;
            p.state.prim.fst = true;
            p.state.context.tex0.tbp0 = h.page * 32u; p.state.context.tex0.tbw = 1; p.state.context.tex0.psm = 0;
            p.state.context.tex0.tw = 6; p.state.context.tex0.th = 6; p.state.context.tex0.tcc = 1; p.state.context.tex0.tfx = 0;
            p.state.context.tex1 = h.bilinear ? (1ull << 5) | (1ull << 6) : 0;
            p.state.textureWidth = 64; p.state.textureHeight = 64;
            p.vertexCount = 2;
            p.vertices[0] = gsVertex({h.x0, h.y0, 0, 128, 128, 128, 128});
            p.vertices[1] = gsVertex({h.x0 + 64.f, h.y0 + 64.f, 0, 128, 128, 128, 128});
            p.vertices[0].u = uint16_t(h.start); p.vertices[0].v = uint16_t(h.start);
            p.vertices[1].u = uint16_t(h.start + 1024u); p.vertices[1].v = uint16_t(h.start + 1024u);
            b.Submit(p);
        }
        b.Flush();
    };
    drawHuds();
    const ShownPicture src = showBuffer(b, fbS), dst = showBuffer(b, fbD);
    ShownPicture hud = showBuffer(b, fbH);
    // the HD replacement is read in the background: draw until it shows (its texels have blue 7)
    for (int tries = 0; hd && tries < 300 && hud.w && (hud.rgb(uint32_t(9 * k), uint32_t(101 * k)) >> 16) != 7u; ++tries)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        drawHuds();
        hud = showBuffer(b, fbH);
    }
    const uint32_t W = uint32_t(std::ceil(256.0f * k)), H = uint32_t(std::ceil(192.0f * k));
    std::printf("sprite alignment at %.2fx: pictures %ux%u, %ux%u, %ux%u (expected %ux%u)\n", k, src.w, src.h, dst.w,
                dst.h, hud.w, hud.h, W, H);
    CHECK(src.w == W && src.h == H && dst.w == W && dst.h == H && hud.w == W && hud.h == H);
    if (src.w != W || dst.w != W || hud.w != W || src.h != H || dst.h != H || hud.h != H) { restore(); return; }
    // the copy: every high-resolution pixel as in the source; and columns equal to their right neighbour over the
    // whole height (the seam) where the source has none
    uint32_t copyOff = 0, repeats = 0, sourceRepeats = 0;
    for (uint32_t y = 0; y < H; ++y)
        for (uint32_t x = 0; x < W; ++x) copyOff += src.rgb(x, y) != dst.rgb(x, y);
    for (uint32_t x = 0; x + 1 < W; ++x)
    {
        bool same = true, sameSrc = true;
        for (uint32_t y = 0; y < H && (same || sameSrc); ++y)
        {
            same = same && dst.rgb(x, y) == dst.rgb(x + 1, y);
            sameSrc = sameSrc && src.rgb(x, y) == src.rgb(x + 1, y);
        }
        repeats += same && !sameSrc;
        sourceRepeats += sameSrc;
    }
    // the HUD sprites: each high-resolution pixel shows the texel under its centre (texel i over PS2 pixel x0 + i)
    uint32_t hudOff[4] = {}, hudPixels[4] = {};
    for (int s = 0; s < 4; ++s)
    {
        const Hud &h = huds[s];
        if (h.page == hdPage && !hd) continue;
        for (uint32_t y = uint32_t(std::ceil(h.y0 * k)); y < uint32_t(std::ceil((h.y0 + 64.f) * k)); ++y)
            for (uint32_t x = uint32_t(std::ceil(h.x0 * k)); x < uint32_t(std::ceil((h.x0 + 64.f) * k)); ++x)
            {
                const double u = (x + 0.5) / k - h.x0, v = (y + 0.5) / k - h.y0;   // in PS2 texels
                uint32_t expect;
                if (h.page == hdPage)
                    expect = (uint32_t(std::floor(u * 4.0)) & 0xFFu) | ((uint32_t(std::floor(v * 4.0)) & 0xFFu) << 8) | (7u << 16);
                else
                    expect = hudTexel(uint32_t(std::floor(u)), uint32_t(std::floor(v))) & 0xFFFFFFu;
                ++hudPixels[s];
                hudOff[s] += hud.rgb(x, y) != expect;
            }
    }
    std::printf("  copy: %u of %u pixels differ from the source, %u repeated columns (source %u); HUD sprites off: "
                "centred nearest %u, centred bilinear %u, corner nearest %u, HD %u (of %u each)\n", copyOff, W * H,
                repeats, sourceRepeats, hudOff[0], hudOff[1], hudOff[2], hudOff[3], hudPixels[0]);
    CHECK(copyOff == 0u);
    CHECK(repeats == 0u);
    CHECK(hudPixels[0] > 0u && hudOff[0] == 0u);
    CHECK(hudOff[1] == 0u);
    CHECK(hudOff[2] == 0u);
    if (hd) CHECK(hudPixels[3] > 0u && hudOff[3] == 0u);
    restore();
}

// The Vulkan part needs a device: since issue 103 step 2 GSVulkanBackend makes it when constructed (not in
// Initialize), so without Vulkan (CI's Windows runner has no GPU) the construction itself throws.
// Issue 116: the shadow, occlusion and bounce scenes again with RAY TRACING ON. A GPU with ray query traces them (each
// pass counted, the same pictures' checks hold); one without (lavapipe) reports no support and traces nothing: the
// shadow maps and screen-space passes run as before.
// Issue 143 step 1: the ground in the traced shadow and occlusion rays. A scene at the game's scale (view units about
// 1 cm, camera fx 1000): a floor facing the camera at view depth 5000 (a ground mesh), optionally a ridge (a ground
// mesh too) 1000 units in front of it at x 800..1000, y 240..480, and the light `height` degrees over the floor, from
// the right. pictureOff: the picture's floor (a plain draw over the ground mesh) lies that many units behind (+) or
// in front (-) of the traced floor, as the displaced ground does (relief 8). wall: a ground wall standing on the
// floor, edge-on (x 640, y 200..700, 300 high). Returns the picture; empty: no GPU.
std::vector<uint32_t> groundRtFrame(int quality, bool ridge, float height, float pictureOff = 0.0f, bool ao = false, bool wall = false)
{
    namespace n = ps2x::native;
    n::Scene::setShadowQuality(quality);
    n::Scene::setAmbientOcclusion(ao);
    n::Scene::setGlobalIllumination(false);
    n::Scene::setPerPixelLighting(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &) { return {}; }
    const uint32_t fb = 0, zb = 100;
    const float rad = height * 3.14159265f / 180.0f;
    const float light[3] = {std::cos(rad), 0.0f, -std::sin(rad)};   // towards the light
    // a ground mesh of 4 view-space points (a strip), grey
    const auto ground = [&](uint64_t field, const float q[4][3], uint64_t key, uint8_t grey) {
        auto m = std::make_shared<n::Batch>();
        m->kind = n::Kind::Terrain;
        m->modelKey = key;
        m->field = field;
        m->camera = {1000.0f, 1000.0f, 2048.0f, 2048.0f, 0.0f, 8.0e6f};
        m->modelToView[0][0] = m->modelToView[1][1] = m->modelToView[2][2] = 1.0f;
        std::copy(light, light + 3, m->light);
        GSVertex gv[4];
        for (int i = 0; i < 4; ++i)
        {
            n::Vertex mv{};
            std::copy(q[i], q[i] + 3, mv.pos);
            mv.normal[2] = -1.0f;
            m->vertices.push_back(mv);
            gv[i] = gsVertex({1000.0f * q[i][0] / q[i][2], 1000.0f * q[i][1] / q[i][2], 0u, grey, grey, grey, 128, 0, 0, 1, 255, false});
            gv[i].z = 8.0e6f / q[i][2];
        }
        GSNativeDraw draw;
        draw.mesh = m;
        const uint16_t tri[2][3] = {{0, 1, 2}, {2, 1, 3}};
        for (const auto &t : tri)
        {
            GSPrimitiveBatch p{};
            p.state = drawState(fb, zb);
            p.state.prim.type = GS_PRIM_TRIANGLE;
            p.vertexCount = 3;
            for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gv[t[i]];
            draw.triangles.push_back(p);
            draw.meshIndex.push_back({t[0], t[1], t[2]});
        }
        CHECK(b.SubmitNative(draw));
    };
    for (uint64_t field = 1; field <= 3; ++field)
    {
        const float floorQ[4][3] = {{-200, -200, 5000}, {-200, 1200, 5000}, {1500, -200, 5000}, {1500, 1200, 5000}};
        ground(field, floorQ, 0x143u, 120);
        if (pictureOff != 0.0f)   // the picture's own floor: a plain draw, Z always
        {
            GSDrawState s = drawState(fb, zb);
            s.context.test = (1ull << 16) | (1ull << 17);
            s.prim.type = GS_PRIM_TRIANGLE;
            const float z = 8.0e6f / (5000.0f + pictureOff);
            const float c[4][2] = {{0, 0}, {256, 0}, {0, 192}, {256, 192}};
            const int tris[2][3] = {{0, 1, 2}, {1, 3, 2}};
            for (auto &t : tris)
            {
                GSPrimitiveBatch p{};
                p.state = s;
                p.vertexCount = 3;
                for (int i = 0; i < 3; ++i)
                {
                    p.vertices[size_t(i)] = gsVertex({c[t[i]][0], c[t[i]][1], 0u, 120, 120, 120, 128});
                    p.vertices[size_t(i)].z = z;
                }
                b.Submit(p);
            }
        }
        if (ridge)
        {
            const float q[4][3] = {{800, 240, 4000}, {800, 480, 4000}, {1000, 240, 4000}, {1000, 480, 4000}};
            ground(field, q, 0x144u, 90);
        }
        if (wall)
        {
            const float q[4][3] = {{640, 200, 5000}, {640, 700, 5000}, {640, 200, 4700}, {640, 700, 4700}};
            ground(field, q, 0x145u, 90);
        }
        {   // a small character in the top right corner, 10 units over the floor: the effects start at a frame's
            // first character (its own shadow stays in rows 0..19, which the checks leave out)
            const uint32_t z = uint32_t(8.0e6f / 4990.0f);
            const std::vector<StripVertex> c = {{244.f, 4.f, z, 60, 200, 60, 128, 0, 0, 1, 255, false}, {244.f, 10.f, z, 60, 200, 60, 128, 0, 0, 1, 255, false},
                                                {250.f, 4.f, z, 60, 200, 60, 128, 0, 0, 1, 255, false}, {250.f, 10.f, z, 60, 200, 60, 128, 0, 0, 1, 255, false}};
            auto mesh = std::make_shared<n::Batch>(*meshFor(c));
            mesh->field = field;
            std::copy(light, light + 3, mesh->light);
            GSNativeDraw draw;
            draw.mesh = mesh;
            for (uint16_t e : {uint16_t(2), uint16_t(3)})
            {
                GSPrimitiveBatch p{};
                p.state = drawState(fb, zb);
                p.vertexCount = 3;
                for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gsVertex(c[e - 2 + i]);
                draw.triangles.push_back(p);
                draw.meshIndex.push_back({uint16_t(e - 2), uint16_t(e - 1), e});
            }
            CHECK(b.SubmitNative(draw));
        }
        b.Flush();
    }
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    std::vector<uint32_t> out(256u * 192u);
    for (uint32_t y = 0; y < 192; ++y)
        for (uint32_t x = 0; x < 256; ++x)
            std::memcpy(&out[y * 256u + x], mem.data() + 4u * ParallelGS::swizzle_PS2(x, y, fb * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
    return out;
}
void groundRtChecks()
{
    using ps2x::native::Scene;
    Scene::setRayTracing(true);
    if (!Scene::rayTracingSupported()) { std::printf("traced ground: no ray tracing, skipped\n"); Scene::setRayTracing(false); return; }
    // criterion 1a: the ridge's shadow. Light 60 degrees up from the right: the ridge (1000 over the floor) shadows
    // floor x 223..423, y 240..480: pixels x 45..85, y 48..96
    {
        const auto off = groundRtFrame(0, true, 60.0f), on = groundRtFrame(1, true, 60.0f);
        if (off.empty() || on.empty()) { Scene::setRayTracing(false); return; }
        uint32_t dark = 0, region = 0, changedFar = 0;
        for (uint32_t y = 0; y < 192; ++y)
            for (uint32_t x = 0; x < 256; ++x)
            {
                const uint32_t a = off[y * 256u + x] & 0xFFu, c = on[y * 256u + x] & 0xFFu;
                if (x >= 52 && x <= 78 && y >= 56 && y <= 88) { ++region; dark += c * 10u < a * 8u; }
                if (y >= 130 || (x >= 110 && x <= 180)) changedFar += c * 100u < a * 98u;
            }
        std::printf("traced ground: behind the ridge %u/%u floor pixels shadowed, %u darkened away from it\n", dark, region, changedFar);
        CHECK(dark * 10u >= region * 9u);
        CHECK(changedFar == 0u);
    }
    // criterion 1b: a bare floor shadows nothing of itself, at any light height, the picture on, behind or before it
    for (float pictureOff : {0.0f, 8.0f, -8.0f})
    {
        uint32_t worst = 0; float worstAt = 0.0f;
        for (float height : {5.0f, 15.0f, 30.0f, 45.0f, 60.0f, 85.0f})
        {
            const auto off = groundRtFrame(0, false, height, pictureOff), on = groundRtFrame(1, false, height, pictureOff);
            uint32_t darker = 0;
            for (size_t i = 20u * 256u; i < on.size(); ++i) darker += (on[i] & 0xFFu) * 100u < (off[i] & 0xFFu) * 98u;
            if (darker > worst) { worst = darker; worstAt = height; }
        }
        std::printf("traced ground: bare floor, picture %+.0f units off: most pixels darkened %u (light at %.0f degrees)\n",
                    double(pictureOff), worst, double(worstAt));
        CHECK(worst == 0u);
    }
    // criterion 2: occlusion. The foot of a ground wall is darker than open floor; a bare floor is unchanged
    {
        Scene::setShadowQuality(0);
        const auto off = groundRtFrame(0, false, 60.0f, 0.0f, false, true), on = groundRtFrame(0, false, 60.0f, 0.0f, true, true);
        const auto bareOff = groundRtFrame(0, false, 60.0f), bare = groundRtFrame(0, false, 60.0f, 0.0f, true);
        // the wall's foot is at pixel x 128 (floor x 640); the floor left of it: x 120..126 (40..10 units away)
        uint32_t foot = 0, footN = 0, open = 0, openN = 0, bareChanged = 0;
        for (uint32_t y = 60; y <= 120; ++y)
        {
            for (uint32_t x = 123; x <= 126; ++x, ++footN) foot += (off[y * 256u + x] & 0xFFu) - std::min(off[y * 256u + x] & 0xFFu, on[y * 256u + x] & 0xFFu);
            for (uint32_t x = 30; x <= 60; ++x, ++openN) open += (off[y * 256u + x] & 0xFFu) - std::min(off[y * 256u + x] & 0xFFu, on[y * 256u + x] & 0xFFu);
        }
        for (size_t i = 20u * 256u; i < bare.size(); ++i)
            bareChanged += std::abs(int(bare[i] & 0xFFu) - int(bareOff[i] & 0xFFu)) > 1;
        std::printf("traced ground: occlusion darkens the wall's foot by %.1f, open floor by %.1f (of 255); bare floor pixels changed %u\n",
                    double(foot) / footN, double(open) / openN, bareChanged);
        CHECK(double(foot) / footN >= double(open) / openN + 5.0);
        CHECK(bareChanged == 0u);
    }
    Scene::setRayTracing(false);
}

void rtChecks()
{
    using ps2x::native::Scene;
    auto &n = ps2x::native::counters();
    Scene::setRayTracing(true);
    const uint64_t shadows0 = n.rtPasses[0].load(), occlusion0 = n.rtPasses[1].load(), bounce0 = n.rtPasses[3].load(),
                   scenes0 = n.rtScenes.load();
    shadowChecks();
    occlusionChecks(true);   // the box a decoded mesh: only those are in the ray-tracing scene
    bounceChecks(true);
    const uint64_t shadows = n.rtPasses[0].load() - shadows0, occlusion = n.rtPasses[1].load() - occlusion0,
                   bounce = n.rtPasses[3].load() - bounce0, scenes = n.rtScenes.load() - scenes0;
    std::printf("ray tracing: %s, scenes %llu, passes shadows/occlusion/bounce %llu/%llu/%llu\n",
                Scene::rayTracingSupported() ? "supported" : "not supported", (unsigned long long)scenes,
                (unsigned long long)shadows, (unsigned long long)occlusion, (unsigned long long)bounce);
    if (Scene::rayTracingSupported())
        CHECK(scenes > 0u && shadows > 0u && occlusion > 0u && bounce > 0u);
    else
        CHECK(scenes == 0u && shadows == 0u && occlusion == 0u && bounce == 0u && !Scene::rayTraced(Scene::RtAll));
    Scene::setRayTracing(false);
}

// Issue 145 (SUNLIGHT): a lit ground mesh (view depth 16) under a lit quad (depth 8.9), both lit as characters (light
// 100, ambient 30: the sun's share 0.77), the light leaning right as in shadowChecks; sunlight mode 0 GAME, 1 STRONG.
// Returns the picture (PS2 pixels).
std::vector<uint32_t> sunlightFrame(int mode, bool rt)
{
    using ps2x::native::Scene;
    Scene::setSunlight(mode);
    Scene::setShadowQuality(1);
    Scene::setAmbientOcclusion(false);
    Scene::setGlobalIllumination(false);
    Scene::setPerPixelLighting(true);
    Scene::setRayTracing(rt);
    ps2x::gs::NativeDenoise::setEnabled(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    std::vector<uint32_t> out;
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &) { return out; }
    const uint32_t fb = 0, zb = 100;
    const std::vector<StripVertex> ground = {{0.f, 0.f, 500000u, 128, 128, 128, 128, 0, 0, 1, 255, false},
                                             {0.f, 192.f, 500000u, 128, 128, 128, 128, 0, 0, 1, 255, false},
                                             {256.f, 0.f, 500000u, 128, 128, 128, 128, 0, 0, 1, 255, false},
                                             {256.f, 192.f, 500000u, 128, 128, 128, 128, 0, 0, 1, 255, false}};
    const std::vector<StripVertex> quad = {{100.f, 60.f, 900000u, 128, 128, 128, 128, 0, 0, 1, 255, false},
                                           {100.f, 120.f, 900000u, 128, 128, 128, 128, 0, 0, 1, 255, false},
                                           {160.f, 60.f, 900000u, 128, 128, 128, 128, 0, 0, 1, 255, false},
                                           {160.f, 120.f, 900000u, 128, 128, 128, 128, 0, 0, 1, 255, false}};
    for (uint64_t field = 1; field <= 3; ++field)
    {
        for (const auto *shape : {&ground, &quad})
        {
            auto mesh = std::make_shared<ps2x::native::Batch>(*meshFor(*shape));
            mesh->field = field;
            mesh->light[0] = 0.05f; mesh->light[1] = 0.0f; mesh->light[2] = -0.99875f;
            for (int c = 0; c < 3; ++c) { mesh->lightColor[c] = 100.0f; mesh->ambient[c] = 30.0f; mesh->maxColor[c] = 255.0f; }
            mesh->maxColor[3] = 128.0f;
            GSNativeDraw draw;
            draw.mesh = mesh;
            for (uint16_t e : {uint16_t(2), uint16_t(3)})
            {
                GSPrimitiveBatch p{};
                p.state = drawState(fb, zb);
                p.vertexCount = 3;
                for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gsVertex((*shape)[e - 2 + i]);
                draw.triangles.push_back(p);
                draw.meshIndex.push_back({uint16_t(e - 2), uint16_t(e - 1), e});
            }
            CHECK(b.SubmitNative(draw));
        }
        b.Flush();
    }
    std::vector<uint8_t> mem;
    b.SnapshotVram(mem);
    out.resize(256u * 192u);
    for (uint32_t y = 0; y < 192; ++y)
        for (uint32_t x = 0; x < 256; ++x)
            std::memcpy(&out[y * 256u + x], mem.data() + 4u * ParallelGS::swizzle_PS2(x, y, fb * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
    ps2x::gs::NativeDenoise::setEnabled(true);
    Scene::setRayTracing(false);
    Scene::setPerPixelLighting(false);
    Scene::setSunlight(0);
    return out;
}

// Issue 145 criteria 2 (in the small) and 3: STRONG makes sunlit pixels >= 1.35x brighter without white; with ray
// tracing the ground in the quad's shadow loses >= 80 % of its (gained) sun part and keeps >= 25 % of its lit colour;
// GAME's traced shadow stays today's (60 % of the whole colour).
void sunlightChecks()
{
    using ps2x::native::Scene;
    const std::vector<uint32_t> game = sunlightFrame(0, false), strong = sunlightFrame(1, false);
    if (game.empty() || strong.empty()) return;
    auto red = [](uint32_t p) { return float(p & 0xFFu); };
    // open ground, away from the quad and its shadow
    const float g0 = red(game[170u * 256u + 220u]), s0 = red(strong[170u * 256u + 220u]);
    std::printf("sunlight: open ground GAME %.0f, STRONG %.0f (x%.2f)\n", g0, s0, g0 > 0.0f ? s0 / g0 : 0.0f);
    CHECK(g0 > 100.0f && s0 >= g0 * 1.35f && s0 < 250.0f);
    Scene::setRayTracing(true);
    const bool traced = Scene::rayTracingSupported();
    Scene::setRayTracing(false);
    if (!traced) { std::printf("sunlight: no ray tracing, shadow checks skipped\n"); return; }
    const std::vector<uint32_t> gameRt = sunlightFrame(0, true), strongRt = sunlightFrame(1, true);
    if (gameRt.empty() || strongRt.empty()) return;
    // the quad's shadow on the ground: x and y 38..62 (see shadowChecks)
    double lost = 0.0, sunPart = 0.0, gameRatio = 0.0;
    uint32_t n = 0, belowFloor = 0;
    const float share = 0.769f * 1.6f / (0.769f * 1.6f + 0.231f);   // the gained sun share
    for (uint32_t y = 42; y <= 58; ++y)
        for (uint32_t x = 42; x <= 58; ++x)
        {
            const float lit = s0, shaded = red(strongRt[y * 256u + x]);   // (lit: the open ground; the frames without
                                                                          // ray tracing have the shadow maps' shadow)
            lost += lit - shaded;
            sunPart += lit * share;
            belowFloor += shaded + 1.0f < lit * 0.25f;
            gameRatio += red(gameRt[y * 256u + x]) / std::max(g0, 1.0f);
            ++n;
        }
    const double lostShare = sunPart > 0.0 ? lost / sunPart : 0.0;
    gameRatio /= double(n);
    std::printf("sunlight: traced shadow STRONG loses %.0f %% of the sun part, %u below the floor; GAME keeps %.2f\n",
                lostShare * 100.0, belowFloor, gameRatio);
    CHECK(lostShare >= 0.8 && belowFloor == 0u);
    CHECK(gameRatio > 0.55 && gameRatio < 0.68);
}

// Issue 125: the ray-traced sun shadows over frames, the denoiser on or off. The scene of shadowChecks (a quad 7.1
// units over the ground, the light leaning right) for `frames` frames with a still camera; from frame `moveAt` on the
// quad stands 2 units further right (its old shadow uncovered). Returns each frame's picture (frames 2.. with ground).
std::vector<std::vector<uint32_t>> denoiseFrames(bool denoise, int frames, int moveAt, float k = 0.0f, bool ao = false)
{
    using ps2x::native::Scene;
    ps2x::gs::NativeDenoise::setEnabled(denoise);
    const int resolutionBefore = Scene::resolution();
    if (k > 0.0f)   // pictures of k x 256 by k x 192 (the window's picture size)
    {
        Scene::setResolution(0);
        Scene::setWindowPicture(256.0f * k, 192.0f * k);
    }
    Scene::setShadowQuality(1);
    Scene::setAmbientOcclusion(ao);
    Scene::setGlobalIllumination(false);
    Scene::setPerPixelLighting(false);
    GSVulkanBackend b;
    std::vector<uint8_t> vram(4u << 20);
    std::vector<std::vector<uint32_t>> out;
    try { b.Initialize(vram.data(), uint32_t(vram.size())); }
    catch (const std::exception &) { return out; }
    const uint32_t fb = 0, zb = 100;
    for (int field = 1; field <= frames; ++field)
    {
        const float dx = field >= moveAt ? 128.f : 0.f;
        const std::vector<StripVertex> quad = {{100.f + dx, 60.f, 900000u, 200, 60, 60, 128, 0, 0, 1, 255, false},
                                               {100.f + dx, 120.f, 900000u, 200, 60, 60, 128, 0, 0, 1, 255, false},
                                               {160.f + dx, 60.f, 900000u, 200, 60, 60, 128, 0, 0, 1, 255, false},
                                               {160.f + dx, 120.f, 900000u, 200, 60, 60, 128, 0, 0, 1, 255, false}};
        if (field >= 2)   // the ground: one Z everywhere (view depth 16), drawn by paraLLEl-GS
        {
            GSDrawState s = drawState(fb, zb);
            s.context.test = (1ull << 16) | (1ull << 17);
            s.prim.type = GS_PRIM_TRIANGLE;
            const StripVertex g[4] = {{0, 0, 500000u, 120, 120, 120, 128}, {256, 0, 500000u, 120, 120, 120, 128},
                                      {0, 192, 500000u, 120, 120, 120, 128}, {256, 192, 500000u, 120, 120, 120, 128}};
            const int tris[2][3] = {{0, 1, 2}, {1, 3, 2}};
            for (auto &t : tris)
            {
                GSPrimitiveBatch p{};
                p.state = s;
                p.vertexCount = 3;
                for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gsVertex(g[t[i]]);
                oldSubmit(b, p);
            }
        }
        auto mesh = std::make_shared<ps2x::native::Batch>(*meshFor(quad));
        mesh->field = uint64_t(field);
        mesh->light[0] = 0.05f; mesh->light[1] = 0.0f; mesh->light[2] = -0.99875f;
        GSNativeDraw draw;
        draw.mesh = mesh;
        for (uint16_t e : {uint16_t(2), uint16_t(3)})
        {
            GSPrimitiveBatch p{};
            p.state = drawState(fb, zb);
            p.vertexCount = 3;
            for (int i = 0; i < 3; ++i) p.vertices[size_t(i)] = gsVertex(quad[e - 2 + i]);
            draw.triangles.push_back(p);
            draw.meshIndex.push_back({uint16_t(e - 2), uint16_t(e - 1), e});
        }
        CHECK(b.SubmitNative(draw));
        b.Flush();
        if (field < 2) continue;
        std::vector<uint8_t> mem;
        b.SnapshotVram(mem);
        std::vector<uint32_t> pic(256u * 192u);
        for (uint32_t y = 0; y < 192; ++y)
            for (uint32_t x = 0; x < 256; ++x)
                std::memcpy(&pic[y * 256u + x], mem.data() + 4u * ParallelGS::swizzle_PS2(x, y, fb * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
        out.push_back(std::move(pic));
    }
    ps2x::gs::NativeDenoise::setEnabled(true);
    if (k > 0.0f)
    {
        Scene::setResolution(resolutionBefore);
        Scene::setWindowPicture(0.0f, 0.0f);
    }
    return out;
}

// Issue 125 (spec criteria 1, 3, 5): with a still camera the denoised shadow changes at least 4x less from frame to
// frame than the raw one (one ray per pixel and the 4x4 average), keeps its core, and an uncovered shadow is gone within
// 3 frames; off, no denoiser pass runs.
void denoiseChecks()
{
    using ps2x::native::Scene;
    auto &n = ps2x::native::counters();
    Scene::setRayTracing(true);
    if (!Scene::rayTracingSupported()) { std::printf("denoiser: no ray tracing, skipped\n"); Scene::setRayTracing(false); return; }
    const int kFrames = 24, kMove = 20;
    const uint64_t passes0 = n.rtDenoisePasses[0].load();
    const auto raw = denoiseFrames(false, kFrames, kMove);
    const uint64_t passesOff = n.rtDenoisePasses[0].load() - passes0;
    const auto dn = denoiseFrames(true, kFrames, kMove);
    // a picture of game size (15 x 256 = 3840 pixels across): it must run (the GPU not lost) and keep the shadow
    const auto big = denoiseFrames(true, 6, 99, 15.0f);
    std::printf("denoiser at 3840 x 2880: %zu frames\n", big.size());
    CHECK(big.size() == 5u);
    // and with occlusion denoised too, at a size that is not a multiple of the 8 x 8 tiles (13.3 x: 3405 x 2554)
    const uint64_t aoPasses0 = n.rtDenoisePasses[1].load();
    // (traced passes after the denoiser still find the scene bound: the GPU was lost when its bindings overwrote it)
    const auto odd = denoiseFrames(true, 6, 99, 13.3f, true);
    std::printf("denoiser with occlusion at 13.3 x: %zu frames, occlusion passes %llu\n", odd.size(),
                (unsigned long long)(n.rtDenoisePasses[1].load() - aoPasses0));
    CHECK(odd.size() == 5u && n.rtDenoisePasses[1].load() > aoPasses0);
    const uint64_t passesOn = n.rtDenoisePasses[0].load() - passes0 - passesOff;
    Scene::setRayTracing(false);
    if (raw.size() != size_t(kFrames - 1) || dn.size() != raw.size()) { CHECK(false); return; }
    // flicker: the mean change of the red channel from one frame to the next over the shadow and its edges (ground
    // x, y 20..80), frames 10..18 (the history settled, the quad not moved yet; picture index = frame - 2)
    const auto flicker = [](const std::vector<std::vector<uint32_t>> &f) {
        double sum = 0.0; uint32_t count = 0;
        for (int k = 9; k <= 17; ++k)
            for (uint32_t y = 20; y <= 80; ++y)
                for (uint32_t x = 20; x <= 80; ++x, ++count)
                    sum += std::abs(int(f[size_t(k)][y * 256u + x] & 0xFFu) - int(f[size_t(k - 1)][y * 256u + x] & 0xFFu));
        return sum / double(count);
    };
    const double fRaw = flicker(raw), fDn = flicker(dn);
    // the core of the shadow (ground x, y 40..60) darkened by more than 20 % against the lit ground far right
    const auto core = [](const std::vector<uint32_t> &p) {
        const uint32_t lit = p[150u * 256u + 230u] & 0xFFu;
        uint32_t dark = 0, all = 0;
        for (uint32_t y = 40; y <= 60; ++y)
            for (uint32_t x = 40; x <= 60; ++x, ++all) dark += (p[y * 256u + x] & 0xFFu) * 10u < lit * 8u;
        return std::pair<uint32_t, uint32_t>(dark, all);
    };
    const auto [coreDark, coreAll] = core(dn[size_t(17)]);
    // uncovered: the old shadow's core lit again (within 10 % of the lit ground) by the 3rd frame after the move
    const std::vector<uint32_t> &after = dn[size_t(kMove + 2 - 2)];
    const uint32_t lit = after[150u * 256u + 20u] & 0xFFu;
    uint32_t stale = 0, region = 0;
    for (uint32_t y = 40; y <= 60; ++y)
        for (uint32_t x = 40; x <= 60; ++x, ++region) stale += (after[y * 256u + x] & 0xFFu) * 10u < lit * 9u;
    std::printf("denoiser: flicker raw %.3f denoised %.3f (%.1fx less), shadow core %u/%u dark, uncovered still dark after 3 "
                "frames %u/%u, passes off/on %llu/%llu\n", fRaw, fDn, fDn > 0.0 ? fRaw / fDn : 0.0, coreDark, coreAll, stale, region,
                (unsigned long long)passesOff, (unsigned long long)passesOn);
    CHECK(passesOff == 0u && passesOn > 0u);
    CHECK(fRaw > 0.0 && fDn * 4.0 <= fRaw);
    CHECK(coreDark * 10u >= coreAll * 9u);
    CHECK(stale * 20u <= region);
}


// Issue 125 M4: the ray-traced reflections over frames, the denoiser on or off. A shiny quad (texture with a shine map:
// shiny, half sharp, so its rays spread) at view depth 10 turned towards the right reflects a coloured quad at depth 9 on
// its right; a still camera for `frames` frames. Returns each frame's picture (frames 2..). The reflections at 4x
// strength (PS2X_REFLECT_STRENGTH, read once: this is the first test that traces them), so their noise shows.
std::vector<std::vector<uint32_t>> reflectFrames(bool denoise, int frames)
{
    namespace fs = std::filesystem;
    using ps2x::native::Scene;
    const fs::path root = fs::temp_directory_path() / "dw5xl_native_reflect_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    const fs::path folder = root / "NATIVE-DRAW-TESTELF" / "replacements";
    fs::create_directories(folder, ec);
#ifdef _WIN32
    _putenv_s("PS2X_TEXTURES", root.string().c_str());
    _putenv_s("PS2X_TEXTURE_PACK", "0");
    _putenv_s("PS2X_TEXTURE_WAIT", "1");
    _putenv_s("PS2X_REFLECT_STRENGTH", "4");
#else
    setenv("PS2X_TEXTURES", root.string().c_str(), 1);
    setenv("PS2X_TEXTURE_PACK", "0", 1);
    setenv("PS2X_TEXTURE_WAIT", "1", 1);
    setenv("PS2X_REFLECT_STRENGTH", "4", 1);
#endif
    const uint32_t page = 400u, checkerPage = 410u, texel = 0x80606060u;
    {
        auto namer = ps2x::gs::GSTextureReplacer::createForTest();
        GSTransferCommand c{};
        c.bitbltbuf.dbp = page * 32u; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
        c.trxreg.rrw = 64; c.trxreg.rrh = 64; c.direction = 0;
        namer->memory().beginTransfer(c);
        std::vector<uint32_t> img(64 * 64, texel);
        namer->memory().upload(reinterpret_cast<const uint8_t *>(img.data()), uint32_t(img.size() * 4u));
        ps2x::gs::TextureName n;
        CHECK(namer->name(specTex0(page), 0, n));
        n.shine = true;
        std::vector<uint32_t> map(4 * 4, 0x01FFFFFFu);   // fully shiny, alpha 1: not sharp (the widest spread)
        CHECK(ps2x::gs::savePngRgba8((folder / ps2x::gs::GSTextureReplacer::fileName(n)).string(), map.data(), 4, 4));
    }
    ps2x::gs::NativeDenoise::setEnabled(denoise);
    const uint32_t maskBefore = Scene::rayTracingMask();
    Scene::setRayTracingMask(Scene::RtReflections);
    Scene::setSpecular(true);
    Scene::setShadows(false);
    Scene::setAmbientOcclusion(false);
    Scene::setGlobalIllumination(false);
    Scene::setPerPixelLighting(true);
    std::vector<std::vector<uint32_t>> out;
    {
        GSVulkanBackend b;
        std::vector<uint8_t> vram(4u << 20);
        try { b.Initialize(vram.data(), uint32_t(vram.size())); }
        catch (const std::exception &) { return out; }
        {
            GSTransferCommand c{};
            c.bitbltbuf.dbp = page * 32u; c.bitbltbuf.dbw = 1; c.bitbltbuf.dpsm = 0;
            c.trxreg.rrw = 64; c.trxreg.rrh = 64; c.direction = 0;
            b.BeginTransfer(c);
            std::vector<uint32_t> img(64 * 64, texel);
            b.UploadImage(reinterpret_cast<const uint8_t *>(img.data()), uint32_t(img.size() * 4u));
            // the reflected quad's texture: a checkerboard of 8-texel squares (what the spread rays see changes)
            c.bitbltbuf.dbp = checkerPage * 32u;
            b.BeginTransfer(c);
            for (uint32_t y = 0; y < 64; ++y)
                for (uint32_t x = 0; x < 64; ++x) img[y * 64 + x] = ((x / 8u + y / 8u) & 1u) ? 0x80F0F0F0u : 0x80101010u;
            b.UploadImage(reinterpret_cast<const uint8_t *>(img.data()), uint32_t(img.size() * 4u));
        }
        const uint32_t fb = 0, zb = 100;
        // the shiny quad (Z 800000: depth 10) and the reflected one (Z 888889: depth 9), colours changing across it
        const std::vector<StripVertex> mirror = {{20.f, 40.f, 800000u, 128, 128, 128, 128, 0, 0, 1, 255, false},
                                                 {20.f, 150.f, 800000u, 128, 128, 128, 128, 0, 0, 1, 255, false},
                                                 {100.f, 40.f, 800000u, 128, 128, 128, 128, 0, 0, 1, 255, false},
                                                 {100.f, 150.f, 800000u, 128, 128, 128, 128, 0, 0, 1, 255, false}};
        const std::vector<StripVertex> target = {{120.f, 20.f, 888889u, 250, 30, 30, 128, 0, 0, 1, 255, false},
                                                 {120.f, 180.f, 888889u, 30, 250, 30, 128, 0, 0, 1, 255, false},
                                                 {250.f, 20.f, 888889u, 30, 30, 250, 128, 0, 0, 1, 255, false},
                                                 {250.f, 180.f, 888889u, 250, 250, 30, 128, 0, 0, 1, 255, false}};
        const float tilt[3] = {0.38f / 0.9954f, 0.0f, -0.92f / 0.9954f};   // the mirror's normal: towards the camera, right
        for (int field = 1; field <= frames; ++field)
        {
            for (int q = 0; q < 2; ++q)
            {
                const auto &v = q == 0 ? target : mirror;
                auto mesh = std::make_shared<ps2x::native::Batch>(*meshFor(v));
                mesh->field = uint64_t(field);
                mesh->light[0] = 0.0f; mesh->light[1] = 0.0f; mesh->light[2] = -1.0f;
                for (int k = 0; k < 3; ++k) { mesh->lightColor[k] = 100.0f; mesh->ambient[k] = 60.0f; mesh->maxColor[k] = 255.0f; }
                if (q == 1)
                    for (auto &mv : mesh->vertices) std::memcpy(mv.normal, tilt, sizeof(tilt));
                GSNativeDraw draw;
                draw.mesh = mesh;
                for (uint16_t e : {uint16_t(2), uint16_t(3)})
                {
                    GSPrimitiveBatch p{};
                    p.state = drawState(fb, zb);
                    {
                        p.state.prim.tme = true;
                        p.state.context.tex0.tbp0 = (q == 1 ? page : checkerPage) * 32u; p.state.context.tex0.tbw = 1; p.state.context.tex0.psm = 0;
                        p.state.context.tex0.tw = 6; p.state.context.tex0.th = 6; p.state.context.tex0.tcc = 1;
                        p.state.textureWidth = 64; p.state.textureHeight = 64;
                    }
                    p.vertexCount = 3;
                    for (int i = 0; i < 3; ++i)
                    {
                        p.vertices[size_t(i)] = gsVertex(v[e - 2 + i]);
                        p.vertices[size_t(i)].s = (v[e - 2 + i].px - v[0].px) / (v[3].px - v[0].px);
                        p.vertices[size_t(i)].t = (v[e - 2 + i].py - v[0].py) / (v[3].py - v[0].py);
                    }
                    draw.triangles.push_back(p);
                    draw.meshIndex.push_back({uint16_t(e - 2), uint16_t(e - 1), e});
                }
                CHECK(b.SubmitNative(draw));
            }
            b.Flush();
            if (field < 2) continue;
            std::vector<uint8_t> mem;
            b.SnapshotVram(mem);
            std::vector<uint32_t> pic(256u * 192u);
            for (uint32_t y = 0; y < 192; ++y)
                for (uint32_t x = 0; x < 256; ++x)
                    std::memcpy(&pic[y * 256u + x], mem.data() + 4u * ParallelGS::swizzle_PS2(x, y, fb * 32u, 4u, 0x00, uint32_t(mem.size()) - 1u), 4);
            out.push_back(std::move(pic));
        }
    }
    ps2x::gs::NativeDenoise::setEnabled(true);
    Scene::setRayTracingMask(maskBefore);
    Scene::setSpecular(false);
    Scene::setPerPixelLighting(false);
#ifdef _WIN32
    _putenv_s("PS2X_TEXTURES", "");
    _putenv_s("PS2X_TEXTURE_WAIT", "");
#else
    unsetenv("PS2X_TEXTURES");
    unsetenv("PS2X_TEXTURE_PACK");
    unsetenv("PS2X_TEXTURE_WAIT");
#endif
    return out;
}

// Issue 125 M4: the reflections' flicker (spec criterion 1: at least 3x lower with the denoiser), their light kept
void reflectDenoiseChecks()
{
    using ps2x::native::Scene;
    auto &n = ps2x::native::counters();
    Scene::setRayTracing(true);
    if (!Scene::rayTracingSupported()) { std::printf("reflection denoiser: no ray tracing, skipped\n"); Scene::setRayTracing(false); return; }
    const int kFrames = 20;
    const uint64_t passes0 = n.rtDenoisePasses[2].load(), traced0 = n.rtPasses[4].load();
    const auto raw = reflectFrames(false, kFrames);
    const uint64_t passesOff = n.rtDenoisePasses[2].load() - passes0;
    const auto dn = reflectFrames(true, kFrames);
    const uint64_t passesOn = n.rtDenoisePasses[2].load() - passes0 - passesOff, traced = n.rtPasses[4].load() - traced0;
    Scene::setRayTracing(false);
    if (raw.size() != size_t(kFrames - 1) || dn.size() != raw.size()) { CHECK(false); return; }
    // over the mirror (x 24..96, y 44..146), frames 10..18 (picture index = frame - 2): the mean change of each channel
    // from one frame to the next, and the mean brightness (the reflected light kept)
    const auto stats = [](const std::vector<std::vector<uint32_t>> &f, double &flicker, double &mean) {
        double sum = 0.0, level = 0.0; uint32_t count = 0;
        for (int k = 9; k <= 16; ++k)
            for (uint32_t y = 44; y <= 146; ++y)
                for (uint32_t x = 24; x <= 96; ++x, ++count)
                    for (int c = 0; c < 3; ++c)
                    {
                        const int a = int((f[size_t(k)][y * 256u + x] >> (8 * c)) & 0xFFu), b = int((f[size_t(k - 1)][y * 256u + x] >> (8 * c)) & 0xFFu);
                        sum += std::abs(a - b);
                        level += a;
                    }
        flicker = sum / double(count * 3u);
        mean = level / double(count * 3u);
    };
    double fRaw = 0, mRaw = 0, fDn = 0, mDn = 0;
    stats(raw, fRaw, mRaw);
    stats(dn, fDn, mDn);
    std::printf("reflection denoiser: flicker raw %.3f denoised %.3f (%.1fx less), mean level raw %.1f denoised %.1f, "
                "traced passes %llu, denoiser passes off/on %llu/%llu\n", fRaw, fDn, fDn > 0.0 ? fRaw / fDn : 0.0, mRaw, mDn,
                (unsigned long long)traced, (unsigned long long)passesOff, (unsigned long long)passesOn);
    CHECK(traced > 0u && passesOff == 0u && passesOn > 0u);
    CHECK(fRaw > 0.5 && fDn * 3.0 <= fRaw);
    CHECK(std::abs(mDn - mRaw) <= 0.15 * mRaw);
}

bool vulkanAvailable()
{
    try { GSVulkanBackend probe; return true; }
    catch (const std::exception &e) { std::printf("SKIP Vulkan part: %s\n", e.what()); return false; }
}

int main()
{
    ps2x::native::setGroundNear(false);   // (issue 138: on by default in the game; the checks that want it turn it on)
    ps2x::native::Scene::setSunlight(0);   // (issue 145: STRONG by default in the game; sunlightChecks turns it on)
#ifdef _WIN32
    _putenv_s("PS2X_NATIVE_SCENE", "2");
    _putenv_s("PS2X_GS_SYNCREADBACK", "1");   // pictures read back at once (the sprite alignment checks show them)
#else
    setenv("PS2X_NATIVE_SCENE", "2", 1);
    setenv("PS2X_GS_SYNCREADBACK", "1", 1);
#endif
    // Issue 101 M2: these cases compare the native renderer with the PS2 path, so texture filtering is OFF (as the
    // PS2); filtering changes perspective-textured pixels on purpose and is checked by replaying a recorded frame.
    ps2x::native::Scene::setTextureFilter(0);
    frontendChecks();
    uiLayerLogicChecks();
    motionChecks();
    frameQueueChecks();
    frameQueueDisplayChecks(true);
    frameQueueDisplayChecks(false);
    worldFromRecordChecks();
    cascadeFitChecks();   // issue 106
    PS2Runtime::IoPaths paths = PS2Runtime::getIoPaths();   // textures are read once a game is "loaded"
    paths.elfPath = "native_draw_test.elf";
    PS2Runtime::setIoPaths(paths);
    if (vulkanAvailable() && vulkanChecks(false, false))
    {
        vulkanChecks(true, false);
        vulkanChecks(true, true);
        vulkanChecks(false, false, 1);
        vulkanChecks(true, true, 2);
        vulkanChecks(false, true, 1, true);
        vulkanChecks(false, false, 0, true, true);
        vulkanChecks(false, true, 1, true, false, true);    // phase 3: terrain lit per pixel
        vulkanChecks(false, false, 0, true, true, true);    // its game colours replaced by the world lighting
        vulkanChecks(false, false, 0, true, true, false, true);   // trees and fences: their colours stay
        g_zpsm = 2u; g_zdiv = 16u;                                 // the game's 16-bit Z buffer
        vulkanChecks(false, false);
        vulkanChecks(true, true, 2);
        g_zpsm = 1u; g_zdiv = 1u;
        // Issue 103 step 3: the same with the texture cache: textures decoded once must give the same pixels, and a
        // texture changed after it was cached (an upload, a draw into it) must be decoded again
        ps2x::gs::NativeRenderer::setTextureCache(true);
        vulkanChecks(false, false, 1);
        vulkanChecks(true, true, 2);
        vulkanChecks(false, true, 1, true, false, true);
        for (int change = 1; change <= 3; ++change)
        {
            vulkanChecks(false, false, 1, false, false, false, false, change);
            // (bilinear from a texture drawn natively reads its high-resolution picture, not the cache: it differs
            // from paraLLEl-GS's at the drawn edge with or without the cache, issue 103 work-step3.md)
            if (change != 3) vulkanChecks(false, false, 2, false, false, false, false, change);
        }
        ps2x::gs::NativeRenderer::setTextureCache(false);
        compactChecks();   // issue 135
        joinChecks();
    partChecks();
    drawVertexChecks();
        shadowChecks();
        shadowChecks(true);   // phase 3: buildings cast shadows too
        cutoutShadowChecks();   // issue 110 step 1
        cascadeChecks();      // issue 106
        occlusionChecks();
        bounceChecks();
        effectViewChecks();   // issue 105 (A1)
        effectsAfterSceneChecks();   // issue 105 (A2)
        rtChecks();                  // issue 116
        sunlightChecks();            // issue 145
        groundRtChecks();            // issue 143
        denoiseChecks();             // issue 125
        reflectDenoiseChecks();      // issue 125 M4
        for (int aa : {1, 2})   // issue 101 M3: the same checks with SMAA and with TAA on (one HUD start for all of them)
        {
            ps2x::native::Scene::setAntiAliasing(aa);
            effectsAfterSceneChecks();
        }
        ps2x::native::Scene::setAntiAliasing(0);
        lineChecks();
        plainRunChecks();   // issue 109 step 4b
        uploadQueueChecks();   // issue 135 step 6
        flushBufferChecks();   // issue 135 step 9
        blobShadowChecks();
        oneDepthChecks();   // issue 142
        writeBackReasonChecks();   // issue 103 A2
        pictureHeightChecks();     // issue 109 step 1
        pipelineChecks();   // issue 103 (A4)
        uiLayerChecks();
        taaChecks();
        smaaChecks();   // issue 101 M3 step 1
        bloomChecks();   // issue 111
        specularChecks();   // last: it points the textures folder at a temporary one
        ps2x::gs::NativeRenderer::setTextureCache(true);   // issue 103: shine maps over cached textures
        specularChecks();
        ps2x::gs::NativeRenderer::setTextureCache(false);
        parallaxChecks();   // issue 126 (a temporary textures folder too)
        groundMaterialChecks();   // issue 131 (a temporary textures folder too)
        stageGroundChecks();   // issue 133 M2
        farGroundChecks();     // issue 142 M2/M3
        displacementChecks(true);   // issue 138 M1
        displacementChecks(false);
        stageObjectsChecks();  // issue 136 M2
        spriteAlignChecks(4.0f, true);   // issue 101 (sharper 2D): 1:1 sprites above PS2 resolution
        spriteAlignChecks(3.75f);        // (1440p's 3.75 high-resolution pixels per PS2 pixel)
        spriteAlignChecks(2.0f);         // (the least: paraLLEl-GS's 2x2 sample grid, which the pictures never go below)
    }
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
