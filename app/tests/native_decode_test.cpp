// Issue 128 step 2: the GS front end's decode of native packets (GS::processNativeGIFPacket) gives exactly the
// triangles, states and GS state afterwards that the plain path (GS::processGIFPacket -> Submit) gives, for random
// packets of the character program's shape (A+D register writes, PACKED RGBAQ/ST/XYZF2 strips, state changes between
// tags, ADC vertices), with the state carried from packet to packet; a refusing backend gets them through Submit.
// (Issue 129 splits a packet into one native draw per run of one state: the draws are joined in order.)
// "bench" (or any argument) also times a character-like packet: ns per packet and per triangle (information only).
#include "runtime/gs/gs_frontend.h"
#include "runtime/native/native_scene.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

namespace
{
struct Recorder final : GSRasterBackend
{
    std::vector<GSPrimitiveBatch> submitted;
    std::vector<GSNativeDraw> natives;
    bool accept = true, keep = true;
    uint64_t nativeTriangles = 0;
    void Initialize(uint8_t *, uint32_t) override {}
    void Reset() override {}
    void Submit(const GSPrimitiveBatch &b) override { if (keep) submitted.push_back(b); }
    bool SubmitNative(const GSNativeDraw &d) override
    {
        nativeTriangles += d.triangles.size();
        if (keep) natives.push_back(d);
        return accept;
    }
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

// Every field of a triangle as text: equal text = equal triangle (no padding bytes compared).
std::string key(const GSPrimitiveBatch &b)
{
    std::string s;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "n%u|", b.vertexCount);
    s += buf;
    for (const GSVertex &v : b.vertices)
    {
        std::snprintf(buf, sizeof(buf), "%a,%a,%a,%u,%u,%u,%u,%a,%a,%a,%u,%u,%u|", v.x, v.y, v.z, v.r, v.g, v.b, v.a, v.q,
                      v.s, v.t, v.u, v.v, v.fog);
        s += buf;
    }
    const GSDrawState &d = b.state;
    const GSContext &c = d.context;
    std::snprintf(buf, sizeof(buf), "F%u,%u,%u,%u S%u,%u,%u,%u Z%u,%u,%u O%u,%u|", c.frame.fbp, c.frame.fbw, c.frame.psm,
                  c.frame.fbmsk, c.scissor.x0, c.scissor.x1, c.scissor.y0, c.scissor.y1, c.zbuf.zbp, c.zbuf.psm,
                  c.zbuf.zmask, c.xyoffset.ofx, c.xyoffset.ofy);
    s += buf;
    const GSTex0Reg &t = c.tex0;
    std::snprintf(buf, sizeof(buf), "T%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u|", t.tbp0, t.tbw, t.psm, t.tw, t.th, t.tcc, t.tfx,
                  t.cbp, t.cpsm, t.csm, t.csa, t.cld);
    s += buf;
    std::snprintf(buf, sizeof(buf), "R%llx,%llx,%llx,%llx,%llx,%llx,%llx|",
                  (unsigned long long)c.tex1, (unsigned long long)c.miptbp1, (unsigned long long)c.miptbp2,
                  (unsigned long long)c.clamp, (unsigned long long)c.alpha, (unsigned long long)c.test,
                  (unsigned long long)c.fba);
    s += buf;
    const GSPrimReg &p = d.prim;
    std::snprintf(buf, sizeof(buf), "P%u,%u%u%u%u%u%u%u%u A%u,%u,%u C%u,%u,%u %u %llx,%llx,%llx,%llx G%u,%u,%u W%u,%u,%u|",
                  unsigned(p.type), p.iip, p.tme, p.fge, p.abe, p.aa1, p.fst, p.ctxt, p.fix, d.texa.ta0, d.texa.aem,
                  d.texa.ta1, d.texclut.cbw, d.texclut.cou, d.texclut.cov, d.pabe, (unsigned long long)d.scanmsk,
                  (unsigned long long)d.dimx, (unsigned long long)d.dthe, (unsigned long long)d.colclamp, d.fogR, d.fogG,
                  d.fogB, d.textureWidth, d.textureHeight, d.linearFilter);
    s += buf;
    return s;
}

void put64(std::vector<uint8_t> &p, uint64_t v) { const auto *b = reinterpret_cast<const uint8_t *>(&v); p.insert(p.end(), b, b + 8); }

void adTag(std::vector<uint8_t> &p, const std::vector<std::pair<uint8_t, uint64_t>> &regs)
{
    put64(p, regs.size() | (1ull << 60));   // NLOOP, NREG 1, A+D
    put64(p, 0xEull);
    for (auto &r : regs) { put64(p, r.second); put64(p, r.first); }
}

// A PACKED strip RGBAQ, ST, XYZF2 (the character program's shape); returns the vertices (kicks) written
uint32_t strip(std::vector<uint8_t> &p, std::mt19937 &rng, uint64_t prim, uint32_t count, bool eop)
{
    std::uniform_int_distribution<uint32_t> any;
    put64(p, count | (uint64_t(eop) << 15) | (1ull << 46) | (prim << 47) | (3ull << 60));
    put64(p, 0x1ull | (0x2ull << 4) | (0x4ull << 8));
    for (uint32_t i = 0; i < count; ++i)
    {
        const uint32_t c = any(rng);
        uint32_t w[4] = {c & 0xFFu, (c >> 8) & 0xFFu, (c >> 16) & 0xFFu, (c >> 24) & 0xFFu};
        p.insert(p.end(), reinterpret_cast<uint8_t *>(w), reinterpret_cast<uint8_t *>(w) + 16);
        float st[4] = {float(any(rng) % 1000u) / 997.0f, float(any(rng) % 1000u) / 991.0f, 0.5f + float(any(rng) % 100u) / 50.0f, 0.0f};
        p.insert(p.end(), reinterpret_cast<uint8_t *>(st), reinterpret_cast<uint8_t *>(st) + 16);
        const bool adc = any(rng) % 7u == 0u;
        uint32_t xyz[4] = {(2048u - 320u + any(rng) % 640u) << 4 | (any(rng) & 15u), (2048u - 224u + any(rng) % 448u) << 4 | (any(rng) & 15u),
                           (any(rng) & 0xFFFFFFu) << 4, ((any(rng) & 0xFFu) << 4) | (adc ? 0x8000u : 0u)};
        p.insert(p.end(), reinterpret_cast<uint8_t *>(xyz), reinterpret_cast<uint8_t *>(xyz) + 16);
    }
    return count;
}

std::shared_ptr<const ps2x::native::Batch> meshOf(uint32_t vertices)
{
    auto b = std::make_shared<ps2x::native::Batch>();
    b->camera = {1000.0f, 1000.0f, 2048.0f, 2048.0f, 0.0f, 8.0e6f};
    b->vertices.resize(vertices);
    return b;
}

struct Packet
{
    std::vector<uint8_t> bytes;
    uint32_t kicks = 0;
};

Packet randomPacket(std::mt19937 &rng)
{
    std::uniform_int_distribution<uint32_t> any;
    Packet pk;
    const uint32_t ctx = any(rng) & 1u;
    const uint64_t prims[] = {3u, 4u, 5u};   // TRIANGLE, TRISTRIP, TRIFAN
    const uint32_t tags = 1u + any(rng) % 3u;
    for (uint32_t t = 0; t < tags; ++t)
    {
        std::vector<std::pair<uint8_t, uint64_t>> regs;
        if (any(rng) % 2u) regs.push_back({uint8_t(0x06u + ctx), (uint64_t(any(rng)) << 32 | any(rng)) & ~(7ull << 61)});   // TEX0
        if (any(rng) % 2u) regs.push_back({uint8_t(0x42u + ctx), uint64_t(any(rng) & 0xFFu) | (uint64_t(any(rng) & 0xFFu) << 32)});   // ALPHA
        if (any(rng) % 3u == 0u) regs.push_back({uint8_t(0x47u + ctx), uint64_t(any(rng) & 0x7FFFFu)});   // TEST
        if (any(rng) % 4u == 0u) regs.push_back({uint8_t(0x14u + ctx), uint64_t(any(rng) & 0x3FFu)});   // TEX1
        if (any(rng) % 4u == 0u) regs.push_back({uint8_t(0x4Cu + ctx), uint64_t(any(rng) & 0x1FFu) | (10ull << 16)});   // FRAME
        if (!regs.empty()) adTag(pk.bytes, regs);
        const uint64_t prim = prims[any(rng) % 3u] | (uint64_t(any(rng) & 0x7Fu) << 3 & ~(1ull << 9)) | (uint64_t(ctx) << 9);
        pk.kicks += strip(pk.bytes, rng, prim, 3u + any(rng) % 60u, t + 1u == tags);
    }
    return pk;
}

void equivalenceChecks()
{
    std::vector<uint8_t> vram(4u << 20);
    GS reference, native, refusing;
    Recorder *ref = new Recorder, *nat = new Recorder, *fb = new Recorder;
    fb->accept = false;
    reference.init(vram.data(), uint32_t(vram.size()));
    native.init(vram.data(), uint32_t(vram.size()));
    refusing.init(vram.data(), uint32_t(vram.size()));
    reference.setRasterBackend(std::unique_ptr<GSRasterBackend>(ref));
    native.setRasterBackend(std::unique_ptr<GSRasterBackend>(nat));
    refusing.setRasterBackend(std::unique_ptr<GSRasterBackend>(fb));
    std::mt19937 rng(128u);
    size_t triangles = 0, packets = 0;
    for (int i = 0; i < 3000 && failures < 20; ++i)
    {
        const Packet pk = randomPacket(rng);
        ref->submitted.clear();
        nat->natives.clear();
        nat->submitted.clear();
        fb->submitted.clear();
        reference.processGIFPacket(pk.bytes.data(), uint32_t(pk.bytes.size()));
        native.processNativeGIFPacket(pk.bytes.data(), uint32_t(pk.bytes.size()), meshOf(pk.kicks));
        refusing.processNativeGIFPacket(pk.bytes.data(), uint32_t(pk.bytes.size()), meshOf(pk.kicks));
        if (ref->submitted.empty()) continue;
        ++packets;
        // issue 129: a packet whose state changes between triangles goes as one native draw per run of one state;
        // joined in order they are the packet's triangles
        CHECK(!nat->natives.empty() && nat->submitted.empty());
        if (nat->natives.empty()) continue;
        GSNativeDraw d;
        for (const GSNativeDraw &part : nat->natives)
        {
            CHECK(part.mesh == nat->natives[0].mesh && part.meshIndex.size() == part.triangles.size());
            // issue 130 step 1: the renderer skips its per-triangle state check for native draws: every triangle of
            // a part has the first's state byte for byte and is one triangle
            for (const GSPrimitiveBatch &t : part.triangles)
                CHECK(t.vertexCount == 3 && std::memcmp(&t.state, &part.triangles[0].state, sizeof(t.state)) == 0);
            d.triangles.insert(d.triangles.end(), part.triangles.begin(), part.triangles.end());
            d.meshIndex.insert(d.meshIndex.end(), part.meshIndex.begin(), part.meshIndex.end());
        }
        CHECK(d.triangles.size() == ref->submitted.size() && d.meshIndex.size() == d.triangles.size());
        CHECK(fb->submitted.size() == ref->submitted.size());
        for (size_t t = 0; t < ref->submitted.size() && t < d.triangles.size(); ++t)
        {
            const std::string want = key(ref->submitted[t]);
            CHECK(key(d.triangles[t]) == want);
            if (t < fb->submitted.size()) CHECK(key(fb->submitted[t]) == want);
            CHECK(d.meshIndex[t][2] < pk.kicks && d.meshIndex[t][0] != d.meshIndex[t][1]);
        }
        triangles += ref->submitted.size();
    }
    // the GS state afterwards: one plain packet in each gives the same triangle
    std::vector<uint8_t> tail;
    strip(tail, rng, 3u, 3u, true);
    ref->submitted.clear();
    nat->submitted.clear();
    reference.processGIFPacket(tail.data(), uint32_t(tail.size()));
    native.processGIFPacket(tail.data(), uint32_t(tail.size()));
    CHECK(ref->submitted.size() == 1u && nat->submitted.size() == 1u);
    if (ref->submitted.size() == 1u && nat->submitted.size() == 1u) CHECK(key(ref->submitted[0]) == key(nat->submitted[0]));
    std::printf("equivalence: %zu packets, %zu triangles compared\n", packets, triangles);
}

void bench()
{
    std::vector<uint8_t> vram(4u << 20);
    GS gs;
    gs.init(vram.data(), uint32_t(vram.size()));
    Recorder *rec = new Recorder;
    rec->keep = false;
    gs.setRasterBackend(std::unique_ptr<GSRasterBackend>(rec));
    std::mt19937 rng(7u);
    Packet pk;
    adTag(pk.bytes, {{0x06u, 0x0000000400008000ull}, {0x42u, 0x44u}, {0x47u, 0x5000Du}, {0x14u, 0x60u}});
    pk.kicks = strip(pk.bytes, rng, 4u | (1u << 3) | (1u << 4), 36u, true);   // Gouraud, textured strip of 36 vertices
    const auto mesh = meshOf(pk.kicks);
    const int iterations = 200000;
    for (int i = 0; i < 2000; ++i) gs.processNativeGIFPacket(pk.bytes.data(), uint32_t(pk.bytes.size()), mesh);
    rec->nativeTriangles = 0;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) gs.processNativeGIFPacket(pk.bytes.data(), uint32_t(pk.bytes.size()), mesh);
    const double ns = double(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
    std::printf("bench: %d packets of %u vertices, %.0f ns per packet, %.1f ns per triangle\n", iterations, pk.kicks,
                ns / iterations, rec->nativeTriangles ? ns / double(rec->nativeTriangles) : 0.0);
}
} // namespace

int main(int argc, char **argv)
{
    equivalenceChecks();
    if (argc > 1) bench();
    std::printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
