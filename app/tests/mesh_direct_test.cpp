// Issue 135 step 0: what the character program's packet carries per vertex, made from the run's inputs without a
// packet (characterSentValues), so a decoded batch can be drawn without one. Without game data, on random runs:
// 1. every value equals the packet the builder of issue 103 step 5 made (kept here as it was, as the reference);
// 2. the builder, now a writer of those values, still gives the reference's bytes and CLIP register;
// 3. the values line up with decodeCharacterBatch's vertices (count, texture coordinates, strip starts) and its
//    view positions project onto the packet's X and Y.
// Against the real program (captured runs, game data): dw5xl_vu1_lift_test skipcheck <capture>.
#include "runtime/native/native_scene.h"
#include "../src/dw5xl_native_decoders.h"
#include "runtime/ps2_vu1.h"
#include "ps2_runtime.h"

#include <chrono>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern const uint32_t g_ps2RecompiledFunctionTableBase = 0x1000;
extern const uint32_t g_ps2RecompiledFunctionTableEnd = 0x1004;
extern const uint32_t g_ps2RecompiledFunctionTableSlotCount = 1;
PS2Runtime::RecompiledFunction g_ps2RecompiledFunctionTable[] = {nullptr};

namespace
{
int g_failures = 0;
uint64_t g_checks = 0;
void check(bool ok, const char *what)
{
    std::printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_failures;
}

// ---- the reference: buildCharacterPacket as issue 103 step 5 wrote it (checked against the program by skipcheck) ----
struct Q { float f[4]; int32_t i[4]; };
Q qw(const uint8_t *data, uint32_t address)
{
    Q q;
    std::memcpy(q.f, data + (address & 0x3FFu) * 16u, 16);
    std::memcpy(q.i, data + (address & 0x3FFu) * 16u, 16);
    return q;
}
uint32_t clipFlags(const float (&v)[3], float w)
{
    uint32_t wb;
    std::memcpy(&wb, &w, 4);
    const int32_t limit = (wb & 0x7F800000u) != 0u ? int32_t(wb & 0x7FFFFFFFu) : 0x007FFFFF;
    uint32_t out = 0;
    for (int k = 0; k < 3; ++k)
    {
        uint32_t b;
        std::memcpy(&b, &v[k], 4);
        out |= (int32_t(b) > limit ? 1u : 0u) << (2 * k);
        out |= (int32_t(b ^ 0x80000000u) > limit ? 1u : 0u) << (2 * k + 1);
    }
    return out;
}
int32_t ftoi(float v, float scale)
{
    const double d = double(v) * double(scale);
    return d >= 2147483647.0 ? 2147483647 : d <= -2147483648.0 ? int32_t(-2147483647 - 1) : int32_t(d);
}
void put(std::vector<uint8_t> &out, const void *qword)
{
    const uint8_t *b = static_cast<const uint8_t *>(qword);
    out.insert(out.end(), b, b + 16);
}
bool referencePacket(const uint8_t *vuData, const VU1State &state, std::vector<uint8_t> &packet, uint32_t &clip,
                     std::vector<uint8_t> *culledOut)
{
    const uint32_t top = state.top & 0x3FFu;
    const uint32_t count = uint32_t(qw(vuData, top + 3u).i[0]) & 0x7FFFu;
    if (count == 0 || count > 256)
        return false;
    packet.clear();
    for (uint32_t k = 0; k < 4; ++k)
        put(packet, vuData + ((top + k) & 0x3FFu) * 16u);
    const float q = state.vf[2][2], nearW = state.vf[2][3];
    const float k1 = state.vf[25][2], k2 = state.vf[25][3];
    uint32_t alpha;
    std::memcpy(&alpha, &state.vf[19][3], 4);
    const uint32_t vi10 = uint32_t(state.vi[10]), vi15 = uint32_t(state.vi[15]);
    uint32_t clipw = 0;
    uint32_t p = top + 4u;
    for (uint32_t v = 0; v < count; ++v)
    {
        const Q h = qw(vuData, p++);
        const int bones = h.i[3];
        if (bones < 1 || bones > 3)
            return false;
        float c[4] = {}, nl[3] = {};
        for (int b = 0; b < bones; ++b)
        {
            const Q n = qw(vuData, p), pos = qw(vuData, p + 1u);
            p += 2u;
            const uint32_t base = uint32_t(n.i[3]);
            for (int col = 0; col < 4; ++col)
            {
                const Q m = qw(vuData, base + 296u + uint32_t(col));
                for (int r = 0; r < 4; ++r)
                    c[r] += m.f[r] * pos.f[col];
            }
            for (int col = 0; col < 3; ++col)
            {
                const Q l = qw(vuData, base + 16u + uint32_t(col));
                for (int r = 0; r < 3; ++r)
                    nl[r] += l.f[r] * n.f[col];
            }
        }
        uint32_t rgba[4];
        for (int ch = 0; ch < 3; ++ch)
        {
            float col = state.vf[12][ch] * std::max(nl[0], 0.0f) + state.vf[13][ch] * std::max(nl[1], 0.0f) +
                        state.vf[14][ch] * std::max(nl[2], 0.0f) + state.vf[15][ch];
            col = std::min(col, state.vf[29][ch]);
            rgba[ch] = uint32_t(ftoi(col, 1.0f));
        }
        rgba[3] = alpha;
        const float w = c[3];
        const float g[3] = {c[0] - k1 * w, c[1] - k1 * w, k1};
        clipw = ((clipw << 6) | clipFlags(g, k2 * w)) & 0xFFFFFFu;
        const bool culled = !(w - nearW > 0.0f) || (clipw & 0x3CFu) != 0u;
        if (culledOut) culledOut->push_back(culled ? 1 : 0);
        const float inv = 1.0f / w;
        uint32_t st[4];
        std::memcpy(&st[0], &h.f[0], 4);
        std::memcpy(&st[1], &h.f[1], 4);
        std::memcpy(&st[2], &q, 4);
        st[3] = 0;
        const uint32_t xyz[4] = {uint32_t(ftoi(c[0] * inv, 16.0f)), uint32_t(ftoi(c[1] * inv, 16.0f)),
                                 uint32_t(ftoi(c[2] * inv, 16.0f)),
                                 ((culled ? vi15 : uint32_t(h.i[2])) + vi10) & 0xFFFFu};
        put(packet, st);
        put(packet, rgba);
        put(packet, xyz);
    }
    clip = clipw;
    return true;
}

// ---- random runs of the character program's shape ----
struct Run
{
    std::vector<uint8_t> data = std::vector<uint8_t>(16384, 0);
    VU1State state{};
    float fx = 0, fy = 0, cx = 0, cy = 0;
    uint32_t count = 0;
    void q(uint32_t a, float x, float y, float z, float w) { const float v[4] = {x, y, z, w}; std::memcpy(&data[a * 16], v, 16); }
    void qi(uint32_t a, float x, float y, int32_t z, int32_t w)
    {
        std::memcpy(&data[a * 16], &x, 4); std::memcpy(&data[a * 16 + 4], &y, 4);
        std::memcpy(&data[a * 16 + 8], &z, 4); std::memcpy(&data[a * 16 + 12], &w, 4);
    }
};

Run makeRun(std::mt19937 &rng, bool broken)
{
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    const auto range = [&](float lo, float hi) { return lo + (hi - lo) * unit(rng); };
    Run r;
    r.fx = range(300, 700); r.fy = range(150, 400); r.cx = 2048; r.cy = 2048;
    const float za = range(50, 200), zb = range(1e5f, 2e6f);
    const uint32_t bases[3] = {0x80, 0xA0, 0xC0};
    for (uint32_t base : bases)
    {
        // a bone: a turn about y, a move in front of the camera; clip matrix = projection * [R | t] (columns stored)
        const float a = range(-0.6f, 0.6f), c = std::cos(a), s = std::sin(a);
        const float R[3][3] = {{c, 0, s}, {0, 1, 0}, {-s, 0, c}};
        const float t[3] = {range(-40, 40), range(-40, 40), range(150, 900)};
        float m[4][4];
        for (int k = 0; k < 3; ++k)
        {
            m[0][k] = r.fx * R[0][k] + r.cx * R[2][k];
            m[1][k] = r.fy * R[1][k] + r.cy * R[2][k];
            m[2][k] = za * R[2][k];
            m[3][k] = R[2][k];
        }
        m[0][3] = r.fx * t[0] + r.cx * t[2];
        m[1][3] = r.fy * t[1] + r.cy * t[2];
        m[2][3] = za * t[2] + zb;
        m[3][3] = t[2];
        for (int col = 0; col < 4; ++col) r.q(base + 296 + uint32_t(col), m[0][col], m[1][col], m[2][col], m[3][col]);
        for (uint32_t k = 0; k < 3; ++k) r.q(base + 16 + k, range(-1, 1), range(-1, 1), range(-1, 1), 0);
    }
    const uint64_t tag[2] = {0x1000000000008002ull, 0xEull};
    std::memcpy(&r.data[0], tag, 16);
    r.q(1, range(0, 9), 0, 8, 0);
    r.q(2, range(0, 9), 0, 22, 0);
    r.count = 3u + rng() % 8u;
    r.qi(3, 0, 0, 0, 0);
    std::memcpy(&r.data[3 * 16], &r.count, 4);
    uint32_t a = 4;
    for (uint32_t v = 0; v < r.count; ++v)
    {
        int bones = 1 + int(rng() % 3u);
        if (broken && v == r.count - 1u) bones = 0;   // a run the program's shape does not allow
        const int32_t flag = (v < 2 || rng() % 9u == 0u) ? 0x8000 : 0;
        r.qi(a++, range(0, 4), range(0, 4), flag, bones);
        for (int b = 0; b < bones; ++b)
        {
            // weights: the positions' w sum to 1 over the bones
            const float w = 1.0f / float(bones);
            r.q(a, range(-1, 1) * w, range(-1, 1) * w, range(-1, 1) * w, 0);   // normal; its w word: the bone's base
            const int32_t base = int32_t(bases[rng() % 3u]);
            std::memcpy(&r.data[a * 16 + 12], &base, 4);
            ++a;
            // most points in view; some behind the camera, some far to the side (left out by the program)
            const uint32_t where = rng() % 12u;
            const float x = where == 0u ? 1e6f : range(-60, 60), z = where == 1u ? -2000.0f : range(-60, 60);
            r.q(a++, x * w, range(-60, 60) * w, z * w, w);
        }
    }
    VU1State &s = r.state;
    s.top = 0;
    s.vf[2][2] = range(0.5f, 2.0f);
    s.vf[2][3] = range(1.0f, 20.0f);
    const uint32_t alpha = rng() % 256u;
    std::memcpy(&s.vf[19][3], &alpha, 4);
    s.vf[25][2] = 2048.0f;
    s.vf[25][3] = 2047.0f;
    s.vi[10] = uint16_t(rng());
    s.vi[15] = uint16_t(rng());
    for (int ch = 0; ch < 3; ++ch)
    {
        s.vf[12][ch] = range(0, 200); s.vf[13][ch] = range(0, 100); s.vf[14][ch] = range(0, 60);
        s.vf[15][ch] = range(0, 80);  s.vf[29][ch] = range(128, 255);
    }
    return r;
}

uint32_t word(const std::vector<uint8_t> &packet, uint32_t vertex, uint32_t reg, int lane)
{
    uint32_t w;
    std::memcpy(&w, &packet[(4 + 3 * vertex + reg) * 16 + uint32_t(lane) * 4], 4);
    return w;
}

void randomRuns()
{
    std::mt19937 rng(135);
    uint64_t runs = 0, vertices = 0, culledVertices = 0, projected = 0, refusedRuns = 0;
    bool values = true, bytes = true, lineUp = true, positions = true, refusals = true;
    double worst = 0.0;
    for (int i = 0; i < 20000; ++i)
    {
        const bool broken = i % 50 == 49;
        const Run r = makeRun(rng, broken);
        std::vector<uint8_t> ref, built, culled;
        uint32_t refClip = 0, builtClip = 0;
        const bool refOk = referencePacket(r.data.data(), r.state, ref, refClip, &culled);
        ps2x::native::CharacterSent sent;
        const bool sentOk = ps2x::native::characterSentValues(r.data.data(), r.state, sent);
        const bool builtOk = ps2x::native::buildCharacterPacket(r.data.data(), r.state, built, builtClip);
        if (sentOk != refOk || builtOk != refOk) { refusals = false; continue; }
        if (!refOk) { ++refusedRuns; continue; }
        ++runs;
        if (built != ref || builtClip != refClip) bytes = false;
        if (sent.vertices.size() != r.count || sent.clip != refClip) { values = false; continue; }
        ps2x::native::Batch batch;
        const bool decoded = ps2x::native::decodeCharacterBatch(r.data.data(), r.state, batch);
        if (!decoded || batch.vertices.size() != r.count) { lineUp = false; continue; }
        for (uint32_t v = 0; v < r.count; ++v)
        {
            const auto &sv = sent.vertices[v];
            ++vertices;
            g_checks += 12;
            if (sv.st[0] != word(ref, v, 0, 0) || sv.st[1] != word(ref, v, 0, 1) || sent.q != word(ref, v, 0, 2)) values = false;
            for (int ch = 0; ch < 3; ++ch)
                if (sv.rgb[ch] != word(ref, v, 1, ch)) values = false;
            if (sent.alpha != word(ref, v, 1, 3)) values = false;
            for (int k = 0; k < 3; ++k)
                if (sv.xyz[k] != word(ref, v, 2, k)) values = false;
            if (sv.flags != (word(ref, v, 2, 3) & 0xFFFFu)) values = false;
            if (sv.culled != (culled[v] != 0)) values = false;
            if (sv.noTriangle() != ((word(ref, v, 2, 3) >> 15 & 1u) != 0u) || sv.fog() != ((word(ref, v, 2, 3) >> 4) & 0xFFu)) values = false;
            culledVertices += sv.culled ? 1u : 0u;
            // the batch's vertex v is the packet's vertex v
            const auto &bv = batch.vertices[v];
            uint32_t u0, u1;
            std::memcpy(&u0, &bv.uv[0], 4);
            std::memcpy(&u1, &bv.uv[1], 4);
            Q h;
            {
                // the vertex's header word: found again by walking the run
                uint32_t p = 4;
                for (uint32_t k = 0; k < v; ++k) p += 1u + 2u * uint32_t(qw(r.data.data(), p).i[3]);
                h = qw(r.data.data(), p);
            }
            if (u0 != sv.st[0] || u1 != sv.st[1] || bv.noKick != ((h.i[2] & 0x8000) != 0)) lineUp = false;
            // and its view position, projected with the batch's camera, lands on the packet's X and Y (12.4)
            if (!sv.culled && bv.pos[2] > 1.0f)
            {
                const double x = (double(batch.camera.fx) * bv.pos[0] / bv.pos[2] + batch.camera.cx) * 16.0;
                const double y = (double(batch.camera.fy) * bv.pos[1] / bv.pos[2] + batch.camera.cy) * 16.0;
                const double dx = std::abs(x - double(int32_t(sv.xyz[0]))), dy = std::abs(y - double(int32_t(sv.xyz[1])));
                worst = std::max({worst, dx, dy});
                if (dx > 4.0 || dy > 4.0) positions = false;   // a quarter of a PS2 pixel
                ++projected;
            }
        }
    }
    std::printf("runs %llu (not buildable %llu), vertices %llu, left out by the program %llu, projected %llu, worst offset %.3f / 16 pixel, %llu value checks\n",
                (unsigned long long)runs, (unsigned long long)refusedRuns, (unsigned long long)vertices,
                (unsigned long long)culledVertices, (unsigned long long)projected, worst, (unsigned long long)g_checks);
    check(refusals && refusedRuns > 0, "runs the builder refuses are refused by the value pass too");
    check(values && vertices > 50000, "every value equals the reference packet's (ST, Q, colour, alpha, XYZ, flag word, left out)");
    check(bytes, "the builder still writes the reference's bytes and CLIP register");
    check(lineUp, "values line up with the decoded batch (count, texture coordinates, strip starts)");
    check(positions && projected > 20000, "the batch's view positions project onto the packet's X and Y");
    check(culledVertices > 1000 && culledVertices < vertices, "some vertices left out, most not");
}
} // namespace

// Issue 135 step 8b: the one-pass function (the batch and the packet's values in one walk over the run, each bone
// worked out once) gives the same bytes as decodeCharacterBatch followed by characterSentValues, and refuses the
// same runs.
void onePassChecks()
{
    std::mt19937 rng(1358);
    uint64_t runs = 0, vertices = 0, refused = 0;
    bool same = true, refusals = true;
    const auto bits = [](const void *a, const void *b, size_t n) { return std::memcmp(a, b, n) == 0; };
    for (int i = 0; i < 100000; ++i)
    {
        const Run r = makeRun(rng, i % 50 == 49);
        ps2x::native::Batch a, b;
        ps2x::native::CharacterSent sent;
        const bool decoded = ps2x::native::decodeCharacterBatch(r.data.data(), r.state, a);
        const bool sentOk = decoded && ps2x::native::characterSentValues(r.data.data(), r.state, sent);
        uint32_t clip = r.state.clip;
        const bool one = ps2x::native::characterOnePass(r.data.data(), r.state, b, clip);
        if (one != (decoded && sentOk)) { refusals = false; continue; }
        if (!one) { ++refused; continue; }
        ++runs;
        g_checks += 8;
        if (!bits(&a.camera, &b.camera, sizeof(a.camera)) || !bits(a.light, b.light, sizeof(a.light)) ||
            !bits(a.lightColor, b.lightColor, sizeof(a.lightColor)) || !bits(a.ambient, b.ambient, sizeof(a.ambient)) ||
            !bits(a.maxColor, b.maxColor, sizeof(a.maxColor)) || !bits(a.header, b.header, sizeof(a.header)))
            same = false;
        if (a.vertices.size() != b.vertices.size() || b.sent.size() != sent.vertices.size() || clip != sent.clip ||
            b.sentQ != sent.q || b.sentAlpha != sent.alpha)
        {
            same = false;
            continue;
        }
        for (size_t v = 0; v < a.vertices.size(); ++v)
        {
            ++vertices;
            const auto &x = a.vertices[v], &y = b.vertices[v];
            if (!bits(x.pos, y.pos, sizeof(x.pos)) || !bits(x.normal, y.normal, sizeof(x.normal)) || !bits(x.uv, y.uv, sizeof(x.uv)) ||
                !bits(x.color, y.color, sizeof(x.color)) || x.noKick != y.noKick)
                same = false;
            const auto &s = sent.vertices[v];
            const auto &t = b.sent[v];
            if (s.st[0] != t.st[0] || s.st[1] != t.st[1] || s.rgb[0] != t.rgb[0] || s.rgb[1] != t.rgb[1] || s.rgb[2] != t.rgb[2] ||
                s.xyz[0] != t.xyz[0] || s.xyz[1] != t.xyz[1] || s.xyz[2] != t.xyz[2] || s.flags != t.flags)
                same = false;
        }
    }
    check(same, "one pass: the batch and the packet's values are the two passes' bytes");
    check(refusals, "one pass: refuses the runs the two passes refuse");
    check(runs > 90000 && refused > 1000, "one pass: runs and refused runs were both covered");
    std::printf("one pass: %llu runs, %llu vertices, %llu refused runs, same bytes %s\n", (unsigned long long)runs,
                (unsigned long long)vertices, (unsigned long long)refused, same && refusals ? "yes" : "NO");
    if (std::getenv("DW5XL_BENCH"))
    {
        std::mt19937 brng(7);
        std::vector<Run> set;
        for (int i = 0; i < 2000; ++i) set.push_back(makeRun(brng, false));
        for (int pass = 0; pass < 2; ++pass)
        {
            ps2x::native::Batch batch;
            ps2x::native::CharacterSent sent;
            uint64_t n = 0, sink = 0;
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 200; ++it)
                for (const Run &r : set)
                {
                    uint32_t clip = 0;
                    if (pass == 0)
                    {
                        ps2x::native::decodeCharacterBatch(r.data.data(), r.state, batch);
                        ps2x::native::characterSentValues(r.data.data(), r.state, sent);
                        sink += sent.clip;
                    }
                    else
                    {
                        ps2x::native::characterOnePass(r.data.data(), r.state, batch, clip);
                        sink += clip;
                    }
                    n += batch.vertices.size();
                }
            const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
            std::printf("bench %s: %.0f ns per run, %.1f ns per vertex (%llu)\n", pass == 0 ? "two passes" : "one pass",
                        ns / (200.0 * set.size()), ns / double(n), (unsigned long long)sink);
        }
    }
}

int main()
{
    randomRuns();
    onePassChecks();
    std::printf("%s (%d failed)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
