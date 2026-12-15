// Issue 103 step 1 (M1): DW5's VU1 program decoders (moved from the runtime's native_scene.cpp): the character
// program and the world programs (terrain, buildings, trees and fences) recognised by their code, their inputs read
// into native::Batch for the fork's renderer. Registered with the runtime per disc (install below).
#include "dw5xl_native_decoders.h"
#include "runtime/ps2_vu1.h"
#include "game_overrides.h"
#include "ps2_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ps2x::native
{
    namespace
    {
        // The character program's own code (entry 0x0010 up to 0x0950), wherever its microcode image puts it.
        constexpr uint32_t kEntry = 0x0010, kEnd = 0x0950;
        constexpr uint64_t kCodeHash = 0x0064f9db3e75f3ebull;

        uint64_t fnv(const uint8_t *data, size_t size)
        {
            uint64_t h = 1469598103934665603ull;
            for (size_t i = 0; i < size; ++i)
                h = (h ^ data[i]) * 1099511628211ull;
            return h;
        }

        struct Q { float f[4]; int32_t i[4]; };
        Q qw(const uint8_t *data, uint32_t address)
        {
            Q q;
            std::memcpy(q.f, data + (address & 0x3FFu) * 16u, 16);
            std::memcpy(q.i, data + (address & 0x3FFu) * 16u, 16);
            return q;
        }

        // A clip matrix (m[row][column], columns as the program keeps them) split into the projection (Camera) and
        // the view-space transform: view = sr * p + t, sr a rotation scaled by `scale` (the model's own scale).
        struct Split { float sr[3][3]; float t[3]; float scale; Camera cam; bool ok; };

        Split splitClip(const float (&m)[4][4])
        {
            Split b{};
            const float rw[3] = {m[3][0], m[3][1], m[3][2]};
            const float tw = m[3][3];
            const float sc = std::sqrt(rw[0] * rw[0] + rw[1] * rw[1] + rw[2] * rw[2]);
            if (!(sc > 1e-6f))
                return b;
            const float u[3] = {rw[0] / sc, rw[1] / sc, rw[2] / sc};
            auto dot = [&](int row) { return (m[row][0] * u[0] + m[row][1] * u[1] + m[row][2] * u[2]) / sc; };
            const float cx = dot(0), cy = dot(1), za = dot(2);
            float rx[3], ry[3];
            for (int k = 0; k < 3; ++k)
            {
                rx[k] = m[0][k] - cx * rw[k];
                ry[k] = m[1][k] - cy * rw[k];
            }
            const float fx = std::sqrt(rx[0] * rx[0] + rx[1] * rx[1] + rx[2] * rx[2]) / sc;
            const float fy = std::sqrt(ry[0] * ry[0] + ry[1] * ry[1] + ry[2] * ry[2]) / sc;
            if (!(fx > 1e-6f) || !(fy > 1e-6f))
                return b;
            for (int k = 0; k < 3; ++k)
            {
                b.sr[0][k] = rx[k] / fx;
                b.sr[1][k] = ry[k] / fy;
                b.sr[2][k] = rw[k];
            }
            b.t[0] = (m[0][3] - cx * tw) / fx;
            b.t[1] = (m[1][3] - cy * tw) / fy;
            b.t[2] = tw;
            b.scale = sc;
            b.cam = Camera{fx, fy, cx, cy, za, m[2][3] - za * tw};
            b.ok = true;
            return b;
        }

        // One bone: its clip matrix (4 column qwords at base + 296); see tools/debug/vu1_scene_export.py split().
        struct Bone { float sr[3][3]; float t[3]; Camera cam; float lightLocal[3]; bool ok; };

        Bone bone(const uint8_t *data, uint32_t base)
        {
            Bone b{};
            float m[4][4]; // m[row][column]
            for (int c = 0; c < 4; ++c)
            {
                const Q col = qw(data, base + 296u + uint32_t(c));
                for (int r = 0; r < 4; ++r)
                    m[r][c] = col.f[r];
            }
            const Split s = splitClip(m);
            if (!s.ok)
                return b;
            std::memcpy(b.sr, s.sr, sizeof(b.sr));
            std::memcpy(b.t, s.t, sizeof(b.t));
            b.cam = s.cam;
            for (int k = 0; k < 3; ++k)
                b.lightLocal[k] = qw(data, base + 16u + uint32_t(k)).f[0];
            b.ok = true;
            return b;
        }

        // Phase 3: the world programs whose inputs are decoded, by entry and code (up to the program's end bit).
        struct WorldProgram { uint32_t entry, end; uint64_t hash; Kind kind; };
        constexpr WorldProgram kWorld[] = {
            {0x0800, 0x0C48, 0x6086210887cf982cull, Kind::Terrain},  // the ground and hills
            {0x2400, 0x27E0, 0x871dd9aa513d6534ull, Kind::Building}, // walls, gates, towers
            {0x2400, 0x2750, 0x1924deb5ab14f303ull, Kind::Building}, // buildings further away
            {0x0800, 0x0B18, 0x10f49d7f316905c0ull, Kind::Prop},     // trees, fences, distant camps
        };
    } // namespace

    bool isCharacterProgram(const uint8_t *vuCode, uint32_t pc, uint64_t codeGeneration)
    {
        if (pc != kEntry || !vuCode)
            return false;
        thread_local uint64_t s_generation = ~0ull;
        thread_local const uint8_t *s_code = nullptr;
        thread_local bool s_match = false;
        if (codeGeneration != s_generation || vuCode != s_code)
        {
            s_generation = codeGeneration;
            s_code = vuCode;
            s_match = fnv(vuCode + kEntry, kEnd - kEntry) == kCodeHash;
        }
        return s_match;
    }

    bool isWorldProgram(const uint8_t *vuCode, uint32_t pc, uint64_t codeGeneration, Kind &kind)
    {
        if ((pc != 0x0800 && pc != 0x2400) || !vuCode)
            return false;
        struct Cache { uint64_t generation = ~0ull; const uint8_t *code = nullptr; int match = -1; };
        thread_local Cache s_cache[2];
        Cache &c = s_cache[pc == 0x2400 ? 1 : 0];
        if (codeGeneration != c.generation || vuCode != c.code)
        {
            c.generation = codeGeneration;
            c.code = vuCode;
            c.match = -1;
            for (int i = 0; i < int(sizeof(kWorld) / sizeof(kWorld[0])); ++i)
                if (kWorld[i].entry == pc && fnv(vuCode + kWorld[i].entry, kWorld[i].end - kWorld[i].entry) == kWorld[i].hash)
                {
                    c.match = i;
                    break;
                }
        }
        if (c.match < 0)
            return false;
        kind = kWorld[c.match].kind;
        return true;
    }

    bool decodeWorldBatch(const uint8_t *vuData, const VU1State &state, Kind kind, Batch &out)
    {
        float m[4][4]; // the clip matrix: vf1-vf4 are its columns
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r)
                m[r][c] = state.vf[1 + c][r];
        const Split s = splitClip(m);
        if (!s.ok)
            return false;
        out.kind = kind;
        out.camera = s.cam;
        const uint32_t top = state.top & 0x3FFu;
        const int32_t batches = std::max<int32_t>(qw(vuData, top).i[0], 1);
        if (batches > 64)
            return false;
        out.vertices.clear();
        uint32_t p = top + 1u;
        for (int32_t b = 0; b < batches; ++b)
        {
            const uint32_t n = uint32_t(qw(vuData, p).i[0]) & 0x7FFFu;
            ++p;
            if (n > 1024u || out.vertices.size() + n > 4096u)
                return false;
            // per batch: n positions, [n normals], n colours, n texture coordinates
            const bool normals = kind != Kind::Prop;
            const uint32_t colors = p + (normals ? 2u : 1u) * n, uvs = colors + n;
            for (uint32_t i = 0; i < n; ++i)
            {
                const Q pos = qw(vuData, p + i), nrm = qw(vuData, p + n + i), col = qw(vuData, colors + i),
                        uv = qw(vuData, uvs + i);
                Vertex vx{};
                for (int r = 0; r < 3; ++r)
                {
                    vx.pos[r] = s.sr[r][0] * pos.f[0] + s.sr[r][1] * pos.f[1] + s.sr[r][2] * pos.f[2] + s.t[r];
                    if (normals)
                        vx.normal[r] = (s.sr[r][0] * nrm.f[0] + s.sr[r][1] * nrm.f[1] + s.sr[r][2] * nrm.f[2]) / s.scale;
                }
                for (int k = 0; k < 4; ++k)
                    vx.color[k] = col.f[k];
                vx.uv[0] = uv.f[0];
                vx.uv[1] = uv.f[1];
                out.vertices.push_back(vx);
            }
            p += (normals ? 4u : 3u) * n;
        }
        // A2 step 2: the transform and a key for the run's model-space data (positions of its first vertices as sent)
        for (int r = 0; r < 3; ++r)
        {
            for (int k = 0; k < 3; ++k) out.modelToView[r][k] = s.sr[r][k];
            out.modelToView[r][3] = s.t[r];
        }
        {
            const uint32_t first = top + 2u;   // the first batch's positions
            uint64_t key = 0xcbf29ce484222325ull;
            const uint32_t n0 = uint32_t(qw(vuData, top + 1u).i[0]) & 0x7FFFu;
            for (uint32_t i = 0; i < std::min<uint32_t>(n0, 4u); ++i)
            {
                const Q pos = qw(vuData, first + i);
                for (int k = 0; k < 3; ++k)
                {
                    uint32_t bits;
                    std::memcpy(&bits, &pos.f[k], 4);
                    key = (key ^ bits) * 0x100000001b3ull;
                }
            }
            out.modelKey = (key ^ uint64_t(kind)) * 0x100000001b3ull | 1u;
        }
        // The light in model space (vf5-vf7, x) turned into view space: the program lights with N.L in model space,
        // the same number in view space (the rotation keeps lengths and angles).
        const bool lit = kind != Kind::Prop;   // props: colour = floor(vertex colour * vf11), no light
        const float L[3] = {state.vf[5][0], state.vf[6][0], state.vf[7][0]};
        for (int r = 0; r < 3; ++r)
        {
            out.light[r] = lit ? (s.sr[r][0] * L[0] + s.sr[r][1] * L[1] + s.sr[r][2] * L[2]) / s.scale : 0.0f;
            out.lightColor[r] = lit ? state.vf[8][r] : 0.0f;
            out.ambient[r] = state.vf[11][r];
            out.maxColor[r] = 255.0f;
        }
        return !out.vertices.empty();
    }

    bool decodeCharacterBatch(const uint8_t *vuData, const VU1State &state, Batch &out)
    {
        const uint32_t top = state.top & 0x3FFu;
        const uint32_t count = uint32_t(qw(vuData, top + 3u).i[0]) & 0x7FFFu;
        if (count == 0 || count > 256)
            return false;
        for (uint32_t k = 0; k < 4; ++k)
            std::memcpy(&out.header[2 * k], vuData + ((top + k) & 0x3FFu) * 16u, 16);
        out.vertices.clear();
        out.vertices.reserve(count);
        uint32_t p = top + 4u;
        bool haveCamera = false;
        float lightSum[3] = {}, lightWeight = 0;
        for (uint32_t v = 0; v < count; ++v)
        {
            const Q h = qw(vuData, p++);
            const int bones = h.i[3];
            if (bones < 1 || bones > 3)
                return false;
            Vertex vx{};
            vx.uv[0] = h.f[0];
            vx.uv[1] = h.f[1];
            vx.noKick = (h.i[2] & 0x8000) != 0;
            for (int k = 0; k < bones; ++k)
            {
                const Q n = qw(vuData, p), pos = qw(vuData, p + 1u);
                p += 2u;
                const Bone b = bone(vuData, uint32_t(n.i[3]));
                if (!b.ok)
                    return false;
                if (!haveCamera)
                {
                    out.camera = b.cam;
                    haveCamera = true;
                }
                for (int r = 0; r < 3; ++r)
                {
                    vx.pos[r] += b.sr[r][0] * pos.f[0] + b.sr[r][1] * pos.f[1] + b.sr[r][2] * pos.f[2] + b.t[r] * pos.f[3];
                    vx.normal[r] += b.sr[r][0] * n.f[0] + b.sr[r][1] * n.f[1] + b.sr[r][2] * n.f[2];
                    // the bone-space light direction back to view space (R orthonormal: R * l)
                    lightSum[r] += b.sr[r][0] * b.lightLocal[0] + b.sr[r][1] * b.lightLocal[1] + b.sr[r][2] * b.lightLocal[2];
                }
                lightWeight += 1.0f;
            }
            // Not normalised: the program lights with the weighted sum as it is (its length is part of the shading).
            out.vertices.push_back(vx);
        }
        const float l = std::sqrt(lightSum[0] * lightSum[0] + lightSum[1] * lightSum[1] + lightSum[2] * lightSum[2]);
        for (int k = 0; k < 3; ++k)
        {
            out.light[k] = l > 1e-6f ? lightSum[k] / l : 0.0f;
            out.lightColor[k] = state.vf[12][k];
            out.ambient[k] = state.vf[15][k];
            out.maxColor[k] = state.vf[29][k];
        }
        (void)lightWeight;
        return true;
    }

} // namespace ps2x::native

namespace dw5xl::native_decoders
{
namespace
{
using ps2x::native::Kind;
bool matchCharacter(const uint8_t *code, uint32_t pc, uint64_t generation, Kind &kind)
{
    if (!ps2x::native::isCharacterProgram(code, pc, generation)) return false;
    kind = Kind::Character;
    return true;
}
bool decodeCharacter(const uint8_t *data, const VU1State &state, Kind, ps2x::native::Batch &out)
{
    return ps2x::native::decodeCharacterBatch(data, state, out);
}
} // namespace

void install()
{
    ps2x::native::registerProgramDecoder({&matchCharacter, &decodeCharacter});
    ps2x::native::registerProgramDecoder({&ps2x::native::isWorldProgram, &ps2x::native::decodeWorldBatch});
}
} // namespace dw5xl::native_decoders

namespace
{
void installDecoders(PS2Runtime &) { dw5xl::native_decoders::install(); }
}
PS2_REGISTER_GAME_OVERRIDE("DW5XL native decoders", "SLES_538.60", 0u, 0u, &installDecoders)
PS2_REGISTER_GAME_OVERRIDE("DW5XL native decoders", "SLUS_212.99", 0u, 0u, &installDecoders)
