// Issue 103 step 1 (M1): DW5's VU1 program decoders (moved from the runtime's native_scene.cpp): the character
// program, the weapons program (issue 110 step 3) and the world programs (terrain, buildings, trees and fences) recognised by their code, their inputs read
// into native::Batch for the fork's renderer. Registered with the runtime per disc (install below).
#include "dw5xl_native_decoders.h"
#include "dw5xl_region.h"
#include "dw5xl_stage_ground.h"
#include "dw5xl_stage_objects.h"
#include "runtime/ps2_vu1.h"
#include "game_overrides.h"
#include "ps2_runtime.h"

#if defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64)
#include <emmintrin.h>
#if defined(__FMA__)
#include <immintrin.h>
#endif
#endif
#include <algorithm>
#include <array>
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

    namespace
    {
        // A2 step 2: a key for a world run's model-space data (positions of its first batch's first vertices as sent)
        uint64_t worldModelKey(const uint8_t *vuData, uint32_t top, Kind kind)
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
            return (key ^ uint64_t(kind)) * 0x100000001b3ull | 1u;
        }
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
        out.modelKey = worldModelKey(vuData, top, kind);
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

    // Issue 129: the ground-patch programs. Read from the US disc's microcode (F11 capture of Zhao Yun's first stage,
    // tools/debug/vu_disasm.py; notes/issues/129-ground-patch-decode/work.md).
    // Layout 1 (entry 0x0800, code up to 0x0E18, "grid strips"): at TOP 5 header qwords sent as they are (GIF tag,
    // TEX1, TEX0, MIPTBP1, CLAMP), then top+5: x the strip count, y the grid spacing d. Per strip: its GIF tag (x: the
    // vertex count, masked 0x7FFF), a start point (x, -, z, w), then per vertex two qwords: (s, height, t, -) and the
    // colour (r, g, b, a). Vertex i lies at (x0 + floor(i / 2) * d, height, z0 + (i & 1) * d): the strip zigzags along
    // x over two grid rows. Position: the clip matrix vf1-vf4 (as the terrain); colour = floor(colour * vf11), no light.
    // Layout 2 (entry 0x2400, code up to 0x29B8, "grid strips, two textures"): the same grid drawn twice, blended
    // (cracked earth over dirt): 10 header qwords (the two passes' GIF tag + TEX1/TEX0/MIPTBP1/CLAMP), top+10: x the
    // strip count, y d, z where the second pass's output starts; per strip two GIF tags (one per pass), the start
    // point, then per vertex three qwords: (s, height, t, -), (s2, t2, -, -), the colour. The program sends every
    // strip's first pass, then every strip's second pass (same points, same colours).
    // Layout 3 (entry 0x0800, code up to 0x0B88, "blocks"): 5 header qwords, top+5: x the block count; per block a GIF
    // tag (x: the vertex count n), then n positions (x, y, z; w is the next word of the VIF V3 stream), n colours, n
    // texture coordinates. Layout 4 (entry 0x2400, code up to 0x2878, "blocks, two textures"): 10 header qwords,
    // top+10 as layout 2's, per block a tag, n positions, n colours, then two sets of n texture coordinates; sent as
    // layout 2's (every block's first pass, then the second).
    namespace
    {
        struct GroundPatchProgram { uint32_t entry, end; uint64_t hash; int layout; };
        constexpr GroundPatchProgram kGroundPatch[] = {
            {0x0800, 0x0E18, 0x1bf4bd09c0cf258aull, 1},   // a1063c6d: grid strips, one texture
            {0x2400, 0x29B8, 0x885a475ef0c0d95full, 2},   // e8cc8cd6: grid strips, two textures
            {0x0800, 0x0B88, 0x2b478955037b5cdbull, 3},   // 826d8677: blocks, one texture
            {0x2400, 0x2878, 0xf0052a01a02ed8afull, 4},   // 67151f49: blocks, two textures
        };
        thread_local int t_groundLayout = 0;   // the layout isGroundPatchProgram matched last (decode follows on the same thread)

        // Normals of a triangle strip (model space, y down: the up side has a negative y): the face normals of the
        // triangles a vertex belongs to, summed, so a vertex on a slope leans with it.
        void stripNormals(const std::vector<Vertex> &v, size_t first, size_t count, std::vector<std::array<float, 3>> &n)
        {
            for (size_t i = first + 2; i < first + count; ++i)
            {
                const float *a = v[i - 2].pos, *b = v[i - 1].pos, *c = v[i].pos;
                const float e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
                float f[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
                if (f[1] > 0.0f)
                    for (float &x : f) x = -x;   // a strip's winding alternates: every face up
                for (size_t k = i - 2; k <= i; ++k)
                    for (int j = 0; j < 3; ++j) n[k][size_t(j)] += f[j];
            }
        }
    } // namespace

    static int groundLayoutMatched() { return t_groundLayout; }   // issue 139 (skip info, below)

    bool isGroundPatchProgram(const uint8_t *vuCode, uint32_t pc, uint64_t codeGeneration, Kind &kind)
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
            for (int i = 0; i < int(sizeof(kGroundPatch) / sizeof(kGroundPatch[0])); ++i)
                if (kGroundPatch[i].entry == pc &&
                    fnv(vuCode + kGroundPatch[i].entry, kGroundPatch[i].end - kGroundPatch[i].entry) == kGroundPatch[i].hash)
                {
                    c.match = i;
                    break;
                }
        }
        if (c.match < 0)
            return false;
        kind = Kind::Terrain;
        t_groundLayout = kGroundPatch[c.match].layout;
        return true;
    }

    bool decodeGroundPatchBatch(const uint8_t *vuData, const VU1State &state, Kind kind, Batch &out)
    {
        const int layout = t_groundLayout;
        if (layout < 1 || layout > 4)
            return false;
        const bool twoPasses = layout == 2 || layout == 4, grid = layout <= 2;
        const uint32_t headerQwords = twoPasses ? 10u : 5u;
        float m[4][4]; // the clip matrix: vf1-vf4 are its columns
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r)
                m[r][c] = state.vf[1 + c][r];
        const Split s = splitClip(m);
        if (!s.ok)
            return false;
        out.kind = kind;
        out.camera = s.cam;
        out.groundLayout = uint8_t(layout);
        out.vertices.clear();
        const uint32_t top = state.top & 0x3FFu;
        const Q head = qw(vuData, top + headerQwords);
        const int32_t strips = head.i[0];
        const float d = head.f[1];
        if (strips < 1 || strips > 64 || (grid && !std::isfinite(d)))
            return false;
        std::vector<std::array<float, 3>> modelPos;
        uint32_t p = top + headerQwords + 1u;
        std::vector<size_t> stripStart;
        for (int32_t k = 0; k < strips; ++k)
        {
            const uint32_t n = uint32_t(qw(vuData, p).i[0]) & 0x7FFFu;
            if (n > 1024u || (twoPasses ? 2u : 1u) * (out.vertices.size() + n) > 4096u)
                return false;
            stripStart.push_back(out.vertices.size());
            if (grid)
            {
                // layouts 1, 2: tag(s), start point, then per vertex (s, height, t, -) [, (s2, t2, -, -)], colour
                const uint32_t tags = twoPasses ? 2u : 1u, stride = twoPasses ? 3u : 2u;
                const Q start = qw(vuData, p + tags);
                for (uint32_t i = 0; i < n; ++i)
                {
                    const uint32_t v = p + tags + 1u + stride * i;
                    const Q a = qw(vuData, v), col = qw(vuData, v + stride - 1u);
                    modelPos.push_back({start.f[0] + float(i / 2u) * d, a.f[1], start.f[2] + float(i & 1u) * d});
                    Vertex vx{};
                    for (int c = 0; c < 4; ++c) vx.color[c] = col.f[c];
                    vx.uv[0] = a.f[0];
                    vx.uv[1] = a.f[2];
                    out.vertices.push_back(vx);
                }
                p += tags + 1u + stride * n;
            }
            else
            {
                // layouts 3, 4: a tag, then n positions (x, y, z), n colours, n texture coordinates [, n more]
                for (uint32_t i = 0; i < n; ++i)
                {
                    const Q pos = qw(vuData, p + 1u + i), col = qw(vuData, p + 1u + n + i), uv = qw(vuData, p + 1u + 2u * n + i);
                    modelPos.push_back({pos.f[0], pos.f[1], pos.f[2]});
                    Vertex vx{};
                    for (int c = 0; c < 4; ++c) vx.color[c] = col.f[c];
                    vx.uv[0] = uv.f[0];
                    vx.uv[1] = uv.f[1];
                    out.vertices.push_back(vx);
                }
                p += 1u + (twoPasses ? 4u : 3u) * n;
            }
        }
        for (size_t i = 0; i < out.vertices.size(); ++i)
            for (int r = 0; r < 3; ++r)
                out.vertices[i].pos[r] = s.sr[r][0] * modelPos[i][0] + s.sr[r][1] * modelPos[i][1] + s.sr[r][2] * modelPos[i][2] + s.t[r];
        // normals from the grid, in model space, turned into view space (the rotation of the clip matrix)
        std::vector<Vertex> model(out.vertices.size());
        for (size_t i = 0; i < model.size(); ++i)
            for (int r = 0; r < 3; ++r) model[i].pos[r] = modelPos[i][size_t(r)];
        std::vector<std::array<float, 3>> nrm(model.size(), {0.0f, 0.0f, 0.0f});
        for (size_t k = 0; k < stripStart.size(); ++k)
        {
            const size_t end = k + 1 < stripStart.size() ? stripStart[k + 1] : model.size();
            stripNormals(model, stripStart[k], end - stripStart[k], nrm);
        }
        for (size_t i = 0; i < model.size(); ++i)
        {
            const float len = std::sqrt(nrm[i][0] * nrm[i][0] + nrm[i][1] * nrm[i][1] + nrm[i][2] * nrm[i][2]);
            if (!(len > 0.0f))
                continue;
            for (int r = 0; r < 3; ++r)
                out.vertices[i].normal[r] = (s.sr[r][0] * nrm[i][0] + s.sr[r][1] * nrm[i][1] + s.sr[r][2] * nrm[i][2]) / (len * s.scale);
        }
        if (grid)   // issue 133: the stage from these points; the TEX0 of each pass (header qwords 2 and 7)
        {
            std::vector<dw5xl::stage_ground::Sample> samples(modelPos.size());
            for (size_t i = 0; i < samples.size(); ++i)
            {
                samples[i].x = modelPos[i][0];
                samples[i].height = modelPos[i][1];
                samples[i].z = modelPos[i][2];
                for (int c = 0; c < 3; ++c)
                    samples[i].rgb[c] = uint8_t(std::clamp(out.vertices[i].color[c], 0.0f, 255.0f));
            }
            uint64_t tex0[2] = {};
            for (int k = 0; k < (twoPasses ? 2 : 1); ++k)
            {
                const Q t = qw(vuData, top + 2u + 5u * uint32_t(k));
                tex0[k] = uint32_t(t.i[0]) | uint64_t(uint32_t(t.i[1])) << 32;
            }
            dw5xl::stage_ground::observe(samples.data(), samples.size(), tex0, twoPasses ? 2 : 1);
        }
        if (twoPasses)   // layouts 2, 4: the second pass over the same points (the kick sends every strip's first pass, then the second)
        {
            const size_t first = out.vertices.size();
            for (size_t i = 0; i < first; ++i) out.vertices.push_back(out.vertices[i]);
        }
        for (int r = 0; r < 3; ++r)
        {
            for (int k = 0; k < 3; ++k) out.modelToView[r][k] = s.sr[r][k];
            out.modelToView[r][3] = s.t[r];
        }
        uint64_t key = 0xcbf29ce484222325ull;   // the first vertices' model positions (A2 step 2)
        for (size_t i = 0; i < std::min<size_t>(modelPos.size(), 4u); ++i)
            for (int k = 0; k < 3; ++k)
            {
                uint32_t bits;
                std::memcpy(&bits, &modelPos[i][size_t(k)], 4);
                key = (key ^ bits) * 0x100000001b3ull;
            }
        out.modelKey = (key ^ 0x129ull) * 0x100000001b3ull | 1u;
        for (int r = 0; r < 3; ++r)
        {
            out.light[r] = 0.0f;   // unlit: colour = floor(vertex colour * vf11)
            out.lightColor[r] = 0.0f;
            out.ambient[r] = state.vf[11][r];
            out.maxColor[r] = 255.0f;
        }
        return !out.vertices.empty();
    }

    // Issue 110 step 3: the weapons program. Its entry 0x0050 branches to 0x0E10 (the routine ends at 0x1078), in the
    // character program's microcode image. Read from the program (scratch disassembly of the owner's F11 capture,
    // 195 runs): one bone for the whole run, at the base in the z word of data qword 15 (ILWR.z); its clip matrix
    // (base + 296..299) and light rows (base + 16..18) as the character program keeps them. At TOP: 4 header qwords
    // sent as they are (GIF tag, A+D), the vertex count in top+3.x (masked with vi8); then the count's texture
    // coordinates (s, t), one qword each; then per vertex a normal (w: the flag word, 0x8000 = no kick) and a position
    // (with w, the matrix's fourth column times it). Colour = min(vf12 * max(N.L0, 0) + vf13 * .. + vf14 * .. + vf15,
    // vf29), alpha vf19.w, ST's q vf2.z, culled vertices sent with ADC, one XGKICK per run; output at TOP + 139, so a
    // run carries at most 45 vertices.
    namespace
    {
        constexpr uint32_t kWeaponEntry = 0x0050, kWeaponStart = 0x0E10, kWeaponEnd = 0x1078;
        constexpr uint64_t kWeaponHash = 0xca3df6c86161be71ull;   // FNV of 0x0050..0x0058 then 0x0E10..0x1078
    }

    bool isWeaponProgram(const uint8_t *vuCode, uint32_t pc, uint64_t codeGeneration)
    {
        if (pc != kWeaponEntry || !vuCode)
            return false;
        thread_local uint64_t s_generation = ~0ull;
        thread_local const uint8_t *s_code = nullptr;
        thread_local bool s_match = false;
        if (codeGeneration != s_generation || vuCode != s_code)
        {
            s_generation = codeGeneration;
            s_code = vuCode;
            uint64_t h = 1469598103934665603ull;
            for (uint32_t a = kWeaponEntry; a < kWeaponEntry + 8u; ++a) h = (h ^ vuCode[a]) * 1099511628211ull;
            for (uint32_t a = kWeaponStart; a < kWeaponEnd; ++a) h = (h ^ vuCode[a]) * 1099511628211ull;
            s_match = h == kWeaponHash;
        }
        return s_match;
    }

    bool decodeWeaponBatch(const uint8_t *vuData, const VU1State &state, Batch &out)
    {
        const uint32_t top = state.top & 0x3FFu;
        const uint32_t count = uint32_t(qw(vuData, top + 3u).i[0]) & uint32_t(state.vi[8]) & 0xFFFFu;
        if (count == 0 || count > 45)
            return false;
        const uint32_t base = uint32_t(qw(vuData, 15u).i[2]) & 0xFFFFu;
        if (base + 299u > 0x3FFu)
            return false;
        float m[4][4]; // m[row][column]
        for (int c = 0; c < 4; ++c)
        {
            const Q col = qw(vuData, base + 296u + uint32_t(c));
            for (int r = 0; r < 4; ++r)
                m[r][c] = col.f[r];
        }
        const Split s = splitClip(m);
        if (!s.ok)
            return false;
        out.camera = s.cam;
        for (uint32_t k = 0; k < 4; ++k)
            std::memcpy(&out.header[2 * k], vuData + ((top + k) & 0x3FFu) * 16u, 16);
        out.vertices.clear();
        out.vertices.reserve(count);
        const uint32_t uvs = top + 4u, pairs = uvs + count;
        for (uint32_t v = 0; v < count; ++v)
        {
            const Q uv = qw(vuData, uvs + v), n = qw(vuData, pairs + 2u * v), pos = qw(vuData, pairs + 2u * v + 1u);
            Vertex vx{};
            vx.uv[0] = uv.f[0];
            vx.uv[1] = uv.f[1];
            vx.noKick = (n.i[3] & 0x8000) != 0;
            for (int r = 0; r < 3; ++r)
            {
                vx.pos[r] = s.sr[r][0] * pos.f[0] + s.sr[r][1] * pos.f[1] + s.sr[r][2] * pos.f[2] + s.t[r] * pos.f[3];
                vx.normal[r] = (s.sr[r][0] * n.f[0] + s.sr[r][1] * n.f[1] + s.sr[r][2] * n.f[2]) / s.scale;
            }
            out.vertices.push_back(vx);
        }
        // the first light's direction (the x column of the light rows: N.L0 = row0.x * n.x + row1.x * n.y + row2.x * n.z)
        // from bone space to view space, as for the characters
        float l[3];
        for (int r = 0; r < 3; ++r)
            l[r] = (s.sr[r][0] * qw(vuData, base + 16u).f[0] + s.sr[r][1] * qw(vuData, base + 17u).f[0] +
                    s.sr[r][2] * qw(vuData, base + 18u).f[0]) / s.scale;
        const float len = std::sqrt(l[0] * l[0] + l[1] * l[1] + l[2] * l[2]);
        for (int k = 0; k < 3; ++k)
        {
            out.light[k] = len > 1e-6f ? l[k] / len : 0.0f;
            out.lightColor[k] = state.vf[12][k];
            out.ambient[k] = state.vf[15][k];
            out.maxColor[k] = state.vf[29][k];
        }
        return true;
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

    namespace
    {
        // VU CLIP flags of (x, y, z) against +-|w| (the VU compares magnitudes as integers; a w with exponent 0
        // counts as the largest denormal)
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
        // VU FTOI: truncation, saturated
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
    } // namespace

    bool characterSentValues(const uint8_t *vuData, const VU1State &state, CharacterSent &out)
    {
        const uint32_t top = state.top & 0x3FFu;
        const uint32_t count = uint32_t(qw(vuData, top + 3u).i[0]) & 0x7FFFu;
        if (count == 0 || count > 256)
            return false;
        out.vertices.clear();
        out.vertices.reserve(count);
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
                // clip position: the bone's matrix (columns at base + 296) times the position, summed over bones
                for (int col = 0; col < 4; ++col)
                {
                    const Q m = qw(vuData, base + 296u + uint32_t(col));
                    for (int r = 0; r < 4; ++r)
                        c[r] += m.f[r] * pos.f[col];
                }
                // light: the bone's three light rows (base + 16..18) times the normal, summed over bones
                for (int col = 0; col < 3; ++col)
                {
                    const Q l = qw(vuData, base + 16u + uint32_t(col));
                    for (int r = 0; r < 3; ++r)
                        nl[r] += l.f[r] * n.f[col];
                }
            }
            CharacterSent::Vertex sv{};
            for (int ch = 0; ch < 3; ++ch)
            {
                float col = state.vf[12][ch] * std::max(nl[0], 0.0f) + state.vf[13][ch] * std::max(nl[1], 0.0f) +
                            state.vf[14][ch] * std::max(nl[2], 0.0f) + state.vf[15][ch];
                col = std::min(col, state.vf[29][ch]);
                sv.rgb[ch] = uint32_t(ftoi(col, 1.0f));
            }
            const float w = c[3];
            const float g[3] = {c[0] - k1 * w, c[1] - k1 * w, k1};
            clipw = ((clipw << 6) | clipFlags(g, k2 * w)) & 0xFFFFFFu;
            const bool culled = !(w - nearW > 0.0f) || (clipw & 0x3CFu) != 0u;
            const float inv = 1.0f / w;
            std::memcpy(&sv.st[0], &h.f[0], 4);
            std::memcpy(&sv.st[1], &h.f[1], 4);
            sv.xyz[0] = uint32_t(ftoi(c[0] * inv, 16.0f));
            sv.xyz[1] = uint32_t(ftoi(c[1] * inv, 16.0f));
            sv.xyz[2] = uint32_t(ftoi(c[2] * inv, 16.0f));
            sv.flags = uint16_t(((culled ? vi15 : uint32_t(h.i[2])) + vi10) & 0xFFFFu);
            sv.culled = culled;
            out.vertices.push_back(sv);
        }
        std::memcpy(&out.q, &q, 4);
        out.alpha = alpha;
        out.clip = clipw;
        return true;
    }

    // Issue 135 step 8b. The arithmetic is decodeCharacterBatch's and characterSentValues', operation for operation
    // in the same order per value; what changes is where the values come from (a bone's split matrix, light direction
    // and matrix columns are kept for the run) and that x, y, z (and w) of a sum are worked out side by side (SSE2:
    // separate multiplies and adds, never fused). Without SSE2 the two functions are called one after the other.
#if defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64)
    namespace
    {
        // a * b + c as the compiler makes it in the two scalar functions: where the build has fused multiply-add
        // (the compiler contracts "x * y + z" inside an expression), fused here too, in the same places; else
        // multiply, then add. mesh_direct_test's onePassChecks holds the two to the same bytes in every build.
        inline __m128 madd(__m128 a, __m128 b, __m128 c)
        {
#if defined(__FMA__)
            return _mm_fmadd_ps(a, b, c);
#else
            return _mm_add_ps(_mm_mul_ps(a, b), c);
#endif
        }
        // ftoi() of four floats times a power of two (exact in float, as in double): truncated, saturated
        inline __m128i ftoi4(__m128 v)
        {
            const __m128i i = _mm_cvttps_epi32(v);   // out of range (and NaN): 0x80000000
            const __m128i over = _mm_castps_si128(_mm_cmpge_ps(v, _mm_set1_ps(2147483648.0f)));
            return _mm_or_si128(_mm_andnot_si128(over, i), _mm_and_si128(over, _mm_set1_epi32(0x7FFFFFFF)));
        }
    }
    bool characterOnePass(const uint8_t *vuData, const VU1State &state, Batch &out, uint32_t &clipOut)
    {
        const uint32_t top = state.top & 0x3FFu;
        const uint32_t count = uint32_t(qw(vuData, top + 3u).i[0]) & 0x7FFFu;
        if (count == 0 || count > 256)
            return false;
        for (uint32_t k = 0; k < 4; ++k)
            std::memcpy(&out.header[2 * k], vuData + ((top + k) & 0x3FFu) * 16u, 16);
        out.vertices.resize(count);
        out.sent.resize(count);
        struct Kept
        {
            __m128 sr[3];       // the split matrix's columns (x, y, z rows in lanes 0-2)
            __m128 t;           // its translation
            __m128 lightView;   // R * the bone-space light direction
            __m128 m[4];        // the clip matrix's columns
            __m128 l[3];        // the light rows
            Camera cam;
            uint32_t base;
        };
        constexpr int kKept = 8;
        Kept kept[kKept];
        int keptCount = 0;
        Kept spare;
        const auto load = [&](uint32_t address) { return _mm_loadu_ps(reinterpret_cast<const float *>(vuData + (address & 0x3FFu) * 16u)); };
        const auto find = [&](uint32_t base) -> const Kept * {
            for (int i = 0; i < keptCount; ++i)
                if (kept[i].base == base) return &kept[i];
            const Bone b = bone(vuData, base);
            if (!b.ok) return nullptr;
            Kept &k = keptCount < kKept ? kept[keptCount++] : spare;
            k.base = base;
            k.cam = b.cam;
            float lv[4] = {};
            for (int r = 0; r < 3; ++r)
                lv[r] = b.sr[r][0] * b.lightLocal[0] + b.sr[r][1] * b.lightLocal[1] + b.sr[r][2] * b.lightLocal[2];
            k.lightView = _mm_loadu_ps(lv);
            for (int col = 0; col < 3; ++col) k.sr[col] = _mm_setr_ps(b.sr[0][col], b.sr[1][col], b.sr[2][col], 0.0f);
            k.t = _mm_setr_ps(b.t[0], b.t[1], b.t[2], 0.0f);
            for (int col = 0; col < 4; ++col) k.m[col] = load(base + 296u + uint32_t(col));
            for (int col = 0; col < 3; ++col) k.l[col] = load(base + 16u + uint32_t(col));
            return &k;
        };
        const float q = state.vf[2][2], nearW = state.vf[2][3];
        const float k1 = state.vf[25][2], k2 = state.vf[25][3];
        uint32_t alpha;
        std::memcpy(&alpha, &state.vf[19][3], 4);
        const uint32_t vi10 = uint32_t(state.vi[10]), vi15 = uint32_t(state.vi[15]);
        const __m128 v12 = _mm_loadu_ps(state.vf[12]), v13 = _mm_loadu_ps(state.vf[13]), v14 = _mm_loadu_ps(state.vf[14]);
        const __m128 v15 = _mm_loadu_ps(state.vf[15]), v29 = _mm_loadu_ps(state.vf[29]);
        const __m128 zero = _mm_setzero_ps(), sixteen = _mm_set1_ps(16.0f);
        uint32_t clipw = 0;
        uint32_t p = top + 4u;
        bool haveCamera = false;
        __m128 lightSum = zero;
        for (uint32_t v = 0; v < count; ++v)
        {
            const Q h = qw(vuData, p++);
            const int bones = h.i[3];
            if (bones < 1 || bones > 3)
                return false;
            __m128 pos = zero, normal = zero, c = zero, nlv = zero;
            for (int k = 0; k < bones; ++k)
            {
                const __m128 N = load(p), P = load(p + 1u);
                uint32_t base;
                std::memcpy(&base, vuData + (p & 0x3FFu) * 16u + 12u, 4);
                p += 2u;
                const Kept *kb = find(base);
                if (!kb)
                    return false;
                if (!haveCamera)
                {
                    out.camera = kb->cam;
                    haveCamera = true;
                }
                const __m128 p0 = _mm_shuffle_ps(P, P, 0x00), p1 = _mm_shuffle_ps(P, P, 0x55), p2 = _mm_shuffle_ps(P, P, 0xAA),
                             p3 = _mm_shuffle_ps(P, P, 0xFF);
                const __m128 n0 = _mm_shuffle_ps(N, N, 0x00), n1 = _mm_shuffle_ps(N, N, 0x55), n2 = _mm_shuffle_ps(N, N, 0xAA);
                // pos += sr0 * x + sr1 * y + sr2 * z + t * w;  normal += sr0 * nx + sr1 * ny + sr2 * nz
                pos = _mm_add_ps(pos, madd(kb->t, p3, madd(kb->sr[2], p2, madd(kb->sr[0], p0, _mm_mul_ps(kb->sr[1], p1)))));
                normal = _mm_add_ps(normal, madd(kb->sr[2], n2, madd(kb->sr[0], n0, _mm_mul_ps(kb->sr[1], n1))));
                lightSum = _mm_add_ps(lightSum, kb->lightView);
                // the clip position and the three lights' N.L, a column at a time
                c = madd(kb->m[0], p0, c);
                c = madd(kb->m[1], p1, c);
                c = madd(kb->m[2], p2, c);
                c = madd(kb->m[3], p3, c);
                nlv = madd(kb->l[0], n0, nlv);
                nlv = madd(kb->l[1], n1, nlv);
                nlv = madd(kb->l[2], n2, nlv);
            }
            Vertex vx{};
            vx.uv[0] = h.f[0];
            vx.uv[1] = h.f[1];
            vx.noKick = (h.i[2] & 0x8000) != 0;
            alignas(16) float tmp[4];
            _mm_store_ps(tmp, pos);
            vx.pos[0] = tmp[0]; vx.pos[1] = tmp[1]; vx.pos[2] = tmp[2];
            _mm_store_ps(tmp, normal);
            vx.normal[0] = tmp[0]; vx.normal[1] = tmp[1]; vx.normal[2] = tmp[2];
            out.vertices[v] = vx;
            Batch::Sent &sv = out.sent[v];
            // colour = min(vf12 * max(nl0, 0) + vf13 * max(nl1, 0) + vf14 * max(nl2, 0) + vf15, vf29), truncated
            const __m128 lit = _mm_max_ps(zero, nlv);   // (std::max(nl, 0): a NaN stays)
            __m128 col = _mm_add_ps(madd(v14, _mm_shuffle_ps(lit, lit, 0xAA),
                                         madd(v12, _mm_shuffle_ps(lit, lit, 0x00), _mm_mul_ps(v13, _mm_shuffle_ps(lit, lit, 0x55)))), v15);
            col = _mm_min_ps(v29, col);                 // (std::min(col, vf29))
            alignas(16) uint32_t words[4];
            _mm_store_si128(reinterpret_cast<__m128i *>(words), ftoi4(col));
            sv.rgb[0] = words[0]; sv.rgb[1] = words[1]; sv.rgb[2] = words[2];
            alignas(16) float cc[4];
            _mm_store_ps(cc, c);
            const float w = cc[3];
            const float g[3] = {cc[0] - k1 * w, cc[1] - k1 * w, k1};
            clipw = ((clipw << 6) | clipFlags(g, k2 * w)) & 0xFFFFFFu;
            const bool culled = !(w - nearW > 0.0f) || (clipw & 0x3CFu) != 0u;
            const float inv = 1.0f / w;
            std::memcpy(&sv.st[0], &h.f[0], 4);
            std::memcpy(&sv.st[1], &h.f[1], 4);
            _mm_store_si128(reinterpret_cast<__m128i *>(words), ftoi4(_mm_mul_ps(_mm_mul_ps(c, _mm_set1_ps(inv)), sixteen)));
            sv.xyz[0] = words[0]; sv.xyz[1] = words[1]; sv.xyz[2] = words[2];
            sv.flags = uint16_t(((culled ? vi15 : uint32_t(h.i[2])) + vi10) & 0xFFFFu);
        }
        alignas(16) float ls[4];
        _mm_store_ps(ls, lightSum);
        const float l = std::sqrt(ls[0] * ls[0] + ls[1] * ls[1] + ls[2] * ls[2]);
        for (int k = 0; k < 3; ++k)
        {
            out.light[k] = l > 1e-6f ? ls[k] / l : 0.0f;
            out.lightColor[k] = state.vf[12][k];
            out.ambient[k] = state.vf[15][k];
            out.maxColor[k] = state.vf[29][k];
        }
        std::memcpy(&out.sentQ, &q, 4);
        out.sentAlpha = alpha;
        clipOut = clipw;
        return true;
    }
#else
    bool characterOnePass(const uint8_t *vuData, const VU1State &state, Batch &out, uint32_t &clipOut)
    {
        thread_local CharacterSent sent;
        if (!decodeCharacterBatch(vuData, state, out) || !characterSentValues(vuData, state, sent) ||
            sent.vertices.size() != out.vertices.size())
            return false;
        out.sent.resize(sent.vertices.size());
        for (size_t i = 0; i < sent.vertices.size(); ++i)
        {
            const CharacterSent::Vertex &v = sent.vertices[i];
            Batch::Sent &s = out.sent[i];
            s.st[0] = v.st[0]; s.st[1] = v.st[1];
            s.rgb[0] = v.rgb[0]; s.rgb[1] = v.rgb[1]; s.rgb[2] = v.rgb[2];
            s.xyz[0] = v.xyz[0]; s.xyz[1] = v.xyz[1]; s.xyz[2] = v.xyz[2];
            s.flags = v.flags;
        }
        out.sentQ = sent.q;
        out.sentAlpha = sent.alpha;
        clipOut = sent.clip;
        return true;
    }
#endif

    bool buildCharacterPacket(const uint8_t *vuData, const VU1State &state, std::vector<uint8_t> &packet, uint32_t &clip)
    {
        thread_local CharacterSent sent;
        if (!characterSentValues(vuData, state, sent))
            return false;
        const uint32_t top = state.top & 0x3FFu;
        packet.clear();
        packet.reserve((4u + 3u * sent.vertices.size()) * 16u);
        for (uint32_t k = 0; k < 4; ++k)
            put(packet, vuData + ((top + k) & 0x3FFu) * 16u);
        for (const CharacterSent::Vertex &v : sent.vertices)
        {
            const uint32_t st[4] = {v.st[0], v.st[1], sent.q, 0u};
            const uint32_t rgba[4] = {v.rgb[0], v.rgb[1], v.rgb[2], sent.alpha};
            const uint32_t xyz[4] = {v.xyz[0], v.xyz[1], v.xyz[2], v.flags};
            put(packet, st);
            put(packet, rgba);
            put(packet, xyz);
        }
        clip = sent.clip;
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
bool buildCharacter(const uint8_t *data, const VU1State &state, Kind, const ps2x::native::Batch &batch,
                    std::vector<uint8_t> &packet, uint32_t &clip)
{
    return ps2x::native::buildCharacterPacket(data, state, packet, clip) &&
           packet.size() == (4u + 3u * batch.vertices.size()) * 16u;
}
// Issue 135 step 1: the packet's values for a decoded character run (no packet is made, the program is not run)
bool directCharacter(const uint8_t *data, const VU1State &state, Kind, ps2x::native::Batch &batch, uint32_t &clip)
{
    thread_local ps2x::native::CharacterSent sent;
    if (!ps2x::native::characterSentValues(data, state, sent) || sent.vertices.size() != batch.vertices.size())
        return false;
    batch.sent.resize(sent.vertices.size());
    for (size_t i = 0; i < sent.vertices.size(); ++i)
    {
        const ps2x::native::CharacterSent::Vertex &v = sent.vertices[i];
        ps2x::native::Batch::Sent &s = batch.sent[i];
        s.st[0] = v.st[0]; s.st[1] = v.st[1];
        s.rgb[0] = v.rgb[0]; s.rgb[1] = v.rgb[1]; s.rgb[2] = v.rgb[2];
        s.xyz[0] = v.xyz[0]; s.xyz[1] = v.xyz[1]; s.xyz[2] = v.xyz[2];
        s.flags = v.flags;
    }
    batch.sentQ = sent.q;
    batch.sentAlpha = sent.alpha;
    clip = sent.clip;
    return true;
}
// Issue 135 step 8b: both in one walk
bool decodeDirectCharacter(const uint8_t *data, const VU1State &state, Kind, ps2x::native::Batch &batch, uint32_t &clip)
{
    return ps2x::native::characterOnePass(data, state, batch, clip);
}
bool matchWeapon(const uint8_t *code, uint32_t pc, uint64_t generation, Kind &kind)
{
    if (!ps2x::native::isWeaponProgram(code, pc, generation)) return false;
    kind = Kind::Weapon;
    return true;
}
bool decodeWeapon(const uint8_t *data, const VU1State &state, Kind, ps2x::native::Batch &out)
{
    return ps2x::native::decodeWeaponBatch(data, state, out);
}
} // namespace

// Issue 139: what skipping a run needs (ProgramDecoder::skipInfo). Objects (props, buildings): the model key and the
// camera's Z mapping, as decodeWorldBatch gives them; their packets carry no A+D writes (issue 135 shapes). Ground
// patches: the layout, the Z mapping and the header's A+D writes (TEX1, TEX0, MIPTBP1, CLAMP, per pass), which the
// skipped run still sends.
namespace
{
    bool cameraZa(const VU1State &state, float &za)
    {
        float m[4][4];
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r)
                m[r][c] = state.vf[1 + c][r];
        const ps2x::native::Split s = ps2x::native::splitClip(m);
        za = s.cam.za;
        return s.ok;
    }
    bool worldSkipInfo(const uint8_t *vuData, const VU1State &state, ps2x::native::Kind kind, ps2x::native::SkipInfo &out)
    {
        if (kind != ps2x::native::Kind::Prop && kind != ps2x::native::Kind::Building) return false;
        if (!cameraZa(state, out.za)) return false;
        out.modelKey = ps2x::native::worldModelKey(vuData, state.top & 0x3FFu, kind);
        out.groundLayout = 0;
        out.adCount = 0;
        return true;
    }
    bool groundSkipInfo(const uint8_t *vuData, const VU1State &state, ps2x::native::Kind, ps2x::native::SkipInfo &out)
    {
        const int layout = ps2x::native::groundLayoutMatched();
        if (layout < 1 || layout > 4 || !cameraZa(state, out.za)) return false;
        const uint32_t top = state.top & 0x3FFu, header = layout == 2 || layout == 4 ? 10u : 5u;
        out.groundLayout = uint8_t(layout);
        out.modelKey = 0;
        out.adCount = 0;
        // the header: GIF tags of A+D writes (PACKED, one register, A+D), each followed by its writes
        for (uint32_t q = 0; q < header;)
        {
            uint64_t lo, hi;
            std::memcpy(&lo, vuData + ((top + q) & 0x3FFu) * 16u, 8);
            std::memcpy(&hi, vuData + ((top + q) & 0x3FFu) * 16u + 8u, 8);
            const uint32_t nloop = uint32_t(lo & 0x7FFFu), nreg = uint32_t(lo >> 60);
            if (((lo >> 58) & 3u) != 0u || nreg != 1u || (hi & 0xFu) != 0xEu || q + 1u + nloop > header ||
                out.adCount + nloop > 16u)
                return false;
            for (uint32_t k = 0; k < nloop; ++k)
            {
                const uint8_t *w = vuData + ((top + q + 1u + k) & 0x3FFu) * 16u;
                std::memcpy(&out.ad[out.adCount][0], w, 8);
                std::memcpy(&out.ad[out.adCount][1], w + 8, 8);
                ++out.adCount;
            }
            q += 1u + nloop;
        }
        return out.adCount > 0;
    }
}

void install()
{
    ps2x::native::registerProgramDecoder({&matchCharacter, &decodeCharacter, &buildCharacter, &directCharacter, &decodeDirectCharacter});
    ps2x::native::registerProgramDecoder({&ps2x::native::isWorldProgram, &ps2x::native::decodeWorldBatch, nullptr, nullptr, nullptr,
                                          &worldSkipInfo});   // issue 139: skipInfo
    ps2x::native::registerProgramDecoder({&matchWeapon, &decodeWeapon});
    ps2x::native::registerProgramDecoder({&ps2x::native::isGroundPatchProgram, &ps2x::native::decodeGroundPatchBatch, nullptr,
                                          nullptr, nullptr, &groundSkipInfo});   // issue 129; issue 139: skipInfo
}
} // namespace dw5xl::native_decoders

namespace
{
void installDecoders(PS2Runtime &runtime)
{
    dw5xl::native_decoders::install();
    // issue 133: the stage files' ground grids, read on a thread; US only (the image table's address is the US one)
    if (dw5xl::region::isUs())
    {
        dw5xl::stage_ground::startLoading(PS2Runtime::getIoPaths().elfDirectory.string(), runtime.memory().getRDRAM(),
                                          PS2_RAM_SIZE);
        // issue 136 M2: the stage's objects, read when the ground has named the stage
        dw5xl::stage_objects::startLoading(PS2Runtime::getIoPaths().elfDirectory.string(), runtime.memory().getRDRAM(),
                                           PS2_RAM_SIZE);
    }
}
}
PS2_REGISTER_GAME_OVERRIDE("DW5XL native decoders", "SLES_538.60", 0u, 0u, &installDecoders)
PS2_REGISTER_GAME_OVERRIDE("DW5XL native decoders", "SLUS_212.99", 0u, 0u, &installDecoders)
