// Issue 133 M1: dw5xl_stage_ground on synthetic stage files (no game data): parsing (points, alphas, texture and UV
// tables), the game's run start (same values as tools/tests/test_stage_ground.py), finding the stage from patch
// points, the image table read from (synthetic) game memory, and the chunk mesh: grid heights, the game's
// diagonal, texture groups, and skirts that close every gap between chunks drawn at different levels.
#include "dw5xl_stage_ground.h"
#include "runtime/gs/gs_backend.h"
#include "runtime/native/native_scene.h"
#include "runtime/native/native_stage_ground.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace dw5xl::stage_ground;

namespace
{
    int g_fails = 0;
    void check(bool ok, const char *what)
    {
        if (!ok)
        {
            ++g_fails;
            std::printf("FAIL: %s\n", what);
        }
    }
    bool near(float a, float b) { return std::fabs(a - b) < 1e-5f; }

    template <class T> void put(std::vector<uint8_t> &d, T v)
    {
        const size_t o = d.size();
        d.resize(o + sizeof(T));
        std::memcpy(d.data() + o, &v, sizeof(T));
    }

    struct Tex { int32_t i[8]; float f[2]; };
    const Tex kTextures[] = {{{4, 9, 0, 0, 2, 2, 0, 0}, {0.5f, -0.5f}}, {{7, 11, 1, 0, 2, 1, 4, 0}, {1.0f, -1.0f}}};
    const float kUvs[2][8] = {{0, 0, 0, -0.5f, 0.5f, 0, 0.5f, -0.5f}, {0, 0, 0, -1, 1, 0, 1, -1}};

    float heightAt(uint32_t ix, uint32_t iz, float salt) { return -100.0f * float(ix) - 10.0f * float(iz) + salt * float((ix * 7 + iz * 3) % 5); }

    // a stage file: cx x cz cells; the point (ix, iz): textures 1 (+ 0 as layer 2 on odd ix), UV entries by ix & 1
    std::vector<uint8_t> stageFile(uint32_t cx, uint32_t cz, float salt)
    {
        std::vector<uint8_t> d;
        put<uint32_t>(d, 64);
        const size_t points = size_t(cx + 1) * (cz + 1);
        const uint32_t end = uint32_t(0x5C + points * 24 + 2 * 0x28 + 2 * 0x20);
        put<uint32_t>(d, end);
        put<uint32_t>(d, end + 16);
        d.resize(0x40, 0);
        put<uint32_t>(d, cx);
        put<uint32_t>(d, cz);
        put<uint32_t>(d, 0);
        put<uint32_t>(d, 0);
        put<uint16_t>(d, 2);   // textures
        put<uint16_t>(d, 2);   // UV entries
        put<uint32_t>(d, 0);
        put<uint32_t>(d, 0);   // pads to 0x5C
        for (uint32_t iz = 0; iz <= cz; ++iz)
            for (uint32_t ix = 0; ix <= cx; ++ix)
            {
                put<float>(d, heightAt(ix, iz, salt));
                put<uint32_t>(d, (ix & 1) ? 0x80000001u : 1u);
                put<uint32_t>(d, 0x10000u | (ix & 1));
                put<uint32_t>(d, 225);
                for (uint8_t b : {uint8_t(ix), uint8_t(iz), uint8_t(7), uint8_t(0x81)}) put<uint8_t>(d, b);
                for (uint8_t b : {uint8_t(128), uint8_t(0), uint8_t(ix * 10), uint8_t(iz * 10)}) put<uint8_t>(d, b);
            }
        for (const Tex &t : kTextures)
        {
            for (int32_t v : t.i) put<int32_t>(d, v);
            for (float v : t.f) put<float>(d, v);
        }
        for (const auto &u : kUvs)
            for (float v : u) put<float>(d, v);
        d.resize(end + 32, 0);
        return d;
    }

    Stage parse(uint32_t cx, uint32_t cz, float salt, int entry)
    {
        const auto f = stageFile(cx, cz, salt);
        Stage s;
        check(parseStage(f.data(), f.size(), s), "parseStage");
        s.entry = entry;
        return s;
    }

    void parsing()
    {
        const Stage s = parse(3, 2, 0.0f, 1);
        check(s.cellsX == 3 && s.cellsZ == 2 && s.points.size() == 12, "grid size");
        const Point &p = s.at(2, 1);
        check(p.height == -210.0f && p.textures == 1u && p.uvEntries == 0x10000u && p.word12 == 225u, "point fields");
        check(p.rgb[0] == 2 && p.rgb[1] == 1 && p.rgb[2] == 7, "point colour");
        check(p.alpha[0] == 128 && p.alpha[2] == 20 && p.alpha[3] == 10, "point alphas");
        check(s.textures.size() == 2 && s.textures[1].image == 7 && s.textures[1].flags == 11 && s.textures[1].kx == 4 &&
                  s.textures[0].stepU == 0.5f && s.textures[1].stepV == -1.0f, "texture table");
        check(s.uvs.size() == 2 && s.uvs[1][3][0] == 1.0f && s.uvs[1][3][1] == -1.0f && s.uvs[0][1][1] == -0.5f, "UV table");
        Layer l[2];
        check(cellLayers(s, 1, 0, l) == 2 && l[0].texture == 1 && l[1].texture == 0, "two layers");
        check(cellLayers(s, 2, 0, l) == 1 && l[0].texture == 1, "one layer");
        std::vector<uint8_t> bad = stageFile(3, 2, 0.0f);
        bad[0] = 63;
        Stage t;
        check(!parseStage(bad.data(), bad.size(), t), "not a stage file");
    }

    // Issue 144: a 5 x 5 stage whose cell (2, 2) is a block (one corner 300 above the grid's point, its own colour
    // and texture coordinates, texture 0) and whose cell (4, 4) is drawn by nothing.
    void blocks()
    {
        auto f = stageFile(5, 5, 0.0f);
        const uint32_t s0 = uint32_t(f.size());
        auto word12 = [&](uint32_t ix, uint32_t iz) { return f.data() + 0x5C + (size_t(iz) * 6 + ix) * 24 + 12; };
        const uint32_t clear = 224u;
        std::memcpy(word12(2, 2), &clear, 4);
        std::memcpy(word12(4, 4), &clear, 4);
        put<uint32_t>(f, 0);   // the table: (5 / 5) * (5 / 5) entries
        for (uint32_t v : {0u, 0u, 0xFFFFFFFFu, 0xFFFFFFFFu}) put<uint32_t>(f, v);
        for (float v : {1000.0f, -400.0f, 1000.0f, 1.0f, 1500.0f, 0.0f, 1500.0f, 1.0f}) put<float>(f, v);
        const size_t textureAt = f.size() + 4u;
        for (uint32_t v : {0xFFFFFFFFu, 0u, 1u, 0u}) put<uint32_t>(f, v);   // last group, texture 0, one start
        put<uint32_t>(f, 0x6C028005u);   // UNPACK V4-32, 2 qwords at 5: the count, the block's tag
        for (uint32_t v : {1u, 0u, 0u, 0u, 4u, 0x303E4000u, 0x412u, 0u}) put<uint32_t>(f, v);
        put<uint32_t>(f, 0x68088007u);   // UNPACK V3-32, 8 at 7: 4 positions, 4 colours
        const float h[4] = {heightAt(2, 2, 0), heightAt(2, 3, 0), heightAt(3, 2, 0) - 300.0f, heightAt(3, 3, 0)};
        const float xz[4][2] = {{1000, 1000}, {1000, 1500}, {1500, 1000}, {1500, 1500}};
        for (int c = 0; c < 4; ++c) { put<float>(f, xz[c][0]); put<float>(f, h[c]); put<float>(f, xz[c][1]); }
        for (int c = 0; c < 4; ++c) for (float v : {200.0f, 100.0f + float(c), 50.0f}) put<float>(f, v);
        put<uint32_t>(f, 0x6404800Fu);   // UNPACK V2-32, 4 at 15
        for (int c = 0; c < 4; ++c) { put<float>(f, 0.25f * float(c)); put<float>(f, 2.0f); }
        put<uint32_t>(f, 0x14000100u);   // MSCAL
        while (f.size() % 16) put<uint8_t>(f, 0);
        for (uint32_t v : {0x30u, 0u, 0u, 0xFFFFFFFFu}) put<uint32_t>(f, v);   // what follows the nodes
        const uint32_t s1 = uint32_t(f.size());
        std::memcpy(f.data() + 4, &s0, 4);
        std::memcpy(f.data() + 8, &s1, 4);
        f.resize(f.size() + 64, 0);
        Stage s;
        check(parseStage(f.data(), f.size(), s), "blocks: parseStage");
        check(s.blocks.size() == 1 && s.blocks[0].ix == 2 && s.blocks[0].iz == 2 && s.blocks[0].cellQuad &&
              s.blocks[0].layers == 1 && s.blocks[0].textures[0] == 0u, "blocks: one block on cell (2, 2)");
        check(!s.blocks.empty() && s.blocks[0].points.size() == 4 && s.blocks[0].points[2].pos[1] == h[2] &&
              s.blocks[0].points[1].rgba[1] == 101 && s.blocks[0].points[3].uv[0][0] == 0.75f, "blocks: points, colours, UVs");
        check(!s.gridCell(2, 2) && !s.gridCell(4, 4) && s.gridCell(1, 1), "blocks: the grid's flag");
        Mesh m;
        buildMesh(s, m);
        check(m.chunks.size() == 1, "blocks: one chunk");
        for (int level = 0; level < 3 && !m.chunks.empty(); ++level)
        {
            const ChunkLevel &L = m.chunks[0].levels[size_t(level)];
            uint32_t own = 0, ownIdx = 0, at44 = 0, raised = 0, normals = 0;
            for (const MeshGroup &g : L.groups)
            {
                if (g.edge >= 0) continue;
                for (uint32_t k = g.firstIndex; k < g.firstIndex + g.indexCount; ++k)
                {
                    const MeshVertex &v = m.vertices[m.indices[k]];
                    if (v.flags & 1u) { ++ownIdx; if (g.textures[0] != 0u) ++at44; }
                    if (v.pos[0] > 2000.0f && v.pos[2] > 2000.0f) ++at44;
                }
            }
            for (uint32_t i = L.firstVertex; i < L.firstVertex + L.vertexCount; ++i)
            {
                const MeshVertex &v = m.vertices[i];
                if (!(v.flags & 1u)) continue;
                ++own;
                if (v.pos[0] == 1500.0f && v.pos[2] == 1000.0f && v.pos[1] == h[2]) ++raised;
                if ((v.flags & 2u) && v.normal[1] < 0.0f) ++normals;
            }
            char what[96];
            std::snprintf(what, sizeof(what), "blocks: level %d has the block's four points once, in texture 0's group", level);
            check(own == 4 && ownIdx == 6 && raised == 1 && normals == 4, what);
            std::snprintf(what, sizeof(what), "blocks: level %d draws nothing on cell (4, 4)", level);
            check(at44 == 0, what);
        }
        // the grid's quad of cell (2, 2) is gone at level 0: 25 cells less the block's and the empty one
        if (!m.chunks.empty())
        {
            uint32_t quads = 0;
            for (const MeshGroup &g : m.chunks[0].levels[0].groups)
                if (g.edge < 0) quads += g.indexCount / 6u;
            check(quads == 24, "blocks: level 0 has 23 grid cells and the block");
        }
        auto rt = dw5xl::stage_ground::toRuntime(s, m, std::vector<dw5xl::stage_ground::ImageRegs>(8, dw5xl::stage_ground::ImageRegs{1, 0, 0, 0, true}));
        bool kept = false;
        if (rt)
            for (const auto &v : rt->vertices)
                kept = kept || (v.pos[0] == 1500.0f && v.pos[2] == 1000.0f && v.pos[1] == h[2]);
        check(rt && kept, "blocks: the runtime's copy keeps the block's own height");
        // Issue 144 (mixed borders): a block cell of another texture than the cells around it mixes with them as a
        // grid cell does: its corners carry the neighbours' share, and the neighbours' corners carry its share
        {
            Stage g;
            parseStage(f.data(), f.size(), g);
            Mesh gm;
            buildMesh(g, gm);
            uint32_t around = ~0u;   // the texture of the grid cells next to the block
            if (!gm.chunks.empty())
                for (const MeshGroup &grp : gm.chunks[0].levels[0].groups)
                    for (uint32_t k = grp.firstIndex; grp.edge < 0 && k < grp.firstIndex + grp.indexCount; ++k)
                        if (const MeshVertex &v = gm.vertices[gm.indices[k]]; !(v.flags & 1u) && v.pos[0] == 1000.0f && v.pos[2] == 1000.0f)
                            around = grp.textures[0];
            const uint32_t blockTex = around == 5u ? 6u : 5u;
            std::memcpy(f.data() + textureAt, &blockTex, 4);
            Stage b;
            check(parseStage(f.data(), f.size(), b) && b.blocks.size() == 1 && b.blocks[0].textures[0] == blockTex, "blocks: another texture");
            Mesh bm;
            buildMesh(b, bm);
            uint32_t ownShared = 0, ownOther = 0, gridShared = 0;
            if (!bm.chunks.empty())
                for (const MeshGroup &grp : bm.chunks[0].levels[0].groups)
                    for (uint32_t k = grp.firstIndex; grp.edge < 0 && k < grp.firstIndex + grp.indexCount; ++k)
                    {
                        const MeshVertex &v = bm.vertices[bm.indices[k]];
                        if (v.flags & 1u)
                        {
                            ownShared += v.share == 96u;   // three of the four cells around each corner are the others'
                            ownOther += grp.other == around;
                        }
                        else if (grp.other == blockTex && v.pos[0] == 1000.0f && v.pos[2] == 1000.0f)
                            gridShared += v.share == 32u;   // one of the four cells around it is the block's
                    }
            check(around != ~0u && ownShared == 6 && ownOther == 6, "blocks: a block cell's corners carry its neighbours' share");
            check(gridShared > 0, "blocks: the grid cells next to a block carry the block's share");
        }
    }

    // Issue 146: a hand-made stage of cx x cz cells; tex(ix, iz) gives a cell's texture word
    template <class F> Stage plainStage(uint32_t cx, uint32_t cz, uint32_t textures, F tex)
    {
        Stage s;
        s.cellsX = cx;
        s.cellsZ = cz;
        s.points.resize(size_t(cx + 1) * (cz + 1));
        s.textures.resize(textures);
        for (uint32_t iz = 0; iz < cz; ++iz)
            for (uint32_t ix = 0; ix < cx; ++ix)
            {
                Point &p = s.points[size_t(iz) * (cx + 1) + ix];
                p.textures = tex(ix, iz);
                p.word12 = 1;
            }
        return s;
    }

    void weights()
    {
        // left half texture 0, right half texture 1; cell (1, 1) lays texture 2 over its own with corner
        // strengths 128, 0, 64, 0 (corners (x,z), (x,z+1), (x+1,z), (x+1,z+1))
        Stage s = plainStage(4, 4, 3, [](uint32_t ix, uint32_t iz) {
            return (ix >= 2 ? 1u : 0u) | (ix == 1 && iz == 1 ? 0x80000000u | 2u << 16 : 0u); });
        const uint8_t a[4] = {128, 0, 64, 0};
        std::memcpy(s.points[1 * 5 + 1].alpha, a, 4);
        std::vector<float> w;
        const uint32_t n = pointWeights(s, w);
        check(n == 3 && w.size() == 5u * 5u * 3u, "weights: one per grid point and texture");
        auto at = [&](uint32_t px, uint32_t pz, uint32_t t) { return w.size() == 75u ? w[(size_t(pz) * 5 + px) * 3 + t] : -1.0f; };
        bool sums = true;
        for (uint32_t pz = 0; pz < 5; ++pz)
            for (uint32_t px = 0; px < 5; ++px)
                sums = sums && near(at(px, pz, 0) + at(px, pz, 1) + at(px, pz, 2), 1.0f);
        check(sums, "weights: every point's weights add up to 1");
        check(near(at(0, 0, 0), 1.0f) && near(at(4, 4, 1), 1.0f) && near(at(0, 3, 0), 1.0f), "weights: inside one texture");
        check(near(at(2, 3, 0), 0.5f) && near(at(2, 3, 1), 0.5f) && near(at(2, 0, 0), 0.5f), "weights: a half on the line between two textures");
        // point (1, 1): four cells of texture 0, cell (1, 1) shows texture 2 fully there
        check(near(at(1, 1, 2), 0.25f) && near(at(1, 1, 0), 0.75f), "weights: the second texture at full strength in one of four cells");
        // point (2, 1): cells (1,0) tex 0, (2,0) tex 1, (1,1) half texture 2 over 0, (2,1) tex 1
        check(near(at(2, 1, 2), 0.125f) && near(at(2, 1, 0), 0.375f) && near(at(2, 1, 1), 0.5f), "weights: the second texture at half strength");
        check(near(at(1, 2, 2), 0.0f) && near(at(2, 2, 2), 0.0f), "weights: strength 0 gives none");
        // a cell nothing draws counts for nothing: the corner point of the stage next to it has its other cells only
        Stage h = plainStage(2, 2, 2, [](uint32_t ix, uint32_t) { return ix; });
        h.points[0].word12 = 0;
        h.cellBlocks.assign(5, 0);
        std::vector<float> hw;
        pointWeights(h, hw);
        check(hw.size() == 18u && near(hw[(1 * 3 + 1) * 2 + 1], 2.0f / 3.0f) && near(hw[(1 * 3 + 1) * 2 + 0], 1.0f / 3.0f), "weights: an empty cell is left out");
        check(hw.size() == 18u && near(hw[0] + hw[1], 1.0f), "weights: a point with no cell takes its neighbours'");
    }

    void weightMap()
    {
        // stripes one cell wide of 5 textures, a lone cell of texture 5 in the middle
        Stage s = plainStage(10, 6, 6, [](uint32_t ix, uint32_t iz) { return ix == 4 && iz == 3 ? 5u : ix % 5u; });
        WeightMap m, m2;
        buildWeightMap(s, m);
        buildWeightMap(s, m2);
        check(m.width == 80 && m.height == 48 && m.textures == 6 && m.layers == 2 && m.rgba.size() == size_t(80) * 48 * 4 * 2, "weight map: 8 texels a cell, 4 textures a layer");
        check(m.rgba == m2.rgba && !m.rgba.empty(), "weight map: the same stage gives the same bytes");
        bool sums = !m.rgba.empty();
        int worst = 0;
        uint32_t seen = 0;
        if (sums)
            for (uint32_t z = 0; z < m.height; ++z)
                for (uint32_t x = 0; x < m.width; ++x)
                {
                    int sum = 0;
                    for (uint32_t t = 0; t < 6; ++t)
                    {
                        const int v = m.at(x, z, t);
                        sum += v;
                        if (v > 128) seen |= 1u << t;
                        if (x + 1 < m.width) worst = std::max(worst, std::abs(v - int(m.at(x + 1, z, t))));
                        if (z + 1 < m.height) worst = std::max(worst, std::abs(v - int(m.at(x, z + 1, t))));
                    }
                    sums = sums && sum == 255;
                }
        check(sums, "weight map: every texel's weights add up to 255");
        // (the step fixed with the smoothing, spec criterion 1: at most 64 of 255 from one texel to the next)
        check(!m.rgba.empty() && worst <= 64, "weight map: no weight changes by more than 64/255 per texel");
        check((seen & 31u) == 31u, "weight map: each stripe's texture is the strongest somewhere");
        // a lone cell keeps its place (the strongest at its centre), fades within a cell and is gone two cells away
        if (!m.rgba.empty())
        {
            int centre = 0, far = 0;
            for (uint32_t z = 0; z < m.height; ++z)
                for (uint32_t x = 0; x < m.width; ++x)
                {
                    const float dx = (float(x) + 0.5f) / 8.0f - 4.5f, dz = (float(z) + 0.5f) / 8.0f - 3.5f;
                    if (std::fabs(dx) < 0.2f && std::fabs(dz) < 0.2f) centre = std::max(centre, int(m.at(x, z, 5)));
                    if (std::fabs(dx) > 2.0f || std::fabs(dz) > 2.0f) far = std::max(far, int(m.at(x, z, 5)));
                }
            check(centre > 128 && centre < 255 && far == 0, "weight map: a lone cell is the strongest at its centre and gone two cells away");
        }
        // one texture everywhere: its channel is 255 everywhere
        Stage one = plainStage(3, 3, 2, [](uint32_t, uint32_t) { return 1u; });
        WeightMap o;
        buildWeightMap(one, o);
        bool full = !o.rgba.empty();
        for (uint32_t z = 0; full && z < o.height; ++z)
            for (uint32_t x = 0; x < o.width; ++x)
                full = full && o.at(x, z, 1) == 255 && o.at(x, z, 0) == 0;
        check(full, "weight map: one texture is 255 everywhere");
    }

    void runStarts()
    {
        Texture t0{4, 9, 0, 0, 2, 2, 0, 0, 0.5f, -0.5f}, t1{7, 11, 1, 0, 2, 1, 4, 0, 1.0f, -1.0f};
        auto eq = [](RunStart r, float u, float v, float du, float dv) { return near(r.u, u) && near(r.v, v) && near(r.du, du) && near(r.dv, dv); };
        check(eq(runStart(t0, 0, 0, false), -1.0f, 1.0f, 0.5f, 0.0f), "run start texture 0 at (0,0)");
        check(eq(runStart(t0, 3, 1, false), -0.5f, 0.5f, 0.5f, 0.0f), "run start texture 0 at (3,1)");
        check(eq(runStart(t1, 2, 1, false), -1.0f, 2.0f, 0.0f, -1.0f), "run start swapped at (2,1)");
        check(eq(runStart(t1, -3, 0, false), -2.0f, 2.0f, 0.0f, -1.0f), "run start swapped at (-3,0)");
        check(eq(runStart(t1, 2, 1, true), 0, 0, 0, 0), "run start at zero");
        const Stage s = parse(3, 2, 0.0f, 1);
        // cell (1,0): layer 1 texture 1 (swapped), UV entry 1 (ix odd); corner 3 = start + (1, -1)
        const RunStart r = runStart(s.textures[1], 1, 0, false);
        const auto uv = cellUv(s, 1, 0, 0, 3);
        check(near(uv[0], r.u + 1.0f) && near(uv[1], r.v - 1.0f), "cell UV = run start + corner");
        const auto uv2 = cellUv(s, 1, 0, 1, 1);   // layer 2: texture 0, UV entry 1 (bits 16-29)
        const RunStart r2 = runStart(s.textures[0], 1, 0, false);
        check(near(uv2[0], r2.u) && near(uv2[1], r2.v - 1.0f), "layer 2 UV");
    }

    void identification()
    {
        StageIndex index;
        index.add(parse(3, 2, 0.0f, 10));
        index.add(parse(3, 2, 1.0f, 11));   // same grid, other heights
        index.add(parse(5, 5, 0.0f, 12));
        const Stage &b = index.stages()[1];
        std::vector<Sample> pts;
        for (uint32_t iz = 0; iz <= 1; ++iz)
            for (uint32_t ix = 1; ix <= 3; ++ix)
            {
                Sample p;
                p.x = float(ix) * kSpacing;
                p.z = float(iz) * kSpacing;
                p.height = b.at(ix, iz).height;
                std::memcpy(p.rgb, b.at(ix, iz).rgb, 3);
                pts.push_back(p);
            }
        const Stage *found = index.identify(pts.data(), pts.size());
        check(found && found->entry == 11, "the patch's stage found");
        std::vector<Sample> off = pts;
        off[2].x += 1.0f;
        check(!index.identify(off.data(), off.size()), "a point off the grid matches nothing");
        off = pts;
        off[3].height += 0.5f;
        check(!index.identify(off.data(), off.size()), "another height matches nothing");
        off = pts;
        off[3].rgb[0] ^= 8;   // the game brightens some points' colour after loading
        found = index.identify(off.data(), off.size());
        check(found && found->entry == 11, "a colour changed by the game still matches");
        index.add(parse(3, 2, 1.0f, 13));   // two alike
        int matching = 0;
        check(!index.identify(pts.data(), pts.size(), &matching) && matching == 2, "two alike: none, two matching");
        // issue 131: twin stage files (the same heights, other textures): the game's own stage number names one
        found = index.identify(pts.data(), pts.size(), &matching, 13);
        check(found && found->entry == 13 && matching == 2, "two alike: the hinted one");
        found = index.identify(pts.data(), pts.size(), &matching, 11);
        check(found && found->entry == 11, "two alike: the other hint, the other stage");
        check(!index.identify(pts.data(), pts.size(), &matching, 99), "two alike: a hint that fits neither names none");
        check(!index.identify(off.data(), 0, nullptr, 11), "a hint without samples names nothing");
        check(dw5xl::stage_ground::entryOfStage(0) == 2068 && dw5xl::stage_ground::entryOfStage(14) == 2096 &&
              dw5xl::stage_ground::entryOfStage(72) == 2212 && dw5xl::stage_ground::entryOfStage(-1) == -1 &&
              dw5xl::stage_ground::entryOfStage(73) == -1, "the game's stage number -> its file's entry (US)");
    }

    void images()
    {
        const Stage s = parse(3, 2, 0.0f, 1);
        std::vector<uint8_t> ram(0x400000, 0);
        auto w32 = [&](uint32_t a, uint32_t v) { std::memcpy(ram.data() + a, &v, 4); };
        auto w64 = [&](uint32_t a, uint64_t v) { std::memcpy(ram.data() + a, &v, 8); };
        std::memcpy(ram.data() + 0x300000, s.section.data(), s.section.size());
        w32(kUsGroundSection, 0x300000);
        w32(kUsImageTable, 0x310000);
        for (uint32_t i = 0; i < 8; ++i)   // images 0..7 (the textures use 4 and 7)
        {
            const uint32_t e = 0x310000 + i * 0x40;
            w64(e, 0x9480u + i); w64(e + 8, 0x34);
            w64(e + 16, 0x60); w64(e + 24, 0x14);
            w64(e + 32, 0); w64(e + 40, 0x08);
            w64(e + 48, 0x8007a60500000000ull | (0x1200u + 0x20u * i)); w64(e + 56, 0x06);
        }
        std::vector<ImageRegs> out;
        check(readImages(ram.data(), ram.size(), s, out) && out.size() == 8, "image table read");
        check(out.size() == 8 && out[7].ok && (out[7].tex0 & 0x3FFF) == 0x12E0 && out[7].tex1 == 0x60 &&
                  out[7].miptbp1 == 0x9487, "image 7's registers");
        ram[0x300000 + 0x1C] ^= 1;   // another stage in memory
        check(!readImages(ram.data(), ram.size(), s, out), "another stage in memory: not read");
        check(!readImages(ram.data(), 0x100000, s, out), "pointers outside memory: not read");
    }

    // the height of a chunk level's edge at x (stage units) along a z edge, from that level's edge vertices
    struct Edge { std::vector<std::pair<float, float>> pts; };   // (x, y) sorted
    float along(const Edge &e, float x)
    {
        for (size_t i = 1; i < e.pts.size(); ++i)
            if (x <= e.pts[i].first)
            {
                const float t = (x - e.pts[i - 1].first) / (e.pts[i].first - e.pts[i - 1].first);
                return e.pts[i - 1].second + t * (e.pts[i].second - e.pts[i - 1].second);
            }
        return e.pts.back().second;
    }

    // Issue 137: a cell next to cells with another first-layer texture gets a border quad per such texture; its
    // corners' alpha is that texture's share of the four cells around the corner (64 = a half on a straight border).
    // Issue 141: a cell next to another first-layer texture is in a group that names that texture, and its corners
    // carry the other texture's share (a half on the line, nothing away from it); no extra quads.
    void borders()
    {
        Stage s = parse(8, 8, 0.0f, 1);
        check(s.textures.size() >= 2, "borders: two textures in the test stage");
        const auto mixedCells = [&](const Mesh &m, int level) {
            uint32_t n = 0;
            for (const Chunk &c : m.chunks)
                for (const MeshGroup &g : c.levels[size_t(level)].groups) n += g.edge < 0 && g.other != ~0u ? g.indexCount / 6 : 0;
            return n;
        };
        const auto cells = [&](const Mesh &m) {
            uint32_t n = 0;
            for (const Chunk &c : m.chunks)
                for (const MeshGroup &g : c.levels[0].groups) n += g.edge < 0 ? g.indexCount / 6 : 0;
            return n;
        };
        for (Point &p : s.points) p.textures = 0;   // one layer, texture 0 everywhere
        Mesh one;
        buildMesh(s, one);
        check(mixedCells(one, 0) == 0, "borders: one texture, no mixed cells");
        for (uint32_t z = 0; z < s.depth(); ++z)
            for (uint32_t x = 4; x < s.width(); ++x) s.points[size_t(z) * s.width() + x].textures = 1;   // cells x >= 4: texture 1
        Mesh two;
        buildMesh(s, two);
        check(mixedCells(two, 0) == 16, "borders: the cells along the line are mixed (8 on each side)");
        check(cells(two) == cells(one), "borders: no extra quads");
        check(mixedCells(two, 1) == 0 && mixedCells(two, 2) == 0, "borders: the coarser levels have no mixed cells");
        bool weights = true, sides = true, plain = true;
        for (const Chunk &c : two.chunks)
            for (const MeshGroup &g : c.levels[0].groups)
            {
                if (g.edge >= 0) continue;
                for (uint32_t k = g.firstIndex; k < g.firstIndex + g.indexCount; k += 6)
                {
                    float x0 = 1e30f, x1 = -1e30f;
                    for (uint32_t j = 0; j < 6; ++j) { const float x = two.vertices[two.indices[k + j]].pos[0]; x0 = std::min(x0, x); x1 = std::max(x1, x); }
                    const bool left = x1 == 4.0f * kSpacing, right = x0 == 4.0f * kSpacing;   // the cells x = 3 and x = 4
                    if (g.other == ~0u) { plain &= !left && !right; continue; }
                    sides &= (left && g.textures[0] == 0 && g.other == 1) || (right && g.textures[0] == 1 && g.other == 0);
                    for (uint32_t j = 0; j < 6; ++j)
                    {
                        const MeshVertex &v = two.vertices[two.indices[k + j]];
                        weights &= v.share == (v.pos[0] == 4.0f * kSpacing ? 64 : 0);   // a half on the line, nothing away from it
                    }
                }
            }
        check(sides, "borders: the mixed cells are the two columns at the line, each with the other side's texture");
        check(weights, "borders: corner shares are a half on the line and zero off it");
        check(plain, "borders: every other cell is in a plain group");
    }

    void mesh()
    {
        const Stage s = parse(20, 16, 40.0f, 1);   // 3 x 2 chunks, the last column 4 cells wide
        Mesh m;
        buildMesh(s, m);
        check(m.chunks.size() == 6, "chunk count");
        bool heights = true, diagonal = true, groups = true, indicesOk = true;
        for (const Chunk &c : m.chunks)
        {
            const ChunkLevel &L = c.levels[0];
            uint32_t tris = 0;
            for (const MeshGroup &g : L.groups)
            {
                tris += g.indexCount / 3;
                for (uint32_t k = g.firstIndex; k < g.firstIndex + g.indexCount; ++k)
                    indicesOk &= m.indices[k] >= L.firstVertex && m.indices[k] < L.firstVertex + L.vertexCount;
                groups &= g.layers == 1 || g.layers == 2;
            }
            for (uint32_t v = L.firstVertex; v < L.firstVertex + L.vertexCount; ++v)
            {
                const MeshVertex &x = m.vertices[v];
                const float fx = x.pos[0] / kSpacing, fz = x.pos[2] / kSpacing;
                const float h = s.at(uint32_t(fx), uint32_t(fz)).height;
                heights &= x.pos[1] == h || x.pos[1] == h + c.skirt;
            }
            // the first group's first quad: (x,z), (x,z+1), (x+1,z) then (x+1,z), (x,z+1), (x+1,z+1)
            const MeshGroup &g = L.groups[0];
            const MeshVertex *a = &m.vertices[m.indices[g.firstIndex]], *b = &m.vertices[m.indices[g.firstIndex + 1]],
                             *d = &m.vertices[m.indices[g.firstIndex + 2]];
            diagonal &= a->pos[2] + kSpacing == b->pos[2] && a->pos[0] + kSpacing == d->pos[0];
            (void)tris;
        }
        check(heights, "level 0 lies on the grid (and skirts hang below it)");
        check(diagonal, "the game's diagonal");
        check(groups && indicesOk, "groups and indices");
        // levels 0/1/2 of chunk (0,0) cover the same cells: 64 cells -> 64, 16, 4 quads (+ skirts)
        const Chunk &c0 = m.chunks[0];
        auto quads = [&](const ChunkLevel &L) {
            uint32_t n = 0;
            for (const MeshGroup &g : L.groups) n += g.indexCount / 6;
            return n;
        };
        check(quads(c0.levels[0]) == 64 + 32 && quads(c0.levels[1]) == 16 + 16 && quads(c0.levels[2]) == 4 + 8,
              "quads per level (cells + skirt quads)");
        // alpha at a level-0 corner = the cell's corner alpha; layer-2 UVs on a two-layer cell
        bool alpha = true;
        for (uint32_t v = c0.levels[0].firstVertex; v < c0.levels[0].firstVertex + 4u * 1u; ++v)
            alpha &= m.vertices[v].rgba[3] == 128;   // cell (0,0): one layer
        check(alpha, "one-layer alpha 128");
        // gaps: along every edge between two chunks, every pair of levels: the two edges differ by no more than
        // the smaller of the two chunks' skirts (each hangs from its own edge)
        bool closed = true;
        auto edgeAt = [&](bool alongX, uint32_t fixed, uint32_t from, uint32_t to, uint32_t step, float x) {
            Edge e;
            for (uint32_t a = from;; a = std::min(a + step, to))
            {
                e.pts.push_back({float(a) * kSpacing, alongX ? s.at(a, fixed).height : s.at(fixed, a).height});
                if (a == to) break;
            }
            return along(e, x);
        };
        for (const Chunk &a : m.chunks)
            for (const Chunk &b : m.chunks)
            {
                const bool right = b.iz == a.iz && b.ix == a.ix + 1, below = b.ix == a.ix && b.iz == a.iz + 1;
                if (!right && !below) continue;
                const uint32_t from = right ? a.iz * 8 : a.ix * 8, to = std::min(from + 8, right ? s.cellsZ : s.cellsX);
                const uint32_t fixed = right ? b.ix * 8 : b.iz * 8;
                for (int la = 0; la < 3; ++la)
                    for (int lb = 0; lb < 3; ++lb)
                        for (float x = float(from) * kSpacing; x <= float(to) * kSpacing; x += 25.0f)
                            closed &= std::fabs(edgeAt(!right, fixed, from, to, 1u << la, x) -
                                                edgeAt(!right, fixed, from, to, 1u << lb, x)) <= std::min(a.skirt, b.skirt);
            }
        check(closed, "skirts close the gaps between levels");
    }

    // Issue 133 M2: the runtime's draws of the whole ground (buildStageGroundDraws) for a planar synthetic stage seen
    // by a template patch's camera: every vertex projected as the PS2 does (GS Z = za + zb / depth), and every pixel
    // whose ray meets the stage covered with that depth within 1/4096 (no cracks between chunks at mixed levels).
    struct View { double R[3][3]; double eye[3]; };
    View lookAt(const double eye[3], const double at[3])
    {
        View v{};
        double z[3] = {at[0] - eye[0], at[1] - eye[1], at[2] - eye[2]};
        double n = std::sqrt(z[0] * z[0] + z[1] * z[1] + z[2] * z[2]);
        for (double &c : z) c /= n;
        const double down[3] = {0, 1, 0};   // y down
        double x[3] = {down[1] * z[2] - down[2] * z[1], down[2] * z[0] - down[0] * z[2], down[0] * z[1] - down[1] * z[0]};
        n = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
        for (double &c : x) c /= n;
        const double y[3] = {z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]};
        for (int i = 0; i < 3; ++i) { v.R[0][i] = x[i]; v.R[1][i] = y[i]; v.R[2][i] = z[i]; v.eye[i] = eye[i]; }
        return v;
    }
    double plane(double x, double z) { return -0.2 * x - 0.02 * z; }   // heightAt with salt 0, in stage units

    void groundDraws(const char *name, const double eye[3], const double at[3], bool expectClipped, float level1, float level2, float salt = 0.0f)
    {
        // salt != 0: a bumpy stage (not a plane): only coverage is checked, for rays that stay over the stage between
        // its lowest and highest points (they must meet the ground somewhere)
        const Stage s = parse(20, 16, salt, 3);
        float hmin = 1e30f, hmax = -1e30f;
        for (const Point &p : s.points) { hmin = std::min(hmin, p.height); hmax = std::max(hmax, p.height); }
        Mesh m;
        buildMesh(s, m);
        std::vector<ImageRegs> images(16);
        for (size_t i = 0; i < images.size(); ++i) { images[i].ok = true; images[i].tex0 = 0x1200 + i * 0x20; }
        const auto ground = toRuntime(s, m, images);
        check(ground != nullptr, "toRuntime");
        if (!ground) return;
        // a normal points up (negative y) and is unit length
        bool normals = true;
        for (const auto &v : ground->vertices)
            normals &= v.normal[1] < 0.0f && std::fabs(v.normal[0] * v.normal[0] + v.normal[1] * v.normal[1] + v.normal[2] * v.normal[2] - 1.0f) < 1e-4f;
        check(normals, "normals up, unit");

        const View V = lookAt(eye, at);
        auto batch = std::make_shared<ps2x::native::Batch>();
        batch->kind = ps2x::native::Kind::Terrain;
        batch->groundLayout = 1;
        batch->camera = {500.0f, 500.0f, 2048.0f, 2048.0f, 0.0f, 4.0e9f};
        for (int r = 0; r < 3; ++r)
        {
            double t = 0;
            for (int c = 0; c < 3; ++c) { batch->modelToView[r][c] = float(V.R[r][c]); t -= V.R[r][c] * V.eye[c]; }
            batch->modelToView[r][3] = float(t);
        }
        ps2x::native::Vertex mv{};
        mv.pos[2] = 100.0f;
        mv.color[0] = mv.color[1] = mv.color[2] = 100.0f;
        batch->vertices.push_back(mv);
        GSNativeDraw templ;
        templ.mesh = batch;
        GSPrimitiveBatch tri;
        tri.vertexCount = 3;
        tri.state.prim.type = GS_PRIM_TRIANGLE;
        tri.state.prim.iip = true;
        tri.state.prim.tme = true;
        tri.state.context.scissor = {0, 639, 0, 447};
        tri.state.context.xyoffset = {uint16_t((2048 - 320) * 16), uint16_t((2048 - 224) * 16)};
        for (auto &v : tri.vertices) { v.r = v.g = v.b = 100; }
        templ.triangles.push_back(tri);
        templ.meshIndex.push_back({0, 0, 0});
        ps2x::native::StageGroundFog fog;
        std::vector<GSNativeDraw> draws;
        ps2x::native::StageGroundStats st;
        ps2x::native::StageGroundOptions opt;
        opt.levelDistance[0] = level1;
        opt.levelDistance[1] = level2;
        check(ps2x::native::buildStageGroundDraws(*ground, templ, fog, draws, st, opt), "buildStageGroundDraws");
        const auto &cam = batch->camera;
        // every vertex: on the plane (or below it: a skirt), projected as the PS2 does, colour as the template's (x1)
        bool onPlane = true, projected = true, colour = true, state = true;
        struct T { double x[3], y[3], iz[3]; };
        std::vector<T> tris;
        for (const GSNativeDraw &d : draws)
        {
            state &= d.oneState && d.mesh && d.triangles.size() == d.meshIndex.size();
            for (size_t t = 0; t < d.triangles.size(); ++t)
            {
                T o;
                for (int k = 0; k < 3; ++k)
                {
                    const auto &p = d.mesh->vertices[d.meshIndex[t][size_t(k)]].pos;
                    const GSVertex &g = d.triangles[t].vertices[size_t(k)];
                    double w[3];   // back to stage space: R^T v + eye
                    for (int c = 0; c < 3; ++c) w[c] = V.R[0][c] * p[0] + V.R[1][c] * p[1] + V.R[2][c] * p[2] + V.eye[c];
                    onPlane &= salt != 0.0f || w[1] >= plane(w[0], w[2]) - 0.5;
                    const double iz = 1.0 / p[2];
                    const double sx = cam.fx * p[0] * iz + cam.cx, sy = cam.fy * p[1] * iz + cam.cy;   // float precision
                    projected &= std::fabs(g.x - sx) <= 1e-3 + 1e-6 * std::fabs(sx) && std::fabs(g.y - sy) <= 1e-3 + 1e-6 * std::fabs(sy) &&
                                 std::fabs(g.z - (cam.za + double(cam.zb) * iz)) <= 1e-6 * g.z + 1.0;
                    colour &= g.r == std::lround(d.mesh->vertices[d.meshIndex[t][size_t(k)]].color[0]);
                    o.x[k] = g.x; o.y[k] = g.y; o.iz[k] = iz;
                }
                tris.push_back(o);
            }
        }
        check(state, "draws: one state, a mesh each");
        check(onPlane, "vertices on the ground or below it");
        check(projected, "vertices projected as the PS2 does");
        check(colour, "colour = vertex colour x the template's");
        check(!expectClipped || st.clipped > 0, "triangles cut at the near plane");
        check((st.levels[0] > 0) + (st.levels[1] > 0) + (st.levels[2] > 0) >= 2, "chunks at mixed levels");
        // pixels: every 4th; a ray that meets the stage away from its edge must be covered with the right depth
        uint32_t tested = 0, missing = 0, wrong = 0;
        const double ofx = 2048 - 320, ofy = 2048 - 224;
        for (int py = 0; py < 448; py += 4)
            for (int px = 0; px < 640; px += 4)
            {
                const double gx = px + 0.5 + ofx, gy = py + 0.5 + ofy;
                const double dv[3] = {(gx - cam.cx) / cam.fx, (gy - cam.cy) / cam.fy, 1.0};
                double ds[3];
                for (int c = 0; c < 3; ++c) ds[c] = V.R[0][c] * dv[0] + V.R[1][c] * dv[1] + V.R[2][c] * dv[2];
                if (salt != 0.0f)
                {
                    bool inside = ds[1] != 0.0;
                    for (const double y : {double(hmin), double(hmax)})
                    {
                        const double t = (y - eye[1]) / ds[1];
                        const double hx = eye[0] + t * ds[0], hz = eye[2] + t * ds[2];
                        inside &= t > opt.nearZ * 1.01 && hx > 50 && hz > 50 && hx < 20 * kSpacing - 50 && hz < 16 * kSpacing - 50;
                    }
                    if (!inside) continue;
                    ++tested;
                    bool covered = false;
                    for (const T &o : tris)
                    {
                        const double d = (o.y[1] - o.y[2]) * (o.x[0] - o.x[2]) + (o.x[2] - o.x[1]) * (o.y[0] - o.y[2]);
                        if (std::fabs(d) < 1e-12) continue;
                        const double a = ((o.y[1] - o.y[2]) * (gx - o.x[2]) + (o.x[2] - o.x[1]) * (gy - o.y[2])) / d;
                        const double b = ((o.y[2] - o.y[0]) * (gx - o.x[2]) + (o.x[0] - o.x[2]) * (gy - o.y[2])) / d;
                        if (a >= -1e-9 && b >= -1e-9 && 1.0 - a - b >= -1e-9) { covered = true; break; }
                    }
                    missing += !covered;
                    continue;
                }
                // eye + t ds on y = -0.2 x - 0.02 z
                const double den = ds[1] + 0.2 * ds[0] + 0.02 * ds[2];
                if (std::fabs(den) < 1e-12) continue;
                const double t = (plane(eye[0], eye[2]) - eye[1]) / den;
                const double hx = eye[0] + t * ds[0], hz = eye[2] + t * ds[2];
                if (!(t > opt.nearZ * 1.01) || hx < 50 || hz < 50 || hx > 20 * kSpacing - 50 || hz > 16 * kSpacing - 50) continue;
                ++tested;
                double best = -1.0;
                for (const T &o : tris)
                {
                    const double d = (o.y[1] - o.y[2]) * (o.x[0] - o.x[2]) + (o.x[2] - o.x[1]) * (o.y[0] - o.y[2]);
                    if (std::fabs(d) < 1e-12) continue;
                    const double a = ((o.y[1] - o.y[2]) * (gx - o.x[2]) + (o.x[2] - o.x[1]) * (gy - o.y[2])) / d;
                    const double b = ((o.y[2] - o.y[0]) * (gx - o.x[2]) + (o.x[0] - o.x[2]) * (gy - o.y[2])) / d;
                    const double c = 1.0 - a - b;
                    if (a < -1e-9 || b < -1e-9 || c < -1e-9) continue;
                    best = std::max(best, a * o.iz[0] + b * o.iz[1] + c * o.iz[2]);   // 1/z is linear on the screen
                }
                if (best < 0) { ++missing; continue; }
                const double want = cam.za + double(cam.zb) / t, got = cam.za + double(cam.zb) * best;
                if (std::fabs(got - want) > want / 4096.0) ++wrong;
            }
        std::printf("%s: %zu draws, %u triangles, chunks %u (levels %u/%u/%u, %u culled), %u cut; pixels %u tested, %u missing, %u wrong depth\n",
                    name, draws.size(), st.triangles, st.chunks, st.levels[0], st.levels[1], st.levels[2], st.culled, st.clipped,
                    tested, missing, wrong);
        {   // the comparison (criterion 5's measure): ours against itself all covered at its depth; against none, nothing
            std::vector<std::array<GSVertex, 3>> game;
            for (const GSNativeDraw &d : draws)
                for (const GSPrimitiveBatch &t : d.triangles) game.push_back(t.vertices);
            ps2x::native::StageGroundCompare same, none;
            ps2x::native::compareStageGround(game, draws, tri.state, cam.za, cam.zb, same);
            ps2x::native::compareStageGround(game, {}, tri.state, cam.za, cam.zb, none);
            check(same.gamePixels > 10000 && same.covered == same.gamePixels && same.depthOk == same.covered, "compare: itself");
            check(none.gamePixels == same.gamePixels && none.covered == 0, "compare: none");
        }
        check(tested > 1000, "pixels on the stage");
        check(missing == 0, "no cracks: every pixel on the stage covered");
        check(wrong == 0, "depth within 1/4096");
    }
} // namespace

// disc <game folder> [entry]: the real stage files (game data, nothing written): load time, stage count, meshes and
// skirts; with an entry, its cells' texture coordinates (for tools/stage_ground.py to compare).
int disc(int argc, char **argv)
{
    const auto t0 = std::chrono::steady_clock::now();
    StageIndex index;
    const bool ok = index.load(argv[2]);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("index: %s, %zu stage files, %.0f ms\n", ok ? "loaded" : "FAILED", index.stages().size(), ms);
    size_t vertices = 0, indices = 0;
    float worstSkirt = 0.0f;
    double meshMs = 0.0;
    for (const Stage &s : index.stages())
    {
        const auto m0 = std::chrono::steady_clock::now();
        Mesh m;
        buildMesh(s, m);
        meshMs = std::max(meshMs, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m0).count());
        vertices = std::max(vertices, m.vertices.size());
        indices = std::max(indices, m.indices.size());
        for (const Chunk &c : m.chunks) worstSkirt = std::max(worstSkirt, c.skirt);
    }
    std::printf("meshes: largest %zu vertices, %zu indices, slowest %.1f ms, deepest skirt %.0f\n", vertices, indices, meshMs, worstSkirt);
    // Issue 146: every stage's weight map (criterion 1: sums, the step per texel, the same bytes twice)
    {
        double mapMs = 0.0;
        size_t bytes = 0;
        uint32_t most = 0, badSum = 0, differ = 0, worstStage = 0;
        int worst = 0;
        int mostEntry = -1;
        for (const Stage &s : index.stages())
        {
            const auto m0 = std::chrono::steady_clock::now();
            WeightMap m, again;
            buildWeightMap(s, m);
            mapMs = std::max(mapMs, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m0).count());
            buildWeightMap(s, again);
            differ += m.rgba != again.rgba;
            bytes = std::max(bytes, m.rgba.size());
            if (m.textures > most) { most = m.textures; mostEntry = s.entry; }
            int stage = 0;
            for (uint32_t z = 0; z < m.height; ++z)
                for (uint32_t x = 0; x < m.width; ++x)
                {
                    int sum = 0;
                    for (uint32_t t = 0; t < m.textures; ++t)
                    {
                        const int v = m.at(x, z, t);
                        sum += v;
                        if (x + 1 < m.width) stage = std::max(stage, std::abs(v - int(m.at(x + 1, z, t))));
                        if (z + 1 < m.height) stage = std::max(stage, std::abs(v - int(m.at(x, z + 1, t))));
                    }
                    badSum += sum != 255;
                }
            worstStage += stage > 64;
            worst = std::max(worst, stage);
        }
        std::printf("weight maps: slowest %.1f ms, largest %zu bytes, most textures %u (entry %d), texels not adding up to 255: %u, "
                    "largest step %d/255 (stages over 64: %u), maps that differ when built twice: %u\n",
                    mapMs, bytes, most, mostEntry, badSum, worst, worstStage, differ);
        if (badSum || worstStage || differ) { std::printf("weight maps: FAILED\n"); return 1; }
    }
    if (argc > 3)
        for (const Stage &s : index.stages())
            if (s.entry == std::atoi(argv[3]))
                for (uint32_t iz = 0; iz < s.cellsZ; iz += 7)
                    for (uint32_t ix = 0; ix < s.cellsX; ix += 5)
                    {
                        Layer l[2];
                        const int n = cellLayers(s, ix, iz, l);
                        for (int layer = 0; layer < n; ++layer)
                            for (int c = 0; c < 4; ++c)
                            {
                                const auto uv = cellUv(s, ix, iz, layer, c);
                                std::printf("uv %u %u %d %d %.9g %.9g\n", ix, iz, layer, c, uv[0], uv[1]);
                            }
                    }
    return ok ? 0 : 1;
}

int main(int argc, char **argv)
{
    if (argc > 2 && std::strcmp(argv[1], "disc") == 0)
        return disc(argc, argv);
    parsing();
    blocks();
    weights();
    weightMap();
    runStarts();
    identification();
    images();
    mesh();
    borders();
    {
        const double high[3] = {5000, -9000, -4000}, highAt[3] = {5000, -1000, 5000};
        groundDraws("from above", high, highAt, false, 11500.0f, 13500.0f);
        const double low[3] = {3000, plane(3000, 600) - 120, 600}, lowAt[3] = {6000, plane(6000, 6000), 6000};
        groundDraws("near the ground", low, lowAt, true, 3000.0f, 6000.0f);
        const double bumpy[3] = {5000, -14000, 3000}, bumpyAt[3] = {5000, -1000, 4500};
        groundDraws("bumpy, mixed levels", bumpy, bumpyAt, false, 14200.0f, 15000.0f, 400.0f);
    }
    std::printf(g_fails ? "stage_ground: %d FAILED\n" : "stage_ground: all checks passed\n", g_fails);
    return g_fails ? 1 : 0;
}
