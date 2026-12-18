// Issue 133 M1: the stage's ground from the disc (see dw5xl_stage_ground.h).
#include "dw5xl_stage_ground.h"
#include "dw5xl_menu_assets.h"
#include "dw5xl_stage_objects.h"
#include "runtime/native/native_stage_ground.h"
#include "runtime/native/native_scene.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <thread>
#include <tuple>

namespace dw5xl::stage_ground
{
    namespace
    {
        constexpr size_t kSection = 0x40, kSectionHeader = 0x1C, kPoint = 24, kTexture = 0x28, kUv = 0x20;

        uint32_t rd32(const uint8_t *p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
        float rdf(const uint8_t *p) { float v; std::memcpy(&v, p, 4); return v; }
        uint64_t rd64(const uint8_t *p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

        // C's integer division (truncating) and the game's halving ((k < 0 ? k + 1 : k) >> 1)
        int32_t cdiv(int32_t a, int32_t b) { return b ? a / b : 0; }
        int32_t half(int32_t k) { return (k < 0 ? k + 1 : k) >> 1; }

        // FUN_0019D8B0's position within the repeat, less its base
        int32_t wrap(int32_t p, int32_t r, int32_t k)
        {
            if (r == 0)
                return 0;
            p -= r * cdiv(p, r);
            if (p < 0)
                p += r;
            const int32_t h = half(k);
            return p - (r <= h ? r * cdiv(h, r) : r);
        }

        std::vector<uint8_t> readFile(const std::filesystem::path &p, uint64_t offset = 0, uint64_t size = 0)
        {
            std::ifstream f(p, std::ios::binary);
            if (!f)
                return {};
            if (!size)
            {
                f.seekg(0, std::ios::end);
                size = uint64_t(f.tellg()) - offset;
            }
            std::vector<uint8_t> out(size);
            f.seekg(std::streamoff(offset));
            f.read(reinterpret_cast<char *>(out.data()), std::streamsize(size));
            return f ? out : std::vector<uint8_t>{};
        }
    } // namespace

    namespace
    {
        // Issue 144: the ground's blocks from section 0 (format: dw5xl_stage_ground.h). Reads what it understands and
        // stops at the first thing it does not; false when nothing could be read where blocks should be.
        void parseBlocks(const uint8_t *d, size_t n, Stage &out)
        {
            out.blocks.clear();
            out.cellBlocks.clear();
            const uint32_t s0 = rd32(d + 4), s1 = rd32(d + 8);
            const size_t table = size_t(out.cellsX / 5u) * (out.cellsZ / 5u) * 4u;
            if (s0 < kSection || s1 <= s0 || s1 > n || s0 + table > s1)
                return;
            const size_t end = s1;
            size_t k = s0 + table;
            std::vector<std::array<uint32_t, 4>> mem(1024);
            auto f = [](uint32_t w) { float v; std::memcpy(&v, &w, 4); return v; };
            bool ok = true;
            while (ok && k + 48 + 16 <= end)
            {
                const uint32_t kind = rd32(d + k + 4);
                if (rd32(d + k + 8) != 0xFFFFFFFFu || rd32(d + k + 12) != 0xFFFFFFFFu || rdf(d + k + 28) != 1.0f)
                    break;   // the index tables after the last node
                k += 48;
                for (;;)   // the node's groups
                {
                    if (k + 16 > end) { ok = false; break; }
                    const size_t g0 = k;
                    const uint32_t size = rd32(d + k), tex = rd32(d + k + 4), starts = rd32(d + k + 8), tex2 = rd32(d + k + 12);
                    const bool last = size == 0xFFFFFFFFu;
                    if (!last && (size < 16u || (size & 3u) || g0 + size > end)) { ok = false; break; }
                    const size_t gend = last ? end : g0 + size;
                    k += 16;
                    uint32_t left = starts;
                    int first = -1;
                    while (left && k + 4 <= gend)
                    {
                        const uint32_t w = rd32(d + k);
                        const uint32_t cmd = w >> 24 & 0x7Fu, num = w >> 16 & 0xFFu, imm = w & 0xFFFFu;
                        k += 4;
                        if ((cmd & 0x60u) == 0x60u)
                        {
                            const uint32_t fmt = cmd & 0xFu;
                            const uint32_t comps = fmt == 0xCu ? 4u : fmt == 0x8u ? 3u : fmt == 0x4u ? 2u : fmt == 0x0u ? 1u : 0u;
                            const uint32_t count = num ? num : 256u;
                            if (!comps || k + size_t(count) * comps * 4u > gend) { ok = false; break; }
                            if (first < 0) first = int(imm & 0x3FFu);
                            for (uint32_t i = 0; i < count; ++i)
                                for (uint32_t c = 0; c < comps; ++c)
                                    mem[(imm + i) & 0x3FFu][c] = rd32(d + k + (size_t(i) * comps + c) * 4u);
                            k += size_t(count) * comps * 4u;
                        }
                        else if (cmd == 0x14u || cmd == 0x15u || cmd == 0x17u)
                        {
                            --left;
                            const bool two = imm == 0x480u;
                            const int base = first;
                            first = -1;
                            if (kind != 0u || base < 0)
                                continue;
                            const uint32_t blocks = mem[size_t(base)][0];
                            size_t p = size_t(base) + 1u;
                            for (uint32_t b = 0; b < blocks && blocks <= 64u; ++b)
                            {
                                const uint32_t np = mem[p & 0x3FFu][0] & 0x7FFFu, per = two ? 4u : 3u;
                                if (np < 3u || p + 1u + size_t(per) * np > 1024u)
                                    break;
                                Block blk;
                                blk.textures[0] = tex;
                                blk.textures[1] = two ? tex2 : 0u;
                                blk.layers = two ? 2 : 1;
                                blk.points.resize(np);
                                float lo[2] = {1e30f, 1e30f};
                                for (uint32_t i = 0; i < np; ++i)
                                {
                                    BlockPoint &q = blk.points[i];
                                    const auto &pos = mem[p + 1u + i], &col = mem[p + 1u + np + i];
                                    for (int c = 0; c < 3; ++c) q.pos[c] = f(pos[size_t(c)]);
                                    for (int c = 0; c < 3; ++c) q.rgba[c] = uint8_t(std::clamp(f(col[size_t(c)]), 0.0f, 255.0f));
                                    q.rgba[3] = two ? uint8_t(std::clamp(f(col[3]), 0.0f, 255.0f)) : uint8_t(128);
                                    for (uint32_t l = 0; l < (two ? 2u : 1u); ++l)
                                    {
                                        const auto &uv = mem[p + 1u + (2u + l) * np + i];
                                        q.uv[l][0] = f(uv[0]);
                                        q.uv[l][1] = f(uv[1]);
                                    }
                                    lo[0] = std::min(lo[0], q.pos[0]);
                                    lo[1] = std::min(lo[1], q.pos[2]);
                                }
                                p += 1u + size_t(per) * np;
                                if (!(lo[0] >= 0.0f && lo[1] >= 0.0f))
                                    continue;
                                blk.ix = std::min(uint32_t(lo[0] / kSpacing), out.cellsX - 1u);
                                blk.iz = std::min(uint32_t(lo[1] / kSpacing), out.cellsZ - 1u);
                                if (np == 4u)
                                {
                                    const float x0 = float(blk.ix) * kSpacing, z0 = float(blk.iz) * kSpacing, x1 = x0 + kSpacing, z1 = z0 + kSpacing;
                                    const float want[4][2] = {{x0, z0}, {x0, z1}, {x1, z0}, {x1, z1}};
                                    blk.cellQuad = true;
                                    for (int c = 0; c < 4; ++c)
                                        if (blk.points[size_t(c)].pos[0] != want[c][0] || blk.points[size_t(c)].pos[2] != want[c][1])
                                            blk.cellQuad = false;
                                }
                                out.blocks.push_back(std::move(blk));
                            }
                        }
                        else if (cmd == 0x20u) k += 4;
                        else if (cmd == 0x30u || cmd == 0x31u) k += 16;
                        else if (cmd > 0x17u) { ok = false; break; }   // a code this reader does not know
                    }
                    if (!ok) break;
                    if (last) { k = (k + 15u) / 16u * 16u; break; }
                    k = g0 + size;
                }
            }
            std::stable_sort(out.blocks.begin(), out.blocks.end(), [&](const Block &a, const Block &b) {
                return size_t(a.iz) * out.cellsX + a.ix < size_t(b.iz) * out.cellsX + b.ix; });
            // the cells' ranges; made even without blocks, so gridCell() follows the grid's own flag
            out.cellBlocks.assign(size_t(out.cellsX) * out.cellsZ + 1u, 0u);
            for (const Block &b : out.blocks)
                ++out.cellBlocks[size_t(b.iz) * out.cellsX + b.ix + 1u];
            for (size_t c = 1; c < out.cellBlocks.size(); ++c)
                out.cellBlocks[c] += out.cellBlocks[c - 1u];
        }
    } // namespace

    bool parseStage(const uint8_t *d, size_t n, Stage &out)
    {
        if (n < kSection + kSectionHeader || rd32(d) != 64u)
            return false;
        const uint32_t cx = rd32(d + kSection), cz = rd32(d + kSection + 4);
        if (cx < 1u || cx > 1024u || cz < 1u || cz > 1024u)
            return false;
        const size_t points = size_t(cx + 1u) * (cz + 1u);
        const uint16_t ntex = uint16_t(rd32(d + kSection + 0x10) & 0xFFFFu), nuv = uint16_t(rd32(d + kSection + 0x10) >> 16);
        const size_t p0 = kSection + kSectionHeader, t0 = p0 + points * kPoint, u0 = t0 + ntex * kTexture,
                     end = u0 + nuv * kUv;
        const uint32_t firstSection = rd32(d + 4);
        if (end > n || (firstSection && end > firstSection) || ntex == 0u || nuv == 0u)
            return false;
        out = Stage{};
        out.cellsX = cx;
        out.cellsZ = cz;
        out.points.resize(points);
        for (size_t k = 0; k < points; ++k)
        {
            const uint8_t *r = d + p0 + k * kPoint;
            Point &p = out.points[k];
            p.height = rdf(r);
            p.textures = rd32(r + 4);
            p.uvEntries = rd32(r + 8);
            p.word12 = rd32(r + 12);
            std::memcpy(p.rgb, r + 16, 3);
            std::memcpy(p.alpha, r + 20, 4);
        }
        for (size_t k = 0; k < ntex; ++k)
        {
            const uint8_t *r = d + t0 + k * kTexture;
            Texture t;
            t.image = int32_t(rd32(r));
            t.flags = int32_t(rd32(r + 4));
            t.x0 = int32_t(rd32(r + 8));
            t.z0 = int32_t(rd32(r + 12));
            t.repeatX = int32_t(rd32(r + 16));
            t.repeatZ = int32_t(rd32(r + 20));
            t.kx = int32_t(rd32(r + 24));
            t.kz = int32_t(rd32(r + 28));
            t.stepU = rdf(r + 32);
            t.stepV = rdf(r + 36);
            if (t.image < 0 || t.image > 255)
                return false;
            out.textures.push_back(t);
        }
        for (size_t k = 0; k < nuv; ++k)
        {
            std::array<std::array<float, 2>, 4> e;
            for (int c = 0; c < 4; ++c)
                e[size_t(c)] = {rdf(d + u0 + k * kUv + size_t(c) * 8), rdf(d + u0 + k * kUv + size_t(c) * 8 + 4)};
            out.uvs.push_back(e);
        }
        out.section.assign(d + kSection, d + end);
        if (firstSection)
            parseBlocks(d, n, out);
        return true;
    }

    RunStart runStart(const Texture &t, int px, int pz, bool atZero)
    {
        RunStart r;
        if (atZero)
            return r;
        px -= t.x0;
        pz -= t.z0;
        if (!(t.flags & 2))
        {
            r.u = float(wrap(px, t.repeatX, t.kx)) * t.stepU;
            r.v = float(wrap(pz, t.repeatZ, t.kz)) * t.stepV;
            r.du = t.stepU;
        }
        else
        {
            r.u = float(wrap(pz, t.repeatX, t.kz)) * t.stepU;
            r.v = float(wrap(px, t.repeatZ, t.kx)) * t.stepV;
            r.dv = t.stepV;
        }
        return r;
    }

    int cellLayers(const Stage &s, uint32_t ix, uint32_t iz, Layer out[2])
    {
        const uint32_t w = s.at(ix, iz).textures;
        out[0] = {w & 0x7Fu, (w & 0x800u) != 0};
        if (!(w >> 31))
            return 1;
        out[1] = {w >> 16 & 0x7Fu, (w & 0x8000000u) != 0};
        return 2;
    }

    std::array<float, 2> cellUv(const Stage &s, uint32_t ix, uint32_t iz, int layer, int corner)
    {
        Layer l[2];
        const int n = cellLayers(s, ix, iz, l);
        if (layer >= n || l[layer].texture >= s.textures.size())
            return {0.0f, 0.0f};
        const RunStart r = runStart(s.textures[l[layer].texture], int(ix), int(iz), l[layer].atZero);
        const uint32_t e = s.at(ix, iz).uvEntries >> (16 * layer) & 0x3FFFu;
        if (e >= s.uvs.size())
            return {r.u, r.v};
        return {r.u + s.uvs[e][size_t(corner)][0], r.v + s.uvs[e][size_t(corner)][1]};
    }

    bool matches(const Stage &s, const Sample *samples, size_t count)
    {
        if (!count)
            return false;
        for (size_t i = 0; i < count; ++i)
        {
            const Sample &p = samples[i];
            const float fx = p.x / kSpacing, fz = p.z / kSpacing;
            if (!(fx >= 0.0f && fz >= 0.0f) || fx != std::floor(fx) || fz != std::floor(fz))
                return false;
            const uint32_t ix = uint32_t(fx), iz = uint32_t(fz);
            if (ix >= s.width() || iz >= s.depth())
                return false;
            const Point &g = s.at(ix, iz);
            // heights only: the game changes some points' colour (and word +12) after loading (issue 133 work log)
            if (g.height != p.height)
                return false;
        }
        return true;
    }

    bool readImages(const uint8_t *ram, size_t ramSize, const Stage &s, std::vector<ImageRegs> &out)
    {
        out.clear();
        auto inRam = [&](uint32_t a, size_t n) { return (a & 0x1FFFFFFFu) + n <= ramSize; };
        if (!ram || !inRam(kUsImageTable, 8))
            return false;
        const uint32_t table = rd32(ram + kUsImageTable) & 0x1FFFFFFFu, section = rd32(ram + kUsGroundSection) & 0x1FFFFFFFu;
        // the section in game memory must be this stage's: header and the first row of points
        const size_t check = std::min(s.section.size(), kSectionHeader + size_t(s.width()) * kPoint);
        if (!inRam(section, check) || std::memcmp(ram + section, s.section.data(), check) != 0)
            return false;
        int32_t images = 0;
        for (const Texture &t : s.textures)
            images = std::max(images, t.image + 1);
        if (!inRam(table, size_t(images) * 0x40u))
            return false;
        out.resize(size_t(images));
        for (int32_t i = 0; i < images; ++i)
        {
            ImageRegs &r = out[size_t(i)];
            for (int k = 0; k < 4; ++k)
            {
                const uint8_t *e = ram + table + size_t(i) * 0x40u + size_t(k) * 16u;
                const uint64_t value = rd64(e), reg = rd64(e + 8) & 0xFFu;
                if (reg == 0x06u || reg == 0x07u) { r.tex0 = value; r.ok = true; }
                else if (reg == 0x14u || reg == 0x15u) r.tex1 = value;
                else if (reg == 0x08u || reg == 0x09u) r.clamp = value;
                else if (reg == 0x34u || reg == 0x35u) r.miptbp1 = value;
            }
        }
        return true;
    }

    namespace
    {
        // what cell (ix, iz) shows at its corner (0-3: (x,z), (x,z+1), (x+1,z), (x+1,z+1)): two textures and their
        // strengths (adding up to 1); false: nothing draws the cell
        bool cellOf(const Stage &s, uint32_t ix, uint32_t iz, int corner, uint32_t tex[2], float w[2])
    {
        if (s.gridCell(ix, iz))
        {
            Layer l[2];
            const int n = cellLayers(s, ix, iz, l);
            const float a = n == 2 ? std::min(float(s.at(ix, iz).alpha[corner]) / 128.0f, 1.0f) : 0.0f;
            tex[0] = l[0].texture; w[0] = 1.0f - a;
            tex[1] = n == 2 ? l[1].texture : l[0].texture; w[1] = a;
            return true;
        }
        const size_t cell = size_t(iz) * s.cellsX + ix;
        if (s.cellBlocks[cell] >= s.cellBlocks[cell + 1u]) return false;
        const Block &b = s.blocks[s.cellBlocks[cell]];
        const float a = b.layers == 2 && b.cellQuad ? std::min(float(b.points[size_t(corner)].rgba[3]) / 128.0f, 1.0f) : 0.0f;
        tex[0] = b.textures[0]; w[0] = 1.0f - a;
        tex[1] = b.layers == 2 ? b.textures[1] : b.textures[0]; w[1] = a;
        return true;
    }
    }

    // Issue 146
    uint32_t pointWeights(const Stage &s, std::vector<float> &out)
    {
        uint32_t count = uint32_t(s.textures.size());
        for (uint32_t iz = 0; iz < s.cellsZ; ++iz)
            for (uint32_t ix = 0; ix < s.cellsX; ++ix)
            {
                uint32_t tex[2];
                float w[2];
                if (cellOf(s, ix, iz, 0, tex, w)) count = std::max({count, tex[0] + 1u, tex[1] + 1u});
            }
        const uint32_t W = s.width(), D = s.depth();
        out.assign(size_t(W) * D * count, 0.0f);
        if (!count) return 0;
        std::vector<uint8_t> have(size_t(W) * D, 0);
        for (uint32_t pz = 0; pz < D; ++pz)
            for (uint32_t px = 0; px < W; ++px)
            {
                float *o = &out[(size_t(pz) * W + px) * count];
                int cells = 0;
                for (int q = 0; q < 4; ++q)
                {
                    const int ix = int(px) - 1 + (q & 1), iz = int(pz) - 1 + (q >> 1);
                    if (ix < 0 || iz < 0 || ix >= int(s.cellsX) || iz >= int(s.cellsZ)) continue;
                    // this point as the cell's corner: (x,z), (x,z+1), (x+1,z), (x+1,z+1)
                    const int corner = (int(px) - ix) * 2 + (int(pz) - iz);
                    uint32_t tex[2];
                    float w[2];
                    if (!cellOf(s, uint32_t(ix), uint32_t(iz), corner, tex, w)) continue;
                    o[tex[0]] += w[0];
                    o[tex[1]] += w[1];
                    ++cells;
                }
                for (uint32_t t = 0; cells && t < count; ++t) o[t] /= float(cells);
                have[size_t(pz) * W + px] = cells ? 1 : 0;
            }
        // points with no cell around them: the average of the neighbours that have weights, outwards
        for (bool again = true; again;)
        {
            again = false;
            std::vector<std::pair<size_t, std::vector<float>>> fill;
            for (uint32_t pz = 0; pz < D; ++pz)
                for (uint32_t px = 0; px < W; ++px)
                {
                    if (have[size_t(pz) * W + px]) continue;
                    std::vector<float> sum(count, 0.0f);
                    int n = 0;
                    for (int dz = -1; dz <= 1; ++dz)
                        for (int dx = -1; dx <= 1; ++dx)
                        {
                            const int x = int(px) + dx, z = int(pz) + dz;
                            if (x < 0 || z < 0 || x >= int(W) || z >= int(D) || !have[size_t(z) * W + size_t(x)]) continue;
                            for (uint32_t t = 0; t < count; ++t) sum[t] += out[(size_t(z) * W + size_t(x)) * count + t];
                            ++n;
                        }
                    if (!n) continue;
                    for (float &v : sum) v /= float(n);
                    fill.emplace_back(size_t(pz) * W + px, std::move(sum));
                }
            for (auto &[i, v] : fill)
            {
                std::copy(v.begin(), v.end(), &out[i * count]);
                have[i] = 1;
                again = true;
            }
        }
        for (size_t i = 0; i < have.size(); ++i)
            if (!have[i]) out[i * count] = 1.0f;   // a stage with no cell at all
        return count;
    }

    namespace
    {
        // a fixed value noise in [-1, 1], smooth, the same on every PC (integer hash, no library)
        float latticeNoise(int x, int z, uint32_t seed)
        {
            uint32_t h = uint32_t(x) * 0x8DA6B343u ^ uint32_t(z) * 0xD8163841u ^ seed * 0xCB1AB31Fu;
            h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
            return float(h & 0xFFFFu) / 32767.5f - 1.0f;
        }
        float valueNoise(float x, float z, uint32_t seed)
        {
            const float fx = std::floor(x), fz = std::floor(z);
            const int ix = int(fx), iz = int(fz);
            float tx = x - fx, tz = z - fz;
            tx = tx * tx * (3.0f - 2.0f * tx);
            tz = tz * tz * (3.0f - 2.0f * tz);
            const float a = latticeNoise(ix, iz, seed), b = latticeNoise(ix + 1, iz, seed);
            const float c = latticeNoise(ix, iz + 1, seed), d = latticeNoise(ix + 1, iz + 1, seed);
            return (a + (b - a) * tx) + ((c + (d - c) * tx) - (a + (b - a) * tx)) * tz;
        }
    }

    void buildWeightMap(const Stage &s, WeightMap &out)
    {
        out = WeightMap{};
        std::vector<float> pw;
        const uint32_t count = pointWeights(s, pw);
        if (!count || !s.cellsX || !s.cellsZ) return;
        // The weights on a lattice of half cells, so that a single cell keeps its own texture at its centre:
        // grid points (even, even: pointWeights), cell centres (odd, odd: the cell's own textures, the second by its
        // corners' mean strength) and edge middles (the mean of the one or two cells at the edge, each by the mean
        // strength of its two corners there). A node no cell touches takes the mean of the grid points next to it.
        const int W = int(s.cellsX) * 2 + 1, D = int(s.cellsZ) * 2 + 1;
        {
            const size_t gw = s.width();
            std::vector<float> lat(size_t(W) * size_t(D) * count, 0.0f);
            auto cellAt = [&](int ix, int iz, std::initializer_list<int> corners, float *o) -> bool
            {
                if (ix < 0 || iz < 0 || ix >= int(s.cellsX) || iz >= int(s.cellsZ)) return false;
                bool any = false;
                for (int c : corners)
                {
                    uint32_t tex[2];
                    float cw[2];
                    if (!cellOf(s, uint32_t(ix), uint32_t(iz), c, tex, cw)) return false;
                    o[tex[0]] += cw[0] / float(corners.size());
                    o[tex[1]] += cw[1] / float(corners.size());
                    any = true;
                }
                return any;
            };
            std::vector<float> tmp(count);
            for (int j = 0; j < D; ++j)
                for (int i = 0; i < W; ++i)
                {
                    float *o = &lat[(size_t(j) * size_t(W) + size_t(i)) * count];
                    const int cx = i / 2, cz = j / 2;
                    int cells = 0;
                    if (!(i & 1) && !(j & 1))
                    {
                        std::copy_n(&pw[(size_t(cz) * gw + size_t(cx)) * count], count, o);
                        continue;
                    }
                    if ((i & 1) && (j & 1))
                        cells += cellAt(cx, cz, {0, 1, 2, 3}, o) ? 1 : 0;
                    else if (i & 1)   // the middle of an edge along x: the cells above and below it
                    {
                        std::fill(tmp.begin(), tmp.end(), 0.0f);
                        if (cellAt(cx, cz - 1, {1, 3}, tmp.data())) { ++cells; for (uint32_t t = 0; t < count; ++t) o[t] += tmp[t]; }
                        std::fill(tmp.begin(), tmp.end(), 0.0f);
                        if (cellAt(cx, cz, {0, 2}, tmp.data())) { ++cells; for (uint32_t t = 0; t < count; ++t) o[t] += tmp[t]; }
                    }
                    else              // along z: the cells left and right of it
                    {
                        std::fill(tmp.begin(), tmp.end(), 0.0f);
                        if (cellAt(cx - 1, cz, {2, 3}, tmp.data())) { ++cells; for (uint32_t t = 0; t < count; ++t) o[t] += tmp[t]; }
                        std::fill(tmp.begin(), tmp.end(), 0.0f);
                        if (cellAt(cx, cz, {0, 1}, tmp.data())) { ++cells; for (uint32_t t = 0; t < count; ++t) o[t] += tmp[t]; }
                    }
                    if (cells)
                    {
                        for (uint32_t t = 0; t < count; ++t) o[t] /= float(cells);
                        continue;
                    }
                    int n = 0;
                    for (int dz = 0; dz <= (j & 1); ++dz)
                        for (int dx = 0; dx <= (i & 1); ++dx, ++n)
                            for (uint32_t t = 0; t < count; ++t) o[t] += pw[(size_t(cz + dz) * gw + size_t(cx + dx)) * count + t];
                    for (uint32_t t = 0; t < count; ++t) o[t] /= float(n);
                }
            pw.swap(lat);
        }
        out.textures = count;
        out.layers = (count + 3u) / 4u;
        out.width = s.cellsX * kWeightTexels;
        out.height = s.cellsZ * kWeightTexels;
        out.rgba.assign(size_t(out.layers) * out.height * out.width * 4u, 0);
        // the push aside: up to about 0.2 cells, features a cell and a half wide, with a finer part on top
        constexpr float kPush = 0.2f, kWide = 1.0f / 1.5f, kFine = 1.0f / 0.6f;
        std::vector<float> w(count);
        std::vector<int> q(count);
        for (uint32_t tz = 0; tz < out.height; ++tz)
            for (uint32_t tx = 0; tx < out.width; ++tx)
            {
                // the texel's centre in cells
                float gx = (float(tx) + 0.5f) / float(kWeightTexels), gz = (float(tz) + 0.5f) / float(kWeightTexels);
                const float px = gx + kPush * (0.75f * valueNoise(gx * kWide, gz * kWide, 1u) + 0.25f * valueNoise(gx * kFine, gz * kFine, 2u));
                const float pz = gz + kPush * (0.75f * valueNoise(gx * kWide, gz * kWide, 3u) + 0.25f * valueNoise(gx * kFine, gz * kFine, 4u));
                const float lx = px * 2.0f, lz = pz * 2.0f;   // in half cells
                const float fx = std::floor(lx), fz = std::floor(lz);
                const float ux = lx - fx, uz = lz - fz;
                auto spline = [](float u, float b[4]) {
                    const float v = 1.0f - u;
                    b[0] = v * v * v / 6.0f;
                    b[1] = (3.0f * u * u * u - 6.0f * u * u + 4.0f) / 6.0f;
                    b[2] = (3.0f * v * v * v - 6.0f * v * v + 4.0f) / 6.0f;
                    b[3] = u * u * u / 6.0f;
                };
                float bx[4], bz[4];
                spline(ux, bx);
                spline(uz, bz);
                std::fill(w.begin(), w.end(), 0.0f);
                for (int j = 0; j < 4; ++j)
                    for (int i = 0; i < 4; ++i)
                    {
                        const int x = std::clamp(int(fx) - 1 + i, 0, W - 1), z = std::clamp(int(fz) - 1 + j, 0, D - 1);
                        const float k = bx[i] * bz[j];
                        const float *p = &pw[(size_t(z) * size_t(W) + size_t(x)) * count];
                        for (uint32_t t = 0; t < count; ++t) w[t] += k * p[t];
                    }
                // to bytes that add up to 255: rounded down, the rest to the largest remainders
                int sum = 0;
                float total = 0.0f;
                for (float v : w) total += v;
                for (uint32_t t = 0; t < count; ++t)
                {
                    w[t] = w[t] / total * 255.0f;
                    q[t] = int(w[t]);
                    sum += q[t];
                }
                for (; sum < 255; ++sum)
                {
                    uint32_t best = 0;
                    for (uint32_t t = 1; t < count; ++t)
                        if (w[t] - float(q[t]) > w[best] - float(q[best])) best = t;
                    ++q[best];
                }
                for (uint32_t t = 0; t < count; ++t)
                    out.rgba[((size_t(t / 4u) * out.height + tz) * out.width + tx) * 4u + t % 4u] = uint8_t(q[t]);
            }
    }

    void buildMesh(const Stage &s, Mesh &out)
    {
        out = Mesh{};
        const uint32_t C = Mesh::kChunkCells;
        auto pos = [&](uint32_t x, uint32_t z, float dy, MeshVertex &v) {
            v.pos[0] = float(x) * kSpacing;
            v.pos[1] = s.at(x, z).height + dy;
            v.pos[2] = float(z) * kSpacing;
            std::memcpy(v.rgba, s.at(x, z).rgb, 3);
        };
        // Issue 144: normals where blocks are. A block's point has the normal of the triangles that meet at its
        // exact position: the blocks' own, and those of the grid cells around it when it lies at the grid's height.
        // Grid points next to a cell the grid does not draw get theirs the same way (the grid's heights under blocks
        // are not the ground's).
        std::map<std::array<float, 3>, std::array<float, 3>> blockNormals;
        std::vector<uint8_t> nearBlock(s.points.size(), 0);   // grid points with a non-grid cell around them
        if (!s.cellBlocks.empty())
        {
            auto addTri = [&](const float *a, const float *b, const float *c, int only) {
                const float u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
                float nrm[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
                if (nrm[1] > 0.0f) { nrm[0] = -nrm[0]; nrm[1] = -nrm[1]; nrm[2] = -nrm[2]; }   // up = -y
                const float *pts[3] = {a, b, c};
                for (int i = 0; i < 3; ++i)
                {
                    if (only >= 0 && i != only) continue;
                    auto &acc = blockNormals[{pts[i][0], pts[i][1], pts[i][2]}];
                    for (int r = 0; r < 3; ++r) acc[size_t(r)] += nrm[r];
                }
            };
            for (const Block &b : s.blocks)
                for (size_t i = 0; i + 2 < b.points.size(); ++i)
                    addTri(b.points[i].pos, b.points[i + 1].pos, b.points[i + 2].pos, -1);
            for (uint32_t z = 0; z < s.cellsZ; ++z)
                for (uint32_t x = 0; x < s.cellsX; ++x)
                    if (!s.gridCell(x, z))
                        for (uint32_t c = 0; c < 4; ++c)
                            nearBlock[size_t(z + (c & 1u)) * s.width() + x + (c >> 1)] = 1;
            for (uint32_t z = 0; z < s.cellsZ; ++z)
                for (uint32_t x = 0; x < s.cellsX; ++x)
                {
                    if (!s.gridCell(x, z)) continue;
                    const uint32_t px[4] = {x, x, x + 1u, x + 1u}, pz[4] = {z, z + 1u, z, z + 1u};
                    float q[4][3];
                    bool any = false;
                    for (int c = 0; c < 4; ++c)
                    {
                        q[c][0] = float(px[c]) * kSpacing; q[c][1] = s.at(px[c], pz[c]).height; q[c][2] = float(pz[c]) * kSpacing;
                        any = any || nearBlock[size_t(pz[c]) * s.width() + px[c]];
                    }
                    if (!any) continue;
                    const int tri[2][3] = {{0, 1, 2}, {2, 1, 3}};
                    for (const auto &t : tri)
                        for (int i = 0; i < 3; ++i)
                            if (nearBlock[size_t(pz[t[i]]) * s.width() + px[t[i]]])
                                addTri(q[t[0]], q[t[1]], q[t[2]], i);
                }
        }
        auto ownNormal = [&](MeshVertex &v) {
            const auto it = blockNormals.find({v.pos[0], v.pos[1], v.pos[2]});
            if (it == blockNormals.end()) return;
            const auto &a = it->second;
            const float len = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
            if (len <= 0.0f) return;
            for (int r = 0; r < 3; ++r) v.normal[r] = a[size_t(r)] / len;
            v.flags |= 2u;
        };
        for (uint32_t cz0 = 0; cz0 < s.cellsZ; cz0 += C)
            for (uint32_t cx0 = 0; cx0 < s.cellsX; cx0 += C)
            {
                Chunk ch;
                ch.ix = cx0 / C;
                ch.iz = cz0 / C;
                ch.minY = 1e30f;
                ch.maxY = -1e30f;
                const uint32_t cx1 = std::min(cx0 + C, s.cellsX), cz1 = std::min(cz0 + C, s.cellsZ);
                // the largest height error of levels 1 and 2 along the chunk's edges (against every grid point)
                float error = 0.0f;
                for (uint32_t step : {2u, 4u})
                {
                    auto edge = [&](bool alongX, uint32_t fixed, uint32_t from, uint32_t to) {
                        for (uint32_t a = from; a < to; a += step)
                        {
                            const uint32_t b = std::min(a + step, to);
                            const float ha = alongX ? s.at(a, fixed).height : s.at(fixed, a).height;
                            const float hb = alongX ? s.at(b, fixed).height : s.at(fixed, b).height;
                            for (uint32_t k = a; k <= b; ++k)
                            {
                                const float t = b > a ? float(k - a) / float(b - a) : 0.0f;
                                const float h = alongX ? s.at(k, fixed).height : s.at(fixed, k).height;
                                error = std::max(error, std::fabs(ha + t * (hb - ha) - h));
                            }
                        }
                    };
                    edge(true, cz0, cx0, cx1);
                    edge(true, cz1, cx0, cx1);
                    edge(false, cx0, cz0, cz1);
                    edge(false, cx1, cz0, cz1);
                }
                ch.skirt = 2.0f * error + Mesh::kSkirtMargin;
                for (int level = 0; level < 3; ++level)
                {
                    const uint32_t levelStep = 1u << level;
                    ChunkLevel &L = ch.levels[size_t(level)];
                    L.firstVertex = uint32_t(out.vertices.size());
                    // blocks of step x step cells, grouped by their layers
                    // (edge + 1, textures, layers): the ground's groups first, then each edge's skirts
                    std::map<std::tuple<int, uint32_t, uint32_t, int, uint32_t>, std::vector<uint32_t>> groups;   // (.., the other texture)
                    // (issue 144: the same for a block's one-cell quad) The other texture of the cell with corners
                    // cxs/czs and first-layer texture `own`, and each corner's share of it in 1/128; ~0u: none.
                    auto borderShare = [&](const uint32_t cxs[4], const uint32_t czs[4], uint32_t own, uint8_t share[4]) -> uint32_t
                    {
                        uint32_t otherTex = ~0u;
                        for (int c = 0; c < 4; ++c) share[c] = 0;
                        {
                        uint32_t cornerTex[4][4];
                        std::vector<uint32_t> others;
                        for (int c = 0; c < 4; ++c)
                            for (int q = 0; q < 4; ++q)
                            {
                                const int nx = int(cxs[c]) - 1 + (q & 1), nz = int(czs[c]) - 1 + (q >> 1);
                                uint32_t t = ~0u;   // outside the stage: no cell (the shares are of the cells there are)
                                if (nx >= 0 && nz >= 0 && nx < int(s.cellsX) && nz < int(s.cellsZ) && !s.gridCell(uint32_t(nx), uint32_t(nz)))
                                {   // issue 144: a block cell's first texture (none: no cell there)
                                    const size_t cell = size_t(nz) * s.cellsX + size_t(nx);
                                    if (s.cellBlocks[cell] < s.cellBlocks[cell + 1u]) t = s.blocks[s.cellBlocks[cell]].textures[0];
                                }
                                else if (nx >= 0 && nz >= 0 && nx < int(s.cellsX) && nz < int(s.cellsZ))
                                {
                                    Layer nl[2];
                                    cellLayers(s, uint32_t(nx), uint32_t(nz), nl);
                                    t = nl[0].texture;
                                }
                                cornerTex[c][q] = t;
                                if (t != ~0u && t != own && std::find(others.begin(), others.end(), t) == others.end()) others.push_back(t);
                            }
                        std::sort(others.begin(), others.end());
                        float best = 0.0f;
                        for (const uint32_t other : others)
                        {
                            float sum = 0.0f, w[4];
                            for (int c = 0; c < 4; ++c)
                            {
                                const float cells = float(4 - std::count(std::begin(cornerTex[c]), std::end(cornerTex[c]), ~0u));
                                w[c] = float(std::count(std::begin(cornerTex[c]), std::end(cornerTex[c]), other)) / cells;
                                sum += w[c];
                            }
                            if (sum <= best) continue;
                            best = sum;
                            otherTex = other;
                            for (int c = 0; c < 4; ++c) share[c] = uint8_t(std::lround(128.0f * w[c]));
                        }
                    }
                        return otherTex;
                    };
                    // a block of step x step grid cells (bx, bz)-(ex, ez)
                    auto emitGrid = [&](uint32_t bx, uint32_t bz, uint32_t ex, uint32_t ez, uint32_t step)
                        {
                            Layer l[2];
                            const int n = cellLayers(s, bx, bz, l);
                            // corners: (bx,bz), (bx,ez), (ex,bz), (ex,ez); each from the cell that owns that corner
                            const uint32_t cxs[4] = {bx, bx, ex, ex}, czs[4] = {bz, ez, bz, ez};
                            const uint32_t ocx[4] = {bx, bx, ex - 1u, ex - 1u}, ocz[4] = {bz, ez - 1u, bz, ez - 1u};
                            const uint32_t base = uint32_t(out.vertices.size());
                            for (int c = 0; c < 4; ++c)
                            {
                                MeshVertex v{};
                                pos(cxs[c], czs[c], 0.0f, v);
                                if (nearBlock[size_t(czs[c]) * s.width() + cxs[c]]) ownNormal(v);
                                v.rgba[3] = n == 2 ? s.at(ocx[c], ocz[c]).alpha[c] : 128u;
                                for (int layer = 0; layer < 2; ++layer)
                                {
                                    if (layer >= n) { v.uv[layer][0] = v.uv[layer][1] = 0.0f; continue; }
                                    // the block's own cell's run, extended over the block's cells
                                    const auto c0 = cellUv(s, bx, bz, layer, 0), c1 = cellUv(s, bx, bz, layer, 1),
                                               c2 = cellUv(s, bx, bz, layer, 2);
                                    const float dx = float(cxs[c] - bx), dz = float(czs[c] - bz);
                                    if (step == 1u)
                                    {
                                        const auto e = cellUv(s, bx, bz, layer, c);
                                        v.uv[layer][0] = e[0];
                                        v.uv[layer][1] = e[1];
                                    }
                                    else
                                    {
                                        v.uv[layer][0] = c0[0] + dx * (c2[0] - c0[0]) + dz * (c1[0] - c0[0]);
                                        v.uv[layer][1] = c0[1] + dx * (c2[1] - c0[1]) + dz * (c1[1] - c0[1]);
                                    }
                                }
                                ch.minY = std::min(ch.minY, v.pos[1]);
                                ch.maxY = std::max(ch.maxY, v.pos[1] + ch.skirt);
                                out.vertices.push_back(v);
                            }
                            // Issue 141 (borders): a cell next to cells with another first-layer texture names the
                            // one with the largest share (the lowest number of equals) and its corners carry that
                            // texture's share of the up to four cells around the corner, so both sides of a cell
                            // edge mix the same. Level 0 only.
                            uint32_t otherTex = ~0u;
                            if (step == 1u && level == 0)
                            {
                                uint8_t share[4];
                                otherTex = borderShare(cxs, czs, l[0].texture, share);
                                for (int c = 0; c < 4; ++c) out.vertices[base + uint32_t(c)].share = share[c];
                            }
                            auto &idx = groups[{0, l[0].texture, n == 2 ? l[1].texture : 0u, n, otherTex}];
                            // the game's strip order (x,z), (x,z+1), (x+1,z), (x+1,z+1): diagonal (x,z+1)-(x+1,z)
                            for (uint32_t k : {0u, 1u, 2u, 2u, 1u, 3u})
                                idx.push_back(base + k);
                            // skirts on the chunk's edges: the edge's two top vertices and copies hanging below
                            auto skirt = [&](int edge, uint32_t a, uint32_t b) {
                                auto &sidx = groups[{edge + 1, l[0].texture, n == 2 ? l[1].texture : 0u, n, ~0u}];
                                const uint32_t s0 = uint32_t(out.vertices.size());
                                for (uint32_t k : {a, b})
                                {
                                    MeshVertex v = out.vertices[base + k];
                                    v.pos[1] += ch.skirt;
                                    out.vertices.push_back(v);
                                }
                                for (uint32_t k : {base + a, base + b, s0, s0, base + b, s0 + 1u})
                                    sidx.push_back(k);
                            };
                            if (bz == cz0) skirt(0, 0u, 2u);
                            if (ez == cz1) skirt(1, 1u, 3u);
                            if (bx == cx0) skirt(2, 0u, 1u);
                            if (ex == cx1) skirt(3, 2u, 3u);
                        };
                    // Issue 144: a cell's blocks, each run of the strip as quads of four own points (the pattern of
                    // a grid cell: 0 1 2, 2 1 3), a last odd triangle as a quad with its third point twice
                    auto emitBlocks = [&](uint32_t x, uint32_t z)
                        {
                            const size_t cell = size_t(z) * s.cellsX + x;
                            for (uint32_t bi = s.cellBlocks[cell]; bi < s.cellBlocks[cell + 1u]; ++bi)
                            {
                                const Block &b = s.blocks[bi];
                                // a one-cell quad mixes with its neighbours as a grid cell does (level 0, issue 141)
                                uint8_t share[4] = {};
                                uint32_t otherTex = ~0u;
                                if (b.cellQuad && level == 0)
                                {
                                    const uint32_t cxs[4] = {x, x, x + 1u, x + 1u}, czs[4] = {z, z + 1u, z, z + 1u};
                                    otherTex = borderShare(cxs, czs, b.textures[0], share);
                                }
                                auto &idx = groups[{0, b.textures[0], b.layers == 2 ? b.textures[1] : 0u, b.layers, otherTex}];
                                for (size_t i = 0; i + 2 < b.points.size(); i += 2)
                                {
                                    const uint32_t base = uint32_t(out.vertices.size());
                                    for (size_t c = 0; c < 4; ++c)
                                    {
                                        const BlockPoint &q = b.points[std::min(i + c, b.points.size() - 1u)];
                                        MeshVertex v{};
                                        std::memcpy(v.pos, q.pos, sizeof(v.pos));
                                        std::memcpy(v.uv, q.uv, sizeof(v.uv));
                                        std::memcpy(v.rgba, q.rgba, sizeof(v.rgba));
                                        v.flags = 1u;
                                        v.share = share[c];
                                        ownNormal(v);
                                        ch.minY = std::min(ch.minY, v.pos[1]);
                                        ch.maxY = std::max(ch.maxY, v.pos[1] + ch.skirt);
                                        out.vertices.push_back(v);
                                    }
                                    for (uint32_t k : {0u, 1u, 2u, 2u, 1u, 3u})
                                        idx.push_back(base + k);
                                    if (!b.cellQuad) continue;
                                    auto skirt = [&](int edge, uint32_t a, uint32_t c) {
                                        auto &sidx = groups[{edge + 1, b.textures[0], b.layers == 2 ? b.textures[1] : 0u, b.layers, ~0u}];
                                        const uint32_t s0 = uint32_t(out.vertices.size());
                                        for (uint32_t k : {a, c})
                                        {
                                            MeshVertex v = out.vertices[base + k];
                                            v.pos[1] += Mesh::kSkirtMargin;
                                            out.vertices.push_back(v);
                                        }
                                        for (uint32_t k : {base + a, base + c, s0, s0, base + c, s0 + 1u})
                                            sidx.push_back(k);
                                    };
                                    if (z == cz0) skirt(0, 0u, 2u);
                                    if (z + 1u == cz1) skirt(1, 1u, 3u);
                                    if (x == cx0) skirt(2, 0u, 1u);
                                    if (x + 1u == cx1) skirt(3, 2u, 3u);
                                }
                            }
                        };
                    for (uint32_t bz = cz0; bz < cz1; bz += levelStep)
                        for (uint32_t bx = cx0; bx < cx1; bx += levelStep)
                        {
                            const uint32_t ex = std::min(bx + levelStep, cx1), ez = std::min(bz + levelStep, cz1);
                            bool plain = true;
                            for (uint32_t z = bz; z < ez; ++z)
                                for (uint32_t x = bx; x < ex; ++x)
                                    plain = plain && s.gridCell(x, z);
                            if (plain) emitGrid(bx, bz, ex, ez, levelStep);
                            // a coarse block with cells the grid does not draw: cell by cell; blocks wherever they
                            // are filed (one over two cells is filed under its first, which the grid may draw)
                            for (uint32_t z = bz; z < ez; ++z)
                                for (uint32_t x = bx; x < ex; ++x)
                                {
                                    if (!plain && s.gridCell(x, z)) emitGrid(x, z, x + 1u, z + 1u, 1u);
                                    if (!s.cellBlocks.empty()) emitBlocks(x, z);
                                }
                        }
                    for (auto &[key, idx] : groups)
                    {
                        MeshGroup g;
                        g.edge = std::get<0>(key) - 1;
                        g.other = std::get<4>(key);
                        g.textures[0] = std::get<1>(key);
                        g.textures[1] = std::get<2>(key);
                        g.layers = std::get<3>(key);
                        g.firstIndex = uint32_t(out.indices.size());
                        g.indexCount = uint32_t(idx.size());
                        out.indices.insert(out.indices.end(), idx.begin(), idx.end());
                        L.groups.push_back(g);
                    }
                    L.vertexCount = uint32_t(out.vertices.size()) - L.firstVertex;
                }
                out.chunks.push_back(std::move(ch));
            }
    }

    bool StageIndex::load(const std::string &gameFolder)
    {
        const std::filesystem::path dir(gameFolder);
        const auto idxFile = readFile(dir / "LINKDATA.IDX");
        const auto idx = menu::parseLinkIndex(idxFile.data(), idxFile.size());
        if (idx.empty())
            return false;
        std::ifstream bin(dir / "LINKDATA.BIN", std::ios::binary);
        if (!bin)
            return false;
        std::vector<uint8_t> raw, data;
        for (size_t i = 0; i < idx.size(); ++i)
        {
            if (idx[i].size < kSection + kSectionHeader || idx[i].size > (64u << 20))
                continue;
            uint8_t head[4];
            bin.seekg(std::streamoff(idx[i].offset()));
            if (!bin.read(reinterpret_cast<char *>(head), 4))
            {
                bin.clear();
                continue;
            }
            const bool packed = std::memcmp(head, "LZP2", 4) == 0;
            if (!packed && rd32(head) != 64u)
                continue;
            raw.resize(idx[i].size);
            bin.seekg(std::streamoff(idx[i].offset()));
            if (!bin.read(reinterpret_cast<char *>(raw.data()), std::streamsize(raw.size())))
            {
                bin.clear();
                continue;
            }
            const std::vector<uint8_t> *d = &raw;
            if (packed)
            {
                if (!menu::unpackLzp2(raw.data(), raw.size(), data))
                    continue;
                d = &data;
            }
            Stage s;
            if (parseStage(d->data(), d->size(), s))
            {
                s.entry = int(i);
                m_stages.push_back(std::move(s));
            }
        }
        return !m_stages.empty();
    }

    const Stage *StageIndex::identify(const Sample *samples, size_t count, int *matching, int hintEntry) const
    {
        const Stage *found = nullptr, *hinted = nullptr;
        int n = 0;
        for (const Stage &s : m_stages)
            if (matches(s, samples, count))
            {
                found = &s;
                if (s.entry == hintEntry) hinted = &s;
                ++n;
            }
        if (matching)
            *matching = n;
        if (n > 1)
            return hinted;   // two or more alike: the game's own stage among them, else not this patch
        return n == 1 ? found : nullptr;
    }

    const Stage *StageIndex::byEntry(int entry) const
    {
        for (const Stage &s : m_stages)
            if (s.entry == entry) return &s;
        return nullptr;
    }

    int entryOfStage(int stage) { return stage >= 0 && stage < 73 ? 2068 + 2 * stage : -1; }

    // ---- run time ----
    namespace
    {
        struct State
        {
            std::mutex lock;
            StageIndex index;
            std::atomic<bool> loaded{false};
            const uint8_t *ram = nullptr;
            size_t ramSize = 0;
            Current current;
            uint32_t skip = 0;              // patches to wait after a failed search
            uint64_t imageMismatches = 0;
        };
        State &state()
        {
            static State s;
            return s;
        }
        uint32_t tbp(uint64_t tex0) { return uint32_t(tex0 & 0x3FFFu); }
    } // namespace

    void startLoading(const std::string &gameFolder, const uint8_t *ram, size_t ramSize)
    {
        State &st = state();
        st.ram = ram;
        st.ramSize = ramSize;
        std::thread([gameFolder] {
            const auto t0 = std::chrono::steady_clock::now();
            StageIndex index;
            const bool ok = index.load(gameFolder);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            State &s = state();
            {
                std::lock_guard<std::mutex> g(s.lock);
                s.index = std::move(index);
            }
            s.loaded = ok;
            std::printf("[stage] index: %zu stage files from LINKDATA (%.0f ms)%s\n", s.index.stages().size(), ms,
                        ok ? "" : ": none, the game's ground stays");
        }).detach();
    }

    // The runtime's copy (issue 133 M2): stage-space vertices with normals, each group's textures as the game's GS
    // registers. None (the game's ground stays) when an image of the stage is not known.
    std::shared_ptr<const ps2x::native::StageGround> toRuntime(const Stage &s, const Mesh &mesh, const std::vector<ImageRegs> &images)
    {
        auto out = std::make_shared<ps2x::native::StageGround>();
        out->entry = s.entry;
        out->textureTex0.resize(s.textures.size());   // issue 131: floor texture number -> the image's TEX0
        for (size_t n = 0; n < s.textures.size(); ++n)
        {
            const uint32_t img = uint32_t(s.textures[n].image);
            out->textureTex0[n] = img < images.size() && images[img].ok ? images[img].tex0 : 0;
        }
        out->vertices.resize(mesh.vertices.size());
        const auto height = [&](int ix, int iz) {
            ix = std::clamp(ix, 0, int(s.cellsX));
            iz = std::clamp(iz, 0, int(s.cellsZ));
            return s.at(uint32_t(ix), uint32_t(iz)).height;
        };
        for (size_t i = 0; i < mesh.vertices.size(); ++i)
        {
            const MeshVertex &m = mesh.vertices[i];
            ps2x::native::StageGroundVertex &v = out->vertices[i];
            std::memcpy(v.pos, m.pos, sizeof(v.pos));
            std::memcpy(v.uv, m.uv, sizeof(v.uv));
            std::memcpy(v.rgba, m.rgba, sizeof(v.rgba));
            v.share = float(m.share) / 128.0f;
            // y down: the up side has a negative y; normal (dh/dx, -1, dh/dz) from the grid's heights around the point
            const int ix = int(std::lround(m.pos[0] / kSpacing)), iz = int(std::lround(m.pos[2] / kSpacing));
            const float hx = (height(ix + 1, iz) - height(ix - 1, iz)) / (2.0f * kSpacing);
            const float hz = (height(ix, iz + 1) - height(ix, iz - 1)) / (2.0f * kSpacing);
            const float len = std::sqrt(hx * hx + 1.0f + hz * hz);
            v.normal[0] = hx / len; v.normal[1] = -1.0f / len; v.normal[2] = hz / len;
            if (m.flags & 2u) std::memcpy(v.normal, m.normal, sizeof(v.normal));   // issue 144
            if (m.flags & 1u) continue;                                             // a block's point: its own height
            // a skirt's lower point (below its grid point): only 20 deep, as the edges are stitched (the skirt covers
            // the rounding where a fine edge meets a coarse one)
            if (m.pos[1] != height(ix, iz))
                v.pos[1] = height(ix, iz) + Mesh::kSkirtMargin;
        }
        out->gridW = s.width();
        out->gridD = s.depth();
        out->spacing = kSpacing;
        {   // issue 146: the weight map
            WeightMap wm;
            buildWeightMap(s, wm);
            out->weightW = wm.width; out->weightH = wm.height; out->weightLayers = wm.layers; out->weightTextures = wm.textures;
            out->weights = std::move(wm.rgba);
        }
        out->heights.resize(s.points.size());
        for (size_t i = 0; i < s.points.size(); ++i) out->heights[i] = s.points[i].height;
        out->indices = mesh.indices;
        out->chunks.resize(mesh.chunks.size());
        for (size_t c = 0; c < mesh.chunks.size(); ++c)
        {
            const Chunk &from = mesh.chunks[c];
            ps2x::native::StageGroundChunk &to = out->chunks[c];
            const float ext = float(Mesh::kChunkCells) * kSpacing;   // ix, iz count chunks (the last may be smaller)
            const float x0 = float(from.ix) * ext, z0 = float(from.iz) * ext;
            to.ix = int(from.ix); to.iz = int(from.iz);
            to.lo[0] = x0; to.lo[1] = from.minY; to.lo[2] = z0;
            to.hi[0] = std::min(x0 + ext, float(s.cellsX) * kSpacing); to.hi[1] = from.maxY - from.skirt + Mesh::kSkirtMargin;
            to.hi[2] = std::min(z0 + ext, float(s.cellsZ) * kSpacing);
            for (size_t l = 0; l < 3; ++l)
            {
                to.levels[l].firstVertex = from.levels[l].firstVertex;
                to.levels[l].vertexCount = from.levels[l].vertexCount;
                for (const MeshGroup &g : from.levels[l].groups)
                {
                    ps2x::native::StageGroundGroup r;
                    r.layers = g.layers;
                    r.edge = g.edge;
                    if (g.other != ~0u)   // issue 141: the neighbouring texture mixed in (none if the game gave it no image)
                    {
                        const uint32_t img = g.other < s.textures.size() ? uint32_t(s.textures[g.other].image) : ~0u;
                        if (img < images.size() && images[img].ok)
                            r.other = {images[img].tex0, images[img].tex1, images[img].clamp, images[img].miptbp1};
                    }
                    r.firstIndex = g.firstIndex;
                    r.indexCount = g.indexCount;
                    for (int k = 0; k < g.layers; ++k)
                    {
                        const uint32_t img = g.textures[k] < s.textures.size() ? uint32_t(s.textures[g.textures[k]].image) : ~0u;
                        if (img >= images.size() || !images[img].ok)
                            return nullptr;
                        r.regs[k] = {images[img].tex0, images[img].tex1, images[img].clamp, images[img].miptbp1};
                    }
                    to.levels[l].groups.push_back(r);
                }
            }
        }
        return out;
    }

    void observe(const Sample *samples, size_t count, const uint64_t *tex0, int layers)
    {
        State &st = state();
        if (!st.loaded.load(std::memory_order_acquire) || !count)
            return;
        std::lock_guard<std::mutex> g(st.lock);
        Current &cur = st.current;
        // issue 131: the game's stage number (the fog step's, each battle frame) tells twin stage files apart
        const int hint = entryOfStage(ps2x::native::Scene::skyStage());
        bool search = !cur.stage || !matches(*cur.stage, samples, count);
        if (!search && hint >= 0 && cur.stage->entry != hint)
        {
            const Stage *h = st.index.byEntry(hint);   // the twin of the stage played before
            search = h && matches(*h, samples, count);
        }
        if (search)
        {
            if (st.skip)
            {
                --st.skip;
                return;
            }
            const auto t0 = std::chrono::steady_clock::now();
            int matching = 0;
            const Stage *s = st.index.identify(samples, count, &matching, hint);
            if (!s)
            {
                if (matching > 1)
                    return;   // a patch that fits several stages: wait for one that tells them apart
                if (cur.stage)
                    std::printf("[stage] left entry %d: this ground matches no stage file\n", cur.stage->entry);
                cur = Current{};
                ps2x::native::setStageGround(nullptr);
                dw5xl::stage_objects::stageFound(-1);   // issue 136 M2
                st.skip = 200;
                return;
            }
            Current next;
            next.stage = s;
            auto mesh = std::make_shared<Mesh>();
            buildMesh(*s, *mesh);
            next.mesh = mesh;
            const bool images = readImages(st.ram, st.ramSize, *s, next.images);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[stage] found entry %d: grid %ux%u, %zu textures, %zu UV entries; images %s; mesh %zu chunks, "
                        "%zu vertices, %zu indices (%.1f ms)\n",
                        s->entry, s->cellsX, s->cellsZ, s->textures.size(), s->uvs.size(),
                        images ? "read" : "NOT read (another program or stage in memory)", mesh->chunks.size(),
                        mesh->vertices.size(), mesh->indices.size(), ms);
            if (images)
                for (size_t i = 0; i < next.images.size(); ++i)
                    std::printf("[stage]   image %zu: TEX0 %016llx (TBP %#x)\n", i,
                                static_cast<unsigned long long>(next.images[i].tex0), tbp(next.images[i].tex0));
            cur = std::move(next);
            ps2x::native::setStageGround(images ? toRuntime(*cur.stage, *cur.mesh, cur.images) : nullptr);
            if (images) dw5xl::stage_objects::stageFound(cur.stage->entry);   // issue 136 M2: its objects (read on a thread)
        }
        // the patch's first strip: its layers' TEX0 must be the image table's
        const Stage &s = *cur.stage;
        const uint32_t ix = uint32_t(samples[0].x / kSpacing), iz = uint32_t(samples[0].z / kSpacing);
        Layer l[2];
        const int n = cellLayers(s, ix, iz, l);
        bool same = n == layers && !cur.images.empty();
        for (int k = 0; same && k < n; ++k)
        {
            const uint32_t img = l[k].texture < s.textures.size() ? uint32_t(s.textures[l[k].texture].image) : ~0u;
            same = img < cur.images.size() && cur.images[img].ok && tbp(cur.images[img].tex0) == tbp(tex0[k]);
        }
        if (!same)
        {
            const bool images = readImages(st.ram, st.ramSize, s, cur.images);   // read again: the game may have loaded them since
            ps2x::native::setStageGround(images ? toRuntime(s, *cur.mesh, cur.images) : nullptr);
            if (++st.imageMismatches == 1u)
                std::printf("[stage] entry %d: a patch's TEX0 (TBP %#x) is not the image table's: table read again\n",
                            s.entry, tbp(tex0[0]));
        }
    }

    Current current()
    {
        State &st = state();
        std::lock_guard<std::mutex> g(st.lock);
        return st.current;
    }
} // namespace dw5xl::stage_ground
