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
                    const uint32_t step = 1u << level;
                    ChunkLevel &L = ch.levels[size_t(level)];
                    L.firstVertex = uint32_t(out.vertices.size());
                    // blocks of step x step cells, grouped by their layers
                    // (edge + 1, textures, layers): the ground's groups first, then each edge's skirts
                    std::map<std::tuple<int, uint32_t, uint32_t, int, uint32_t>, std::vector<uint32_t>> groups;   // (.., the other texture)
                    for (uint32_t bz = cz0; bz < cz1; bz += step)
                        for (uint32_t bx = cx0; bx < cx1; bx += step)
                        {
                            const uint32_t ex = std::min(bx + step, cx1), ez = std::min(bz + step, cz1);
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
                            if (step == 1u)
                            {
                                uint32_t cornerTex[4][4];
                                std::vector<uint32_t> others;
                                for (int c = 0; c < 4; ++c)
                                    for (int q = 0; q < 4; ++q)
                                    {
                                        const int nx = int(cxs[c]) - 1 + (q & 1), nz = int(czs[c]) - 1 + (q >> 1);
                                        uint32_t t = ~0u;   // outside the stage: no cell (the shares are of the cells there are)
                                        if (nx >= 0 && nz >= 0 && nx < int(s.cellsX) && nz < int(s.cellsZ))
                                        {
                                            Layer nl[2];
                                            cellLayers(s, uint32_t(nx), uint32_t(nz), nl);
                                            t = nl[0].texture;
                                        }
                                        cornerTex[c][q] = t;
                                        if (t != ~0u && t != l[0].texture && std::find(others.begin(), others.end(), t) == others.end()) others.push_back(t);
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
                                    for (int c = 0; c < 4; ++c) out.vertices[base + uint32_t(c)].share = uint8_t(std::lround(128.0f * w[c]));
                                }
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
            // a skirt's lower point (below its grid point): only 20 deep, as the edges are stitched (the skirt covers
            // the rounding where a fine edge meets a coarse one)
            if (m.pos[1] != height(ix, iz))
                v.pos[1] = height(ix, iz) + Mesh::kSkirtMargin;
        }
        out->gridW = s.width();
        out->gridD = s.depth();
        out->spacing = kSpacing;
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
