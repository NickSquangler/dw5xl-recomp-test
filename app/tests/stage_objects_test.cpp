// Issue 136 M2 step 1: the stage object reader (app/src/dw5xl_stage_objects.cpp).
//   dw5xl_stage_objects_test                 synthetic stage file (the same as tools/tests/test_stage_objects.py)
//   dw5xl_stage_objects_test disc <game> [entry]   real stage files: one summary line per stage (compare with
//                                            tools/stage_objects.py list; local, needs the player's disc)
#include "dw5xl_stage_objects.h"
#include "runtime/native/native_stage_objects.h"
#include "runtime/native/native_far_ground.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace dw5xl::stage_objects;

namespace
{
    int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

    using Bytes = std::vector<uint8_t>;
    void put32(Bytes &b, uint32_t v) { const uint8_t *p = reinterpret_cast<const uint8_t *>(&v); b.insert(b.end(), p, p + 4); }
    void putf(Bytes &b, float v) { uint32_t w; std::memcpy(&w, &v, 4); put32(b, w); }
    using V3 = std::array<float, 3>;

    constexpr uint32_t kTagStrip = 0x303E4000u, kTagList = 0x303DC000u;

    // an UNPACK of rows of `comps` floats (V2/V3/V4-32) or raw words (V4-32)
    void unpackF(Bytes &b, uint32_t cmd, uint32_t addr, const std::vector<std::vector<float>> &rows)
    {
        put32(b, (cmd << 24) | (uint32_t(rows.size()) << 16) | 0x8000u | addr);
        for (const auto &r : rows) for (float f : r) putf(b, f);
    }
    void unpackW(Bytes &b, uint32_t addr, const std::vector<std::array<uint32_t, 4>> &rows)
    {
        put32(b, (0x6Cu << 24) | (uint32_t(rows.size()) << 16) | 0x8000u | addr);
        for (const auto &r : rows) for (uint32_t w : r) put32(b, w);
    }
    struct BatchIn { uint32_t tag; std::vector<V3> pos; std::vector<V3> normals; };
    Bytes level(const std::vector<std::pair<uint32_t, std::vector<BatchIn>>> &groups)
    {
        Bytes out;
        for (const auto &[texture, bs] : groups)
        {
            Bytes body;
            unpackW(body, 0, {{uint32_t(bs.size()), 0, 0, 0}});
            uint32_t a = 1;
            for (const BatchIn &bi : bs)
            {
                const uint32_t n = uint32_t(bi.pos.size());
                unpackW(body, a, {{n | 0x8000u, bi.tag, 0x412u, 0}});
                ++a;
                std::vector<std::vector<float>> rows;
                for (const V3 &p : bi.pos) rows.push_back({p[0], p[1], p[2]});
                unpackF(body, 0x68, a, rows);
                a += n;
                if (!bi.normals.empty())
                {
                    rows.clear();
                    for (const V3 &p : bi.normals) rows.push_back({p[0], p[1], p[2]});
                    unpackF(body, 0x68, a, rows);
                    a += n;
                }
                unpackF(body, 0x6C, a, std::vector<std::vector<float>>(n, {64.0f, 128.0f, 32.0f, 128.0f}));
                a += n;
                rows.clear();
                for (uint32_t i = 0; i < n; ++i) rows.push_back({float(i) * 0.25f, 0.5f});
                unpackF(body, 0x64, a, rows);
                a += n;
            }
            put32(body, 0x14000000u);   // MSCAL
            while (body.size() % 16) body.push_back(0);
            put32(out, uint32_t(16 + body.size()));
            put32(out, texture);
            put32(out, 1);
            put32(out, 0);
            out.insert(out.end(), body.begin(), body.end());
        }
        return out;
    }
    struct PartIn { uint32_t model; float rot[3][3]; V3 pos; };
    Bytes stageFile(const std::vector<Bytes> &models, const std::vector<PartIn> &parts)
    {
        Bytes table, data;
        const uint32_t n = uint32_t(models.size());
        for (const Bytes &lv : models)
        {
            put32(table, n * 0x30u + uint32_t(data.size()));
            put32(table, 0);
            put32(table, 0);
            put32(table, 0);
            for (float f : {-1.f, -1.f, -1.f, 1.f, 1.f, 1.f, 1.f, 1.f}) putf(table, f);
            data.insert(data.end(), lv.begin(), lv.end());
        }
        Bytes secModels = table;
        secModels.insert(secModels.end(), data.begin(), data.end());
        Bytes secObjects;
        const float box[8] = {0, 0, 0, 1, 0, 0, 0, 1};
        for (const PartIn &p : parts)
        {
            for (float f : box) putf(secObjects, f);
            for (uint32_t w : {1u, 0u, 0u, 0u}) put32(secObjects, w);
            for (float f : box) putf(secObjects, f);
            for (int c = 0; c < 3; ++c) { for (int r = 0; r < 3; ++r) putf(secObjects, p.rot[r][c]); putf(secObjects, 0); }
            for (int k = 0; k < 2; ++k) { for (float f : p.pos) putf(secObjects, f); putf(secObjects, 1); }
            for (int k = 0; k < 4; ++k) putf(secObjects, 0);
            for (uint32_t w : {0u, p.model, 0u, 0x80808080u}) put32(secObjects, w);
        }
        secObjects.resize(secObjects.size() + 0x30, 0);
        std::vector<Bytes> sections(12, Bytes(16, 0));
        sections[2] = secModels;
        sections[6] = secObjects;
        Bytes out;
        put32(out, 64);
        uint32_t off = 0x40;
        for (const Bytes &s : sections) { put32(out, off); off += uint32_t(s.size()); }
        out.resize(0x40, 0);
        for (const Bytes &s : sections) out.insert(out.end(), s.begin(), s.end());
        return out;
    }

    void synthetic()
    {
        const std::vector<V3> square = {{0, 0, 0}, {100, 0, 0}, {0, -200, 0}, {100, -200, 0}};
        const std::vector<V3> tri = {{0, 0, 0}, {0, 0, 50}, {0, -50, 0}, {10, 0, 0}, {10, 0, 50}, {10, -50, 0}};
        const Bytes m0 = level({{7, {{kTagStrip, square, {}}}}, {8, {{kTagList, tri, {}}}}});
        const Bytes m1 = level({{9, {{kTagStrip, square, std::vector<V3>(4, {0, 0, 1})}, {kTagStrip, square, {}}}}});
        const Bytes d = stageFile({m0, m1}, {{0, {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {1000, -50, 2000}},
                                             {1, {{0, 0, 1}, {0, 1, 0}, {-1, 0, 0}}, {5, 6, 7}}});
        Objects o;
        CHECK(parse(d.data(), d.size(), o));
        CHECK(o.models.size() == 2);
        CHECK(o.objects.size() == 2);
        CHECK(o.unread == 0);
        if (o.models.size() != 2 || o.objects.size() != 2) return;
        const Level &l0 = o.models[0].levels[0];
        CHECK(l0.vertices.size() == 10);
        CHECK(l0.indices.size() == 12);
        CHECK(l0.groups.size() == 2 && l0.groups[0].texture == 7 && l0.groups[1].texture == 8);
        CHECK(l0.vertices[0].rgba[1] == 128.0f && l0.vertices[1].uv[0] == 0.25f);
        CHECK(o.models[0].levels[1].empty());
        // strip winding as the Python tool: (0 1 2), (2 1 3)
        CHECK(l0.indices[0] == 0 && l0.indices[1] == 1 && l0.indices[2] == 2);
        CHECK(l0.indices[3] == 2 && l0.indices[4] == 1 && l0.indices[5] == 3);
        const Level &l1 = o.models[1].levels[0];
        CHECK(l1.vertices.size() == 8);
        CHECK(l1.groups.size() == 2 && l1.groups[0].lit && !l1.groups[1].lit);
        CHECK(o.objects[0].parts[0].model == 0);
        CHECK(o.objects[0].parts[0].pos[0] == 1000.0f && o.objects[0].parts[0].pos[2] == 2000.0f);
        CHECK(o.objects[1].parts[0].rot[0][2] == 1.0f && o.objects[1].parts[0].rot[2][0] == -1.0f);
        // the shape's name depends on the positions only: the same as the Python tool's FNV-1a
        uint64_t h = 0xcbf29ce484222325ull;
        for (const Vertex &v : l0.vertices)
            for (int k = 0; k < 3; ++k)
            {
                uint8_t b[4];
                std::memcpy(b, &v.pos[k], 4);
                for (uint8_t x : b) h = (h ^ x) * 0x100000001b3ull;
            }
        CHECK(o.models[0].geometry == h);
        CHECK(o.models[0].geometry != o.models[1].geometry);
        // not a stage file
        const uint8_t junk[64] = {1};
        CHECK(!parse(junk, sizeof(junk), o));
    }

    // only: one entry (and its models), -1 all, -2 every model of every stage as "entry index shape near far"
    int disc(const std::string &game, int only)
    {
        int stages = 0;
        for (int e = 2066; e <= 2212; e += 2)
        {
            if (only >= 0 && e != only) continue;
            const bool models = only == -2;
            std::vector<uint8_t> d;
            Objects o;
            if (!readEntry(game, e, d) || !parse(d.data(), d.size(), o))
                continue;
            size_t parts = 0, placed = 0, tris = 0;
            for (const Object &ob : o.objects)
                for (const Part &p : ob.parts) { ++parts; if (p.model < o.models.size()) ++placed; }
            for (const Model &m : o.models) tris += m.levels[0].indices.size() / 3;
            uint64_t sig = 0xcbf29ce484222325ull;
            for (const Model &m : o.models) sig = (sig ^ m.geometry) * 0x100000001b3ull;
            if (models)
            {
                for (size_t i = 0; i < o.models.size(); ++i)
                    std::printf("%d %zu %016llx %zu %zu\n", e, i, (unsigned long long)o.models[i].geometry,
                                o.models[i].levels[0].indices.size() / 3, o.models[i].levels[1].indices.size() / 3);
                ++stages;
                continue;
            }
            std::printf("%d: models %zu objects %zu parts %zu placed %zu nearTriangles %zu unread %zu shapes %016llx\n", e,
                        o.models.size(), o.objects.size(), parts, placed, tris, o.unread, (unsigned long long)sig);
            {
                // M2: the renderer's copy (no image table here: groups unknown)
                auto rt = toRuntime(o, {});
                size_t idx = 0;
                if (rt)
                    for (const auto &in : rt->instances)
                        for (uint32_t pi : rt->models[in.model].pieces[0]) idx += rt->pieces[pi].indexCount;
                std::printf("%d: runtime instances %zu pieces %zu groups %zu vertices %zu runKeys %zu placedNearTriangles %zu\n", e,
                            rt ? rt->instances.size() : 0, rt ? rt->pieces.size() : 0, rt ? rt->groups.size() : 0,
                            rt ? rt->vertices.size() / ps2x::native::kObjectVertexFloats : 0, rt ? rt->runKeys.size() : 0, idx / 3);
            }
            {
                // issue 140: the far view's own file (entry stage + 445), handed over as data
                std::vector<uint8_t> fd;
                FarView far;
                const int fe = farViewEntry(e);
                const bool ok = readEntry(game, fe, fd) && parseFarView(fd.data(), fd.size(), far);
                auto fg = ok ? toFarGround(far, fe, e) : nullptr;
                CHECK(fg != nullptr);
                if (fg)
                {
                    CHECK(fg->tim2.size() > 16u);
                    CHECK(fg->gridNx > 0u && fg->heights.size() == size_t(fg->gridNx + 1) * (fg->gridNz + 1));
                    CHECK(fg->boundsMax[0] > fg->boundsMin[0] && fg->boundsMax[2] > fg->boundsMin[2]);
                    std::printf("%d: far entry %d triangles %zu/%zu/%zu runKeys %zu/%zu/%zu picture %zu grid %ux%u cell %.0f x %.0f..%.0f y %.0f..%.0f z %.0f..%.0f\n",
                                e, fe, far.parts[0].indices.size() / 3, far.parts[1].indices.size() / 3, far.parts[2].indices.size() / 3,
                                fg->runKeys[0].size(), fg->runKeys[1].size(), fg->runKeys[2].size(), fg->tim2.size(), fg->gridNx, fg->gridNz,
                                fg->gridCell, fg->boundsMin[0], fg->boundsMax[0], fg->boundsMin[1], fg->boundsMax[1], fg->boundsMin[2], fg->boundsMax[2]);
                }
            }
            if (only >= 0)
                for (size_t i = 0; i < o.models.size(); ++i)
                    std::printf("  model %zu %016llx near %zu far %zu\n", i, (unsigned long long)o.models[i].geometry,
                                o.models[i].levels[0].indices.size() / 3, o.models[i].levels[1].indices.size() / 3);
            ++stages;
        }
        if (only != -2) std::printf("%d stage files\n", stages);
        return stages ? 0 : 1;
    }
} // namespace

// DW5XL-DEBUG issue 136: every model's run keys (model level key), to match against captured runs
static int keys(const std::string &game, int entry)
{
    std::vector<uint8_t> d;
    dw5xl::stage_objects::Objects o;
    if (!dw5xl::stage_objects::readEntry(game, entry, d) || !dw5xl::stage_objects::parse(d.data(), d.size(), o)) return 1;
    std::vector<int> dynamicUse(o.models.size(), 0), staticUse(o.models.size(), 0);
    for (const auto &ob : o.objects)
        for (const auto &p : ob.parts)
            if (p.model < o.models.size()) (dw5xl::stage_objects::isDynamicKind(ob.kind) ? dynamicUse : staticUse)[p.model]++;
    for (size_t m = 0; m < o.models.size(); ++m)
        for (int l = 0; l < 2; ++l)
            for (uint64_t k : o.models[m].levels[l].runKeys)
                std::printf("%zu %d %016llx static %d dynamic %d\n", m, l, (unsigned long long)k, staticUse[m], dynamicUse[m]);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc >= 5 && std::string(argv[1]) == "keys")
        return keys(argv[2], std::atoi(argv[3]));
    if (argc >= 3 && std::string(argv[1]) == "disc")
        return disc(argv[2], argc >= 4 ? (std::string(argv[3]) == "models" ? -2 : std::atoi(argv[3])) : -1);
    synthetic();
    std::printf(g_fail ? "stage_objects: %d FAILED\n" : "stage_objects: PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
