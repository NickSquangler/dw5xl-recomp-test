// Issue 136 (stage objects from the disc), M2 step 1: see dw5xl_stage_objects.h.
#include "dw5xl_stage_objects.h"
#include "dw5xl_menu_assets.h"
#include "dw5xl_stage_ground.h"
#include "runtime/native/native_stage_objects.h"
#include "runtime/native/native_far_ground.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace dw5xl::stage_objects
{
    namespace
    {
        uint32_t rd32(const uint8_t *p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
        float rdf(const uint8_t *p) { float v; std::memcpy(&v, p, 4); return v; }
        float asFloat(uint32_t w) { float v; std::memcpy(&v, &w, 4); return v; }

        constexpr size_t kModelEntry = 0x30, kRecordHead = 0x30, kPart = 0x90;
        constexpr int kSections = 12;

        // VU memory: 1024 qwords of raw words
        using Memory = std::array<std::array<uint32_t, 4>, 1024>;

        // One UNPACK's data into memory; returns its byte size (rounded to words), 0 when it does not fit.
        size_t unpack(const uint8_t *d, size_t avail, uint32_t cmd, uint32_t num, uint32_t imm, int cl, int wl, Memory &mem)
        {
            const int vn = int((cmd >> 2) & 3), vl = int(cmd & 3), comps = vn + 1;
            const bool usn = (imm & 0x4000u) != 0;
            const uint32_t addr = imm & 0x3FFu;
            size_t size;
            if (vl == 3)
                size = size_t(2) * num;
            else
                size = size_t(4 >> vl) * size_t(comps) * num;
            const size_t rounded = (size + 3) / 4 * 4;
            if (rounded > avail)
                return 0;
            for (uint32_t i = 0; i < num; ++i)
            {
                const uint32_t q = addr + (cl >= wl ? i : (i / uint32_t(wl)) * uint32_t(cl) + i % uint32_t(wl));
                auto &slot = mem[q & 0x3FFu];
                if (vl == 3)
                {
                    uint16_t h;
                    std::memcpy(&h, d + 2 * i, 2);
                    slot = {uint32_t(h & 31) << 3, uint32_t((h >> 5) & 31) << 3, uint32_t((h >> 10) & 31) << 3, uint32_t(h >> 15) << 7};
                    continue;
                }
                const int width = 4 >> vl;
                for (int c = 0; c < comps; ++c)
                {
                    const uint8_t *p = d + (size_t(i) * size_t(comps) + size_t(c)) * size_t(width);
                    uint32_t v;
                    if (width == 4) v = rd32(p);
                    else if (width == 2) { uint16_t h; std::memcpy(&h, p, 2); v = usn ? uint32_t(h) : uint32_t(int32_t(int16_t(h))); }
                    else v = usn ? uint32_t(*p) : uint32_t(int32_t(int8_t(*p)));
                    slot[size_t(c)] = v;
                }
            }
            return rounded;
        }

        // The program's input at the buffer start -> triangles appended to the level (texture number `texture`).
        void readBatches(const Memory &mem, uint32_t texture, Level &out)
        {
            const uint32_t count = mem[0][0];
            if (count == 0 || count > 64)
                return;
            {
                // the run's key as the runtime's decoder makes it (decodeWorldBatch: Batch::modelKey)
                const uint32_t n0 = mem[1][0] & 0x7FFFu;
                uint64_t key = 0xcbf29ce484222325ull;
                for (uint32_t i = 0; i < std::min<uint32_t>(n0, 4u); ++i)
                    for (int k = 0; k < 3; ++k) key = (key ^ mem[2 + i][size_t(k)]) * 0x100000001b3ull;
                bool lit = n0 != 0 && 2 + 2 * n0 <= 1024;
                for (uint32_t i = 0; i < n0 && lit; ++i)
                {
                    const float x = asFloat(mem[2 + n0 + i][0]), y = asFloat(mem[2 + n0 + i][1]), z = asFloat(mem[2 + n0 + i][2]);
                    lit = std::fabs(std::sqrt(x * x + y * y + z * z) - 1.0f) < 0.02f;
                }
                const uint64_t kind = lit ? 2u : 3u;   // ps2x::native::Kind::Building, Kind::Prop
                out.runKeys.push_back((key ^ kind) * 0x100000001b3ull | 1u);
                out.runFnv.push_back(key);
            }
            uint32_t p = 1;
            for (uint32_t b = 0; b < count; ++b)
            {
                const uint64_t tag = uint64_t(mem[p][0]) | uint64_t(mem[p][1]) << 32;
                const uint32_t n = uint32_t(tag & 0x7FFFu);
                const uint32_t prim = (tag >> 46) & 1u ? uint32_t((tag >> 47) & 7u) : 4u;
                ++p;
                if (n == 0 || n > 1024 || p + 3 * n > 1024)
                    return;
                bool lit = true;
                for (uint32_t i = 0; i < n && lit; ++i)
                {
                    const float x = asFloat(mem[p + n + i][0]), y = asFloat(mem[p + n + i][1]), z = asFloat(mem[p + n + i][2]);
                    lit = std::fabs(std::sqrt(x * x + y * y + z * z) - 1.0f) < 0.02f;
                }
                const uint32_t col = p + (lit ? 2 * n : n), uv = col + n;
                if (uv + n > 1024)
                    return;
                const uint32_t base = uint32_t(out.vertices.size());
                std::vector<Vertex> vs(n);
                for (uint32_t i = 0; i < n; ++i)
                {
                    Vertex &v = vs[i];
                    for (int k = 0; k < 3; ++k) v.pos[k] = asFloat(mem[p + i][size_t(k)]);
                    for (int k = 0; k < 4; ++k) v.rgba[k] = asFloat(mem[col + i][size_t(k)]);
                    v.uv[0] = asFloat(mem[uv + i][0]);
                    v.uv[1] = asFloat(mem[uv + i][1]);
                    if (lit)
                        for (int k = 0; k < 3; ++k) v.normal[k] = asFloat(mem[p + n + i][size_t(k)]);
                }
                out.vertices.insert(out.vertices.end(), vs.begin(), vs.end());
                auto same = [&](uint32_t a, uint32_t b2) { return std::memcmp(vs[a].pos, vs[b2].pos, sizeof(vs[a].pos)) == 0; };
                auto add = [&](uint32_t a, uint32_t b2, uint32_t c) {
                    if (same(a, b2) || same(b2, c) || same(a, c)) return;   // strips repeat points to turn
                    if (out.groups.empty() || out.groups.back().texture != texture || out.groups.back().lit != lit ||
                        out.groups.back().firstIndex + out.groups.back().indexCount != out.indices.size())
                        out.groups.push_back(Group{texture, uint32_t(out.indices.size()), 0, lit});
                    out.indices.insert(out.indices.end(), {base + a, base + b2, base + c});
                    out.groups.back().indexCount += 3;
                };
                if (prim == 3)
                    for (uint32_t i = 0; i + 2 < n; i += 3) add(i, i + 1, i + 2);
                else if (prim == 5)
                    for (uint32_t i = 1; i + 1 < n; ++i) add(0, i, i + 1);
                else
                    for (uint32_t i = 0; i + 2 < n; ++i)
                        if (i % 2 == 0) add(i, i + 1, i + 2);
                        else add(i + 1, i, i + 2);
                p = uv + n;
            }
        }
    } // namespace

    bool parseLevel(const uint8_t *d, size_t size, Level &out)
    {
        out = Level{};
        static Memory mem;   // large: not on the stack (callers are one thread at a time: the loader)
        for (auto &q : mem) q = {0, 0, 0, 0};
        int cl = 1, wl = 1;
        uint32_t texture = 0, left = 0;
        size_t k = 0;
        while (k + 4 <= size)
        {
            if (left == 0)
            {
                k = (k + 15) / 16 * 16;
                if (k + 16 > size)
                    break;
                texture = rd32(d + k + 4);
                left = rd32(d + k + 8);
                if (left == 0 || left > 1024 || rd32(d + k + 12) != 0)
                    break;
                k += 16;
                continue;
            }
            const uint32_t w = rd32(d + k);
            const uint32_t cmd = (w >> 24) & 0x7Fu, num = (w >> 16) & 0xFFu, imm = w & 0xFFFFu;
            k += 4;
            if ((cmd & 0x60u) == 0x60u)
            {
                const size_t n = unpack(d + k, size - k, cmd, num ? num : 256u, imm, cl, wl, mem);
                if (!n)
                    return false;
                k += n;
            }
            else if (cmd == 0x01u) { cl = int(imm & 0xFFu); wl = int((imm >> 8) & 0xFFu); if (!wl) wl = 1; }
            else if (cmd == 0x14u || cmd == 0x15u || cmd == 0x17u) { readBatches(mem, texture, out); --left; }
            else if (cmd == 0x20u) k += 4;
            else if (cmd == 0x30u || cmd == 0x31u) k += 16;
            else if (cmd == 0x4Au) k += size_t(8) * (num ? num : 256u);
            else if (cmd == 0x50u || cmd == 0x51u) k += size_t(16) * (imm ? imm : 65536u);
        }
        return true;
    }

    bool parse(const uint8_t *d, size_t size, Objects &out)
    {
        out = Objects{};
        if (size < 4 + 4 * kSections || rd32(d) != 64u)
            return false;
        std::array<size_t, kSections + 1> offs{};
        for (int k = 0; k < kSections; ++k)
        {
            offs[size_t(k)] = rd32(d + 4 + 4 * k);
            if (offs[size_t(k)] > size || (k && offs[size_t(k)] < offs[size_t(k - 1)]))
                return false;
        }
        offs[kSections] = size;
        out.imageTableEntries = uint32_t((offs[2] - offs[1]) / 0x40);
        // models
        const size_t s2 = offs[2], s3 = offs[3];
        const uint32_t first = s3 > s2 + 4 ? rd32(d + s2) : 0;
        const uint32_t count = first && first % kModelEntry == 0 && s2 + first <= s3 ? uint32_t(first / kModelEntry) : 0;
        std::vector<size_t> starts{s3};
        for (uint32_t i = 0; i < count; ++i)
            for (int l = 0; l < 2; ++l)
                if (const uint32_t o = rd32(d + s2 + i * kModelEntry + size_t(l) * 4)) starts.push_back(s2 + o);
        std::sort(starts.begin(), starts.end());
        out.models.resize(count);
        for (uint32_t i = 0; i < count; ++i)
        {
            Model &m = out.models[i];
            const uint8_t *e = d + s2 + i * kModelEntry;
            for (int k = 0; k < 3; ++k)
            {
                m.boxMin[k] = rdf(e + 0x10 + 4 * k);
                m.boxMax[k] = rdf(e + 0x20 + 4 * k);
            }
            for (int l = 0; l < 2; ++l)
            {
                const uint32_t o = rd32(e + size_t(l) * 4);
                if (!o || s2 + o >= s3)
                    continue;
                const size_t a = s2 + o;
                const size_t b = *std::upper_bound(starts.begin(), starts.end(), a);
                parseLevel(d + a, b - a, m.levels[l]);
            }
            uint64_t h = 0xcbf29ce484222325ull;
            for (const Vertex &v : m.levels[0].vertices)
                for (int k = 0; k < 3; ++k)
                {
                    uint32_t bits;
                    std::memcpy(&bits, &v.pos[k], 4);
                    for (int byte = 0; byte < 4; ++byte) h = (h ^ ((bits >> (8 * byte)) & 0xFFu)) * 0x100000001b3ull;
                }
            m.geometry = h;
        }
        // objects
        size_t o = offs[6];
        const size_t end = offs[7];
        while (o + kRecordHead <= end)
        {
            const uint32_t n = rd32(d + o + 0x20), kind = rd32(d + o + 0x24);
            if (n == 0)
            {
                o += kRecordHead;   // the list's end record
                break;
            }
            if (n > 4096 || o + kRecordHead + n * kPart > end)
                break;
            Object obj;
            obj.kind = kind & 0x7FFFFFFFu;
            obj.flag = (kind >> 31) != 0;
            obj.parts.resize(n);
            for (uint32_t k = 0; k < n; ++k)
            {
                const uint8_t *p = d + o + kRecordHead + k * kPart;
                Part &part = obj.parts[k];
                for (int c = 0; c < 3; ++c)
                    for (int r = 0; r < 3; ++r)
                        part.rot[r][c] = rdf(p + 0x20 + 16 * c + 4 * r);
                for (int r = 0; r < 3; ++r) part.pos[r] = rdf(p + 0x50 + 4 * r);
                part.model = rd32(p + 0x84);
                part.flags = rd32(p + 0x88);
                std::memcpy(part.bytes8c, p + 0x8C, 4);
            }
            out.objects.push_back(std::move(obj));
            o += kRecordHead + n * kPart;
        }
        out.unread = end - o;
        return true;
    }

    bool readEntry(const std::string &gameFolder, int entry, std::vector<uint8_t> &out)
    {
        out.clear();
        const std::filesystem::path dir(gameFolder);
        std::vector<uint8_t> idxFile;
        {
            std::ifstream f(dir / "LINKDATA.IDX", std::ios::binary);
            if (!f) return false;
            idxFile.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        }
        const auto idx = menu::parseLinkIndex(idxFile.data(), idxFile.size());
        if (entry < 0 || size_t(entry) >= idx.size() || idx[size_t(entry)].size > (64u << 20))
            return false;
        std::ifstream bin(dir / "LINKDATA.BIN", std::ios::binary);
        std::vector<uint8_t> raw(idx[size_t(entry)].size);
        bin.seekg(std::streamoff(idx[size_t(entry)].offset()));
        if (!bin || !bin.read(reinterpret_cast<char *>(raw.data()), std::streamsize(raw.size())))
            return false;
        if (raw.size() >= 4 && std::memcmp(raw.data(), "LZP2", 4) == 0)
            return menu::unpackLzp2(raw.data(), raw.size(), out);
        out = std::move(raw);
        return true;
    }

    bool isDynamicKind(uint32_t kind)
    {
        return kind == 1u || kind == 0x1Cu || kind == 0xEu || kind == 0x22u;
    }

    bool readTextureRegs(const uint8_t *ram, size_t ramSize, uint32_t count, std::vector<TextureRegs> &out)
    {
        out.clear();
        auto inRam = [&](uint32_t a, size_t n) { return (a & 0x1FFFFFFFu) + n <= ramSize; };
        const uint32_t at = stage_ground::kUsImageTable;
        if (!ram || !inRam(at, 4)) return false;
        const uint32_t table = rd32(ram + at) & 0x1FFFFFFFu;
        if (!count || !inRam(table, size_t(count) * 0x40u)) return false;
        out.resize(count);
        for (uint32_t i = 0; i < count; ++i)
            for (int k = 0; k < 4; ++k)
            {
                const uint8_t *e = ram + table + size_t(i) * 0x40u + size_t(k) * 16u;
                uint64_t value, reg;
                std::memcpy(&value, e, 8);
                std::memcpy(&reg, e + 8, 8);
                reg &= 0xFFu;
                TextureRegs &r = out[i];
                if (reg == 0x06u || reg == 0x07u) { r.tex0 = value; r.ok = true; }
                else if (reg == 0x14u || reg == 0x15u) r.tex1 = value;
                else if (reg == 0x08u || reg == 0x09u) r.clamp = value;
                else if (reg == 0x34u || reg == 0x35u) r.miptbp1 = value;
            }
        return true;
    }

    std::shared_ptr<const ps2x::native::StageObjects> toRuntime(const Objects &o, const std::vector<TextureRegs> &textures)
    {
        static std::atomic<uint64_t> s_id{0};
        auto out = std::make_shared<ps2x::native::StageObjects>();
        out->entry = o.entry;
        out->id = ++s_id;
        // which models are drawn: placed by a static object, and by no object the game changes
        std::vector<uint8_t> used(o.models.size(), 0), dynamicUse(o.models.size(), 0);
        for (const Object &ob : o.objects)
            for (const Part &p : ob.parts)
                if (p.model < o.models.size()) (isDynamicKind(ob.kind) ? dynamicUse : used)[p.model] = 1;
        std::unordered_map<uint64_t, uint32_t> groupOf;   // (texture number, lit) -> group
        out->models.resize(o.models.size());
        std::vector<uint8_t> drawable(o.models.size(), 0);
        for (size_t mi = 0; mi < o.models.size(); ++mi)
        {
            const Model &m = o.models[mi];
            if (!used[mi] || dynamicUse[mi] || m.levels[0].empty()) continue;
            ps2x::native::StageObjectModel &rm = out->models[mi];
            for (int l = 0; l < 2; ++l)
            {
                const Level &lv = m.levels[l];
                for (const Group &g : lv.groups)
                {
                    const uint64_t gkey = uint64_t(g.texture) << 1 | (g.lit ? 1u : 0u);
                    auto [it, fresh] = groupOf.try_emplace(gkey, uint32_t(out->groups.size()));
                    if (fresh)
                    {
                        ps2x::native::StageObjectGroup grp;
                        grp.lit = g.lit;
                        if (g.texture < textures.size() && textures[g.texture].ok)
                        {
                            const TextureRegs &t = textures[g.texture];
                            grp.tex0 = t.tex0; grp.tex1 = t.tex1; grp.clamp = t.clamp; grp.miptbp1 = t.miptbp1;
                            grp.known = true;
                        }
                        out->groups.push_back(grp);
                    }
                    // the piece: its own vertices (those its triangles use), numbered from 0
                    ps2x::native::StageObjectPiece piece;
                    piece.group = it->second;
                    piece.vertexFirst = uint32_t(out->vertices.size() / ps2x::native::kObjectVertexFloats);
                    piece.indexFirst = uint32_t(out->indices.size());
                    std::unordered_map<uint32_t, uint32_t> local;
                    for (uint32_t k = 0; k < g.indexCount; ++k)
                    {
                        const uint32_t vi = lv.indices[g.firstIndex + k];
                        auto [lt, added] = local.try_emplace(vi, uint32_t(local.size()));
                        if (added)
                        {
                            const Vertex &v = lv.vertices[vi];
                            out->vertices.insert(out->vertices.end(), {v.pos[0], v.pos[1], v.pos[2], v.uv[0], v.uv[1], v.rgba[0],
                                                                       v.rgba[1], v.rgba[2], v.rgba[3], v.normal[0], v.normal[1], v.normal[2]});
                        }
                        out->indices.push_back(lt->second);
                    }
                    piece.vertexCount = uint32_t(local.size());
                    piece.indexCount = g.indexCount;
                    rm.pieces[l].push_back(uint32_t(out->pieces.size()));
                    out->pieces.push_back(piece);
                }
                if (l == 0 || !lv.empty())
                    out->runKeys.insert(out->runKeys.end(), lv.runKeys.begin(), lv.runKeys.end());
            }
            // the near level's sphere (model space)
            float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
            for (const Vertex &v : m.levels[0].vertices)
                for (int k = 0; k < 3; ++k) { lo[k] = std::min(lo[k], v.pos[k]); hi[k] = std::max(hi[k], v.pos[k]); }
            float r2 = 0.0f;
            for (int k = 0; k < 3; ++k) rm.center[k] = 0.5f * (lo[k] + hi[k]);
            for (const Vertex &v : m.levels[0].vertices)
            {
                float d2 = 0.0f;
                for (int k = 0; k < 3; ++k) d2 += (v.pos[k] - rm.center[k]) * (v.pos[k] - rm.center[k]);
                r2 = std::max(r2, d2);
            }
            rm.radius = std::sqrt(r2);
            drawable[mi] = 1;
        }
        for (const Object &ob : o.objects)
        {
            if (isDynamicKind(ob.kind)) continue;
            for (const Part &p : ob.parts)
            {
                if (p.model >= o.models.size() || !drawable[p.model]) continue;
                ps2x::native::StageObjectInstance in;
                in.model = p.model;
                float scale = 0.0f;
                for (int r = 0; r < 3; ++r)
                {
                    for (int c = 0; c < 3; ++c) in.m[r][c] = p.rot[r][c];
                    in.m[r][3] = p.pos[r];
                }
                for (int c = 0; c < 3; ++c)
                    scale = std::max(scale, std::sqrt(p.rot[0][c] * p.rot[0][c] + p.rot[1][c] * p.rot[1][c] + p.rot[2][c] * p.rot[2][c]));
                const auto &rm = out->models[p.model];
                for (int r = 0; r < 3; ++r)
                    in.center[r] = in.m[r][0] * rm.center[0] + in.m[r][1] * rm.center[1] + in.m[r][2] * rm.center[2] + in.m[r][3];
                in.radius = rm.radius * scale;
                out->instances.push_back(in);
            }
        }
        std::sort(out->runKeys.begin(), out->runKeys.end());
        out->runKeys.erase(std::unique(out->runKeys.begin(), out->runKeys.end()), out->runKeys.end());
        if (out->instances.empty()) return nullptr;
        return out;
    }

    bool parseFarView(const uint8_t *d, size_t size, FarView &out)
    {
        out = FarView{};
        if (size < 0x30) return false;
        bool any = false;
        for (int k = 0; k < 3; ++k)
        {
            const uint32_t sec = rd32(d + 4 * size_t(3 + k));
            if (sec == 0 || sec >= size) continue;
            // the section's end: the next nonzero offset above it, else the file's end
            size_t end = size;
            for (int j = 0; j < 12; ++j)
            {
                const uint32_t o = rd32(d + 4 * size_t(j));
                if (o == 0x28282828u) break;
                if (o > sec && o < end) end = o;
            }
            const uint32_t first = sec + rd32(d + sec);   // the group list (FUN_002B1B80)
            if (first <= sec || first >= end) continue;
            if (!parseLevel(d + first, end - first, out.parts[k])) return false;
            any = any || !out.parts[k].empty();
        }
        // section +0: the picture pack (u32 count, then 20 bytes per item: size, offset from the pack, ...); one TIM2
        if (const uint32_t pack = rd32(d); pack && pack + 4 <= size && rd32(d + pack) >= 1 && pack + 24 <= size)
        {
            const uint32_t isize = rd32(d + pack + 4), ioff = rd32(d + pack + 8);
            if (pack + size_t(ioff) + isize <= size && std::memcmp(d + pack + ioff, "TIM2", 4) == 0)
                out.tim2.assign(d + pack + ioff, d + pack + ioff + isize);
        }
        // section +7: the height grid (u32 nx, nz, 2 words, then (nx + 1) x (nz + 1) floats; FUN_002B1F10)
        if (const uint32_t g = rd32(d + 4 * 7); g && g + 16 <= size)
        {
            const uint32_t nx = rd32(d + g), nz = rd32(d + g + 4);
            const size_t count = size_t(nx + 1) * size_t(nz + 1);
            if (nx && nz && nx <= 1024 && nz <= 1024 && g + 16 + count * 4 <= size)
            {
                out.gridNx = nx; out.gridNz = nz;
                out.heights.resize(count);
                std::memcpy(out.heights.data(), d + g + 16, count * 4);
            }
        }
        return any;
    }

    std::shared_ptr<const ps2x::native::FarGround> toFarGround(const FarView &far, int entry, int stageFile)
    {
        static std::atomic<uint64_t> s_id{0};
        constexpr float kScale = 100.0f;   // the far runs' model-to-view = the stage's x 100 (cap1, every run)
        auto out = std::make_shared<ps2x::native::FarGround>();
        out->entry = entry;
        out->stageFile = stageFile;
        out->id = ++s_id;
        for (int k = 0; k < 3; ++k) { out->boundsMin[k] = 1e30f; out->boundsMax[k] = -1e30f; }
        for (uint32_t part = 0; part < 3; ++part)
        {
            const Level &lv = far.parts[part];
            const uint32_t base = uint32_t(out->vertices.size());
            for (const Vertex &v : lv.vertices)
            {
                ps2x::native::FarGround::Vertex o;
                for (int k = 0; k < 3; ++k)
                {
                    o.pos[k] = v.pos[k] * kScale;
                    out->boundsMin[k] = std::min(out->boundsMin[k], o.pos[k]);
                    out->boundsMax[k] = std::max(out->boundsMax[k], o.pos[k]);
                }
                o.uv[0] = v.uv[0]; o.uv[1] = v.uv[1];
                for (int k = 0; k < 4; ++k) o.rgba[k] = v.rgba[k];
                out->vertices.push_back(o);
            }
            for (const Group &g : lv.groups)
            {
                ps2x::native::FarGround::Group og;
                og.part = part;
                og.texture = g.texture;
                og.firstIndex = uint32_t(out->indices.size());
                og.indexCount = g.indexCount;
                for (uint32_t i = 0; i < g.indexCount; ++i) out->indices.push_back(base + lv.indices[g.firstIndex + i]);
                out->groups.push_back(og);
            }
            for (uint64_t fnv : lv.runFnv) out->runKeys[part].push_back((fnv ^ 1u) * 0x100000001b3ull | 1u);   // Kind::Terrain
            std::sort(out->runKeys[part].begin(), out->runKeys[part].end());
            out->runKeys[part].erase(std::unique(out->runKeys[part].begin(), out->runKeys[part].end()), out->runKeys[part].end());
        }
        if (out->indices.empty()) return nullptr;
        out->tim2 = far.tim2;
        out->gridNx = far.gridNx;
        out->gridNz = far.gridNz;
        out->gridCell = 25.0f * kScale;   // (FUN_002B1F10: 1/25 per cell in file units)
        out->heights.reserve(far.heights.size());
        for (float h : far.heights) out->heights.push_back(h * kScale);
        return out;
    }

    namespace
    {
        struct LoadState
        {
            std::mutex lock;
            std::string folder;
            const uint8_t *ram = nullptr;
            size_t ramSize = 0;
            int entry = -1;
            std::atomic<uint64_t> generation{0};
        };
        LoadState &loadState() { static LoadState s; return s; }
    } // namespace

    void startLoading(const std::string &gameFolder, const uint8_t *ram, size_t ramSize)
    {
        LoadState &st = loadState();
        std::lock_guard<std::mutex> g(st.lock);
        st.folder = gameFolder;
        st.ram = ram;
        st.ramSize = ramSize;
    }

    void stageFound(int entry)
    {
        LoadState &st = loadState();
        std::string folder;
        const uint8_t *ram;
        size_t ramSize;
        {
            std::lock_guard<std::mutex> g(st.lock);
            if (entry == st.entry) return;
            st.entry = entry;
            folder = st.folder;
            ram = st.ram;
            ramSize = st.ramSize;
        }
        const uint64_t generation = ++st.generation;
        ps2x::native::setStageObjects(nullptr);
        ps2x::native::setStageFarGround(nullptr);
        if (entry < 0 || folder.empty()) return;
        // the image table is read now (the stage's images are loaded: issue 133 has just checked them), the file on a thread
        std::thread([=, &st]() mutable {
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<uint8_t> data;
            Objects objs;
            if (!readEntry(folder, entry, data) || !parse(data.data(), data.size(), objs))
            {
                std::printf("[stage:objects] entry %d: not read\n", entry);
                return;
            }
            objs.entry = entry;
            std::vector<TextureRegs> regs;
            const bool images = readTextureRegs(ram, ramSize, objs.imageTableEntries, regs);
            auto rt = images ? toRuntime(objs, regs) : nullptr;
            if (st.generation.load() != generation) return;   // another stage since
            size_t known = 0;
            for (const TextureRegs &r : regs) known += r.ok ? 1u : 0u;
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[stage:objects] entry %d: %zu models, %zu objects; textures %zu/%u known; %s (%.0f ms)\n", entry, objs.models.size(),
                        objs.objects.size(), known, objs.imageTableEntries,
                        rt ? "drawn" : images ? "nothing to draw" : "image table NOT read", ms);
            if (rt)
                std::printf("[stage:objects] entry %d: %zu placements, %zu pieces, %zu groups, %zu vertices, %zu indices, %zu run keys\n", entry,
                            rt->instances.size(), rt->pieces.size(), rt->groups.size(), rt->vertices.size() / ps2x::native::kObjectVertexFloats,
                            rt->indices.size(), rt->runKeys.size());
            ps2x::native::setStageObjects(rt);
            // issue 140: the far view's own file, handed to the ground pipeline as data (native_far_ground.h)
            std::vector<uint8_t> farData;
            FarView far;
            const int fe = farViewEntry(entry);
            if (readEntry(folder, fe, farData) && parseFarView(farData.data(), farData.size(), far))
            {
                auto fg = toFarGround(far, fe, entry);
                if (st.generation.load() != generation) return;
                if (fg)
                    std::printf("[stage:farview] entry %d (stage file %d): parts %zu/%zu/%zu triangles, picture %zu bytes, grid %ux%u\n", fe, entry,
                                far.parts[0].indices.size() / 3, far.parts[1].indices.size() / 3, far.parts[2].indices.size() / 3,
                                far.tim2.size(), far.gridNx, far.gridNz);
                ps2x::native::setStageFarGround(fg);
            }
            else
                std::printf("[stage:farview] entry %d (stage file %d): not read\n", fe, entry);
        }).detach();
    }
} // namespace dw5xl::stage_objects
