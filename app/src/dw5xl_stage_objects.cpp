// Issue 136 (stage objects from the disc), M2 step 1: see dw5xl_stage_objects.h.
#include "dw5xl_stage_objects.h"
#include "dw5xl_menu_assets.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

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
} // namespace dw5xl::stage_objects
