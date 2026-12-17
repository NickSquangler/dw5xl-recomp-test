// SPDX-License-Identifier: GPL-3.0-only
// DW5XL issue 101: the texture pack file (see gs_texture_pack.h).
//
// Layout (little endian): a 64-byte header -- "DW5XLTP1", u32 version, u32 entries, u64 signature, u64 index offset,
// u64 index bytes, padding -- then the textures (each 4 KB aligned: its levels one after another, as DdsImage::data),
// then the index: per texture its PackKey (u64 tex0 hash, u64 clut hash, u32 bits, u32 region width, u32 region
// height), u8 format, u8 levels, u8 kind (PackKey::kind; 0 in packs made before shine maps), u8 0, u32 width, u32 height, u64 offset, u64 bytes. The header is written last, so
// a pack whose build stopped has no valid header and is ignored.
#include "gs_texture_pack.h"
#include "gs_texture_mips.h"
#include "gs_texture_png.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <thread>

namespace ps2x::gs {
namespace {
constexpr char kMagic[8] = {'D', 'W', '5', 'X', 'L', 'T', 'P', '1'};
constexpr uint32_t kVersion = 1;
constexpr size_t kHeader = 64, kEntry = 56;
constexpr uint64_t kAlign = 4096;

void put32(uint8_t *p, uint32_t v) { for (int i = 0; i < 4; ++i) p[i] = uint8_t(v >> (8 * i)); }
void put64(uint8_t *p, uint64_t v) { for (int i = 0; i < 8; ++i) p[i] = uint8_t(v >> (8 * i)); }
uint32_t get32(const uint8_t *p) { uint32_t v = 0; for (int i = 3; i >= 0; --i) v = (v << 8) | p[i]; return v; }
uint64_t get64(const uint8_t *p) { uint64_t v = 0; for (int i = 7; i >= 0; --i) v = (v << 8) | p[i]; return v; }

uint64_t fnv(uint64_t h, const void *data, size_t n)
{
    const uint8_t *p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 0x100000001b3ull; }
    return h;
}

// Open read handles of a pack, shared by the reading threads (one open per thread, not per texture).
struct HandlePool
{
    std::mutex lock;
    std::vector<std::unique_ptr<std::ifstream>> free;
};
std::mutex g_poolsLock;
std::unordered_map<std::string, std::shared_ptr<HandlePool>> g_pools;
std::shared_ptr<HandlePool> poolFor(const std::filesystem::path &path)
{
    std::lock_guard<std::mutex> guard(g_poolsLock);
    auto &p = g_pools[path.string()];
    if (!p) p = std::make_shared<HandlePool>();
    return p;
}
} // namespace

uint64_t packSignature(const std::filesystem::path &root, const std::vector<PackSource> &sources)
{
    namespace fs = std::filesystem;
    std::vector<std::string> lines;
    lines.reserve(sources.size());
    for (const PackSource &s : sources)
    {
        std::error_code ec;
        const uint64_t size = uint64_t(fs::file_size(s.file, ec));
        const auto time = fs::last_write_time(s.file, ec).time_since_epoch().count();
        lines.push_back(fs::relative(s.file, root, ec).generic_string() + '|' + std::to_string(size) + '|' +
                        std::to_string(static_cast<long long>(time)));
    }
    std::sort(lines.begin(), lines.end());
    uint64_t h = 0xcbf29ce484222325ull;
    h = fnv(h, &kVersion, sizeof(kVersion));
    for (const std::string &l : lines) h = fnv(fnv(h, l.data(), l.size()), "\n", 1);
    return h;
}

bool loadReplacementFile(const std::filesystem::path &file, DdsImage &out, std::string &error)
{
    std::string ext = file.extension().string();
    for (char &c : ext) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (ext == ".dds")
    {
        if (!loadDds(file.string(), out, error)) return false;
    }
    else
    {
        int w = 0, h = 0;
        out = {};
        if (!loadPngRgba8(file.string(), out.data, w, h))
        {
            error = "cannot read the PNG";
            return false;
        }
        out.format = DdsFormat::RGBA8;
        out.width = uint32_t(w);
        out.height = uint32_t(h);
    }
    completeMips(out);   // the smaller levels for filtering (BC7 keeps the ones it has)
    return true;
}

bool buildTexturePack(const std::filesystem::path &path, const std::vector<PackSource> &sources, uint64_t signature,
                      unsigned threads, std::atomic<size_t> *progress, const std::atomic<bool> *stop, std::string &error)
{
    namespace fs = std::filesystem;
    const fs::path tmp = path.string() + ".tmp";
    std::ofstream file(tmp, std::ios::binary | std::ios::trunc);
    if (!file)
    {
        error = "cannot write " + tmp.string();
        return false;
    }
    std::vector<uint8_t> zero(kAlign, 0);
    file.write(reinterpret_cast<const char *>(zero.data()), std::streamsize(kAlign));   // the header comes last

    std::mutex writeLock;
    uint64_t at = kAlign;
    std::vector<uint8_t> index;
    uint32_t entries = 0;
    bool writeFailed = false;
    std::atomic<size_t> next{0};
    const auto work = [&] {
        for (size_t i = next++; i < sources.size(); i = next++)
        {
            if (stop && stop->load()) return;
            DdsImage image;
            std::string why;
            const bool ok = loadReplacementFile(sources[i].file, image, why);
            if (ok)
            {
                std::lock_guard<std::mutex> guard(writeLock);
                if (writeFailed) return;
                file.seekp(std::streamoff(at));
                file.write(reinterpret_cast<const char *>(image.data.data()), std::streamsize(image.data.size()));
                if (!file) { writeFailed = true; return; }
                uint8_t e[kEntry] = {};
                const PackKey &k = sources[i].key;
                put64(e, k.tex0Hash); put64(e + 8, k.clutHash); put32(e + 16, k.bits);
                put32(e + 20, k.regionWidth); put32(e + 24, k.regionHeight);
                e[28] = uint8_t(image.format); e[29] = uint8_t(image.levels); e[30] = k.kind;
                put32(e + 32, image.width); put32(e + 36, image.height);
                put64(e + 40, at); put64(e + 48, image.data.size());
                index.insert(index.end(), e, e + kEntry);
                ++entries;
                at = (at + image.data.size() + kAlign - 1) / kAlign * kAlign;
            }
            if (progress) ++*progress;
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < std::max(1u, threads); ++t) pool.emplace_back(work);
    for (auto &t : pool) t.join();
    std::error_code ec;
    if (writeFailed || (stop && stop->load()))
    {
        file.close();
        fs::remove(tmp, ec);
        error = writeFailed ? "writing failed (disk full?)" : "stopped";
        return false;
    }
    file.seekp(std::streamoff(at));
    file.write(reinterpret_cast<const char *>(index.data()), std::streamsize(index.size()));
    uint8_t header[kHeader] = {};
    std::memcpy(header, kMagic, 8);
    put32(header + 8, kVersion);
    put32(header + 12, entries);
    put64(header + 16, signature);
    put64(header + 24, at);
    put64(header + 32, index.size());
    file.seekp(0);
    file.write(reinterpret_cast<const char *>(header), kHeader);
    file.close();
    if (!file)
    {
        fs::remove(tmp, ec);
        error = "writing failed";
        return false;
    }
    fs::remove(path, ec);
    fs::rename(tmp, path, ec);
    if (ec)
    {
        error = "cannot rename the finished pack: " + ec.message();
        return false;
    }
    return true;
}

bool TexturePack::open(const std::filesystem::path &path, uint64_t signature)
{
    m_index.clear();
    m_path = path;
    std::ifstream file(path, std::ios::binary);
    if (!file) return false;
    uint8_t header[kHeader];
    if (!file.read(reinterpret_cast<char *>(header), kHeader)) return false;
    if (std::memcmp(header, kMagic, 8) != 0 || get32(header + 8) != kVersion || get64(header + 16) != signature)
        return false;
    const uint32_t entries = get32(header + 12);
    const uint64_t indexAt = get64(header + 24), indexBytes = get64(header + 32);
    std::error_code ec;
    const uint64_t fileSize = uint64_t(std::filesystem::file_size(path, ec));
    if (ec || indexBytes != uint64_t(entries) * kEntry || indexAt + indexBytes > fileSize) return false;
    std::vector<uint8_t> index(indexBytes);
    file.seekg(std::streamoff(indexAt));
    if (!file.read(reinterpret_cast<char *>(index.data()), std::streamsize(indexBytes))) return false;
    m_index.reserve(entries);
    for (uint32_t i = 0; i < entries; ++i)
    {
        const uint8_t *e = &index[size_t(i) * kEntry];
        PackKey k;
        k.tex0Hash = get64(e); k.clutHash = get64(e + 8); k.bits = get32(e + 16);
        k.regionWidth = get32(e + 20); k.regionHeight = get32(e + 24);
        k.kind = e[30];
        Entry en;
        en.format = e[28]; en.levels = e[29];
        en.width = get32(e + 32); en.height = get32(e + 36);
        en.offset = get64(e + 40); en.bytes = get64(e + 48);
        if (en.format > uint8_t(DdsFormat::BC7) || !en.levels || k.kind > kPackHeight || en.offset + en.bytes > indexAt ||
            ddsChainBytes(DdsFormat(en.format), en.width, en.height, en.levels) != en.bytes)
        {
            m_index.clear();
            return false;
        }
        m_index[k] = en;
    }
    return true;
}

bool TexturePack::read(const PackKey &k, DdsImage &out) const
{
    const auto it = m_index.find(k);
    if (it == m_index.end()) return false;
    const Entry &e = it->second;
    const auto pool = poolFor(m_path);
    std::unique_ptr<std::ifstream> handle;
    {
        std::lock_guard<std::mutex> guard(pool->lock);
        if (!pool->free.empty()) { handle = std::move(pool->free.back()); pool->free.pop_back(); }
    }
    if (!handle) handle = std::make_unique<std::ifstream>(m_path, std::ios::binary);
    out = {};
    out.format = DdsFormat(e.format);
    out.width = e.width;
    out.height = e.height;
    out.levels = e.levels;
    out.data.resize(e.bytes);
    handle->clear();
    handle->seekg(std::streamoff(e.offset));
    const bool ok = bool(handle->read(reinterpret_cast<char *>(out.data.data()), std::streamsize(e.bytes)));
    if (ok)
    {
        std::lock_guard<std::mutex> guard(pool->lock);
        pool->free.push_back(std::move(handle));
    }
    return ok;
}
} // namespace ps2x::gs
