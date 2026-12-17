// SPDX-License-Identifier: GPL-3.0-only
// DW5XL issue 101: a texture pack file -- every replacement of a folder in one file, ready for the GPU.
//
// A big HD pack is thousands of loose files (the owner's: 9302, 22 GB). Opening each one, decoding it and making its
// mip levels costs time when a texture first appears (and Windows scans every file opened). The pack file holds each
// texture in its GPU format (BC1/2/3/7 or RGBA8) with all its mip levels, 4 KB aligned, and an index at its end, so
// reading a texture is one read. It is built from the loose files in the background and rebuilt when they change
// (a signature of their paths, sizes and times). Plain C++ (no Vulkan): used by the replacer and by unit tests.
#pragma once
#include "gs_texture_dds.h"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace ps2x::gs {
// What a pack entry is: a texture's picture, or its shine map (TextureName::shine).
constexpr uint8_t kPackTexture = 0, kPackShine = 1, kPackPbr = 2, kPackHeight = 3;   // kPackPbr: issue 118's .pbr maps, kPackHeight: issue 126's .height maps
// The PCSX2 name fields of a texture (gs_texture_replace.h TextureName, without that header's dependencies).
struct PackKey
{
    uint64_t tex0Hash = 0, clutHash = 0;
    uint32_t bits = 0, regionWidth = 0, regionHeight = 0;
    uint8_t kind = kPackTexture;
    bool operator==(const PackKey &o) const
    {
        return tex0Hash == o.tex0Hash && clutHash == o.clutHash && bits == o.bits && regionWidth == o.regionWidth &&
               regionHeight == o.regionHeight && kind == o.kind;
    }
};
struct PackKeyHash
{
    size_t operator()(const PackKey &k) const
    {
        return size_t(k.tex0Hash * 0x9E3779B97F4A7C15ull ^ k.clutHash ^ (uint64_t(k.bits) << 17) ^
                      (uint64_t(k.regionWidth) << 40) ^ k.regionHeight ^ (uint64_t(k.kind) << 62));
    }
};

struct PackSource
{
    PackKey key;
    std::filesystem::path file;   // a DDS or PNG replacement
};

// A signature of the loose files (paths relative to root, sizes, modification times): the pack is used only when it
// was built from exactly these.
uint64_t packSignature(const std::filesystem::path &root, const std::vector<PackSource> &sources);

// Reads one loose file as the replacer does: DDS (every level it has) or PNG (RGBA8), then the missing mip levels
// (gs_texture_mips.h). false with a reason when it cannot be used.
bool loadReplacementFile(const std::filesystem::path &file, DdsImage &out, std::string &error);

// Writes the pack (to <path>.tmp, then renamed). threads: files read and prepared at once. progress: files done.
// stop: set to give up (the partial file is removed). false with a reason on failure.
bool buildTexturePack(const std::filesystem::path &path, const std::vector<PackSource> &sources, uint64_t signature,
                      unsigned threads, std::atomic<size_t> *progress, const std::atomic<bool> *stop, std::string &error);

class TexturePack
{
public:
    // false when there is no pack, it is damaged, or it was built from other files (signature).
    bool open(const std::filesystem::path &path, uint64_t signature);
    bool contains(const PackKey &k) const { return m_index.count(k) != 0; }
    size_t size() const { return m_index.size(); }
    // The texture with all its levels (thread safe).
    bool read(const PackKey &k, DdsImage &out) const;

private:
    struct Entry
    {
        uint64_t offset = 0, bytes = 0;
        uint32_t width = 0, height = 0;
        uint8_t format = 0, levels = 0;
    };
    std::filesystem::path m_path;
    std::unordered_map<PackKey, Entry, PackKeyHash> m_index;
};
} // namespace ps2x::gs
