// SPDX-License-Identifier: GPL-3.0-only
// DW5XL: DDS files for texture replacements, the format of most PCSX2 texture packs.
//
// Read: BC1 (DXT1), BC2 (DXT2/DXT3), BC3 (DXT4/DXT5) and BC7, with or without the DX10 header, and uncompressed
// 32-bit RGBA/BGRA (alpha 255 when the file has none). sRGB variants are read as their UNORM formats: the GS works on
// the stored values, as PCSX2 does. Only the first mip level is kept (the renderer samples level 0 of a replacement).
// Compressed data stays compressed: it goes to the GPU as it is. No Vulkan or Windows headers here (tests use it).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ps2x::gs {
enum class DdsFormat { RGBA8, BC1, BC2, BC3, BC7 };

struct DdsImage
{
    DdsFormat format = DdsFormat::RGBA8;
    uint32_t width = 0, height = 0;
    std::vector<uint8_t> data;   // level 0: RGBA8 rows, or 4x4 blocks in rows of blocks
};

// Bytes of level 0 of a width x height image in a format.
size_t ddsLevelBytes(DdsFormat format, uint32_t width, uint32_t height);
const char *ddsFormatName(DdsFormat format);
// false with a reason in error: not a DDS file, a format not read here (named), a cube map, volume or array, or a
// file shorter than its first level.
bool parseDds(const uint8_t *bytes, size_t size, DdsImage &out, std::string &error);
bool loadDds(const std::string &path, DdsImage &out, std::string &error);
} // namespace ps2x::gs
