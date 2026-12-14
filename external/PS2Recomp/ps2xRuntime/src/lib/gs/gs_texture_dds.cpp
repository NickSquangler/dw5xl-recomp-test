// SPDX-License-Identifier: GPL-3.0-only
// DW5XL: DDS files for texture replacements (see gs_texture_dds.h). Layout: Microsoft's "DDS file layout"
// (DDS_HEADER, DDS_PIXELFORMAT, DDS_HEADER_DXT10).
#include "gs_texture_dds.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>

namespace ps2x::gs {
namespace {
constexpr uint32_t fourCC(char a, char b, char c, char d)
{
    return uint32_t(uint8_t(a)) | uint32_t(uint8_t(b)) << 8 | uint32_t(uint8_t(c)) << 16 | uint32_t(uint8_t(d)) << 24;
}
uint32_t le32(const uint8_t *p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24; }

constexpr size_t kHeader = 4 + 124, kDx10 = 20;
constexpr uint32_t kMipMapCount = 0x20000;
constexpr uint32_t kPfAlphaPixels = 0x1, kPfFourCC = 0x4, kPfRgb = 0x40;
constexpr uint32_t kCaps2Cubemap = 0x200, kCaps2Volume = 0x200000;
constexpr uint32_t kDx10Texture2D = 3, kDx10MiscCube = 0x4;
constexpr uint32_t kMaxSide = 16384;

std::string hex(uint32_t v)
{
    char b[16];
    std::snprintf(b, sizeof(b), "0x%08X", v);
    return b;
}
std::string fourCCText(uint32_t v)
{
    std::string s;
    for (int i = 0; i < 4; ++i) {
        const char c = char((v >> (8 * i)) & 0xFF);
        s += (c >= 32 && c < 127) ? c : '?';
    }
    return s;
}
} // namespace

size_t ddsLevelBytes(DdsFormat format, uint32_t width, uint32_t height)
{
    if (format == DdsFormat::RGBA8) return size_t(width) * height * 4u;
    const size_t blocks = size_t((width + 3u) / 4u) * size_t((height + 3u) / 4u);
    return blocks * (format == DdsFormat::BC1 ? 8u : 16u);
}

size_t ddsChainBytes(DdsFormat format, uint32_t width, uint32_t height, uint32_t levels)
{
    size_t bytes = 0;
    for (uint32_t l = 0; l < levels; ++l) bytes += ddsLevelBytes(format, ddsMipSide(width, l), ddsMipSide(height, l));
    return bytes;
}

const char *ddsFormatName(DdsFormat format)
{
    switch (format) {
    case DdsFormat::RGBA8: return "RGBA8";
    case DdsFormat::BC1: return "BC1";
    case DdsFormat::BC2: return "BC2";
    case DdsFormat::BC3: return "BC3";
    case DdsFormat::BC7: return "BC7";
    }
    return "?";
}

bool parseDds(const uint8_t *bytes, size_t size, DdsImage &out, std::string &error)
{
    out = {};
    if (size < kHeader || le32(bytes) != fourCC('D', 'D', 'S', ' ') || le32(bytes + 4) != 124u) {
        error = "not a DDS file";
        return false;
    }
    const uint32_t height = le32(bytes + 12), width = le32(bytes + 16);
    const uint8_t *pf = bytes + 76;
    const uint32_t pfFlags = le32(pf + 4), code = le32(pf + 8), bitCount = le32(pf + 12);
    const uint32_t rMask = le32(pf + 16), gMask = le32(pf + 20), bMask = le32(pf + 24), aMask = le32(pf + 28);
    const uint32_t caps2 = le32(bytes + 112);
    if (width == 0 || height == 0 || width > kMaxSide || height > kMaxSide) {
        error = "size " + std::to_string(width) + "x" + std::to_string(height) + " not supported";
        return false;
    }
    if (caps2 & (kCaps2Cubemap | kCaps2Volume)) {
        error = "cube maps and volume textures are not textures of the game";
        return false;
    }
    size_t offset = kHeader;
    // How uncompressed texels are stored: shift of each 8-bit channel in a 32-bit texel (alpha < 0: none).
    int shift[4] = {0, 8, 16, 24};
    bool convert = false;
    if (pfFlags & kPfFourCC) {
        switch (code) {
        case fourCC('D', 'X', 'T', '1'): out.format = DdsFormat::BC1; break;
        case fourCC('D', 'X', 'T', '2'):
        case fourCC('D', 'X', 'T', '3'): out.format = DdsFormat::BC2; break;
        case fourCC('D', 'X', 'T', '4'):
        case fourCC('D', 'X', 'T', '5'): out.format = DdsFormat::BC3; break;
        case fourCC('D', 'X', '1', '0'): {
            if (size < kHeader + kDx10) {
                error = "DX10 header missing";
                return false;
            }
            const uint8_t *dx10 = bytes + kHeader;
            const uint32_t dxgi = le32(dx10), dimension = le32(dx10 + 4), misc = le32(dx10 + 8), array = le32(dx10 + 12);
            if (dimension != kDx10Texture2D || (misc & kDx10MiscCube) || array > 1u) {
                error = "only plain 2D textures are used (no arrays or cube maps)";
                return false;
            }
            offset += kDx10;
            switch (dxgi) {
            case 71: case 72: out.format = DdsFormat::BC1; break;      // DXGI_FORMAT_BC1_UNORM(_SRGB)
            case 74: case 75: out.format = DdsFormat::BC2; break;      // BC2
            case 77: case 78: out.format = DdsFormat::BC3; break;      // BC3
            case 98: case 99: out.format = DdsFormat::BC7; break;      // BC7
            case 28: case 29: out.format = DdsFormat::RGBA8; break;    // R8G8B8A8_UNORM(_SRGB)
            case 87: case 91:                                          // B8G8R8A8_UNORM(_SRGB)
                out.format = DdsFormat::RGBA8; shift[0] = 16; shift[2] = 0; convert = true; break;
            case 88: case 93:                                          // B8G8R8X8_UNORM(_SRGB)
                out.format = DdsFormat::RGBA8; shift[0] = 16; shift[2] = 0; shift[3] = -1; convert = true; break;
            default:
                error = "DXGI format " + std::to_string(dxgi) + " is not read (BC1, BC2, BC3, BC7 and 8-bit RGBA are)";
                return false;
            }
            break;
        }
        default:
            error = "format " + fourCCText(code) + " is not read (DXT1, DXT3, DXT5, BC7 and 8-bit RGBA are)";
            return false;
        }
    } else if ((pfFlags & kPfRgb) && bitCount == 32u) {
        // 8-bit channels at any byte position, read through the masks.
        const uint32_t masks[4] = {rMask, gMask, bMask, (pfFlags & kPfAlphaPixels) ? aMask : 0u};
        for (int c = 0; c < 4; ++c) {
            if (masks[c] == 0u && c == 3) { shift[3] = -1; continue; }
            int s = -1;
            for (int k = 0; k < 32; k += 8) if (masks[c] == (0xFFu << k)) s = k;
            if (s < 0) {
                error = "32-bit channel masks " + hex(rMask) + " " + hex(gMask) + " " + hex(bMask) + " " + hex(aMask) +
                        " are not 8-bit channels";
                return false;
            }
            shift[c] = s;
        }
        out.format = DdsFormat::RGBA8;
        convert = true;
    } else {
        error = "uncompressed " + std::to_string(bitCount) + "-bit files are not read (32-bit are)";
        return false;
    }
    out.width = width;
    out.height = height;
    const size_t level = ddsLevelBytes(out.format, width, height);
    if (size < offset || size - offset < level) {
        error = "file shorter than its first level (" + std::to_string(level) + " bytes)";
        return false;
    }
    // The mip levels the file has (DDSD_MIPMAPCOUNT), as many as are complete; a chain ends at 1x1.
    uint32_t levels = 1;
    if (le32(bytes + 8) & kMipMapCount) {
        const uint32_t count = le32(bytes + 28);
        uint32_t full = 1;
        while ((width >> full) || (height >> full)) ++full;
        levels = std::max(1u, std::min(count, full));
        while (levels > 1u && size - offset < ddsChainBytes(out.format, width, height, levels)) --levels;
    }
    out.levels = levels;
    const size_t all = ddsChainBytes(out.format, width, height, levels);
    out.data.assign(bytes + offset, bytes + offset + all);
    if (convert) {
        for (size_t i = 0; i < all; i += 4) {
            const uint32_t t = le32(&out.data[i]);
            for (int c = 0; c < 4; ++c)
                out.data[i + size_t(c)] = shift[c] < 0 ? uint8_t(255) : uint8_t((t >> shift[c]) & 0xFFu);
        }
    }
    return true;
}

bool loadDds(const std::string &path, DdsImage &out, std::string &error)
{
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        error = "cannot open";
        return false;
    }
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    return parseDds(bytes.data(), bytes.size(), out, error);
}
} // namespace ps2x::gs
