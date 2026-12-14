// SPDX-License-Identifier: GPL-3.0-only
// DW5XL issue 101 M2 (texture filtering): the mip levels an HD replacement file lacks, made when it is loaded.
//
// Most texture-pack DDS files carry only level 0. Distant or slanted surfaces need the smaller levels, or they shimmer.
// The last level the file has is decoded, averaged 2x2 down to 1x1 and each level encoded again in the file's format
// (BC1, BC2, BC3; RGBA8 stays RGBA8). BC7 has no encoder here: those files keep the levels they have.
// Plain C++ (no Vulkan): runs on the replacement loading threads and in unit tests.
#pragma once
#include "gs_texture_dds.h"

#include <cstdint>
#include <vector>

namespace ps2x::gs {
// Levels of a full chain for a width x height image (down to 1x1).
uint32_t fullMipCount(uint32_t width, uint32_t height);
// Adds the missing levels. false: the format cannot be encoded (BC7); the image is left as it was.
bool completeMips(DdsImage &image);

// The pieces (also for tests): one 4x4 block to and from RGBA8 (16 texels, rows of 4).
void decodeBlock(DdsFormat format, const uint8_t *block, uint8_t rgba[64]);
void encodeBlock(DdsFormat format, const uint8_t rgba[64], uint8_t *block);
// A whole level to RGBA8 rows and back (sizes not multiples of 4: the edge texels repeat into the block).
std::vector<uint8_t> decodeLevel(DdsFormat format, const uint8_t *data, uint32_t width, uint32_t height);
std::vector<uint8_t> encodeLevel(DdsFormat format, const uint8_t *rgba, uint32_t width, uint32_t height);
// RGBA8 rows averaged 2x2 (an odd side keeps its last row/column in the average once).
std::vector<uint8_t> halveRgba(const uint8_t *rgba, uint32_t width, uint32_t height);
} // namespace ps2x::gs
