// SPDX-License-Identifier: GPL-3.0-only
// DW5XL issue 101 M2: mip levels for HD replacements (see gs_texture_mips.h). Block layouts: Microsoft's
// "Block compression" documentation (BC1: two RGB565 endpoints and 2-bit indices; BC2: 4-bit explicit alpha, then a
// BC1 colour block; BC3: two alpha endpoints and 3-bit indices, then a BC1 colour block).
#include "gs_texture_mips.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ps2x::gs {
namespace {
uint16_t read16(const uint8_t *p) { return uint16_t(p[0] | (p[1] << 8)); }
void write16(uint8_t *p, uint16_t v) { p[0] = uint8_t(v); p[1] = uint8_t(v >> 8); }

void unpack565(uint16_t c, int out[3])
{
    const int r = (c >> 11) & 31, g = (c >> 5) & 63, b = c & 31;
    out[0] = (r << 3) | (r >> 2);
    out[1] = (g << 2) | (g >> 4);
    out[2] = (b << 3) | (b >> 2);
}
uint16_t pack565(const float c[3])
{
    const auto q = [](float v, int bits) {
        const int max = (1 << bits) - 1;
        return std::clamp(int(std::lround(v / 255.0f * float(max))), 0, max);
    };
    return uint16_t((q(c[0], 5) << 11) | (q(c[1], 6) << 5) | q(c[2], 5));
}

// BC1 colour part. threeColour: the BC1 punch-through mode (c0 <= c1, index 3 transparent black).
void decodeColour(const uint8_t *b, uint8_t rgba[64], bool allowThree)
{
    const uint16_t c0 = read16(b), c1 = read16(b + 2);
    int p[4][4];
    unpack565(c0, p[0]);
    unpack565(c1, p[1]);
    p[0][3] = p[1][3] = 255;
    const bool three = allowThree && c0 <= c1;
    for (int k = 0; k < 3; ++k)
    {
        if (three)
        {
            p[2][k] = (p[0][k] + p[1][k]) / 2;
            p[3][k] = 0;
        }
        else
        {
            p[2][k] = (2 * p[0][k] + p[1][k]) / 3;
            p[3][k] = (p[0][k] + 2 * p[1][k]) / 3;
        }
    }
    p[2][3] = 255;
    p[3][3] = three ? 0 : 255;
    const uint32_t idx = uint32_t(b[4]) | uint32_t(b[5]) << 8 | uint32_t(b[6]) << 16 | uint32_t(b[7]) << 24;
    for (int i = 0; i < 16; ++i)
    {
        const int *c = p[(idx >> (2 * i)) & 3u];
        for (int k = 0; k < 4; ++k) rgba[i * 4 + k] = uint8_t(c[k]);
    }
}

// The colour block for 16 texels: endpoints along the texels' main colour axis, pulled in by 1/16 of the range, then
// each texel's nearest palette entry. punch: texels with alpha < 128 use index 3 of the three-colour mode.
void encodeColour(const uint8_t rgba[64], uint8_t *b, bool punch)
{
    bool transparent[16] = {};
    bool anyTransparent = false;
    float mean[3] = {0, 0, 0};
    int opaque = 0;
    for (int i = 0; i < 16; ++i)
    {
        transparent[i] = punch && rgba[i * 4 + 3] < 128;
        anyTransparent |= transparent[i];
        if (transparent[i]) continue;
        for (int k = 0; k < 3; ++k) mean[k] += rgba[i * 4 + k];
        ++opaque;
    }
    if (opaque == 0)
    {
        write16(b, 0);
        write16(b + 2, 0xFFFF);
        b[4] = b[5] = b[6] = b[7] = 0xFF;   // all transparent
        return;
    }
    for (float &m : mean) m /= float(opaque);
    float cov[6] = {};
    for (int i = 0; i < 16; ++i)
    {
        if (transparent[i]) continue;
        const float d[3] = {rgba[i * 4] - mean[0], rgba[i * 4 + 1] - mean[1], rgba[i * 4 + 2] - mean[2]};
        cov[0] += d[0] * d[0]; cov[1] += d[0] * d[1]; cov[2] += d[0] * d[2];
        cov[3] += d[1] * d[1]; cov[4] += d[1] * d[2]; cov[5] += d[2] * d[2];
    }
    float axis[3] = {0.577f, 0.577f, 0.577f};
    for (int it = 0; it < 8; ++it)
    {
        const float n[3] = {cov[0] * axis[0] + cov[1] * axis[1] + cov[2] * axis[2],
                            cov[1] * axis[0] + cov[3] * axis[1] + cov[4] * axis[2],
                            cov[2] * axis[0] + cov[4] * axis[1] + cov[5] * axis[2]};
        const float len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (len < 1e-6f) break;
        for (int k = 0; k < 3; ++k) axis[k] = n[k] / len;
    }
    float lo = 1e30f, hi = -1e30f;
    for (int i = 0; i < 16; ++i)
    {
        if (transparent[i]) continue;
        const float t = (rgba[i * 4] - mean[0]) * axis[0] + (rgba[i * 4 + 1] - mean[1]) * axis[1] +
                        (rgba[i * 4 + 2] - mean[2]) * axis[2];
        lo = std::min(lo, t);
        hi = std::max(hi, t);
    }
    const float inset = (hi - lo) / 16.0f;
    lo += inset;
    hi -= inset;
    float e0[3], e1[3];
    for (int k = 0; k < 3; ++k)
    {
        e0[k] = std::clamp(mean[k] + axis[k] * hi, 0.0f, 255.0f);
        e1[k] = std::clamp(mean[k] + axis[k] * lo, 0.0f, 255.0f);
    }
    uint16_t c0 = pack565(e0), c1 = pack565(e1);
    // four-colour mode needs c0 > c1, the three-colour mode (punch-through) c0 <= c1
    if (anyTransparent ? c0 > c1 : c0 < c1) std::swap(c0, c1);
    if (!anyTransparent && c0 == c1)
    {
        write16(b, c0);
        write16(b + 2, c1);
        b[4] = b[5] = b[6] = b[7] = 0;
        return;
    }
    write16(b, c0);
    write16(b + 2, c1);
    uint8_t palette[64];
    uint8_t probe[8];
    std::memcpy(probe, b, 4);
    probe[4] = 0xE4; probe[5] = probe[6] = probe[7] = 0;   // indices 0,1,2,3 for texels 0-3: the palette
    decodeColour(probe, palette, true);
    uint32_t idx = 0;
    for (int i = 0; i < 16; ++i)
    {
        uint32_t best = 0;
        if (transparent[i])
            best = 3;
        else
        {
            int bestErr = 1 << 30;
            for (uint32_t c = 0; c < (anyTransparent ? 3u : 4u); ++c)
            {
                int err = 0;
                for (int k = 0; k < 3; ++k)
                {
                    const int d = int(rgba[i * 4 + k]) - int(palette[c * 4 + k]);
                    err += d * d;
                }
                if (err < bestErr) { bestErr = err; best = c; }
            }
        }
        idx |= best << (2 * i);
    }
    b[4] = uint8_t(idx); b[5] = uint8_t(idx >> 8); b[6] = uint8_t(idx >> 16); b[7] = uint8_t(idx >> 24);
}

void decodeAlpha3(const uint8_t *b, uint8_t rgba[64])   // BC3 alpha
{
    int a[8];
    a[0] = b[0];
    a[1] = b[1];
    if (a[0] > a[1])
        for (int i = 1; i < 7; ++i) a[i + 1] = ((7 - i) * a[0] + i * a[1]) / 7;
    else
    {
        for (int i = 1; i < 5; ++i) a[i + 1] = ((5 - i) * a[0] + i * a[1]) / 5;
        a[6] = 0;
        a[7] = 255;
    }
    uint64_t bits = 0;
    for (int i = 0; i < 6; ++i) bits |= uint64_t(b[2 + i]) << (8 * i);
    for (int i = 0; i < 16; ++i) rgba[i * 4 + 3] = uint8_t(a[(bits >> (3 * i)) & 7u]);
}

void encodeAlpha3(const uint8_t rgba[64], uint8_t *b)
{
    int lo = 255, hi = 0;
    for (int i = 0; i < 16; ++i)
    {
        lo = std::min<int>(lo, rgba[i * 4 + 3]);
        hi = std::max<int>(hi, rgba[i * 4 + 3]);
    }
    std::memset(b, 0, 8);
    b[0] = uint8_t(hi);
    b[1] = uint8_t(lo);
    if (hi == lo) return;   // every index 0
    int a[8];
    a[0] = hi;
    a[1] = lo;
    for (int i = 1; i < 7; ++i) a[i + 1] = ((7 - i) * hi + i * lo) / 7;
    uint64_t bits = 0;
    for (int i = 0; i < 16; ++i)
    {
        int best = 0, bestErr = 1 << 30;
        for (int c = 0; c < 8; ++c)
        {
            const int err = std::abs(int(rgba[i * 4 + 3]) - a[c]);
            if (err < bestErr) { bestErr = err; best = c; }
        }
        bits |= uint64_t(best) << (3 * i);
    }
    for (int i = 0; i < 6; ++i) b[2 + i] = uint8_t(bits >> (8 * i));
}

size_t blockBytes(DdsFormat f) { return f == DdsFormat::BC1 ? 8u : 16u; }
} // namespace

uint32_t fullMipCount(uint32_t width, uint32_t height)
{
    uint32_t n = 1;
    while ((width >> n) || (height >> n)) ++n;
    return n;
}

void decodeBlock(DdsFormat format, const uint8_t *block, uint8_t rgba[64])
{
    switch (format)
    {
    case DdsFormat::BC1:
        decodeColour(block, rgba, true);
        break;
    case DdsFormat::BC2:
        decodeColour(block + 8, rgba, false);
        for (int i = 0; i < 16; ++i)
        {
            const int n = (block[i / 2] >> ((i & 1) * 4)) & 15;
            rgba[i * 4 + 3] = uint8_t(n * 17);
        }
        break;
    case DdsFormat::BC3:
        decodeColour(block + 8, rgba, false);
        decodeAlpha3(block, rgba);
        break;
    default:
        std::memcpy(rgba, block, 64);
        break;
    }
}

void encodeBlock(DdsFormat format, const uint8_t rgba[64], uint8_t *block)
{
    switch (format)
    {
    case DdsFormat::BC1:
        encodeColour(rgba, block, true);
        break;
    case DdsFormat::BC2:
        for (int i = 0; i < 8; ++i)
        {
            const int a0 = (rgba[(2 * i) * 4 + 3] * 15 + 127) / 255, a1 = (rgba[(2 * i + 1) * 4 + 3] * 15 + 127) / 255;
            block[i] = uint8_t(a0 | (a1 << 4));
        }
        encodeColour(rgba, block + 8, false);
        break;
    case DdsFormat::BC3:
        encodeAlpha3(rgba, block);
        encodeColour(rgba, block + 8, false);
        break;
    default:
        std::memcpy(block, rgba, 64);
        break;
    }
}

std::vector<uint8_t> decodeLevel(DdsFormat format, const uint8_t *data, uint32_t width, uint32_t height)
{
    std::vector<uint8_t> out(size_t(width) * height * 4u);
    if (format == DdsFormat::RGBA8)
    {
        std::memcpy(out.data(), data, out.size());
        return out;
    }
    const uint32_t bw = (width + 3u) / 4u, bh = (height + 3u) / 4u;
    uint8_t px[64];
    for (uint32_t by = 0; by < bh; ++by)
        for (uint32_t bx = 0; bx < bw; ++bx)
        {
            decodeBlock(format, data + (size_t(by) * bw + bx) * blockBytes(format), px);
            for (uint32_t y = 0; y < 4; ++y)
                for (uint32_t x = 0; x < 4; ++x)
                {
                    const uint32_t ix = bx * 4u + x, iy = by * 4u + y;
                    if (ix < width && iy < height) std::memcpy(&out[(size_t(iy) * width + ix) * 4u], &px[(y * 4 + x) * 4], 4);
                }
        }
    return out;
}

std::vector<uint8_t> encodeLevel(DdsFormat format, const uint8_t *rgba, uint32_t width, uint32_t height)
{
    if (format == DdsFormat::RGBA8) return std::vector<uint8_t>(rgba, rgba + size_t(width) * height * 4u);
    const uint32_t bw = (width + 3u) / 4u, bh = (height + 3u) / 4u;
    std::vector<uint8_t> out(size_t(bw) * bh * blockBytes(format));
    uint8_t px[64];
    for (uint32_t by = 0; by < bh; ++by)
        for (uint32_t bx = 0; bx < bw; ++bx)
        {
            for (uint32_t y = 0; y < 4; ++y)
                for (uint32_t x = 0; x < 4; ++x)
                {
                    const uint32_t ix = std::min(bx * 4u + x, width - 1u), iy = std::min(by * 4u + y, height - 1u);
                    std::memcpy(&px[(y * 4 + x) * 4], &rgba[(size_t(iy) * width + ix) * 4u], 4);
                }
            encodeBlock(format, px, &out[(size_t(by) * bw + bx) * blockBytes(format)]);
        }
    return out;
}

std::vector<uint8_t> halveRgba(const uint8_t *rgba, uint32_t width, uint32_t height)
{
    const uint32_t w = std::max(1u, width >> 1), h = std::max(1u, height >> 1);
    std::vector<uint8_t> out(size_t(w) * h * 4u);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x)
        {
            const uint32_t x0 = std::min(2u * x, width - 1u), x1 = std::min(2u * x + 1u, width - 1u);
            const uint32_t y0 = std::min(2u * y, height - 1u), y1 = std::min(2u * y + 1u, height - 1u);
            for (int k = 0; k < 4; ++k)
            {
                const uint32_t s = rgba[(size_t(y0) * width + x0) * 4u + k] + rgba[(size_t(y0) * width + x1) * 4u + k] +
                                   rgba[(size_t(y1) * width + x0) * 4u + k] + rgba[(size_t(y1) * width + x1) * 4u + k];
                out[(size_t(y) * w + x) * 4u + k] = uint8_t((s + 2u) / 4u);
            }
        }
    return out;
}

bool completeMips(DdsImage &image)
{
    const uint32_t full = fullMipCount(image.width, image.height);
    if (image.levels >= full) return true;
    if (image.format == DdsFormat::BC7) return false;
    const uint32_t last = image.levels - 1u;
    const size_t at = ddsChainBytes(image.format, image.width, image.height, last);
    uint32_t w = ddsMipSide(image.width, last), h = ddsMipSide(image.height, last);
    std::vector<uint8_t> rgba = decodeLevel(image.format, image.data.data() + at, w, h);
    image.data.reserve(ddsChainBytes(image.format, image.width, image.height, full));
    for (uint32_t level = image.levels; level < full; ++level)
    {
        rgba = halveRgba(rgba.data(), w, h);
        w = std::max(1u, w >> 1);
        h = std::max(1u, h >> 1);
        const std::vector<uint8_t> encoded = encodeLevel(image.format, rgba.data(), w, h);
        image.data.insert(image.data.end(), encoded.begin(), encoded.end());
    }
    image.levels = full;
    return true;
}
} // namespace ps2x::gs
