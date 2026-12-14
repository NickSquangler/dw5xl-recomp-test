// DW5XL issue 101 M2 (texture filtering): mip levels made for HD replacements that carry only level 0
// (gs_texture_mips.h). Checks: a solid colour survives every format exactly; a gradient comes back close after
// encode/decode; averaging; a full chain's levels and bytes; the file's own levels kept as they are; BC7 left alone.
#include "gs_texture_mips.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using namespace ps2x::gs;

namespace {
unsigned checks = 0, failures = 0;
void check(bool good, const std::string &what)
{
    ++checks;
    if (!good) { ++failures; std::cerr << "FAIL " << what << '\n'; }
}

std::vector<uint8_t> gradient(uint32_t w, uint32_t h, bool alpha)
{
    std::vector<uint8_t> v(size_t(w) * h * 4u);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x)
        {
            uint8_t *p = &v[(size_t(y) * w + x) * 4u];
            p[0] = uint8_t(x * 255u / (w - 1u));
            p[1] = uint8_t(y * 255u / (h - 1u));
            p[2] = uint8_t(128u);
            p[3] = alpha ? uint8_t((x + y) * 255u / (w + h - 2u)) : uint8_t(255u);
        }
    return v;
}

// Largest difference of any channel (alpha only where the format keeps it).
int worst(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b, bool withAlpha)
{
    int m = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (withAlpha || (i & 3u) != 3u) m = std::max(m, std::abs(int(a[i]) - int(b[i])));
    return m;
}
int worstAlpha(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b)
{
    int m = 0;
    for (size_t i = 3; i < a.size(); i += 4) m = std::max(m, std::abs(int(a[i]) - int(b[i])));
    return m;
}
} // namespace

int main()
{
    const DdsFormat formats[] = {DdsFormat::BC1, DdsFormat::BC2, DdsFormat::BC3, DdsFormat::RGBA8};
    for (DdsFormat f : formats)
    {
        const std::string name = ddsFormatName(f);
        // A solid colour that 565 holds exactly (r, b multiples of 8 plus their top bits; g of 4): unchanged.
        std::vector<uint8_t> solid(16 * 16 * 4);
        for (size_t i = 0; i < solid.size(); i += 4) { solid[i] = 0x84; solid[i + 1] = 0x41; solid[i + 2] = 0xC6; solid[i + 3] = 0xFF; }
        auto enc = encodeLevel(f, solid.data(), 16, 16);
        auto dec = decodeLevel(f, enc.data(), 16, 16);
        check(worst(solid, dec, true) == 0, name + ": solid colour unchanged (" + std::to_string(worst(solid, dec, true)) + ")");

        // A gradient: within what the format's endpoints and indices can hold (BC: 4 levels per 4x4 block).
        const bool alpha = f != DdsFormat::BC1;
        auto g = gradient(64, 32, alpha);
        enc = encodeLevel(f, g.data(), 64, 32);
        dec = decodeLevel(f, enc.data(), 64, 32);
        const int limit = f == DdsFormat::RGBA8 ? 0 : 12;
        check(worst(g, dec, false) <= limit, name + ": gradient colour error " + std::to_string(worst(g, dec, false)) + " <= " + std::to_string(limit));
        if (f == DdsFormat::BC3)
            check(worstAlpha(g, dec) <= 12, name + ": gradient alpha error " + std::to_string(worstAlpha(g, dec)));
        if (f == DdsFormat::BC2)
            check(worstAlpha(g, dec) <= 9, name + ": 4-bit alpha error " + std::to_string(worstAlpha(g, dec)));

        // A full chain from level 0 of a 64x16 image: 7 levels (64x16 .. 1x1), the bytes of each.
        DdsImage img;
        img.format = f;
        img.width = 64;
        img.height = 16;
        img.data = encodeLevel(f, g.data(), 64, 16);
        const std::vector<uint8_t> level0 = img.data;
        check(completeMips(img), name + ": levels made");
        check(img.levels == 7u && fullMipCount(64, 16) == 7u, name + ": 7 levels (" + std::to_string(img.levels) + ")");
        check(img.data.size() == ddsChainBytes(f, 64, 16, 7), name + ": chain bytes");
        check(std::equal(level0.begin(), level0.end(), img.data.begin()), name + ": level 0 as it was");
        // the 1x1 level: the average of the image (the gradient's middle), within the format's error
        const size_t at = ddsChainBytes(f, 64, 16, 6);
        const auto last = decodeLevel(f, img.data.data() + at, 1, 1);
        check(std::abs(int(last[0]) - 128) <= 12 && std::abs(int(last[2]) - 128) <= 12,
              name + ": 1x1 level is the image's average (" + std::to_string(last[0]) + "," + std::to_string(last[2]) + ")");
    }

    // Averaging: 2x2 -> 1x1 rounds to nearest; an odd side keeps its last column.
    {
        const std::vector<uint8_t> px = {0, 0, 0, 0, 10, 10, 10, 10, 20, 20, 20, 20, 31, 31, 31, 31};
        const auto h = halveRgba(px.data(), 2, 2);
        check(h.size() == 4 && h[0] == 15, "2x2 average " + std::to_string(h[0]));
        const std::vector<uint8_t> row = {0, 0, 0, 0, 100, 100, 100, 100, 200, 200, 200, 200};
        const auto r = halveRgba(row.data(), 3, 1);
        check(r.size() == 4 && r[0] == 50, "3x1 -> 1x1 averages the first two columns (" + std::to_string(r[0]) + ")");
    }

    // The file's own levels are kept; only the missing ones are added.
    {
        DdsImage img;
        img.format = DdsFormat::BC3;
        img.width = 32;
        img.height = 32;
        img.levels = 2;
        img.data.assign(ddsChainBytes(DdsFormat::BC3, 32, 32, 2), 0x5A);
        check(completeMips(img) && img.levels == 6u, "BC3 32x32 with 2 levels -> 6");
        check(std::all_of(img.data.begin(), img.data.begin() + ddsChainBytes(DdsFormat::BC3, 32, 32, 2),
                          [](uint8_t v) { return v == 0x5A; }), "the file's two levels unchanged");
    }
    // BC7: no encoder; left as it was.
    {
        DdsImage img;
        img.format = DdsFormat::BC7;
        img.width = img.height = 8;
        img.data.assign(64, 1);
        check(!completeMips(img) && img.levels == 1u && img.data.size() == 64u, "BC7 left with its levels");
    }
    // BC1 punch-through: transparent texels stay transparent.
    {
        std::vector<uint8_t> px(64, 200);
        for (int i = 0; i < 16; i += 3) px[i * 4 + 3] = 0;
        uint8_t block[8];
        encodeBlock(DdsFormat::BC1, px.data(), block);
        uint8_t back[64];
        decodeBlock(DdsFormat::BC1, block, back);
        bool same = true;
        for (int i = 0; i < 16; ++i) same &= (back[i * 4 + 3] == 0) == (px[i * 4 + 3] < 128);
        check(same, "BC1 transparent texels kept");
    }

    std::cout << (failures ? "FAIL" : "PASS") << ": " << checks - failures << "/" << checks << " checks\n";
    return failures ? 1 : 0;
}
