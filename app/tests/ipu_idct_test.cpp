// The IPU still decoder's IDCT (ipu_idec.cpp): libmpeg2's integer IDCT as PCSX2 uses it, so HD texture packs dumped
// with PCSX2 match the port's menus and screens. Checked against the textbook double-precision IDCT: on random intra
// blocks it may differ by one step of rounding, never more. A wrong coefficient order (the libmpeg2 layout) gives
// 8x8 block artifacts and differences of 100 and more.
#include "ipu_idec.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <random>

static void referenceIdct(const int32_t in[64], uint8_t out[64])
{
    double c[8][8], tmp[64];
    for (int x = 0; x < 8; ++x)
        for (int u = 0; u < 8; ++u)
            c[x][u] = (u == 0 ? std::sqrt(0.5) : 1.0) * 0.5 * std::cos((2 * x + 1) * u * std::numbers::pi / 16.0);
    for (int v = 0; v < 8; ++v)
        for (int x = 0; x < 8; ++x)
        {
            double s = 0;
            for (int u = 0; u < 8; ++u) s += c[x][u] * in[v * 8 + u];
            tmp[v * 8 + x] = s;
        }
    for (int x = 0; x < 8; ++x)
        for (int y = 0; y < 8; ++y)
        {
            double s = 0;
            for (int v = 0; v < 8; ++v) s += c[y][v] * tmp[v * 8 + x];
            out[y * 8 + x] = static_cast<uint8_t>(std::clamp<long>(std::lround(s), 0, 255));
        }
}

int main()
{
    int failures = 0;
    // a flat block: DC 128 (x8) gives 128 everywhere
    {
        int32_t c[64] = {};
        c[0] = 128 * 8;
        uint8_t px[64];
        ipu::idctForTest(c, px);
        bool flat = true;
        for (uint8_t p : px) flat &= p == 128;
        if (!flat) { std::printf("FAIL: a DC-only block is not flat 128\n"); ++failures; }
    }
    // random intra blocks against the textbook IDCT
    std::mt19937 rng(1);
    int worst = 0;
    long differing = 0, total = 0;
    for (int t = 0; t < 20000; ++t)
    {
        int32_t c[64] = {};
        c[0] = int(rng() % 256) * 8;
        const int n = int(rng() % 12);
        for (int k = 0; k < n; ++k) c[rng() % 64] = int(rng() % 161) - 80;
        uint8_t a[64], b[64];
        ipu::idctForTest(c, a);
        referenceIdct(c, b);
        for (int i = 0; i < 64; ++i)
        {
            const int d = std::abs(int(a[i]) - int(b[i]));
            worst = std::max(worst, d);
            differing += d != 0;
            ++total;
        }
    }
    const double share = 100.0 * double(differing) / double(total);
    std::printf("integer IDCT vs reference: largest difference %d, %.3f%% of pixels differ\n", worst, share);
    if (worst > 1 || share > 2.0) { std::printf("FAIL: the integer IDCT is not within one rounding step\n"); ++failures; }
    if (failures) return 1;
    std::printf("ipu_idct: all checks passed\n");
    return 0;
}
