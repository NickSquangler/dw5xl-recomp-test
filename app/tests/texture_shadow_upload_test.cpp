// SPDX-License-Identifier: GPL-3.0-only
// DW5XL fork, issue 109 step 4a: the texture replacer's copy of GS memory (GSMemoryShadow) after an upload must hold
// exactly what writing every texel one by one gave (the issue 101 way), and exactly the blocks the upload covered must
// count as known (game data, not drawn by the GS), whether the image arrives whole or in pieces, in every format.
#include "gs_texture_replace.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <set>
#include <vector>

static int g_failures = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++g_failures; } } while (0)

using ps2x::gs::GSMemoryShadow;

namespace
{
struct Psm { uint32_t psm, bits; const char *name; };
const Psm kFormats[] = {{0x00, 32, "CT32"}, {0x01, 24, "CT24"}, {0x02, 16, "CT16"}, {0x0A, 16, "CT16S"},
                        {0x13, 8, "T8"},    {0x14, 4, "T4"},    {0x1B, 8, "T8H"},   {0x24, 4, "T4HL"}, {0x2C, 4, "T4HH"}};

// the block a texel of each format lives in, as GSMemoryShadow::upload marks it known (the H formats and CT24 in CT32)
uint32_t blockOf(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y)
{
    const bool asCt32 = psm == 0x1B || psm == 0x24 || psm == 0x2C || psm == 0x01;
    return GSMemoryShadow::blockAddress(asCt32 ? 0x00 : psm, bp, bw, x, y) >> 8;
}

uint32_t texel(const std::vector<uint8_t> &data, uint32_t bits, uint64_t i)
{
    switch (bits)
    {
    case 32: { uint32_t v; std::memcpy(&v, &data[i * 4u], 4); return v; }
    case 24: return data[i * 3u] | (data[i * 3u + 1u] << 8) | (data[i * 3u + 2u] << 16);
    case 16: return data[i * 2u] | (data[i * 2u + 1u] << 8);
    case 8: return data[i];
    default: return (data[i >> 1] >> ((i & 1u) * 4u)) & 0xFu;
    }
}
} // namespace

// `bench`: time uploads of typical sizes (prints only, no pass criterion)
static int bench()
{
    auto m = std::make_unique<GSMemoryShadow>();
    struct U { uint32_t psm, w, h, bits; const char *name; } us[] = {
        {0x00, 16, 16, 32, "CT32 16x16 (palette)"}, {0x00, 8, 2, 32, "CT32 8x2 (palette)"},
        {0x14, 128, 128, 4, "T4 128x128"}, {0x13, 256, 128, 8, "T8 256x128"}, {0x00, 128, 128, 32, "CT32 128x128"}};
    for (const U &u : us)
    {
        const uint32_t bytes = u.w * u.h * u.bits / 8u;
        std::vector<uint8_t> img(bytes, 7);
        GSTransferCommand c{};
        c.direction = 0; c.bitbltbuf.dbp = 1000; c.bitbltbuf.dbw = 4; c.bitbltbuf.dpsm = u.psm;
        c.trxreg.rrw = u.w; c.trxreg.rrh = u.h;
        const int n = 20000;
        const auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < n; ++k) { m->beginTransfer(c); m->upload(img.data(), bytes); }
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / n;
        std::printf("%-22s %9.0f ns per upload\n", u.name, ns);
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc > 1 && std::strcmp(argv[1], "bench") == 0) return bench();
    std::mt19937 rng(109);
    auto fast = std::make_unique<GSMemoryShadow>(), slow = std::make_unique<GSMemoryShadow>();
    int cases = 0;
    for (const Psm &f : kFormats)
        for (int round = 0; round < 12; ++round)
        {
            fast->reset(nullptr);   // all unknown, zeros
            slow->reset(nullptr);
            // a buffer somewhere in memory, a rectangle in it (odd sizes and positions too)
            const uint32_t bw = 1u + rng() % 10u, bp = rng() % 8192u;
            const uint32_t w = 1u + rng() % 200u, h = 1u + rng() % 90u;
            const uint32_t x0 = rng() % 300u, y0 = rng() % 200u;
            const uint64_t total = uint64_t(w) * h;
            std::vector<uint8_t> image(size_t((total * f.bits + 127u) / 128u * 16u));
            for (uint8_t &b : image) b = uint8_t(rng());
            // what writing texel by texel gives
            std::set<uint32_t> blocks;
            for (uint64_t i = 0; i < total; ++i)
            {
                const uint32_t x = x0 + uint32_t(i % w), y = y0 + uint32_t(i / w);
                slow->write(f.psm, bp, bw, x, y, texel(image, f.bits, i));
                blocks.insert(blockOf(f.psm, bp, bw, x, y));
            }
            GSTransferCommand c{};
            c.direction = 0;
            c.bitbltbuf.dbp = bp; c.bitbltbuf.dbw = bw; c.bitbltbuf.dpsm = f.psm;
            c.trxpos.dsax = x0; c.trxpos.dsay = y0;
            c.trxreg.rrw = w; c.trxreg.rrh = h;
            fast->beginTransfer(c);
            const uint64_t generation = fast->generation();
            if (round % 2 == 0)
                fast->upload(image.data(), uint32_t(image.size()));   // whole
            else
                for (size_t at = 0; at < image.size();)               // in pieces of whole quadwords
                {
                    const size_t n = std::min(image.size() - at, size_t(16u * (1u + rng() % 40u)));
                    fast->upload(image.data() + at, uint32_t(n));
                    at += n;
                }
            const bool same = std::memcmp(fast->data(), slow->data(), GSMemoryShadow::kBytes) == 0;
            bool knownRight = true;
            for (uint32_t b = 0; b < GSMemoryShadow::kBlocks && knownRight; ++b)
                knownRight = fast->known(0x00, b, 1, 8, 8) == (blocks.count(b) != 0);
            if (!same || !knownRight)
                std::printf("%s bp=%u bw=%u %ux%u at %u,%u %s: memory %s, known blocks %s\n", f.name, bp, bw, w, h, x0, y0,
                            round % 2 ? "pieces" : "whole", same ? "same" : "DIFFERENT", knownRight ? "right" : "WRONG");
            CHECK(same);
            CHECK(knownRight);
            CHECK(fast->generation() != generation);
            ++cases;
        }
    std::printf("%d uploads in %zu formats compared\n", cases, sizeof(kFormats) / sizeof(kFormats[0]));
    std::printf(g_failures ? "FAIL\n" : "PASS\n");
    return g_failures ? 1 : 0;
}
