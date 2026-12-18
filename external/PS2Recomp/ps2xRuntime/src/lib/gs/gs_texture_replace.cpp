#include <sstream>
// SPDX-License-Identifier: GPL-3.0-only
// DW5XL: texture dumping and replacement with PCSX2's texture names (see gs_texture_replace.h).
// ps2_runtime.h first: on Windows the renderer headers bring in <windows.h>, whose EXCEPTION_BREAKPOINT macro would
// break ps2_runtime.h's enum of the same name.
#include "ps2_runtime.h"
#include "gs_texture_replace.h"

#include "runtime/gs/ps2_gs_psmct16.h"
#include "runtime/gs/ps2_gs_psmct32.h"
#include "runtime/gs/ps2_gs_psmt4.h"
#include "runtime/gs/ps2_gs_psmt8.h"
#include "device.hpp"
#include "gs_texture_dds.h"
#include "gs_texture_mips.h"
#include "gs_texture_png.h"
#include "runtime/native/native_stage_ground.h"

#define XXH_INLINE_ALL
#include "third_party/xxhash.h"

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <system_error>
#include <thread>
#include <chrono>

namespace ps2x::gs {
namespace {

enum Psm : uint32_t
{
    CT32 = 0x00, CT24 = 0x01, CT16 = 0x02, CT16S = 0x0A, T8 = 0x13, T4 = 0x14, T8H = 0x1B, T4HL = 0x24, T4HH = 0x2C,
    Z32 = 0x30, Z24 = 0x31, Z16 = 0x32, Z16S = 0x3A,
};

struct Format
{
    uint32_t bsx = 8, bsy = 8;   // block size in texels
    uint32_t pw = 64, ph = 32;   // page size in texels
    uint32_t bits = 32;          // transfer bits per pixel
    uint32_t pal = 0;            // palette entries (indexed formats)
    bool fullMask = true;        // PCSX2 fmsk == 0xFFFFFFFF: hashed as raw blocks
    bool expandsWithTexa = false; // PCSX2 psm.fmt 24/16-bit: TEXA is part of the name
    bool supported = false;
};

Format format(uint32_t psm)
{
    Format f;
    switch (psm)
    {
    case CT32: f.supported = true; break;
    case CT24: f.supported = true; f.bits = 24; f.fullMask = false; f.expandsWithTexa = true; break;
    case CT16: case CT16S: f.supported = true; f.bsx = 16; f.ph = 64; f.bits = 16; f.fullMask = false; f.expandsWithTexa = true; break;
    case T8: f.supported = true; f.bsx = 16; f.bsy = 16; f.pw = 128; f.ph = 64; f.bits = 8; f.pal = 256; break;
    case T4: f.supported = true; f.bsx = 32; f.bsy = 16; f.pw = 128; f.ph = 128; f.bits = 4; f.pal = 16; break;
    case T8H: f.supported = true; f.bits = 8; f.pal = 256; f.fullMask = false; break;
    case T4HL: case T4HH: f.supported = true; f.bits = 4; f.pal = 16; f.fullMask = false; break;
    case Z32: f.bits = 32; break;
    case Z24: f.bits = 24; break;
    case Z16: case Z16S: f.bsx = 16; f.ph = 64; f.bits = 16; break;
    default: f.bits = 0; break;
    }
    return f;
}

constexpr uint32_t kMask = GSMemoryShadow::kBytes - 1u;

// Replacement loading (see GSTextureReplacer::lookup).
constexpr int kReadThreads = 3;
constexpr double kUploadBudgetMs = 4.0, kUploadWindowMs = 16.7;   // GPU upload work allowed per frame
constexpr size_t kReadAheadBytes = size_t(1536) << 20;           // files read ahead and waiting, at most
constexpr uint32_t kReadAheadCount = 512;                         // followers read ahead from a remembered history
constexpr size_t kHistorySessions = 8;

size_t gpuBudgetBytes()
{
    const char *v = std::getenv("PS2X_TEXTURE_VRAM_MB");   // replacement images kept on the GPU (default 6 GB)
    const unsigned long long mb = (v && *v) ? std::strtoull(v, nullptr, 10) : 6144ull;
    return size_t(std::max<unsigned long long>(mb, 256ull)) << 20;
}

// PCSX2 GSClut::Expand16 / GSBlock::ExpandBlock16: 5 bits per channel shifted up, alpha TA1 with the top bit set,
// else TA0, and with AEM a fully zero colour gets alpha 0.
uint32_t expand16(uint32_t c, uint32_t ta0, bool aem, uint32_t ta1)
{
    const uint32_t rgb = ((c & 0x1Fu) << 3) | (((c >> 5) & 0x1Fu) << 11) | (((c >> 10) & 0x1Fu) << 19);
    uint32_t a = (c & 0x8000u) ? ta1 : ta0;
    if (aem && (c & 0xFFFFu) == 0u) a = 0u;
    return rgb | (a << 24);
}
uint32_t expand24(uint32_t c, uint32_t ta0, bool aem)
{
    const uint32_t rgb = c & 0xFFFFFFu;
    return rgb | ((aem && rgb == 0u) ? 0u : ta0 << 24);
}

std::string lower(std::string s)
{
    for (char &c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------
GSMemoryShadow::GSMemoryShadow() : m_mem(kBytes, 0), m_unknown(kBlocks, 1) {}

void GSMemoryShadow::reset(const uint8_t *vram)
{
    ++m_generation;
    ++m_pageVersion.back();
    if (vram) std::memcpy(m_mem.data(), vram, kBytes);
    std::fill(m_unknown.begin(), m_unknown.end(), vram ? 0 : 1);
    m_pending.clear();
    m_lastTarget = m_lastZ = ~0ull;
}

uint32_t GSMemoryShadow::blockAddress(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y)
{
    switch (psm)
    {
    case CT16: return GSPSMCT16::addrPSMCT16(bp, bw, x, y) & kMask & ~0xFFu;
    case CT16S: return GSPSMCT16::addrPSMCT16S(bp, bw, x, y) & kMask & ~0xFFu;
    case T8: return GSPSMT8::addrPSMT8(bp, bw, x, y) & kMask & ~0xFFu;
    case T4: return (GSPSMT4::addrPSMT4(bp, bw, x, y) >> 1) & kMask & ~0xFFu;
    default: return GSPSMCT32::addrPSMCT32(bp, bw, x, y) & kMask & ~0xFFu;
    }
}

uint32_t GSMemoryShadow::read(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y) const
{
    const uint8_t *m = m_mem.data();
    auto rd32 = [&](uint32_t a) { uint32_t v; std::memcpy(&v, m + (a & kMask & ~3u), 4); return v; };
    auto rd16 = [&](uint32_t a) { uint16_t v; std::memcpy(&v, m + (a & kMask & ~1u), 2); return uint32_t(v); };
    switch (psm)
    {
    case CT32: return rd32(GSPSMCT32::addrPSMCT32(bp, bw, x, y));
    case CT24: return rd32(GSPSMCT32::addrPSMCT32(bp, bw, x, y)) & 0xFFFFFFu;
    case CT16: return rd16(GSPSMCT16::addrPSMCT16(bp, bw, x, y));
    case CT16S: return rd16(GSPSMCT16::addrPSMCT16S(bp, bw, x, y));
    case T8: return m[GSPSMT8::addrPSMT8(bp, bw, x, y) & kMask];
    case T4:
    {
        const uint32_t a = GSPSMT4::addrPSMT4(bp, bw, x, y);
        return (m[(a >> 1) & kMask] >> ((a & 1u) * 4u)) & 0xFu;
    }
    case T8H: return rd32(GSPSMCT32::addrPSMCT32(bp, bw, x, y)) >> 24;
    case T4HL: return (rd32(GSPSMCT32::addrPSMCT32(bp, bw, x, y)) >> 24) & 0xFu;
    case T4HH: return rd32(GSPSMCT32::addrPSMCT32(bp, bw, x, y)) >> 28;
    default: return 0;
    }
}

void GSMemoryShadow::write(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y, uint32_t v)
{
    ++m_generation;
    uint8_t *m = m_mem.data();
    auto wr = [&](uint32_t a, const void *src, size_t n) { std::memcpy(m + (a & kMask), src, n); };
    switch (psm)
    {
    case CT32: wr(GSPSMCT32::addrPSMCT32(bp, bw, x, y), &v, 4); break;
    case CT24: wr(GSPSMCT32::addrPSMCT32(bp, bw, x, y), &v, 3); break;
    case CT16: { const uint16_t h = uint16_t(v); wr(GSPSMCT16::addrPSMCT16(bp, bw, x, y), &h, 2); break; }
    case CT16S: { const uint16_t h = uint16_t(v); wr(GSPSMCT16::addrPSMCT16S(bp, bw, x, y), &h, 2); break; }
    case T8: m[GSPSMT8::addrPSMT8(bp, bw, x, y) & kMask] = uint8_t(v); break;
    case T4:
    {
        const uint32_t a = GSPSMT4::addrPSMT4(bp, bw, x, y);
        uint8_t &b = m[(a >> 1) & kMask];
        b = (a & 1u) ? uint8_t((b & 0x0Fu) | (v << 4)) : uint8_t((b & 0xF0u) | (v & 0xFu));
        break;
    }
    case T8H: m[(GSPSMCT32::addrPSMCT32(bp, bw, x, y) + 3u) & kMask] = uint8_t(v); break;
    case T4HL: { uint8_t &b = m[(GSPSMCT32::addrPSMCT32(bp, bw, x, y) + 3u) & kMask]; b = uint8_t((b & 0xF0u) | (v & 0xFu)); break; }
    case T4HH: { uint8_t &b = m[(GSPSMCT32::addrPSMCT32(bp, bw, x, y) + 3u) & kMask]; b = uint8_t((b & 0x0Fu) | (v << 4)); break; }
    default: break;
    }
}

void GSMemoryShadow::bumpRect(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1)
{
    const Format f = format(psm);
    if (!f.pw || !f.ph) { ++m_pageVersion.back(); return; }
    const uint32_t pages = kBlocks / 32u, pagesPerRow = std::max(1u, (bw * 64u) / f.pw);
    if (y1 / f.ph - y0 / f.ph >= pages) { ++m_pageVersion.back(); return; }
    for (uint32_t py = y0 / f.ph; py <= y1 / f.ph; ++py)
        for (uint32_t px = x0 / f.pw; px <= x1 / f.pw; ++px)
            for (uint32_t k = 0; k <= ((bp % 32u) ? 1u : 0u); ++k)   // a base inside a page spills into the next
                ++m_pageVersion[(bp / 32u + py * pagesPerRow + px + k) % pages];
}

uint64_t GSMemoryShadow::version(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t w, uint32_t h) const
{
    const Format f = format(psm);
    uint64_t v = m_pageVersion.back();
    if (!f.pw || !f.ph || !w || !h) return v;
    const uint32_t pages = kBlocks / 32u, pagesPerRow = std::max(1u, (bw * 64u) / f.pw);
    for (uint32_t py = 0; py <= (h - 1u) / f.ph && py < pages; ++py)
        for (uint32_t px = 0; px <= (w - 1u) / f.pw; ++px)
            for (uint32_t k = 0; k <= ((bp % 32u) ? 1u : 0u); ++k)
                v += m_pageVersion[(bp / 32u + py * pagesPerRow + px + k) % pages];
    return v;
}

void GSMemoryShadow::markRect(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, bool dirty)
{
    ++m_generation;
    bumpRect(psm, bp, bw, x0, y0, x1, y1);
    // Page granular: covers every format's own block arrangement inside a page.
    const Format f = format(psm);
    const uint32_t pagesPerRow = std::max(1u, (bw * 64u) / f.pw);
    for (uint32_t py = y0 / f.ph; py <= y1 / f.ph; ++py)
        for (uint32_t px = x0 / f.pw; px <= x1 / f.pw; ++px)
        {
            const uint32_t page = (bp / 32u + py * pagesPerRow + px) % (kBlocks / 32u);
            std::fill_n(m_unknown.begin() + page * 32u, 32u, uint8_t(dirty ? 1 : 0));
        }
}

void GSMemoryShadow::beginTransfer(const GSTransferCommand &c)
{
    m_transfer = c;
    m_pending.clear();
    if (c.direction == 2) localCopy(c);
}

namespace {
// Issue 109 step 4a: an uploaded image written into the shadow memory row by row. Each texel lands where write() puts
// it (same address functions, same order), and the block it lands in is marked known from that same address (the
// block of every format, H formats and CT24 included, is the written byte's address >> 8: see blockAddress()).
template <typename Store>
inline void uploadRows(uint32_t x0, uint32_t y0, uint32_t w, uint32_t h, Store store)
{
    uint64_t i = 0;
    for (uint32_t y = y0; y < y0 + h; ++y)
        for (uint32_t x = x0; x < x0 + w; ++x, ++i)
            store(x, y, i);
}
} // namespace

void GSMemoryShadow::upload(const uint8_t *data, uint32_t bytes)
{
    ++m_generation;
    if (m_transfer.direction != 0 || !data) return;
    const auto &b = m_transfer.bitbltbuf;
    const Format f = format(b.dpsm);
    const uint32_t w = m_transfer.trxreg.rrw, h = m_transfer.trxreg.rrh;
    if (!f.bits || !w || !h) return;
    const uint64_t total = uint64_t(w) * h;
    const uint8_t *s = data;
    if (!m_pending.empty() || uint64_t(bytes) * 8u < total * f.bits)
    {
        // the image in pieces: kept until it is whole
        m_pending.insert(m_pending.end(), data, data + bytes);
        if (uint64_t(m_pending.size()) * 8u < total * f.bits) return;
        s = m_pending.data();
    }
    const uint32_t x0 = m_transfer.trxpos.dsax, y0 = m_transfer.trxpos.dsay;
    if (!f.supported)
    {
        markRect(b.dpsm, b.dbp, b.dbw, x0, y0, x0 + w - 1u, y0 + h - 1u, true);   // Z formats: not texture data
    }
    else
    {
        uint8_t *m = m_mem.data();
        uint8_t *unknown = m_unknown.data();
        const uint32_t bp = b.dbp, bw = b.dbw;
        switch (b.dpsm)
        {
        case CT32:
            uploadRows(x0, y0, w, h, [&](uint32_t x, uint32_t y, uint64_t i) {
                const uint32_t a = GSPSMCT32::addrPSMCT32(bp, bw, x, y) & kMask;
                std::memcpy(m + a, s + i * 4u, 4);
                unknown[a >> 8] = 0;
            });
            break;
        case CT24:
            uploadRows(x0, y0, w, h, [&](uint32_t x, uint32_t y, uint64_t i) {
                const uint32_t a = GSPSMCT32::addrPSMCT32(bp, bw, x, y) & kMask;
                std::memcpy(m + a, s + i * 3u, 3);
                unknown[a >> 8] = 0;
            });
            break;
        case CT16:
        case CT16S:
        {
            const bool sw = b.dpsm == CT16S;
            uploadRows(x0, y0, w, h, [&](uint32_t x, uint32_t y, uint64_t i) {
                const uint32_t a = (sw ? GSPSMCT16::addrPSMCT16S(bp, bw, x, y) : GSPSMCT16::addrPSMCT16(bp, bw, x, y)) & kMask;
                std::memcpy(m + a, s + i * 2u, 2);
                unknown[a >> 8] = 0;
            });
            break;
        }
        case T8:
            uploadRows(x0, y0, w, h, [&](uint32_t x, uint32_t y, uint64_t i) {
                const uint32_t a = GSPSMT8::addrPSMT8(bp, bw, x, y) & kMask;
                m[a] = s[i];
                unknown[a >> 8] = 0;
            });
            break;
        case T4:
            uploadRows(x0, y0, w, h, [&](uint32_t x, uint32_t y, uint64_t i) {
                const uint32_t n = GSPSMT4::addrPSMT4(bp, bw, x, y);
                const uint32_t a = (n >> 1) & kMask;
                const uint32_t v = (s[i >> 1] >> ((i & 1u) * 4u)) & 0xFu;
                m[a] = (n & 1u) ? uint8_t((m[a] & 0x0Fu) | (v << 4)) : uint8_t((m[a] & 0xF0u) | v);
                unknown[a >> 8] = 0;
            });
            break;
        case T8H:
            uploadRows(x0, y0, w, h, [&](uint32_t x, uint32_t y, uint64_t i) {
                const uint32_t a = GSPSMCT32::addrPSMCT32(bp, bw, x, y);
                m[(a + 3u) & kMask] = s[i];
                unknown[(a & kMask) >> 8] = 0;
            });
            break;
        case T4HL:
        case T4HH:
        {
            const bool high = b.dpsm == T4HH;
            uploadRows(x0, y0, w, h, [&](uint32_t x, uint32_t y, uint64_t i) {
                const uint32_t a = GSPSMCT32::addrPSMCT32(bp, bw, x, y);
                const uint32_t v = (s[i >> 1] >> ((i & 1u) * 4u)) & 0xFu;
                uint8_t &t = m[(a + 3u) & kMask];
                t = high ? uint8_t((t & 0x0Fu) | (v << 4)) : uint8_t((t & 0xF0u) | v);
                unknown[(a & kMask) >> 8] = 0;
            });
            break;
        }
        default: break;
        }
    }
    bumpRect(b.dpsm, b.dbp, b.dbw, x0, y0, x0 + w - 1u, y0 + h - 1u);
    m_pending.clear();
    m_transfer.direction = 3;
}

void GSMemoryShadow::localCopy(const GSTransferCommand &c)
{
    ++m_generation;
    const auto &b = c.bitbltbuf;
    const uint32_t w = c.trxreg.rrw, h = c.trxreg.rrh;
    if (!w || !h) return;
    const uint32_t sx = c.trxpos.ssax, sy = c.trxpos.ssay, dx = c.trxpos.dsax, dy = c.trxpos.dsay;
    bumpRect(b.dpsm, b.dbp, b.dbw, dx, dy, dx + w - 1u, dy + h - 1u);
    const Format fs = format(b.spsm), fd = format(b.dpsm);
    if (!fs.supported || !fd.supported)
    {
        markRect(b.dpsm, b.dbp, b.dbw, dx, dy, dx + w - 1u, dy + h - 1u, true);
        return;
    }
    bool sourceKnown = true;
    for (uint32_t y = 0; y < h && sourceKnown; y += fs.bsy)
        for (uint32_t x = 0; x < w && sourceKnown; x += fs.bsx)
            sourceKnown = !m_unknown[blockAddress(b.spsm, b.sbp, b.sbw, sx + x, sy + y) >> 8];
    std::vector<uint32_t> tmp(size_t(w) * h);   // copy through a buffer: source and destination may overlap
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) tmp[size_t(y) * w + x] = read(b.spsm, b.sbp, b.sbw, sx + x, sy + y);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) write(b.dpsm, b.dbp, b.dbw, dx + x, dy + y, tmp[size_t(y) * w + x]);
    markRect(b.dpsm, b.dbp, b.dbw, dx, dy, dx + w - 1u, dy + h - 1u, !sourceKnown);
}

void GSMemoryShadow::noteDraw(const GSDrawState &s)
{
    const auto &c = s.context;
    const uint64_t target = uint64_t(c.frame.fbp) | (uint64_t(c.frame.fbw) << 9) | (uint64_t(c.frame.psm) << 15) |
                            (uint64_t(c.scissor.x1) << 21) | (uint64_t(c.scissor.y1) << 32) | (uint64_t(c.frame.fbmsk == ~0u) << 43);
    if (target != m_lastTarget)
    {
        m_lastTarget = target;
        if (c.frame.fbmsk != 0xFFFFFFFFu)
            markRect(c.frame.psm, c.frame.fbp * 32u, c.frame.fbw, c.scissor.x0, c.scissor.y0, c.scissor.x1, c.scissor.y1, true);
    }
    const uint64_t z = uint64_t(c.zbuf.zbp) | (uint64_t(c.zbuf.psm) << 9) | (uint64_t(c.frame.fbw) << 15) |
                       (uint64_t(c.scissor.x1) << 21) | (uint64_t(c.scissor.y1) << 32) | (uint64_t(c.zbuf.zmask) << 43);
    if (!c.zbuf.zmask && z != m_lastZ)
    {
        m_lastZ = z;
        markRect(c.zbuf.psm | 0x30u, c.zbuf.zbp * 32u, c.frame.fbw, c.scissor.x0, c.scissor.y0, c.scissor.x1, c.scissor.y1, true);
    }
}

bool GSMemoryShadow::known(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t w, uint32_t h) const
{
    const Format f = format(psm == T8H || psm == T4HL || psm == T4HH || psm == CT24 ? CT32 : psm);
    for (uint32_t y = 0; y < h; y += f.bsy)
        for (uint32_t x = 0; x < w; x += f.bsx)
            if (m_unknown[blockAddress(psm, bp, bw, x, y) >> 8]) return false;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
std::unique_ptr<GSTextureReplacer> GSTextureReplacer::createFromEnvironment()
{
    namespace fs = std::filesystem;
    const auto &io = PS2Runtime::getIoPaths();
    // PCSX2 folder names: the serial with a dash, e.g. SLUS_212.99 -> SLUS-21299.
    std::string serial = fs::path(io.elfPath).filename().string();
    for (char &c : serial) c = char(std::toupper(static_cast<unsigned char>(c)));
    serial.erase(std::remove(serial.begin(), serial.end(), '.'), serial.end());
    std::replace(serial.begin(), serial.end(), '_', '-');
    const char *root = std::getenv("PS2X_TEXTURES");
    const fs::path base = (root && *root) ? fs::path(root) : io.elfDirectory / "textures";
    const fs::path folder = base / serial;
    const char *dumpEnv = std::getenv("PS2X_TEXTURE_DUMP");
    const bool dump = dumpEnv && *dumpEnv && *dumpEnv != '0';
    std::error_code ec;
    const bool replace = fs::is_directory(folder / "replacements", ec);
    const char *censusEnv = std::getenv("PS2X_SHINE_CENSUS");   // issue 108: a folder (relative: to the working folder)
    const bool census = censusEnv && *censusEnv && std::strcmp(censusEnv, "0") != 0;
    const bool effects = fs::is_regular_file(folder / "effect_lights.txt", ec);   // issue 112
    const bool ground = fs::is_regular_file(folder / "ground_materials.txt", ec);  // issue 131
    if (!dump && !replace && !census && !effects && !ground)
        return nullptr;
    std::unique_ptr<GSTextureReplacer> r(new GSTextureReplacer(folder / "replacements", folder / "dumps", dump));
    r->scan();
    if (effects) r->loadEffectLights(folder / "effect_lights.txt");
    if (ground) r->loadGroundMaterials(folder / "ground_materials.txt", base / "materials");
    if (effects && fs::is_regular_file(folder / "flames" / "flames.txt", ec))   // issue 122: the pack's flames
    {
        std::string error;
        if (loadPackFlames(folder / "flames", r->m_packFlames, error))
            std::fprintf(stderr, "[native:lights] pack flames: %zu layers (torch %s, brazier %s), %zu textures\n",
                         r->m_packFlames.layers.size(), r->m_packFlames.hasKind(PackFlames::Torch) ? "yes" : "no",
                         r->m_packFlames.hasKind(PackFlames::Brazier) ? "yes" : "no", r->m_packFlames.textures.size());
        else
        {
            r->m_packFlames = PackFlames{};
            std::fprintf(stderr, "[native:lights] pack flames not used (NEW FIRE draws its own): %s\n", error.c_str());
        }
    }
    std::fprintf(stderr, "[gs:textures] %s: %zu replacement textures%s\n", folder.string().c_str(), r->m_files.size(),
                 dump ? ", dumping new textures" : "");
    if (census)
    {
        r->m_censusFolder = fs::path(censusEnv);
        fs::create_directories(r->m_censusFolder, ec);
        std::fprintf(stderr, "[native:shine] census of the characters' textures into %s\n",
                     fs::absolute(r->m_censusFolder, ec).string().c_str());
    }
    if (!dump && r->m_files.empty() && !census && r->m_effectLights.empty() && r->m_groundEntries.empty())
        return nullptr;
    if (!r->m_files.empty())
    {
        r->openOrBuildPack(folder);
        r->loadHistory();
        for (int i = 0; i < kReadThreads; ++i)
            r->m_workers.emplace_back([p = r.get()] { p->worker(); });
    }
    return r;
}

TextureRegion TextureRegion::fromClamp(uint64_t tex0, uint64_t clamp)
{
    // PCSX2 GSTextureCache::SourceRegion::Create, case for case (REGION_CLAMP = 2, REGION_REPEAT = 3).
    const uint32_t twl = uint32_t((tex0 >> 26) & 0xFu), thl = uint32_t((tex0 >> 30) & 0xFu);
    const uint32_t wms = uint32_t(clamp & 3u), wmt = uint32_t((clamp >> 2) & 3u);
    const uint32_t minu = uint32_t((clamp >> 4) & 0x3FFu), maxu = uint32_t((clamp >> 14) & 0x3FFu);
    const uint32_t minv = uint32_t((clamp >> 24) & 0x3FFu), maxv = uint32_t((clamp >> 34) & 0x3FFu);
    TextureRegion r;
    const auto setX = [&](uint32_t lo, uint32_t hi) { r.hasX = true; r.minX = int(lo); r.maxX = int(hi); };
    const auto setY = [&](uint32_t lo, uint32_t hi) { r.hasY = true; r.minY = int(lo); r.maxY = int(hi); };
    if (wms == 2u && maxu >= minu)
    {
        const uint32_t rw = maxu - minu + 1u;
        if (rw < (1u << twl) || maxu >= (1u << twl)) setX(minu, maxu + 1u);
    }
    else if (wms == 3u && minu != 0u)
    {
        const uint32_t rw = ((minu | maxu) - maxu) + 1u;
        if (rw < (1u << twl) || (maxu != 0u && rw <= (1u << twl))) setX(maxu, (minu | maxu) + 1u);
    }
    if (wmt == 2u && maxv >= minv)
    {
        const uint32_t rh = maxv - minv + 1u;
        if (rh < (1u << thl) || maxv >= (1u << thl)) setY(minv, maxv + 1u);
    }
    else if (wmt == 3u && minv != 0u)
    {
        const uint32_t rh = ((minv | maxv) - maxv) + 1u;
        if (rh < (1u << thl) || (maxv != 0u && rh <= (1u << thl))) setY(maxv, (minv | maxv) + 1u);
    }
    return r;
}

void TextureRegion::rect(uint64_t tex0, uint32_t &x, uint32_t &y, uint32_t &w, uint32_t &h) const
{
    const uint32_t twl = uint32_t((tex0 >> 26) & 0xFu), thl = uint32_t((tex0 >> 30) & 0xFu);
    x = hasX ? uint32_t(minX) : 0u;
    y = hasY ? uint32_t(minY) : 0u;
    w = hasX ? uint32_t(maxX - minX) : (1u << twl);
    h = hasY ? uint32_t(maxY - minY) : (1u << thl);
}

GSTextureReplacer::GSTextureReplacer(std::filesystem::path replacements, std::filesystem::path dumps, bool dump)
    : m_replacements(std::move(replacements)), m_dumps(std::move(dumps)), m_dump(dump)
{
    if (m_dump)
    {
        std::error_code ec;
        std::filesystem::create_directories(m_dumps, ec);
    }
}

void GSTextureReplacer::scan()
{
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(m_replacements, ec)) return;
    size_t skipped = 0;
    for (auto it = fs::recursive_directory_iterator(m_replacements, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::recursive_directory_iterator(); it.increment(ec))
    {
        if (!it->is_regular_file(ec)) continue;
        TextureName n;
        const std::string ext = lower(it->path().extension().string());
        if ((ext == ".png" || ext == ".dds") && parseFileName(it->path().filename().string(), n))
        {
            // One file per texture: a DDS wins over a PNG of the same name (smaller on the GPU, as PCSX2 packs ship).
            auto [entry, added] = m_files.emplace(n, it->path());
            if (!added && ext == ".dds") entry->second = it->path();
            if (added && n.shine) ++m_shineFiles, m_heightFiles += n.height ? 1u : 0u;
        }
        else
            ++skipped;
    }
    if (skipped)
        std::fprintf(stderr, "[gs:textures] %zu files not used (PNG and DDS replacements of whole textures and regions "
                             "are used: no mip-level files yet)\n", skipped);
}

std::string GSTextureReplacer::fileName(const TextureName &n)
{
    char buf[136];
    const bool region = n.regionWidth || n.regionHeight;   // PCSX2's current region form: -r<width>x<height>-
    if (n.clutHash && region)
        std::snprintf(buf, sizeof(buf), "%" PRIx64 "-%" PRIx64 "-r%ux%u-%08x.png", n.tex0Hash, n.clutHash, n.regionWidth,
                      n.regionHeight, n.bits);
    else if (region)
        std::snprintf(buf, sizeof(buf), "%" PRIx64 "-r%ux%u-%08x.png", n.tex0Hash, n.regionWidth, n.regionHeight, n.bits);
    else if (n.clutHash)
        std::snprintf(buf, sizeof(buf), "%" PRIx64 "-%" PRIx64 "-%08x.png", n.tex0Hash, n.clutHash, n.bits);
    else
        std::snprintf(buf, sizeof(buf), "%" PRIx64 "-%08x.png", n.tex0Hash, n.bits);
    if (!n.shine) return buf;
    std::string spec = buf;
    return spec.insert(spec.size() - 4, n.height ? ".height" : n.pbr ? ".pbr" : ".spec");   // issue 126: .height.png   // a shine map: <name>.spec.png (issue 118: .pbr.png)
}

bool GSTextureReplacer::parseFileName(const std::string &file, TextureName &out)
{
    // PCSX2's TEXTURE_FILENAME_(CLUT_)FORMAT_STRING and the region forms (GSTextureReplacements.cpp): the current
    // -r<width>x<height>- and the older -r<hex>- (a SourceRegion's 64 bits: only its width and height are the name).
    // Mip-level names ("-mip") are not used.
    // Some packs add text after the name (an upscaler's "_upscayl_8x_..."): PCSX2 skips such files; here the part
    // before the first underscore (never part of a PCSX2 name) is the name.
    const std::string base = file.substr(0, file.find('.'));
    // <name>.spec.<ext>: the texture's shine map (our own suffix, after the PCSX2 name)
    const bool pbr = lower(file).compare(base.size(), 5, ".pbr.") == 0;   // issue 118: its PBR map
    const bool height = lower(file).compare(base.size(), 8, ".height.") == 0;   // issue 126: its height map
    const bool shine = pbr || height || lower(file).compare(base.size(), 6, ".spec.") == 0;
    const std::string name = lower(base.substr(0, base.find('_')));
    if (name.find("-mip") != std::string::npos) return false;
    std::vector<std::string> parts;
    size_t start = 0;
    for (size_t pos; (pos = name.find('-', start)) != std::string::npos; start = pos + 1) parts.push_back(name.substr(start, pos - start));
    parts.push_back(name.substr(start));
    uint32_t regionWidth = 0, regionHeight = 0;
    bool region = false;
    if (parts.size() >= 3 && parts[parts.size() - 2].size() >= 2 && parts[parts.size() - 2][0] == 'r')
    {
        const std::string r = parts[parts.size() - 2].substr(1);
        const size_t x = r.find('x');
        const auto digits = [](const std::string &t, bool hexDigits) {
            if (t.empty() || t.size() > 16) return false;
            for (char c : t)
                if (hexDigits ? !std::isxdigit(static_cast<unsigned char>(c)) : !std::isdigit(static_cast<unsigned char>(c)))
                    return false;
            return true;
        };
        if (x != std::string::npos)
        {
            const std::string w = r.substr(0, x), h = r.substr(x + 1);
            if (!digits(w, false) || !digits(h, false)) return false;
            regionWidth = uint32_t(std::strtoul(w.c_str(), nullptr, 10));
            regionHeight = uint32_t(std::strtoul(h.c_str(), nullptr, 10));
        }
        else
        {
            if (!digits(r, true)) return false;
            const uint64_t bits = std::strtoull(r.c_str(), nullptr, 16);
            // SourceRegion: MinX:16 MaxX:16 MinY:16 MaxY:16, signed; GetWidth/GetHeight, then the u16 of HashCacheKey
            const auto s16 = [](uint64_t v) { return int(int16_t(uint16_t(v & 0xFFFFu))); };
            regionWidth = uint32_t(uint16_t(s16(bits >> 16) - s16(bits)));
            regionHeight = uint32_t(uint16_t(s16(bits >> 48) - s16(bits >> 32)));
        }
        region = true;
        parts.erase(parts.end() - 2);
    }
    const auto hex = [](const std::string &s, uint64_t &v, size_t maxDigits) {
        if (s.empty() || s.size() > maxDigits) return false;
        for (char c : s) if (!std::isxdigit(static_cast<unsigned char>(c))) return false;
        v = std::strtoull(s.c_str(), nullptr, 16);
        return true;
    };
    uint64_t a = 0, b = 0, bits = 0;
    bool ok = false;
    if (parts.size() == 2 && hex(parts[0], a, 16) && parts[1].size() == 8 && hex(parts[1], bits, 8))
        ok = true;
    else if (parts.size() == 3 && hex(parts[0], a, 16) && hex(parts[1], b, 16) && parts[2].size() == 8 && hex(parts[2], bits, 8))
        ok = true;
    if (!ok || (region && !regionWidth && !regionHeight)) return false;
    out = {a, b, uint32_t(bits) & ~0x4000u, regionWidth, regionHeight, shine, pbr, height};   // bit 14: the old TCC (see name())
    return true;
}

bool GSTextureReplacer::name(uint64_t tex0, uint64_t texa, TextureName &out, std::vector<uint32_t> *rgba, uint64_t clamp) const
{
    const uint32_t tbp = uint32_t(tex0 & 0x3FFFu), tbw = uint32_t((tex0 >> 14) & 0x3Fu), psm = uint32_t((tex0 >> 20) & 0x3Fu);
    const uint32_t twl = uint32_t((tex0 >> 26) & 0xFu), thl = uint32_t((tex0 >> 30) & 0xFu);
    const uint32_t tcc = uint32_t((tex0 >> 34) & 1u);
    const uint32_t cbp = uint32_t((tex0 >> 37) & 0x3FFFu), cpsm = uint32_t((tex0 >> 51) & 0xFu), csm = uint32_t((tex0 >> 55) & 1u);
    const uint32_t ta0 = uint32_t(texa & 0xFFu), ta1 = uint32_t((texa >> 32) & 0xFFu);
    const bool aem = ((texa >> 15) & 1u) != 0;
    const Format f = format(psm);
    const TextureRegion region = TextureRegion::fromClamp(tex0, clamp);
    if (!f.supported || twl > 10 || thl > 10) return false;
    // The texels named (PCSX2 HashTextureLevel: tw/th from the region where it has one, rect = GetRect(tw, th)).
    uint32_t rx, ry, tw, th;
    region.rect(tex0, rx, ry, tw, th);
    if (!tw || !th || rx + tw > 2048u || ry + th > 2048u) return false;
    if (!m_memory.known(psm, tbp, tbw, rx + tw, ry + th)) return false;

    // the palette, 32-bit, in index order (PCSX2 GSClut::Read32 -> m_buff32)
    std::vector<uint32_t> pal;
    if (f.pal)
    {
        if (csm != 0 || (cpsm != CT32 && cpsm != CT16 && cpsm != CT16S)) return false;   // CSM2: not used
        const bool wide = f.pal == 256;
        if (!m_memory.known(cpsm, cbp, 1, 16, wide ? 16 : 2)) return false;
        pal.resize(f.pal);
        for (uint32_t i = 0; i < f.pal; ++i)
        {
            uint32_t x, y;
            if (wide)
            {
                const uint32_t p = (i & ~0x18u) | ((i & 0x08u) << 1) | ((i & 0x10u) >> 1);   // CSM1: bits 3 and 4 swap
                x = p & 15u;
                y = p >> 4;
            }
            else
            {
                x = i & 7u;
                y = i >> 3;
            }
            const uint32_t c = m_memory.read(cpsm, cbp, 1, x, y);
            pal[i] = cpsm == CT32 ? c : expand16(c, ta0, aem, ta1);
        }
    }

    XXH3_state_t st;
    XXH3_64bits_reset(&st);
    const auto texel = [&](uint32_t v) {
        return psm == CT32 ? v : psm == CT24 ? expand24(v, ta0, aem) : expand16(v, ta0, aem, ta1);
    };
    // the block rectangle around the texels (GSVector4i::ralign<Align_Outside>(psm.bs))
    const uint32_t bl = rx / f.bsx * f.bsx, bt = ry / f.bsy * f.bsy;
    const uint32_t br = (rx + tw + f.bsx - 1u) / f.bsx * f.bsx, bb = (ry + th + f.bsy - 1u) / f.bsy * f.bsy;
    const bool expand = tw < f.bsx || th < f.bsy || !f.fullMask || (region.hasX && region.maxX > 0) ||
                        (region.hasY && region.minY > 0);
    if (!expand)
    {
        // whole GS blocks in block order (PCSX2: the blocks of the block rectangle, rows of blocks)
        for (uint32_t y = bt; y < bb; y += f.bsy)
            for (uint32_t x = bl; x < br; x += f.bsx)
                XXH3_64bits_update(&st, m_memory.data() + GSMemoryShadow::blockAddress(psm, tbp, tbw, x, y), 256u);
    }
    else
    {
        // Expanded texels of the block rectangle's rows (indices as bytes, other formats RGBA8 with TEXA); each row
        // hashed from (rx - bl) BYTES in, for tw texels: PCSX2 offsets the row pointer by that many bytes whatever
        // the texel size, and that is what its names were made with.
        const uint32_t bpt = f.pal ? 1u : 4u;
        std::vector<uint8_t> row(size_t(br - bl) * bpt);
        for (uint32_t y = ry; y < ry + th; ++y)
        {
            for (uint32_t x = bl; x < br; ++x)
            {
                const uint32_t v = m_memory.read(psm, tbp, tbw, x, y);
                if (f.pal)
                    row[x - bl] = uint8_t(v);
                else
                {
                    const uint32_t c = texel(v);
                    std::memcpy(&row[size_t(x - bl) * 4u], &c, 4);
                }
            }
            XXH3_64bits_update(&st, row.data() + (rx - bl), size_t(tw) * bpt);
        }
    }
    out.tex0Hash = XXH3_64bits_digest(&st);
    out.clutHash = f.pal ? XXH3_64bits(pal.data(), pal.size() * 4u) : 0u;
    // TEX0 PSM, TW, TH. Bit 14 was TCC in older PCSX2 versions; PCSX2 now leaves it out of names and clears it when
    // it reads older files (TextureName::RemoveUnusedBits), so one replacement serves draws with and without TCC.
    out.bits = psm | (twl << 6) | (thl << 10);
    (void)tcc;
    if (f.expandsWithTexa) out.bits |= (ta0 << 15) | (uint32_t(aem) << 23) | (ta1 << 24);
    out.regionWidth = region.hasX ? uint32_t(uint16_t(region.maxX - region.minX)) : 0u;   // HashCacheKey: u16 of GetWidth
    out.regionHeight = region.hasY ? uint32_t(uint16_t(region.maxY - region.minY)) : 0u;

    if (rgba)
    {
        rgba->resize(size_t(tw) * th);
        for (uint32_t y = 0; y < th; ++y)
            for (uint32_t x = 0; x < tw; ++x)
            {
                const uint32_t v = m_memory.read(psm, tbp, tbw, rx + x, ry + y);
                (*rgba)[size_t(y) * tw + x] = f.pal ? pal[v & (f.pal - 1u)] : texel(v);
            }
    }
    return true;
}

GSTextureReplacer::Parsed GSTextureReplacer::parse(const std::filesystem::path &file)
{
    // The same reading as the pack file's build (gs_texture_pack.cpp), so a packed texture is exactly the loose one:
    // DDS with every level it has, or PNG as RGBA8, plus the levels it lacks (issue 101 M2).
    Parsed p;
    std::string error;
    p.dds = lower(file.extension().string()) == ".dds";
    p.ok = loadReplacementFile(file, p.image, error);
    if (!p.ok) std::fprintf(stderr, "[gs:textures] cannot use %s: %s\n", file.string().c_str(), error.c_str());
    return p;
}

Vulkan::ImageHandle GSTextureReplacer::upload(Vulkan::Device &device, const TextureName &, Parsed &p)
{
    if (!p.ok) return {};
    VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    switch (p.image.format)
    {
    case DdsFormat::RGBA8: format = VK_FORMAT_R8G8B8A8_UNORM; break;
    case DdsFormat::BC1: format = VK_FORMAT_BC1_RGBA_UNORM_BLOCK; break;   // with 1-bit alpha, as DXT1 files may have
    case DdsFormat::BC2: format = VK_FORMAT_BC2_UNORM_BLOCK; break;
    case DdsFormat::BC3: format = VK_FORMAT_BC3_UNORM_BLOCK; break;
    case DdsFormat::BC7: format = VK_FORMAT_BC7_UNORM_BLOCK; break;
    }
    if (p.dds && !device.image_format_is_supported(format, VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT))
    {
        if (m_unsupportedFormats.insert(int(p.image.format)).second)
            std::fprintf(stderr, "[gs:textures] this GPU cannot sample %s textures: those DDS files are not used\n",
                         ddsFormatName(p.image.format));
        return {};
    }
    auto info = Vulkan::ImageCreateInfo::immutable_2d_image(p.image.width, p.image.height, format);
    info.misc |= kReplacementImageMisc;
    info.levels = std::max(1u, p.image.levels);   // issue 101 M2: every level (the file's and the ones made)
    std::vector<Vulkan::ImageInitialData> initial(info.levels);
    size_t at = 0;
    for (uint32_t l = 0; l < info.levels; ++l)
    {
        initial[l].data = p.image.data.data() + at;
        at += ddsLevelBytes(p.image.format, ddsMipSide(p.image.width, l), ddsMipSide(p.image.height, l));
    }
    return device.create_image(info, initial.data());
}

GSTextureReplacer::~GSTextureReplacer()
{
    {
        std::lock_guard<std::mutex> lock(m_lock);
        m_stop = true;
    }
    m_wake.notify_all();
    for (auto &t : m_workers) t.join();
    m_packStop = true;
    if (m_packBuilder.joinable()) m_packBuilder.join();
    if (m_historyFile) std::fclose(m_historyFile);
    if (censusOn() && writeCensus())
        std::fprintf(stderr, "[native:shine] census: %zu images, %llu character draws (%llu not named) -> %s\n",
                     m_census.size(), (unsigned long long)m_censusDraws, (unsigned long long)m_censusUnnamed,
                     (m_censusFolder / "census.tsv").string().c_str());
    if (censusOn() && !m_groundCensus.empty())
        std::fprintf(stderr, "[native:shine] ground census: %zu images, %llu terrain draws (%llu not named) -> %s\n",
                     m_groundCensus.size(), (unsigned long long)m_groundDraws, (unsigned long long)m_groundUnnamed,
                     (m_censusFolder / "ground.tsv").string().c_str());
}

// Issue 112: one line of effect_lights.txt: <name> fire|spark|musou r g b strength (false: a comment, empty or bad)
bool GSTextureReplacer::parseEffectLightLine(const std::string &line, TextureName &name, EffectLightEntry &entry)
{
    const std::string text = line.substr(0, line.find('#'));
    char file[128] = {}, kind[16] = {};
    float r = 1.0f, g = 1.0f, b = 1.0f, strength = 1.0f;
    const int n = std::sscanf(text.c_str(), "%127s %15s %f %f %f %f", file, kind, &r, &g, &b, &strength);
    if (n < 2 || !parseFileName(file, name)) return false;
    const std::string k = lower(kind);
    entry.kind = k == "fire" ? 1 : k == "spark" ? 2 : k == "musou" ? 3 : 0;
    if (entry.kind == 0) return false;
    if (n >= 5) { entry.color[0] = r; entry.color[1] = g; entry.color[2] = b; }
    if (n >= 6) entry.strength = strength;
    return true;
}

void GSTextureReplacer::loadEffectLights(const std::filesystem::path &file)
{
    std::ifstream in(file);
    std::string line;
    int lineNo = 0, bad = 0;
    while (std::getline(in, line))
    {
        ++lineNo;
        TextureName name;
        EffectLightEntry entry;
        if (parseEffectLightLine(line, name, entry))
            m_effectLights.emplace_back(name, entry);
        else if (line.find_first_not_of(" \t\r") != std::string::npos && line[line.find_first_not_of(" \t\r")] != '#')
            ++bad;
    }
    std::fprintf(stderr, "[native:lights] %s: %zu effect textures%s\n", file.string().c_str(), m_effectLights.size(),
                 bad ? " (some lines not understood)" : "");
}

const GSTextureReplacer::EffectLightEntry *GSTextureReplacer::effectLightNamed(const TextureName &n) const
{
    for (const auto &[listed, entry] : m_effectLights)
        if (listed.tex0Hash == n.tex0Hash && listed.bits == n.bits && (listed.clutHash == 0 || listed.clutHash == n.clutHash) &&
            listed.regionWidth == n.regionWidth && listed.regionHeight == n.regionHeight)
            return &entry;
    return nullptr;
}

const GSTextureReplacer::EffectLightEntry *GSTextureReplacer::effectLightFor(uint64_t tex0, uint64_t texa, uint64_t clamp)
{
    if (m_effectLights.empty()) return nullptr;
    const uint32_t psm = uint32_t((tex0 >> 20) & 0x3Fu), w = 1u << ((tex0 >> 26) & 0xFu), h = 1u << ((tex0 >> 30) & 0xFu);
    const uint64_t version = m_memory.version(psm, uint32_t(tex0 & 0x3FFFu), uint32_t((tex0 >> 14) & 0x3Fu), w, h) +
                             m_memory.version(uint32_t((tex0 >> 51) & 0xFu), uint32_t((tex0 >> 37) & 0x3FFFu), 1, 16, 16);
    if (m_effectNames.size() > 8192) m_effectNames.clear();
    EffectName &en = m_effectNames[{tex0, texa, clamp}];
    if (en.version != version)
    {
        en.version = version;
        TextureName name;
        en.entry = this->name(tex0, texa, name, nullptr, clamp) ? effectLightNamed(name) : nullptr;
    }
    return en.entry;
}

// Issue 131: one line of ground_materials.txt: <name> <material> [scale] [layer] (false: a comment, empty or bad)
bool GSTextureReplacer::parseGroundLine(const std::string &line, TextureName &name, std::string &material, float &scale,
                                        bool &layer)
{
    const std::string text = line.substr(0, line.find('#'));
    char file[128] = {}, mat[64] = {}, third[32] = {}, fourth[32] = {};
    const int n = std::sscanf(text.c_str(), "%127s %63s %31s %31s", file, mat, third, fourth);
    if (n < 2 || !parseFileName(file, name)) return false;
    material = mat;
    scale = 1.0f;
    layer = false;
    for (const char *word : {third, fourth})
    {
        if (!*word) continue;
        if (lower(word) == "layer") { layer = true; continue; }
        char *end = nullptr;
        const float v = std::strtof(word, &end);
        if (end == word || *end || !(v > 0.0f)) return false;
        scale = v;
    }
    return true;
}

bool GSTextureReplacer::parseGroundStageLine(const std::string &line, int &entry, int &number, std::string &material, float &scale,
                                             float *tint)
{
    std::istringstream text(line.substr(0, line.find('#')));
    std::vector<std::string> w;
    for (std::string t; text >> t;) w.push_back(t);
    scale = 1.0f;
    if (tint) tint[0] = tint[1] = tint[2] = -1.0f;
    const auto number_ = [](const std::string &t, float &v) {
        char *end = nullptr;
        v = std::strtof(t.c_str(), &end);
        return end != t.c_str() && !*end;
    };
    float e = 0.0f, n = 0.0f;
    if (w.size() < 4 || lower(w[0]) != "stage" || !number_(w[1], e) || !number_(w[2], n) || e < 0.0f || n < 0.0f || n > 127.0f ||
        e != std::floor(e) || n != std::floor(n))
        return false;
    entry = int(e);
    number = int(n);
    material = w[3];
    size_t i = 4;
    if (i < w.size() && lower(w[i]) != "tint")
    {
        if (!number_(w[i], scale) || !(scale > 0.0f)) return false;
        ++i;
    }
    if (i < w.size())
    {
        float c[3];
        if (lower(w[i]) != "tint" || w.size() != i + 4) return false;
        for (int k = 0; k < 3; ++k)
            if (!number_(w[i + 1 + size_t(k)], c[k]) || c[k] < 0.0f || c[k] > 255.0f) return false;
        if (tint) std::memcpy(tint, c, sizeof(c));
    }
    return true;
}

void GSTextureReplacer::parseMaterialText(const std::string &text, float &size, float &depth, bool *regular, float *relief)
{
    size_t start = 0;
    while (start < text.size())
    {
        const size_t end = std::min(text.find('\n', start), text.size());
        const std::string line = text.substr(start, end - start).substr(0, text.substr(start, end - start).find('#'));
        char key[32] = {};
        float v = 0.0f;
        if (std::sscanf(line.c_str(), "%31s %f", key, &v) == 2)
        {
            if (lower(key) == "size" && v > 0.0f) size = v;
            if (lower(key) == "depth" && v >= 0.0f && v < 128.0f) depth = v;
            if (relief && lower(key) == "relief" && v >= 0.0f && v < 256.0f) *relief = v;   // issue 138
        }
        char word[32] = {};
        if (regular && std::sscanf(line.c_str(), "%31s %31s", key, word) == 2 && lower(key) == "tiling") *regular = lower(word) == "regular";
        start = end + 1;
    }
}

int GSTextureReplacer::addGroundMaterial(const std::string &name, float size, float depth, std::vector<uint8_t> albedo,
                                         std::vector<uint8_t> normal, uint32_t width, uint32_t height)
{
    if (!width || !height || albedo.size() != size_t(width) * height * 4u || normal.size() != albedo.size()) return -1;
    GroundMaterial m;
    m.name = name;
    m.size = size;
    m.depth = depth;
    double sum[4] = {};
    for (size_t i = 0; i < albedo.size(); i += 4)
        for (int k = 0; k < 4; ++k) sum[k] += albedo[i + size_t(k)];
    for (int k = 0; k < 4; ++k) m.mean[k] = float(sum[k] / (255.0 * double(width) * height));
    for (DdsImage *img : {&m.albedoPixels, &m.normalPixels})
    {
        img->format = DdsFormat::RGBA8;
        img->width = width;
        img->height = height;
        img->levels = 1;
        img->data = std::move(img == &m.albedoPixels ? albedo : normal);
        completeMips(*img);
    }
    m_groundMaterials.push_back(std::move(m));
    return int(m_groundMaterials.size()) - 1;
}

bool GSTextureReplacer::loadGroundMaterials(const std::filesystem::path &file, const std::filesystem::path &materials)
{
    namespace fs = std::filesystem;
    std::ifstream in(file);
    std::string line;
    int bad = 0, missing = 0;
    std::unordered_map<std::string, int> byName;
    while (std::getline(in, line))
    {
        TextureName name;
        std::string material;
        GroundEntry entry;
        int stageEntry = -1, stageNumber = -1;
        const bool stageLine = parseGroundStageLine(line, stageEntry, stageNumber, material, entry.scale, entry.tint);
        if (!stageLine && !parseGroundLine(line, name, material, entry.scale, entry.layer))
        {
            const size_t first = line.find_first_not_of(" \t\r");
            if (first != std::string::npos && line[first] != '#') ++bad;
            continue;
        }
        auto it = byName.find(material);
        if (it == byName.end())
        {
            const fs::path folder = materials / material;
            std::vector<uint8_t> albedo, normal;
            int w = 0, h = 0, nw = 0, nh = 0;
            float size = 200.0f, depth = 3.0f;
            std::ifstream text(folder / "material.txt");
            const std::string body((std::istreambuf_iterator<char>(text)), std::istreambuf_iterator<char>());
            bool regular = false;
            float relief = -1.0f;
            parseMaterialText(body, size, depth, &regular, &relief);
            int index = -1;
            if (loadPngRgba8((folder / "albedo.png").string(), albedo, w, h) &&
                loadPngRgba8((folder / "normal.png").string(), normal, nw, nh) && w == nw && h == nh)
                index = addGroundMaterial(material, size, depth, std::move(albedo), std::move(normal), uint32_t(w), uint32_t(h));
            if (index >= 0) m_groundMaterials[size_t(index)].regular = regular;
            if (index >= 0) m_groundMaterials[size_t(index)].relief = relief >= 0.0f ? relief : depth;
            if (index < 0)
            {
                ++missing;
                std::fprintf(stderr, "[native:ground] material %s: %s not read (albedo.png, normal.png of one size)\n",
                             material.c_str(), folder.string().c_str());
            }
            it = byName.emplace(material, index).first;
        }
        if (it->second < 0) continue;
        entry.material = it->second;
        if (stageLine)
            m_groundStage.push_back({stageEntry, stageNumber, entry});
        else
            m_groundEntries.emplace_back(name, entry);
    }
    std::fprintf(stderr, "[native:ground] %s: %zu stage floor textures, %zu named ground textures, %zu materials%s%s\n",
                 file.string().c_str(), m_groundStage.size(), m_groundEntries.size(), m_groundMaterials.size(),
                 bad ? " (some lines not understood)" : "", missing ? " (some materials missing)" : "");
    return hasGroundMaterials();
}

const GSTextureReplacer::GroundEntry *GSTextureReplacer::groundFor(uint64_t tex0, uint64_t texa, uint64_t clamp)
{
    if (!m_groundStage.empty())
    {
        // The stage's floor textures by the stage file's numbers: bound when the game's stage changes, found by the
        // draw's texture address and format (TEX0's TBP0, TBW, PSM, TW, TH: the low 34 bits).
        constexpr uint64_t addressBits = (1ull << 34) - 1u;
        const uint64_t generation = native::stageGroundGeneration();
        if (generation != m_groundGeneration)
        {
            m_groundGeneration = generation;
            m_groundBound.clear();
            m_groundNames.clear();
            m_groundFallback.clear();
            if (const auto stage = native::stageGround())
            {
                for (const GroundStageLine &l : m_groundStage)
                    if (l.entry == stage->entry && size_t(l.number) < stage->textureTex0.size() && stage->textureTex0[size_t(l.number)])
                        m_groundBound.emplace_back(stage->textureTex0[size_t(l.number)] & addressBits, &l.ground);
                std::fprintf(stderr, "[native:ground] stage %d: %zu of its %zu floor textures have a material\n", stage->entry,
                             m_groundBound.size(), stage->textureTex0.size());
            }
        }
        for (const auto &[bits, entry] : m_groundBound)
            if (bits == (tex0 & addressBits)) return entry;
    }
    if (m_groundEntries.empty()) return groundFallback(tex0, texa, clamp);
    const uint32_t psm = uint32_t((tex0 >> 20) & 0x3Fu), w = 1u << ((tex0 >> 26) & 0xFu), h = 1u << ((tex0 >> 30) & 0xFu);
    const uint64_t version = m_memory.version(psm, uint32_t(tex0 & 0x3FFFu), uint32_t((tex0 >> 14) & 0x3Fu), w, h) +
                             m_memory.version(uint32_t((tex0 >> 51) & 0xFu), uint32_t((tex0 >> 37) & 0x3FFFu), 1, 16, 16);
    if (m_groundNames.size() > 8192) m_groundNames.clear();
    GroundName &gn = m_groundNames[{tex0, texa, clamp}];
    if (gn.version != version)
    {
        gn.version = version;
        gn.entry = nullptr;
        TextureName n;
        if (this->name(tex0, texa, n, nullptr, clamp))
            for (const auto &[listed, entry] : m_groundEntries)
                if (listed.tex0Hash == n.tex0Hash && listed.bits == n.bits && (listed.clutHash == 0 || listed.clutHash == n.clutHash) &&
                    listed.regionWidth == n.regionWidth && listed.regionHeight == n.regionHeight)
                {
                    gn.entry = &entry;
                    break;
                }
    }
    return gn.entry ? gn.entry : groundFallback(tex0, texa, clamp);
}

int GSTextureReplacer::groundKnown(uint64_t tex0, uint64_t texa, uint64_t clamp) const
{
    constexpr uint64_t addressBits = (1ull << 34) - 1u;
    for (const auto &[bits, entry] : m_groundBound)
        if (bits == (tex0 & addressBits)) return 1;
    const auto it = m_groundFallback.find({tex0, texa, clamp});
    return it != m_groundFallback.end() && it->second.ok ? 2 : 0;
}

const GSTextureReplacer::GroundEntry *GSTextureReplacer::groundFallback(uint64_t tex0, uint64_t texa, uint64_t clamp)
{
    if (m_groundBound.empty()) return nullptr;   // (no stage known, or none of its textures has a material)
    const uint32_t psm = uint32_t((tex0 >> 20) & 0x3Fu), w = 1u << ((tex0 >> 26) & 0xFu), h = 1u << ((tex0 >> 30) & 0xFu);
    const uint64_t version = m_memory.version(psm, uint32_t(tex0 & 0x3FFFu), uint32_t((tex0 >> 14) & 0x3Fu), w, h) +
                             m_memory.version(uint32_t((tex0 >> 51) & 0xFu), uint32_t((tex0 >> 37) & 0x3FFFu), 1, 16, 16);
    if (m_groundFallback.size() > 1024) m_groundFallback.clear();
    GroundFallback &f = m_groundFallback[{tex0, texa, clamp}];
    if (f.version == version) return f.ok ? &f.entry : nullptr;
    f.version = version;
    f.ok = false;
    TextureName n;
    std::vector<uint32_t> rgba;
    if (!this->name(tex0, texa, n, &rgba, clamp) || rgba.empty()) return nullptr;
    double sum[3] = {};
    for (const uint32_t p : rgba)
        for (int k = 0; k < 3; ++k) sum[k] += double((p >> (8 * k)) & 0xFFu);
    float mean[3];
    for (int k = 0; k < 3; ++k) mean[k] = float(sum[k] / double(rgba.size()));
    const GroundEntry *best = nullptr;
    float bestDistance = 0.0f;
    for (const auto &[bits, entry] : m_groundBound)
    {
        if (entry->tint[0] < 0.0f) continue;
        float d = 0.0f;
        for (int k = 0; k < 3; ++k) d += (entry->tint[k] - mean[k]) * (entry->tint[k] - mean[k]);
        if (!best || d < bestDistance) { best = entry; bestDistance = d; }
    }
    if (!best) best = m_groundBound.front().second;
    f.entry = *best;
    f.entry.layer = false;
    for (int k = 0; k < 3; ++k) f.entry.tint[k] = mean[k];
    f.ok = true;
    std::fprintf(stderr, "[native:ground] floor texture at %04x (%ux%u) is not in the stage's list: material %s, tint %.0f %.0f %.0f\n",
                 unsigned(tex0 & 0x3FFFu), unsigned(w), unsigned(h),
                 size_t(f.entry.material) < m_groundMaterials.size() ? m_groundMaterials[size_t(f.entry.material)].name.c_str() : "?",
                 double(mean[0]), double(mean[1]), double(mean[2]));
    return &f.entry;
}

const GSTextureReplacer::GroundMaterial *GSTextureReplacer::groundMaterial(Vulkan::Device &device, int index)
{
    if (index < 0 || size_t(index) >= m_groundMaterials.size()) return nullptr;
    GroundMaterial &m = m_groundMaterials[size_t(index)];
    for (auto [pixels, image] : {std::pair<DdsImage *, Vulkan::ImageHandle *>{&m.albedoPixels, &m.albedo}, {&m.normalPixels, &m.normal}})
    {
        if (*image || pixels->data.empty()) continue;
        auto info = Vulkan::ImageCreateInfo::immutable_2d_image(pixels->width, pixels->height, VK_FORMAT_R8G8B8A8_UNORM);
        info.levels = pixels->levels;
        std::vector<Vulkan::ImageInitialData> initial(info.levels);
        size_t offset = 0;
        for (uint32_t l = 0; l < info.levels; ++l)
        {
            initial[l].data = pixels->data.data() + offset;
            offset += ddsLevelBytes(DdsFormat::RGBA8, ddsMipSide(pixels->width, l), ddsMipSide(pixels->height, l));
        }
        *image = device.create_image(info, initial.data());
        pixels->data.clear();
        pixels->data.shrink_to_fit();
    }
    return m.albedo && m.normal ? &m : nullptr;
}

void GSTextureReplacer::countDraw(bool ground, uint64_t tex0, uint64_t texa, uint64_t clamp, char kind)
{
    if (m_censusFolder.empty()) return;
    ++(ground ? m_groundDraws : m_censusDraws);
    // named again only when the texture's or the palette's memory changed (a hash over the texels per draw is slow)
    const uint32_t psm = uint32_t((tex0 >> 20) & 0x3Fu), w = 1u << ((tex0 >> 26) & 0xFu), h = 1u << ((tex0 >> 30) & 0xFu);
    const uint64_t version = m_memory.version(psm, uint32_t(tex0 & 0x3FFFu), uint32_t((tex0 >> 14) & 0x3Fu), w, h) +
                             m_memory.version(uint32_t((tex0 >> 51) & 0xFu), uint32_t((tex0 >> 37) & 0x3FFFu), 1, 16, 16);
    if (m_censusNames.size() > 8192) m_censusNames.clear();
    CensusName &cn = m_censusNames[{tex0, texa, clamp}];
    if (cn.version != version)
    {
        cn.version = version;
        cn.ok = name(tex0, texa, cn.name, nullptr, clamp);
    }
    if (!cn.ok)
    {
        ++(ground ? m_groundUnnamed : m_censusUnnamed);
        return;
    }
    TextureName image = cn.name;
    image.clutHash = 0;
    CensusImage &ci = (ground ? m_groundCensus : m_census)[image];
    if (ci.draws++ == 0)
    {
        ci.first = cn.name;
        ci.tex0 = tex0;
        std::vector<uint32_t> rgba;
        TextureName again;
        uint32_t rx, ry, tw, th;
        TextureRegion::fromClamp(tex0, clamp).rect(tex0, rx, ry, tw, th);
        const auto path = m_censusFolder / fileName(cn.name);
        std::error_code ec;
        if (name(tex0, texa, again, &rgba, clamp) && !std::filesystem::exists(path, ec) &&
            !savePngRgba8(path.string(), rgba.data(), int(tw), int(th)))
            std::fprintf(stderr, "[native:shine] cannot write %s\n", path.string().c_str());
    }
    ci.palettes.insert(cn.name.clutHash);
    if (kind >= 'a' && kind <= 'z') ci.kinds |= 1u << (kind - 'a');
    const auto now = std::chrono::steady_clock::now();
    if (now - m_censusWritten >= std::chrono::seconds(10))
    {
        m_censusWritten = now;
        writeCensus();
    }
}

bool GSTextureReplacer::writeCensus() const
{
    if (m_censusFolder.empty()) return false;
    if (!m_groundCensus.empty()) writeGroundCensus();
    std::vector<const std::pair<const TextureName, CensusImage> *> order;
    order.reserve(m_census.size());
    for (const auto &e : m_census) order.push_back(&e);
    std::sort(order.begin(), order.end(), [](const auto *a, const auto *b) {
        if (a->second.draws != b->second.draws) return a->second.draws > b->second.draws;
        return fileName(a->first) < fileName(b->first);
    });
    const auto path = m_censusFolder / "census.tsv";
    std::FILE *f = std::fopen(path.string().c_str(), "wb");
    if (!f) return false;
    std::fprintf(f, "# issue 108 shine census: textures of character draws, most drawn first (%llu draws, %llu not named)\n",
                 (unsigned long long)m_censusDraws, (unsigned long long)m_censusUnnamed);
    std::fprintf(f, "draws\tpalettes\tmap\timage\ttexels\n");
    for (const auto *e : order)
    {
        TextureName map;
        const bool has = shineFor(e->second.first, map);
        std::string image = fileName(e->first);
        image.resize(image.size() - 4);   // without ".png": the name a map takes (+ ".spec.png")
        std::fprintf(f, "%llu\t%zu\t%s\t%s\t%s\n", (unsigned long long)e->second.draws, e->second.palettes.size(),
                     has ? "yes" : "no", image.c_str(), fileName(e->second.first).c_str());
    }
    std::fclose(f);
    return true;
}

bool GSTextureReplacer::writeGroundCensus() const
{
    // Issue 126 step 0: as census.tsv, for the decoded terrain's textures; hd: an HD replacement serves the image
    // (this palette's or every palette's), height: its height map <image>.height.png sits in the census folder or
    // beside the replacements (step 1 writes them)
    std::vector<const std::pair<const TextureName, CensusImage> *> order;
    order.reserve(m_groundCensus.size());
    for (const auto &e : m_groundCensus) order.push_back(&e);
    std::sort(order.begin(), order.end(), [](const auto *a, const auto *b) {
        if (a->second.draws != b->second.draws) return a->second.draws > b->second.draws;
        return fileName(a->first) < fileName(b->first);
    });
    const auto path = m_censusFolder / "ground.tsv";
    std::FILE *f = std::fopen(path.string().c_str(), "wb");
    if (!f) return false;
    std::fprintf(f, "# issue 126 ground census: textures of the world's 3D draws, most drawn first (%llu draws, %llu not named)\n",
                 (unsigned long long)m_groundDraws, (unsigned long long)m_groundUnnamed);
    std::fprintf(f, "draws\tpalettes\thd\timage\ttexels\tkinds\ttbp\n");
    for (const auto *e : order)
    {
        const bool hd = m_files.count(e->second.first) != 0 || m_files.count(e->first) != 0;
        std::string image = fileName(e->first);
        image.resize(image.size() - 4);
        std::string kinds;
        for (int k = 0; k < 26; ++k)
            if (e->second.kinds & (1u << k)) kinds += char('a' + k);
        std::fprintf(f, "%llu\t%zu\t%s\t%s\t%s\t%s\t%04llx %02llx\n", (unsigned long long)e->second.draws, e->second.palettes.size(),
                     hd ? "yes" : "no", image.c_str(), fileName(e->second.first).c_str(), kinds.c_str(),
                     (unsigned long long)(e->second.tex0 & 0x3FFFu), (unsigned long long)((e->second.tex0 >> 20) & 0x3Fu));
    }
    std::fclose(f);
    return true;
}

namespace
{
PackKey packKey(const TextureName &n)
{
    return {n.tex0Hash, n.clutHash, n.bits, n.regionWidth, n.regionHeight, n.height ? kPackHeight : n.pbr ? kPackPbr : n.shine ? kPackShine : kPackTexture};
}
}

void GSTextureReplacer::openOrBuildPack(const std::filesystem::path &folder)
{
    // Issue 101: the loose files packed into one file (gs_texture_pack.h). PS2X_TEXTURE_PACK=0: loose files only.
    const char *env = std::getenv("PS2X_TEXTURE_PACK");
    if (env && env[0] == '0') return;
    std::vector<PackSource> sources;
    sources.reserve(m_files.size());
    for (const auto &[name, file] : m_files) sources.push_back({packKey(name), file});
    const uint64_t signature = packSignature(m_replacements, sources);
    const std::filesystem::path path = folder / "replacements.dw5xltp";
    auto pack = std::make_unique<TexturePack>();
    if (pack->open(path, signature))
    {
        std::fprintf(stderr, "[gs:textures] pack file: %zu of %zu textures read from %s\n", pack->size(), m_files.size(),
                     path.string().c_str());
        m_pack = std::move(pack);
        return;
    }
    // Missing or built from other files: built now in the background (this session reads the loose files).
    const unsigned threads = std::max(1u, std::thread::hardware_concurrency() / 4u);
    std::fprintf(stderr, "[gs:textures] pack file: building %s from %zu loose files (%u threads, in the background; "
                         "used from the next start)\n", path.string().c_str(), sources.size(), threads);
    m_packBuilder = std::thread([this, path, sources = std::move(sources), signature, threads] {
        const auto start = std::chrono::steady_clock::now();
        std::string error;
        const bool ok = buildTexturePack(path, sources, signature, threads, &m_packProgress, &m_packStop, error);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (ok)
            std::fprintf(stderr, "[gs:textures] pack file: built (%zu files, %.0f s)\n", m_packProgress.load(), seconds);
        else
            std::fprintf(stderr, "[gs:textures] pack file: not built: %s\n", error.c_str());
    });
}

GSTextureReplacer::Parsed GSTextureReplacer::read(const TextureName &n)
{
    if (m_pack)
    {
        Parsed p;
        if (m_pack->read(packKey(n), p.image))
        {
            p.ok = true;
            p.dds = p.image.format != DdsFormat::RGBA8;
            return p;
        }
    }
    const auto file = m_files.find(n);   // m_files does not change after scan()
    return file != m_files.end() ? parse(file->second) : Parsed{};
}

void GSTextureReplacer::worker()
{
    for (;;)
    {
        TextureName n;
        {
            std::unique_lock<std::mutex> lock(m_lock);
            m_wake.wait(lock, [&] {
                return m_stop || !m_urgent.empty() || (!m_prefetch.empty() && m_readyBytes < kReadAheadBytes);
            });
            if (m_stop) return;
            if (!m_urgent.empty()) { n = m_urgent.front(); m_urgent.pop_front(); }
            else { n = m_prefetch.front(); m_prefetch.pop_front(); }
        }
        Parsed p = read(n);
        {
            std::lock_guard<std::mutex> lock(m_lock);
            m_queued.erase(n);
            m_readyBytes += p.bytes();
            m_ready[n] = std::move(p);
            m_readyOrder.push_back(n);
        }
    }
}

void GSTextureReplacer::request(const TextureName &n, bool urgent)
{
    if (m_queued.count(n) || m_ready.count(n) || m_loaded.count(n) || m_failed.count(n) || !m_files.count(n)) return;
    m_queued.insert(n);
    (urgent ? m_urgent : m_prefetch).push_back(n);
    m_wake.notify_one();
}

void GSTextureReplacer::prefetchAfter(const TextureName &n)
{
    const auto it = m_historyIndex.find(n);
    if (it == m_historyIndex.end()) return;
    // A new stretch to read ahead (usually a new level): make room by forgetting the oldest files read ahead and
    // still unused (they are read again if wanted after all).
    while (m_readyBytes > kReadAheadBytes / 2u && !m_readyOrder.empty())
    {
        const auto old = m_ready.find(m_readyOrder.front());
        m_readyOrder.pop_front();
        if (old == m_ready.end()) continue;
        m_readyBytes -= old->second.bytes();
        m_ready.erase(old);
    }
    if (m_readyOrder.size() > m_ready.size() * 2u + 64u)   // drop names already taken out of m_ready
    {
        std::deque<TextureName> kept;
        for (const auto &name : m_readyOrder)
            if (m_ready.count(name)) kept.push_back(name);
        m_readyOrder.swap(kept);
    }
    for (const auto &[session, position] : it->second)
    {
        if (!m_prefetchedFrom.insert((uint64_t(session) << 32) | position).second) continue;
        const auto &list = m_history[session];
        const uint32_t end = std::min<uint32_t>(uint32_t(list.size()), position + 1u + kReadAheadCount);
        for (uint32_t i = position + 1u; i < end; ++i) request(list[i], false);
    }
}

void GSTextureReplacer::loadHistory()
{
    const auto path = m_replacements.parent_path() / "history.txt";
    {
        std::FILE *f = std::fopen(path.string().c_str(), "rb");
        if (f)
        {
            char line[256];
            while (std::fgets(line, sizeof(line), f))
            {
                std::string text(line);
                while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
                if (text == "session") { m_history.emplace_back(); continue; }
                TextureName n;
                if (!m_history.empty() && parseFileName(text, n)) m_history.back().push_back(n);
            }
            std::fclose(f);
        }
    }
    while (!m_history.empty() && m_history.back().empty()) m_history.pop_back();
    if (m_history.size() > kHistorySessions - 1)
        m_history.erase(m_history.begin(), m_history.end() - std::ptrdiff_t(kHistorySessions - 1));
    for (uint32_t sIdx = 0; sIdx < m_history.size(); ++sIdx)
        for (uint32_t i = 0; i < m_history[sIdx].size(); ++i)
            m_historyIndex[m_history[sIdx][i]].emplace_back(sIdx, i);
    // rewrite it with the sessions kept, and start this one
    m_historyFile = std::fopen(path.string().c_str(), "wb");
    if (!m_historyFile) return;
    for (const auto &session : m_history)
    {
        std::fputs("session\n", m_historyFile);
        for (const auto &n : session) std::fprintf(m_historyFile, "%s\n", fileName(n).c_str());
    }
    std::fputs("session\n", m_historyFile);
    std::fflush(m_historyFile);
    size_t remembered = 0;
    for (const auto &session : m_history) remembered += session.size();
    std::fprintf(stderr, "[gs:textures] history: %zu earlier sessions, %zu textures to read ahead from\n", m_history.size(),
                 remembered);
}

void GSTextureReplacer::recordFirstUse(const TextureName &n)
{
    if (!m_firstUsed.insert(n).second || !m_historyFile) return;
    std::fprintf(m_historyFile, "%s\n", fileName(n).c_str());
    std::fflush(m_historyFile);
}

void GSTextureReplacer::evictGpu()
{
    const size_t budget = gpuBudgetBytes();
    if (m_gpuBytes <= budget) return;
    std::vector<std::pair<uint64_t, TextureName>> byAge;
    byAge.reserve(m_loaded.size());
    for (const auto &[n, l] : m_loaded) byAge.emplace_back(l.lastUse, n);
    std::sort(byAge.begin(), byAge.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    size_t freed = 0, count = 0;
    for (const auto &[age, n] : byAge)
    {
        if (m_gpuBytes <= budget / 10u * 8u) break;
        const auto it = m_loaded.find(n);
        m_gpuBytes -= it->second.bytes;
        freed += it->second.bytes;
        m_loaded.erase(it);   // the renderer may still hold it until it drops that texture; then it is freed
        ++count;
    }
    std::fprintf(stderr, "[gs:textures] GPU budget: released %zu least recently used replacements (%zu MB)\n", count,
                 freed >> 20);
}

Vulkan::ImageHandle GSTextureReplacer::lookup(Vulkan::Device &device, uint64_t tex0, uint64_t texa, uint64_t clamp,
                                              uint32_t x, uint32_t y, uint32_t w, uint32_t h, bool &pending)
{
    pending = false;
    ++m_lookups;
    if (!rectMatches(tex0, clamp, x, y, w, h)) return {};
    const uint32_t tw = w, th = h;
    TextureName n;
    if (!name(tex0, texa, n, nullptr, clamp)) return {};
    if (m_dump && m_dumped.insert(n).second)
    {
        std::vector<uint32_t> rgba;
        if (name(tex0, texa, n, &rgba, clamp))
        {
            const auto path = m_dumps / fileName(n);
            std::error_code ec;
            if (!std::filesystem::exists(path, ec) && !savePngRgba8(path.string(), rgba.data(), int(tw), int(th)))
                std::fprintf(stderr, "[gs:textures] cannot write %s\n", path.string().c_str());
        }
    }
    return fetch(device, n, pending);
}

bool GSTextureReplacer::rectMatches(uint64_t tex0, uint64_t clamp, uint32_t x, uint32_t y, uint32_t w, uint32_t h)
{
    // A replacement covers exactly the texels the renderer decodes: they must be PCSX2's.
    const TextureRegion region = TextureRegion::fromClamp(tex0, clamp);
    uint32_t rx, ry, tw, th;
    region.rect(tex0, rx, ry, tw, th);
    if (rx == x && ry == y && tw == w && th == h) return true;
    if (++m_rectMismatches <= 8u)
        std::fprintf(stderr, "[gs:textures] region not matched: renderer %u,%u %ux%u, PCSX2 %u,%u %ux%u (TEX0 %016" PRIx64
                             " CLAMP %011" PRIx64 ")%s\n", x, y, w, h, rx, ry, tw, th, tex0, clamp,
                     m_rectMismatches == 8u ? "; no more of these are logged" : "");
    return false;
}

bool GSTextureReplacer::shineFor(const TextureName &texture, TextureName &map, bool pbr, bool height) const
{
    // this palette's map first, then the image's map for every palette (named without the CLUT hash)
    map = texture;
    map.shine = true;
    map.pbr = pbr;
    map.height = height;
    if (m_files.count(map)) return true;
    if (!map.clutHash) return false;
    map.clutHash = 0;
    return m_files.count(map) != 0;
}

Vulkan::ImageHandle GSTextureReplacer::lookupShine(Vulkan::Device &device, uint64_t tex0, uint64_t texa, uint64_t clamp,
                                                   uint32_t x, uint32_t y, uint32_t w, uint32_t h, bool &pending,
                                                   bool wantPbr, bool *gotPbr)
{
    pending = false;
    if (gotPbr) *gotPbr = false;
    if (!m_shineFiles || !rectMatches(tex0, clamp, x, y, w, h)) return {};
    TextureName n, map;
    if (!name(tex0, texa, n, nullptr, clamp)) return {};
    if (wantPbr && shineFor(n, map, true))
    {
        if (gotPbr) *gotPbr = true;
        return fetch(device, map, pending);
    }
    if (!shineFor(n, map)) return {};
    return fetch(device, map, pending);
}

Vulkan::ImageHandle GSTextureReplacer::lookupHeight(Vulkan::Device &device, uint64_t tex0, uint64_t texa, uint64_t clamp,
                                                    uint32_t x, uint32_t y, uint32_t w, uint32_t h, bool &pending)
{
    pending = false;
    if (!m_heightFiles || !rectMatches(tex0, clamp, x, y, w, h)) return {};
    TextureName n, map;
    if (!name(tex0, texa, n, nullptr, clamp) || !shineFor(n, map, false, true)) return {};
    return fetch(device, map, pending);
}

Vulkan::ImageHandle GSTextureReplacer::fetch(Vulkan::Device &device, const TextureName &n, bool &pending)
{
    pending = false;
    const auto file = m_files.find(n);
    if (file == m_files.end() || m_failed.count(n)) return {};
    if (const auto loaded = m_loaded.find(n); loaded != m_loaded.end())
    {
        loaded->second.lastUse = ++m_useCounter;
        ++m_hits;
        return loaded->second.image;
    }
    recordFirstUse(n);

    // Read already (by a request or ahead of time)? Otherwise ask the readers and draw the original meanwhile.
    Parsed parsed;
    bool have = false;
    {
        std::lock_guard<std::mutex> lock(m_lock);
        if (const auto ready = m_ready.find(n); ready != m_ready.end())
        {
            parsed = std::move(ready->second);
            m_readyBytes -= parsed.bytes();
            m_ready.erase(ready);
            have = true;
        }
        else
            request(n, true);
        prefetchAfter(n);
    }
    // DW5XL-DEBUG issue 118: PS2X_TEXTURE_WAIT=1 waits for the texture (up to 10 s) instead of drawing the original
    // meanwhile, so replays give the same picture every run (picture comparisons with HD textures)
    static const bool s_wait = [] { const char *e = std::getenv("PS2X_TEXTURE_WAIT"); return e && *e == '1'; }();
    for (int i = 0; s_wait && !have && i < 10000; ++i)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::lock_guard<std::mutex> lock(m_lock);
        if (const auto ready = m_ready.find(n); ready != m_ready.end())
        {
            parsed = std::move(ready->second);
            m_readyBytes -= parsed.bytes();
            m_ready.erase(ready);
            have = true;
        }
    }
    if (!have)
    {
        pending = true;
        uploadAhead(device);
        return {};
    }

    // Spread GPU uploads: a few milliseconds per frame, the rest waits for the next frames.
    using Clock = std::chrono::steady_clock;
    const auto now = Clock::now();
    if (parsed.ok && !s_wait && !uploadBudgetLeft())
    {
        std::lock_guard<std::mutex> lock(m_lock);
        m_readyBytes += parsed.bytes();
        m_ready[n] = std::move(parsed);
        m_readyOrder.push_back(n);
        pending = true;
        return {};
    }
    const size_t bytes = parsed.bytes();
    Vulkan::ImageHandle image = upload(device, n, parsed);
    m_windowUsedMs += std::chrono::duration<double, std::milli>(Clock::now() - now).count();
    if (!image)
    {
        m_failed.insert(n);
        return {};
    }
    m_loaded[n] = Loaded{image, bytes, ++m_useCounter};
    m_gpuBytes += bytes;
    std::fprintf(stderr, "[gs:textures] replaced %s (%ux%u)\n", file->second.filename().string().c_str(), image->get_width(),
                 image->get_height());
    evictGpu();
    ++m_hits;
    uploadAhead(device);
    return image;
}

bool GSTextureReplacer::uploadBudgetLeft()
{
    const auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration<double, std::milli>(now - m_windowStart).count() > kUploadWindowMs)
    {
        m_windowStart = now;
        m_windowUsedMs = 0.0;
    }
    return m_windowUsedMs < kUploadBudgetMs;
}

void GSTextureReplacer::uploadAhead(Vulkan::Device &device)
{
    // Files read ahead (remembered history) are put on the GPU before the game asks for them, so they appear in
    // full detail from their first frame instead of after one more upload.
    while (uploadBudgetLeft())
    {
        TextureName n;
        Parsed parsed;
        {
            std::lock_guard<std::mutex> lock(m_lock);
            while (!m_readyOrder.empty() && !m_ready.count(m_readyOrder.front())) m_readyOrder.pop_front();
            if (m_readyOrder.empty()) return;
            n = m_readyOrder.front();
            m_readyOrder.pop_front();
            const auto it = m_ready.find(n);
            parsed = std::move(it->second);
            m_readyBytes -= parsed.bytes();
            m_ready.erase(it);
        }
        const auto t0 = std::chrono::steady_clock::now();
        const size_t bytes = parsed.bytes();
        Vulkan::ImageHandle image = upload(device, n, parsed);
        m_windowUsedMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!image)
        {
            m_failed.insert(n);
            continue;
        }
        m_loaded[n] = Loaded{image, bytes, ++m_useCounter};
        m_gpuBytes += bytes;
        evictGpu();
    }
}

} // namespace ps2x::gs
