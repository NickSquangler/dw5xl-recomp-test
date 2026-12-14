// DW5XL: DDS replacement files (gs_texture_dds.h): which formats are read, the levels kept as they are (compressed)
// or as RGBA8 (uncompressed, from any 8-bit channel order), and the files refused, each with a reason.
// Optional: dw5xl_texture_dds_test <file.dds>... prints what each given file is read as (for checking real packs).
#include "gs_texture_dds.h"

#include <algorithm>
#include <cstring>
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
void put32(std::vector<uint8_t> &b, size_t at, uint32_t v)
{
    for (int i = 0; i < 4; ++i) b[at + size_t(i)] = uint8_t(v >> (8 * i));
}
uint32_t cc(const char *s) { return uint32_t(uint8_t(s[0])) | uint32_t(uint8_t(s[1])) << 8 | uint32_t(uint8_t(s[2])) << 16 | uint32_t(uint8_t(s[3])) << 24; }

struct Spec
{
    uint32_t width = 8, height = 8, mips = 1, caps2 = 0;
    uint32_t pfFlags = 0x4, fourCC = 0, bits = 0, r = 0, g = 0, b = 0, a = 0;
    bool dx10 = false;
    uint32_t dxgi = 0, dimension = 3, misc = 0, array = 1;
};
// A DDS file: the header, then `payload` (level 0 followed by any smaller levels).
std::vector<uint8_t> file(const Spec &s, const std::vector<uint8_t> &payload)
{
    std::vector<uint8_t> f(128 + (s.dx10 ? 20 : 0), 0);
    put32(f, 0, cc("DDS "));
    put32(f, 4, 124);
    put32(f, 8, 0x1007 | (s.mips > 1 ? 0x20000 : 0));
    put32(f, 12, s.height);
    put32(f, 16, s.width);
    put32(f, 28, s.mips);
    put32(f, 76, 32);
    put32(f, 80, s.dx10 ? 0x4 : s.pfFlags);
    put32(f, 84, s.dx10 ? cc("DX10") : s.fourCC);
    put32(f, 88, s.bits);
    put32(f, 92, s.r);
    put32(f, 96, s.g);
    put32(f, 100, s.b);
    put32(f, 104, s.a);
    put32(f, 108, 0x1000);
    put32(f, 112, s.caps2);
    if (s.dx10) {
        put32(f, 128, s.dxgi);
        put32(f, 132, s.dimension);
        put32(f, 136, s.misc);
        put32(f, 140, s.array);
    }
    f.insert(f.end(), payload.begin(), payload.end());
    return f;
}
std::vector<uint8_t> counting(size_t n, uint8_t start = 1)
{
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = uint8_t(start + i * 7u);
    return v;
}
bool read(const std::vector<uint8_t> &f, DdsImage &out, std::string &error) { return parseDds(f.data(), f.size(), out, error); }

void compressed(const char *what, Spec s, DdsFormat format, size_t blockBytes)
{
    const size_t level0 = size_t((s.width + 3) / 4) * ((s.height + 3) / 4) * blockBytes;
    const auto payload = counting(level0 + level0 / 4 + 64);           // level 0, then smaller levels
    DdsImage img;
    std::string error;
    const bool ok = read(file(s, payload), img, error);
    check(ok, std::string(what) + " is read (" + error + ")");
    if (!ok) return;
    check(img.format == format, std::string(what) + ": format " + ddsFormatName(img.format));
    check(img.width == s.width && img.height == s.height, std::string(what) + ": size");
    // Issue 101 M2 (texture filtering): the complete mip levels the file has are kept, level 0 first.
    uint32_t full = 1;
    while ((s.width >> full) || (s.height >> full)) ++full;
    uint32_t want = s.mips > 1 ? std::min(s.mips, full) : 1u;
    while (want > 1u && ddsChainBytes(format, s.width, s.height, want) > payload.size()) --want;
    check(img.levels == want, std::string(what) + ": " + std::to_string(img.levels) + " levels kept, " + std::to_string(want) + " complete in the file");
    check(img.data.size() == ddsChainBytes(format, s.width, s.height, want), std::string(what) + ": the kept levels' bytes (" + std::to_string(img.data.size()) + ")");
    check(std::equal(img.data.begin(), img.data.end(), payload.begin()), std::string(what) + ": blocks unchanged");
}

void refused(const char *what, const std::vector<uint8_t> &f, const char *reasonPart)
{
    DdsImage img;
    std::string error;
    const bool ok = read(f, img, error);
    check(!ok, std::string(what) + " is refused");
    check(error.find(reasonPart) != std::string::npos, std::string(what) + ": reason \"" + error + "\" mentions \"" + reasonPart + "\"");
}
} // namespace

int main(int argc, char **argv)
{
    if (argc > 1) {                                                    // read given files and report
        int bad = 0;
        for (int i = 1; i < argc; ++i) {
            DdsImage img;
            std::string error;
            if (loadDds(argv[i], img, error))
                std::cout << argv[i] << ": " << ddsFormatName(img.format) << ' ' << img.width << 'x' << img.height << ", "
                          << img.data.size() << " bytes\n";
            else { std::cout << argv[i] << ": refused: " << error << '\n'; ++bad; }
        }
        return bad ? 1 : 0;
    }
    // Compressed, legacy headers (FourCC) and DX10 headers; sRGB read as UNORM; sizes not multiples of 4.
    { Spec s; s.fourCC = cc("DXT1"); s.mips = 4; compressed("DXT1 with mips", s, DdsFormat::BC1, 8); }
    { Spec s; s.fourCC = cc("DXT3"); compressed("DXT3", s, DdsFormat::BC2, 16); }
    { Spec s; s.fourCC = cc("DXT2"); compressed("DXT2", s, DdsFormat::BC2, 16); }
    { Spec s; s.fourCC = cc("DXT5"); s.width = 4096; s.height = 2048; compressed("DXT5 4096x2048", s, DdsFormat::BC3, 16); }
    { Spec s; s.fourCC = cc("DXT4"); compressed("DXT4", s, DdsFormat::BC3, 16); }
    { Spec s; s.fourCC = cc("DXT1"); s.width = 6; s.height = 10; compressed("DXT1 6x10 (partial blocks)", s, DdsFormat::BC1, 8); }
    { Spec s; s.fourCC = cc("DXT5"); s.width = 1; s.height = 1; compressed("DXT5 1x1", s, DdsFormat::BC3, 16); }
    { Spec s; s.dx10 = true; s.dxgi = 98; s.width = 256; s.height = 128; s.mips = 9; compressed("DX10 BC7", s, DdsFormat::BC7, 16); }
    { Spec s; s.dx10 = true; s.dxgi = 99; compressed("DX10 BC7 sRGB", s, DdsFormat::BC7, 16); }
    { Spec s; s.dx10 = true; s.dxgi = 71; compressed("DX10 BC1", s, DdsFormat::BC1, 8); }
    { Spec s; s.dx10 = true; s.dxgi = 72; compressed("DX10 BC1 sRGB", s, DdsFormat::BC1, 8); }
    { Spec s; s.dx10 = true; s.dxgi = 74; compressed("DX10 BC2", s, DdsFormat::BC2, 16); }
    { Spec s; s.dx10 = true; s.dxgi = 77; compressed("DX10 BC3", s, DdsFormat::BC3, 16); }
    { Spec s; s.dx10 = true; s.dxgi = 78; compressed("DX10 BC3 sRGB", s, DdsFormat::BC3, 16); }

    // Uncompressed: every channel order ends as R, G, B, A bytes; no alpha channel gives 255.
    const std::vector<uint8_t> texel = {0x11, 0x22, 0x33, 0x44};        // the stored bytes of one texel
    auto uncompressed = [&](const char *what, const Spec &s, std::vector<uint8_t> want) {
        std::vector<uint8_t> payload;
        for (uint32_t i = 0; i < s.width * s.height; ++i) payload.insert(payload.end(), texel.begin(), texel.end());
        DdsImage img;
        std::string error;
        const bool ok = read(file(s, payload), img, error);
        check(ok, std::string(what) + " is read (" + error + ")");
        if (!ok) return;
        check(img.format == DdsFormat::RGBA8 && img.data.size() == size_t(s.width) * s.height * 4, std::string(what) + ": RGBA8 level 0");
        check(std::equal(want.begin(), want.end(), img.data.begin()) &&
                  std::equal(want.begin(), want.end(), img.data.end() - 4),
              std::string(what) + ": texel " + std::to_string(img.data[0]) + "," + std::to_string(img.data[1]) + "," +
                  std::to_string(img.data[2]) + "," + std::to_string(img.data[3]));
    };
    { Spec s; s.pfFlags = 0x41; s.bits = 32; s.r = 0xFF; s.g = 0xFF00; s.b = 0xFF0000; s.a = 0xFF000000u;
      uncompressed("RGBA masks", s, {0x11, 0x22, 0x33, 0x44}); }
    { Spec s; s.pfFlags = 0x41; s.bits = 32; s.r = 0xFF0000; s.g = 0xFF00; s.b = 0xFF; s.a = 0xFF000000u;
      uncompressed("BGRA masks (A8R8G8B8)", s, {0x33, 0x22, 0x11, 0x44}); }
    { Spec s; s.pfFlags = 0x40; s.bits = 32; s.r = 0xFF0000; s.g = 0xFF00; s.b = 0xFF;
      uncompressed("BGRX masks (X8R8G8B8)", s, {0x33, 0x22, 0x11, 0xFF}); }
    { Spec s; s.dx10 = true; s.dxgi = 28; uncompressed("DX10 R8G8B8A8", s, {0x11, 0x22, 0x33, 0x44}); }
    { Spec s; s.dx10 = true; s.dxgi = 87; uncompressed("DX10 B8G8R8A8", s, {0x33, 0x22, 0x11, 0x44}); }
    { Spec s; s.dx10 = true; s.dxgi = 88; uncompressed("DX10 B8G8R8X8", s, {0x33, 0x22, 0x11, 0xFF}); }

    // Refused, with a reason.
    { auto f = file(Spec{.fourCC = cc("DXT1")}, counting(32)); f[0] = 'X'; refused("bad magic", f, "not a DDS"); }
    refused("too short", std::vector<uint8_t>(40, 0), "not a DDS");
    { Spec s; s.fourCC = cc("DXT1"); refused("short level 0", file(s, counting(31)), "shorter"); }
    { Spec s; s.fourCC = cc("DXT1"); s.caps2 = 0x200 | 0xFC00; refused("cube map", file(s, counting(400)), "cube"); }
    { Spec s; s.dx10 = true; s.dxgi = 98; s.array = 6; refused("DX10 array", file(s, counting(2000)), "2D"); }
    { Spec s; s.dx10 = true; s.dxgi = 98; s.dimension = 4; refused("DX10 3D", file(s, counting(2000)), "2D"); }
    { Spec s; s.fourCC = cc("ATI2"); refused("ATI2 (BC5)", file(s, counting(64)), "ATI2"); }
    { Spec s; s.dx10 = true; s.dxgi = 95; refused("DX10 BC6H", file(s, counting(64)), "95"); }
    { Spec s; s.pfFlags = 0x40; s.bits = 24; s.r = 0xFF0000; s.g = 0xFF00; s.b = 0xFF; refused("24-bit", file(s, counting(256)), "24-bit"); }
    { Spec s; s.pfFlags = 0x41; s.bits = 32; s.r = 0x3FF; s.g = 0xFFC00; s.b = 0x3FF00000; s.a = 0xC0000000u;
      refused("10-bit channels", file(s, counting(256)), "masks"); }
    { Spec s; s.fourCC = cc("DXT1"); s.width = 0; refused("zero width", file(s, counting(64)), "size"); }

    std::cout << checks - failures << "/" << checks << " checks passed\n";
    return failures ? 1 : 0;
}
