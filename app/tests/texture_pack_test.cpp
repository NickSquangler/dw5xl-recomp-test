// DW5XL issue 101: the texture pack file (gs_texture_pack.h). A pack built from loose DDS and PNG replacements reads
// back exactly what the loose files give (format, size, every mip level, bytes); a changed, added or removed file
// changes the signature, so a stale pack is not opened; a damaged pack is not opened; textures not in it are absent.
#include "gs_texture_pack.h"
#include "gs_texture_mips.h"
#include "gs_texture_png.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace ps2x::gs;
namespace fs = std::filesystem;

namespace {
unsigned checks = 0, failures = 0;
void check(bool good, const std::string &what)
{
    ++checks;
    if (!good) { ++failures; std::cerr << "FAIL " << what << '\n'; }
}
void put32(std::vector<uint8_t> &b, size_t at, uint32_t v) { for (int i = 0; i < 4; ++i) b[at + size_t(i)] = uint8_t(v >> (8 * i)); }

// A legacy-header DDS: fourCC (or 32-bit RGBA when fourCC is 0), `mips` levels of counting bytes.
void writeDds(const fs::path &path, uint32_t w, uint32_t h, const char *fourCC, uint32_t mips)
{
    std::vector<uint8_t> f(128, 0);
    const uint8_t magic[4] = {'D', 'D', 'S', ' '};
    std::memcpy(f.data(), magic, 4);
    put32(f, 4, 124);
    put32(f, 8, 0x1007 | (mips > 1 ? 0x20000u : 0u));
    put32(f, 12, h);
    put32(f, 16, w);
    put32(f, 28, mips);
    put32(f, 76, 32);
    const DdsFormat format = fourCC ? DdsFormat::BC3 : DdsFormat::RGBA8;
    if (fourCC)
    {
        put32(f, 80, 0x4);
        std::memcpy(&f[84], fourCC, 4);
    }
    else
    {
        put32(f, 80, 0x41);
        put32(f, 88, 32);
        put32(f, 92, 0xFF); put32(f, 96, 0xFF00); put32(f, 100, 0xFF0000); put32(f, 104, 0xFF000000u);
    }
    const size_t bytes = ddsChainBytes(format, w, h, mips);
    for (size_t i = 0; i < bytes; ++i) f.push_back(uint8_t(i * 7u + w));
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char *>(f.data()), std::streamsize(f.size()));
}

bool same(const DdsImage &a, const DdsImage &b)
{
    return a.format == b.format && a.width == b.width && a.height == b.height && a.levels == b.levels && a.data == b.data;
}
} // namespace

int main()
{
    const fs::path dir = fs::temp_directory_path() / "dw5xl_texture_pack_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir / "replacements" / "sub");
    std::vector<PackSource> sources(4);
    sources[0] = {{0x1111, 0, 0x5e00, 0, 0}, dir / "replacements" / "a.dds"};          // BC3, level 0 only
    sources[1] = {{0x2222, 0x33, 0x2a54, 288, 48}, dir / "replacements" / "sub" / "b.dds"};   // BC3, full chain
    sources[2] = {{0x4444, 0, 0x2640, 0, 0}, dir / "replacements" / "c.dds"};          // 32-bit RGBA
    sources[3] = {{0x5555, 0, 0x2640, 0, 0}, dir / "replacements" / "d.png"};          // PNG
    writeDds(sources[0].file, 64, 32, "DXT5", 1);
    writeDds(sources[1].file, 16, 16, "DXT5", 5);
    writeDds(sources[2].file, 8, 4, nullptr, 1);
    std::vector<uint32_t> png(12 * 6);
    for (size_t i = 0; i < png.size(); ++i) png[i] = uint32_t(i * 0x01020304u) | 0xFF000000u;
    check(savePngRgba8(sources[3].file.string(), png.data(), 12, 6), "test PNG written");

    const fs::path packPath = dir / "replacements.dw5xltp";
    const uint64_t sig = packSignature(dir / "replacements", sources);
    std::atomic<size_t> progress{0};
    std::string error;
    check(buildTexturePack(packPath, sources, sig, 2, &progress, nullptr, error), "pack built (" + error + ")");
    check(progress == sources.size(), "every file counted");
    check(!fs::exists(packPath.string() + ".tmp"), "no temporary file left");

    TexturePack pack;
    check(pack.open(packPath, sig), "pack opens with its signature");
    check(pack.size() == sources.size(), "four textures in the pack (" + std::to_string(pack.size()) + ")");
    for (const PackSource &s : sources)
    {
        DdsImage loose, packed;
        std::string why;
        const bool a = loadReplacementFile(s.file, loose, why);
        const bool b = pack.read(s.key, packed);
        check(a && b, s.file.filename().string() + ": read loose and packed");
        check(same(loose, packed), s.file.filename().string() + ": packed texture identical to the loose one (" +
                                       std::to_string(packed.levels) + " levels, " + std::to_string(packed.data.size()) + " bytes)");
        check(packed.levels == fullMipCount(packed.width, packed.height), s.file.filename().string() + ": every mip level");
    }
    DdsImage none;
    check(!pack.contains({0x9999, 0, 0x5e00, 0, 0}) && !pack.read({0x9999, 0, 0x5e00, 0, 0}, none), "unknown texture absent");
    check(!pack.contains({0x2222, 0x33, 0x2a54, 0, 0}), "region is part of the key");

    // Stale: another signature is refused; a change to one file changes the signature.
    TexturePack other;
    check(!other.open(packPath, sig ^ 1u), "pack refused for other files");
    writeDds(sources[2].file, 8, 8, nullptr, 1);   // a different size
    check(packSignature(dir / "replacements", sources) != sig, "a changed file changes the signature");
    std::vector<PackSource> fewer(sources.begin(), sources.end() - 1);
    check(packSignature(dir / "replacements", fewer) != sig, "a removed file changes the signature");

    // Shine maps (specular highlights): the same PCSX2 name as a texture, a separate entry (index byte 30)
    {
        std::vector<PackSource> withShine = {sources[3], sources[3]};
        withShine[1].key.kind = ps2x::gs::kPackShine;
        withShine[1].file = dir / "replacements" / "d.spec.png";
        std::vector<uint32_t> map(4 * 4, 0xFF404040u);
        check(savePngRgba8(withShine[1].file.string(), map.data(), 4, 4), "shine map PNG written");
        const fs::path shinePath = dir / "shine.dw5xltp";
        const uint64_t shineSig = packSignature(dir / "replacements", withShine);
        check(buildTexturePack(shinePath, withShine, shineSig, 1, nullptr, nullptr, error), "pack with a shine map built");
        TexturePack sp;
        check(sp.open(shinePath, shineSig) && sp.size() == 2, "texture and shine map are two entries");
        DdsImage tex, shine;
        check(sp.read(withShine[0].key, tex) && tex.width == 12, "the texture reads as itself");
        check(sp.read(withShine[1].key, shine) && shine.width == 4 && (shine.data[0] & 0xFFu) == 0x40u,
              "the shine map reads as itself");
    }

    // Damaged: a cut-off pack is refused.
    fs::resize_file(packPath, fs::file_size(packPath) - 30, ec);
    TexturePack damaged;
    check(!damaged.open(packPath, sig), "a damaged pack is refused");

    fs::remove_all(dir, ec);
    std::cout << (failures ? "FAIL" : "PASS") << ": " << checks - failures << "/" << checks << " checks\n";
    return failures ? 1 : 0;
}
