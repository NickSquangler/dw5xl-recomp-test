// DW5XL: the texture replacement module's GS memory copy and PCSX2-style names (no GPU, no game data).
#include "gs_texture_replace.h"

#define XXH_INLINE_ALL
#include "third_party/xxhash.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using ps2x::gs::GSTextureReplacer;
using ps2x::gs::TextureName;
using ps2x::gs::TextureRegion;
using ps2x::gs::GSMemoryShadow;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

static GSTransferCommand upload(uint32_t dbp, uint32_t dbw, uint32_t dpsm, uint32_t x, uint32_t y, uint32_t w, uint32_t h)
{
    GSTransferCommand c{};
    c.bitbltbuf.dbp = dbp; c.bitbltbuf.dbw = uint8_t(dbw); c.bitbltbuf.dpsm = uint8_t(dpsm);
    c.trxpos.dsax = uint16_t(x); c.trxpos.dsay = uint16_t(y);
    c.trxreg.rrw = uint16_t(w); c.trxreg.rrh = uint16_t(h);
    c.direction = 0;
    return c;
}

static uint64_t tex0(uint32_t tbp, uint32_t tbw, uint32_t psm, uint32_t tw, uint32_t th, uint32_t cbp = 0, uint32_t cpsm = 0)
{
    return tbp | (uint64_t(tbw) << 14) | (uint64_t(psm) << 20) | (uint64_t(tw) << 26) | (uint64_t(th) << 30) |
           (uint64_t(cbp) << 37) | (uint64_t(cpsm) << 51);
}

static uint64_t clampBits(uint32_t wms, uint32_t wmt, uint32_t minu, uint32_t maxu, uint32_t minv, uint32_t maxv)
{
    return wms | (uint64_t(wmt) << 2) | (uint64_t(minu) << 4) | (uint64_t(maxu) << 14) | (uint64_t(minv) << 24) |
           (uint64_t(maxv) << 34);
}

int main()
{
    // issue 131 (owner 2026-12-17): ground mapping lines by stage and texture number
    {
        int entry = 0, number = 0;
        std::string material;
        float scale = 0.0f;
        CHECK(GSTextureReplacer::parseGroundStageLine("stage 2068 3 sand", entry, number, material, scale) && entry == 2068 &&
              number == 3 && material == "sand" && scale == 1.0f);
        CHECK(GSTextureReplacer::parseGroundStageLine("  Stage 2074 0 snow 2.5  # note", entry, number, material, scale) &&
              entry == 2074 && number == 0 && material == "snow" && scale == 2.5f);
        CHECK(!GSTextureReplacer::parseGroundStageLine("# stage 2068 3 sand", entry, number, material, scale));
        CHECK(!GSTextureReplacer::parseGroundStageLine("stage 2068 sand", entry, number, material, scale));
        CHECK(!GSTextureReplacer::parseGroundStageLine("stage 2068 200 sand", entry, number, material, scale));
        CHECK(!GSTextureReplacer::parseGroundStageLine("stage 2068 3 sand big", entry, number, material, scale));
        CHECK(!GSTextureReplacer::parseGroundStageLine("ef70779ffca1b202-00001dd4.png snow", entry, number, material, scale));
        // owner 2026-12-17: the material's own colour, tinted to the game picture's average (tint r g b, 0..255)
        float tint[3] = {0.0f, 0.0f, 0.0f};
        CHECK(GSTextureReplacer::parseGroundStageLine("stage 2082 4 snow tint 200 210 255", entry, number, material, scale, tint) &&
              entry == 2082 && number == 4 && material == "snow" && scale == 1.0f && tint[0] == 200.0f && tint[1] == 210.0f && tint[2] == 255.0f);
        CHECK(GSTextureReplacer::parseGroundStageLine("stage 2082 4 snow 1.5 tint 0 128 64 # x", entry, number, material, scale, tint) &&
              scale == 1.5f && tint[0] == 0.0f && tint[1] == 128.0f && tint[2] == 64.0f);
        CHECK(GSTextureReplacer::parseGroundStageLine("stage 2082 4 snow", entry, number, material, scale, tint) && tint[0] < 0.0f);
        CHECK(!GSTextureReplacer::parseGroundStageLine("stage 2082 4 snow tint 200 210", entry, number, material, scale, tint));
        CHECK(!GSTextureReplacer::parseGroundStageLine("stage 2082 4 snow tint 200 210 256", entry, number, material, scale, tint));
        CHECK(!GSTextureReplacer::parseGroundStageLine("stage 2082 4 snow tint 1 2 3 4", entry, number, material, scale, tint));
        {   // material.txt: `tiling regular` marks a pattern (paving, planks); anything else stays hex-tiled
            float size = 200.0f, depth = 3.0f;
            bool regular = false;
            GSTextureReplacer::parseMaterialText("# paving\nsize 300\ndepth 2\ntiling regular\n", size, depth, &regular);
            CHECK(size == 300.0f && depth == 2.0f && regular);
            GSTextureReplacer::parseMaterialText("size 800\ntiling hex\n", size, depth, &regular);
            CHECK(size == 800.0f && !regular);
            regular = true;
            GSTextureReplacer::parseMaterialText("size 100\n", size, depth, &regular);
            CHECK(size == 100.0f && regular);   // (no tiling line: left as the caller set it)
            GSTextureReplacer::parseMaterialText("tiling regular\n", size, depth);   // (no flag asked for)
            float relief = -1.0f;   // issue 138: the ground's relief height, its own line
            GSTextureReplacer::parseMaterialText("size 800\ndepth 3\nrelief 12\n", size, depth, &regular, &relief);
            CHECK(depth == 3.0f && relief == 12.0f);
            relief = -1.0f;
            GSTextureReplacer::parseMaterialText("size 800\ndepth 3\n", size, depth, &regular, &relief);
            CHECK(relief == -1.0f);   // (no relief line: the caller's value stays, the loader then takes the depth)
        }
    }
    // names: PCSX2's file name forms, both ways
    {
        TextureName n{0x1234abcdull, 0, 0x00004d93u}, back;
        CHECK(GSTextureReplacer::fileName(n) == "1234abcd-00004d93.png");
        // bit 14 (TCC in older PCSX2 versions) is dropped when reading, as PCSX2's RemoveUnusedBits does
        CHECK(GSTextureReplacer::parseFileName("1234abcd-00004d93.png", back) && back.tex0Hash == n.tex0Hash &&
              back.bits == 0x0d93u);
        CHECK(GSTextureReplacer::parseFileName("1234abcd-00000d93.png", back) && back.bits == 0x0d93u);
        // an upscaler's tag after the name is ignored
        CHECK(GSTextureReplacer::parseFileName("1234abcd-00000d93_upscayl_8x_high-fidelity-4x.dds", back) &&
              back.tex0Hash == 0x1234abcdull && back.bits == 0x0d93u);
        TextureName p{0xffeeddccbbaa9988ull, 0x0102030405060708ull, 0x00002513u};
        CHECK(GSTextureReplacer::fileName(p) == "ffeeddccbbaa9988-102030405060708-00002513.png");
        CHECK(GSTextureReplacer::parseFileName(GSTextureReplacer::fileName(p), back) && back == p);
        CHECK(!GSTextureReplacer::parseFileName("1234abcd-00004d93-mip1.png", back));   // mip levels: not used
        // region names: PCSX2's current -r<w>x<h>- and the older -r<SourceRegion bits>- (only width/height count)
        CHECK(GSTextureReplacer::parseFileName("1234abcd-r64x64-00004d93.png", back) && back.tex0Hash == 0x1234abcdull &&
              back.clutHash == 0 && back.regionWidth == 64 && back.regionHeight == 64 && back.bits == 0x0d93u);
        CHECK(GSTextureReplacer::parseFileName("1064590e18b8c785-5ef5da5c9df4eef2-r400000-00005dd4.dds", back) &&
              back.clutHash == 0x5ef5da5c9df4eef2ull && back.regionWidth == 64 && back.regionHeight == 0 && back.bits == 0x1dd4u);
        CHECK(GSTextureReplacer::parseFileName("102f131b9a3aba63-83a23cab3c0b61dd-r1cc01b800800000-00006a94.dds", back) &&
              back.regionWidth == 128 && back.regionHeight == 0x1cc - 0x1b8);   // 0x01cc01b8'00800000
        CHECK(GSTextureReplacer::fileName(back) == "102f131b9a3aba63-83a23cab3c0b61dd-r128x20-00002a94.png");
        TextureName q;
        CHECK(GSTextureReplacer::parseFileName(GSTextureReplacer::fileName(back), q) && q == back);
        CHECK(!(q == p));
        CHECK(!GSTextureReplacer::parseFileName("1234abcd-rzz-00004d93.png", back));
        CHECK(!GSTextureReplacer::parseFileName("1234abcd-r0x0-00004d93.png", back));
        // shine maps (issue: specular highlights): <name>.spec.png / .spec.dds, a separate name from the texture's
        CHECK(GSTextureReplacer::parseFileName("ffeeddccbbaa9988-102030405060708-00002513.spec.png", back) && back.shine &&
              back.tex0Hash == p.tex0Hash && back.clutHash == p.clutHash && back.bits == p.bits);
        CHECK(!(back == p));
        CHECK(GSTextureReplacer::fileName(back) == "ffeeddccbbaa9988-102030405060708-00002513.spec.png");
        CHECK(GSTextureReplacer::parseFileName("FFEEDDCCBBAA9988-00002513_upscayl.SPEC.dds", back) && back.shine &&
              back.clutHash == 0);
        CHECK(GSTextureReplacer::parseFileName(GSTextureReplacer::fileName(p), back) && !back.shine);
        CHECK(GSTextureReplacer::parseFileName("1234abcd-00004d93.specular.png", back) && !back.shine);   // only .spec.
        // which map a texture uses: its palette's, else the image's map named without a palette
        {
            auto r = GSTextureReplacer::createForTest();
            TextureName map;
            CHECK(!r->hasShineMaps() && !r->shineFor(p, map));
            TextureName any = p;
            any.clutHash = 0;
            any.shine = true;
            r->addFileForTest(any);
            CHECK(r->hasShineMaps());
            TextureName otherPalette = p;
            otherPalette.clutHash = 0x1111ull;
            CHECK(r->shineFor(p, map) && map == any);
            CHECK(r->shineFor(otherPalette, map) && map == any);
            TextureName own = p;
            own.shine = true;
            r->addFileForTest(own);
            CHECK(r->shineFor(p, map) && map == own);              // this palette's map wins
            CHECK(r->shineFor(otherPalette, map) && map == any);
            TextureName otherImage = p;
            otherImage.tex0Hash ^= 1u;
            CHECK(!r->shineFor(otherImage, map));
        }

        // PCSX2 SourceRegion::Create
        const uint64_t t9 = tex0(0x3900, 8, 0x14, 9, 9);
        TextureRegion g = TextureRegion::fromClamp(t9, clampBits(2, 2, 24, 39, 128, 143));
        CHECK(g.hasX && g.minX == 24 && g.maxX == 40 && g.hasY && g.minY == 128 && g.maxY == 144);
        g = TextureRegion::fromClamp(t9, clampBits(2, 2, 0, 511, 0, 511));   // the whole texture: no region
        CHECK(!g.hasX && !g.hasY);
        g = TextureRegion::fromClamp(t9, clampBits(3, 0, 7, 8, 0, 0));       // region repeat: (u & 7) | 8
        CHECK(g.hasX && g.minX == 8 && g.maxX == 16 && !g.hasY);
        g = TextureRegion::fromClamp(t9, clampBits(0, 1, 5, 9, 5, 9));       // repeat / clamp: none
        CHECK(!g.hasX && !g.hasY);
        uint32_t x, y, w, h;
        TextureRegion::fromClamp(t9, clampBits(2, 1, 24, 39, 0, 0)).rect(t9, x, y, w, h);
        CHECK(x == 24 && y == 0 && w == 16 && h == 512);
    }

    // an 8-bit texture (32x32 at block 0x1000, width 1) with a 256-colour CT32 palette (at block 0x2000)
    auto r = GSTextureReplacer::createForTest();
    std::vector<uint8_t> blank(4u << 20, 0);
    r->memory().reset(blank.data());
    std::vector<uint8_t> indices(32 * 32);
    for (size_t i = 0; i < indices.size(); ++i) indices[i] = uint8_t((i * 7u + i / 32u) & 0xFF);
    r->memory().beginTransfer(upload(0x1000, 2, 0x13, 0, 0, 32, 32));
    r->memory().upload(indices.data(), uint32_t(indices.size()));
    // the palette as games upload it: a 16x16 CT32 block in CSM1 order (entries 8-15 and 16-23 swapped per 32)
    std::vector<uint32_t> palette(256), stored(256);
    for (uint32_t i = 0; i < 256; ++i) palette[i] = 0x80000000u | (i * 0x010203u);
    for (uint32_t i = 0; i < 256; ++i)
    {
        const uint32_t p = (i & ~0x18u) | ((i & 0x08u) << 1) | ((i & 0x10u) >> 1);
        stored[p] = palette[i];
    }
    r->memory().beginTransfer(upload(0x2000, 1, 0x00, 0, 0, 16, 16));
    r->memory().upload(reinterpret_cast<const uint8_t *>(stored.data()), 256 * 4);

    TextureName n;
    std::vector<uint32_t> rgba;
    const uint64_t t8 = tex0(0x1000, 2, 0x13, 5, 5, 0x2000, 0x00);
    CHECK(r->name(t8, 0, n, &rgba));
    CHECK(n.clutHash != 0 && n.bits == (0x13u | (5u << 6) | (5u << 10)));
    bool same = rgba.size() == indices.size();
    for (size_t i = 0; same && i < indices.size(); ++i) same = rgba[i] == palette[indices[i]];
    CHECK(same);   // texels come back through the swizzle and the palette in index order
    TextureName again;
    CHECK(r->name(t8, 0x12345678ull, again) && again == n);   // TEXA is not part of an indexed texture's name
    // TCC (TEX0 bit 34) is not part of the name, as in current PCSX2: one replacement serves both kinds of draw
    TextureName withTcc;
    CHECK(r->name(t8 | (1ull << 34), 0, withTcc));
    CHECK(withTcc == n);

    // the same texels elsewhere in memory: the same name (content, not place)
    r->memory().beginTransfer(upload(0x1400, 2, 0x13, 0, 0, 32, 32));
    r->memory().upload(indices.data(), uint32_t(indices.size()));
    CHECK(r->name(tex0(0x1400, 2, 0x13, 5, 5, 0x2000, 0x00), 0, again) && again == n);
    // a different palette: same TEX0 hash, other CLUT hash
    stored[5] ^= 1u;
    r->memory().beginTransfer(upload(0x2000, 1, 0x00, 0, 0, 16, 16));
    r->memory().upload(reinterpret_cast<const uint8_t *>(stored.data()), 256 * 4);
    CHECK(r->name(t8, 0, again) && again.tex0Hash == n.tex0Hash && again.clutHash != n.clutHash);

    // 16-bit texels: expanded with TEXA (alpha TA0/TA1, AEM zeroes a fully zero colour), TEXA in the name
    {
        const uint16_t px[16 * 8] = {0x0000, 0x8000, 0x001F, 0x7C00};
        r->memory().beginTransfer(upload(0x3000, 1, 0x02, 0, 0, 16, 8));
        r->memory().upload(reinterpret_cast<const uint8_t *>(px), sizeof(px));
        const uint64_t texa = 0x40u | (1ull << 15) | (0x7Full << 32);
        CHECK(r->name(tex0(0x3000, 1, 0x02, 4, 3), texa, n, &rgba));
        CHECK(rgba[0] == 0x00000000u);           // zero colour, AEM: transparent
        CHECK(rgba[1] == 0x7F000000u);           // top bit: TA1
        CHECK(rgba[2] == 0x400000F8u);           // red, TA0
        CHECK(rgba[3] == 0x40F80000u);           // blue
        CHECK((n.bits >> 15) == (0x40u | (1u << 8) | (0x7Fu << 9)));
    }

    // region-clamped parts (PCSX2 HashTextureLevel): the 8-bit texture, texels 5..12 x 3..10
    {
        TextureName part, t8Name;
        std::vector<uint32_t> partRgba;
        CHECK(r->name(t8, 0, t8Name));
        const uint64_t clamp = clampBits(2, 2, 5, 12, 3, 10);
        CHECK(r->name(t8, 0, part, &partRgba, clamp));
        CHECK(part.regionWidth == 8 && part.regionHeight == 8 && part.bits == t8Name.bits && part.clutHash == t8Name.clutHash);
        // expanded indices, row by row, 8 bytes from x = 5 (block rectangle 0..15 x 0..15)
        XXH3_state_t st;
        XXH3_64bits_reset(&st);
        for (int yy = 3; yy < 11; ++yy) XXH3_64bits_update(&st, &indices[size_t(yy) * 32u + 5u], 8u);
        CHECK(part.tex0Hash == XXH3_64bits_digest(&st));
        bool texels = partRgba.size() == 64;
        for (int yy = 0; texels && yy < 8; ++yy)
            for (int xx = 0; xx < 8; ++xx) texels &= partRgba[size_t(yy) * 8u + xx] == palette[indices[size_t(yy + 3) * 32u + xx + 5]];
        CHECK(texels);
        CHECK(GSTextureReplacer::fileName(part).find("-r8x8-") != std::string::npos);

        // a clamp covering the whole texture names the whole texture
        TextureName whole;
        CHECK(r->name(t8, 0, whole, nullptr, clampBits(2, 2, 0, 31, 0, 31)) && whole == t8Name);

        // rows 0..15 only (no X region, from row 0): whole GS blocks of the rows, as for a whole texture
        CHECK(r->name(t8, 0, part, nullptr, clampBits(1, 2, 0, 0, 0, 15)));
        XXH3_64bits_reset(&st);
        for (uint32_t xx = 0; xx < 32; xx += 16)
            XXH3_64bits_update(&st, r->memory().data() + GSMemoryShadow::blockAddress(0x13, 0x1000, 2, xx, 0), 256u);
        CHECK(part.regionWidth == 0 && part.regionHeight == 16 && part.tex0Hash == XXH3_64bits_digest(&st));

        // texels outside the region do not change its name; inside they do
        TextureName base, after;
        CHECK(r->name(t8, 0, base, nullptr, clamp));
        const auto withChange = [&](size_t at) {
            std::vector<uint8_t> changed = indices;
            changed[at] ^= 0xFF;
            r->memory().beginTransfer(upload(0x1000, 2, 0x13, 0, 0, 32, 32));
            r->memory().upload(changed.data(), uint32_t(changed.size()));
            const bool named = r->name(t8, 0, after, nullptr, clamp);
            r->memory().beginTransfer(upload(0x1000, 2, 0x13, 0, 0, 32, 32));
            r->memory().upload(indices.data(), uint32_t(indices.size()));
            return named;
        };
        CHECK(withChange(0) && after == base);                     // (0, 0): outside
        CHECK(withChange(4u * 32u + 6u) && !(after == base));      // (6, 4): inside
        CHECK(r->name(t8, 0, after, nullptr, clamp) && after == base);
    }

    // memory the GS draws into is unknown until the game uploads there again
    {
        GSDrawState s{};
        s.context.frame.fbp = 0x1000 / 32; s.context.frame.fbw = 2; s.context.frame.psm = 0;
        s.context.scissor.x1 = 31; s.context.scissor.y1 = 31;
        s.context.zbuf.zmask = true;
        r->memory().noteDraw(s);
        CHECK(!r->name(t8, 0, again));
        r->memory().beginTransfer(upload(0x1000, 2, 0x13, 0, 0, 32, 32));
        r->memory().upload(indices.data(), uint32_t(indices.size()));
        CHECK(r->name(t8, 0, again));
    }

    // issue 108 step 0, the shine census: character draws counted per image (palettes together), the texels of the
    // first palette saved once, census.tsv most drawn first with whether a map serves the image
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path folder = fs::temp_directory_path(ec) / "dw5xl_shine_census_test";
        fs::remove_all(folder, ec);
        auto c = GSTextureReplacer::createForTest();
        CHECK(!c->censusOn());
        c->countCharacterDraw(t8, 0, 0);   // off: nothing counted, nothing written
        CHECK(!c->writeCensus());
        c->setCensusFolderForTest(folder);
        fs::create_directories(folder, ec);
        CHECK(c->censusOn());
        c->memory().reset(blank.data());
        c->memory().beginTransfer(upload(0x1000, 2, 0x13, 0, 0, 32, 32));
        c->memory().upload(indices.data(), uint32_t(indices.size()));
        c->memory().beginTransfer(upload(0x2000, 1, 0x00, 0, 0, 16, 16));
        c->memory().upload(reinterpret_cast<const uint8_t *>(stored.data()), 256 * 4);
        TextureName first;
        CHECK(c->name(t8, 0, first));
        for (int i = 0; i < 3; ++i) c->countCharacterDraw(t8, 0, 0);
        stored[7] ^= 1u;   // another palette of the same image
        c->memory().beginTransfer(upload(0x2000, 1, 0x00, 0, 0, 16, 16));
        c->memory().upload(reinterpret_cast<const uint8_t *>(stored.data()), 256 * 4);
        c->countCharacterDraw(t8, 0, 0);
        // a second image (other texels), drawn once
        std::vector<uint8_t> other(indices);
        other[0] ^= 0x55;
        c->memory().beginTransfer(upload(0x1400, 2, 0x13, 0, 0, 32, 32));
        c->memory().upload(other.data(), uint32_t(other.size()));
        TextureName second;
        const uint64_t t8b = tex0(0x1400, 2, 0x13, 5, 5, 0x2000, 0x00);
        CHECK(c->name(t8b, 0, second) && second.tex0Hash != first.tex0Hash);
        c->countCharacterDraw(t8b, 0, 0);
        const auto readAll = [&](const fs::path &p) {
            std::string text;
            if (std::FILE *f = std::fopen(p.string().c_str(), "rb"))
            {
                char buf[4096];
                for (size_t got; (got = std::fread(buf, 1, sizeof(buf), f)) > 0;) text.append(buf, got);
                std::fclose(f);
            }
            return text;
        };
        TextureName image = first;
        image.clutHash = 0;
        std::string imageName = GSTextureReplacer::fileName(image);
        imageName.resize(imageName.size() - 4);
        TextureName secondImage = second;
        secondImage.clutHash = 0;
        std::string secondName = GSTextureReplacer::fileName(secondImage);
        secondName.resize(secondName.size() - 4);
        CHECK(c->writeCensus());
        std::string text = readAll(folder / "census.tsv");
        const std::string line1 = "4\t2\tno\t" + imageName + "\t" + GSTextureReplacer::fileName(first) + "\n";
        const std::string line2 = "1\t1\tno\t" + secondName + "\t" + GSTextureReplacer::fileName(second) + "\n";
        CHECK(text.find("draws\tpalettes\tmap\timage\ttexels\n") != std::string::npos);
        CHECK(text.find(line1) != std::string::npos && text.find(line2) != std::string::npos &&
              text.find(line1) < text.find(line2));
        // the texels: a 32 x 32 PNG of the first palette, under the texture's own name
        CHECK(fs::file_size(folder / GSTextureReplacer::fileName(first), ec) > 8 && !ec);
        // with the image's map (named without a palette) the census says so
        TextureName map = image;
        map.shine = true;
        c->addFileForTest(map);
        CHECK(c->writeCensus());
        text = readAll(folder / "census.tsv");
        CHECK(text.find("4\t2\tyes\t" + imageName + "\t") != std::string::npos);
        // issue 126 step 0: terrain draws go to ground.tsv (draws, palettes, hd, image, texels, kinds: t terrain), not into census.tsv
        CHECK(!fs::exists(folder / "ground.tsv", ec));
        c->countGroundDraw(t8, 0, 0);
        c->countGroundDraw(t8, 0, 0);
        CHECK(c->writeCensus());
        text = readAll(folder / "census.tsv");
        CHECK(text.find("4\t2\tyes\t" + imageName + "\t") != std::string::npos);
        const std::string ground = readAll(folder / "ground.tsv");
        CHECK(ground.find("draws\tpalettes\thd\timage\ttexels\tkinds\ttbp\n") != std::string::npos &&
              ground.find("\tt\t1000 13\n") != std::string::npos);
        CHECK(ground.find("2\t1\tno\t" + imageName + "\t") != std::string::npos);
        CHECK(ground.find(secondName) == std::string::npos);
        c.reset();
        fs::remove_all(folder, ec);
    }

    if (failures) return 1;
    std::printf("texture_replace: all checks passed\n");
    return 0;
}
