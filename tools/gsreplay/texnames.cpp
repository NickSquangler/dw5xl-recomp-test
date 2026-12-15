// DW5XL-TEST: the PCSX2 texture names of every textured draw in a GS recording (tools/gsreplay format v2).
//
//   dw5xl_texnames <rec> [pack-list.txt]
//
// Replays the recording's uploads into the texture replacer's memory shadow and prints, per distinct texture
// (whole or region-clamped, as PCSX2 would name it), its name and how many draws used it. With a list of a
// texture pack's file names (one per line, any folder prefix), each name is marked "in pack" or not, and a summary
// says how many whole and region names the pack has: the check that our names are PCSX2's.
#include "gs/gs_record_format.h"
#include "runtime/gs/gs_backend.h"
#include "gs_texture_replace.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace GSRecord;

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: %s <rec> [pack-list.txt]\n", argv[0]);
        return 2;
    }
    try
    {
        std::set<std::string> pack;
        if (argc > 2)
        {
            std::ifstream list(argv[2]);
            for (std::string line; std::getline(list, line);)
            {
                while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
                const size_t slash = line.find_last_of("/\\");
                if (slash != std::string::npos) line = line.substr(slash + 1);
                ps2x::gs::TextureName n;
                if (ps2x::gs::GSTextureReplacer::parseFileName(line, n))
                    pack.insert(ps2x::gs::GSTextureReplacer::fileName(n));   // normalised (current region form, .png)
            }
        }

        auto replacer = ps2x::gs::GSTextureReplacer::createForTest();
        auto &memory = replacer->memory();
        std::FILE *file = std::fopen(argv[1], "rb");
        if (!file) throw std::runtime_error(std::string("cannot open ") + argv[1]);
        std::setvbuf(file, nullptr, _IOFBF, 1u << 22u);
        char magic[8]{};
        uint32_t header[2]{};
        if (std::fread(magic, 1u, 8u, file) != 8u || std::memcmp(magic, kMagic, 8u) != 0 ||
            std::fread(header, sizeof(header), 1u, file) != 1u || !supportedVersion(header[0]))
            throw std::runtime_error("not a GS recording in format v2");

        struct Use { uint64_t draws = 0; bool region = false; };
        std::map<std::string, Use> names;
        uint64_t draws = 0, unnamed = 0;
        std::vector<uint8_t> payload;
        bool initialized = false;
        for (;;)
        {
            uint8_t op = 0;
            uint32_t size = 0;
            if (std::fread(&op, 1u, 1u, file) != 1u || std::fread(&size, 4u, 1u, file) != 1u) break;
            payload.resize(size);
            if (size && std::fread(payload.data(), 1u, size, file) != size) break;
            Reader in{payload.data(), payload.data() + payload.size()};
            switch (static_cast<Op>(op))
            {
            case Op::Initialize:
            {
                uint32_t vsize = 0;
                uint64_t hash = 0;
                in.raw(vsize);
                in.raw(hash);
                memory.reset(in.cur);
                initialized = true;
                break;
            }
            case Op::BeginTransfer:
            {
                GSTransferCommand c{};
                in.get(c);
                if (initialized) memory.beginTransfer(c);
                break;
            }
            case Op::UploadImage:
            {
                uint32_t bytes = 0;
                in.raw(bytes);
                if (initialized) memory.upload(in.cur, bytes);
                break;
            }
            case Op::Submit:
            {
                int32_t round = 0;
                GSPrimitiveBatch batch{};
                in.get(round);
                in.get(batch);
                if (!initialized) break;
                const auto &s = batch.state;
                const auto &c = s.context;
                if (s.prim.tme)
                {
                    ++draws;
                    const GSTex0Reg &t = c.tex0;
                    const uint64_t tex0 = t.tbp0 | (uint64_t(t.tbw) << 14) | (uint64_t(t.psm) << 20) | (uint64_t(t.tw) << 26) |
                                          (uint64_t(t.th) << 30) | (uint64_t(t.tcc) << 34) | (uint64_t(t.tfx) << 35) |
                                          (uint64_t(t.cbp) << 37) | (uint64_t(t.cpsm) << 51) | (uint64_t(t.csm) << 55) |
                                          (uint64_t(t.csa) << 56);
                    const uint64_t texa = s.texa.ta0 | (uint64_t(s.texa.aem) << 15) | (uint64_t(s.texa.ta1) << 32);
                    ps2x::gs::TextureName n;
                    if (replacer->name(tex0, texa, n, nullptr, c.clamp))
                    {
                        Use &u = names[ps2x::gs::GSTextureReplacer::fileName(n)];
                        ++u.draws;
                        u.region = n.regionWidth || n.regionHeight;
                    }
                    else
                        ++unnamed;
                }
                memory.noteDraw(s);
                break;
            }
            default:
                break;
            }
        }
        std::fclose(file);

        size_t whole = 0, region = 0, wholeIn = 0, regionIn = 0;
        for (const auto &[name, use] : names)
        {
            const bool in = pack.count(name) != 0;
            (use.region ? region : whole) += 1;
            (use.region ? regionIn : wholeIn) += in ? 1 : 0;
            std::printf("%s %6llu draws%s%s\n", name.c_str(), (unsigned long long)use.draws, use.region ? " region" : "",
                        pack.empty() ? "" : in ? "  in pack" : "");
        }
        std::printf("textured draws %llu, not named %llu; distinct: whole %zu, region %zu\n", (unsigned long long)draws,
                    (unsigned long long)unnamed, whole, region);
        if (!pack.empty())
            std::printf("in the pack (%zu names): whole %zu of %zu, region %zu of %zu\n", pack.size(), wholeIn, whole,
                        regionIn, region);
        return 0;
    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
