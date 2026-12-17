// Issue 130 step 2: the replacement memo gives the answers NativeRenderer::replacement() gives without it.
// A copy of replacement()'s map logic (named by registers and page version, kept unless still loading) is run over
// random draw sequences (a few textures, the four kinds, uploads that change pages, answers that load later) twice:
// as it is, and with the memo in front keyed on the memory generation. Every answer (image, rect, pbr) must be equal,
// and the memo must answer most calls (the work it saves).
#include "gs/gs_replacement_memo.h"
#include <cstdint>
#include <cstdio>
#include <map>
#include <tuple>
#include <vector>

namespace
{
using Memo = ps2x::gs::ReplacementMemo<int>;

struct World   // the memory shadow and the replacer, reduced
{
    uint64_t generation = 0;
    std::vector<uint64_t> pageVersion = std::vector<uint64_t>(16, 0);
    std::map<std::tuple<uint64_t, unsigned>, int> loadsLeft;   // answers still loading: calls until ready
    unsigned lookups = 0;
    uint64_t version(uint64_t tex0) const { return pageVersion[tex0 % 16u] + pageVersion[(tex0 / 16u) % 16u]; }
    void upload(unsigned page) { ++pageVersion[page % 16u]; ++generation; }
    void otherChange() { ++generation; }   // a new draw target: generation moves, versions may not
    // the replacer: an image named by registers and version; some take a few calls to load
    int lookup(uint64_t tex0, uint64_t texa, unsigned kind, bool &pending, bool &pbr)
    {
        ++lookups;
        auto it = loadsLeft.find({tex0, kind});
        pending = it != loadsLeft.end() && it->second > 0;
        if (pending) { --it->second; return 0; }
        pbr = kind == Memo::ShinePbr && (tex0 & 1u);
        if (tex0 % 5u == 0u) return 0;   // no replacement
        return int((tex0 * 31u + texa * 7u + kind) * 1000u + version(tex0) % 1000u) + 1;
    }
};

struct Answer
{
    int image; uint32_t rect[4]; bool pbr;
    bool operator==(const Answer &o) const
    {
        return image == o.image && pbr == o.pbr && rect[0] == o.rect[0] && rect[1] == o.rect[1] && rect[2] == o.rect[2] && rect[3] == o.rect[3];
    }
};

struct Renderer   // replacement() as in gs_native_renderer.cpp, with or without the memo
{
    struct Kept { uint64_t version = ~0ull; int image = 0; bool pbr = false; };
    std::map<std::tuple<uint64_t, uint64_t, uint64_t, unsigned>, Kept> maps;
    Memo memo;
    bool useMemo = false;
    unsigned memoHits = 0;
    Answer replacement(World &w, uint64_t tex0, uint64_t texa, uint64_t clamp, Memo::Kind kind)
    {
        Answer a{};
        if (useMemo)
            if (const Memo::Entry *m = memo.find(kind, &w, w.generation, tex0, texa, clamp))
            {
                ++memoHits;
                a.image = m->image; a.pbr = m->pbr;
                for (int k = 0; k < 4; ++k) a.rect[k] = m->rect[k];
                return a;
            }
        for (int k = 0; k < 4; ++k) a.rect[k] = uint32_t(clamp >> (k * 8)) & 0xFFu;   // the region from CLAMP
        const uint64_t version = w.version(tex0);
        Kept &r = maps[{tex0, texa, clamp, unsigned(kind)}];
        if (r.version == version)
        {
            a.image = r.image; a.pbr = r.pbr;
            if (useMemo) memo.store(kind, &w, w.generation, tex0, texa, clamp, a.rect, a.image, a.pbr);
            return a;
        }
        bool pending = false, pbr = false;
        const int hd = w.lookup(tex0, texa, kind, pending, pbr);
        if (hd || !pending)
        {
            r.version = version; r.image = hd; r.pbr = pbr && hd;
            if (useMemo) memo.store(kind, &w, w.generation, tex0, texa, clamp, a.rect, hd, pbr && hd);
        }
        a.image = hd; a.pbr = pbr && hd;
        return a;
    }
};
} // namespace

int main()
{
    unsigned checks = 0, failures = 0;
    for (int run = 0; run < 20; ++run)
    {
        World plainWorld, memoWorld;
        Renderer plain, memo;
        memo.useMemo = true;
        uint32_t seed = 777u + uint32_t(run) * 101u;
        const auto next = [&] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
        for (int t = 0; t < 40; ++t)   // some textures load late
            if (next() % 3u == 0u)
            {
                const auto key = std::make_tuple(uint64_t(next() % 40u), unsigned(next() % 4u));
                const int calls = int(next() % 4u) + 1;
                plainWorld.loadsLeft[key] = calls;
                memoWorld.loadsLeft[key] = calls;
            }
        uint64_t tex0 = 0, texa = 0, clamp = 0;
        unsigned calls = 0;
        for (int draw = 0; draw < 50000; ++draw)
        {
            const uint32_t r = next();
            if (r % 100u < 3u) { const unsigned page = next(); plainWorld.upload(page); memoWorld.upload(page); }
            else if (r % 100u < 5u) { plainWorld.otherChange(); memoWorld.otherChange(); }
            if (draw == 0 || r % 100u >= 85u)   // a new texture state now and then (consecutive draws mostly share one)
            {
                tex0 = next() % 40u;
                texa = next() % 2u;
                clamp = (next() % 3u) * 0x01020304u;
            }
            for (unsigned k = 0; k < Memo::KindCount; ++k)
            {
                if (k == Memo::Height && (r & 1u)) continue;   // not every draw asks for every kind
                const Answer want = plain.replacement(plainWorld, tex0, texa, clamp, Memo::Kind(k));
                const Answer got = memo.replacement(memoWorld, tex0, texa, clamp, Memo::Kind(k));
                ++checks;
                ++calls;
                if (!(want == got))
                {
                    if (failures++ < 10)
                        std::fprintf(stderr, "FAIL run %d draw %d kind %u: image %d/%d pbr %d/%d\n", run, draw, k, want.image, got.image,
                                     want.pbr, got.pbr);
                }
            }
        }
        if (run == 0)
            std::fprintf(stderr, "run 0: %u calls, memo answered %u (%.0f %%), lookups %u/%u\n", calls, memo.memoHits,
                         100.0 * memo.memoHits / calls, plainWorld.lookups, memoWorld.lookups);
        ++checks;
        if (plainWorld.lookups != memoWorld.lookups) { ++failures; std::fprintf(stderr, "FAIL run %d: replacer asked %u vs %u times\n", run, plainWorld.lookups, memoWorld.lookups); }
        ++checks;
        if (memo.memoHits * 2u < calls) { ++failures; std::fprintf(stderr, "FAIL run %d: the memo answered under half the calls\n", run); }
    }
    std::printf("%s replacement_memo: %u/%u checks\n", failures ? "FAIL" : "PASS", checks - failures, checks);
    return failures ? 1 : 0;
}
