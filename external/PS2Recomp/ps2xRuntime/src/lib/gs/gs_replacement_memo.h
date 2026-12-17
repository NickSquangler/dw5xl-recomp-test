#pragma once
// Issue 130 step 2: the HD replacement lookups of consecutive draws with one texture state, answered once.
// NativeRenderer's replacement() names a texture by its registers and the version of its pages (and palette's)
// (GSMemoryShadow::version walks every page of both) and looks that up in a hash map: three times a draw with shine
// and height maps, about 300,000 draws a second in battle. The memory shadow's generation changes whenever any page
// version can change (uploads, writes, copies, a new draw target), so while it, the registers and the replacer stay
// the same the answer stays the same: one entry per kind (replacement, shine, shine with PBR wanted, height) keeps
// the last answer. An answer still loading (not kept by the map either) is not kept. Test replacement_memo.
#include <cstdint>
#include <cstring>

namespace ps2x::gs
{
template <class Image>
class ReplacementMemo
{
public:
    enum Kind : unsigned { Plain, Shine, ShinePbr, Height, KindCount };
    struct Entry
    {
        bool valid = false;
        const void *owner = nullptr;
        uint64_t generation = 0, tex0 = 0, texa = 0, clamp = 0;
        uint32_t rect[4] = {};
        Image image{};
        bool pbr = false;
    };

    const Entry *find(Kind kind, const void *owner, uint64_t generation, uint64_t tex0, uint64_t texa, uint64_t clamp) const
    {
        const Entry &e = m_entries[kind];
        return e.valid && e.owner == owner && e.generation == generation && e.tex0 == tex0 && e.texa == texa && e.clamp == clamp
                   ? &e : nullptr;
    }
    void store(Kind kind, const void *owner, uint64_t generation, uint64_t tex0, uint64_t texa, uint64_t clamp,
               const uint32_t rect[4], const Image &image, bool pbr)
    {
        Entry &e = m_entries[kind];
        e.valid = true;
        e.owner = owner;
        e.generation = generation;
        e.tex0 = tex0; e.texa = texa; e.clamp = clamp;
        std::memcpy(e.rect, rect, sizeof(e.rect));
        e.image = image;
        e.pbr = pbr;
    }
    void forget(Kind kind) { m_entries[kind] = Entry{}; }
    void clear() { for (Entry &e : m_entries) e = Entry{}; }

private:
    Entry m_entries[KindCount];
};
} // namespace ps2x::gs
