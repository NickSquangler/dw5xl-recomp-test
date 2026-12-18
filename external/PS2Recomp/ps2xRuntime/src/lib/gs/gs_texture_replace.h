// SPDX-License-Identifier: GPL-3.0-only
// DW5XL: texture dumping and replacement for the Vulkan GS, with PCSX2's texture names.
//
// A texture is named like PCSX2 names it (GSTextureCache::HashCacheKey / GSTextureReplacements):
//   <TEX0 hash>-<bits>.png               textures without a palette
//   <TEX0 hash>-<CLUT hash>-<bits>.png    palette textures
//   ...-r<width>x<height>-<bits>.png      a region-clamped part of a texture (PCSX2 GSTextureCache::SourceRegion;
//                                         older packs write the region's whole 64-bit value: -r<hex>-, also read)
//   <any of these>.spec.png / .spec.dds   a shine map (specular highlights, not a PCSX2 name): red = how shiny,
//                                         alpha = how sharp (opaque: the default); a palette texture's map named
//                                         without the CLUT hash serves every palette of that image
// where the TEX0 hash is XXH3-64 over the texture's GS memory (whole blocks for 32-bit and 8/4-bit indexed formats;
// the expanded texels for 24/16-bit, 8H/4HL/4HH and textures smaller than a block), the CLUT hash is XXH3-64 over
// the 16 or 256 palette colours expanded to 32 bits, and bits packs PSM, TW, TH and (16/24-bit only) TEXA. So a
// texture pack made with PCSX2 for the same disc can be used as it is, and our dumps can be edited with the same tools.
//
// The GPU renderer keeps GS memory on the GPU, so this keeps its own copy of what the game uploads (image
// transfers and local copies). Memory the GS draws into is marked unknown: textures that read it (render targets
// used as textures) are left alone, as PCSX2 does.
//
// Folders (PCSX2's layout): <textures>/<SERIAL>/replacements (searched recursively) and <textures>/<SERIAL>/dumps,
// <textures> = PS2X_TEXTURES or "textures" next to the game files, SERIAL like "SLUS-21299". PS2X_TEXTURE_DUMP=1
// writes every new texture (PNG). Replacements: PNG, and DDS (BC1/BC2/BC3/BC7 go to the GPU compressed; see
// gs_texture_dds.h) of whole textures and of region-clamped parts (HUD and menu pieces of a shared sheet); with both
// for one name, the DDS is used. Mip-level names are not used.
#pragma once

#include "runtime/gs/gs_types.h"
#include "gs_texture_dds.h"
#include "gs_pack_flames.h"
#include "gs_texture_pack.h"
#include "image.hpp"

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <thread>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Vulkan { class Device; }

namespace ps2x::gs {

// Marks replacement images (ImageCreateInfo::misc; the same bit as ParallelGS::GSInterface::kReplacementImageMisc,
// patch 0007): a misc bit Granite does not use, so it fits every format, compressed ones included.
constexpr unsigned kReplacementImageMisc = 1u << 30;

struct TextureName
{
    uint64_t tex0Hash = 0;
    uint64_t clutHash = 0;   // 0 without a palette
    uint32_t bits = 0;       // PSM:6 TW:4 TH:4 TCC:1 TA0:8 AEM:1 TA1:8
    uint32_t regionWidth = 0, regionHeight = 0;   // a region-clamped part: its size (0 on an axis without a region)
    bool shine = false;      // the texture's shine map (.spec), not its picture
    bool pbr = false;        // issue 118: with shine, its PBR map (.pbr: roughness, metalness, normal) instead
    bool height = false;     // issue 126: with shine, its height map (.height: 128 the surface, darker deeper) instead
    bool operator==(const TextureName &o) const
    {
        return tex0Hash == o.tex0Hash && clutHash == o.clutHash && bits == o.bits && regionWidth == o.regionWidth &&
               regionHeight == o.regionHeight && shine == o.shine && pbr == o.pbr && height == o.height;
    }
};
struct TextureNameHash
{
    size_t operator()(const TextureName &n) const
    {
        return size_t(n.tex0Hash ^ (n.clutHash * 31u) ^ (uint64_t(n.bits) << 7) ^ (uint64_t(n.regionWidth) << 40) ^
                      (uint64_t(n.regionHeight) << 52) ^ (n.shine ? 0x5bd1e995u : 0u) ^ (n.pbr ? 0x27d4eb2fu : 0u) ^ (n.height ? 0x165667b1u : 0u));
    }
};

// PCSX2's GSTextureCache::SourceRegion::Create: the part of a texture a CLAMP register limits reads to.
struct TextureRegion
{
    bool hasX = false, hasY = false;
    int minX = 0, maxX = 0, minY = 0, maxY = 0;   // maxX/maxY exclusive
    static TextureRegion fromClamp(uint64_t tex0, uint64_t clamp);
    // The texels a texture with this region reads: x, y, width, height (PCSX2 GetRect with its tw/th).
    void rect(uint64_t tex0, uint32_t &x, uint32_t &y, uint32_t &w, uint32_t &h) const;
};

// The GS memory of the textures, as the game uploaded it.
class GSMemoryShadow
{
public:
    static constexpr uint32_t kBytes = 4u << 20;
    static constexpr uint32_t kBlocks = kBytes / 256u;

    GSMemoryShadow();
    void reset(const uint8_t *vram);                       // all of memory known (start, loaded state)
    void beginTransfer(const GSTransferCommand &c);
    void upload(const uint8_t *data, uint32_t bytes);      // host -> local image data, in order
    void localCopy(const GSTransferCommand &c);            // local -> local
    void noteDraw(const GSDrawState &s);                   // marks the render target (and Z) unknown

    // Texel access in a format, at (x, y) of a buffer (base block, width in 64-texel units).
    uint32_t read(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y) const;
    void write(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y, uint32_t value);
    // Byte address of the block holding (x, y), and whether all blocks of a rectangle are known.
    static uint32_t blockAddress(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y);
    bool known(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t w, uint32_t h) const;
    const uint8_t *data() const { return m_mem.data(); }
    // Changes whenever memory or its known/unknown state may have changed (issue 101: cache keys).
    uint64_t generation() const { return m_generation; }
    // Issue 101 scene pass: a stamp that changes whenever the pages of this rectangle of a buffer may have changed
    // (uploads, copies, draws into them), so a texture is named again only when its own memory changed.
    uint64_t version(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t w, uint32_t h) const;

private:
    void markRect(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, bool dirty);
    void bumpRect(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1);
    std::vector<uint64_t> m_pageVersion = std::vector<uint64_t>(kBlocks / 32u + 1u, 0);   // per 8 KB page; the last: resets
    std::vector<uint8_t> m_mem;
    std::vector<uint8_t> m_unknown;    // per 256-byte block: 1 = written by the GS (not by the game's uploads)
    GSTransferCommand m_transfer{};
    std::vector<uint8_t> m_pending;    // image bytes of the current transfer
    uint64_t m_lastTarget = ~0ull, m_lastZ = ~0ull;
    uint64_t m_generation = 0;
};

class GSTextureReplacer
{
public:
    // nullptr when neither replacements nor dumping are wanted (no cost then).
    static std::unique_ptr<GSTextureReplacer> createFromEnvironment();
    // For tests: a replacer over the given folders (nothing scanned, nothing written).
    static std::unique_ptr<GSTextureReplacer> createForTest()
    {
        return std::unique_ptr<GSTextureReplacer>(new GSTextureReplacer({}, {}, false));
    }

    GSMemoryShadow &memory() { return m_memory; }

    ~GSTextureReplacer();

    // TEX0 / TEXA / CLAMP register bits of a texture about to be decoded, and the texels the renderer decodes
    // (x, y, width, height) -> its replacement image, or null. A replacement covers exactly those texels, so a
    // region texture is used only when the renderer's rectangle is PCSX2's region (otherwise counted, kept original).
    // Files are read on background threads: until one is ready, null comes back with pending set (the renderer then
    // draws the original and asks again). GPU uploads are spread out (a few milliseconds per frame).
    Vulkan::ImageHandle lookup(Vulkan::Device &device, uint64_t tex0, uint64_t texa, uint64_t clamp, uint32_t x,
                               uint32_t y, uint32_t w, uint32_t h, bool &pending);
    // The same texture's shine map (specular highlights): the one for this palette, else the image's map named
    // without a palette, or null. Loaded as replacements are (pending while it is read).
    // Issue 118: wantPbr: the texture's PBR map (.pbr) first, else its shine map; *gotPbr says which came.
    Vulkan::ImageHandle lookupShine(Vulkan::Device &device, uint64_t tex0, uint64_t texa, uint64_t clamp, uint32_t x,
                                    uint32_t y, uint32_t w, uint32_t h, bool &pending, bool wantPbr = false,
                                    bool *gotPbr = nullptr);
    bool hasShineMaps() const { return m_shineFiles != 0; }
    // Exposed for tests: which shine map a texture of this name uses (false: none).
    bool shineFor(const TextureName &texture, TextureName &map, bool pbr = false, bool height = false) const;
    // Issue 126: the texture's height map (<name>.height.png, parallax on the ground); as lookupShine
    Vulkan::ImageHandle lookupHeight(Vulkan::Device &device, uint64_t tex0, uint64_t texa, uint64_t clamp, uint32_t x,
                                     uint32_t y, uint32_t w, uint32_t h, bool &pending);
    bool hasHeightMaps() const { return m_heightFiles != 0; }
    // For tests: a replacement file known by name (as scan() finds them; not read).
    void addFileForTest(const TextureName &n)
    {
        if (m_files.emplace(n, std::filesystem::path()).second && n.shine) ++m_shineFiles, m_heightFiles += n.height ? 1u : 0u;
    }

    // Issue 108 step 0, the shine census (PS2X_SHINE_CENSUS=<folder>): the images the characters are drawn with,
    // counted per draw, with the palettes seen and whether a shine map serves them. <folder>/census.tsv is rewritten
    // every 10 seconds and at exit (most drawn first); each image's texels (the first palette seen) go once to
    // <folder>/<its name>.png, which tools/shine_maps.py reads to propose its shine map.
    bool censusOn() const { return !m_censusFolder.empty(); }
    void countCharacterDraw(uint64_t tex0, uint64_t texa, uint64_t clamp) { countDraw(false, tex0, texa, clamp); }
    // Issue 126 step 0: the world's textures in the same folder: ground.tsv (draws, palettes, whether an HD
    // replacement serves the image, image, texels, who drew it: kinds, one letter each: t decoded terrain, b building,
    // p prop (trees, fences), s plain 3D triangles in screen space; issue 129: tbp, the first draw's TEX0 TBP0 and PSM in
    // hex) and the texels as for the characters.
    void countGroundDraw(uint64_t tex0, uint64_t texa, uint64_t clamp, char kind = 't') { countDraw(true, tex0, texa, clamp, kind); }
    bool writeCensus() const;
    void setCensusFolderForTest(std::filesystem::path folder) { m_censusFolder = std::move(folder); }

    // Issue 112: textures/<serial>/effect_lights.txt names the textures the game draws as fire, hit sparks or musou
    // effects (one per line: <name> fire|spark|musou r g b strength; '#' starts a comment); a draw with one of them
    // gives light (fire also a volume). Each draw's texture is named as the census does (kept until its memory changes).
    struct EffectLightEntry
    {
        int kind = 0;                        // 1 fire, 2 spark, 3 musou
        float color[3] = {1.0f, 1.0f, 1.0f};
        float strength = 1.0f;
    };
    bool hasEffectLights() const { return !m_effectLights.empty(); }
    const EffectLightEntry *effectLightFor(uint64_t tex0, uint64_t texa, uint64_t clamp);
    static bool parseEffectLightLine(const std::string &line, TextureName &name, EffectLightEntry &entry);
    void addEffectLightForTest(const TextureName &n, const EffectLightEntry &e) { m_effectLights.emplace_back(n, e); }
    // the list's entry for a texture of this name (a listed name without a palette serves every palette), or null
    const EffectLightEntry *effectLightNamed(const TextureName &n) const;
    // Issue 122: textures/<serial>/flames/ (tools/inferno_flames.py): the pack's flames drawn in place of the game's
    // fire draws with NEW FIRE; null when the folder is missing or cannot be read (NEW FIRE draws its noise volumes)
    const PackFlames *packFlames() const { return m_packFlames.empty() ? nullptr : &m_packFlames; }
    void setPackFlamesForTest(PackFlames f) { m_packFlames = std::move(f); }

    // Issue 131 (GROUND MODERN): textures/<serial>/ground_materials.txt maps ground textures to materials, one per line:
    // <name> <material> [scale] [layer] ('#' starts a comment; a name without a palette serves every palette; layer: an
    // overlay that keeps its own picture, only its edges follow the material's height). textures/materials/<material>/
    // holds albedo.png (RGB colour, A height), normal.png (RG the normal's x and y, 128 flat; B roughness) and
    // material.txt (lines "size <world units of one repeat>", "depth <relief height in world units>"), as written by
    // tools/ground_materials.py. The files are read at start; a material goes to the GPU at its first draw.
    struct GroundMaterial
    {
        std::string name;
        float size = 200.0f, depth = 3.0f;
        bool regular = false;   // a pattern (paving, planks): repeated as it is
        float relief = -1.0f;   // issue 138: how far the ground's points rise and fall (stage units; material.txt "relief", else its depth)
        float mean[4] = {0.5f, 0.5f, 0.5f, 0.5f};   // average colour (0..1) and average height of level 0
        DdsImage albedoPixels, normalPixels;        // RGBA8 with every mip level, until uploaded
        Vulkan::ImageHandle albedo, normal;
    };
    struct GroundEntry
    {
        int material = -1;
        float scale = 1.0f;
        bool layer = false;
        float tint[3] = {-1.0f, -1.0f, -1.0f};   // the game picture's average colour (0..255); < 0: none (the game's texels stay)
    };
    bool hasGroundMaterials() const { return !m_groundEntries.empty() || !m_groundStage.empty(); }
    // a `stage <entry> <texture number> <material> [scale]` line (owner 2026-12-17: the floor textures are named by
    // the stage file's own numbers, read from the disc; false: not such a line)
    // `... [scale] [tint r g b]`: tint (0..255) = the average colour of the game picture the material stands for;
    // tint[0] < 0 when the line has none
    static bool parseGroundStageLine(const std::string &line, int &entry, int &number, std::string &material, float &scale,
                                     float *tint = nullptr);
    void addGroundStageForTest(int entry, int number, const GroundEntry &e) { m_groundStage.push_back({entry, number, e}); }
    // the list's entry for this draw's texture (named as the census does, kept until its memory changes), or null
    const GroundEntry *groundFor(uint64_t tex0, uint64_t texa, uint64_t clamp);
    // a material with its GPU images (uploaded at the first call), or null (no such material, or it did not load)
    const GroundMaterial *groundMaterial(Vulkan::Device &device, int index);
    static bool parseGroundLine(const std::string &line, TextureName &name, std::string &material, float &scale, bool &layer);
    // `tiling regular` (owner 2026-12-17: paving, planks): the material repeats as it is, no turned hex tiles
    static void parseMaterialText(const std::string &text, float &size, float &depth, bool *regular = nullptr, float *relief = nullptr);
    // level 0 RGBA8 pixels in; mips made, mean measured (tests and the loader)
    int addGroundMaterial(const std::string &name, float size, float depth, std::vector<uint8_t> albedo,
                          std::vector<uint8_t> normal, uint32_t width, uint32_t height);
    void addGroundForTest(const TextureName &n, const GroundEntry &e) { m_groundEntries.emplace_back(n, e); }
    // loads ground_materials.txt and the materials it names (false: no usable line)
    bool loadGroundMaterials(const std::filesystem::path &file, const std::filesystem::path &materials);

    // Exposed for tests: the PCSX2 name of a texture (clamp 0: the whole texture; a CLAMP with region modes: the
    // part PCSX2 would cut out) in the shadowed memory (false: unsupported or unknown memory). rgba: its texels.
    bool name(uint64_t tex0, uint64_t texa, TextureName &out, std::vector<uint32_t> *rgba = nullptr, uint64_t clamp = 0) const;
    static std::string fileName(const TextureName &n);
    static bool parseFileName(const std::string &file, TextureName &out);

private:
    GSTextureReplacer(std::filesystem::path replacements, std::filesystem::path dumps, bool dump);
    void scan();
    // A replacement file read into memory (background threads), waiting for its GPU upload (the renderer's thread).
    struct Parsed
    {
        bool ok = false, dds = false;
        DdsImage image;             // DDS (any format) or a PNG as RGBA8
        size_t bytes() const { return image.data.size(); }
    };
    static Parsed parse(const std::filesystem::path &file);
    Parsed read(const TextureName &n);   // from the pack file when it has it, else the loose file
    bool rectMatches(uint64_t tex0, uint64_t clamp, uint32_t x, uint32_t y, uint32_t w, uint32_t h);
    Vulkan::ImageHandle fetch(Vulkan::Device &device, const TextureName &n, bool &pending);   // named: loaded or asked for
    void openOrBuildPack(const std::filesystem::path &folder);
    Vulkan::ImageHandle upload(Vulkan::Device &device, const TextureName &n, Parsed &p);
    void worker();
    void request(const TextureName &n, bool urgent);    // m_lock held
    void prefetchAfter(const TextureName &n);          // m_lock held
    void loadHistory();
    void recordFirstUse(const TextureName &n);
    void evictGpu();
    void uploadAhead(Vulkan::Device &device);   // files read ahead go to the GPU while the frame's budget lasts
    bool uploadBudgetLeft();
    std::unordered_set<int> m_unsupportedFormats;    // DDS formats this GPU cannot sample (logged once each)

    GSMemoryShadow m_memory;
    std::filesystem::path m_replacements, m_dumps;
    bool m_dump = false;
    std::unordered_map<TextureName, std::filesystem::path, TextureNameHash> m_files;
    size_t m_shineFiles = 0;   // how many of m_files are shine maps (none: lookupShine costs nothing)
    size_t m_heightFiles = 0;  // issue 126: how many of them are height maps
    // The pack file (all of m_files in one file, ready for the GPU), or null while it is missing/stale (then built by
    // m_packBuilder for the next session).
    std::unique_ptr<TexturePack> m_pack;
    std::thread m_packBuilder;
    std::atomic<bool> m_packStop{false};
    std::atomic<size_t> m_packProgress{0};
    struct Loaded
    {
        Vulkan::ImageHandle image;
        size_t bytes = 0;
        uint64_t lastUse = 0;
    };
    std::unordered_map<TextureName, Loaded, TextureNameHash> m_loaded;
    std::unordered_set<TextureName, TextureNameHash> m_dumped, m_failed;
    uint64_t m_lookups = 0, m_hits = 0, m_rectMismatches = 0, m_useCounter = 0;
    size_t m_gpuBytes = 0;

    // Background reading: requested files first (urgent), then files a remembered history says come next.
    std::mutex m_lock;
    std::condition_variable m_wake;
    std::deque<TextureName> m_urgent, m_prefetch;
    std::unordered_set<TextureName, TextureNameHash> m_queued;          // in a queue or being read
    std::unordered_map<TextureName, Parsed, TextureNameHash> m_ready;    // read, not yet uploaded
    std::deque<TextureName> m_readyOrder;                               // m_ready, oldest first (may hold stale names)
    size_t m_readyBytes = 0;
    bool m_stop = false;
    std::vector<std::thread> m_workers;

    // GPU uploads per frame: at most kUploadBudgetMs of upload work in each kUploadWindowMs.
    std::chrono::steady_clock::time_point m_windowStart{};
    double m_windowUsedMs = 0.0;

    // History (textures/<SERIAL>/history.txt): the order in which replacements were first used in recent sessions.
    // When a texture that came first somewhere is used again, the ones that followed it are read ahead of time,
    // so a level's textures are ready from its second visit on.
    std::vector<std::vector<TextureName>> m_history;                    // earlier sessions, oldest first
    std::unordered_map<TextureName, std::vector<std::pair<uint32_t, uint32_t>>, TextureNameHash> m_historyIndex;
    std::unordered_set<uint64_t> m_prefetchedFrom;                      // (session << 32 | position) already used
    std::unordered_set<TextureName, TextureNameHash> m_firstUsed;       // this session
    std::FILE *m_historyFile = nullptr;

    // The shine census (countCharacterDraw): per image (named without its palette) its draws and palettes; the names
    // of the draws' textures are kept until their memory changes (GSMemoryShadow::version), as the renderer does.
    struct CensusImage
    {
        uint64_t draws = 0;
        std::unordered_set<uint64_t> palettes;
        TextureName first;   // the first palette's name (its texels were saved under it)
        uint32_t kinds = 0;  // issue 126: who drew it (bit per letter a-z)
        uint64_t tex0 = 0;   // issue 129: the first draw's TEX0 (its VRAM address ties it to a VU1 program's output)
    };
    struct CensusName
    {
        uint64_t version = ~0ull;
        bool ok = false;
        TextureName name;
    };
    struct CensusKeyHash
    {
        size_t operator()(const std::array<uint64_t, 3> &k) const
        {
            return size_t(k[0] * 0x9E3779B97F4A7C15ull ^ k[1] * 0xC2B2AE3D27D4EB4Full ^ k[2]);
        }
    };
    std::filesystem::path m_censusFolder;
    std::unordered_map<TextureName, CensusImage, TextureNameHash> m_census;
    std::unordered_map<std::array<uint64_t, 3>, CensusName, CensusKeyHash> m_censusNames;   // TEX0, TEXA, CLAMP
    uint64_t m_censusDraws = 0, m_censusUnnamed = 0;
    std::unordered_map<TextureName, CensusImage, TextureNameHash> m_groundCensus;   // issue 126
    uint64_t m_groundDraws = 0, m_groundUnnamed = 0;
    void countDraw(bool ground, uint64_t tex0, uint64_t texa, uint64_t clamp, char kind = 0);
    bool writeGroundCensus() const;
    std::chrono::steady_clock::time_point m_censusWritten{};

    // Issue 112: the effect-light list and the draws' names (as the census keeps them)
    void loadEffectLights(const std::filesystem::path &file);
    std::vector<std::pair<TextureName, EffectLightEntry>> m_effectLights;
    PackFlames m_packFlames;   // issue 122
    struct EffectName
    {
        uint64_t version = ~0ull;
        const EffectLightEntry *entry = nullptr;
    };
    std::unordered_map<std::array<uint64_t, 3>, EffectName, CensusKeyHash> m_effectNames;   // TEX0, TEXA, CLAMP
    // Issue 131
    std::vector<std::pair<TextureName, GroundEntry>> m_groundEntries;
    std::vector<GroundMaterial> m_groundMaterials;
    struct GroundName
    {
        uint64_t version = ~0ull;
        const GroundEntry *entry = nullptr;
    };
    std::unordered_map<std::array<uint64_t, 3>, GroundName, CensusKeyHash> m_groundNames;
    struct GroundStageLine { int entry = -1, number = -1; GroundEntry ground; };
    std::vector<GroundStageLine> m_groundStage;                       // the file's stage lines
    std::vector<std::pair<uint64_t, const GroundEntry *>> m_groundBound;   // the current stage's: TEX0 address bits -> entry
    uint64_t m_groundGeneration = ~0ull;
    // owner 2026-12-17 ("it should be just the new ones"): a floor texture that is not in the stage's numbered list
    // (the stage's slopes and banks have their own picture) takes the stage's material whose game picture is nearest
    // to its average colour, tinted to that colour; worked out again when its texels change
    struct GroundFallback
    {
        uint64_t version = ~0ull;
        bool ok = false;
        GroundEntry entry;
    };
    std::unordered_map<std::array<uint64_t, 3>, GroundFallback, CensusKeyHash> m_groundFallback;
    const GroundEntry *groundFallback(uint64_t tex0, uint64_t texa, uint64_t clamp);
public:
    // a texture already known as floor (the stage's numbered ones: 1; one a floor mesh made a fallback for: 2; else 0);
    // for draws that are no decoded mesh: makes no new fallback
    int groundKnown(uint64_t tex0, uint64_t texa, uint64_t clamp) const;
private:
};

} // namespace ps2x::gs
