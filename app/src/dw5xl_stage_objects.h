#pragma once
// Issue 136 (stage objects from the disc), M2 step 1: a stage file's objects (trees, grass, torches, fences, ...) and
// their models, read from LINKDATA, as meshes in model space with their placements.
//
// Formats (US program; Ghidra on SLUS_212.99, notes/issues/136-stage-objects/work.md; tools/stage_objects.py reads
// the same): the stage file's 12 section offsets from +4 (FUN_0019D000):
//   section 1  the image table: 0x40 bytes per texture number, 4 (value, register) pairs; on disc TEX0's value is the
//              picture's index, FUN_0019D300 puts the uploaded TEX0 there (read from game memory: stage_ground).
//   section 2  the model table: 0x30 per model, count = the first offset / 0x30: u32 near level, u32 far level (0 =
//              none; offsets from the section's start), box min (x, y, z, 1), box max.
//   section 6  the object list: records of 0x30 + n * 0x90 bytes until n = 0: box min, box max, u32 n, u32 kind (bit
//              31 a flag), u32 offset, u32; per part: world box, rotation 3x3 by columns (+0x20, rows of 4 floats),
//              position (+0x50), position again, angles (+0x70), u32, u32 model (+0x84; 0x80000000 = none), u32
//              flags, 4 bytes.
// A level is a series of groups, one per texture: a 16-byte descriptor (u32 byte size or 0xFFFFFFFF, u32 texture
// number, u32 program starts in the group, u32 0), then VIF codes with that many MSCALs; at each MSCAL the buffer
// start holds x = the batch count, then per batch a GIF tag (NLOOP n, PRIM: 3 triangles, 4 strip, 5 fan), n positions,
// [n unit normals: the lit building programs], n colours (128 = full), n texture coordinates (s, t).
//
// Everything here is read from the player's disc at run time; nothing derived from the game is kept.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ps2x::native { struct StageObjects; struct FarGround; }

namespace dw5xl::stage_objects
{
    constexpr uint32_t kNoModel = 0x80000000u;

    struct Vertex
    {
        float pos[3] = {};   // model space (DW5: y down)
        float uv[2] = {};
        float rgba[4] = {};  // 128 = full
        float normal[3] = {};   // model space (lit groups: the building programs' normals; else 0)
    };
    // triangles of one texture number, indices into the level's vertices
    struct Group { uint32_t texture = 0; uint32_t firstIndex = 0, indexCount = 0; bool lit = false; };
    struct Level
    {
        std::vector<Vertex> vertices;
        std::vector<uint32_t> indices;
        std::vector<Group> groups;
        // per program start (MSCAL): the key the runtime's decoder gives its run (Batch::modelKey: FNV-1a over the
        // first batch's first four positions as words, then its kind: Building lit, Prop unlit)
        std::vector<uint64_t> runKeys;
        std::vector<uint64_t> runFnv;   // issue 140: the same keys before the kind is mixed in
        bool empty() const { return indices.empty(); }
    };
    struct Model
    {
        Level levels[2];           // near, far (far empty: none)
        float boxMin[3] = {}, boxMax[3] = {};
        uint64_t geometry = 0;     // FNV-1a of the near level's positions as written (the same shape in every stage)
    };
    struct Part
    {
        uint32_t model = kNoModel;
        float rot[3][3] = {};      // model -> stage: p_stage = rot * p_model + pos
        float pos[3] = {};
        uint32_t flags = 0;
        uint8_t bytes8c[4] = {};
    };
    struct Object { uint32_t kind = 0; bool flag = false; std::vector<Part> parts; };
    struct Objects
    {
        int entry = -1;
        std::vector<Model> models;
        std::vector<Object> objects;
        uint32_t imageTableEntries = 0;   // section 1's size / 0x40
        size_t unread = 0;                // bytes of section 6 after the list's end (a second list, not read yet)
    };

    // A stage file (unpacked) -> its objects; false when it is not one.
    bool parse(const uint8_t *data, size_t size, Objects &out);
    // One level's packet -> mesh (exposed for tests).
    bool parseLevel(const uint8_t *data, size_t size, Level &out);

    // A LINKDATA entry of a game folder, unpacked (LZP2); false when it cannot be read.
    bool readEntry(const std::string &gameFolder, int entry, std::vector<uint8_t> &out);

    // M2: the game's object kinds that change at run time (FUN_00228A30: gates, breakable and scripted objects): their
    // objects stay the game's draws
    bool isDynamicKind(uint32_t kind);
    // The image table's registers per texture number (see dw5xl_stage_ground.h ImageRegs).
    struct TextureRegs { uint64_t tex0 = 0, tex1 = 0, clamp = 0, miptbp1 = 0; bool ok = false; };
    // The runtime's copy (models split into one piece per texture, placements, the game's run keys); nullptr when
    // nothing is drawable.
    std::shared_ptr<const ps2x::native::StageObjects> toRuntime(const Objects &o, const std::vector<TextureRegs> &textures);
    // US: reads `count` entries of the image table (pointer at 0x3596D0) from game memory.
    bool readTextureRegs(const uint8_t *ram, size_t ramSize, uint32_t count, std::vector<TextureRegs> &out);

    // Issue 140 M1: a stage's far view (LINKDATA entry stage + 445, FUN_0019D4F0 US): sections +3, +4 (drawn with the
    // far camera) and +5 (drawn with a second matrix, FUN_0019C750: kept the game's for now); each section starts with
    // the offset of its group list (FUN_002B1B80), groups as a stage model level's.
    struct FarView
    {
        Level parts[3];
        std::vector<uint8_t> tim2;         // section +0's picture
        uint32_t gridNx = 0, gridNz = 0;   // section +7: the height grid (file units)
        std::vector<float> heights;
    };
    constexpr int kFarViewBase = 445;
    inline int farViewEntry(int stageFile) { return kFarViewBase + (stageFile - 2068) / 2; }
    bool parseFarView(const uint8_t *data, size_t size, FarView &out);
    // the hand-over to the ground pipeline (native_far_ground.h): stage space (x 100), run keys as the decoder gives
    // the far runs (Kind::Terrain); nullptr when empty
    std::shared_ptr<const ps2x::native::FarGround> toFarGround(const FarView &far, int entry, int stageFile);

    // Run time: the game folder and memory (at start); stageFound() is called when issue 133 has found the stage and
    // read its images (-1: no stage): the stage file is read on a thread and handed to the runtime.
    void startLoading(const std::string &gameFolder, const uint8_t *ram, size_t ramSize);
    void stageFound(int entry);
} // namespace dw5xl::stage_objects
