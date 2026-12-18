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
#include <string>
#include <vector>

namespace dw5xl::stage_objects
{
    constexpr uint32_t kNoModel = 0x80000000u;

    struct Vertex
    {
        float pos[3] = {};   // model space (DW5: y down)
        float uv[2] = {};
        float rgba[4] = {};  // 128 = full
    };
    // triangles of one texture number, indices into the level's vertices
    struct Group { uint32_t texture = 0; uint32_t firstIndex = 0, indexCount = 0; bool lit = false; };
    struct Level
    {
        std::vector<Vertex> vertices;
        std::vector<uint32_t> indices;
        std::vector<Group> groups;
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
} // namespace dw5xl::stage_objects
