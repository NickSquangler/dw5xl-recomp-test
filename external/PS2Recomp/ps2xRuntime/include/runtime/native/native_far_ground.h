#pragma once
// DW5XL fork, issue 140 (owner 2026-12-17: the far view's terrain is handed over as data only; the ground pipeline
// draws all ground, near and far): a stage's far view as read from its own LINKDATA file (entry stage + 445, US
// FUN_0019D4F0) by app/src/dw5xl_stage_objects.cpp, set when issue 133 has found the stage. Nothing here draws it.
//
// Facts (notes/issues/140-far-view/work.md): free-form meshes (the game's prop-program batches: positions, vertex
// colours, UVs; no normals), one level of detail, in three parts: [0] and [1] (file sections +3, +4) drawn by the game
// with its far camera, [2] (+5) after a second matrix set-up (purpose not known yet). Positions here are in stage
// space (the file's units x 100, no rotation or offset, y down), like the near stage file. One picture of its own (the
// file's TIM2, uploaded by the game to TBP 0x2E40 / CBP 0x3CC0); a second picture set (entry stage + 1994) can replace
// it at run time. A height grid (section +7) the game samples (FUN_002B1F10).
#include <cstdint>
#include <memory>
#include <vector>

namespace ps2x::native
{
    struct FarGround
    {
        int entry = -1;          // the far file's LINKDATA entry
        int stageFile = -1;      // the stage file it belongs to
        uint64_t id = 0;         // unique per load
        struct Vertex
        {
            float pos[3] = {};   // stage space, y down
            float uv[2] = {};
            float rgba[4] = {};  // 128 = full
        };
        std::vector<Vertex> vertices;
        std::vector<uint32_t> indices;   // triangles
        struct Group { uint32_t part = 0, texture = 0, firstIndex = 0, indexCount = 0; };
        std::vector<Group> groups;       // per part and texture number (the far file's own: 0 = its TIM2)
        float boundsMin[3] = {}, boundsMax[3] = {};   // stage space, over all parts
        // per part: the decoder's model keys (Batch::modelKey, Kind::Terrain) of the game's runs of it, sorted: to know
        // the game's own far runs (e.g. to leave them out once they are drawn from here)
        std::vector<uint64_t> runKeys[3];
        std::vector<uint8_t> tim2;       // the far picture as on disc (TIM2)
        // the height grid: (nx + 1) x (nz + 1) heights (stage units, y down), row by row along x, cells `cell` wide,
        // from stage (0, 0)
        uint32_t gridNx = 0, gridNz = 0;
        float gridCell = 0.0f;
        std::vector<float> heights;
    };
    void setStageFarGround(std::shared_ptr<const FarGround> farGround);
    std::shared_ptr<const FarGround> stageFarGround();
} // namespace ps2x::native
