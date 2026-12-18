#pragma once
// DW5XL fork, issue 136 M2: the stage's static objects (trees, grass, torches, fences, walls ...) drawn by the native
// renderer from the stage file (STAGE OBJECTS FULL) instead of the game's runs of its object programs. The game
// (app/src/dw5xl_stage_objects.cpp) gives the models split into pieces (one per texture, vertices in model space) and
// the placements; each frame, at the first decoded grid ground patch (its camera and stage-to-view transform), the
// placements in view are picked (near or far level by distance) and every visible piece becomes one job for the GPU
// (native_objects.comp: the piece's vertices projected and coloured as the game's programs do, its triangles); the
// renderer draws each texture's jobs as one indexed draw. The game's runs of the same models (known by their run
// keys, the decoder's Batch::modelKey) are left out.
#include "runtime/native/native_scene.h"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

struct GSDrawState;
struct GSNativeDraw;
struct GSVertex;

namespace ps2x::native
{
    struct StageGroundFog;

    constexpr uint32_t kObjectVertexFloats = 12;   // position xyz, uv, colour rgba (128 = 1.0), normal xyz
    struct StageObjectPiece { uint32_t vertexFirst = 0, vertexCount = 0, indexFirst = 0, indexCount = 0, group = 0; };
    // a texture of the stage (the image table's registers) and whether its pieces are lit (the building programs)
    struct StageObjectGroup { uint64_t tex0 = 0, tex1 = 0, clamp = 0, miptbp1 = 0; bool lit = false, known = false; };
    struct StageObjectModel
    {
        std::vector<uint32_t> pieces[2];   // near, far level (far empty: the near level everywhere)
        float center[3] = {}, radius = 0.0f;   // model space, around the near level
    };
    struct StageObjectInstance
    {
        uint32_t model = 0;
        float m[3][4] = {};      // model -> stage: rows of [rotation | position]
        float center[3] = {};    // stage space
        float radius = 0.0f;
    };
    struct StageObjects
    {
        int entry = -1;
        uint64_t id = 0;                   // unique per load (the renderer uploads the vertices once per id)
        std::vector<float> vertices;       // kObjectVertexFloats per vertex
        std::vector<uint32_t> indices;     // per piece, numbered from the piece's first vertex
        std::vector<StageObjectPiece> pieces;
        std::vector<StageObjectGroup> groups;
        std::vector<StageObjectModel> models;
        std::vector<StageObjectInstance> instances;
        std::vector<uint64_t> runKeys;     // sorted: Batch::modelKey of the game's runs of the drawn models
        float detailNear = 3000.0f;        // the game's near/far swap distance (gp-0x79F8)
    };

    void setStageObjects(std::shared_ptr<const StageObjects> objects);
    std::shared_ptr<const StageObjects> stageObjects();

    // One GPU job (native_objects.comp Job, std430): a piece at one placement.
    struct ObjectJob
    {
        float m[3][4];          // model -> view
        uint32_t src[4];        // the piece's first vertex, vertex count, first index, index count (in StageObjects)
        uint32_t dst[4];        // first output vertex, first output index (the flush's buffers), index base (from the
                                // draw's first vertex), the draw state's index (float bits)
        float ambient[4];       // rgb: the program's colour factor (vf11), a: alpha factor
        float light[4];         // xyz: towards the light, view space; w: flags (uint bits): 1 lit, 2 raw colour
                                // (per-pixel lighting), 4 fog fitted
        float lightColor[4];    // rgb (vf8); w: 1 / the transform's scale (normals)
        float cam0[4];          // fx, fy, cx, cy
        float cam1[4];          // za, zb, ofx, ofy (the renderer's offsets)
        float cam2[4];          // Z limit, fog a, fog b (fog = a + b / depth), fixed fog
    };
    static_assert(sizeof(ObjectJob) == 176, "ObjectJob must match native_objects.comp");

    // The game's look for the object programs, kept from its own runs: [0] trees, fences (unlit), [1] buildings (lit).
    struct StageObjectsLook
    {
        bool known = false;
        uint64_t stateFrame = 0;
        float ambient[3] = {1.0f, 1.0f, 1.0f};
        float alphaScale = 1.0f;
        float lightStage[3] = {};   // towards the light, stage space
        float lightColor[3] = {};
    };
    struct StageObjectsLooks { StageObjectsLook kind[2]; std::shared_ptr<GSDrawState> state[2]; };
    // a decoded run of a world program (Kind::Prop / Kind::Building): its look; stageToView: the frame's ground
    // transform (nullptr: the light is not kept)
    void noteObjectRun(const GSNativeDraw &draw, const float (*stageToView)[4], StageObjectsLooks &looks);
    // whether a run is one of the drawn models' (left out with FULL)
    bool isStageObjectRun(const StageObjects &objects, uint64_t modelKey);

    // Issue 139 (VU1 thread): should this decoded run be skipped (not executed, no packet) because the stage copy draws
    // it? Objects: STAGE OBJECTS FULL, the key a stage object run's, the near layer's camera, the copy drawn in the last
    // fields, and not the first run of its kind in this field (that one runs: the look comes from it). Ground: STAGE
    // GROUND FULL, the stage found and its ground drawn lately, and a block patch (layouts 3, 4): grid patches run (the
    // stage ground and the objects are built at a game frame's first one, known only on the GS side). info.adCount > 0: the caller sends those A+D writes instead of the packet.
    // PS2X_SKIP_REPLACED=0 off; off with PS2X_STAGE_OBJECTS_COMPARE / PS2X_STAGE_GROUND_COMPARE (they need the runs).
    bool skipReplacedRun(const ProgramDecoder &decoder, const uint8_t *vuData, const VU1State &state, Kind kind,
                         uint64_t field, SkipInfo &info);
    void replacedOtherRun();   // a VU1 run of a program without a decoder (ends a ground pass)

    struct ObjectDrawGroup
    {
        uint32_t group = 0;
        std::vector<ObjectJob> jobs;
        uint32_t vertices = 0, indices = 0;
    };
    struct StageObjectsStats { uint32_t instances = 0, culled = 0, nearLevel = 0, farLevel = 0, jobs = 0, triangles = 0; };
    struct StageObjectsOptions { float nearZ = 10.0f; float margin = 64.0f; float maxDistance = 30000.0f; };
    // ground: the frame's first decoded grid ground patch (camera, stage-to-view transform, scissor of its state);
    // fog: 133's fit. Out: per group of the stage its jobs (only groups with jobs), dst[0..2] local to the group.
    bool buildStageObjectJobs(const StageObjects &objects, const Batch &ground, const GSDrawState &groundState,
                              const StageGroundFog &fog, const StageObjectsLooks &looks,
                              std::vector<ObjectDrawGroup> &out, StageObjectsStats &stats,
                              const StageObjectsOptions &options = {});
    // a group's texture registers (the image table's) into a draw state
    void applyObjectGroup(GSDrawState &state, const StageObjectGroup &group);
    // DW5XL-DEBUG (compare): a job's triangles on the CPU, as the GPU makes them (GS vertices, absolute pixels)
    void objectJobTriangles(const StageObjects &objects, const ObjectJob &job, std::vector<std::array<GSVertex, 3>> &out);
} // namespace ps2x::native
