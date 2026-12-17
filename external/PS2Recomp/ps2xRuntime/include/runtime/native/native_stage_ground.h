#pragma once
// DW5XL fork, issue 133 M2: the stage's whole ground, drawn by the native renderer in place of the game's ground
// patches (STAGE GROUND FULL). The game (app/src/dw5xl_stage_ground.cpp) gives the ground as chunks in stage space,
// its textures resolved to the GS registers the game uses; each frame, at the first decoded grid ground patch, the
// renderer draws the chunks the camera sees (a distance level per chunk, triangles cut at the near plane) with that
// patch's camera, transform and draw state (the near layer's), and leaves the frame's grid patches (layouts 1-4) out;
// the far view's terrain (layout 0, its own projection, before the game's depth reset) stays the game's.
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

struct GSNativeDraw;
struct GSDrawState;
struct GSVertex;

namespace ps2x::native
{
    struct StageGroundVertex
    {
        float pos[3] = {};       // stage space (y down)
        float normal[3] = {};    // stage space, unit, up = -y
        float uv[2][2] = {};     // layer 1, layer 2
        uint8_t rgba[4] = {};    // colour; a: layer 2's alpha (128 = opaque)
    };
    struct StageGroundRegs { uint64_t tex0 = 0, tex1 = 0, clamp = 0, miptbp1 = 0; };
    // edge: -1 the ground; 0..3 the skirt hanging from the chunk's edge at z0, z1, x0, x1 (drawn only when the chunk
    // across that edge is drawn at another level: same levels share their edge's points exactly)
    struct StageGroundGroup { StageGroundRegs regs[2]; int layers = 1; uint32_t firstIndex = 0, indexCount = 0; int edge = -1; };
    struct StageGroundLevel { uint32_t firstVertex = 0, vertexCount = 0; std::vector<StageGroundGroup> groups; };
    struct StageGroundChunk { int ix = 0, iz = 0; float lo[3] = {}, hi[3] = {}; std::array<StageGroundLevel, 3> levels; };
    struct StageGround
    {
        int entry = -1;   // the stage file (log only)
        std::vector<StageGroundVertex> vertices;
        std::vector<uint32_t> indices;
        std::vector<StageGroundChunk> chunks;
        // the grid's heights (gridW x gridD points, row by row, `spacing` apart, point (0,0) at stage (0, h, 0)): where a
        // chunk meets a coarser neighbour, its edge points are moved onto the neighbour's edge line (no cracks)
        uint32_t gridW = 0, gridD = 0;
        float spacing = 0.0f;
        std::vector<float> heights;
    };

    // The game's current stage ground (nullptr: none known; the game's ground stays).
    void setStageGround(std::shared_ptr<const StageGround> ground);
    std::shared_ptr<const StageGround> stageGround();
    // The game's frame records seen (GSRasterBackend::EndGameFrame): the ground is drawn once per game frame.
    void noteGameFrameEnd();
    uint64_t gameFramesEnded();

    // The draws of one frame. template: a decoded grid ground patch of this frame (Batch::groundLayout 1 or 2) with
    // its PS2 triangles: its camera, model-to-view transform, light values and its first triangle's draw state; its
    // fog (GS fog = a + b / view depth) is fitted from its triangles (kept in `fog` for frames whose patch has too
    // few distinct depths). Level by view distance of a chunk's centre: < levelDistance[0] every point, < [1] every
    // 2nd, else every 4th. Out: draws (mesh + PS2 triangles, one draw state each) in a fixed order.
    // Kept between frames: the fog fit (GS fog = a + b / depth) and the colour fit (PS2 colour = k * vertex colour).
    // DW5XL-DEBUG issue 133 (cost): a triangle's area in PS2 pixels inside its state's scissor
    double triangleScreenArea(const GSDrawState &state, const GSVertex *v);
    // DW5XL-DEBUG issue 133 criterion 5 (PS2X_STAGE_GROUND_COMPARE=1): the game's ground triangles of a frame against
    // ours, both drawn into depth pictures at PS2 resolution (pixel centres, nearest GS Z, inside state's scissor):
    // pixels the game covers, of them covered by ours, of them with view depth (zb / (Z - za)) within 0.5 %.
    struct StageGroundCompare { uint64_t gamePixels = 0, covered = 0, depthOk = 0; double worstRel = 0.0; };
    void compareStageGround(const std::vector<std::array<GSVertex, 3>> &game, const std::vector<GSNativeDraw> &ours,
                            const GSDrawState &state, float za, float zb, StageGroundCompare &out,
                            std::vector<uint8_t> *picture = nullptr, int *pictureW = nullptr, int *pictureH = nullptr);
    // picture (RGB, row by row): green both within 0.5 %, red the game's only, blue ours farther, yellow ours nearer,
    // grey ours only, black neither
    struct StageGroundFog { bool known = false; double a = 0.0, b = 0.0; bool colorKnown = false; double color[3] = {1.0, 1.0, 1.0}; };
    // area: PS2 pixels covered on the scissor (layer 1 ground, layer 2 ground, skirts: near-vertical triangles), summed
    // over triangles (so above the scissor's own area where triangles overlap); DW5XL-DEBUG issue 133 (cost)
    struct StageGroundStats { uint32_t chunks = 0, culled = 0, triangles = 0, clipped = 0, draws = 0, levels[3] = {}; double area[3] = {}; };
    // levels: every point up to 18 000 (the game draws its patches at full detail over the whole near layer, whose far
    // plane is 9000, 17 000 with FAR; coarser levels missed its dips and peaks by more than 0.5 % of depth, run m10)
    struct StageGroundOptions { float levelDistance[2] = {18000.0f, 30000.0f}; float nearZ = 10.0f; };
    bool buildStageGroundDraws(const StageGround &ground, const GSNativeDraw &templ, StageGroundFog &fog,
                               std::vector<GSNativeDraw> &out, StageGroundStats &stats,
                               const StageGroundOptions &options = {});
} // namespace ps2x::native
