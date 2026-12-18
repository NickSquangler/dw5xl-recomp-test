#pragma once
// DW5XL fork, issue 133 M2: the stage's whole ground, drawn by the native renderer in place of the game's ground
// patches (STAGE GROUND FULL). The game (app/src/dw5xl_stage_ground.cpp) gives the ground as chunks in stage space,
// its textures resolved to the GS registers the game uses; each frame, at the first decoded grid ground patch, the
// renderer draws the chunks the camera sees (a distance level per chunk, triangles cut at the near plane) with that
// patch's camera, transform and draw state (the near layer's), and leaves the frame's grid patches (layouts 1-4) out;
// the far view's terrain (layout 0, its own projection, before the game's depth reset) stays the game's.
#include <functional>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

struct GSNativeDraw;
struct GSDrawState;
struct GSVertex;

namespace ps2x::native
{
    struct Batch;
    struct StageGroundVertex
    {
        float pos[3] = {};       // stage space (y down)
        float normal[3] = {};    // stage space, unit, up = -y
        float uv[2][2] = {};     // layer 1, layer 2
        uint8_t rgba[4] = {};    // colour; a: layer 2's alpha (128 = opaque)
        float share = 0.0f;      // issue 141: its group's other material's share here (0..1)
    };
    struct StageGroundRegs { uint64_t tex0 = 0, tex1 = 0, clamp = 0, miptbp1 = 0; };
    // edge: -1 the ground; 0..3 the skirt hanging from the chunk's edge at z0, z1, x0, x1 (drawn only when the chunk
    // across that edge is drawn at another level: same levels share their edge's points exactly)
    // blend (issue 137): a border quad of the texture regs[0] over the cell's own (`under`), alpha per corner in rgba[3]
    struct StageGroundGroup { StageGroundRegs regs[2]; int layers = 1; uint32_t firstIndex = 0, indexCount = 0; int edge = -1;
                              StageGroundRegs other; };   // issue 141: the neighbouring first-layer texture mixed in by the vertices' share (tex0 0: none)
    struct StageGroundLevel { uint32_t firstVertex = 0, vertexCount = 0; std::vector<StageGroundGroup> groups; };
    struct StageGroundChunk { int ix = 0, iz = 0; float lo[3] = {}, hi[3] = {}; std::array<StageGroundLevel, 3> levels; };
    struct StageGround
    {
        int entry = -1;   // the stage file
        // issue 131: per floor texture number of the stage file, the TEX0 the game gave its image (0: not known)
        std::vector<uint64_t> textureTex0;
        std::vector<StageGroundVertex> vertices;
        std::vector<uint32_t> indices;
        std::vector<StageGroundChunk> chunks;
        // the grid's heights (gridW x gridD points, row by row, `spacing` apart, point (0,0) at stage (0, h, 0)): where a
        // chunk meets a coarser neighbour, its edge points are moved onto the neighbour's edge line (no cracks)
        uint32_t gridW = 0, gridD = 0;
        float spacing = 0.0f;
        std::vector<float> heights;
        // Issue 146: the weight map. weightTextures floor textures, 4 a layer (texture t: byte t % 4 of layer t / 4),
        // weightW x weightH texels over the whole grid, a texel's bytes add up to 255; layer after layer, RGBA8.
        // Empty: none (the floor is drawn per cell texture, as before).
        uint32_t weightW = 0, weightH = 0, weightLayers = 0, weightTextures = 0;
        std::vector<uint8_t> weights;
    };

    // The game's current stage ground (nullptr: none known; the game's ground stays).
    void setStageGround(std::shared_ptr<const StageGround> ground);
    std::shared_ptr<const StageGround> stageGround();
    // counts setStageGround calls (issue 131: a cheap "has the stage changed" for per-draw lookups)
    uint64_t stageGroundGeneration();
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
    struct StageGroundStats { uint32_t chunks = 0, culled = 0, triangles = 0, clipped = 0, draws = 0, levels[3] = {}; double area[3] = {}; uint32_t nearCells = 0, nearTriangles = 0, mixedTriangles = 0; };
    // levels: every point up to 18 000 (the game draws its patches at full detail over the whole near layer, whose far
    // plane is 9000, 17 000 with FAR; coarser levels missed its dips and peaks by more than 0.5 % of depth, run m10)
    struct StageGroundOptions
    {
        float levelDistance[2] = {18000.0f, 30000.0f};
        float nearZ = 10.0f;
        // issue 138: cells whose centre is nearer than nearDistance[i] are drawn fine (nearDivisions[i] steps a side)
        float nearDistance[3] = {1500.0f, 3000.0f, 6000.0f};
        uint32_t nearDivisions[3] = {64u, 32u, 16u};
        float reliefFade[2] = {4200.0f, 5600.0f};   // the relief fades out before the coarse cells begin
        // issue 142 (one depth): the ground is drawn to the stage's edge, not cut at the near layer's far plane; its
        // fog is the clearer of the near layer's and the far view's (GS fog = max(farFog a + b * view depth, floor))
        bool toEdge = false;
        bool farFogKnown = false;
        float farFog[3] = {255.0f, 0.0f, 0.0f};   // a, b, floor
        // issue 141: can these two first-layer textures be mixed (both have a floor material ready)? unset: no mixing
        std::function<bool(const StageGroundRegs &own, const StageGroundRegs &other)> mixable;
        // issue 146: one pass from the weight map: every cell is drawn once with this state (a floor texture of the
        // stage with a material; the pixel shader takes the materials from the map), no second layer, no shares
        bool splat = false;
        StageGroundRegs splatRegs;
        bool rawColor = false;   // the renderer lights per pixel: vertices keep the stage's own colour
        bool traced = false;     // ray tracing is on: the fine cells' plain triangles go into the traced scene
    };
    // Issue 138: one GPU job (native_ground.comp Job, std430): a cell of one layer, drawn as (n + 1)^2 points and
    // 2 n^2 triangles on the cell's two triangles (diagonal (x, z+1)-(x+1, z)). Corners: (x,z), (x,z+1), (x+1,z),
    // (x+1,z+1).
    struct GroundJob
    {
        float p[4][4];        // the corners in view space; w of corners 0-2 (issue 142, flag 8): the far view's fog a, b, floor
        float n[4][4];        // their view-space normals
        float uv[4][2];
        uint32_t color[4];    // the corners' colour, r | g << 8 | b << 16 | a << 24
        uint32_t dst[4];      // first output vertex, first output index, index base, the draw state's index (float bits)
        uint32_t grid[4];     // n; flags: 2 raw colour, 4 fog fitted, 8 the far view's fog too (the clearer of both)
        float colorScale[4];  // PS2 colour = scale * vertex colour (133's fit)
        float cam0[4];        // fx, fy, cx, cy
        float cam1[4];        // za, zb, ofx, ofy (the renderer's offsets)
        float cam2[4];        // Z limit, fog a, fog b, fixed fog
        // M2 (relief): the cell in the stage, the stage's up in view space, the material (set by the renderer)
        float rect[4];        // stage x, z of corner (x,z) and of corner (x+1,z+1)
        float up[4];          // xyz: the stage's up, view space, unit; w: view units per stage unit
        float disp[4];        // relief height (stage units; 0: none), the height map's mean, 1 / repeat size, 1: repeated as it is
        float fade[4];        // view distance where the relief starts to fade, and where it is gone
    };
    static_assert(sizeof(GroundJob) == 336, "GroundJob must match native_ground.comp");
    // The fine cells of one draw state (a layer's texture), in the order to draw them.
    struct GroundJobGroup
    {
        std::shared_ptr<Batch> look;   // kind, camera, transform, light (no vertices)
        std::shared_ptr<GSDrawState> state;
        StageGroundRegs base;          // the cells' first layer (its material gives the relief, for both layers)
        std::vector<GroundJob> jobs;
        uint32_t vertices = 0, indices = 0;
    };
    // near: nullptr = every cell from the coarse mesh (as before issue 138)
    bool buildStageGroundDraws(const StageGround &ground, const GSNativeDraw &templ, StageGroundFog &fog,
                               std::vector<GSNativeDraw> &out, StageGroundStats &stats,
                               const StageGroundOptions &options = {}, std::vector<GroundJobGroup> *near = nullptr);
    // DW5XL-DEBUG issue 138 (until it is the default): the fine near ground on (PS2X_GROUND_DISPLACE=1, or set)
    bool groundNear();
    void setGroundNear(bool on);
    // Issue 141: floor materials mixed where they meet (on by default; DW5XL-DEBUG PS2X_GROUND_MIX=0 off).
    bool groundMix();
    void setGroundMix(bool on);
    // issue 146: the floor from the stage's weight map (DW5XL-DEBUG PS2X_GROUND_SPLAT=0: off, the per-cell path)
    bool groundSplat();
    void setGroundSplat(bool on);
} // namespace ps2x::native
