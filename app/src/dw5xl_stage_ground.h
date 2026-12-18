#pragma once
// Issue 133 (the stage's ground from the disc), M1: the stage files' ground grids read from LINKDATA, the stage found
// at run time from a decoded ground patch (its heights and colours at their grid points), the game's image table
// (texture number -> the GS registers with the VRAM address the game gave the texture at load) read from game memory,
// and the ground as a mesh of chunks with distance levels.
//
// Formats (US program; Ghidra on SLUS_212.99, notes/issues/133-stage-from-disc/work.md): a stage file starts with
// u32 64; its ground section at +0x40 (FUN_0019D5A0): u32 cells x, z, two u32, u16 texture count, u16 UV count, u32;
// from +0x5C one 24-byte point per grid point, rows of (cells x + 1) points, x fastest: f32 height (y down), u32
// textures (bits 0-6 layer 1, 16-22 layer 2, bit 31 two layers, 0x800 / 0x8000000 UV start at 0), u32 UV corner
// entries (bits 0-13 layer 1, 16-29 layer 2), u32, colour R G B (+ an unused byte), the layer-2 alpha of the cell's
// four corners ((x,z), (x,z+1), (x+1,z), (x+1,z+1)); then the texture table (0x28 bytes: image, flags (2 = axes
// swapped), x0, z0, repeat x, z, kx, kz, f32 step u, v) and the UV corner table (0x20 bytes: the four corners' (u, v)).
// Point (ix, iz) lies at (500 ix, height, 500 iz) in stage space, the space of the game's ground patches. Texture
// coordinates as the game's strip builders FUN_0019E3B0 / FUN_0019DE40 with FUN_0019D8B0's run start.
//
// Everything here is read from the player's disc and game memory at run time; nothing derived from the game is kept.
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ps2x::native { struct StageGround; }

namespace dw5xl::stage_ground
{
    constexpr float kSpacing = 500.0f;

    struct Point
    {
        float height = 0.0f;
        uint32_t textures = 0, uvEntries = 0, word12 = 0;
        uint8_t rgb[3] = {};
        uint8_t alpha[4] = {};   // the cell's layer-2 corner alphas
    };

    struct Texture
    {
        int32_t image = 0, flags = 0, x0 = 0, z0 = 0, repeatX = 1, repeatZ = 1, kx = 0, kz = 0;
        float stepU = 0.0f, stepV = 0.0f;
    };

    struct Stage
    {
        int entry = -1;   // LINKDATA entry
        uint32_t cellsX = 0, cellsZ = 0;
        std::vector<Point> points;                            // (cellsX + 1) * (cellsZ + 1), row by row
        std::vector<Texture> textures;
        std::vector<std::array<std::array<float, 2>, 4>> uvs; // corner (u, v) per entry
        std::vector<uint8_t> section;                         // the ground section's bytes (file +0x40 ...)

        uint32_t width() const { return cellsX + 1u; }
        uint32_t depth() const { return cellsZ + 1u; }
        const Point &at(uint32_t ix, uint32_t iz) const { return points[size_t(iz) * width() + ix]; }
    };

    // A stage file (unpacked) -> its ground; false when it is not one.
    bool parseStage(const uint8_t *data, size_t size, Stage &out);

    struct RunStart { float u = 0.0f, v = 0.0f, du = 0.0f, dv = 0.0f; };
    // FUN_0019D8B0: texture coordinates at the start of a run of cells along x from (px, pz), and their step per cell.
    RunStart runStart(const Texture &t, int px, int pz, bool atZero);

    // A cell's layers: texture number, and whether its UVs start at 0. One or two.
    struct Layer { uint32_t texture = 0; bool atZero = false; };
    int cellLayers(const Stage &s, uint32_t ix, uint32_t iz, Layer out[2]);

    // Texture coordinates of corner c ((x,z), (x,z+1), (x+1,z), (x+1,z+1)) of cell (ix, iz), layer 0 or 1, as the
    // game draws the cell when a strip run starts at it (runs starting further left give the same picture: the
    // difference is a whole number of texture repeats).
    std::array<float, 2> cellUv(const Stage &s, uint32_t ix, uint32_t iz, int layer, int corner);

    // A point of a decoded ground patch (stage space) with its colour, for finding the stage.
    struct Sample { float x = 0.0f, height = 0.0f, z = 0.0f; uint8_t rgb[3] = {}; };
    // True when every sample lies on a grid point of s with exactly its height. Colours are not compared: the game
    // brightens some points' colour after loading (Ji Province: 59 of 14641 points; heights never change).
    bool matches(const Stage &s, const Sample *samples, size_t count);

    // The game's GS registers for one image number (0x40 bytes in game memory: 4 (value, register) pairs).
    struct ImageRegs { uint64_t tex0 = 0, tex1 = 0, clamp = 0, miptbp1 = 0; bool ok = false; };
    // US: the image table pointer at 0x3596D0 (gp-0x79A0), the ground section pointer at 0x3596D4 (gp-0x799C). Reads
    // the images the stage's textures use, after checking that the section in game memory is this stage's. False:
    // not the US program, a pointer outside RAM, or another stage loaded.
    bool readImages(const uint8_t *ram, size_t ramSize, const Stage &s, std::vector<ImageRegs> &out);
    constexpr uint32_t kUsImageTable = 0x3596D0u, kUsGroundSection = 0x3596D4u;

    // The ground as chunks of 8 x 8 cells, each at three distance levels (every point, every 2nd, every 4th) with
    // skirts (a strip hanging down from every chunk edge, so levels that meet do not open cracks). Vertices in stage
    // space; triangles listed per layer combination.
    struct MeshVertex
    {
        float pos[3];
        float uv[2][2];      // layer 1, layer 2
        uint8_t rgba[4];     // colour, and layer 2's alpha in a
        uint8_t share;       // issue 141: the group's other material's share at this point (0..128)
    };
    // edge: -1 the ground; 0..3 the skirt of the chunk's edge at z0, z1, x0, x1 (issue 133 M2: drawn only where the
    // neighbour across it is drawn at another level)
    // (issue 141 replaced issue 137's border quads)
    struct MeshGroup { uint32_t textures[2] = {}; int layers = 1; uint32_t firstIndex = 0, indexCount = 0; int edge = -1;
                       uint32_t other = ~0u; };   // issue 141: the neighbouring first-layer texture mixed in (level 0), ~0u none
    struct ChunkLevel { uint32_t firstVertex = 0, vertexCount = 0; std::vector<MeshGroup> groups; };
    // skirt: how far its skirts hang (stage units, y down): twice the largest height error of a coarser level along
    // the chunk's edges plus kSkirtMargin, so two neighbours at any levels leave no gap.
    struct Chunk { uint32_t ix = 0, iz = 0; float minY = 0.0f, maxY = 0.0f, skirt = 0.0f; std::array<ChunkLevel, 3> levels; };
    struct Mesh
    {
        static constexpr uint32_t kChunkCells = 8;
        static constexpr float kSkirtMargin = 20.0f;
        std::vector<MeshVertex> vertices;
        std::vector<uint32_t> indices;
        std::vector<Chunk> chunks;
    };
    void buildMesh(const Stage &s, Mesh &out);
    // Issue 133 M2: the mesh as the runtime draws it (normals from the grid, textures as the images' GS registers);
    // nullptr when an image a group uses is not known.
    std::shared_ptr<const ps2x::native::StageGround> toRuntime(const Stage &s, const Mesh &mesh, const std::vector<ImageRegs> &images);

    // All stage files of a game folder (LINKDATA.IDX/BIN), read once.
    class StageIndex
    {
    public:
        bool load(const std::string &gameFolder);
        void add(Stage s) { m_stages.push_back(std::move(s)); }
        const std::vector<Stage> &stages() const { return m_stages; }
        // The single stage matching every sample; nullptr when none or more than one does (matching: how many do;
        // a small flat patch can fit several stages by heights).
        // hintEntry (issue 131): when several match (12 pairs of the US stage files have the same heights and differ
        // in their textures), the one with this entry, if it is among them.
        const Stage *identify(const Sample *samples, size_t count, int *matching = nullptr, int hintEntry = -1) const;
        const Stage *byEntry(int entry) const;

    private:
        std::vector<Stage> m_stages;
    };

    // The LINKDATA entry of the game's stage number (US: 73 stage files, every second entry from 2068; checked
    // against found stages 0 -> 2068, 39 -> 2146, 54 -> 2176); -1 outside.
    int entryOfStage(int stage);

    // Run time (the game): the stage index is loaded on a thread at start; observe() is called by the ground-patch
    // decoder with a patch's points and the TEX0 of its first strip's layers. It finds the stage, reads the image
    // table and builds the mesh (once per stage), and checks the image table against the patch's TEX0 every patch.
    struct Current
    {
        const Stage *stage = nullptr;
        std::shared_ptr<const Mesh> mesh;
        std::vector<ImageRegs> images;
    };
    void startLoading(const std::string &gameFolder, const uint8_t *ram, size_t ramSize);
    void observe(const Sample *samples, size_t count, const uint64_t *tex0, int layers);
    Current current();
} // namespace dw5xl::stage_ground
