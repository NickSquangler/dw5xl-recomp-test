#pragma once
// DW5XL fork, issue 123 steps 2-3: a world-space cache of the static scene (terrain, buildings, trees and fences: the
// WORLD programs' decoded pieces), so the ray-traced scene keeps what the game culled when it left the picture.
// CPU only (no GPU types): the renderer (gs_native_renderer.cpp) builds one acceleration structure per model from the
// arena below and places it with one instance per placement.
//
// Model: one decoded draw of a static mesh (its key: the mesh's model key, its draw number within the batch, the
// texture state, the vertex count), stored once in model space (inverse(model-to-view) * the drawn view positions).
// A model is admitted to the arena only when two sightings in different frames agree (vertex for vertex), so meshes
// that change every frame (the unstable pieces of step 0) never are. Placement: a model at a place in the world
// (model-to-world = inverse(world-to-view of the frame) * model-to-view); matched across frames by model, origin
// within kMatch units and the same turn (as the step 0 census).
// Unseen placements (not drawn this frame) are used while within the range of the camera and outside the picture
// (the game draws what is in the picture: a placement in the picture that was not drawn for kMissFrames frames
// moved or went away and is dropped); dropped too after kForgetFrames frames unseen.
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace ps2x::gs
{
class WorldCache
{
public:
    static constexpr float kMatch = 24.0f;            // a placement's origin may move this much between sightings
    static constexpr float kSameTurn = 0.999f;        // cos between the x axes of two sightings of one placement
    static constexpr float kSameVertex = 0.5f;        // model-space units: two sightings of one model agree
    static constexpr uint32_t kMissFrames = 2u;       // in the picture and not drawn this often: gone
    static constexpr uint64_t kForgetFrames = 3600u;  // unseen this long: dropped (60 s at 60 frames a second)
    static constexpr size_t kMaxArenaTriangles = 2000000u, kMaxPlacements = 100000u, kMaxCandidates = 4096u;

    struct State { uint32_t words[8]; };   // the renderer's CasterState, copied as is

    struct Model
    {
        uint64_t key = 0;
        bool ground = false;          // terrain: the ground part of the scene (instance mask 2)
        bool admitted = false, built = false;
        uint32_t first = 0, triangles = 0;   // in the arena (triangles)
        float centre[3] = {}, radius = 0;    // model space
    };
    struct Instance
    {
        uint32_t model = 0;
        float modelToView[3][4] = {};
    };
    struct Totals
    {
        uint64_t candidates = 0, admitted = 0, unstable = 0, drawnInstances = 0, cachedInstances = 0, newPlacements = 0,
                 matchedPlacements = 0, droppedInPicture = 0, droppedOld = 0, droppedRange = 0, clears = 0;
    };

    // a draw of a static mesh. Returns the admitted model's index (draw it as an instance: the caller leaves it out
    // of the frame's own triangles), else -1 (draw it as before; the sighting is noted). viewVerts: x, y, z at
    // [i * strideFloats], texels: u, v per vertex (2 floats), state: null for a draw without texture.
    int noteDraw(uint64_t key, bool ground, uint64_t frame, const float modelToView[3][4], const float *viewVerts, size_t count,
                 size_t strideFloats, const float *texels, const State *state);
    // the models admitted since the last call (their acceleration structures are to be built)
    std::vector<uint32_t> takeNewModels();
    void markBuilt(uint32_t model) { m_models[model].built = true; }

    // this frame's drawn instances, placed in the world with the frame's world-to-view; then the unseen placements
    // in range and outside the picture as instances in this view. picture: (fx, fy, cx, cy) and the window rectangle
    // (x0, y0, x1, y1) in the same coordinates (GS coordinates minus the offset)
    void placeFrame(const std::vector<Instance> &drawn, const float worldToView[3][4], uint64_t frame);
    void unseen(const float worldToView[3][4], const float picture[4], const float rect[4], float radius, uint64_t frame,
                std::vector<Instance> &out);

    void clear();
    const std::vector<Model> &models() const { return m_models; }
    const std::vector<float> &arenaVerts() const { return m_verts; }     // 4 floats a vertex: x, y, z, state (1-based, 0: none)
    const std::vector<float> &arenaTexels() const { return m_texels; }   // 2 floats a vertex
    const std::vector<State> &arenaStates() const { return m_states; }
    size_t placements() const { return m_placements.size(); }
    const Totals &totals() const { return m_totals; }

private:
    struct Candidate
    {
        bool ground = false, unstable = false;
        uint64_t frame = 0;
        std::vector<float> verts, texels;   // model space, as the first sighting
        bool hasState = false;
        State state{};
    };
    struct Placement
    {
        uint32_t model = 0;
        float modelToWorld[3][4] = {};
        uint64_t lastFrame = 0, lastMissFrame = 0;   // (unseen may run twice a frame: rays and shadow casters)
        uint32_t misses = 0;
    };
    void admit(uint64_t key, Candidate &c);

    std::vector<Model> m_models;
    std::unordered_map<uint64_t, uint32_t> m_byKey;     // admitted models
    std::unordered_map<uint64_t, Candidate> m_candidates;
    std::vector<uint32_t> m_newModels;
    std::vector<float> m_verts, m_texels;
    std::vector<State> m_states;
    std::vector<Placement> m_placements;
    std::unordered_multimap<uint32_t, uint32_t> m_placementsByModel;   // model -> placement index
    Totals m_totals;
};

// affine 3x4 helpers (rows): out = a * b; inverse (false: singular)
void affineMultiply(const float a[3][4], const float b[3][4], float out[3][4]);
bool affineInvert(const float m[3][4], float out[3][4]);
} // namespace ps2x::gs
