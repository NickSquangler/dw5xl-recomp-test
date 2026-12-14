#pragma once
// DW5XL fork, issue 101 (modern renderer), phase 1 step 1: the game's character/soldier batches as 3D meshes,
// read from the inputs of the VU1 program that draws them (decoded in phase 0, tools/debug/vu1_da28_check.py).
// Positions and normals are in the camera's view space (x right, y down, z = depth forward); the frame's
// projection maps them back to the PS2 screen exactly as the program does.
#include <cstdint>
#include <mutex>
#include <vector>

struct VU1State;

namespace ps2x::native
{
    // The PS2 projection: screen X = fx * x / z + cx, Y = fy * y / z + cy (GS pixels, before the 12.4 fixed
    // point), GS Z = za + zb / z.
    struct Camera
    {
        float fx = 0, fy = 0, cx = 0, cy = 0, za = 0, zb = 0;
    };

    struct Vertex
    {
        float pos[3];
        float normal[3];
        float uv[2];
        bool noKick; // the strip's first two vertices: no triangle ends here (GS ADC)
    };

    // One run of the character program: a textured, Gouraud-shaded, fogged, blended triangle strip.
    struct Batch
    {
        uint64_t field = 0;      // GS field counter when the run started
        uint32_t sequence = 0;   // order among this field's VU1 runs (the GS draws them in this order)
        Camera camera;
        float light[3] = {};     // light direction in view space (towards the light)
        float lightColor[3] = {};
        float ambient[3] = {};
        float maxColor[4] = {};  // the program's colour limit (vf29); w: the vertex alpha it sends (issue 101 phase 2)
        uint64_t header[8] = {}; // the program's 4 header qwords (GIF tag and A+D register writes) it sends first
        std::vector<Vertex> vertices;
    };

    // Is this the character program, entered at its start (VU1 code image, entry pc)? Cached per code image.
    bool isCharacterProgram(const uint8_t *vuCode, uint32_t pc, uint64_t codeGeneration);

    // Decodes one run from the VU1 data memory and registers at its start. false: not decodable.
    bool decodeCharacterBatch(const uint8_t *vuData, const VU1State &state, Batch &out);

    // The batches of recent fields, for the renderer (thread safe; written by the VU1 thread).
    class Scene
    {
    public:
        static Scene &instance();
        static bool enabled();    // PS2X_NATIVE_SCENE=1 (record meshes) or 2 (draw them natively); default off
        static bool drawNative(); // PS2X_NATIVE_SCENE=2, or PC SETTINGS -> NEW RENDERER
        static void setDrawNative(bool on);   // live: the next character batches go one way or the other
        // Phase 2: the native renderer lights characters per pixel (the program's formula, at every pixel); default on
        static bool perPixelLighting();
        static void setPerPixelLighting(bool on);
        // Phase 2: characters cast real-time shadows (default on)
        static bool shadows();
        static void setShadows(bool on);
        // Phase 2: ambient occlusion on what the GS drew before the characters (default on)
        static bool ambientOcclusion();
        static void setAmbientOcclusion(bool on);
        // Phase 2: one bounce of light between what is on screen (screen-space global illumination; default on)
        static bool globalIllumination();
        static void setGlobalIllumination(bool on);
        void add(Batch &&batch);
        // The batches of the latest field that has ended (moved out); false when there is none new.
        bool takeCompletedField(std::vector<Batch> &out, uint64_t &field);
        uint64_t batchesSeen() const { return m_seen; }

    private:
        std::mutex m_lock;
        std::vector<Batch> m_current, m_completed;
        uint64_t m_currentField = UINT64_MAX, m_completedField = UINT64_MAX;
        bool m_completedFresh = false;
        uint32_t m_sequence = 0;
        uint64_t m_seen = 0;
    };
} // namespace ps2x::native
