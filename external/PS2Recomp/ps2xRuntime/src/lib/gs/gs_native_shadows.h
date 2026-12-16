// SPDX-License-Identifier: GPL-3.0-only
#pragma once
// DW5XL fork, issue 106: shadow cascades for the native renderer (SHADOW QUALITY MEDIUM, HIGH, ULTRA). The method is
// Granite's (MIT, vendored with paraLLEl-GS: application/scene_viewer_application.cpp setup_shadow_map, shaders
// assets/shaders/lights/lighting_resources.h and pcf.h): the view's depth split into slices, each slice an
// orthographic map from the light fitted to the bounding sphere of its part of the view, its centre snapped to whole
// texels in a light space fixed in the world (so edges do not crawl when the camera moves), the last fifth of each
// slice blended into the next, and a 6 x 6 filtered PCF. This part is the CPU side: the slices, their maps' transforms
// and the caster triangles each map draws. LOW keeps the single map of issue 101 phase 3 (gs_native_renderer.cpp
// buildShadowFrame); OFF draws none.
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace ps2x::gs::shadows
{
constexpr int kMaxCascades = 4;
constexpr float kBlend = 0.2f;   // the last fifth of a cascade blends into the next (Granite: BEGIN_LERP_FRACT 0.8)
constexpr float kFade = 0.1f;    // the last tenth of the last cascade fades to no shadow

// A SHADOW QUALITY level: 0 OFF, 1 LOW (the single map), 2 MEDIUM, 3 HIGH, 4 ULTRA. Cascades end at these view
// depths (game units, about 1 cm): the battle's near layer has its fog from 7000 and its far plane at 9000.
struct Level
{
    int cascades = 0;           // 0: no cascades (OFF, LOW)
    uint32_t size = 0;          // texels per side of each cascade's map
    float end[kMaxCascades] = {};
};
Level level(int quality);

// The frame the cascades cover: the camera (pixel = fx x / z + cx - ofx, as the batches project) and the frame's
// rectangle in pixels (x1, y1: one past the last).
struct View
{
    float fx = 0, fy = 0, cx = 0, cy = 0, ofx = 0, ofy = 0;
    float x0 = 0, y0 = 0, x1 = 0, y1 = 0;
};

struct Input
{
    const float *casters = nullptr;   // view space x y z w per vertex, 3 vertices per triangle
    size_t floats = 0;
    float light[3] = {};              // towards the light, view space (the batches' light)
    View view;
    // a space fixed in the world, as rows mapping it to view space (rigid, possibly scaled): the light space is built in
    // it and the maps' centres snap to whole texels there. null: view space (correct shadows, edges may crawl on turns)
    const float (*anchorToView)[4] = nullptr;
    bool countMissed = true;          // count the casters no map took (Result::leftOut, beyond): for PS2X_STATS only
};

struct Cascade
{
    float rows[12] = {};          // view -> this cascade's map x, y (-1..1), depth (0..1, nearest to the light first)
    float start = 0, end = 0;     // the view depths it serves (start: the end of the one before, 0 for the first)
    float texel = 0;              // view units per texel
    float range = 1;              // view units over its depth 0..1
    uint32_t first = 0, triangles = 0;   // its casters in Result::indices (triangles: 3 numbers each)
};

struct Result
{
    int count = 0;
    uint32_t size = 0;
    Cascade cascade[kMaxCascades];
    // issue 109 step 6: every cascade's casters one after the other, as vertex numbers into Input::casters (3 per
    // triangle; drawn from the casters with an index buffer). Before, the triangles were copied here (48 bytes each).
    std::vector<uint32_t> indices;
    uint64_t casters = 0;             // caster triangles given
    uint64_t leftOut = 0;             // ... in the view up to the last cascade's end and drawn into no map (should be 0)
    uint64_t beyond = 0;              // ... beyond the last cascade's end and drawn into no map
    bool snapped = false;             // centres snapped in a world-fixed space
    uint64_t buildNs = 0;             // issue 109: how long build() took on the helper thread (Builder only)
};

// false: nothing to draw (no light, no casters, no camera); out.count is 0 then.
bool build(const Input &in, const Level &level, Result &out);
// build()'s checks before its work: false when it would give no maps at all (it can still find no caster in them)
bool canBuild(const Input &in, const Level &level);
// Issue 110 step 2 (SHADOW ANGLE): the light (towards it) raised to at least minDegrees above the ground, its compass
// direction (the part across `up`, the world's up, unit) kept; the result is unit length. minDegrees <= 0, or a light
// already that high: the light unchanged (GAME). A light with no part across up goes straight up.
void steepenLight(const float light[3], const float up[3], float minDegrees, float out[3]);

// Issue 109 step 6: build() on a helper thread, so the GS worker does not wait for it. start() takes the casters (they
// stay with the builder until finish()) and copies everything else the input points to; finish() waits for the build
// if it is still running, then gives the result and the casters back. One build at a time.
class Builder
{
public:
    Builder() = default;
    ~Builder();
    Builder(const Builder &) = delete;
    Builder &operator=(const Builder &) = delete;
    void start(std::vector<float> &&casters, const Input &in, const Level &level);
    bool pending() const { return m_started; }
    bool finish(Result &out, std::vector<float> &casters);

private:
    void run();
    std::thread m_thread;
    std::mutex m_mutex;
    std::condition_variable m_cv;
    bool m_started = false;           // start() called, finish() not yet (GS worker side only)
    bool m_job = false, m_done = false, m_quit = false;
    std::vector<float> m_casters;
    Input m_in;
    float m_anchor[3][4] = {};
    Level m_level;
    Result m_result;
    bool m_ok = false;
};
} // namespace ps2x::gs::shadows
