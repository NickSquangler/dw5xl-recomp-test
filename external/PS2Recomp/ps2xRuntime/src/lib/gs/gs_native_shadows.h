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
#include <cstddef>
#include <cstdint>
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
};

struct Cascade
{
    float rows[12] = {};          // view -> this cascade's map x, y (-1..1), depth (0..1, nearest to the light first)
    float start = 0, end = 0;     // the view depths it serves (start: the end of the one before, 0 for the first)
    float texel = 0;              // view units per texel
    float range = 1;              // view units over its depth 0..1
    uint32_t first = 0, triangles = 0;   // its casters in Result::vertices (triangles)
};

struct Result
{
    int count = 0;
    uint32_t size = 0;
    Cascade cascade[kMaxCascades];
    std::vector<float> vertices;      // every cascade's casters one after the other (x y z w)
    uint64_t casters = 0;             // caster triangles given
    uint64_t leftOut = 0;             // ... in the view up to the last cascade's end and drawn into no map (should be 0)
    uint64_t beyond = 0;              // ... beyond the last cascade's end and drawn into no map
    bool snapped = false;             // centres snapped in a world-fixed space
};

// false: nothing to draw (no light, no casters, no camera); out.count is 0 then.
bool build(const Input &in, const Level &level, Result &out);
} // namespace ps2x::gs::shadows
