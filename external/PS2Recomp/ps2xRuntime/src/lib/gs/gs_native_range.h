// SPDX-License-Identifier: GPL-3.0-only
// DW5XL fork, issue 123 step 0 (DW5XL-DEBUG, counters only, no picture change): what a world-space cache of the
// static scene (terrain, buildings, trees/fences: decoded batches with a model key) would hold. Each frame's static
// batches are placed in the world with the frame's camera (the game's frame record) and remembered by their model key
// and place; once a second (PS2X_STATS) one `[native:range]` line says how many pieces each frame had, how many lay
// wholly outside the picture, how many came back after leaving, and how many remembered pieces lie within 9000 and
// 18 000 units of the camera without being drawn this frame (what the cache would add to the rays and shadows).
#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ps2x::gs
{
// Issue 123 step 1: the motion from one camera's view to another's, now * inverse(before) (3x4 world-to-view
// transforms: a rotation with a uniform scale and a translation); false when before does not invert
bool viewMotion(const float before[3][4], const float now[3][4], float motion[3][4]);
// two motions equal within the precision the game's matrices carry (turn 2e-3, move 2 units + 0.2 %)
bool sameMotion(const float a[3][4], const float b[3][4]);

class RangeCensus
{
public:
    // view-space points (x, y, z at p[0..2], `strideFloats` apart) projected with the camera (fx, fy, cx, cy: GS
    // coordinates) and shifted by the offset: true when all lie in front and their box misses the scissor rectangle
    // (inclusive window pixels); a batch reaching behind the camera counts as inside
    static bool outsidePicture(const float *p, size_t count, size_t strideFloats, const float camera[6], float ofx, float ofy,
                               const int scissor[4]);
    // one decoded batch of the frame; static = terrain, building or prop with a model key; camera: fx fy cx cy za zb
    void note(bool isStatic, uint64_t modelKey, const float modelToView[3][4], uint32_t triangles, bool outside, const float camera[6]);
    bool hasCamera() const { return m_hasCamera; }
    const float *camera() const { return m_camera; }
    // the frame ended: worldToView from the game's record (nullptr: not known, its pieces are not placed); returns a
    // report line once a second of `now`
    bool endFrame(const float (*worldToView)[4], std::chrono::steady_clock::time_point now, std::string &line);

    struct Totals   // the current window's sums (also for the unit test)
    {
        uint64_t frames = 0, framesNoWorld = 0;
        uint64_t staticBatches = 0, staticTriangles = 0, otherBatches = 0, staticOutside = 0, otherOutside = 0;
        uint64_t pieceNew = 0, pieceContinuing = 0, pieceBack2s = 0, pieceBackLater = 0;
        uint64_t newKnownModel = 0;   // new pieces whose model key is remembered elsewhere (instances, or drift)
        double worstMatch = 0.0;      // the largest distance of a piece matched to a remembered one (units)
    };
    const Totals &totals() const { return m_window; }
    struct RangeCount { uint64_t pieces = 0, triangles = 0, offscreen = 0, offscreenTriangles = 0; };
    RangeCount inRange(float radius) const;   // remembered pieces near the last placed camera
    size_t remembered() const { return m_pieces.size(); }

private:
    struct Pending { uint64_t key; float modelToView[3][4]; uint32_t triangles; };
    // remembered by model key; a piece matches one of its key within kMatch units and nearly the same turn (the
    // place found through the camera wobbles by a few units: rounded keys flipped, issue 123 run 1)
    struct Piece { uint64_t lastFrame; float centre[3]; float axis[3]; uint32_t triangles; };
    std::vector<Pending> m_frame;
    std::unordered_multimap<uint64_t, Piece> m_pieces;
    Totals m_window;
    uint64_t m_frameNo = 0;
    float m_eye[3] = {};
    bool m_eyeValid = false;
    float m_camera[6] = {};
    bool m_hasCamera = false;
    std::chrono::steady_clock::time_point m_windowStart{};
};
} // namespace ps2x::gs
