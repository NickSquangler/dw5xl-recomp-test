// SPDX-License-Identifier: GPL-3.0-only
// DW5XL fork, issue 123 step 0: see gs_native_range.h.
#include "gs_native_range.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace ps2x::gs
{
namespace
{
constexpr uint64_t kBackWindow = 120;     // game frames: "came back within about 2 s"
constexpr uint64_t kForget = 3600;        // game frames a piece is remembered without being seen (about 60 s)
constexpr size_t kMaxPieces = 200000;
constexpr float kMatch = 24.0f;           // units: the same piece seen again (the camera's place wobbles a little)
constexpr float kSameTurn = 0.999f;       // cosine between the model's x axes in the world

// the inverse of a 3x4 affine (rotation and uniform scale, as the game's world-to-view)
bool invert(const float (*m)[4], float out[3][4])
{
    const float a = m[0][0], b = m[0][1], c = m[0][2], d = m[1][0], e = m[1][1], f = m[1][2], g = m[2][0], h = m[2][1], i = m[2][2];
    const float A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
    const float det = a * A + b * B + c * C;
    if (!(std::fabs(det) > 1e-12f)) return false;
    const float s = 1.0f / det;
    const float r[3][3] = {{A * s, -(b * i - c * h) * s, (b * f - c * e) * s},
                           {B * s, (a * i - c * g) * s, -(a * f - c * d) * s},
                           {C * s, -(a * h - b * g) * s, (a * e - b * d) * s}};
    for (int row = 0; row < 3; ++row)
    {
        for (int col = 0; col < 3; ++col) out[row][col] = r[row][col];
        out[row][3] = -(r[row][0] * m[0][3] + r[row][1] * m[1][3] + r[row][2] * m[2][3]);
    }
    return true;
}
} // namespace

bool viewMotion(const float before[3][4], const float now[3][4], float motion[3][4])
{
    float inverse[3][4];
    if (!invert(before, inverse)) return false;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c)
            motion[r][c] = now[r][0] * inverse[0][c] + now[r][1] * inverse[1][c] + now[r][2] * inverse[2][c] + (c == 3 ? now[r][3] : 0.0f);
    return true;
}

bool sameMotion(const float a[3][4], const float b[3][4])
{
    for (int r = 0; r < 3; ++r)
    {
        for (int c = 0; c < 3; ++c)
            if (!(std::fabs(a[r][c] - b[r][c]) <= 2e-3f)) return false;
        if (!(std::fabs(a[r][3] - b[r][3]) <= 2.0f + 2e-3f * std::max(std::fabs(a[r][3]), std::fabs(b[r][3])))) return false;
    }
    return true;
}

bool RangeCensus::outsidePicture(const float *p, size_t count, size_t strideFloats, const float camera[6], float ofx, float ofy,
                                 const int scissor[4])
{
    if (count == 0 || !(std::fabs(camera[0]) > 1e-6f)) return false;
    float x0 = 1e30f, y0 = 1e30f, x1 = -1e30f, y1 = -1e30f;
    for (size_t k = 0; k < count; ++k, p += strideFloats)
    {
        const float z = p[2];
        if (!(z > 1.0f)) return false;   // reaches behind the camera: not decided here
        const float x = camera[0] * p[0] / z + camera[2] - ofx, y = camera[1] * p[1] / z + camera[3] - ofy;
        x0 = std::min(x0, x); x1 = std::max(x1, x);
        y0 = std::min(y0, y); y1 = std::max(y1, y);
    }
    return x1 < float(scissor[0]) || x0 > float(scissor[2]) + 1.0f || y1 < float(scissor[1]) || y0 > float(scissor[3]) + 1.0f;
}

void RangeCensus::note(bool isStatic, uint64_t modelKey, const float modelToView[3][4], uint32_t triangles, bool outside,
                       const float camera[6])
{
    if (!m_hasCamera && camera && std::fabs(camera[0]) > 1e-6f)
    {
        std::memcpy(m_camera, camera, sizeof(m_camera));
        m_hasCamera = true;
    }
    if (!isStatic || modelKey == 0)
    {
        ++m_window.otherBatches;
        m_window.otherOutside += outside ? 1u : 0u;
        return;
    }
    ++m_window.staticBatches;
    m_window.staticTriangles += triangles;
    m_window.staticOutside += outside ? 1u : 0u;
    Pending pending{modelKey, {}, triangles};
    std::memcpy(pending.modelToView, modelToView, sizeof(pending.modelToView));
    m_frame.push_back(pending);
}

bool RangeCensus::endFrame(const float (*worldToView)[4], std::chrono::steady_clock::time_point now, std::string &line)
{
    ++m_frameNo;
    ++m_window.frames;
    float viewToWorld[3][4];
    if (!worldToView || !invert(worldToView, viewToWorld))
        ++m_window.framesNoWorld;
    else
    {
        for (int r = 0; r < 3; ++r) m_eye[r] = viewToWorld[r][3];
        m_eyeValid = true;
        for (const Pending &p : m_frame)
        {
            // model -> world = view -> world after model -> view; its model key, place and turn name it
            float w[3][4];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 4; ++c)
                    w[r][c] = viewToWorld[r][0] * p.modelToView[0][c] + viewToWorld[r][1] * p.modelToView[1][c] +
                              viewToWorld[r][2] * p.modelToView[2][c] + (c == 3 ? viewToWorld[r][3] : 0.0f);
            const float centre[3] = {w[0][3], w[1][3], w[2][3]};
            float axis[3] = {w[0][0], w[1][0], w[2][0]};
            const float len = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
            if (len > 1e-6f)
                for (float &a : axis) a /= len;
            auto range = m_pieces.equal_range(p.key);
            auto it = m_pieces.end();
            float best = kMatch * kMatch;
            for (auto at = range.first; at != range.second; ++at)
            {
                const Piece &q = at->second;
                const float dx = q.centre[0] - centre[0], dy = q.centre[1] - centre[1], dz = q.centre[2] - centre[2];
                const float d2 = dx * dx + dy * dy + dz * dz;
                const float turn = q.axis[0] * axis[0] + q.axis[1] * axis[1] + q.axis[2] * axis[2];
                if (d2 <= best && turn > kSameTurn)
                {
                    best = d2;
                    it = at;
                }
            }
            if (it == m_pieces.end())
            {
                if (range.first != range.second) ++m_window.newKnownModel;
                if (m_pieces.size() < kMaxPieces)
                {
                    Piece piece{m_frameNo, {centre[0], centre[1], centre[2]}, {axis[0], axis[1], axis[2]}, p.triangles};
                    m_pieces.emplace(p.key, piece);
                }
                ++m_window.pieceNew;
                continue;
            }
            m_window.worstMatch = std::max(m_window.worstMatch, double(std::sqrt(best)));
            const uint64_t gap = m_frameNo - it->second.lastFrame;
            if (gap == 0) continue;   // twice in one frame (several runs of one piece)
            if (gap == 1) ++m_window.pieceContinuing;
            else if (gap <= kBackWindow) ++m_window.pieceBack2s;
            else ++m_window.pieceBackLater;
            it->second.lastFrame = m_frameNo;
            it->second.triangles = std::max(it->second.triangles, p.triangles);
        }
    }
    m_frame.clear();
    m_hasCamera = false;
    if (m_windowStart == std::chrono::steady_clock::time_point{}) m_windowStart = now;
    if (now - m_windowStart < std::chrono::seconds(1)) return false;
    for (auto it = m_pieces.begin(); it != m_pieces.end();)
        it = m_frameNo - it->second.lastFrame > kForget ? m_pieces.erase(it) : std::next(it);
    const RangeCount near = inRange(9000.0f), far = inRange(18000.0f);
    const Totals &t = m_window;
    const double f = double(std::max<uint64_t>(t.frames, 1));
    char text[1024];
    std::snprintf(text, sizeof(text),
                  "[native:range] frames=%llu noWorld=%llu static/frame=%.1f staticTris/frame=%.0f other/frame=%.1f "
                  "outside static/other=%llu/%llu pieces new/continuing/back2s/backLater=%llu/%llu/%llu/%llu remembered=%zu "
                  "in9000 pieces/tris=%llu/%llu offscreen=%llu/%llu in18000=%llu/%llu offscreen=%llu/%llu cacheMB~%.1f "
                  "newKnownModel=%llu worstMatch=%.1f",
                  (unsigned long long)t.frames, (unsigned long long)t.framesNoWorld, double(t.staticBatches) / f,
                  double(t.staticTriangles) / f, double(t.otherBatches) / f, (unsigned long long)t.staticOutside,
                  (unsigned long long)t.otherOutside, (unsigned long long)t.pieceNew, (unsigned long long)t.pieceContinuing,
                  (unsigned long long)t.pieceBack2s, (unsigned long long)t.pieceBackLater, m_pieces.size(),
                  (unsigned long long)near.pieces, (unsigned long long)near.triangles, (unsigned long long)near.offscreen,
                  (unsigned long long)near.offscreenTriangles, (unsigned long long)far.pieces, (unsigned long long)far.triangles,
                  (unsigned long long)far.offscreen, (unsigned long long)far.offscreenTriangles,
                  double(far.triangles) * 72.0 / (1024.0 * 1024.0),   // 3 vertices x (16 B position + 8 B texels)
                  (unsigned long long)t.newKnownModel, t.worstMatch);
    line = text;
    m_window = {};
    m_windowStart = now;
    return true;
}

RangeCensus::RangeCount RangeCensus::inRange(float radius) const
{
    RangeCount out;
    if (!m_eyeValid) return out;
    const float r2 = radius * radius;
    for (const auto &[key, p] : m_pieces)
    {
        const float dx = p.centre[0] - m_eye[0], dy = p.centre[1] - m_eye[1], dz = p.centre[2] - m_eye[2];
        if (dx * dx + dy * dy + dz * dz > r2) continue;
        ++out.pieces;
        out.triangles += p.triangles;
        if (p.lastFrame != m_frameNo)
        {
            ++out.offscreen;
            out.offscreenTriangles += p.triangles;
        }
    }
    return out;
}
} // namespace ps2x::gs
