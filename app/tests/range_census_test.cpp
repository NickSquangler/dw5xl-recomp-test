// SPDX-License-Identifier: GPL-3.0-only
// DW5XL fork, issue 123 step 0: the range census. Static pieces seen with a turning camera are recognised by their
// model key and world place (not by their changing model-to-view), pieces that leave and come back are counted as
// back, remembered pieces near the camera that the frame did not draw are counted as offscreen, and the picture test
// tells batches beside, inside and behind the view apart.
#include "gs/gs_native_range.h"
#include "gs/gs_native_world.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_failures = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++g_failures; } } while (0)

namespace
{
using Clock = std::chrono::steady_clock;
// world -> view: turned by yaw about y, eye at (ex, 0, ez)
void worldToView(float yaw, float ex, float ez, float out[3][4])
{
    const float c = std::cos(yaw), s = std::sin(yaw);
    const float r[3][3] = {{c, 0, -s}, {0, 1, 0}, {s, 0, c}};
    for (int i = 0; i < 3; ++i)
    {
        for (int k = 0; k < 3; ++k) out[i][k] = r[i][k];
        out[i][3] = -(r[i][0] * ex + r[i][2] * ez);
    }
}
// model -> view for a piece standing at world (x, 0, z), not turned
void modelToView(const float w2v[3][4], float x, float z, float out[3][4])
{
    for (int i = 0; i < 3; ++i)
    {
        for (int k = 0; k < 3; ++k) out[i][k] = w2v[i][k];
        out[i][3] = w2v[i][0] * x + w2v[i][2] * z + w2v[i][3];
    }
}
const float kCamera[6] = {500.0f, 500.0f, 2048.0f, 2048.0f, -469.0f, 4220067.0f};
} // namespace

int main()
{
    using ps2x::gs::RangeCensus;
    // the picture test: GS centre 2048 with offset 2048 - 320 -> window centre 320; scissor 640x448
    {
        const int scissor[4] = {0, 0, 639, 447};
        const float ofx = 2048.0f - 320.0f, ofy = 2048.0f - 224.0f;
        const float inside[6] = {0, 0, 1000, 50, 50, 1000};
        const float beside[6] = {5000, 0, 1000, 6000, 0, 1000};    // x = 320 + 2500..3000: right of the picture
        const float behind[6] = {5000, 0, 1000, 5000, 0, -100};   // reaches behind the camera: not decided
        const float above[6] = {0, -3000, 1000, 10, -2000, 1000};  // y = 224 - 1500..-1000: above
        CHECK(!RangeCensus::outsidePicture(inside, 2, 3, kCamera, ofx, ofy, scissor));
        CHECK(RangeCensus::outsidePicture(beside, 2, 3, kCamera, ofx, ofy, scissor));
        CHECK(!RangeCensus::outsidePicture(behind, 2, 3, kCamera, ofx, ofy, scissor));
        CHECK(RangeCensus::outsidePicture(above, 2, 3, kCamera, ofx, ofy, scissor));
        CHECK(!RangeCensus::outsidePicture(inside, 0, 3, kCamera, ofx, ofy, scissor));
    }
    // pieces A (key 11) at (0, 1000), B (key 22) at (0, -1000), C (key 33) at (20000, 0): the camera at the origin turns
    {
        RangeCensus census;
        std::string line;
        const Clock::time_point t0 = Clock::now();
        float w2v[3][4], m[3][4];
        // frame 1, looking along +z: A drawn; frame 2, turned a little: A again (other model-to-view, same place)
        for (int frame = 0; frame < 2; ++frame)
        {
            worldToView(frame * 0.1f, 0.0f, 0.0f, w2v);
            modelToView(w2v, 0.0f, 1000.0f + frame * 10.0f, m);   // frame 2: found 10 units off (camera wobble)
            census.note(true, 11, m, 100, false, kCamera);
            census.note(false, 0, m, 500, false, kCamera);   // a character: not placed
            CHECK(!census.endFrame(w2v, t0, line));
        }
        CHECK(census.totals().pieceNew == 1 && census.totals().pieceContinuing == 1);
        CHECK(census.totals().staticBatches == 2 && census.totals().otherBatches == 2 && census.totals().staticTriangles == 200);
        CHECK(census.remembered() == 1);
        // frame 3, turned round: B drawn, A behind (remembered, offscreen within 9000)
        worldToView(3.14159265f, 0.0f, 0.0f, w2v);
        modelToView(w2v, 0.0f, -1000.0f, m);
        census.note(true, 22, m, 50, false, kCamera);
        census.endFrame(w2v, t0, line);
        {
            const RangeCensus::RangeCount near = census.inRange(9000.0f);
            CHECK(near.pieces == 2 && near.triangles == 150 && near.offscreen == 1 && near.offscreenTriangles == 100);
        }
        // frame 4, an unknown camera: nothing placed; frame 5, A again: back within 2 s
        census.note(true, 11, m, 100, false, kCamera);
        census.endFrame(nullptr, t0, line);
        CHECK(census.totals().framesNoWorld == 1);
        worldToView(0.0f, 0.0f, 0.0f, w2v);
        modelToView(w2v, 0.0f, 1000.0f, m);
        census.note(true, 11, m, 100, false, kCamera);
        census.endFrame(w2v, t0, line);
        CHECK(census.totals().pieceBack2s == 1 && census.remembered() == 2);
        // the same model at another place is another piece; C (wholly outside the picture) lies 20000 away
        modelToView(w2v, 500.0f, 1000.0f, m);
        census.note(true, 11, m, 100, false, kCamera);
        modelToView(w2v, 20000.0f, 0.0f, m);
        census.note(true, 33, m, 70, true, kCamera);
        CHECK(census.endFrame(w2v, t0 + std::chrono::milliseconds(1100), line));   // a second passed: the report
        CHECK(census.remembered() == 4);
        CHECK(census.inRange(9000.0f).pieces == 3 && census.inRange(30000.0f).pieces == 4);
        CHECK(line.find("[native:range] frames=6 noWorld=1") == 0);
        CHECK(line.find("outside static/other=1/0") != std::string::npos);
        CHECK(line.find("new/continuing/back2s/backLater=4/1/1/0") != std::string::npos);
        CHECK(line.find("newKnownModel=1 ") != std::string::npos);   // A's model at another place
        CHECK(line.find("worstMatch=10.0") != std::string::npos);   // the wobble still matched
        CHECK(census.totals().frames == 0);   // the window starts again
        std::printf("%s\n", line.c_str());
    }
    // issue 123 step 1: the motion between two camera views
    {
        auto view = [](float yaw, float pitch, float x, float y, float z, float scale, float out[3][4]) {
            const float cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
            const float r[3][3] = {{cy, 0, -sy}, {sy * sp, cp, cy * sp}, {sy * cp, -sp, cy * cp}};
            for (int i = 0; i < 3; ++i)
            {
                for (int j = 0; j < 3; ++j) out[i][j] = scale * r[i][j];
                out[i][3] = -scale * (r[i][0] * x + r[i][1] * y + r[i][2] * z);
            }
        };
        float before[3][4], now[3][4], motion[3][4];
        view(0.3f, 0.2f, 1000.0f, -50.0f, 3000.0f, 1.0f, before);
        view(0.34f, 0.21f, 1040.0f, -50.0f, 2980.0f, 1.0f, now);
        CHECK(ps2x::gs::viewMotion(before, now, motion));
        const float world[3] = {1500.0f, 20.0f, 5000.0f};   // a point: before's view, moved, equals now's view
        for (int r = 0; r < 3; ++r)
        {
            float pb[3], pn = now[r][3];
            for (int k = 0; k < 3; ++k) pb[k] = before[k][0] * world[0] + before[k][1] * world[1] + before[k][2] * world[2] + before[k][3];
            for (int k = 0; k < 3; ++k) pn += now[r][k] * world[k];
            const float moved = motion[r][0] * pb[0] + motion[r][1] * pb[1] + motion[r][2] * pb[2] + motion[r][3];
            CHECK(std::fabs(moved - pn) < 0.05f);
        }
        CHECK(ps2x::gs::sameMotion(motion, motion));
        float other[3][4];
        std::memcpy(other, motion, sizeof(other));
        other[0][3] += 1.0f;
        CHECK(ps2x::gs::sameMotion(motion, other));    // within 2 units
        other[0][3] += 5.0f;
        CHECK(!ps2x::gs::sameMotion(motion, other));
        std::memcpy(other, motion, sizeof(other));
        other[0][2] += 0.01f;
        CHECK(!ps2x::gs::sameMotion(motion, other));   // a turn of 0.01
        float flat[3][4] = {};
        CHECK(!ps2x::gs::viewMotion(flat, now, motion));
    }
    // issue 123 steps 2-3: the world cache
    {
        using ps2x::gs::WorldCache;
        auto rot = [](float yaw, float x, float y, float z, float out[3][4]) {   // a turn about y and a move
            const float c = std::cos(yaw), s = std::sin(yaw);
            const float r[3][3] = {{c, 0, s}, {0, 1, 0}, {-s, 0, c}};
            for (int i = 0; i < 3; ++i)
            {
                for (int j = 0; j < 3; ++j) out[i][j] = r[i][j];
                out[i][3] = i == 0 ? x : i == 1 ? y : z;
            }
        };
        // a model: two triangles, model space around the origin
        const float model[6][3] = {{-10, 0, -10}, {10, 0, -10}, {10, 50, 0}, {-10, 0, -10}, {10, 50, 0}, {-10, 50, 0}};
        const float texels[12] = {};
        auto draw = [&](WorldCache &w, uint64_t key, uint64_t frame, const float m2v[3][4], float wobble) {
            float view[6][4];
            for (int v = 0; v < 6; ++v)
            {
                for (int r = 0; r < 3; ++r)
                    view[v][r] = m2v[r][0] * model[v][0] + m2v[r][1] * model[v][1] + m2v[r][2] * model[v][2] + m2v[r][3];
                view[v][0] += v == 2 ? wobble : 0.0f;
                view[v][3] = 0;
            }
            return w.noteDraw(key, false, frame, m2v, &view[0][0], 6, 4, texels, nullptr);
        };
        WorldCache w;
        float camera1[3][4], camera2[3][4], placeWorld[3][4], m2v1[3][4], m2v2[3][4];
        rot(0.0f, 0.0f, 0.0f, 0.0f, camera1);              // world = view
        rot(3.14159265f, 0.0f, 0.0f, 0.0f, camera2);      // turned round
        rot(0.5f, 100.0f, 0.0f, 2000.0f, placeWorld);     // the piece 2000 ahead of camera 1
        ps2x::gs::affineMultiply(camera1, placeWorld, m2v1);
        ps2x::gs::affineMultiply(camera2, placeWorld, m2v2);
        CHECK(draw(w, 7, 1, m2v1, 0.0f) == -1);           // first sighting
        CHECK(draw(w, 7, 1, m2v1, 0.0f) == -1);           // same frame again: not a second sighting
        CHECK(w.models().empty());
        CHECK(draw(w, 7, 2, m2v1, 0.0f) == -1);           // second frame agrees: admitted, still drawn as before
        CHECK(w.models().size() == 1 && w.arenaVerts().size() == 24u && w.takeNewModels().size() == 1u);
        CHECK(draw(w, 7, 3, m2v1, 0.0f) == 0);            // now an instance
        // the arena holds model space
        CHECK(std::fabs(w.arenaVerts()[8] - 10.0f) < 1e-3f && std::fabs(w.arenaVerts()[9] - 50.0f) < 1e-3f);
        // an animated mesh: the second sighting differs, never admitted
        CHECK(draw(w, 8, 1, m2v1, 0.0f) == -1);
        CHECK(draw(w, 8, 2, m2v1, 5.0f) == -1);
        CHECK(draw(w, 8, 3, m2v1, 0.0f) == -1 && w.models().size() == 1u && w.totals().unstable == 1u);
        // placements: frame 3 drew it with camera 1
        WorldCache::Instance in;
        in.model = 0;
        std::memcpy(in.modelToView, m2v1, sizeof(m2v1));
        w.placeFrame({in}, camera1, 3);
        CHECK(w.placements() == 1u);
        const float picture[4] = {500.0f, 500.0f, 320.0f, 224.0f}, rect[4] = {0, 0, 639, 447};
        // frame 4, turned round: not drawn (behind), in range: an instance at its place in the new view
        std::vector<WorldCache::Instance> out;
        w.placeFrame({}, camera2, 4);
        w.unseen(camera2, picture, rect, 9000.0f, 4, out);
        CHECK(out.size() == 1u);
        if (out.size() == 1u)
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 4; ++c) CHECK(std::fabs(out[0].modelToView[r][c] - m2v2[r][c]) < 1e-2f);
        out.clear();
        w.unseen(camera2, picture, rect, 1000.0f, 5, out);   // out of range: kept, not used
        CHECK(out.empty() && w.placements() == 1u);
        // back to camera 1: in the picture but not drawn twice: gone (moved or destroyed)
        out.clear();
        w.unseen(camera1, picture, rect, 9000.0f, 6, out);
        CHECK(out.empty() && w.placements() == 1u);
        w.unseen(camera1, picture, rect, 9000.0f, 6, out);   // again in the same frame (rays, then casters): one miss
        CHECK(out.empty() && w.placements() == 1u);
        w.unseen(camera1, picture, rect, 9000.0f, 7, out);
        CHECK(out.empty() && w.placements() == 0u && w.totals().droppedInPicture == 1u);
        // drawn again a little off (24 units allowed): the same placement
        w.placeFrame({in}, camera1, 8);
        WorldCache::Instance moved = in;
        moved.modelToView[0][3] += 10.0f;
        w.placeFrame({moved}, camera1, 9);
        CHECK(w.placements() == 1u && w.totals().matchedPlacements == 1u);
        w.clear();
        CHECK(w.models().empty() && w.placements() == 0u && w.arenaVerts().empty());
    }
    std::printf(g_failures == 0 ? "range_census: PASS\n" : "range_census: %d FAILED\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
