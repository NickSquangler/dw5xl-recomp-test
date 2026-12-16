// Issue 115: the right-stick / mouse camera turn (dw5xl_camera_orbit.cpp) without the game: the dead zone, the turn
// speed per second (not per frame), the eye kept at its distance and the target, the pitch limits (the offset never
// builds up past them), the game's angles for the new eye, the stored offset and its reset, invert Y and OFF.
#include "dw5xl_camera_orbit.h"
#include "ps2_runtime.h"

#include <cmath>
#include <cstdio>

extern const uint32_t g_ps2RecompiledFunctionTableBase = 0x113000;
extern const uint32_t g_ps2RecompiledFunctionTableEnd = 0x113004;
extern const uint32_t g_ps2RecompiledFunctionTableSlotCount = 1;
PS2Runtime::RecompiledFunction g_ps2RecompiledFunctionTable[1] = {};

namespace {
constexpr float kPi = 3.14159265358979323846f;
int g_failures = 0;

void check(bool ok, const char *what)
{
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_failures;
}

bool near(float a, float b, float tolerance) { return std::fabs(a - b) <= tolerance; }

float length(const float v[3]) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

float elevation(const float eye[3], const float target[3])
{
    const float dx = eye[0] - target[0], dy = eye[1] - target[1], dz = eye[2] - target[2];
    return std::atan2(dy, std::sqrt(dx * dx + dz * dz));
}

float heading(const float eye[3], const float target[3]) { return std::atan2(eye[0] - target[0], eye[2] - target[2]); }
} // namespace

int main()
{
    using namespace dw5xl::camera;

    // dead zone 0.2, then rescaled to reach 1 at full
    check(deadZone(0.19f) == 0.0f && deadZone(-0.2f) == 0.0f, "dead zone: 0.2 and less is still");
    check(near(deadZone(1.0f), 1.0f, 1e-6f) && near(deadZone(-1.0f), -1.0f, 1e-6f), "dead zone: full is full");
    check(near(deadZone(0.6f), 0.5f, 1e-6f), "dead zone: halfway past it is half speed");

    // speed per second: the same turn for 60 frames of 1/60 s and 30 of 1/30 s; 120 degrees in one second
    Settings settings;
    float total60 = 0.0f, total30 = 0.0f, yaw, pitch;
    for (int i = 0; i < 60; ++i) { turn(settings, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f / 60.0f, yaw, pitch); total60 += yaw; }
    for (int i = 0; i < 30; ++i) { turn(settings, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f / 30.0f, yaw, pitch); total30 += yaw; }
    check(near(total60, 120.0f * kPi / 180.0f, 0.06f * 2.0f * kPi / 3.0f) && near(total60, total30, 1e-4f),
          "speed: 120 degrees a second at 60 and 30 frames a second (within 5 %)");
    turn(settings, 1.0f, 0.0f, 0.0f, 0.0f, 2.0f, yaw, pitch);
    check(yaw <= 0.1f * 2.0f * kPi / 3.0f + 1e-6f, "speed: a stalled frame turns at most 0.1 s worth");

    // Y: stick up (negative) tilts the view up (positive pitch); invert flips it; mouse adds as given
    turn(settings, 0.0f, -1.0f, 0.0f, 0.0f, 1.0f / 60.0f, yaw, pitch);
    check(pitch > 0.0f && yaw == 0.0f, "Y: stick up tilts the view up");
    Settings inverted = settings;
    inverted.invertY = true;
    float pitchInverted;
    turn(inverted, 0.0f, -1.0f, 0.0f, 0.0f, 1.0f / 60.0f, yaw, pitchInverted);
    check(near(pitchInverted, -pitch, 1e-7f), "Y: INVERT Y flips it");
    turn(settings, 0.0f, 0.0f, 0.02f, -0.01f, 1.0f / 60.0f, yaw, pitch);
    check(near(yaw, 0.02f, 1e-7f) && near(pitch, -0.01f, 1e-7f), "mouse: its turn is added as it comes");
    Settings off = settings;
    off.enabled = false;
    turn(off, 1.0f, 1.0f, 0.5f, 0.5f, 1.0f / 60.0f, yaw, pitch);
    check(yaw == 0.0f && pitch == 0.0f, "OFF: no turn");

    // orbit: distance and target kept, heading turned by yaw, the game's angles for the new eye
    const float target[3] = {100.0f, 50.0f, -200.0f};
    float eye[3] = {100.0f, 350.0f, -900.0f};   // behind and above
    const float before = elevation(eye, target), headingBefore = heading(eye, target);
    float offset[3] = {eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]};
    const float distance = length(offset);
    float angles[2], p = 0.0f;
    check(!orbit(eye, target, 0.0f, p, angles), "orbit: no turn writes nothing");
    p = 0.0f;
    check(orbit(eye, target, kPi / 2.0f, p, angles), "orbit: a quarter turn");
    float after[3] = {eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]};
    check(near(length(after), distance, 0.01f), "orbit: distance to the target kept");
    check(near(elevation(eye, target), before, 1e-4f), "orbit: height angle kept without pitch");
    check(near(std::remainder(heading(eye, target) - headingBefore - kPi / 2.0f, 2.0f * kPi), 0.0f, 1e-4f),
          "orbit: heading turned by 90 degrees");
    const float dx = target[0] - eye[0], dy = target[1] - eye[1], dz = target[2] - eye[2];
    check(near(angles[0], -std::atan2(dy, std::sqrt(dx * dx + dz * dz)), 1e-5f) && near(angles[1], std::atan2(dx, dz), 1e-5f),
          "orbit: the game's pitch and yaw (as its look-at function) for the new eye");

    // pitch limits: 5..80 degrees above; the offset is cut to what was applied
    float eye2[3] = {100.0f, 350.0f, -900.0f};
    p = 2.0f;   // far down
    orbit(eye2, target, 0.0f, p, angles);
    check(near(elevation(eye2, target), 5.0f * kPi / 180.0f, 1e-4f), "pitch: never below 5 degrees above the target");
    check(near(p, before - 5.0f * kPi / 180.0f, 1e-4f), "pitch: the offset is cut to the limit");
    float eye3[3] = {100.0f, 350.0f, -900.0f};
    p = -2.0f;   // over the top
    orbit(eye3, target, 0.0f, p, angles);
    check(near(elevation(eye3, target), 80.0f * kPi / 180.0f, 1e-4f), "pitch: never above 80 degrees");

    // the stored offset: builds up, wraps, clears
    Offset stored;
    for (int i = 0; i < 400; ++i) stored.step(0.02f, 0.0f);
    check(std::fabs(stored.yaw) <= kPi && near(std::remainder(stored.yaw - 8.0f, 2.0f * kPi), 0.0f, 1e-3f),
          "offset: builds up and wraps the yaw");
    stored.clear();
    check(stored.yaw == 0.0f && stored.pitch == 0.0f, "offset: L1 clears it");

    // Issue 124: the free camera keeps its own direction; the game's swing does not turn it
    {
        Free f;
        const float elev0 = 0.3f;
        f.update(false, 1.0f, elev0, 0.0f, 0.0f, false, 0.02f);
        check(f.active && f.az == 1.0f && f.elev == elev0, "free: starts at the game's direction (no jump)");
        // the game swings 90 degrees behind a running character over 3 s; no input
        for (int i = 0; i < 150; ++i) f.update(false, 1.0f + 0.5f * kPi * float(i + 1) / 150.0f, elev0, 0.0f, 0.0f, false, 0.02f);
        check(near(f.az, 1.0f, 1e-5f), "free: the game's swing does not turn it (pass: < 2 degrees)");
        const float gameAz = 1.0f + 0.5f * kPi;
        check(near(std::remainder(gameAz + f.yawOffset(gameAz) - f.az, 2.0f * kPi), 0.0f, 1e-5f),
              "free: game direction + offset = its own direction");
        // full right stick for 1 s at 120 degrees/s, at 50 frames a second
        Settings s;
        const float start = f.az;
        for (int i = 0; i < 50; ++i) {
            float y, p;
            turn(s, 1.0f, 0.0f, 0.0f, 0.0f, 0.02f, y, p);
            f.update(false, gameAz, elev0, y, p, false, 0.02f);
        }
        const float turned = std::fabs(std::remainder(f.az - start, 2.0f * kPi)) * 180.0f / kPi;
        check(near(turned, 120.0f, 6.0f), "free: full stick 1 s turns 120 degrees +- 5 %");
        // pitch kept within 5..80 degrees
        for (int i = 0; i < 200; ++i) f.update(false, gameAz, elev0, 0.0f, 0.05f, false, 0.02f);
        check(near(f.elev, 5.0f * kPi / 180.0f, 1e-4f), "free: never below 5 degrees");
        check(near(f.pitchOffset(elev0), elev0 - f.elev, 1e-6f), "free: pitch offset = game elevation - its own");
        // L1 eases to the game's direction within the ease time
        f.update(false, gameAz, elev0, 0.0f, 0.0f, true, 0.02f);
        for (int i = 0; i < 13; ++i) f.update(false, gameAz, elev0, 0.0f, 0.0f, false, 0.02f);
        check(near(std::remainder(f.az - gameAz, 2.0f * kPi), 0.0f, 1e-4f) && near(f.elev, elev0, 1e-4f),
              "free: L1 brings it behind (the game's direction) within 0.25 s");
        // the game drives the camera (cut scene): it follows the game, and goes on from there
        f.update(true, 2.5f, 0.6f, 0.3f, 0.0f, false, 0.02f);
        check(!f.active && f.az == 2.5f && f.elev == 0.6f, "free: follows a camera the game drives");
        f.update(false, 2.6f, 0.6f, 0.0f, 0.0f, false, 0.02f);
        check(f.active && f.az == 2.6f, "free: resumes from the game's direction");
    }

    std::printf(g_failures ? "camera_orbit: FAIL (%d)\n" : "camera_orbit: PASS\n", g_failures);
    return g_failures ? 1 : 0;
}
