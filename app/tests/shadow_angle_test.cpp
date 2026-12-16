// SPDX-License-Identifier: GPL-3.0-only
// DW5XL fork, issue 110 step 2: SHADOW ANGLE. The shadow light keeps the game light's compass direction and stands at
// least the chosen angle above the ground; GAME (0) and a light already that high give the game's light unchanged.
#include "gs/gs_native_shadows.h"

#include <cmath>
#include <cstdio>
#include <random>

static int g_failures = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++g_failures; } } while (0)

namespace
{
float dot(const float a[3], const float b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
void unit(float v[3]) { const float l = std::sqrt(dot(v, v)); for (int k = 0; k < 3; ++k) v[k] /= l; }
// the part of v across up, as a unit vector (its compass direction)
void across(const float v[3], const float up[3], float out[3])
{
    const float d = dot(v, up);
    for (int k = 0; k < 3; ++k) out[k] = v[k] - d * up[k];
    unit(out);
}
constexpr float kDeg = 3.14159265f / 180.0f;
} // namespace

int main()
{
    using ps2x::gs::shadows::steepenLight;
    // the measured case (issue 110 step 0): world (0.656, -0.375, -0.656) with y down, seen from a camera
    {
        const float up[3] = {0.0f, -1.0f, 0.0f};   // a view looking along world z: up is -y there too
        const float game[3] = {0.656f, -0.375f, -0.656f};
        float out[3];
        steepenLight(game, up, 45.0f, out);
        const float lgame = std::sqrt(dot(game, game));
        std::printf("measured light 22 degrees: raised to %.2f degrees\n", std::asin(dot(out, up)) / kDeg);
        CHECK(std::fabs(dot(out, out) - 1.0f) < 1e-5f);
        CHECK(std::fabs(dot(out, up) - std::sin(45.0f * kDeg)) < 1e-5f);
        float a[3], b[3];
        across(game, up, a);
        across(out, up, b);
        CHECK(dot(a, b) > 0.99999f);
        steepenLight(game, up, 0.0f, out);   // GAME: unchanged, its length too
        CHECK(out[0] == game[0] && out[1] == game[1] && out[2] == game[2]);
        (void)lgame;
    }
    // random cameras and lights
    std::mt19937 rng(110);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    int raised = 0, kept = 0;
    for (int i = 0; i < 2000; ++i)
    {
        float up[3] = {u(rng), u(rng), u(rng)}, light[3] = {u(rng), u(rng), u(rng)};
        if (dot(up, up) < 1e-3f || dot(light, light) < 1e-3f) continue;
        unit(up);
        unit(light);
        const float minDeg = i % 2 ? 45.0f : 60.0f;
        float out[3];
        steepenLight(light, up, minDeg, out);
        const float before = std::asin(std::fmax(-1.0f, std::fmin(1.0f, dot(light, up)))) / kDeg;
        const float after = std::asin(std::fmax(-1.0f, std::fmin(1.0f, dot(out, up)))) / kDeg;
        if (before >= minDeg)
        {
            ++kept;
            CHECK(out[0] == light[0] && out[1] == light[1] && out[2] == light[2]);
            continue;
        }
        ++raised;
        CHECK(std::fabs(dot(out, out) - 1.0f) < 1e-4f);
        CHECK(std::fabs(after - minDeg) < 0.01f);
        float a[3], b[3];
        across(light, up, a);
        across(out, up, b);
        if (std::fabs(dot(light, up)) < 0.999f) CHECK(dot(a, b) > 0.9999f);
    }
    // straight under the ground: no compass direction, the light goes straight up
    {
        const float up[3] = {0.0f, 1.0f, 0.0f}, down[3] = {0.0f, -1.0f, 0.0f};
        float out[3];
        steepenLight(down, up, 45.0f, out);
        CHECK(std::fabs(out[1] - 1.0f) < 1e-5f);
    }
    std::printf("random lights: %d raised, %d kept\n", raised, kept);
    CHECK(raised > 500 && kept > 100);
    std::printf(g_failures ? "FAIL\n" : "PASS\n");
    return g_failures ? 1 : 0;
}
