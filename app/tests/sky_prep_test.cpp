// DW5XL fork, issue 144 step 2: CTest sky_prep - dw5xl_skyprep's core (app/setup/skyprep/sky_prep.h) on a synthetic
// sky: a blue gradient, a sun disc with a glow at azimuth 135 / elevation 22, single-pixel stars. No game data, no FFmpeg.
#include "../setup/skyprep/sky_prep.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace skyprep;

namespace {
int g_fail = 0;
void check(bool ok, const char *what)
{
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_fail;
}
constexpr float kSunAz = 135.0f, kSunEl = 22.0f;

Panorama synthetic(int w)
{
    Panorama p;
    p.w = w; p.h = w / 2;
    p.rgb.assign(size_t(p.w) * size_t(p.h) * 3u, 0.0f);
    const Dir sun = fromAngles(kSunAz, kSunEl);
    unsigned seed = 12345u;
    for (int y = 0; y < p.h; ++y)
        for (int x = 0; x < p.w; ++x)
        {
            const Dir d = direction(p, float(x), float(y));
            const float el = std::asin(d.y);
            const float a = angleDeg(d, sun);
            float base = 0.6f + 0.6f * (1.0f - std::fabs(el) / 1.5708f);   // brighter at the horizon
            float glow = 3.0f * std::exp(-a / 1.5f);
            float disc = a < 0.4f ? 20000.0f : 0.0f;
            float *c = p.at(x, y);
            c[0] = 0.5f * base + glow + disc; c[1] = 0.7f * base + glow + disc; c[2] = 1.0f * base + 0.8f * glow + disc;
            seed = seed * 1664525u + 1013904223u;
            // stars only further than 25 degrees from the sun: criterion 3 as written counts any pixel within 10 degrees,
            // so a star next to a moon fails it (work.md, 2026-12-18; a question for the owner)
            if (el > 0.5f && a > 25.0f && (seed >> 24) == 7u) { c[0] += 40.0f; c[1] += 40.0f; c[2] += 40.0f; }
        }
    return p;
}
} // namespace

int main()
{
    char what[256];
    Panorama photo = synthetic(2048);
    Sun sun = findSun(photo);
    const float off = angleDeg(fromAngles(sun.azimuthDeg, sun.elevationDeg), fromAngles(kSunAz, kSunEl));
    std::snprintf(what, sizeof(what), "sun found at %.2f/%.2f, %.2f deg from the true one (<= 0.5); fill radius %.2f",
                  sun.azimuthDeg, sun.elevationDeg, off, sun.fillRadiusDeg);
    check(sun.found && off <= 0.5f && sun.fillRadiusDeg >= 2.0f && sun.fillRadiusDeg <= 15.0f, what);

    const RemovalCheck before = checkRemoved(photo, sun);
    const Panorama original = photo;
    removeSun(photo, sun);
    const RemovalCheck after = checkRemoved(photo, sun);
    std::snprintf(what, sizeof(what), "criterion 3: before %s (%.3g vs p99 %.3g), after %s (%.3g vs p99 %.3g)",
                  before.pass ? "pass" : "fail", before.maxNear, before.ringP99, after.pass ? "PASS" : "FAIL", after.maxNear,
                  after.ringP99);
    check(!before.pass && after.pass, what);

    int changedFar = 0;
    const Dir s = fromAngles(sun.azimuthDeg, sun.elevationDeg);
    for (int y = 0; y < photo.h; ++y)
        for (int x = 0; x < photo.w; ++x)
            if (angleDeg(direction(photo, float(x), float(y)), s) > 90.5f)   // removeSun's furthest reach
                for (int k = 0; k < 3; ++k)
                    if (photo.at(x, y)[k] != original.at(x, y)[k]) { ++changedFar; break; }
    std::snprintf(what, sizeof(what), "pixels beyond 90 deg unchanged (%d changed); core %.2f deg, glow end %.2f deg", changedFar,
                  sun.fillRadiusDeg, sun.glowRadiusDeg);
    check(changedFar == 0 && sun.fillRadiusDeg >= 1.0f && sun.fillRadiusDeg <= 10.0f, what);

    float worst = 0.0f;
    for (float v = 0.001f; v < 30000.0f; v *= 1.37f)
    {
        const float in[3] = {v, v * 0.5f, v * 0.9f};
        float back[3];
        unpackRgb9e5(packRgb9e5(in), back);
        worst = std::max(worst, std::fabs(back[0] - in[0]) / in[0]);   // the largest channel sets the exponent
    }
    std::snprintf(what, sizeof(what), "RGB9E5 round trip: largest channel within 0.2 %% (%.3f %%)", worst * 100.0f);
    check(worst <= 0.002f, what);

    const Panorama cut = resample(photo, 1024, 90.0f, -15.0f, false);
    const float hIn = horizonLuminance(photo), hOut = horizonLuminance(cut);
    std::snprintf(what, sizeof(what), "cut to 90..-15: %d x %d (height %d), horizon luminance %.4f -> %.4f (within 2 %%)",
                  cut.w, cut.h, int(std::lround(1024.0f * 105.0f / 360.0f)), hIn, hOut);
    check(cut.w == 1024 && cut.h == int(std::lround(1024.0f * 105.0f / 360.0f)) && std::fabs(hOut - hIn) <= 0.02f * hIn, what);

    const std::string file = "sky_prep_test.dw5xlsky";
    std::string error;
    Panorama read;
    Sun readSun;
    uint32_t flags = 0;
    const bool written = writeSky(file, cut, sun, false, error);
    const bool loaded = written && readSky(file, read, readSun, flags, error);
    float maxErr = 0.0f;
    if (loaded && read.w == cut.w && read.h == cut.h)
        for (size_t i = 0; i < cut.rgb.size(); ++i)
            maxErr = std::max(maxErr, std::fabs(read.rgb[i] - cut.rgb[i]) / std::max(cut.rgb[i], 0.05f));
    std::remove(file.c_str());
    std::snprintf(what, sizeof(what), "file round trip: %s, size %d x %d, sun %.2f/%.2f, worst texel %.2f %% %s",
                  loaded ? "read" : error.c_str(), read.w, read.h, readSun.azimuthDeg, readSun.elevationDeg, maxErr * 100.0f,
                  "(<= 1 %)");
    check(loaded && read.w == cut.w && read.h == cut.h && readSun.azimuthDeg == sun.azimuthDeg &&
              read.topDeg == 90.0f && read.bottomDeg == -15.0f && flags == 0u && maxErr <= 0.01f, what);

    const Panorama mirrored = resample(original, 1024, 90.0f, -15.0f, true);
    const Sun ms = findSun(mirrored);
    std::snprintf(what, sizeof(what), "mirrored: sun at azimuth %.2f, expected %.2f (within 1 deg)", ms.azimuthDeg, 360.0f - kSunAz);
    check(std::fabs(ms.azimuthDeg - (360.0f - kSunAz)) <= 1.0f, what);

    std::printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
