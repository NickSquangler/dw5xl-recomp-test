// DW5XL fork, issue 121: CTest sky_v2 - the sky's model (native_sky_model.h, the code the GPU runs) on the CPU.
// Criterion 1 of notes/issues/121-hdri-sky/spec.md: blue overhead, brightest towards the sun, warm near a low sun, the
// sun disc darker at its edge, more cloud cover overcast than by day. "print" lists sample colours (tuning).
#include "sky_model_cpp.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>

using namespace skymodel;

namespace {
int g_fail = 0;
void check(bool ok, const char *what)
{
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_fail;
}
vec3 dirAt(float elevationDeg, float azimuthDeg)
{
    const float e = elevationDeg * 0.0174533f, a = azimuthDeg * 0.0174533f;
    return vec3(std::cos(e) * std::sin(a), std::sin(e), std::cos(e) * std::cos(a));
}
vec4 sky(vec3 d, vec3 sun, int kind, float steps) { return sky_colour(d, sun, sky_look(float(kind)), steps); }
float lum(vec4 c) { return 0.3f * c.x + 0.59f * c.y + 0.11f * c.z; }
float cover(int kind)
{
    const vec3 sun = dirAt(40.0f, 0.0f);
    int n = 0, covered = 0;
    for (float e = 12.0f; e <= 80.0f; e += 8.0f)
        for (float a = 0.0f; a < 360.0f; a += 15.0f)
        {
            ++n;
            if (sky(dirAt(e, a), sun, kind, 24.0f).w < 0.5f) ++covered;
        }
    return float(covered) / float(n);
}
} // namespace

int main(int argc, char **argv)
{
    // "pano <kind> <sun elevation> <file.ppm>": the upper half as a 768x256 panorama (sun at longitude 0, centre)
    if (argc > 4 && std::strcmp(argv[1], "pano") == 0)
    {
        const int W = 768, H = 256, kind = std::atoi(argv[2]);
        const vec3 sun = dirAt(float(std::atof(argv[3])), 0.0f);
        FILE *f = std::fopen(argv[4], "wb");
        if (!f) return 2;
        std::fprintf(f, "P6\n%d %d\n255\n", W, H);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
            {
                const vec3 d = sky_panorama_dir((float(x) + 0.5f) / float(W), 1.0f - (float(y) + 0.5f) / float(H));
                vec4 c = sky(d, sun, kind, 32.0f);
                const float disc = sky_sun_disc(dot(d, sun) * 0.99999f + 0.00001f);
                const vec3 sc = sky_sun_colour(sun.y, sky_look(float(kind)).haze);
                c.x += disc * c.w * sc.x * 4.0f; c.y += disc * c.w * sc.y * 4.0f; c.z += disc * c.w * sc.z * 4.0f;
                const unsigned char px[3] = {(unsigned char)(clamp(c.x, 0.0f, 1.0f) * 255.0f + 0.5f), (unsigned char)(clamp(c.y, 0.0f, 1.0f) * 255.0f + 0.5f),
                                             (unsigned char)(clamp(c.z, 0.0f, 1.0f) * 255.0f + 0.5f)};
                std::fwrite(px, 1, 3, f);
            }
        std::fclose(f);
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "print") == 0)
    {
        const char *names[5] = {"day", "overcast", "dusk", "dawn", "night"};
        const float sunEl[5] = {40.0f, 40.0f, 4.0f, 4.0f, 30.0f};
        for (int k = 0; k < 5; ++k)
        {
            const vec3 sun = dirAt(sunEl[k], 0.0f);
            std::printf("%s (sun %.0f deg)\n", names[k], sunEl[k]);
            const float els[5] = {1.0f, 5.0f, 20.0f, 45.0f, 89.0f};
            for (float az : {0.0f, 90.0f, 180.0f})
            {
                std::printf("  az %3.0f:", az);
                for (float el : els)
                {
                    const vec4 c = sky(dirAt(el, az), sun, k, 0.0f);
                    std::printf("  el%2.0f %.2f %.2f %.2f", el, c.x, c.y, c.z);
                }
                std::printf("\n");
            }
            std::printf("  cover %.2f\n", cover(k));
        }
        return 0;
    }
    const vec3 sun60 = dirAt(60.0f, 0.0f);
    const vec4 zenith = sky(dirAt(89.0f, 90.0f), sun60, 0, 0.0f), horizon = sky(dirAt(2.0f, 90.0f), sun60, 0, 0.0f);
    char what[256];
    std::snprintf(what, sizeof(what), "blue overhead: zenith b/r %.2f > horizon b/r %.2f", zenith.z / zenith.x, horizon.z / horizon.x);
    check(zenith.z / zenith.x > horizon.z / horizon.x, what);
    const vec4 near = sky(dirAt(55.0f, 0.0f), sun60, 0, 0.0f), away = sky(dirAt(30.0f, 180.0f), sun60, 0, 0.0f);
    std::snprintf(what, sizeof(what), "brightest towards the sun: %.3f near > %.3f away", lum(near), lum(away));
    check(lum(near) > lum(away), what);
    const vec3 sun2 = dirAt(2.0f, 0.0f);
    const vec4 low = sky(dirAt(3.0f, 10.0f), sun2, 0, 0.0f), high = sky(dirAt(3.0f, 10.0f), sun60, 0, 0.0f);
    const float warmLow = low.x / low.z, warmHigh = high.x / high.z;
    std::snprintf(what, sizeof(what), "warm near a low sun: r/b %.2f vs %.2f with a high sun (+%.0f %%, need 30)", warmLow, warmHigh,
                  (warmLow / warmHigh - 1.0f) * 100.0f);
    check(warmLow >= warmHigh * 1.3f, what);
    const float centre = sky_sun_disc(1.0f), edge = sky_sun_disc(std::cos(0.0050f)), outside = sky_sun_disc(std::cos(0.0060f));
    std::snprintf(what, sizeof(what), "sun disc: centre %.2f > edge %.2f > 0, outside %.2f", centre, edge, outside);
    check(centre > edge && edge > 0.0f && outside == 0.0f, what);
    const float day = cover(0), overcast = cover(1);
    std::snprintf(what, sizeof(what), "cloud cover: day %.2f in 0.10..0.60, overcast %.2f > 0.60 and > day", day, overcast);
    check(day >= 0.10f && day <= 0.60f && overcast > 0.60f && overcast > day, what);
    std::printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
