// DW5XL fork, issue 121: CTest sky_v2 - the sky's model (native_sky_model.h, the code the GPU runs) on the CPU.
// Criterion 1 of notes/issues/121-hdri-sky/spec.md: blue overhead, brightest towards the sun, warm near a low sun, the
// sun disc darker at its edge, more cloud cover overcast than by day. "print" lists sample colours (tuning).
#include "sky_model_cpp.h"
#include "../../external/PS2Recomp/ps2xRuntime/src/lib/gs/gs_sky_lock.h"   // issue 144
#include "../setup/skyprep/sky_prep.h"
#include <string>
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

// issue 144: "view <look> <sun elevation> <camera azimuth from the sun> <photo.dw5xlsky|-> <out.ppm> [time] [pitch]":
// what the battle camera sees (64 degrees across, 16:9), the same steps as the GPU: the bent panorama (photo unbent,
// middle and low clouds), then the sky pass (cirrus, stars, sun or moon) and the haze at the horizon. Tuning only.
int view(int argc, char **argv)
{
    const int W = 640, H = 360, kind = std::atoi(argv[2]);
    const float sunEl = float(std::atof(argv[3])), camAz = float(std::atof(argv[4]));
    const float time = argc > 7 ? float(std::atof(argv[7])) : 0.0f, pitch = argc > 8 ? float(std::atof(argv[8])) : 4.0f;
    skyprep::Panorama photo;
    skyprep::Sun psun;
    uint32_t flags = 0;
    std::string err;
    const bool has = std::strcmp(argv[5], "-") != 0 && skyprep::readSky(argv[5], photo, psun, flags, err);
    if (std::strcmp(argv[5], "-") != 0 && !has) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    const SkyLook look = sky_look(float(kind));
    float photoScale = 0.0f;
    if (has)
    {
        const float target = kind == 4 ? 0.12f : (kind == 1 ? 0.6f : (kind == 0 ? 0.72f : 0.55f));
        double sum = 0.0; long n = 0;
        for (int y = 0; y < photo.h; ++y)
        {
            const float el = photo.topDeg - (float(y) + 0.5f) * (photo.topDeg - photo.bottomDeg) / float(photo.h);
            if (el < 0.0f || el > 20.0f) continue;
            for (int x = 0; x < photo.w; x += 4) { sum += skyprep::luminance(photo.at(x, y)); ++n; }
        }
        const float ref = float(sum / double(std::max(n, 1L)));
        std::fprintf(stderr, "photo: horizon %.4g, 0..20 deg mean %.4g\n", skyprep::horizonLuminance(photo), ref);
        photoScale = -std::log(1.0f - target) / std::max(ref, 1e-6f);
    }
    const vec3 sun = dirAt(sunEl, 0.0f);
    const float rot = has ? (psun.azimuthDeg * 0.0174533f - 0.0f) : 0.0f;   // the photo's sun turned to the game's (azimuth 0)
    const vec3 haze = kind == 4 ? vec3(0.06f, 0.07f, 0.1f) : vec3(0.72f, 0.76f, 0.8f);
    FILE *f = std::fopen(argv[6], "wb");
    if (!f) return 2;
    std::fprintf(f, "P6\n%d %d\n255\n", W, H);
    const float fx = std::tan(32.0f * 0.0174533f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            const float sx = ((float(x) + 0.5f) / W * 2.0f - 1.0f) * fx, sy = (1.0f - (float(y) + 0.5f) / H * 2.0f) * fx * H / W;
            // camera: yaw camAz, pitch up
            const float p = pitch * 0.0174533f, a = camAz * 0.0174533f;
            vec3 fwd = dirAt(pitch, camAz), right(std::cos(a), 0.0f, -std::sin(a));
            vec3 up(-std::sin(p) * std::sin(a), std::cos(p), -std::sin(p) * std::cos(a));
            vec3 seen = normalize(fwd + right * sx + up * sy);
            vec3 col;
            if (seen.y <= 0.0f) col = haze;
            else
            {
                const vec3 bent = sky_bend(seen);
                vec3 rad(0.0f);
                if (has)
                {
                    const vec3 un = sky_unbend(bent);
                    const float u = sky_photo_u(un, rot) * photo.w - 0.5f;
                    const float v = sky_photo_v(un, photo.topDeg, photo.bottomDeg, float(photo.h)) * photo.h - 0.5f;
                    const int x0 = int(std::floor(u)), y0 = std::max(0, std::min(photo.h - 2, int(std::floor(v))));
                    const float fu = u - std::floor(u), fv = std::max(0.0f, std::min(1.0f, v - float(y0)));
                    float c[3] = {};
                    for (int k = 0; k < 4; ++k)
                    {
                        const int xx = ((x0 + (k & 1)) % photo.w + photo.w) % photo.w, yy = y0 + (k >> 1);
                        const float wgt = ((k & 1) ? fu : 1.0f - fu) * ((k >> 1) ? fv : 1.0f - fv);
                        for (int ch = 0; ch < 3; ++ch) c[ch] += photo.at(xx, yy)[ch] * wgt;
                    }
                    rad = sky_photo_radiance(vec3(c[0], c[1], c[2]), photoScale, look);
                }
                const vec4 pano = sky_compose(bent, sun, look, 48.0f, rad, has ? 1.0f : 0.0f);
                col = sky_pass(pano, seen, sun, look, time, (has && (flags & 2u)) ? 1.0f : 0.0f);
                col = mix(col, haze, 1.0f - smoothstep(0.0f, 0.06f, seen.y));
            }
            const unsigned char px[3] = {(unsigned char)(clamp(col.x, 0.0f, 1.0f) * 255.0f + 0.5f), (unsigned char)(clamp(col.y, 0.0f, 1.0f) * 255.0f + 0.5f),
                                         (unsigned char)(clamp(col.z, 0.0f, 1.0f) * 255.0f + 0.5f)};
            std::fwrite(px, 1, 3, f);
        }
    std::fclose(f);
    return 0;
}
} // namespace

int main(int argc, char **argv)
{
    if (argc > 6 && std::strcmp(argv[1], "view") == 0) return view(argc, argv);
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
    // Issue 144 criterion 1 without the game: one sky per battle
    {
        using ps2x::native::SkyLock;
        const float dayMood[10] = {0.8f, 0.8f, 0.7f, 0.3f, 0.3f, 0.3f, 0.5f, 0.6f, 0.7f, 1.0f};
        float musou[10]; std::memcpy(musou, dayMood, sizeof(musou)); musou[0] = musou[1] = musou[2] = 1.0f;
        SkyLock lock;
        int starts = lock.update(1000, 1, 3, dayMood) ? 1 : 0;
        for (uint64_t f = 1001; f <= 1070; ++f) starts += lock.update(f, 1, 3, dayMood) ? 1 : 0;
        const bool frozen = lock.frozen;
        for (uint64_t f = 1071; f <= 1400; ++f) starts += lock.update(f, 1, 3, musou) ? 1 : 0;   // Musou light 5 s
        starts += lock.update(1700, 1, 3, musou) ? 1 : 0;                                         // after a 5 s pause
        std::snprintf(what, sizeof(what), "sky lock: one battle (%d starts), frozen after 1 s (%d), Musou light and a pause "
                      "ignored (light %.2f, ignored %llu)", starts, int(frozen), lock.mood[0], (unsigned long long)lock.ignored);
        check(starts == 1 && frozen && lock.mood[0] == dayMood[0] && lock.ignored > 300, what);
        const bool pauseMap = lock.update(1705, 7, 3, dayMood);   // the pause menu's set-up: same stage, same light
        std::snprintf(what, sizeof(what), "sky lock: a set-up with the same stage and light keeps the battle (%d, kept %llu)",
                      int(pauseMap), (unsigned long long)lock.kept);
        check(!pauseMap && lock.kept == 1 && lock.battles == 1, what);
        const bool setUp = lock.update(1710, 8, 3, musou);
        const bool stageChange = lock.update(1720, 8, 4, dayMood);
        SkyLock replay;   // no battle counter: issue 117's gap rule
        const bool r0 = replay.update(10, 0, -1, dayMood), r1 = replay.update(100, 0, -1, dayMood), r2 = replay.update(300, 0, -1, dayMood);
        std::snprintf(what, sizeof(what), "sky lock: new battle at a set-up (%d) and a stage change (%d); without a counter "
                      "at the first sky and after a 2 s gap (%d %d %d)", int(setUp), int(stageChange), int(r0), int(r1), int(r2));
        check(setUp && stageChange && r0 && !r1 && r2, what);
        float noFog[10]; std::memcpy(noFog, dayMood, sizeof(noFog)); noFog[6] = noFog[7] = noFog[8] = 0.0f; noFog[9] = 0.0f;
        SkyLock late;
        for (uint64_t f = 0; f <= 70; ++f) late.update(f, 1, 3, noFog);
        late.update(71, 1, 3, dayMood);
        std::snprintf(what, sizeof(what), "sky lock: a fog colour known after the freeze is taken once (%.2f, %llu)",
                      late.mood[6], (unsigned long long)late.lateFog);
        check(late.mood[6] == dayMood[6] && late.mood[9] == 1.0f && late.lateFog == 1, what);
    }
    std::printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
