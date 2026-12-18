// DW5XL fork, issue 144 step 2: dw5xl_skyprep - turns a photo sky (equirectangular EXR) into a .dw5xlsky for SKY NEW.
//   dw5xl_skyprep <in.exr> <out.dw5xlsky> [--width 4096] [--bottom -15] [--mirror] [--keep-sun] [--sun az,el]
//                 [--preview out.bmp]
// The EXR is decoded with tinyexr; the sun or moon is found and painted out
// (sky_prep.h), the removal checked (issue 144 criterion 3), the sky cut to the rows from 90 degrees down to --bottom.
// The photos are the owner's (not game data); the output stays local (textures/sky/).
#include "sky_prep.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#define TINYEXR_USE_MINIZ 1
#define TINYEXR_IMPLEMENTATION
#include "tinyexr.h"   // external/tinyexr (v1.0.9, BSD-3; miniz MIT): FFmpeg's EXR decoder fails on PIZ with float channels

namespace
{
bool loadExr(const std::string &path, skyprep::Panorama &p, std::string &error)
{
    float *rgba = nullptr;
    int w = 0, h = 0;
    const char *err = nullptr;
    if (LoadEXR(&rgba, &w, &h, path.c_str(), &err) != TINYEXR_SUCCESS)
    {
        error = "cannot read " + path + ": " + (err ? err : "unknown error");
        if (err) FreeEXRErrorMessage(err);
        return false;
    }
    p.w = w; p.h = h; p.topDeg = 90.0f; p.bottomDeg = -90.0f;
    p.rgb.assign(size_t(w) * size_t(h) * 3u, 0.0f);
    size_t lit = 0, bad = 0;
    for (size_t i = 0; i < size_t(w) * size_t(h); ++i)
        for (int k = 0; k < 3; ++k)
        {
            float v = rgba[i * 4u + size_t(k)];
            if (!std::isfinite(v) || v < 0.0f) { ++bad; v = 0.0f; }
            if (v > 0.0f) ++lit;
            p.rgb[i * 3u + size_t(k)] = v;
        }
    std::free(rgba);
    // a photo sky has light almost everywhere: refuse a decode that left it mostly black
    if (lit < size_t(w) * size_t(h))   // fewer lit channels than a third of all
    {
        error = path + ": the decoded picture is mostly black (" + std::to_string(lit) + " lit channels of " +
                std::to_string(size_t(w) * size_t(h) * 3u) + "): not written";
        return false;
    }
    if (bad) std::printf("[skyprep] %zu negative or invalid channel values set to 0\n", bad);
    return true;
}

int usage()
{
    std::fprintf(stderr, "usage: dw5xl_skyprep <in.exr> <out.dw5xlsky> [--width 4096] [--bottom -15] [--mirror] [--keep-sun] "
                         "[--sun az,el] [--preview out.bmp]\n");
    return 2;
}
} // namespace

int main(int argc, char **argv)
{
    if (argc < 3) return usage();
    const std::string inPath = argv[1], outPath = argv[2];
    int width = 4096;
    float bottom = -15.0f;
    bool mirror = false, keepSun = false, sunGiven = false;
    float sunAz = 0.0f, sunEl = 0.0f;
    std::string preview;
    for (int i = 3; i < argc; ++i)
    {
        const std::string a = argv[i];
        const bool more = i + 1 < argc;
        if (a == "--width" && more) width = std::atoi(argv[++i]);
        else if (a == "--bottom" && more) bottom = float(std::atof(argv[++i]));
        else if (a == "--mirror") mirror = true;
        else if (a == "--keep-sun") keepSun = true;
        else if (a == "--sun" && more) { sunGiven = std::sscanf(argv[++i], "%f,%f", &sunAz, &sunEl) == 2; if (!sunGiven) return usage(); }
        else if (a == "--preview" && more) preview = argv[++i];
        else return usage();
    }
    if (width < 256 || width > 16384 || bottom > 0.0f || bottom < -90.0f) return usage();

    skyprep::Panorama photo;
    std::string error;
    if (!loadExr(inPath, photo, error)) { std::fprintf(stderr, "dw5xl_skyprep: %s\n", error.c_str()); return 1; }
    std::printf("[skyprep] %s: %d x %d\n", inPath.c_str(), photo.w, photo.h);

    // the given direction replaces the search's; the glow is measured around it
    skyprep::Sun sun = sunGiven ? skyprep::measureSun(photo, sunAz, sunEl) : skyprep::findSun(photo);
    std::printf("[skyprep] sun at azimuth %.2f elevation %.2f, peak %.3g, background %.3g (%.0fx), glow %.2f deg, fill %.2f deg%s\n",
                sun.azimuthDeg, sun.elevationDeg, sun.peak, sun.background,
                sun.background > 0.0f ? sun.peak / sun.background : 0.0f, sun.glowRadiusDeg, sun.fillRadiusDeg,
                sunGiven ? " (direction given)" : "");
    int rc = 0;
    if (!keepSun)
    {
        const skyprep::RemovalCheck before = skyprep::checkRemoved(photo, sun);
        skyprep::removeSun(photo, sun);
        const skyprep::RemovalCheck after = skyprep::checkRemoved(photo, sun);
        std::printf("[skyprep] glow dimmed out to %.2f deg (where it ends), disc painted over within %.2f deg\n",
                    sun.glowRadiusDeg, sun.fillRadiusDeg);
        std::printf("[skyprep] removal: brightest within 10 deg %.3g -> %.3g, ring 10-20 deg p99 %.3g: %s\n", before.maxNear,
                    after.maxNear, after.ringP99, after.pass ? "PASS" : "FAIL");
        if (!after.pass) rc = 3;
    }
    skyprep::Panorama out = skyprep::resample(photo, width, 90.0f, bottom, mirror);
    if (mirror) sun.azimuthDeg = sun.azimuthDeg > 0.0f ? 360.0f - sun.azimuthDeg : 0.0f;
    if (!skyprep::writeSky(outPath, out, sun, mirror, error, keepSun)) { std::fprintf(stderr, "dw5xl_skyprep: %s\n", error.c_str()); return 1; }
    std::printf("[skyprep] wrote %s: %d x %d, rows 90..%.0f deg, horizon luminance %.4g%s\n", outPath.c_str(), out.w, out.h,
                bottom, skyprep::horizonLuminance(out), mirror ? ", mirrored" : "");
    if (!preview.empty())
    {
        if (!skyprep::writePreview(preview, out, sun, 1024, error)) { std::fprintf(stderr, "dw5xl_skyprep: %s\n", error.c_str()); return 1; }
        std::printf("[skyprep] preview %s\n", preview.c_str());
    }
    return rc;
}
