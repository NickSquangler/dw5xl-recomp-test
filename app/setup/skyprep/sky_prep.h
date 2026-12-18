#pragma once
// DW5XL fork, issue 144 step 2: prepare a photo sky (equirectangular HDR panorama) for SKY NEW.
// No FFmpeg here (the EXR is read by skyprep_main.cpp), so CTest sky_prep checks it on a synthetic sky.
//
// Panorama convention (input and output): x -> azimuth phi = 2 pi (x + 0.5) / w; y -> elevation from the top row's top
// edge (topDeg) down to the bottom row's bottom edge (bottomDeg); direction in up space (y up):
// (cos(el) sin(phi), sin(el), cos(el) cos(phi)). A full photo has topDeg 90, bottomDeg -90.
//
// .dw5xlsky file (little endian): "DW5XLSKY", u32 version 1, u32 width, u32 height, f32 topDeg, f32 bottomDeg,
// f32 sunAzimuthDeg, f32 sunElevationDeg (the removed sun or moon, in the panorama's own azimuth), f32 fillRadiusDeg,
// f32 horizonLuminance (average of the rows 0..3 degrees up, linear), u32 flags (1 mirrored), u32 reserved[5], then
// width * height u32 texels, top row first, packed as VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 (R bits 0-8, G 9-17, B 18-26,
// shared exponent 27-31, bias 15).
#include <cstdint>
#include <string>
#include <vector>

namespace skyprep
{
struct Panorama
{
    int w = 0, h = 0;
    float topDeg = 90.0f, bottomDeg = -90.0f;
    std::vector<float> rgb;   // w * h * 3, linear
    float *at(int x, int y) { return rgb.data() + (size_t(y) * size_t(w) + size_t(x)) * 3u; }
    const float *at(int x, int y) const { return rgb.data() + (size_t(y) * size_t(w) + size_t(x)) * 3u; }
};

struct Dir { float x, y, z; };
Dir direction(const Panorama &p, float x, float y);   // pixel centre at (x + 0.5, y + 0.5)
Dir fromAngles(float azimuthDeg, float elevationDeg);
void toAngles(Dir d, float &azimuthDeg, float &elevationDeg);
float angleDeg(Dir a, Dir b);
inline float luminance(const float *c) { return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]; }

struct Sun
{
    bool found = false;
    float azimuthDeg = 0.0f, elevationDeg = 0.0f;
    float peak = 0.0f;           // brightest luminance near it
    float background = 0.0f;     // median luminance 15..25 degrees away
    float glowRadiusDeg = 0.0f;  // findSun: ring average down to 1.25 x the background; removeSun: the glow's mean end
    float fillRadiusDeg = 0.0f;  // findSun: an estimate; removeSun: the core it painted over
};

// The sun or moon: the brightest spot (on a 16x box-filtered luminance map, so single stars do not win) above
// -2 degrees, refined to the luminance centroid of the pixels above half its peak within 2 degrees; its glow's radius.
Sun findSun(const Panorama &p);
// The peak, background, glow and fill radius around a given direction (findSun's last step; --sun).
Sun measureSun(const Panorama &p, float azimuthDeg, float elevationDeg);
// Removes the sun or moon: (1) the sky's own level per row (per-channel medians of the pixels more than 60 degrees
// away); (2) the glow: per 0.5-degree ring around the sun the median of pixel / level, smoothed, falling outwards, ending
// where it is <= 1.02, taken over its level 40 degrees out (the broad brightening of the sun's half stays); (3) each pixel divided by that ratio (never brightened, so stars and clouds
// keep their detail), easing out over the last 15 degrees; (4) the disc (ratio > 3) painted over from the ring outside.
// Sets fillRadiusDeg (the painted core) and glowRadiusDeg (where the glow ends).
void removeSun(Panorama &p, Sun &sun);

// Issue 144 criterion 3: within 10 degrees of the old sun no pixel is brighter than 1.5 x the 99th percentile of the
// ring 10..20 degrees around it.
struct RemovalCheck { bool pass = false; float maxNear = 0.0f, ringP99 = 0.0f; };
RemovalCheck checkRemoved(const Panorama &p, const Sun &sun);

// Box-filters to outW (integer factor) and resamples the rows to [topDeg, bottomDeg] (rows of the same angular size
// as the columns); mirror flips the azimuth (dawn from a dusk photo).
Panorama resample(const Panorama &in, int outW, float topDeg, float bottomDeg, bool mirror);
float horizonLuminance(const Panorama &p);   // average luminance of the rows 0..3 degrees up

uint32_t packRgb9e5(const float *rgb);
void unpackRgb9e5(uint32_t v, float *rgb);

// flags in the file: 1 mirrored, 2 keeps its sun (issue 144: the night photo keeps its moon; no disc drawn over it)
bool writeSky(const std::string &path, const Panorama &p, const Sun &sun, bool mirrored, std::string &error, bool keepsSun = false);
bool readSky(const std::string &path, Panorama &p, Sun &sun, uint32_t &flags, std::string &error);
// A small tonemapped picture (24-bit BMP) with the old sun marked by a red cross.
bool writePreview(const std::string &path, const Panorama &p, const Sun &sun, int width, std::string &error);
} // namespace skyprep
