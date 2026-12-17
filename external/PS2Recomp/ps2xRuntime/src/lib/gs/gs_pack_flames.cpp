// SPDX-License-Identifier: GPL-3.0-only
// DW5XL fork, issue 122: flame recipes from a converted pack (gs_pack_flames.h).
#include "gs_pack_flames.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace ps2x::gs {

namespace {
bool readFloats(std::istringstream &in, float *v, size_t n)
{
    for (size_t i = 0; i < n; ++i)
        if (!(in >> v[i]) || !std::isfinite(v[i])) return false;
    return true;
}

// the particle's rise along its direction after age seconds (drag: a share of the speed lost per tenth of a second)
float travelled(float drag, float age)
{
    if (drag <= 0.0f) return age;
    const float k = drag * 10.0f;
    return (1.0f - std::exp(-k * age)) / k;
}

float scaleAt(const PackFlames::Layer &l, float x)
{
    if (l.scales.empty()) return 1.0f;
    if (l.scales.size() == 1) return l.scales[0];
    const float f = std::clamp(x, 0.0f, 1.0f) * float(l.scales.size() - 1);
    const size_t i = std::min(size_t(f), l.scales.size() - 2);
    return l.scales[i] + (l.scales[i + 1] - l.scales[i]) * (f - float(i));
}
} // namespace

bool parsePackFlames(const std::string &text, PackFlames &out, std::string &error)
{
    out = PackFlames{};
    std::istringstream lines(text);
    std::string line;
    int lineNo = 0;
    bool version = false;
    PackFlames::Layer *layer = nullptr;
    while (std::getline(lines, line))
    {
        ++lineNo;
        line = line.substr(0, line.find('#'));
        std::istringstream in(line);
        std::string key;
        if (!(in >> key)) continue;
        const auto bad = [&](const char *what) {
            error = "flames.txt line " + std::to_string(lineNo) + ": " + what;
            return false;
        };
        if (key == "flames")
        {
            int v = 0;
            if (!(in >> v) || v != 1) return bad("not version 1");
            version = true;
        }
        else if (key == "texture")
        {
            size_t i = 0;
            std::string name;
            if (!(in >> i >> name) || i != out.textureNames.size() || i >= PackFlames::kMaxTextures) return bad("texture");
            out.textureNames.push_back(name);
        }
        else if (key == "gradient")
        {
            if (!(in >> out.gradientName)) return bad("gradient");
        }
        else if (key == "layer")
        {
            std::string kind, system;
            if (!(in >> kind >> system)) return bad("layer");
            if (out.layers.size() >= PackFlames::kMaxLayers) return bad("too many layers");
            out.layers.emplace_back();
            layer = &out.layers.back();
            layer->kind = kind == "torch" ? PackFlames::Torch : kind == "brazier" ? PackFlames::Brazier : 0;
            if (layer->kind == 0) return bad("unknown flame type");
            layer->system = system;
        }
        else
        {
            if (!layer) return bad("a value before any layer");
            PackFlames::Layer &l = *layer;
            float v[4] = {};
            bool ok = true;
            if (key == "tex_index") { ok = readFloats(in, v, 1); l.texture = uint32_t(v[0]); }
            else if (key == "rate") ok = readFloats(in, &l.rate, 1);
            else if (key == "life") ok = readFloats(in, &l.life, 1);
            else if (key == "life_var") ok = readFloats(in, &l.lifeVar, 1);
            else if (key == "size") ok = readFloats(in, &l.size, 1);
            else if (key == "size_var") ok = readFloats(in, &l.sizeVar, 1);
            else if (key == "speed") ok = readFloats(in, &l.speed, 1);
            else if (key == "speed_var") ok = readFloats(in, &l.speedVar, 1);
            else if (key == "decl") ok = readFloats(in, &l.decl, 1);
            else if (key == "decl_var") ok = readFloats(in, &l.declVar, 1);
            else if (key == "planar") ok = readFloats(in, &l.planar, 1);
            else if (key == "planar_var") ok = readFloats(in, &l.planarVar, 1);
            else if (key == "emitter") { ok = readFloats(in, v, 1); l.emitter = int(v[0]); ok = ok && l.emitter >= 1 && l.emitter <= 3; }
            else if (key == "extent") ok = readFloats(in, l.extent, 3);
            else if (key == "drag") ok = readFloats(in, &l.drag, 1);
            else if (key == "gravity") ok = readFloats(in, &l.gravity, 1);
            else if (key == "grid")
            {
                ok = readFloats(in, v, 2);
                l.grid[0] = uint32_t(v[0]); l.grid[1] = uint32_t(v[1]);
                ok = ok && l.grid[0] >= 1 && l.grid[1] >= 1 && l.grid[0] * l.grid[1] <= 64;
            }
            else if (key == "sub") ok = readFloats(in, l.sub, 4);
            else if (key == "fade_in") ok = readFloats(in, &l.fadeIn, 1);
            else if (key == "fade_out") ok = readFloats(in, &l.fadeOut, 1);
            else if (key == "keys") ok = readFloats(in, l.keys, 4);
            else if (key == "c1") ok = readFloats(in, l.c1, 4);
            else if (key == "c2") ok = readFloats(in, l.c2, 4);
            else if (key == "c3") ok = readFloats(in, l.c3, 4);
            else if (key == "emissive") ok = readFloats(in, l.emissive, 3);
            else if (key == "emissive_mult") ok = readFloats(in, &l.emissiveMult, 1);
            else if (key == "soft") ok = readFloats(in, &l.soft, 1);
            else if (key == "scale") ok = readFloats(in, &l.scale, 1);
            else if (key == "flags1") { double f = 0; ok = bool(in >> f) && f >= 0 && f < 4294967296.0; l.flags1 = uint32_t(f); }
            else if (key == "scales")
            {
                float s;
                while (in >> s && l.scales.size() < PackFlames::kMaxScales) l.scales.push_back(s);
                ok = !l.scales.empty();
            }
            else return bad("unknown key");
            if (!ok) return bad("bad value");
        }
    }
    if (!version) { error = "flames.txt: no 'flames 1' line"; return false; }
    if (out.layers.empty()) { error = "flames.txt: no layers"; return false; }
    for (const auto &l : out.layers)
    {
        if (l.texture >= out.textureNames.size()) { error = "flames.txt: layer " + l.system + " names no texture"; return false; }
        if (!(l.rate > 0.0f && l.rate < 200.0f && l.life > 0.0f && l.life < 10.0f && l.size > 0.0f && l.scale > 0.0f))
        {
            error = "flames.txt: layer " + l.system + " has values out of range";
            return false;
        }
    }
    if (out.gradientName.empty()) { error = "flames.txt: no gradient"; return false; }
    return true;
}

bool loadPackFlames(const std::filesystem::path &folder, PackFlames &out, std::string &error)
{
    std::ifstream f(folder / "flames.txt", std::ios::binary);
    if (!f) { error = (folder / "flames.txt").string() + ": not found"; return false; }
    std::stringstream ss;
    ss << f.rdbuf();
    if (!parsePackFlames(ss.str(), out, error)) return false;
    const auto safe = [](const std::string &n) { return n.find_first_of("/\\:") == std::string::npos && n != ".." && !n.empty(); };
    for (const std::string &n : out.textureNames)
    {
        if (!safe(n)) { error = "flames.txt: bad texture name " + n; return false; }
        DdsImage img;
        if (!loadDds((folder / n).string(), img, error)) { error = n + ": " + error; return false; }
        out.textures.push_back(std::move(img));
    }
    if (!safe(out.gradientName) || !loadDds((folder / out.gradientName).string(), out.gradient, error))
    {
        error = out.gradientName + ": " + error;
        return false;
    }
    return true;
}

bool PackFlames::hasKind(int kind) const
{
    return std::any_of(layers.begin(), layers.end(), [&](const Layer &l) { return l.kind == kind; });
}

// a particle's alpha over its life x (0..1), as native_lights.comp's layer_colour
static float alphaAt(const PackFlames::Layer &l, float x)
{
    const float k0 = l.keys[0], k1 = l.keys[1], k2 = l.keys[2], k3 = l.keys[3];
    const auto mix = [](float a, float b, float t) { return a + (b - a) * std::clamp(t, 0.0f, 1.0f); };
    float a = x <= k0 ? l.c1[3] : x < k1 ? mix(l.c1[3], l.c2[3], (x - k0) / std::max(k1 - k0, 1e-5f))
            : x <= k2 ? l.c2[3] : x < k3 ? mix(l.c2[3], l.c3[3], (x - k2) / std::max(k3 - k2, 1e-5f)) : l.c3[3];
    if (std::abs(a) < 1e-20f) a = 0.0f;
    if (l.fadeIn > 0.0f) a *= std::clamp(x / l.fadeIn, 0.0f, 1.0f);
    if (l.fadeOut < 1.0f) a *= std::clamp((1.0f - x) / (1.0f - l.fadeOut), 0.0f, 1.0f);
    return a;
}

void PackFlames::heightOf(int kind, float &bottom, float &top) const
{
    // The flame as it is seen: a typical particle (average speed, size, life; starting from the middle of the
    // emitter's height) over the part of its life where it shows (alpha at least a quarter of its brightest), its
    // square's top and bottom edges; the extremes of every particle would make the flame look far smaller.
    bottom = 0.0f; top = 0.0f;
    bool any = false;
    for (const Layer &l : layers)
    {
        if (l.kind != kind) continue;
        float peak = 0.0f;
        for (int s = 0; s <= 64; ++s) peak = std::max(peak, alphaAt(l, float(s) / 64.0f));
        const float vz = l.speed * std::cos(std::min(l.decl, 3.14159265f));
        for (int s = 0; s <= 64; ++s)
        {
            const float x = float(s) / 64.0f;
            if (peak > 0.0f && alphaAt(l, x) < 0.25f * peak) continue;
            const float age = l.life * x;
            const float z = vz * travelled(l.drag, age) + 0.5f * l.gravity * age * age;
            const float r = l.size * scaleAt(l, x);
            if (!any) { bottom = z - r; top = z + r; any = true; }
            bottom = std::min(bottom, z - r);
            top = std::max(top, z + r);
        }
    }
    if (!(top > bottom)) top = bottom + 1.0f;
}

std::array<float, PackFlames::kLayerFloats> PackFlames::record(size_t i) const
{
    std::array<float, kLayerFloats> f{};
    const Layer &l = layers[i];
    float bottom = 0, top = 0;
    heightOf(l.kind, bottom, top);
    f[0] = float(l.kind); f[1] = float(l.texture); f[2] = l.rate; f[3] = l.life + l.lifeVar;
    f[4] = l.life; f[5] = l.lifeVar; f[6] = l.size; f[7] = l.sizeVar;
    f[8] = l.speed; f[9] = l.speedVar; f[10] = l.decl; f[11] = l.declVar;
    f[12] = l.planar; f[13] = l.planarVar; f[14] = float(l.emitter); f[15] = l.drag;
    f[16] = l.extent[0]; f[17] = l.extent[1]; f[18] = l.extent[2]; f[19] = l.gravity;
    f[20] = float(l.grid[0]); f[21] = float(l.grid[1]);
    for (int k = 0; k < 4; ++k) { f[22 + k] = l.sub[k]; f[28 + k] = l.keys[k]; f[32 + k] = l.c1[k]; f[36 + k] = l.c2[k]; f[40 + k] = l.c3[k]; }
    f[26] = l.fadeIn; f[27] = l.fadeOut;
    // colours stored with tiny denormal alphas in the files count as 0
    for (int k = 32; k < 44; ++k) if (std::abs(f[k]) < 1e-20f) f[k] = 0.0f;
    f[44] = l.emissive[0]; f[45] = l.emissive[1]; f[46] = l.emissive[2]; f[47] = l.emissiveMult;
    f[48] = l.soft; f[49] = l.scale; f[50] = float(l.scales.size()); f[51] = float((l.flags1 >> 4) & 3u);
    f[52] = (top - bottom) * kReferenceScale;   // the type's height at the reference scale
    f[53] = bottom;                             // its lowest point at scale 1 (placed at the game flame's foot)
    // animated frames (a sub-texture modifier) or one random cell per particle
    f[54] = (l.sub[1] > 0.0f || l.sub[2] > 1.0f) ? 1.0f : 0.0f;
    for (size_t k = 0; k < l.scales.size() && k < kMaxScales; ++k) f[64 + k] = l.scales[k];
    return f;
}

} // namespace ps2x::gs
