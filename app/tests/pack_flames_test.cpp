// DW5XL issue 122: the pack flames' recipes (gs_pack_flames.h): flames.txt read, refused with a reason when it is
// incomplete or out of range, the record native_lights.comp reads, and the height a flame type reaches.
// No mod files: the recipes below are written here (numbers like the converter's, not the mod's files).
#include "gs_pack_flames.h"

#include <cmath>
#include <iostream>
#include <string>

using namespace ps2x::gs;

namespace {
unsigned checks = 0, failures = 0;
void check(bool good, const std::string &what)
{
    ++checks;
    if (!good) { ++failures; std::cerr << "FAIL " << what << '\n'; }
}
bool near(float a, float b, float eps = 1e-3f) { return std::abs(a - b) <= eps; }

const char *kRecipes = R"(# test recipes
flames 1
texture 0 strip.dds  # comment
texture 1 book.dds
gradient grad.dds
layer torch pTorch
  tex_index 0
  rate 10
  life 0.5
  life_var 0.1
  size 10
  size_var 1
  speed 20
  speed_var 0
  decl 0
  decl_var 0
  planar 0
  planar_var 0
  emitter 1
  extent 5 0 0
  drag 0
  gravity 0
  grid 1 8
  sub 0 0 1 0
  fade_in 0.1
  fade_out 0.5
  keys 0 0 0 1
  c1 0 0 0 0
  c2 0.5 0.5 0.5 0.8
  c3 0 0 0 0
  emissive 1 1 1
  emissive_mult 3
  soft 100
  scale 2
  flags1 2147483696
  scales 0.5 1
layer brazier pTall
  tex_index 1
  rate 15
  life 0.4
  size 25
  emitter 3
  extent 25 8 0
  gravity 180
  grid 8 4
  sub 0 31 15 2
  flags1 48
  scales 1
)";
} // namespace

int main()
{
    PackFlames f;
    std::string error;
    check(parsePackFlames(kRecipes, f, error), "recipes read: " + error);
    check(f.layers.size() == 2 && f.textureNames.size() == 2 && f.gradientName == "grad.dds", "layers, textures, gradient");
    if (f.layers.size() == 2)
    {
        const auto &t = f.layers[0];
        check(t.kind == PackFlames::Torch && t.system == "pTorch" && t.texture == 0, "torch layer named");
        check(near(t.rate, 10) && near(t.life, 0.5f) && near(t.extent[0], 5) && t.grid[0] == 1 && t.grid[1] == 8, "torch values");
        check(t.flags1 == 0x80000030u && t.scales.size() == 2, "flags and size steps");
        check(f.hasKind(PackFlames::Torch) && f.hasKind(PackFlames::Brazier), "both kinds");

        // torch height at scale 1, a typical particle while it shows (alpha >= a quarter of its peak 0.72: lives
        // 2/64 .. 42/64): bottom 20 * 0.5 * 2/64 - 10 * (0.5 + 0.5 * 2/64) = -4.84, top 20 * 0.5 * 42/64 + 10 * (0.5 + 0.5 * 42/64) = 14.84
        float lo = 0, hi = 0;
        f.heightOf(PackFlames::Torch, lo, hi);
        check(near(lo, -4.84f, 0.02f) && near(hi, 14.84f, 0.02f), "torch height " + std::to_string(lo) + ".." + std::to_string(hi));
        const auto r = f.record(0);
        check(r[0] == 1.0f && r[1] == 0.0f && near(r[2], 10) && near(r[3], 0.6f), "record head");
        check(near(r[20], 1) && near(r[21], 8) && r[54] == 0.0f, "record grid, random cells");
        check(r[51] == 3.0f, "greyscale to palette colour and alpha");
        check(near(r[52], (hi - lo) * PackFlames::kReferenceScale) && near(r[53], lo), "record height at the reference scale");
        check(near(r[64], 0.5f) && near(r[65], 1.0f) && r[50] == 2.0f, "record size steps");
        const auto b = f.record(1);
        check(b[0] == 2.0f && b[54] == 1.0f && near(b[23], 31) && near(b[24], 15), "brazier animated frames");
        check(b[51] == 3.0f, "brazier flags");
    }

    // refused, each with a reason
    const auto refused = [&](const std::string &text, const std::string &what) {
        PackFlames g;
        std::string e;
        const bool ok = parsePackFlames(text, g, e);
        check(!ok && !e.empty(), "refused: " + what + (ok ? "" : " (" + e + ")"));
    };
    refused("texture 0 a.dds\ngradient g.dds\nlayer torch p\n rate 1\n life 1\n size 1\n", "no version line");
    refused("flames 2\n", "another version");
    refused("flames 1\ntexture 0 a.dds\ngradient g.dds\n", "no layers");
    refused("flames 1\ntexture 0 a.dds\ngradient g.dds\nlayer fireball p\n", "unknown type");
    refused("flames 1\ntexture 0 a.dds\ngradient g.dds\nlayer torch p\n rate 1\n life 1\n size 1\n wobble 3\n", "unknown key");
    refused("flames 1\ntexture 0 a.dds\ngradient g.dds\nlayer torch p\n tex_index 2\n rate 1\n life 1\n size 1\n", "texture not named");
    refused("flames 1\ntexture 0 a.dds\ngradient g.dds\nlayer torch p\n rate 0\n life 1\n size 1\n", "rate out of range");
    refused("flames 1\ntexture 0 a.dds\ngradient g.dds\nlayer torch p\n rate 1\n life 1\n size 1\n grid 9 9\n", "grid too large");
    refused("flames 1\ntexture 0 a.dds\nlayer torch p\n rate 1\n life 1\n size 1\n", "no gradient");
    refused(" rate 1\n", "a value before any layer");

    // a folder without the file
    PackFlames none;
    check(!loadPackFlames("this-folder-does-not-exist-122", none, error) && !error.empty(), "missing folder refused");

    std::cout << (failures ? "FAIL" : "PASS") << " pack_flames: " << (checks - failures) << "/" << checks << " checks\n";
    return failures ? 1 : 0;
}
