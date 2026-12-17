// SPDX-License-Identifier: GPL-3.0-only
// DW5XL fork, issue 122 (2026-12-16): flames made from a texture/particle pack (the Skyrim mod "Inferno - Fire Effects
// Redux", converted on the player's PC by tools/inferno_flames.py) drawn in place of the game's flame draws with
// EFFECT LIGHTS = NEW FIRE. textures/<serial>/flames/flames.txt holds the recipes (one or more particle layers per
// flame type: torch, brazier), beside it the textures they use (DDS). Everything in that folder is made from the
// player's own download: local only, never in Git or a release.
// No Vulkan here (tests use it): the renderer uploads the images and copies layer() records into the light pass's
// buffer (native_lights.comp reads them).
#pragma once
#include "gs_texture_dds.h"
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace ps2x::gs {

struct PackFlames
{
    enum Kind { Torch = 1, Brazier = 2 };
    static constexpr uint32_t kLayerFloats = 96, kMaxLayers = 8, kMaxTextures = 3, kMaxScales = 32;
    // the size option the recipes were scaled against: at this particle-system scale a pack flame is as tall as the
    // game's drawn flame (the mod's Flame Size 2x, the owner's pick of 2026-12-16); 4x draws it twice as tall
    static constexpr float kReferenceScale = 2.0f;

    struct Layer
    {
        int kind = 0;
        std::string system;
        uint32_t texture = 0;
        float rate = 0, life = 0, lifeVar = 0, size = 0, sizeVar = 0, speed = 0, speedVar = 0;
        float decl = 0, declVar = 0, planar = 0, planarVar = 0;
        int emitter = 1;                     // 1 sphere (radius), 2 box (x y z), 3 cylinder (radius, height)
        float extent[3] = {0, 0, 0};
        float drag = 0, gravity = 0;
        uint32_t grid[2] = {1, 1};           // cells across, down (frame n: column n % across, row n / across)
        float sub[4] = {0, 0, 1, 0};         // start frame, its random spread, frames over a life, their spread
        float fadeIn = 0, fadeOut = 1;
        float keys[4] = {0, 0, 0, 1};        // colour 1 until keys[0], colour 2 from keys[1] to keys[2], colour 3 from keys[3]
        float c1[4] = {}, c2[4] = {}, c3[4] = {};
        float emissive[3] = {1, 1, 1}, emissiveMult = 1, soft = 0, scale = 1;
        uint32_t flags1 = 0;                 // the effect shader's flags: 0x10 greyscale to palette colour, 0x20 alpha
        std::vector<float> scales;           // size over life, evenly spaced
    };

    std::vector<Layer> layers;
    std::vector<DdsImage> textures;          // by Layer::texture
    DdsImage gradient;
    std::vector<std::string> textureNames;
    std::string gradientName;

    bool empty() const { return layers.empty(); }
    bool hasKind(int kind) const;
    // the lowest and highest point any particle of a kind's layers reaches, at particle-system scale 1, from the
    // emitter (up is +z, as in the recipes)
    void heightOf(int kind, float &bottom, float &top) const;
    // the record native_lights.comp reads for layer i (kLayerFloats floats; layout in the shader)
    std::array<float, kLayerFloats> record(size_t i) const;
};

// Reads <folder>/flames.txt and its textures. false with a reason (no file, a line not understood, a texture that
// cannot be read, too many layers or textures).
bool loadPackFlames(const std::filesystem::path &folder, PackFlames &out, std::string &error);
// The recipes only (no textures), for tests.
bool parsePackFlames(const std::string &text, PackFlames &out, std::string &error);

} // namespace ps2x::gs
