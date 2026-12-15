// SPDX-License-Identifier: GPL-3.0-only
#pragma once
// DW5XL fork, issue 103 step 4 (second half): the 2D layer (HUD, menus over a 3D scene). PS2X_UI_LAYER=1 (default
// off): what a frame draws in 2D over its 3D scene (the HUD) is drawn twice: into the frame buffer's picture as
// before (VRAM, the present copy and every other reader see exactly the PS2's picture) and into a layer of its own,
// with the 3D picture kept as it was when the 2D part started. The window then shows the 3D picture with the layer
// composited over it, so effects can work on the 3D alone and the 3D can later have its own resolution.
// The layer holds, per pixel, the colour the 2D draws added (rgb) and how much of the 3D picture still shows through
// (a): shown = rgb + a * scene. Every blend the native renderer takes is linear in the destination colour (PS2 ALPHA
// with C = As or FIX), so this is exact apart from the PS2's clamping and 8-bit rounding between draws.
#include "gs_ui_layer_mode.h"
#include "image.hpp"   // Vulkan::ImageHandle (Granite; brings the Vulkan headers)

#include <cstdint>
#include <memory>
#include <unordered_map>

namespace Vulkan { class Device; class CommandBuffer; }

namespace ps2x::gs
{
// The layer's blend for one draw: its colour blends as the draw does on the frame buffer (the same factors and
// operation); the see-through share (a) is multiplied by what the colour's destination factor keeps of the scene.
struct UiLayerBlend
{
    VkBlendFactor srcColor, dstColor, srcAlpha, dstAlpha;
    VkBlendOp op;
};
// blend: the draw blends (factors src/dst, op); else it replaces the colour (Cs: the scene is hidden there)
UiLayerBlend uiLayerBlend(bool blend, VkBlendFactor src, VkBlendFactor dst, VkBlendOp op);

// Bookkeeping without the GPU: which draws of a frame buffer form its 2D layer, and which buffer shows it.
// A buffer's layer starts at the first colour-changing 2D draw (texture coordinates in texels, PRIM.FST) after 3D was
// drawn into it (a decoded mesh or any draw with perspective coordinates), as agent b1 found the HUD's start in a
// battle frame (issue 101 work-b1.md); every 2D draw after it belongs to the layer. 3D drawn after it ends the layer
// (what it held stays in the 3D picture, which is taken again at the next start), and so does a clear of the buffer
// (an untextured, unblended sprite over its scissor): the layer is the 2D drawn after the frame's last 3D.
class UiLayerTracker
{
public:
    enum class Role : uint8_t { Scene, Start, Layer };
    struct DrawInfo
    {
        uint32_t fbp = 0;
        bool mesh = false;          // a decoded VU1 batch
        bool fst = false;           // PRIM.FST (2D)
        bool changesColor = false;  // writes colour (not only alpha or Z)
        bool clears = false;        // an untextured, unblended sprite over the whole scissor
    };
    Role peek(const DrawInfo &d) const { State s = state(d.fbp); return step(s, d); }
    Role commit(const DrawInfo &d);
    bool active(uint32_t fbp) const { return state(fbp).on; }

    // Every draw into dst: an opaque copy of picture src that puts each texel on its own pixel (identity), covering
    // x0..x1, y0..y1 (inclusive), or anything else (src ~0u).
    void noteDraw(uint32_t dst, uint32_t src, bool identity, const int32_t rect[4]);
    // At the start of a group drawing into dst: the buffer whose layered picture dst now holds a copy of (every draw
    // into dst since the last call was such a copy, and its layer is active), or ~0u. rect: what the copies covered.
    uint32_t takeCopy(uint32_t dst, int32_t rect[4]);
    // The window showed dst: the next draw into it starts a new round of copies.
    void displayed(uint32_t dst);

private:
    struct State
    {
        bool has3D = false, on = false;
    };
    struct Copy
    {
        uint32_t source = ~0u;
        bool broken = false, pending = false, displayed = false;
        int32_t rect[4] = {};
    };
    State state(uint32_t fbp) const
    {
        const auto it = m_states.find(fbp);
        return it == m_states.end() ? State{} : it->second;
    }
    static Role step(State &s, const DrawInfo &d);
    std::unordered_map<uint32_t, State> m_states;
    std::unordered_map<uint32_t, Copy> m_copies;
};

// The layer's GPU side: per layered buffer the 3D picture as the 2D part started, the layer and a Z buffer for the
// layer's draws; per buffer that shows one the composited picture.
class UiLayer
{
public:
    explicit UiLayer(Vulkan::Device &device);
    ~UiLayer();
    UiLayerTracker tracker;

    // A group with layer draws into buffer fbp starts (its picture color, its Z depth, k pixels per PS2 pixel).
    // start: the layer starts here: the 3D picture is kept and the layer cleared. Always: the layer's Z buffer takes
    // the picture's Z as it is now, so the layer's draws pass and fail the Z test exactly as the picture's do.
    void beginGroup(Vulkan::CommandBuffer &cmd, uint32_t fbp, const Vulkan::Image &color, const Vulkan::Image &depth,
                    float kx, float ky, bool start);
    // The layer's images of the group (after beginGroup).
    const Vulkan::Image &layerImage(uint32_t fbp) const;
    const Vulkan::Image &depthImage(uint32_t fbp) const;
    // A group drawing into dst starts: when dst holds a copy of a layered picture, the composite is made now (the
    // copy's source may be drawn into again before the window shows dst).
    void composeCopy(Vulkan::CommandBuffer &cmd, uint32_t dst);
    // The composited picture the window shows for dst (width x height PS2 pixels from 0, 0), or null.
    Vulkan::ImageHandle shown(uint32_t dst, uint32_t width, uint32_t height, float &kx, float &ky);

    static void countDrawCall();   // a draw call of the layer pass (uiLayerTotals)

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};
} // namespace ps2x::gs
