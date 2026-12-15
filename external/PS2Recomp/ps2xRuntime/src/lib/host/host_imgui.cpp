// Issue 101 A3.4: the ImGui frame and overlay pictures of the window (runtime/host_window.h): rlImGui and raylib
// textures in raylib's window, the presenter's ImGui Vulkan backend in the SDL window. Built with the debug UI.
#include "runtime/host_window.h"
#include "raylib.h"
#include "rlImGui.h"
#include <unordered_map>

namespace ps2x::host
{
namespace
{
std::unordered_map<uint64_t, Texture2D> g_raylibTextures;
const SdlOverlayHooks *sdl() { return backend() == Backend::Sdl ? sdlOverlayHooks() : nullptr; }
bool sdlWindow() { return backend() == Backend::Sdl; }
}

void imguiSetup()
{
    if (sdlWindow()) { if (const auto *h = sdl()) h->imguiSetup(); return; }
    rlImGuiSetup(true);
}
void imguiShutdown()
{
    if (sdlWindow()) { if (const auto *h = sdl()) h->imguiShutdown(); return; }
    rlImGuiShutdown();
}
void imguiBegin()
{
    if (sdlWindow()) { if (const auto *h = sdl()) h->imguiBegin(); return; }
    rlImGuiBegin();
}
void imguiEnd()
{
    if (sdlWindow()) return;   // the presenter renders the frame when it presents
    rlImGuiEnd();
}
OverlayTexture createOverlayTexture(const uint8_t *rgba, int width, int height)
{
    if (sdlWindow()) { const auto *h = sdl(); return h ? h->createTexture(rgba, width, height) : OverlayTexture{}; }
    ::Image image{const_cast<uint8_t *>(rgba), width, height, 1, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8};
    Texture2D t = LoadTextureFromImage(image);
    SetTextureFilter(t, TEXTURE_FILTER_BILINEAR);
    SetTextureWrap(t, TEXTURE_WRAP_CLAMP);
    if (!t.id) return {};
    g_raylibTextures[t.id] = t;
    return OverlayTexture{t.id, width, height};
}
void destroyOverlayTexture(OverlayTexture &texture)
{
    if (!texture) return;
    if (sdlWindow()) { if (const auto *h = sdl()) h->destroyTexture(texture); texture = {}; return; }
    if (auto it = g_raylibTextures.find(texture.id); it != g_raylibTextures.end())
    {
        UnloadTexture(it->second);
        g_raylibTextures.erase(it);
    }
    texture = {};
}
}
