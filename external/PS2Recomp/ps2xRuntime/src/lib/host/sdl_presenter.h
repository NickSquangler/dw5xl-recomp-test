#pragma once
// Issue 101 A3.2: Vulkan presents the game's picture to the SDL3 window (Granite's WSI: swapchain, present modes,
// resize). A3.2 still takes the picture as pixels from main memory; A3.3 hands it over on the GPU.
#include <cstdint>
#include <memory>

struct SDL_Window;

namespace ps2x::host
{
class SdlPresenter
{
public:
    SdlPresenter();
    ~SdlPresenter();
    bool init(SDL_Window *window, bool vsync);
    void setVsync(bool vsync);
    // One window frame. pixels: RGBA8 rows of imageWidth (nullptr: show the last picture again); the picture is its
    // top-left sourceWidth x sourceHeight, drawn into rect (x, y, w, h in window pixels) on black.
    void present(const uint8_t *pixels, uint32_t imageWidth, uint32_t imageHeight, uint32_t sourceWidth,
                 uint32_t sourceHeight, const float rect[4], bool smooth);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
