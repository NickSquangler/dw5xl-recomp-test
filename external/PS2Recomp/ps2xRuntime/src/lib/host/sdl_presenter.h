#pragma once
// Issue 101 A3.2: Vulkan presents the game's picture to the SDL3 window (Granite's WSI: swapchain, present modes,
// resize). A3.2 still takes the picture as pixels from main memory; A3.3 hands it over on the GPU.
#include <cstdint>
#include <memory>
#include <vector>

struct SDL_Window;
struct GpuSharedPicture;

namespace ps2x::host
{
class SdlPresenter
{
public:
    SdlPresenter();
    ~SdlPresenter();
    bool init(SDL_Window *window, bool vsync);
    void setPresentMode(int mode);   // host::PresentMode (A3.5)
    // Issue 101 A3.3: the window's Vulkan device (the renderer shares pictures with it only on the same GPU)
    void deviceIds(uint8_t deviceUuid[16], uint8_t driverUuid[16]) const;
    bool canImport() const;
    // Window thread: copies a picture the renderer finished into the window's image (it is shown by the next
    // present() without pixels). The picture's memory is imported once.
    bool receive(GpuSharedPicture &picture);
    // The window's current picture as RGBA8 rows (tests; window shots later). false when it has none.
    bool readPicture(std::vector<uint8_t> &rgba, uint32_t &width, uint32_t &height);
    // One window frame. pixels: RGBA8 rows of imageWidth (nullptr: show the last picture again); the picture is its
    // top-left sourceWidth x sourceHeight, drawn into rect (x, y, w, h in window pixels) on black.
    void present(const uint8_t *pixels, uint32_t imageWidth, uint32_t imageHeight, uint32_t sourceWidth,
                 uint32_t sourceHeight, const float rect[4], bool smooth);

    struct Impl;
private:
    std::unique_ptr<Impl> impl;
};
}
