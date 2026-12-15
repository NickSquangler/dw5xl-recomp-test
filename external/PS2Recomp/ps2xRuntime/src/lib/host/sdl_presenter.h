#pragma once
// Issue 101 A3.2: Vulkan presents the game's picture to the SDL3 window (Granite's WSI: swapchain, present modes,
// resize). Issue 103 step 2: on the renderer's VkDevice when it can present there, pictures handed over on the GPU;
// otherwise a device of its own, pictures as pixels from main memory.
#include <cstdint>
#include <memory>
#include <vector>

struct SDL_Window;
struct GpuSharedPicture;
struct GSVulkanShare;

namespace ps2x::host
{
class SdlPresenter
{
public:
    SdlPresenter();
    ~SdlPresenter();
    // share: the renderer's context (GS::vulkanShare()); null or unusable: the window makes a device of its own
    bool init(SDL_Window *window, bool vsync, std::shared_ptr<GSVulkanShare> share = {});
    void setPresentMode(int mode);   // host::PresentMode (A3.5)
    // Issue 103 step 2: the VkDevice the window presents on when it is the renderer's (for
    // GS::setGpuPictureReceiver), 0 when the window has a device of its own
    uint64_t vulkanDevice() const;
    // Window thread: copies a picture the renderer finished into the window's image (it is shown by the next
    // present() without pixels). Only on the renderer's device.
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
