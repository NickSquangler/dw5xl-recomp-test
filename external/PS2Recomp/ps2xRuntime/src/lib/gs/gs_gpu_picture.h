#pragma once
// Issue 101 A3.3: a presented picture handed from the renderer's Vulkan device to the window's on the GPU. The
// renderer copies each field's picture into one of these images (memory the window's device can import), the
// window copies it into its own image once the renderer's copy has finished (its fence), and the picture goes back
// to the renderer's pool. No pixels pass through main memory.
#include "image.hpp"
#include "vulkan_common.hpp"
#include <cstdint>
#include <mutex>

// Closes a memory handle nobody imported (gs_vulkan_scanout.cpp).
void closeGpuPictureHandle(Vulkan::ExternalHandle &handle);

struct GpuSharedPicture
{
    Vulkan::ImageHandle image;          // on the renderer's device
    uint64_t id = 0;                    // new for every image made (the window imports each once)
    uint32_t width = 0, height = 0;
    std::mutex lock;
    Vulkan::ExternalHandle exported;    // its memory; the window's import takes it (then invalid)

    // Both devices make the image from the same description (Vulkan requires it for imported memory).
    static Vulkan::ImageCreateInfo info(uint32_t w, uint32_t h)
    {
        auto i = Vulkan::ImageCreateInfo::immutable_2d_image(w, h, VK_FORMAT_R8G8B8A8_UNORM);
        i.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        i.initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        i.misc = Vulkan::IMAGE_MISC_EXTERNAL_MEMORY_BIT;
        return i;
    }

    ~GpuSharedPicture()
    {
        if (exported)   // never imported: the handle is still ours
            closeGpuPictureHandle(exported);
    }
};
