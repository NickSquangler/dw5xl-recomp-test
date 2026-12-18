#pragma once
// Issue 101 A3.3 / issue 103 step 2: a presented picture handed from the renderer to the window on the GPU. The
// renderer and the SDL window share one VkDevice and queue (gs_vulkan_share.h): the renderer copies each field's
// picture into one of these images, the window copies it into its own image once the renderer's copy has finished
// (its fence), and the picture goes back to the renderer's pool. No pixels pass through main memory, no memory is
// exported (the A3.3 exported-memory hand-off between two devices is gone).
#include "image.hpp"
#include <cstdint>

struct GpuSharedPicture
{
    Vulkan::ImageHandle image;          // on the renderer's Granite device; the window reads its VkImage
    uint64_t id = 0;                    // new for every image made
    uint32_t width = 0, height = 0;
    VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;   // issue 148 M3: R16G16B16A16_SFLOAT (linear light) for an HDR window

    static Vulkan::ImageCreateInfo info(uint32_t w, uint32_t h, VkFormat f = VK_FORMAT_R8G8B8A8_UNORM)
    {
        auto i = Vulkan::ImageCreateInfo::immutable_2d_image(w, h, f);
        i.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        i.initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        return i;
    }
};
