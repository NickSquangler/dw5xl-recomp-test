#pragma once
// Issue 103 step 2: one Vulkan device for the renderer and the SDL window. The renderer creates the VkInstance and
// VkDevice (with the surface and swapchain extensions the window needs, where the driver has them); the window
// builds its own Granite device on the same Context (its own frame contexts, command pools and allocators, so neither
// waits for the other's frame), and both submit to the same VkQueue under one lock (Granite's set_queue_lock, ImGui's
// queue calls through the same lock). Pictures then pass between them as plain images: no exported memory.
#include "context.hpp"
#include <memory>
#include <mutex>

struct GSVulkanShare
{
    Vulkan::ContextHandle context;
    std::shared_ptr<std::mutex> queueLock;   // every vkQueueSubmit / present / wait-idle on the shared queues
    bool surfaces = false;                   // the instance has the surface extensions and the device the swapchain
};
