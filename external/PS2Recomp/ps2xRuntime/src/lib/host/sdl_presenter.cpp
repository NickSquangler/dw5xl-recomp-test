// Issue 101 A3.2: see sdl_presenter.h.
#include "runtime/wait_times.h"   // DW5XL-DEBUG issue 109
#include "sdl_presenter.h"
#include "wsi.hpp"
#include "device.hpp"
#include "../gs/gs_gpu_picture.h"
#include "../gs/gs_vulkan_share.h"
#include "../gs/vulkan_pipeline_cache.h"
#include "../gs/vulkan_pipeline_hooks.h"
#include "runtime/gs/vulkan_pipeline_stats.h"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <map>
#include <unordered_map>
#include "runtime/host_window.h"
#include "runtime/native/native_scene.h"   // issue 148 M3: HDR output
#include "host_window_sdl.h"
#ifdef PS2X_HAS_IMGUI
#include "imgui.h"
#include "imgui_impl_sdl3.h"
#include "imgui_impl_vulkan.h"
#include <cfloat>
#endif
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace ps2x::host
{
namespace
{
#include "../native/native_shaders.inc"

struct Platform : Vulkan::WSIPlatform
{
    SDL_Window *window = nullptr;
    bool vulkanSurface = false;   // a Vulkan swapchain is used (Granite's DXGI path makes no surface)

    VkSurfaceKHR create_surface(VkInstance instance, VkPhysicalDevice) override
    {
        vulkanSurface = true;
        VkSurfaceKHR surface = VK_NULL_HANDLE;
        if (!SDL_Vulkan_CreateSurface(window, instance, nullptr, &surface))
        {
            std::fprintf(stderr, "[window:sdl] Vulkan surface failed: %s\n", SDL_GetError());
            return VK_NULL_HANDLE;
        }
        return surface;
    }
    void destroy_surface(VkInstance instance, VkSurfaceKHR surface) override { SDL_Vulkan_DestroySurface(instance, surface, nullptr); }
    std::vector<const char *> get_instance_extensions() override
    {
        Uint32 count = 0;
        const char *const *names = SDL_Vulkan_GetInstanceExtensions(&count);
        return names ? std::vector<const char *>(names, names + count) : std::vector<const char *>{};
    }
    uint32_t get_surface_width() override { int w = 0, h = 0; SDL_GetWindowSizeInPixels(window, &w, &h); return uint32_t(w); }
    uint32_t get_surface_height() override { int w = 0, h = 0; SDL_GetWindowSizeInPixels(window, &w, &h); return uint32_t(h); }
    bool alive(Vulkan::WSI &) override { return true; }
    // Issue 101 A3.5: the window's HWND lets Granite present through DXGI's flip model on Windows (VRR in a borderless
    // window, tearing when VSync is off, a frame-latency wait); PS2X_DXGI=0 keeps the Vulkan swapchain
    uintptr_t get_native_window() override
    {
#ifdef _WIN32
        const char *off = std::getenv("PS2X_DXGI");
        if (off && off[0] == '0') return 0;
        return reinterpret_cast<uintptr_t>(
            SDL_GetPointerProperty(SDL_GetWindowProperties(window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
#else
        return 0;
#endif
    }
    void poll_input() override {}
    void poll_input_async(Granite::InputTrackerHandler *) override {}
    // the window changed size: a new swapchain at the next frame
    void checkSize()
    {
        if (get_surface_width() != current_swapchain_width || get_surface_height() != current_swapchain_height)
            resize = true;
    }
};
} // namespace

struct SdlPresenter::Impl
{
    Platform platform;
    Vulkan::WSI wsi;
    Vulkan::Program *program = nullptr;
    Vulkan::ImageHandle picture;
    int presentMode = 0;   // host::PresentMode
    bool pipelineCache = false;
    ps2x::vulkan_cache::PeriodicSave cacheSave;
    // Issue 103 step 2: the window presents on the renderer's VkDevice (its own Granite device on the renderer's
    // context); every queue call of both goes through queueLock
    bool sharedDevice = false;
    std::shared_ptr<std::mutex> queueLock;
    // A3.4: ImGui (overlays, PC SETTINGS, the F1 panel) drawn over the picture
    SDL_Window *window = nullptr;
    bool imguiReady = false, imguiFrame = false;
    VkRenderPass imguiPass = VK_NULL_HANDLE;   // Granite's (cached) pass ImGui's pipeline was made for
    // A PC SETTINGS picture. Its view and sampler are made here, not taken from Granite: with descriptor heaps
    // (VK_EXT_descriptor_heap, e.g. NVIDIA's drivers) Granite makes no VkImageView for a sampled image and its
    // samplers are heap indices, which ImGui's descriptor sets cannot use (the Esc crash, 2026-12-15).
    struct OverlayPicture
    {
        Vulkan::ImageHandle image;
        VkImageView view = VK_NULL_HANDLE;
        VkSampler sampler = VK_NULL_HANDLE;
    };
    std::unordered_map<uint64_t, OverlayPicture> overlayTextures;   // by ImGui descriptor set
    // Issue 148 M3: the window shows scRGB (Windows HDR on, HDR OUTPUT AUTO); ImGui is then drawn into its own
    // picture and laid over the game's at paper white
    bool hdrActive = false;
    float hdrPaper = 0.0f, hdrHeadroom = 0.0f;   // last logged
    Vulkan::ImageHandle overlay;
};

#ifdef PS2X_HAS_IMGUI
namespace
{
SdlPresenter::Impl *g_impl = nullptr;   // the window's presenter (one window)

bool imguiEvent(const void *event)
{
    return ImGui::GetCurrentContext() && ImGui_ImplSDL3_ProcessEvent(static_cast<const SDL_Event *>(event));
}

// Issue 103 step 2: ImGui's Vulkan backend submits texture uploads and waits on the queue itself; on the renderer's
// shared queue those calls take the same lock as Granite's submissions (Vulkan: queue access is externally synchronised)
std::mutex *g_imguiQueueLock = nullptr;
PFN_vkQueueSubmit g_queueSubmit = nullptr;
PFN_vkQueueWaitIdle g_queueWaitIdle = nullptr;
PFN_vkDeviceWaitIdle g_deviceWaitIdle = nullptr;
VKAPI_ATTR VkResult VKAPI_CALL lockedQueueSubmit(VkQueue queue, uint32_t count, const VkSubmitInfo *submits, VkFence fence)
{
    std::lock_guard<std::mutex> lock(*g_imguiQueueLock);
    return g_queueSubmit(queue, count, submits, fence);
}
VKAPI_ATTR VkResult VKAPI_CALL lockedQueueWaitIdle(VkQueue queue)
{
    std::lock_guard<std::mutex> lock(*g_imguiQueueLock);
    return g_queueWaitIdle(queue);
}
VKAPI_ATTR VkResult VKAPI_CALL lockedDeviceWaitIdle(VkDevice device)
{
    std::lock_guard<std::mutex> lock(*g_imguiQueueLock);
    return g_deviceWaitIdle(device);
}

PFN_vkVoidFunction imguiLoad(const char *name, void *instance)
{
    const PFN_vkVoidFunction f = vkGetInstanceProcAddr(static_cast<VkInstance>(instance), name);
    // issue 103 (A4): ImGui's pipeline (made at the first overlay frame) is counted with the others
    if (f && std::strcmp(name, "vkCreateGraphicsPipelines") == 0) return ps2x::vkpipe::wrapOverlayCreateGraphicsPipelines(f);
    if (!g_imguiQueueLock || !f) return f;
    if (std::strcmp(name, "vkQueueSubmit") == 0)
    {
        g_queueSubmit = reinterpret_cast<PFN_vkQueueSubmit>(f);
        return reinterpret_cast<PFN_vkVoidFunction>(&lockedQueueSubmit);
    }
    if (std::strcmp(name, "vkQueueWaitIdle") == 0)
    {
        g_queueWaitIdle = reinterpret_cast<PFN_vkQueueWaitIdle>(f);
        return reinterpret_cast<PFN_vkVoidFunction>(&lockedQueueWaitIdle);
    }
    if (std::strcmp(name, "vkDeviceWaitIdle") == 0)
    {
        g_deviceWaitIdle = reinterpret_cast<PFN_vkDeviceWaitIdle>(f);
        return reinterpret_cast<PFN_vkVoidFunction>(&lockedDeviceWaitIdle);
    }
    return f;
}

void overlay_imguiSetup()
{
    auto *impl = g_impl;
    if (!impl || impl->imguiReady) return;
    auto &device = impl->wsi.get_device();
    auto &context = impl->wsi.get_context();
    // ImGui's pipeline is made at the first frame, for the window's own render pass (present())
    IMGUI_CHECKVERSION();
    if (!ImGui::GetCurrentContext()) ImGui::CreateContext();
    ImGui::StyleColorsDark();
    ImGui_ImplSDL3_InitForVulkan(impl->window);
    g_imguiQueueLock = impl->sharedDevice ? impl->queueLock.get() : nullptr;
    ImGui_ImplVulkan_LoadFunctions(VK_API_VERSION_1_1, imguiLoad, context.get_instance());
    ImGui_ImplVulkan_InitInfo init{};
    init.ApiVersion = VK_API_VERSION_1_1;
    init.Instance = context.get_instance();
    init.PhysicalDevice = context.get_gpu();
    init.Device = context.get_device();
    init.QueueFamily = context.get_queue_info().family_indices[Vulkan::QUEUE_INDEX_GRAPHICS];
    init.Queue = context.get_queue_info().queues[Vulkan::QUEUE_INDEX_GRAPHICS];
    init.DescriptorPoolSize = 1024;   // the PC SETTINGS pictures (one descriptor set each) and ImGui's own
    init.MinImageCount = 2;
    init.ImageCount = std::max(2u, device.get_num_swapchain_images());
    if (!ImGui_ImplVulkan_Init(&init))
    {
        std::fprintf(stderr, "[window:sdl] ImGui's Vulkan backend did not start: no overlays\n");
        ImGui_ImplSDL3_Shutdown();
        return;
    }
    ps2x::host::sdl::setEventHook(imguiEvent);
    impl->imguiReady = true;
    std::fprintf(stderr, "[window:sdl] overlays: ImGui on Vulkan\n");
}

void destroyOverlayPicture(SdlPresenter::Impl &impl, SdlPresenter::Impl::OverlayPicture &picture)
{
    auto &device = impl.wsi.get_device();
    const auto &table = device.get_device_table();
    if (picture.view) table.vkDestroyImageView(device.get_device(), picture.view, nullptr);
    if (picture.sampler) table.vkDestroySampler(device.get_device(), picture.sampler, nullptr);
    picture = {};
}

void overlay_imguiShutdown()
{
    auto *impl = g_impl;
    if (!impl || !impl->imguiReady) return;
    auto &device = impl->wsi.get_device();
    device.wait_idle();
    ps2x::host::sdl::setEventHook(nullptr);
    for (auto &[set, picture] : impl->overlayTextures)
    {
        ImGui_ImplVulkan_RemoveTexture(reinterpret_cast<VkDescriptorSet>(set));
        destroyOverlayPicture(*impl, picture);
    }
    impl->overlayTextures.clear();
    if (impl->imguiFrame) ImGui::EndFrame();
    impl->imguiFrame = false;
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();
    impl->imguiPass = VK_NULL_HANDLE;
    impl->imguiReady = false;
}

void overlay_imguiBegin()
{
    auto *impl = g_impl;
    if (!impl || !impl->imguiReady || impl->imguiFrame) return;
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
    impl->imguiFrame = true;
}

int overlay_measureText(const char *text, int size)
{
    if (!g_impl || !g_impl->imguiReady) return 0;
    overlay_imguiBegin();
    return int(ImGui::GetFont()->CalcTextSizeA(float(size), FLT_MAX, 0.0f, text).x + 0.5f);
}

void overlay_drawRect(int x, int y, int width, int height, uint32_t rgba)
{
    if (!g_impl || !g_impl->imguiReady) return;
    overlay_imguiBegin();
    ImGui::GetForegroundDrawList()->AddRectFilled(ImVec2(float(x), float(y)), ImVec2(float(x + width), float(y + height)), rgba);
}

void overlay_drawText(const char *text, int x, int y, int size, uint32_t rgba)
{
    if (!g_impl || !g_impl->imguiReady) return;
    overlay_imguiBegin();
    ImGui::GetForegroundDrawList()->AddText(ImGui::GetFont(), float(size), ImVec2(float(x), float(y)), rgba, text);
}

ps2x::host::OverlayTexture overlay_createTexture(const uint8_t *rgba, int width, int height)
{
    auto *impl = g_impl;
    if (!impl || !impl->imguiReady || width <= 0 || height <= 0) return {};
    auto &device = impl->wsi.get_device();
    const auto &table = device.get_device_table();
    auto info = Vulkan::ImageCreateInfo::immutable_2d_image(uint32_t(width), uint32_t(height), VK_FORMAT_R8G8B8A8_UNORM);
    Vulkan::ImageInitialData initial{rgba, 0, 0};
    SdlPresenter::Impl::OverlayPicture picture;
    picture.image = device.create_image(info, &initial);
    if (!picture.image) return {};

    VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    viewInfo.image = picture.image->get_image();
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = VK_FORMAT_R8G8B8A8_UNORM;
    viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkSamplerCreateInfo samplerInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    samplerInfo.magFilter = samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samplerInfo.addressModeU = samplerInfo.addressModeV = samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.maxLod = 0.0f;
    if (table.vkCreateImageView(device.get_device(), &viewInfo, nullptr, &picture.view) != VK_SUCCESS ||
        table.vkCreateSampler(device.get_device(), &samplerInfo, nullptr, &picture.sampler) != VK_SUCCESS)
    {
        destroyOverlayPicture(*impl, picture);
        return {};
    }
    const VkDescriptorSet set = ImGui_ImplVulkan_AddTexture(
        picture.sampler, picture.view, picture.image->get_layout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
    if (!set)
    {
        destroyOverlayPicture(*impl, picture);
        return {};
    }
    const uint64_t id = reinterpret_cast<uint64_t>(set);
    impl->overlayTextures[id] = std::move(picture);
    return ps2x::host::OverlayTexture{id, width, height};
}

void overlay_destroyTexture(ps2x::host::OverlayTexture &texture)
{
    auto *impl = g_impl;
    if (!impl || !texture) return;
    auto it = impl->overlayTextures.find(texture.id);
    if (it == impl->overlayTextures.end()) return;
    impl->wsi.get_device().wait_idle();   // a frame in flight may still draw it (rare: a state list refresh)
    ImGui_ImplVulkan_RemoveTexture(reinterpret_cast<VkDescriptorSet>(texture.id));
    destroyOverlayPicture(*impl, it->second);
    impl->overlayTextures.erase(it);
}

const ps2x::host::SdlOverlayHooks kHooks{overlay_measureText, overlay_drawRect, overlay_drawText, overlay_imguiSetup, overlay_imguiShutdown, overlay_imguiBegin,
                                         overlay_createTexture, overlay_destroyTexture};
} // namespace
#endif

SdlPresenter::SdlPresenter() : impl(std::make_unique<Impl>()) {}

SdlPresenter::~SdlPresenter()
{
#ifdef PS2X_HAS_IMGUI
    if (impl && g_impl == impl.get())
    {
        overlay_imguiShutdown();
        ps2x::host::setSdlOverlayHooks(nullptr);
        g_impl = nullptr;
    }
#endif
    if (impl && impl->program)
    {
        impl->wsi.get_device().wait_idle();
        impl->cacheSave.finish();
        if (impl->pipelineCache) ps2x::vulkan_cache::save(impl->wsi.get_device(), "vulkan-pipelines-window.bin");
    }
}

namespace
{
// Issue 101 A3.5: VSYNC ON / OFF / FAST (host::PresentMode 0 / 1 / 2) as Granite's present modes. FAST waits for the
// refresh like ON, in Granite's low-latency present mode (no picture waiting ahead: the CPU waits for the previous
// present; two swapchain images) and the GPU's low-latency mode (NVIDIA's VK_NV_low_latency2, where present). ON keeps
// Granite's default (one picture ahead).
void applyPresentMode(Vulkan::WSI &wsi, int mode)
{
    wsi.set_present_mode(mode == 1 ? Vulkan::PresentMode::UnlockedForceTearing : Vulkan::PresentMode::SyncToVBlank);
    wsi.set_present_low_latency_mode(mode == 2);
    wsi.set_gpu_submit_low_latency_mode(mode == 2);
}
const char *presentModeName(int mode) { return mode == 1 ? "off" : mode == 2 ? "fast" : "on"; }
} // namespace

namespace
{
// Issue 103 step 2: can the renderer's device present to this window (its graphics queue, this surface)?
bool canPresentOn(const GSVulkanShare &share, SDL_Window *window)
{
    const Vulkan::Context &context = *share.context;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (!SDL_Vulkan_CreateSurface(window, context.get_instance(), nullptr, &surface))
        return false;
    VkBool32 supported = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(context.get_gpu(), context.get_queue_info().family_indices[Vulkan::QUEUE_INDEX_GRAPHICS],
                                         surface, &supported);
    SDL_Vulkan_DestroySurface(context.get_instance(), surface, nullptr);
    return supported == VK_TRUE;
}
} // namespace

bool SdlPresenter::init(SDL_Window *window, bool vsync, std::shared_ptr<GSVulkanShare> share)
{
    ps2x::vkpipe::Scope pipelineScope(ps2x::vkpipe::Window);   // issue 103 (A4)
    if (!Vulkan::Context::init_loader(nullptr)) return false;
    impl->platform.window = window;
    impl->window = window;
    impl->presentMode = vsync ? 0 : 1;
    impl->wsi.set_platform(&impl->platform);
    applyPresentMode(impl->wsi, impl->presentMode);
    impl->wsi.set_backbuffer_format(Vulkan::BackbufferFormat::UNORM);   // the picture is already in display colours
    // Issue 103 step 2: on the renderer's device when it can present here (one VkDevice), else a device of its own
    const char *why = "the renderer has no Vulkan device to share";
    if (share && share->context && share->surfaces)
    {
        if (!canPresentOn(*share, window))
            why = "the renderer's GPU cannot present to this window";
        else if (!impl->wsi.init_from_existing_context(share->context) || !impl->wsi.init_device())
            why = "the window's device on the renderer's context failed";
        else
        {
            impl->sharedDevice = true;
            impl->queueLock = share->queueLock;
            auto lockRef = share->queueLock;
            impl->wsi.get_device().set_queue_lock([lockRef] { lockRef->lock(); }, [lockRef] { lockRef->unlock(); });
        }
    }
    Vulkan::Context::SystemHandles handles{};
    if (!impl->sharedDevice && (!impl->wsi.init_context_from_platform(1, handles) || !impl->wsi.init_device()))
    {
        std::fprintf(stderr, "[window:sdl] Vulkan device could not be created\n");
        return false;
    }
    ps2x::vkpipe::install(impl->wsi.get_context());   // issue 103 (A4): a device of its own (shared: already there)
    impl->platform.vulkanSurface = false;   // the context's probe surface does not count: which swapchain is used
    if (!impl->wsi.init_surface_swapchain())
    {
        std::fprintf(stderr, "[window:sdl] Vulkan swapchain could not be created\n");
        return false;
    }
    std::fprintf(stderr, "[window:sdl] %s\n", impl->sharedDevice ? "one Vulkan device: the window presents on the renderer's device"
                                                                 : (std::string("a Vulkan device of its own (") + why + ")").c_str());
    auto &device = impl->wsi.get_device();
    const char *software = std::getenv("PS2X_ALLOW_SOFTWARE_VULKAN");
    // not for tests and tools on CPU drivers, unless PS2X_PIPELINE_CACHE_DIR names a folder for it (issue 103 A4)
    impl->pipelineCache = !(software && software[0] == '1') || ps2x::vulkan_cache::explicitDir();
    if (impl->pipelineCache) ps2x::vulkan_cache::load(device, "vulkan-pipelines-window.bin");   // issue 101 (perf)
    Vulkan::ResourceLayout vl{}, fl{};
    vl.push_constant_size = 16;   // issue 148 M3: uv scale, mode, paper white
    fl.sets[0].sampled_image_mask = 1u;
    fl.sets[0].fp_mask = 1u;
    fl.sets[0].meta[0].array_size = 1;
    fl.output_mask = 1u;
    fl.push_constant_size = 16;
    impl->program = device.request_program(device.request_shader(k_present_vert, sizeof(k_present_vert), &vl),
                                           device.request_shader(k_present_frag, sizeof(k_present_frag), &fl));
    const auto &gpu = device.get_gpu_properties();
    std::fprintf(stderr, "[window:sdl] Vulkan presents on %s through %s, vsync %s\n", gpu.deviceName,
                 impl->platform.vulkanSurface ? "a Vulkan swapchain" : "DXGI (flip model)",
                 presentModeName(impl->presentMode));
#ifdef PS2X_HAS_IMGUI
    g_impl = impl.get();
    ps2x::host::setSdlOverlayHooks(&kHooks);
#endif
    return impl->program != nullptr;
}

uint64_t SdlPresenter::vulkanDevice() const
{
    return impl->sharedDevice ? reinterpret_cast<uint64_t>(impl->wsi.get_device().get_device()) : 0u;
}

bool SdlPresenter::receive(GpuSharedPicture &shared)
{
    ps2x::vkpipe::Scope pipelineScope(ps2x::vkpipe::Window);   // issue 103 (A4)
    // Issue 103 step 2: the picture is an image of the same VkDevice, written by the renderer's copy, which has
    // finished (the caller saw its fence) and left it in TRANSFER_SRC_OPTIMAL; copied into the window's own image.
    if (!impl->sharedDevice || !shared.image)
        return false;
    auto &device = impl->wsi.get_device();
    if (!impl->picture || impl->picture->get_width() != shared.width || impl->picture->get_height() != shared.height ||
        impl->picture->get_format() != shared.format)
    {
        auto info = Vulkan::ImageCreateInfo::immutable_2d_image(shared.width, shared.height, shared.format);   // issue 148 M3
        info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        info.initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        impl->picture = device.create_image(info);
    }
    auto cmd = device.request_command_buffer();
    cmd->image_barrier(*impl->picture, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageCopy region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.extent = {shared.width, shared.height, 1};
    device.get_device_table().vkCmdCopyImage(cmd->get_command_buffer(), shared.image->get_image(),
                                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, impl->picture->get_image(),
                                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    cmd->image_barrier(*impl->picture, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    Vulkan::Fence fence;
    device.submit(cmd, &fence);
    // The renderer may write this picture again once the window has its copy.
    {
        ps2x::waittimes::Scope waitScope(ps2x::waittimes::MainFence);   // DW5XL-DEBUG issue 109
        fence->wait();
    }
    return true;
}

bool SdlPresenter::readPicture(std::vector<uint8_t> &rgba, uint32_t &width, uint32_t &height)
{
    ps2x::vkpipe::Scope pipelineScope(ps2x::vkpipe::Window);   // issue 103 (A4)
    if (!impl->picture)
        return false;
    auto &device = impl->wsi.get_device();
    width = impl->picture->get_width();
    height = impl->picture->get_height();
    const bool isFloat = impl->picture->get_format() == VK_FORMAT_R16G16B16A16_SFLOAT;   // issue 148 M3: an HDR window's
    Vulkan::BufferCreateInfo info{};
    info.size = VkDeviceSize(width) * height * (isFloat ? 8u : 4u);
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.domain = Vulkan::BufferDomain::CachedHost;
    auto buffer = device.create_buffer(info);
    auto cmd = device.request_command_buffer();
    cmd->image_barrier(*impl->picture, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    cmd->copy_image_to_buffer(*buffer, *impl->picture, 0, {}, {width, height, 1}, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
    cmd->image_barrier(*impl->picture, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COPY_BIT, 0, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    cmd->barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    Vulkan::Fence fence;
    device.submit(cmd, &fence);
    fence->wait();
    const auto *mapped = static_cast<const uint8_t *>(device.map_host_buffer(*buffer, Vulkan::MEMORY_ACCESS_READ_BIT));
    if (!mapped)
        return false;
    if (!isFloat)
        rgba.assign(mapped, mapped + info.size);
    else
    {
        // linear light, paper white 1.0: display colours for the shot (above paper white clipped); the brightest
        // value is logged (DW5XL-DEBUG issue 148: the sunlit ground above paper white)
        static float s_lut[4096];
        static const bool s_lutReady = [] {
            for (int i = 0; i < 4096; ++i)
            {
                const float c = float(i) / 4095.0f;
                s_lut[i] = c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
            }
            return true;
        }();
        (void)s_lutReady;
        auto half = [](uint16_t h) {
            const uint32_t sign = uint32_t(h >> 15) << 31, exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
            uint32_t bits;
            if (exp == 0) { if (!man) bits = sign; else { float v = std::ldexp(float(man), -24); return sign ? -v : v; } }
            else if (exp == 31) bits = sign | 0x7F800000u | (man << 13);
            else bits = sign | ((exp + 112u) << 23) | (man << 13);
            float v; std::memcpy(&v, &bits, 4); return v;
        };
        const auto *h = reinterpret_cast<const uint16_t *>(mapped);
        rgba.resize(size_t(width) * height * 4u);
        float peak = 0.0f;
        size_t above = 0;
        for (size_t i = 0, n = size_t(width) * height; i < n; ++i)
        {
            float lum = 0.0f;
            for (int k = 0; k < 4; ++k)
            {
                const float v = half(h[i * 4 + k]);
                if (k < 3) lum += v * (k == 0 ? 0.2126f : k == 1 ? 0.7152f : 0.0722f);
                const float c = std::clamp(v, 0.0f, 1.0f);
                rgba[i * 4 + k] = uint8_t(std::lround((k < 3 ? s_lut[int(c * 4095.0f + 0.5f)] : c) * 255.0f));
            }
            peak = std::max(peak, lum);
            above += lum > 1.0f;
        }
        std::fprintf(stderr, "[hdr:shot] %ux%u brightest %.2f x paper white, %.1f %% of pixels above it\n", width, height,
                     peak, 100.0 * double(above) / double(std::max<size_t>(size_t(width) * height, 1)));
    }
    device.unmap_host_buffer(*buffer, Vulkan::MEMORY_ACCESS_READ_BIT);
    return true;
}

void SdlPresenter::setPresentMode(int mode)
{
    if (mode == impl->presentMode) return;
    impl->presentMode = mode;
    applyPresentMode(impl->wsi, mode);
    std::fprintf(stderr, "[window:sdl] vsync %s\n", presentModeName(mode));
}

void SdlPresenter::present(const uint8_t *pixels, uint32_t imageWidth, uint32_t imageHeight, uint32_t sourceWidth,
                           uint32_t sourceHeight, const float rect[4], bool smooth)
{
    ps2x::vkpipe::Scope pipelineScope(ps2x::vkpipe::Window);   // issue 103 (A4): the window's draws and ImGui's
    impl->platform.checkSize();
    // Issue 148 M3: an scRGB swapchain while Windows HDR is on for the window's display (HDR OUTPUT AUTO, float
    // pictures, the renderer's device); paper white = Windows' SDR white level times HDR BRIGHTNESS
    const SDL_PropertiesID props = SDL_GetWindowProperties(impl->window);
    const bool hdrWindow = SDL_GetBooleanProperty(props, SDL_PROP_WINDOW_HDR_ENABLED_BOOLEAN, false);
    const float sdrWhite = std::max(SDL_GetFloatProperty(props, SDL_PROP_WINDOW_SDR_WHITE_LEVEL_FLOAT, 1.0f), 1.0f);
    const float headroom = std::max(SDL_GetFloatProperty(props, SDL_PROP_WINDOW_HDR_HEADROOM_FLOAT, 1.0f), 1.0f);
    const bool wantHdr = impl->sharedDevice && hdrWindow && ps2x::native::Scene::hdrOutput() == 1 &&
                         ps2x::native::Scene::floatPictures();
    const Vulkan::BackbufferFormat wantFormat = wantHdr ? Vulkan::BackbufferFormat::scRGB : Vulkan::BackbufferFormat::UNORM;
    if (impl->wsi.get_backbuffer_format() != wantFormat) impl->wsi.set_backbuffer_format(wantFormat);
    const auto beginAt = std::chrono::steady_clock::now();   // DW5XL-DEBUG issue 148 M3: the frame start's wait
    const bool begun = impl->wsi.begin_frame();
    {
        static double s_ms = 0.0, s_max = 0.0;
        static int s_frames = 0, s_reports = 0;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - beginAt).count();
        s_ms += ms; s_max = std::max(s_max, ms);
        if (++s_frames == 300 && s_reports++ < 20)
        {
            std::fprintf(stderr, "[window:sdl] begin_frame %.2f ms average, %.2f ms longest over 300 frames (%s)\n", s_ms / 300.0, s_max,
                         impl->wsi.get_backbuffer_color_space() == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT ? "scRGB" : "SDR");
            s_ms = s_max = 0.0; s_frames = 0;
        }
        if (s_frames == 0 && s_reports >= 20) s_frames = 1;
    }
    if (!begun)
    {
        static int s_failed = 0;   // DW5XL-DEBUG issue 148 M3
        if (s_failed++ < 3) std::fprintf(stderr, "[window:sdl] begin_frame failed (%s swapchain)\n", wantHdr ? "scRGB" : "UNORM");
        return;
    }
    auto &device = impl->wsi.get_device();
    const bool hdr = impl->wsi.get_backbuffer_color_space() == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT;
    const float brightness = ps2x::native::Scene::hdrBrightness();
    const float paper = sdrWhite * brightness;   // scRGB: 1.0 = 80 nits
    ps2x::native::Scene::setHdrDisplay(hdr, headroom / brightness);
    if (hdr != impl->hdrActive || (hdr && (std::fabs(paper - impl->hdrPaper) > 1e-3f || std::fabs(headroom - impl->hdrHeadroom) > 1e-3f)))
    {
        if (hdr)
            std::fprintf(stderr, "[window:sdl] HDR output: scRGB, paper white %.0f nits (Windows SDR white %.0f x %.0f %%), peak %.0f nits\n",
                         paper * 80.0f, sdrWhite * 80.0f, brightness * 100.0f, sdrWhite * headroom * 80.0f);
        else
            std::fprintf(stderr, "[window:sdl] HDR output: off (%s)\n", !wantHdr ? (!hdrWindow ? "Windows HDR is off for this display" :
                         ps2x::native::Scene::hdrOutput() == 0 ? "HDR OUTPUT OFF" : "no float pictures or own device") : "no scRGB swapchain");
        impl->hdrActive = hdr;
        impl->hdrPaper = paper;
        impl->hdrHeadroom = headroom;
    }
    auto cmd = device.request_command_buffer();
    if (pixels && imageWidth && imageHeight)
    {
        if (!impl->picture || impl->picture->get_width() != imageWidth || impl->picture->get_height() != imageHeight)
        {
            auto info = Vulkan::ImageCreateInfo::immutable_2d_image(imageWidth, imageHeight, VK_FORMAT_R8G8B8A8_UNORM);
            info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            info.initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            impl->picture = device.create_image(info);
        }
        cmd->image_barrier(*impl->picture, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0, VK_PIPELINE_STAGE_2_COPY_BIT,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT);
        void *dst = cmd->update_image(*impl->picture);
        std::memcpy(dst, pixels, size_t(imageWidth) * imageHeight * 4u);
        cmd->image_barrier(*impl->picture, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
#ifdef PS2X_HAS_IMGUI
    // ImGui's draw data into the render pass begun on cmd (the pipeline made for that pass)
    auto renderImgui = [&](Vulkan::CommandBufferHandle &cmd) {
        Vulkan::DeferredPipelineCompile state{};
        cmd->extract_pipeline_state(state);   // the pass Granite began (its compatible form)
        const VkRenderPass pass = state.compatible_render_pass ? state.compatible_render_pass->get_render_pass() : VK_NULL_HANDLE;
        if (pass != VK_NULL_HANDLE && pass != impl->imguiPass)
        {
            ImGui_ImplVulkan_PipelineInfo pipeline{};
            pipeline.RenderPass = pass;
            pipeline.Subpass = 0;
            pipeline.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
            ImGui_ImplVulkan_CreateMainPipeline(&pipeline);
            impl->imguiPass = pass;
        }
        ImGui::Render();
        if (impl->imguiPass != VK_NULL_HANDLE)
            ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd->get_command_buffer());
        impl->imguiFrame = false;
    };
    // Issue 148 M3: on an HDR window ImGui draws into a picture of its own (display colours), laid over at paper white
    bool overlayDrawn = false;
    static const bool s_overlayPicture = [] { const char *e = std::getenv("PS2X_HDR_OVERLAY"); return !(e && *e == '0'); }();   // DW5XL-DEBUG
    if (hdr && impl->imguiFrame && s_overlayPicture)
    {
        const Vulkan::Image &back = device.get_swapchain_view().get_image();
        if (!impl->overlay || impl->overlay->get_width() != back.get_width() || impl->overlay->get_height() != back.get_height())
        {
            auto info = Vulkan::ImageCreateInfo::render_target(back.get_width(), back.get_height(), VK_FORMAT_R8G8B8A8_UNORM);
            info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
            info.initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            impl->overlay = device.create_image(info);
        }
        if (impl->overlay)
        {
            // its own command buffer, submitted first: ImGui binds the classic way, and on drivers where Granite uses
            // descriptor heaps (VK_EXT_descriptor_heap) Granite's later draws in the same buffer would find their
            // bindings gone (validation VUID-vkCmdDraw-None-11308; device lost, run11)
            auto cmd = device.request_command_buffer();
            cmd->image_barrier(*impl->overlay, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                               VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            Vulkan::RenderPassInfo orp;
            orp.num_color_attachments = 1;
            orp.color_attachments[0] = &impl->overlay->get_view();
            orp.clear_attachments = 1u;
            orp.store_attachments = 1u;
            std::memset(&orp.clear_color[0], 0, sizeof(orp.clear_color[0]));
            cmd->begin_render_pass(orp);
            cmd->set_program(impl->program);   // (Granite gives the pass's pipeline state only with a program bound)
            renderImgui(cmd);
            cmd->end_render_pass();
            cmd->image_barrier(*impl->overlay, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            device.submit(cmd);   // before the frame's buffer (same queue, in order)
            overlayDrawn = true;
        }
    }
#endif
    auto rp = device.get_swapchain_render_pass(Vulkan::SwapchainRenderPass::ColorOnly);
    rp.clear_attachments = 1u;
    std::memset(&rp.clear_color[0], 0, sizeof(rp.clear_color[0]));
    cmd->begin_render_pass(rp);
    if (impl->picture && rect[2] > 0.0f && rect[3] > 0.0f)
    {
        cmd->set_quad_state();
        cmd->set_program(impl->program);
        cmd->set_texture(0, 0, impl->picture->get_view(),
                         smooth ? Vulkan::StockSampler::LinearClamp : Vulkan::StockSampler::NearestClamp);
        const bool linear = impl->picture->get_format() == VK_FORMAT_R16G16B16A16_SFLOAT;   // issue 148 M3
        struct { float scale[2]; uint32_t mode; float paper; } push{{float(sourceWidth) / float(impl->picture->get_width()),
                                                                     float(sourceHeight) / float(impl->picture->get_height())},
                                                                    hdr ? (linear ? 2u : 1u) : (linear ? 4u : 0u), paper};
        cmd->push_constants(&push, 0, sizeof(push));
        cmd->set_viewport({rect[0], rect[1], rect[2], rect[3], 0.0f, 1.0f});
        cmd->draw(3);
    }
#ifdef PS2X_HAS_IMGUI
    if (overlayDrawn)
    {
        // issue 148 M3: ImGui's picture over the game's at paper white (premultiplied: ONE, ONE_MINUS_SRC_ALPHA)
        const Vulkan::Image &back = device.get_swapchain_view().get_image();
        cmd->set_quad_state();
        cmd->set_program(impl->program);
        cmd->set_blend_enable(true);
        cmd->set_blend_factors(VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA);
        cmd->set_blend_op(VK_BLEND_OP_ADD);
        cmd->set_texture(0, 0, impl->overlay->get_view(), Vulkan::StockSampler::NearestClamp);
        struct { float scale[2]; uint32_t mode; float paper; } push{{1.0f, 1.0f}, 3u, paper};
        cmd->push_constants(&push, 0, sizeof(push));
        cmd->set_viewport({0.0f, 0.0f, float(back.get_width()), float(back.get_height()), 0.0f, 1.0f});
        cmd->draw(3);
    }
    else if (impl->imguiFrame)
        renderImgui(cmd);   // ImGui sets its own viewport (the whole window) and pipeline: nothing of Granite's is drawn after it
#endif
    cmd->end_render_pass();
    device.submit(cmd);
    impl->wsi.end_frame();
    if (impl->pipelineCache) impl->cacheSave.tick(device, "vulkan-pipelines-window.bin");
}
}
