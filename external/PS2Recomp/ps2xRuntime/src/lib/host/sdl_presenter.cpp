// Issue 101 A3.2: see sdl_presenter.h.
#include "sdl_presenter.h"
#include "wsi.hpp"
#include "device.hpp"
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include <cstdio>
#include <cstring>
#include <vector>

namespace ps2x::host
{
namespace
{
#include "../native/native_shaders.inc"

struct Platform : Vulkan::WSIPlatform
{
    SDL_Window *window = nullptr;

    VkSurfaceKHR create_surface(VkInstance instance, VkPhysicalDevice) override
    {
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
    bool vsync = true;
};

SdlPresenter::SdlPresenter() : impl(std::make_unique<Impl>()) {}

SdlPresenter::~SdlPresenter()
{
    if (impl && impl->program) impl->wsi.get_device().wait_idle();
}

bool SdlPresenter::init(SDL_Window *window, bool vsync)
{
    if (!Vulkan::Context::init_loader(nullptr)) return false;
    impl->platform.window = window;
    impl->vsync = vsync;
    impl->wsi.set_platform(&impl->platform);
    impl->wsi.set_present_mode(vsync ? Vulkan::PresentMode::SyncToVBlank : Vulkan::PresentMode::UnlockedMaybeTear);
    impl->wsi.set_backbuffer_format(Vulkan::BackbufferFormat::UNORM);   // the picture is already in display colours
    Vulkan::Context::SystemHandles handles{};
    if (!impl->wsi.init_context_from_platform(1, handles) || !impl->wsi.init_device() || !impl->wsi.init_surface_swapchain())
    {
        std::fprintf(stderr, "[window:sdl] Vulkan swapchain could not be created\n");
        return false;
    }
    auto &device = impl->wsi.get_device();
    Vulkan::ResourceLayout vl{}, fl{};
    vl.push_constant_size = 8;
    fl.sets[0].sampled_image_mask = 1u;
    fl.sets[0].fp_mask = 1u;
    fl.sets[0].meta[0].array_size = 1;
    fl.output_mask = 1u;
    impl->program = device.request_program(device.request_shader(k_present_vert, sizeof(k_present_vert), &vl),
                                           device.request_shader(k_present_frag, sizeof(k_present_frag), &fl));
    const auto &gpu = device.get_gpu_properties();
    std::fprintf(stderr, "[window:sdl] Vulkan presents on %s, vsync %s\n", gpu.deviceName, vsync ? "on" : "off");
    return impl->program != nullptr;
}

void SdlPresenter::setVsync(bool vsync)
{
    if (vsync == impl->vsync) return;
    impl->vsync = vsync;
    impl->wsi.set_present_mode(vsync ? Vulkan::PresentMode::SyncToVBlank : Vulkan::PresentMode::UnlockedMaybeTear);
}

void SdlPresenter::present(const uint8_t *pixels, uint32_t imageWidth, uint32_t imageHeight, uint32_t sourceWidth,
                           uint32_t sourceHeight, const float rect[4], bool smooth)
{
    impl->platform.checkSize();
    if (!impl->wsi.begin_frame()) return;
    auto &device = impl->wsi.get_device();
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
        const float scale[2] = {float(sourceWidth) / float(impl->picture->get_width()),
                                float(sourceHeight) / float(impl->picture->get_height())};
        cmd->push_constants(scale, 0, sizeof(scale));
        cmd->set_viewport({rect[0], rect[1], rect[2], rect[3], 0.0f, 1.0f});
        cmd->draw(3);
    }
    cmd->end_render_pass();
    device.submit(cmd);
    impl->wsi.end_frame();
}
}
