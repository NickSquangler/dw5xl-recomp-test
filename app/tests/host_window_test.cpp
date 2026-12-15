// Issue 101 A3.2: the SDL3 window behind runtime/host_window.h.
//   keys: every raylib keyboard key (desktop) has its own SDL scancode, so key bindings keep their meaning.
//   present: an SDL window (offscreen video driver) gets a Vulkan swapchain and shows a few pictures (exit 77 = skipped:
//   no Vulkan surface here).
#include "host_window_sdl.h"
#include "sdl_presenter.h"
#include "runtime/host_window.h"
#include "gs_gpu_picture.h"
#include "gs_vulkan_share.h"
#include "runtime/gs/gs_vulkan_backend.h"
#include "thread_id.hpp"
#include "context.hpp"
#include "device.hpp"
#include "imgui.h"
#include "raylib.h"
#include <SDL3/SDL.h>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <thread>
#include <map>
#include <memory>
#include <vector>

namespace
{
int keys()
{
    struct Key { int key; const char *name; };
    const Key all[] = {
        {KEY_APOSTROPHE, "KEY_APOSTROPHE"},
        {KEY_COMMA, "KEY_COMMA"},
        {KEY_MINUS, "KEY_MINUS"},
        {KEY_PERIOD, "KEY_PERIOD"},
        {KEY_SLASH, "KEY_SLASH"},
        {KEY_ZERO, "KEY_ZERO"},
        {KEY_ONE, "KEY_ONE"},
        {KEY_TWO, "KEY_TWO"},
        {KEY_THREE, "KEY_THREE"},
        {KEY_FOUR, "KEY_FOUR"},
        {KEY_FIVE, "KEY_FIVE"},
        {KEY_SIX, "KEY_SIX"},
        {KEY_SEVEN, "KEY_SEVEN"},
        {KEY_EIGHT, "KEY_EIGHT"},
        {KEY_NINE, "KEY_NINE"},
        {KEY_SEMICOLON, "KEY_SEMICOLON"},
        {KEY_EQUAL, "KEY_EQUAL"},
        {KEY_A, "KEY_A"},
        {KEY_B, "KEY_B"},
        {KEY_C, "KEY_C"},
        {KEY_D, "KEY_D"},
        {KEY_E, "KEY_E"},
        {KEY_F, "KEY_F"},
        {KEY_G, "KEY_G"},
        {KEY_H, "KEY_H"},
        {KEY_I, "KEY_I"},
        {KEY_J, "KEY_J"},
        {KEY_K, "KEY_K"},
        {KEY_L, "KEY_L"},
        {KEY_M, "KEY_M"},
        {KEY_N, "KEY_N"},
        {KEY_O, "KEY_O"},
        {KEY_P, "KEY_P"},
        {KEY_Q, "KEY_Q"},
        {KEY_R, "KEY_R"},
        {KEY_S, "KEY_S"},
        {KEY_T, "KEY_T"},
        {KEY_U, "KEY_U"},
        {KEY_V, "KEY_V"},
        {KEY_W, "KEY_W"},
        {KEY_X, "KEY_X"},
        {KEY_Y, "KEY_Y"},
        {KEY_Z, "KEY_Z"},
        {KEY_LEFT_BRACKET, "KEY_LEFT_BRACKET"},
        {KEY_BACKSLASH, "KEY_BACKSLASH"},
        {KEY_RIGHT_BRACKET, "KEY_RIGHT_BRACKET"},
        {KEY_GRAVE, "KEY_GRAVE"},
        {KEY_SPACE, "KEY_SPACE"},
        {KEY_ESCAPE, "KEY_ESCAPE"},
        {KEY_ENTER, "KEY_ENTER"},
        {KEY_TAB, "KEY_TAB"},
        {KEY_BACKSPACE, "KEY_BACKSPACE"},
        {KEY_INSERT, "KEY_INSERT"},
        {KEY_DELETE, "KEY_DELETE"},
        {KEY_RIGHT, "KEY_RIGHT"},
        {KEY_LEFT, "KEY_LEFT"},
        {KEY_DOWN, "KEY_DOWN"},
        {KEY_UP, "KEY_UP"},
        {KEY_PAGE_UP, "KEY_PAGE_UP"},
        {KEY_PAGE_DOWN, "KEY_PAGE_DOWN"},
        {KEY_HOME, "KEY_HOME"},
        {KEY_END, "KEY_END"},
        {KEY_CAPS_LOCK, "KEY_CAPS_LOCK"},
        {KEY_SCROLL_LOCK, "KEY_SCROLL_LOCK"},
        {KEY_NUM_LOCK, "KEY_NUM_LOCK"},
        {KEY_PRINT_SCREEN, "KEY_PRINT_SCREEN"},
        {KEY_PAUSE, "KEY_PAUSE"},
        {KEY_F1, "KEY_F1"},
        {KEY_F2, "KEY_F2"},
        {KEY_F3, "KEY_F3"},
        {KEY_F4, "KEY_F4"},
        {KEY_F5, "KEY_F5"},
        {KEY_F6, "KEY_F6"},
        {KEY_F7, "KEY_F7"},
        {KEY_F8, "KEY_F8"},
        {KEY_F9, "KEY_F9"},
        {KEY_F10, "KEY_F10"},
        {KEY_F11, "KEY_F11"},
        {KEY_F12, "KEY_F12"},
        {KEY_LEFT_SHIFT, "KEY_LEFT_SHIFT"},
        {KEY_LEFT_CONTROL, "KEY_LEFT_CONTROL"},
        {KEY_LEFT_ALT, "KEY_LEFT_ALT"},
        {KEY_LEFT_SUPER, "KEY_LEFT_SUPER"},
        {KEY_RIGHT_SHIFT, "KEY_RIGHT_SHIFT"},
        {KEY_RIGHT_CONTROL, "KEY_RIGHT_CONTROL"},
        {KEY_RIGHT_ALT, "KEY_RIGHT_ALT"},
        {KEY_RIGHT_SUPER, "KEY_RIGHT_SUPER"},
        {KEY_KB_MENU, "KEY_KB_MENU"},
        {KEY_KP_0, "KEY_KP_0"},
        {KEY_KP_1, "KEY_KP_1"},
        {KEY_KP_2, "KEY_KP_2"},
        {KEY_KP_3, "KEY_KP_3"},
        {KEY_KP_4, "KEY_KP_4"},
        {KEY_KP_5, "KEY_KP_5"},
        {KEY_KP_6, "KEY_KP_6"},
        {KEY_KP_7, "KEY_KP_7"},
        {KEY_KP_8, "KEY_KP_8"},
        {KEY_KP_9, "KEY_KP_9"},
        {KEY_KP_DECIMAL, "KEY_KP_DECIMAL"},
        {KEY_KP_DIVIDE, "KEY_KP_DIVIDE"},
        {KEY_KP_MULTIPLY, "KEY_KP_MULTIPLY"},
        {KEY_KP_SUBTRACT, "KEY_KP_SUBTRACT"},
        {KEY_KP_ADD, "KEY_KP_ADD"},
        {KEY_KP_ENTER, "KEY_KP_ENTER"},
        {KEY_KP_EQUAL, "KEY_KP_EQUAL"},
    };
    int failures = 0;
    std::map<int, const char *> seen;
    for (const Key &k : all)
    {
        const int s = ps2x::host::sdl::scancodeForKey(k.key);
        if (s <= 0)
        {
            std::printf("FAIL %s has no SDL scancode\n", k.name);
            ++failures;
            continue;
        }
        if (auto it = seen.find(s); it != seen.end())
        {
            std::printf("FAIL %s and %s share scancode %d\n", k.name, it->second, s);
            ++failures;
        }
        seen[s] = k.name;
    }
    const struct { int key; int scancode; } spot[] = {
        {KEY_X, SDL_SCANCODE_X}, {KEY_ENTER, SDL_SCANCODE_RETURN}, {KEY_F2, SDL_SCANCODE_F2}, {KEY_F11, SDL_SCANCODE_F11},
        {KEY_LEFT_SHIFT, SDL_SCANCODE_LSHIFT}, {KEY_KP_1, SDL_SCANCODE_KP_1}, {KEY_ZERO, SDL_SCANCODE_0}, {KEY_UP, SDL_SCANCODE_UP}};
    for (const auto &c : spot)
        if (ps2x::host::sdl::scancodeForKey(c.key) != c.scancode)
        {
            std::printf("FAIL key %d -> %d, expected %d\n", c.key, ps2x::host::sdl::scancodeForKey(c.key), c.scancode);
            ++failures;
        }
    // A3.5: the exclusive fullscreen's refresh choice
    {
        const float r60[] = {59.94f, 60.0f, 50.0f}, r144[] = {60.0f, 100.0f, 120.0f, 144.0f}, r165[] = {60.0f, 144.0f, 165.0f},
                    r240[] = {60.0f, 119.88f, 144.0f, 239.76f}, rOdd[] = {75.0f, 100.0f};
        const struct { const float *rates; int count; float wanted, expect; } refresh[] = {
            {r60, 3, 0.0f, 59.94f},     // 59.94 before 60 (both a multiple within 0.5 %)
            {r144, 4, 0.0f, 120.0f},    // 120, not 144 (144 shows 59.94 unevenly)
            {r165, 3, 0.0f, 60.0f},     // 60 (the only multiple)
            {r240, 4, 0.0f, 239.76f},
            {rOdd, 2, 0.0f, 100.0f},    // none is a multiple: the highest
            {r144, 4, 144.0f, 144.0f},  // refresh=144 asked
            {r144, 4, 110.0f, 100.0f},  // closest to what was asked
        };
        for (const auto &c : refresh)
        {
            const float got = ps2x::host::sdl::chooseRefresh(c.rates, c.count, c.wanted);
            if (got != c.expect)
            {
                std::printf("FAIL refresh choice %.2f, expected %.2f (asked %.0f)\n", got, c.expect, c.wanted);
                ++failures;
            }
        }
    }
    std::printf("%s keys: %zu keys checked\n", failures ? "FAIL" : "PASS", sizeof(all) / sizeof(all[0]));
    return failures ? 1 : 0;
}

int present()
{
    SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "offscreen");
    ps2x::host::selectBackend(ps2x::host::Backend::Sdl);
    if (!ps2x::host::openSdlWindow("host_window_test", 640, 448, false))
    {
        std::printf("SKIP present: no SDL window here\n");
        return 77;
    }
    auto presenter = std::make_unique<ps2x::host::SdlPresenter>();   // goes before the window (its surface is the window's)
    if (!presenter->init(ps2x::host::sdl::window(), true))
    {
        presenter.reset();
        ps2x::host::closeSdlWindow();
        std::printf("SKIP present: no Vulkan surface here\n");
        return 77;
    }
    std::vector<uint8_t> picture(size_t(640) * 512 * 4);
    for (int frame = 0; frame < 6; ++frame)
    {
        // A3.5: VSYNC ON, OFF and FAST switched between frames (a new swapchain where the present mode changes)
        presenter->setPresentMode(frame < 2 ? 0 : frame < 4 ? 1 : 2);
        for (size_t i = 0; i < picture.size(); i += 4)
        {
            picture[i] = uint8_t(frame * 60);
            picture[i + 1] = uint8_t(i / 4 % 640 / 3);
            picture[i + 2] = 128;
            picture[i + 3] = 255;
        }
        ps2x::host::pollEvents();
        const float rect[4] = {0.0f, 0.0f, float(ps2x::host::renderWidth()), float(ps2x::host::renderHeight())};
        presenter->present(frame == 2 ? nullptr : picture.data(), 640, 512, 640, 448, rect, frame & 1);
    }
    const int w = ps2x::host::renderWidth(), h = ps2x::host::renderHeight();
    presenter.reset();
    ps2x::host::closeSdlWindow();
    std::printf("PASS present: 6 frames to a %dx%d swapchain (vsync on, off, fast)\n", w, h);
    return 0;
}
// Issue 103 step 2: one Vulkan device. The renderer (GSVulkanBackend) makes the context; the window presents on it; a
// second Granite device on the same context stands in for the renderer's writes: a picture filled with a pattern is
// copied into the window's image and must read back the same, twice, while another thread keeps submitting to the
// shared queue (the queue lock).
int gpu()
{
    SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "offscreen");
    std::unique_ptr<GSVulkanBackend> renderer;
    try { renderer = std::make_unique<GSVulkanBackend>(); }
    catch (const std::exception &error)
    {
        std::printf("SKIP gpu: no Vulkan renderer here (%s)\n", error.what());
        return 77;
    }
    const std::shared_ptr<GSVulkanShare> share = renderer->VulkanShare();
    if (!share)
    {
        std::printf("SKIP gpu: the renderer's device has no swapchain support here\n");
        return 77;
    }
    ps2x::host::selectBackend(ps2x::host::Backend::Sdl);
    if (!ps2x::host::openSdlWindow("host_window_test", 640, 448, false))
    {
        std::printf("SKIP gpu: no SDL window here\n");
        return 77;
    }
    auto presenter = std::make_unique<ps2x::host::SdlPresenter>();
    if (!presenter->init(ps2x::host::sdl::window(), true, share))
    {
        presenter.reset();
        ps2x::host::closeSdlWindow();
        std::printf("SKIP gpu: no Vulkan surface here\n");
        return 77;
    }
    int failures = 0;
    if (presenter->vulkanDevice() != reinterpret_cast<uint64_t>(share->context->get_device()))
    {
        std::printf("FAIL gpu: the window does not present on the renderer's device\n");
        presenter.reset();
        ps2x::host::closeSdlWindow();
        return 1;
    }
    {
        Vulkan::Device device;   // the renderer's side
        device.set_context(*share->context);
        auto lockRef = share->queueLock;
        device.set_queue_lock([lockRef] { lockRef->lock(); }, [lockRef] { lockRef->unlock(); });
        std::atomic<bool> stop{false};
        std::atomic<int> submits{0};
        Vulkan::Device busy;     // another thread on the same queue meanwhile (its own Granite device)
        busy.set_context(*share->context);
        busy.set_queue_lock([lockRef] { lockRef->lock(); }, [lockRef] { lockRef->unlock(); });
        std::thread other([&] {
            Util::register_thread_index(0);
            while (!stop.load())
            {
                auto cmd = busy.request_command_buffer();
                busy.submit(cmd);
                busy.next_frame_context();
                ++submits;
            }
            busy.wait_idle();
        });
        const uint32_t w = 300, h = 200;
        GpuSharedPicture shared;
        shared.image = device.create_image(GpuSharedPicture::info(w, h));
        shared.width = w;
        shared.height = h;
        shared.id = 1;
        for (int round = 0; round < 2 && shared.image; ++round)
        {
            std::vector<uint8_t> pattern(size_t(w) * h * 4);
            for (size_t i = 0; i < pattern.size(); i += 4)
            {
                const uint32_t x = uint32_t(i / 4 % w), y = uint32_t(i / 4 / w);
                pattern[i] = uint8_t(x + round * 7);
                pattern[i + 1] = uint8_t(y);
                pattern[i + 2] = uint8_t(x ^ y);
                pattern[i + 3] = 255;
            }
            auto cmd = device.request_command_buffer();
            cmd->image_barrier(*shared.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            std::memcpy(cmd->update_image(*shared.image), pattern.data(), pattern.size());
            cmd->image_barrier(*shared.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                               VK_ACCESS_2_TRANSFER_READ_BIT);
            Vulkan::Fence fence;
            device.submit(cmd, &fence);
            fence->wait();
            if (!presenter->receive(shared))
            {
                std::printf("FAIL gpu: round %d not received\n", round);
                ++failures;
                continue;
            }
            std::vector<uint8_t> got;
            uint32_t gw = 0, gh = 0;
            if (!presenter->readPicture(got, gw, gh) || gw != w || gh != h || got != pattern)
            {
                size_t diff = 0;
                for (size_t i = 0; i < std::min(got.size(), pattern.size()); ++i) diff += got[i] != pattern[i];
                std::printf("FAIL gpu: round %d picture %ux%u, %zu bytes differ\n", round, gw, gh, diff);
                ++failures;
            }
            ps2x::host::pollEvents();
            const float rect[4] = {0.0f, 0.0f, 640.0f, 448.0f};
            presenter->present(nullptr, 0, 0, w, h, rect, true);
        }
        if (!shared.image)
        {
            std::printf("FAIL gpu: no picture image\n");
            ++failures;
        }
        stop = true;
        other.join();
        std::printf("other thread: %d submissions on the shared queue meanwhile\n", submits.load());
        shared.image.reset();
        device.wait_idle();
    }
    presenter.reset();
    ps2x::host::closeSdlWindow();
    renderer.reset();
    std::printf("%s gpu: one Vulkan device; a 300x200 picture reached the window's image on the GPU, twice\n",
                failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
// The overlays in the SDL window: ImGui on Vulkan (text, a box, a window, a picture) over the picture, for a few
// frames, then shut down with the presenter.
int overlay(bool shared)
{
    SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "offscreen");
    // Issue 103 step 2: "overlay-shared" runs the overlays on the renderer's device (ImGui's own queue calls take the
    // shared queue lock)
    std::unique_ptr<GSVulkanBackend> renderer;
    std::shared_ptr<GSVulkanShare> share;
    if (shared)
    {
        try { renderer = std::make_unique<GSVulkanBackend>(); share = renderer->VulkanShare(); }
        catch (const std::exception &) {}
        if (!share)
        {
            std::printf("SKIP overlay: no shareable renderer device here\n");
            return 77;
        }
    }
    ps2x::host::selectBackend(ps2x::host::Backend::Sdl);
    if (!ps2x::host::openSdlWindow("host_window_test", 640, 448, false))
    {
        std::printf("SKIP overlay: no SDL window here\n");
        return 77;
    }
    auto presenter = std::make_unique<ps2x::host::SdlPresenter>();
    if (!presenter->init(ps2x::host::sdl::window(), true, share) || (shared && !presenter->vulkanDevice()))
    {
        presenter.reset();
        ps2x::host::closeSdlWindow();
        std::printf("SKIP overlay: no Vulkan surface here\n");
        return 77;
    }
    int failures = 0;
    ps2x::host::imguiSetup();
    if (!ImGui::GetCurrentContext())
    {
        std::printf("FAIL overlay: no ImGui context after setup\n");
        return 1;
    }
    std::vector<uint8_t> icon(32 * 32 * 4, 200);
    ps2x::host::OverlayTexture texture = ps2x::host::createOverlayTexture(icon.data(), 32, 32);
    if (!texture)
    {
        std::printf("FAIL overlay: no overlay picture\n");
        ++failures;
    }
    std::vector<uint8_t> picture(size_t(640) * 448 * 4, 90);
    int vertices = 0;
    for (int frame = 0; frame < 3; ++frame)
    {
        ps2x::host::pollEvents();
        ps2x::host::imguiBegin();
        if (ps2x::host::measureText("FPS: 60", 18) <= 0)
        {
            std::printf("FAIL overlay: text has no width\n");
            ++failures;
        }
        ps2x::host::drawRect(8, 8, 120, 28, 0xC0000000u);
        ps2x::host::drawText("FPS: 60", 16, 13, 18, 0xFF00FF00u);
        ImGui::Begin("test");
        ImGui::Text("frame %d", frame);
        if (texture) ImGui::Image(ImTextureID(texture.id), ImVec2(32, 32));
        ImGui::End();
        ps2x::host::imguiEnd();
        const float rect[4] = {0.0f, 0.0f, 640.0f, 448.0f};
        presenter->present(picture.data(), 640, 448, 640, 448, rect, false);
        if (ImDrawData *data = ImGui::GetDrawData()) vertices = data->TotalVtxCount;
    }
    if (vertices <= 0)
    {
        std::printf("FAIL overlay: ImGui drew nothing\n");
        ++failures;
    }
    ps2x::host::destroyOverlayTexture(texture);
    presenter.reset();
    ps2x::host::closeSdlWindow();
    std::printf("%s overlay: 3 frames with text, a box, a window and a picture (%d vertices in the last)\n",
                failures ? "FAIL" : "PASS", vertices);
    return failures ? 1 : 0;
}
} // namespace

int main(int argc, char **argv)
{
    if (argc > 1 && std::strcmp(argv[1], "present") == 0) return present();
    if (argc > 1 && std::strcmp(argv[1], "gpu") == 0) return gpu();
    if (argc > 1 && std::strcmp(argv[1], "overlay") == 0) return overlay(false);
    if (argc > 1 && std::strcmp(argv[1], "overlay-shared") == 0) return overlay(true);
    return keys();
}
