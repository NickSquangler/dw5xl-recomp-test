#pragma once
// Issue 101 A3.1: what the port asks of its window, in one place, so the window behind it can change (raylib's
// OpenGL window today, an SDL3 window with a Vulkan swapchain next). Keys, gamepad buttons, axes and mouse buttons
// use raylib's numbers (KEY_*, GAMEPAD_*, MOUSE_BUTTON_*): key bindings saved in dw5xl.ini keep their meaning, and
// another window maps them with a table.

#include <cstdint>

namespace ps2x::host
{
    // Which window the port runs in (A3.2): raylib's OpenGL window (default for now) or the SDL3 window that Vulkan
    // presents to (PS2X_WINDOW=sdl, until the overlays move to it in A3.4). Chosen once, before the window opens.
    enum class Backend { Raylib, Sdl };
    Backend backend();
    bool sdlAvailable();   // this build has the SDL3 window
    void selectBackend(Backend backend);

    // SDL window only (raylib opens its window itself): open it, read its events once per window frame, close it.
    bool openSdlWindow(const char *title, int width, int height, bool hidden);
    void pollEvents();      // raylib: nothing (EndDrawing reads them)
    bool closeRequested();  // the window's close button / Alt+F4
    void closeSdlWindow();

    // the window
    bool ready();      // the window exists
    bool hidden();
    bool focused();
    bool maximized();
    bool borderless(); // the borderless fullscreen window
    void toggleBorderless();
    bool vsync();      // presentMode() != Off
    void setVsync(bool on);
    // Issue 101 A3.5: how pictures reach the screen. On: wait for the refresh, no tearing. Fast: no tearing, at most
    // one picture waiting (less delay; the SDL window only, raylib's acts as On). Off: at once, tearing allowed.
    enum class PresentMode { On, Off, Fast };
    PresentMode presentMode();
    void setPresentMode(PresentMode mode);
    // Issue 101 A3.5: a window, the borderless fullscreen window at the desktop's mode, or exclusive fullscreen at a
    // chosen refresh rate (SDL window only; raylib's falls back to borderless). Exclusive picks the display mode at
    // the desktop's size whose refresh is closest to a whole multiple of 59.94 Hz (the game's rate), highest first,
    // unless dw5xl.ini `refresh=<Hz>` names one.
    enum class DisplayMode { Window, Borderless, Exclusive };
    DisplayMode displayMode();
    void setDisplayMode(DisplayMode mode);
    double refreshRate();   // the monitor's refresh rate now (Hz), 0 if unknown
    void setExclusiveRefresh(double hz);   // dw5xl.ini refresh=<Hz>; 0: auto
    int renderWidth(), renderHeight();   // the window's picture area in pixels
    int screenWidth(), screenHeight();   // the size asked for (logical)
    int monitorWidth();                  // the width of the monitor the window is on, 0 if unknown
    void position(int &x, int &y);
    void setSize(int width, int height);
    void setPosition(int x, int y);
    void *nativeHandle();                // HWND on Windows, nullptr elsewhere

    // time
    double time();      // seconds since the window opened
    float frameTime();  // seconds the last window frame took

    // keyboard
    bool keyDown(int key);
    bool keyPressed(int key);
    bool keyPressedRepeat(int key);

    // gamepads
    bool gamepadAvailable(int pad);
    bool gamepadDown(int pad, int button);
    bool gamepadPressed(int pad, int button);
    float gamepadAxis(int pad, int axis);

    // mouse
    bool mouseDown(int button);
    float mouseWheel();
    void mouseDelta(float &dx, float &dy);
    void setCursorCaptured(bool captured);   // hidden and held in the window (mouse look)

    // Issue 101 A3.4: drawing over the picture (window pixels), in either window. Colours are RGBA bytes packed
    // r | g << 8 | b << 16 | a << 24 (ImGui's IM_COL32). raylib draws them at once; the SDL window draws them with the
    // overlays (ImGui) when it presents.
    int measureText(const char *text, int size);
    void drawRect(int x, int y, int width, int height, uint32_t rgba);
    void drawText(const char *text, int x, int y, int size, uint32_t rgba);

    // A picture for ImGui (ImTextureID(texture.id)): smooth filtering, edges clamped.
    struct OverlayTexture
    {
        uint64_t id = 0;
        int width = 0, height = 0;
        explicit operator bool() const { return id != 0; }
    };
    // The ImGui frame of the window (debug builds with ImGui; src/lib/host/host_imgui.cpp)
    void imguiSetup();
    void imguiShutdown();
    void imguiBegin();
    void imguiEnd();
    OverlayTexture createOverlayTexture(const uint8_t *rgba, int width, int height);
    void destroyOverlayTexture(OverlayTexture &texture);

    // What the SDL window's presenter does for the functions above (registered by it; none: nothing is drawn)
    struct SdlOverlayHooks
    {
        int (*measureText)(const char *text, int size);
        void (*drawRect)(int x, int y, int width, int height, uint32_t rgba);
        void (*drawText)(const char *text, int x, int y, int size, uint32_t rgba);
        void (*imguiSetup)();
        void (*imguiShutdown)();
        void (*imguiBegin)();
        OverlayTexture (*createTexture)(const uint8_t *rgba, int width, int height);
        void (*destroyTexture)(OverlayTexture &texture);
    };
    void setSdlOverlayHooks(const SdlOverlayHooks *hooks);
    const SdlOverlayHooks *sdlOverlayHooks();
}
