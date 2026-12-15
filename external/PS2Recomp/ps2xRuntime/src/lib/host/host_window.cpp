// Issue 101 A3.1/A3.2: the window layer (runtime/host_window.h): raylib's window, or the SDL3 window.
#include "runtime/host_window.h"
#include "raylib.h"
#ifdef PS2X_HAS_SDL_WINDOW
#include "host_window_sdl.h"
#define PS2X_HOST_CALL(sdlCall, raylibCall) do { if (g_backend == Backend::Sdl) return sdl::sdlCall; return raylibCall; } while (0)
#else
#define PS2X_HOST_CALL(sdlCall, raylibCall) return raylibCall
#endif

namespace ps2x::host
{
    namespace { Backend g_backend = Backend::Raylib; }

    Backend backend() { return g_backend; }
    bool sdlAvailable()
    {
#ifdef PS2X_HAS_SDL_WINDOW
        return true;
#else
        return false;
#endif
    }
    void selectBackend(Backend b) { g_backend = sdlAvailable() ? b : Backend::Raylib; }

    bool openSdlWindow(const char *title, int width, int height, bool hidden)
    {
#ifdef PS2X_HAS_SDL_WINDOW
        return sdl::open(title, width, height, hidden);
#else
        (void)title; (void)width; (void)height; (void)hidden;
        return false;
#endif
    }
    void pollEvents()
    {
#ifdef PS2X_HAS_SDL_WINDOW
        if (g_backend == Backend::Sdl) sdl::pollEvents();
#endif
    }
    bool closeRequested() { PS2X_HOST_CALL(closeRequested(), WindowShouldClose()); }
    void closeSdlWindow()
    {
#ifdef PS2X_HAS_SDL_WINDOW
        sdl::close();
#endif
    }

    bool ready()
    {
#ifdef PS2X_HAS_SDL_WINDOW
        if (g_backend == Backend::Sdl) return sdl::window() != nullptr;
#endif
        return IsWindowReady();
    }
    bool hidden() { PS2X_HOST_CALL(hidden(), IsWindowHidden()); }
    bool focused() { PS2X_HOST_CALL(focused(), IsWindowFocused()); }
    bool maximized() { PS2X_HOST_CALL(maximized(), IsWindowMaximized()); }
    bool borderless() { PS2X_HOST_CALL(borderless(), IsWindowState(FLAG_BORDERLESS_WINDOWED_MODE)); }
    void toggleBorderless()
    {
#ifdef PS2X_HAS_SDL_WINDOW
        if (g_backend == Backend::Sdl) { sdl::toggleBorderless(); return; }
#endif
        ToggleBorderlessWindowed();
    }
    bool vsync() { PS2X_HOST_CALL(vsync(), IsWindowState(FLAG_VSYNC_HINT)); }
    void setVsync(bool on)
    {
#ifdef PS2X_HAS_SDL_WINDOW
        if (g_backend == Backend::Sdl) { sdl::setVsync(on); return; }
#endif
        if (on) SetWindowState(FLAG_VSYNC_HINT);
        else ClearWindowState(FLAG_VSYNC_HINT);
    }
    PresentMode presentMode()
    {
#ifdef PS2X_HAS_SDL_WINDOW
        if (g_backend == Backend::Sdl) return PresentMode(sdl::presentMode());
#endif
        return IsWindowState(FLAG_VSYNC_HINT) ? PresentMode::On : PresentMode::Off;
    }
    void setPresentMode(PresentMode mode)
    {
#ifdef PS2X_HAS_SDL_WINDOW
        if (g_backend == Backend::Sdl) { sdl::setPresentMode(int(mode)); return; }
#endif
        setVsync(mode != PresentMode::Off);
    }
    DisplayMode displayMode()
    {
#ifdef PS2X_HAS_SDL_WINDOW
        if (g_backend == Backend::Sdl) return DisplayMode(sdl::displayMode());
#endif
        return borderless() ? DisplayMode::Borderless : DisplayMode::Window;
    }
    void setDisplayMode(DisplayMode mode)
    {
#ifdef PS2X_HAS_SDL_WINDOW
        if (g_backend == Backend::Sdl) { sdl::setDisplayMode(int(mode)); return; }
#endif
        if ((mode != DisplayMode::Window) != borderless()) toggleBorderless();
    }
    void setExclusiveRefresh(double hz)
    {
#ifdef PS2X_HAS_SDL_WINDOW
        sdl::setExclusiveRefresh(hz);
#else
        (void)hz;
#endif
    }
    double refreshRate() { PS2X_HOST_CALL(refreshRate(), double(GetMonitorRefreshRate(GetCurrentMonitor()))); }
    int renderWidth() { PS2X_HOST_CALL(renderWidth(), GetRenderWidth()); }
    int renderHeight() { PS2X_HOST_CALL(renderHeight(), GetRenderHeight()); }
    int screenWidth() { PS2X_HOST_CALL(screenWidth(), GetScreenWidth()); }
    int screenHeight() { PS2X_HOST_CALL(screenHeight(), GetScreenHeight()); }
    int monitorWidth() { PS2X_HOST_CALL(monitorWidth(), GetMonitorWidth(GetCurrentMonitor())); }
    void position(int &x, int &y)
    {
#ifdef PS2X_HAS_SDL_WINDOW
        if (g_backend == Backend::Sdl) { sdl::position(x, y); return; }
#endif
        const Vector2 p = GetWindowPosition();
        x = int(p.x);
        y = int(p.y);
    }
    void setSize(int width, int height)
    {
#ifdef PS2X_HAS_SDL_WINDOW
        if (g_backend == Backend::Sdl) { sdl::setSize(width, height); return; }
#endif
        SetWindowSize(width, height);
    }
    void setPosition(int x, int y)
    {
#ifdef PS2X_HAS_SDL_WINDOW
        if (g_backend == Backend::Sdl) { sdl::setPosition(x, y); return; }
#endif
        SetWindowPosition(x, y);
    }
    void *nativeHandle() { PS2X_HOST_CALL(nativeHandle(), GetWindowHandle()); }

    double time() { PS2X_HOST_CALL(time(), GetTime()); }
    float frameTime() { PS2X_HOST_CALL(frameTime(), GetFrameTime()); }

    bool keyDown(int key) { PS2X_HOST_CALL(keyDown(key), IsKeyDown(key)); }
    bool keyPressed(int key) { PS2X_HOST_CALL(keyPressed(key), IsKeyPressed(key)); }
    bool keyPressedRepeat(int key) { PS2X_HOST_CALL(keyPressedRepeat(key), IsKeyPressedRepeat(key)); }

    bool gamepadAvailable(int pad) { PS2X_HOST_CALL(gamepadAvailable(pad), IsGamepadAvailable(pad)); }
    bool gamepadDown(int pad, int button) { PS2X_HOST_CALL(gamepadDown(pad, button), IsGamepadButtonDown(pad, button)); }
    bool gamepadPressed(int pad, int button) { PS2X_HOST_CALL(gamepadPressed(pad, button), IsGamepadButtonPressed(pad, button)); }
    float gamepadAxis(int pad, int axis) { PS2X_HOST_CALL(gamepadAxis(pad, axis), GetGamepadAxisMovement(pad, axis)); }

    bool mouseDown(int button) { PS2X_HOST_CALL(mouseDown(button), IsMouseButtonDown(button)); }
    float mouseWheel() { PS2X_HOST_CALL(mouseWheel(), GetMouseWheelMove()); }
    void mouseDelta(float &dx, float &dy)
    {
#ifdef PS2X_HAS_SDL_WINDOW
        if (g_backend == Backend::Sdl) { sdl::mouseDelta(dx, dy); return; }
#endif
        const Vector2 d = GetMouseDelta();
        dx = d.x;
        dy = d.y;
    }
    void setCursorCaptured(bool captured)
    {
#ifdef PS2X_HAS_SDL_WINDOW
        if (g_backend == Backend::Sdl) { sdl::setCursorCaptured(captured); return; }
#endif
        if (captured) DisableCursor();
        else EnableCursor();
    }

    namespace { const SdlOverlayHooks *g_overlayHooks = nullptr; }
    void setSdlOverlayHooks(const SdlOverlayHooks *hooks) { g_overlayHooks = hooks; }
    const SdlOverlayHooks *sdlOverlayHooks() { return g_overlayHooks; }

    int measureText(const char *text, int size)
    {
        if (g_backend == Backend::Sdl) return g_overlayHooks ? g_overlayHooks->measureText(text, size) : 0;
        return MeasureText(text, size);
    }
    void drawRect(int x, int y, int width, int height, uint32_t rgba)
    {
        if (g_backend == Backend::Sdl) { if (g_overlayHooks) g_overlayHooks->drawRect(x, y, width, height, rgba); return; }
        DrawRectangle(x, y, width, height, Color{uint8_t(rgba), uint8_t(rgba >> 8), uint8_t(rgba >> 16), uint8_t(rgba >> 24)});
    }
    void drawText(const char *text, int x, int y, int size, uint32_t rgba)
    {
        if (g_backend == Backend::Sdl) { if (g_overlayHooks) g_overlayHooks->drawText(text, x, y, size, rgba); return; }
        DrawText(text, x, y, size, Color{uint8_t(rgba), uint8_t(rgba >> 8), uint8_t(rgba >> 16), uint8_t(rgba >> 24)});
    }
}
