// Issue 101 A3.1: the window layer on raylib (runtime/host_window.h).
#include "runtime/host_window.h"
#include "raylib.h"


namespace ps2x::host
{
    bool ready() { return IsWindowReady(); }
    bool hidden() { return IsWindowHidden(); }
    bool focused() { return IsWindowFocused(); }
    bool maximized() { return IsWindowMaximized(); }
    bool borderless() { return IsWindowState(FLAG_BORDERLESS_WINDOWED_MODE); }
    void toggleBorderless() { ToggleBorderlessWindowed(); }
    bool vsync() { return IsWindowState(FLAG_VSYNC_HINT); }
    void setVsync(bool on)
    {
        if (on) SetWindowState(FLAG_VSYNC_HINT);
        else ClearWindowState(FLAG_VSYNC_HINT);
    }
    int renderWidth() { return GetRenderWidth(); }
    int renderHeight() { return GetRenderHeight(); }
    int screenWidth() { return GetScreenWidth(); }
    int screenHeight() { return GetScreenHeight(); }
    int monitorWidth() { return GetMonitorWidth(GetCurrentMonitor()); }
    void position(int &x, int &y)
    {
        const Vector2 p = GetWindowPosition();
        x = int(p.x);
        y = int(p.y);
    }
    void setSize(int width, int height) { SetWindowSize(width, height); }
    void setPosition(int x, int y) { SetWindowPosition(x, y); }
    void *nativeHandle() { return GetWindowHandle(); }

    double time() { return GetTime(); }
    float frameTime() { return GetFrameTime(); }

    bool keyDown(int key) { return IsKeyDown(key); }
    bool keyPressed(int key) { return IsKeyPressed(key); }
    bool keyPressedRepeat(int key) { return IsKeyPressedRepeat(key); }

    bool gamepadAvailable(int pad) { return IsGamepadAvailable(pad); }
    bool gamepadDown(int pad, int button) { return IsGamepadButtonDown(pad, button); }
    bool gamepadPressed(int pad, int button) { return IsGamepadButtonPressed(pad, button); }
    float gamepadAxis(int pad, int axis) { return GetGamepadAxisMovement(pad, axis); }

    bool mouseDown(int button) { return IsMouseButtonDown(button); }
    float mouseWheel() { return GetMouseWheelMove(); }
    void mouseDelta(float &dx, float &dy)
    {
        const Vector2 d = GetMouseDelta();
        dx = d.x;
        dy = d.y;
    }
    void setCursorCaptured(bool captured)
    {
        if (captured) DisableCursor();
        else EnableCursor();
    }
}
