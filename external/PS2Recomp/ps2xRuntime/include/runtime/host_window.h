#pragma once
// Issue 101 A3.1: what the port asks of its window, in one place, so the window behind it can change (raylib's
// OpenGL window today, an SDL3 window with a Vulkan swapchain next). Keys, gamepad buttons, axes and mouse buttons
// use raylib's numbers (KEY_*, GAMEPAD_*, MOUSE_BUTTON_*): key bindings saved in dw5xl.ini keep their meaning, and
// another window maps them with a table.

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
    bool vsync();
    void setVsync(bool on);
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
}
