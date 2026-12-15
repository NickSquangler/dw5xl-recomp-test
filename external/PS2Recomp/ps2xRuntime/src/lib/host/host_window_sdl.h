#pragma once
// Issue 101 A3.2: the SDL3 window behind runtime/host_window.h (built with PS2X_HAS_SDL_WINDOW). Same functions,
// raylib's key, button and axis numbers in, mapped to SDL's.
#include <cstdint>

struct SDL_Window;

namespace ps2x::host::sdl
{
    bool open(const char *title, int width, int height, bool hidden);
    void close();
    SDL_Window *window();
    void pollEvents();
    bool closeRequested();
    // Issue 101 A3.4: every event also goes here first (ImGui), when set
    void setEventHook(bool (*hook)(const void *sdlEvent));

    bool hidden();
    bool focused();
    bool maximized();
    bool borderless();
    void toggleBorderless();
    bool vsync();
    void setVsync(bool on);
    int presentMode();            // host::PresentMode
    void setPresentMode(int mode);
    int displayMode();            // host::DisplayMode
    void setDisplayMode(int mode);
    double refreshRate();
    void setExclusiveRefresh(double hz);
    // the exclusive mode's refresh: the mode list's rates at the desktop size -> the one chosen (tests)
    float chooseRefresh(const float *rates, int count, float wanted);
    int renderWidth(), renderHeight();
    int screenWidth(), screenHeight();
    int monitorWidth();
    void position(int &x, int &y);
    void setSize(int width, int height);
    void setPosition(int x, int y);
    void *nativeHandle();
    double time();
    float frameTime();
    bool keyDown(int key);
    bool keyPressed(int key);
    bool keyPressedRepeat(int key);
    bool gamepadAvailable(int pad);
    bool gamepadDown(int pad, int button);
    bool gamepadPressed(int pad, int button);
    float gamepadAxis(int pad, int axis);
    bool mouseDown(int button);
    float mouseWheel();
    void mouseDelta(float &dx, float &dy);
    void setCursorCaptured(bool captured);

    // raylib's key number (KEY_*, GLFW's) -> SDL scancode, 0 when it has none (tests: host_window_keys)
    int scancodeForKey(int key);
}
