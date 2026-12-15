// Issue 101 A3.2: the SDL3 window (window, keyboard, gamepads, mouse) behind runtime/host_window.h. Callers keep
// raylib's numbers: keys are GLFW key codes (US layout positions), mapped to SDL scancodes (positions too); gamepad
// buttons and axes follow raylib's order; L2/R2 are pressed above raylib's threshold (trigger axis > 0.1 of -1..1).
#include "host_window_sdl.h"
#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace ps2x::host::sdl
{
namespace
{
constexpr int kPads = 4;
constexpr int kButtons = 18;   // raylib GAMEPAD_BUTTON_* 0..17

struct State
{
    SDL_Window *window = nullptr;
    bool quit = false;
    int presentMode = 0;          // host::PresentMode: On
    bool exclusive = false;       // the fullscreen window has its own display mode
    float refreshWanted = 0.0f;   // dw5xl.ini refresh=<Hz>, 0: auto
    std::array<bool, SDL_SCANCODE_COUNT> keys{}, previousKeys{}, repeated{};
    std::array<SDL_Gamepad *, kPads> pads{};
    std::array<std::array<bool, kButtons>, kPads> buttons{}, previousButtons{};
    float wheel = 0.0f, dx = 0.0f, dy = 0.0f;
    uint64_t startNs = 0, lastPollNs = 0;
    float frameSeconds = 0.0f;
    bool (*eventHook)(const void *) = nullptr;
};
State g;

bool sdlButton(SDL_Gamepad *pad, int button)
{
    auto trigger = [&](SDL_GamepadAxis axis) { return float(SDL_GetGamepadAxis(pad, axis)) / 32767.0f * 2.0f - 1.0f > 0.1f; };
    switch (button)
    {
    case 1: return SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_DPAD_UP);
    case 2: return SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_DPAD_RIGHT);
    case 3: return SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_DPAD_DOWN);
    case 4: return SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_DPAD_LEFT);
    case 5: return SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_NORTH);
    case 6: return SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_EAST);
    case 7: return SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_SOUTH);
    case 8: return SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_WEST);
    case 9: return SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER);
    case 10: return trigger(SDL_GAMEPAD_AXIS_LEFT_TRIGGER);
    case 11: return SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER);
    case 12: return trigger(SDL_GAMEPAD_AXIS_RIGHT_TRIGGER);
    case 13: return SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_BACK);
    case 14: return SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_GUIDE);
    case 15: return SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_START);
    case 16: return SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_LEFT_STICK);
    case 17: return SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_RIGHT_STICK);
    default: return false;
    }
}

void addPad(SDL_JoystickID id)
{
    for (SDL_Gamepad *p : g.pads)
        if (p && SDL_GetGamepadID(p) == id) return;
    for (auto &slot : g.pads)
        if (!slot)
        {
            slot = SDL_OpenGamepad(id);
            if (slot) std::fprintf(stderr, "[window:sdl] gamepad: %s\n", SDL_GetGamepadName(slot));
            return;
        }
}

void removePad(SDL_JoystickID id)
{
    for (auto &slot : g.pads)
        if (slot && SDL_GetGamepadID(slot) == id)
        {
            SDL_CloseGamepad(slot);
            slot = nullptr;
        }
}
} // namespace

int scancodeForKey(int key)
{
    if (key >= 'A' && key <= 'Z') return SDL_SCANCODE_A + (key - 'A');
    if (key >= '1' && key <= '9') return SDL_SCANCODE_1 + (key - '1');
    if (key >= 290 && key <= 301) return SDL_SCANCODE_F1 + (key - 290);   // F1..F12
    if (key >= 321 && key <= 329) return SDL_SCANCODE_KP_1 + (key - 321); // keypad 1..9
    switch (key)
    {
    case '0': return SDL_SCANCODE_0;
    case 32: return SDL_SCANCODE_SPACE;
    case 39: return SDL_SCANCODE_APOSTROPHE;
    case 44: return SDL_SCANCODE_COMMA;
    case 45: return SDL_SCANCODE_MINUS;
    case 46: return SDL_SCANCODE_PERIOD;
    case 47: return SDL_SCANCODE_SLASH;
    case 59: return SDL_SCANCODE_SEMICOLON;
    case 61: return SDL_SCANCODE_EQUALS;
    case 91: return SDL_SCANCODE_LEFTBRACKET;
    case 92: return SDL_SCANCODE_BACKSLASH;
    case 93: return SDL_SCANCODE_RIGHTBRACKET;
    case 96: return SDL_SCANCODE_GRAVE;
    case 256: return SDL_SCANCODE_ESCAPE;
    case 257: return SDL_SCANCODE_RETURN;
    case 258: return SDL_SCANCODE_TAB;
    case 259: return SDL_SCANCODE_BACKSPACE;
    case 260: return SDL_SCANCODE_INSERT;
    case 261: return SDL_SCANCODE_DELETE;
    case 262: return SDL_SCANCODE_RIGHT;
    case 263: return SDL_SCANCODE_LEFT;
    case 264: return SDL_SCANCODE_DOWN;
    case 265: return SDL_SCANCODE_UP;
    case 266: return SDL_SCANCODE_PAGEUP;
    case 267: return SDL_SCANCODE_PAGEDOWN;
    case 268: return SDL_SCANCODE_HOME;
    case 269: return SDL_SCANCODE_END;
    case 280: return SDL_SCANCODE_CAPSLOCK;
    case 281: return SDL_SCANCODE_SCROLLLOCK;
    case 282: return SDL_SCANCODE_NUMLOCKCLEAR;
    case 283: return SDL_SCANCODE_PRINTSCREEN;
    case 284: return SDL_SCANCODE_PAUSE;
    case 320: return SDL_SCANCODE_KP_0;
    case 330: return SDL_SCANCODE_KP_PERIOD;
    case 331: return SDL_SCANCODE_KP_DIVIDE;
    case 332: return SDL_SCANCODE_KP_MULTIPLY;
    case 333: return SDL_SCANCODE_KP_MINUS;
    case 334: return SDL_SCANCODE_KP_PLUS;
    case 335: return SDL_SCANCODE_KP_ENTER;
    case 336: return SDL_SCANCODE_KP_EQUALS;
    case 340: return SDL_SCANCODE_LSHIFT;
    case 341: return SDL_SCANCODE_LCTRL;
    case 342: return SDL_SCANCODE_LALT;
    case 343: return SDL_SCANCODE_LGUI;
    case 344: return SDL_SCANCODE_RSHIFT;
    case 345: return SDL_SCANCODE_RCTRL;
    case 346: return SDL_SCANCODE_RALT;
    case 347: return SDL_SCANCODE_RGUI;
    case 348: return SDL_SCANCODE_APPLICATION;
    default: return 0;
    }
}

bool open(const char *title, int width, int height, bool hiddenWindow)
{
    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD))
    {
        std::fprintf(stderr, "[window:sdl] SDL_Init failed: %s\n", SDL_GetError());
        return false;
    }
    SDL_WindowFlags flags = SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY;
    if (hiddenWindow) flags |= SDL_WINDOW_HIDDEN;
    g.window = SDL_CreateWindow(title, width, height, flags);
    if (!g.window)
    {
        std::fprintf(stderr, "[window:sdl] SDL_CreateWindow failed: %s\n", SDL_GetError());
        SDL_Quit();
        return false;
    }
    g.startNs = g.lastPollNs = SDL_GetTicksNS();
    int count = 0;
    if (SDL_JoystickID *ids = SDL_GetGamepads(&count))
    {
        for (int i = 0; i < count; ++i) addPad(ids[i]);
        SDL_free(ids);
    }
    std::fprintf(stderr, "[window:sdl] SDL %d.%d.%d window %dx%d (%s)\n", SDL_MAJOR_VERSION, SDL_MINOR_VERSION,
                 SDL_MICRO_VERSION, width, height, SDL_GetCurrentVideoDriver());
    return true;
}

void close()
{
    if (!g.window) return;
    for (auto &p : g.pads)
        if (p) { SDL_CloseGamepad(p); p = nullptr; }
    if (g.window) SDL_DestroyWindow(g.window);
    g.window = nullptr;
    SDL_Quit();
}

SDL_Window *window() { return g.window; }

void pollEvents()
{
    g.previousKeys = g.keys;
    g.previousButtons = g.buttons;
    g.repeated.fill(false);
    g.wheel = g.dx = g.dy = 0.0f;
    SDL_Event e;
    while (SDL_PollEvent(&e))
    {
        if (g.eventHook) g.eventHook(&e);
        switch (e.type)
        {
        case SDL_EVENT_QUIT:
        case SDL_EVENT_WINDOW_CLOSE_REQUESTED: g.quit = true; break;
        case SDL_EVENT_KEY_DOWN:
            if (e.key.repeat && e.key.scancode < SDL_SCANCODE_COUNT) g.repeated[e.key.scancode] = true;
            break;
        case SDL_EVENT_GAMEPAD_ADDED: addPad(e.gdevice.which); break;
        case SDL_EVENT_GAMEPAD_REMOVED: removePad(e.gdevice.which); break;
        case SDL_EVENT_MOUSE_WHEEL: g.wheel += e.wheel.y; break;
        case SDL_EVENT_MOUSE_MOTION: g.dx += e.motion.xrel; g.dy += e.motion.yrel; break;
        default: break;
        }
    }
    int count = 0;
    const bool *state = SDL_GetKeyboardState(&count);
    for (int i = 0; i < SDL_SCANCODE_COUNT; ++i) g.keys[size_t(i)] = i < count && state[i];
    for (int p = 0; p < kPads; ++p)
        for (int b = 0; b < kButtons; ++b) g.buttons[size_t(p)][size_t(b)] = g.pads[size_t(p)] && sdlButton(g.pads[size_t(p)], b);
    const uint64_t now = SDL_GetTicksNS();
    g.frameSeconds = float(double(now - g.lastPollNs) * 1e-9);
    g.lastPollNs = now;
}

bool closeRequested() { return g.quit; }
void setEventHook(bool (*hook)(const void *)) { g.eventHook = hook; }

bool hidden() { return !g.window || (SDL_GetWindowFlags(g.window) & SDL_WINDOW_HIDDEN); }
bool focused() { return g.window && (SDL_GetWindowFlags(g.window) & SDL_WINDOW_INPUT_FOCUS); }
bool maximized() { return g.window && (SDL_GetWindowFlags(g.window) & SDL_WINDOW_MAXIMIZED); }
bool borderless() { return g.window && (SDL_GetWindowFlags(g.window) & SDL_WINDOW_FULLSCREEN); }
void toggleBorderless() { setDisplayMode(borderless() ? 0 : 1); }
bool vsync() { return g.presentMode != 1; }
void setVsync(bool on) { g.presentMode = on ? 0 : 1; }
int presentMode() { return g.presentMode; }
void setPresentMode(int mode) { g.presentMode = mode >= 0 && mode <= 2 ? mode : 0; }

float chooseRefresh(const float *rates, int count, float wanted)
{
    // a named rate: the closest one; else a rate within 0.5 % of a whole multiple of 59.94 Hz (the game's pictures
    // then each stay the same number of refreshes); else the highest
    float best = 0.0f;
    if (wanted > 0.0f)
    {
        for (int i = 0; i < count; ++i)
            if (best == 0.0f || std::fabs(rates[i] - wanted) < std::fabs(best - wanted)) best = rates[i];
        return best;
    }
    // among those, the most refreshes per picture first, then the rate nearest the exact multiple (59.94 before 60:
    // at 60.00 Hz one picture in about 1000 is shown twice, a small hitch every 17 seconds)
    float bestK = 0.0f, bestOff = 0.0f;
    for (int i = 0; i < count; ++i)
    {
        const float k = std::round(rates[i] / 59.94f), off = std::fabs(rates[i] - k * 59.94f);
        if (k < 1.0f || off > 0.005f * rates[i]) continue;
        if (k > bestK || (k == bestK && off < bestOff)) { best = rates[i]; bestK = k; bestOff = off; }
    }
    if (best == 0.0f)
        for (int i = 0; i < count; ++i) best = std::max(best, rates[i]);
    return best;
}

int displayMode() { return !borderless() ? 0 : g.exclusive ? 2 : 1; }
void setDisplayMode(int mode)
{
    if (!g.window) return;
    if (mode == 2)
    {
        const SDL_DisplayID display = SDL_GetDisplayForWindow(g.window);
        const SDL_DisplayMode *desktop = SDL_GetDesktopDisplayMode(display);
        int count = 0;
        SDL_DisplayMode **modes = SDL_GetFullscreenDisplayModes(display, &count);
        std::vector<float> rates;
        for (int i = 0; modes && i < count; ++i)
            if (desktop && modes[i]->w == desktop->w && modes[i]->h == desktop->h) rates.push_back(modes[i]->refresh_rate);
        float wanted = 0.0f;
        if (const char *env = std::getenv("PS2X_REFRESH"); env && *env) wanted = float(std::atof(env));
        else wanted = g.refreshWanted;
        const float rate = rates.empty() ? 0.0f : chooseRefresh(rates.data(), int(rates.size()), wanted);
        SDL_DisplayMode chosen{};
        const bool found = desktop && rate > 0.0f &&
                           SDL_GetClosestFullscreenDisplayMode(display, desktop->w, desktop->h, rate, true, &chosen);
        SDL_free(modes);
        if (!found || !SDL_SetWindowFullscreenMode(g.window, &chosen))
        {
            std::fprintf(stderr, "[window:sdl] exclusive fullscreen not available (%s): borderless\n", SDL_GetError());
            mode = 1;
        }
        else
        {
            g.exclusive = true;
            SDL_SetWindowFullscreen(g.window, true);
            SDL_SyncWindow(g.window);
            std::fprintf(stderr, "[window:sdl] exclusive fullscreen %dx%d at %.2f Hz (%s)\n", chosen.w, chosen.h,
                         chosen.refresh_rate, wanted > 0.0f ? "asked" : "auto: a multiple of 59.94 Hz");
            return;
        }
    }
    g.exclusive = false;
    SDL_SetWindowFullscreenMode(g.window, nullptr);   // the desktop's mode: borderless, like raylib's
    SDL_SetWindowFullscreen(g.window, mode == 1);
    SDL_SyncWindow(g.window);
}
void setExclusiveRefresh(double hz) { g.refreshWanted = hz > 0.0 ? float(hz) : 0.0f; }
double refreshRate()
{
    if (!g.window) return 0.0;
    const SDL_DisplayMode *mode = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(g.window));
    return mode ? double(mode->refresh_rate) : 0.0;
}
int renderWidth() { int w = 0, h = 0; if (g.window) SDL_GetWindowSizeInPixels(g.window, &w, &h); return w; }
int renderHeight() { int w = 0, h = 0; if (g.window) SDL_GetWindowSizeInPixels(g.window, &w, &h); return h; }
int screenWidth() { int w = 0, h = 0; if (g.window) SDL_GetWindowSize(g.window, &w, &h); return w; }
int screenHeight() { int w = 0, h = 0; if (g.window) SDL_GetWindowSize(g.window, &w, &h); return h; }
int monitorWidth()
{
    if (!g.window) return 0;
    const SDL_DisplayMode *mode = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(g.window));
    return mode ? mode->w : 0;
}
void position(int &x, int &y) { x = y = 0; if (g.window) SDL_GetWindowPosition(g.window, &x, &y); }
void setSize(int width, int height) { if (g.window) SDL_SetWindowSize(g.window, width, height); }
void setPosition(int x, int y) { if (g.window) SDL_SetWindowPosition(g.window, x, y); }
void *nativeHandle()
{
    if (!g.window) return nullptr;
    return SDL_GetPointerProperty(SDL_GetWindowProperties(g.window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr);
}
double time() { return double(SDL_GetTicksNS() - g.startNs) * 1e-9; }
float frameTime() { return g.frameSeconds; }

bool keyDown(int key)
{
    const int s = scancodeForKey(key);
    return s > 0 && g.keys[size_t(s)];
}
bool keyPressed(int key)
{
    const int s = scancodeForKey(key);
    return s > 0 && g.keys[size_t(s)] && !g.previousKeys[size_t(s)];
}
bool keyPressedRepeat(int key)
{
    const int s = scancodeForKey(key);
    return s > 0 && g.repeated[size_t(s)];
}

bool gamepadAvailable(int pad) { return pad >= 0 && pad < kPads && g.pads[size_t(pad)]; }
bool gamepadDown(int pad, int button)
{
    return gamepadAvailable(pad) && button >= 0 && button < kButtons && g.buttons[size_t(pad)][size_t(button)];
}
bool gamepadPressed(int pad, int button)
{
    return gamepadDown(pad, button) && !g.previousButtons[size_t(pad)][size_t(button)];
}
float gamepadAxis(int pad, int axis)
{
    if (!gamepadAvailable(pad) || axis < 0 || axis > 5) return axis >= 4 ? -1.0f : 0.0f;
    const float v = float(SDL_GetGamepadAxis(g.pads[size_t(pad)], SDL_GamepadAxis(axis))) / 32767.0f;
    // raylib (GLFW): sticks -1..1, triggers -1 (released) .. 1
    return axis >= 4 ? v * 2.0f - 1.0f : (v < -1.0f ? -1.0f : v);
}

bool mouseDown(int button)
{
    const SDL_MouseButtonFlags b = SDL_GetMouseState(nullptr, nullptr);
    switch (button)
    {
    case 0: return b & SDL_BUTTON_LMASK;
    case 1: return b & SDL_BUTTON_RMASK;
    case 2: return b & SDL_BUTTON_MMASK;
    default: return false;
    }
}
float mouseWheel() { return g.wheel; }
void mouseDelta(float &dx, float &dy) { dx = g.dx; dy = g.dy; }
void setCursorCaptured(bool captured) { if (g.window) SDL_SetWindowRelativeMouseMode(g.window, captured); }
}
