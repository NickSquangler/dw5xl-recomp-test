#pragma once
// Issue 023 step 3S: the PC SETTINGS screen's state, shared by the game-thread hooks (dw5xl_pc_settings.cpp: the
// game's SCREEN ADJUST routine drives it in the Options menu) and the window thread (the doors during play, the rows,
// applying and saving the values).
#include <cstdint>

namespace dw5xl::pcsettings {
// PC SETTINGS is a menu of four pages. Rows: VSYNC (ON, OFF), RESOLUTION (NATIVE, 1080P, 1440P, 4K, PS2: the size the
// fork's renderer draws at, issue 101 M1; NATIVE = the screen's picture area), ANTI-ALIASING (OFF, 2x, 4x, 8x, 16x),
// DISPLAY (WINDOW, FULLSCREEN), SHOW FPS (ON, OFF), ASPECT RATIO (4:3, 16:9, 21:9), FIELD OF VIEW (80 %..130 % in 5 % steps),
// UPSCALER (ON, OFF: NVIDIA Image Scaling to the window), C1 SPEED (100 %..200 %) and RUN SPEED (100 %..150 %) in 5 % steps (the players' characters,
// dw5xl_player_speed.h), NEW RENDERER (ON, OFF: characters drawn by the fork's native renderer, issue 101),
// SHADING (ON, OFF: that renderer lights them per pixel, issue 101 phase 2), SHADOW QUALITY (OFF, LOW, MEDIUM, HIGH,
// ULTRA: real-time shadows, LOW one map near the characters, MEDIUM and up cascades, issue 106), OCCLUSION (ON, OFF: ambient occlusion), BOUNCE LIGHT (ON, OFF: screen-space global
// illumination), WORLD (ON, OFF: the terrain and buildings drawn by that renderer too, issue 101 phase 3),
// FILTERING (OFF, 2x, 4x, 8x, 16x: that renderer's texture filtering, mip levels and anisotropic, issue 101 M2),
// SPECULAR (ON, OFF: highlights on characters' textures that have a shine map; needs SHADING), DRAW DISTANCE (NORMAL, FAR:
// the game draws its near layer farther, issue 101 M4, dw5xl_draw_distance.h), SMOOTHING (OFF, SMAA, TAA: that renderer smooths the 3D scene's edges before the HUD, issue 101 M3, dw5xl.ini anti_aliasing;
// needs NEW RENDERER), DEFAULT (its page only). Values are indices into those lists.
enum Row { RowVsync, RowScale, RowAntiAliasing, RowDisplay, RowShowFps, RowAspect, RowFov, RowUpscaler, RowC1Speed, RowRunSpeed,
           RowNewRenderer, RowLighting, RowShadows, RowOcclusion, RowBounce, RowWorld, RowFilter, RowSpecular, RowDrawDistance, RowSmaa,
           RowShadowAngle, RowBloom, RowEffectLights, RowSky, RowRayTracing, RowCamera, RowParallax, RowStageGround, RowHdr, RowHdrBrightness, RowHdrOutput, RowDefault };   // STAGE GROUND (issue 133): GAME, FULL   // GROUND DEPTH (issue 126): ON, OFF   // CAMERA (issue 124): FREE, FOLLOW   // EFFECT LIGHTS (issue 112): OFF, LIGHTS, NEW FIRE
   // RAY TRACING (issue 116): ON, OFF (shadows, occlusion, bounce light and the effect lights' shadows traced; needs a GPU with ray tracing)
   // SKY (issue 114): GAME, NEW (a moving sky with clouds, sun or moon, light shafts and a lens flare)
   // SHADOW ANGLE (issue 110 step 2): GAME, 45, 60 (degrees); BLOOM (issue 111): OFF, LOW, MEDIUM, HIGH
constexpr int kRows = RowDefault + 1, kLabelRows = RowDefault, kFovValues = 11, kFovDefault = 4;
constexpr int kHdrBrightValues = 16, kHdrBrightDefault = 5;   // issue 148: HDR BRIGHTNESS 50 %..200 % in 10 % steps, 100 %
inline int hdrBrightPercent(int index) { return 50 + index * 10; }
constexpr int kC1Values = 21, kC1Default = 5, kRunValues = 11, kRunDefault = 4;   // 125 %, 120 %
inline int speedPercent(int index) { return 100 + index * 5; }
enum Page { PageMenu, PageGraphics, PageDisplay, PageGameplay, PageRenderer };
constexpr int kPageRows = 12, kMenuChoices = 4;
// A page lists its rows up to DEFAULT; the rest repeats DEFAULT and is not shown.
// RENDERER: the fork's native renderer (issue 101)
constexpr Row kPages[kMenuChoices][kPageRows] = {{RowScale, RowSmaa, RowBloom, RowSky, RowHdr, RowHdrBrightness, RowFilter, RowFov, RowDrawDistance, RowDefault, RowDefault, RowDefault},   // LIGHTING, HDR BRIGHTNESS (issue 148)   // ANTI-ALIASING (the old renderer's super-sampling) is no row (owner 2026-12-18)   // UPSCALER too (owner 2026-12-17)   // owner 2026-12-17: GROUND and STAGE GROUND are no rows any more (dw5xl.ini ground= / stage_ground= still read)
                                                 {RowDisplay, RowAspect, RowVsync, RowShowFps, RowHdrOutput, RowDefault, RowDefault, RowDefault, RowDefault, RowDefault, RowDefault, RowDefault},
                                                 {RowC1Speed, RowRunSpeed, RowCamera, RowDefault, RowDefault, RowDefault, RowDefault, RowDefault, RowDefault, RowDefault, RowDefault, RowDefault},
                                                 {RowSpecular, RowShadows, RowShadowAngle, RowOcclusion, RowBounce, RowEffectLights, RowRayTracing, RowDefault, RowDefault, RowDefault, RowDefault, RowDefault}};   // NEW RENDERER and SHADING are no rows: always on (owner 2026-12-18)   // WORLD is no row: always on with NEW RENDERER (owner 2026-12-17)
constexpr int pageRows(int page)
{
    int n = 0;
    while (n < kPageRows && kPages[page - 1][n] != RowDefault) ++n;
    return n + 1;
}
static_assert(pageRows(PageGraphics) == 10 && pageRows(PageDisplay) == 6 && pageRows(PageGameplay) == 4 &&
              pageRows(PageRenderer) == 8);
static_assert(kRunValues <= kC1Values, "RUN SPEED uses the C1 SPEED value pictures");
// defaults (vsync off for now; 2x with the UPSCALER, 16:9)
struct Values { int vsync = 1, resolution = 0, antiAliasing = 0, display = 0, showFps = 1, aspect = 1, fov = kFovDefault, upscaler = 0,
                c1Speed = kC1Default, runSpeed = kRunDefault, newRenderer = 0, lighting = 0, shadows = 2, occlusion = 0, bounce = 0, world = 0, filter = 3, specular = 0, drawDistance = 0,
                smaa = 0, shadowAngle = 1, bloom = 0, effectLights = 0, sky = 0, rayTracing = 1, camera = 0, parallax = 1, stageGround = 0,
                hdr = 0, hdrBrightness = kHdrBrightDefault, hdrOutput = 0; };   // HDR OUTPUT (issue 148 M3): 0 AUTO, 1 OFF   // issue 148: LIGHTING GAME until the owner has looked (0 GAME, 1 HDR)   // owner 2026-12-17: the floor materials are the default (parallax 1 = MODERN)   // GROUND GAME until the owner has looked (issue 131; parallax: 0 GAME, 1 MODERN)   // STAGE GROUND GAME until the owner has looked (issue 133)   // GROUND DEPTH OFF until the owner has looked (issue 126)   // CAMERA FREE (issue 124, owner 2026-12-16)   // SKY GAME until the owner has looked (issue 114)
   // RAY TRACING OFF (index 1) until the owner has looked (issue 116)
   // EFFECT LIGHTS OFF until the owner has looked (issue 112)
   // BLOOM OFF until the owner has looked (issue 111)   // SHADOW ANGLE index: 0 GAME, 1 45 (default), 2 60   // SMOOTHING (index = Scene::antiAliasing: OFF, SMAA, TAA) OFF until the owner chooses
   // the new renderer OFF until it is verified
// Options: opened from the game's Options menu (the game runs the screen). InPlay: opened with Esc or Back held
// during play; the game is paused and its input blocked, the window thread runs the screen.
enum class Mode { Closed, Options, InPlay };
struct Snapshot {
    Mode mode = Mode::Closed;
    bool needsInit = false, changed = false;
    int page = PageMenu;
    int row = 0;                                       // on the page: a choice in the menu, an index into kPages otherwise
    Values values;
    uint64_t version = 0;
};
enum class Input { Up, Down, Left, Right, Default, Enter, Leave };
void setOpen(bool open);                // game thread: the Options menu's screen opens / closes
bool isOpen();                          // the Options menu's screen is open (the game hooks act only then)
bool input(Input in);                   // true when the row or a value changed (the game's menus sound only then)
Snapshot snapshot();
void setValues(const Values &values);   // window thread: the current settings when the screen opens
void clearChanged();                    // window thread: after applying and saving
// Window thread, every frame (the overlay's check): the doors and the in-play input; true while the screen is shown.
// allowOpen is false while another host window (the disc prompt) is up.
bool frame(bool allowOpen);
// Window thread, inside the overlay's imgui frame: draws the screen over the game.
void drawOverlay();
}
