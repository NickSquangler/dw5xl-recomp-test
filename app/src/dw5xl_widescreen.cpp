// Issue 047: widescreen. Native overrides around the game's camera, view volume and 2D queue; see dw5xl_widescreen.h.
#include "runtime/native/native_scene.h"
#include "dw5xl_widescreen.h"
#include "dw5xl_region.h"
#include "dw5xl_gif_squeeze.h"
#include "dw5xl_camera_orbit.h"
#include "runtime/host_input.h"
#include "game_overrides.h"
#include "ps2_runtime_macros.h"
#include "runtime/ps2_settings.h"
#include "runtime/ps2_device_queue.h"
#include "runtime/gs/ps2_gif_arbiter.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {
using dw5xl::widescreen::Aspect;
using dw5xl::region::Addr;
// PAL addresses; dw5xl_region.h gives the running release's.
constexpr Addr kCamera{0x001469D0u};        // rebuilds one camera's matrices
constexpr Addr kViewAngle{0x001474E0u};     // the view angle for the view volume FUN_00198880, its only caller
constexpr Addr kScene{0x001C4320u};         // draws one battle picture: 3D, then FUN_0013ED70, HUD, fades
constexpr Addr k2dStart{0x0013ED70u}, kFades{0x001C8B70u};
constexpr Addr k2dStartReturn{0x001C4420u}, kFadesReturn{0x001C4438u};   // their calls in kScene
constexpr Addr kPause{0x001C51C0u};         // the battle's pause menu, a full-screen 2D screen with its own loop
constexpr Addr kBattleEnd{0x00141990u}, kBattleEndReturn{0x001C42A8u};   // its call when the battle loop ends
constexpr Addr kQueue{0x00113478u};         // adds a ready packet to the display list
// Each camera's matrices, 0x40 apart (written by kCamera).
constexpr Addr kViewport{0x004740E0u}, kProjection{0x004743E0u}, kScreen{0x00474560u};
constexpr Addr kGsRangeClip{0x00473F60u}, kWideClip{0x00473DE0u};
constexpr Addr kBufferIndex{0x70003F80u};   // which of the two display lists the game is writing
constexpr Addr kAllocate{0x0013EB70u}, kFree{0x0013EA50u};   // the game's heap: (alignment, size) and (block)
constexpr Addr kHeapRoot{0x0036B160u};      // its first block header: +4 next, +8 the block, +12 size; 0 = free block
constexpr uint32_t kCopyBytes = 128u * 1024u;    // room for one picture's HUD packets
constexpr uint32_t kCopiesHeader = 64u;          // the block starts with kCopiesMark, so a loaded state's block is found
constexpr char kCopiesMark[8] = {'D', 'W', '5', 'W', 'I', 'D', 'E', '1'};
constexpr int kCameras = 6;
constexpr Addr kCameraAngles{0x004737B8u};  // two floats averaged to the view angle in degrees, 0x100 per camera
constexpr Addr kStageObjectCheck{0x0019C140u}, kDrawCharacter{0x001A8210u};   // DW5XL-DEBUG: what PS2X_WIDESCREEN_TRACE counts
constexpr Addr kMathConstants[2] = {{0x00330180u}, {0x003301D8u}};                  // DW5XL-DEBUG: the view must not change these

constexpr float kFactors[dw5xl::widescreen::kAspects] = {1.0f, 0.75f, 0.5625f};
constexpr float kShapes[dw5xl::widescreen::kAspects] = {4.0f / 3.0f, 16.0f / 9.0f, 21.0f / 9.0f};

std::atomic<int> g_aspect{dw5xl::widescreen::Aspect4x3}, g_fov{dw5xl::widescreen::kFovDefault};
PS2Runtime *g_runtime = nullptr;
PS2Runtime::RecompiledFunction originalCamera, originalViewAngle, originalScene, original2dStart, originalFades, originalPause, originalBattleEnd, originalQueue, allocate, release;
bool g_scene = false;                            // inside the battle loop: 3D is widened and the picture is wide
bool g_hud = false;                              // from the game's 2D start to its fades
int g_lastCamera = -1;   // issue 101 A2: the camera rebuilt last
int g_sceneAspect = dw5xl::widescreen::Aspect4x3, g_sceneFov = dw5xl::widescreen::kFovDefault;   // the settings of the picture being drawn
uint32_t g_copies = 0;                           // a game heap block for the squeezed copies; two lists; battle long
bool g_searchCopies = false;                     // a state was loaded: its heap may hold a block of ours
uint32_t g_used = 0;
uint64_t g_stateLoads = 0;
bool g_loggedCamera = false, g_loggedFull = false, g_loggedMemory = false;
// DW5XL-DEBUG: PS2X_WIDESCREEN_TRACE logs each battle picture: stage objects and characters drawn, camera 0's view.
bool g_trace = false;
PS2Runtime::RecompiledFunction originalStageObjectCheck, originalDrawCharacter;
int g_stageObjects = 0, g_characters = 0;
float g_gameAngle = 0.0f, g_builtAngle = 0.0f, g_yScale = 0.0f, g_volumeAngle = 0.0f;

void scaleX(uint8_t *matrix, float factor)
{
    for (int column = 0; column < 4; ++column) {
        float value;
        std::memcpy(&value, matrix + column * 16, 4);
        value *= factor;
        std::memcpy(matrix + column * 16, &value, 4);
    }
}
float readFloat(const uint8_t *at) { float value; std::memcpy(&value, at, 4); return value; }
uint32_t readWord(const uint8_t *ram, uint32_t address) { uint32_t value; std::memcpy(&value, ram + address, 4); return value; }

void widen(uint8_t *ram, int camera, float factor)
{
    const uint32_t offset = uint32_t(camera) * 0x40u;
    uint8_t *projection = ram + kProjection + offset, *screen = ram + kScreen + offset;
    // For the log: the matrix also holds the camera's turn, so take the x row's largest value.
    int largest = 0;
    for (int column = 1; column < 4; ++column)
        if (std::fabs(readFloat(projection + column * 16)) > std::fabs(readFloat(projection + largest * 16))) largest = column;
    const float wasX = readFloat(projection + largest * 16), y = readFloat(projection + largest * 16 + 4);
    scaleX(projection, factor);
    // screen = viewport * projection: only the viewport's scale part narrows, not its centre.
    const float centreX = readFloat(ram + kViewport + offset + 0x30);
    for (int column = 0; column < 4; ++column) {
        const float x = readFloat(screen + column * 16), w = readFloat(screen + column * 16 + 12);
        const float narrowed = factor * (x - centreX * w) + centreX * w;
        std::memcpy(screen + column * 16, &narrowed, 4);
    }
    scaleX(ram + kGsRangeClip + offset, factor);
    scaleX(ram + kWideClip + offset, factor);
    if (camera == 0 && !g_loggedCamera) {
        g_loggedCamera = true;
        std::fprintf(stderr, "[widescreen] cam=0 x=%.6f was=%.6f y=%.6f was=%.6f\n", readFloat(projection + largest * 16), wasX,
                     readFloat(projection + largest * 16 + 4), y);
    }
}

// The player's FOV: the battle camera and the two-player cameras. Cut-scene (4) and other cameras keep Koei's framing.
bool usesFov(int cam) { return g_scene && g_sceneFov != dw5xl::widescreen::kFovDefault && cam >= 0 && cam <= 2; }

// Issue 115: the right stick and the mouse turn camera 0 around the point it looks at, in single-player battle
// (dw5xl_camera_orbit.h). The turn is an offset kept here and added to the game's own camera each time its matrices
// are built; the game's camera block is put back afterwards, so its own camera code (the follow, L1's snap behind)
// goes on unchanged. L1 clears the offset.
dw5xl::camera::Offset g_orbit;
// Issue 124: the free camera (its own direction around the player) and the angles of the picture it built, which the
// game's camera-angle getter hands to the movement code (left stick relative to this camera)
dw5xl::camera::Free g_free;
float g_pictureAngles[2] = {};
bool g_pictureValid = false;
PS2Runtime::RecompiledFunction originalCameraAngles;
uint64_t g_scenes = 0, g_otherCameraScene = 0;       // two-player battles build cameras 1 and 2
constexpr uint16_t kPadL1 = 0x0400u;
// Camera 0's block (PAL 0x473720, US 0x471E20; 0x100 per camera): +0x20 pitch, +0x24 yaw, +0x30 eye, +0x40 target.
// It starts 0x98 before the angle data the US table already moves.
uint8_t *cameraBlock(uint8_t *ram) { return ram + uint32_t(kCameraAngles) - 0x98u; }
struct SavedCamera { uint8_t bytes[0x30]; bool saved = false; };

// Issue 134: camera 0's block keeps the picture's eye and angles (the orbit's) for the picture's whole 3D part, not
// only while the matrices are rebuilt: the game picks what it draws from the block too (FUN_00198F60 US: the ground
// cells to test are the box around the view's far corners, from the rebuilt matrices, and the block's eye; with the
// game's own eye back in place, looking back towards it left the ground near the player untested: a hole). The game's
// own values go back when the 2D part starts (FUN_0013ED70), when the picture ends, before the next rebuild, at the
// pause menu and at the battle's end, so the game's camera logic runs on its own values as before. If something wrote
// the block meanwhile, its write is kept (counted in g_keptOverwritten).
struct KeptCamera { SavedCamera game; uint8_t picture[0x30]; bool active = false; };
KeptCamera g_kept;
uint64_t g_keptOverwritten = 0;   // DW5XL-DEBUG: PS2X_WIDESCREEN_TRACE reports it

void restoreGameCamera(uint8_t *ram)
{
    if (!g_kept.active) return;
    g_kept.active = false;
    uint8_t *block = cameraBlock(ram) + 0x20;
    if (std::memcmp(block, g_kept.picture, sizeof(g_kept.picture)) == 0)
        std::memcpy(block, g_kept.game.bytes, sizeof(g_kept.game.bytes));
    else
        ++g_keptOverwritten;
}

SavedCamera orbitCamera(uint8_t *ram)
{
    using Clock = std::chrono::steady_clock;
    static Clock::time_point s_last{};
    SavedCamera saved;
    const Clock::time_point now = Clock::now();
    const float seconds = s_last == Clock::time_point{} ? 0.0f : std::chrono::duration<float>(now - s_last).count();
    s_last = now;
    const dw5xl::camera::Settings settings = dw5xl::camera::settings();
    float sx = 0.0f, sy = 0.0f;
    uint16_t pressed = 0;
    ps2_host_input::padSample(sx, sy, pressed);
    const ps2_host_input::MouseLook mouse = ps2_host_input::takeMouseLook();
    if (g_trace) {                                        // DW5XL-DEBUG issue 115: the block against the look-at formula
        static unsigned s_calls = 0;
        if (s_calls++ % 600 == 0) {
            const uint8_t *b = cameraBlock(ram);
            float f[64];
            std::memcpy(f, b, sizeof(f));
            const float dx = f[16] - f[12], dy = f[17] - f[13], dz = f[18] - f[14];
            std::fprintf(stderr, "[camera:block] angles=%.4f,%.4f,%.4f lookat=%.4f,%.4f dist=%.1f\n", f[8], f[9], f[10],
                         -std::atan2(dy, std::sqrt(dx * dx + dz * dz)), std::atan2(dx, dz), std::sqrt(dx * dx + dy * dy + dz * dz));
            for (int row = 0; row < 16; ++row)
                std::fprintf(stderr, "[camera:block] +%02X %.3f %.3f %.3f %.3f\n", row * 16, f[row * 4], f[row * 4 + 1], f[row * 4 + 2], f[row * 4 + 3]);
        }
    }
    g_pictureValid = false;
    if (!settings.enabled || (g_otherCameraScene && g_scenes - g_otherCameraScene < 3)) { g_orbit.clear(); g_free.reset(); return saved; }
    const bool l1 = (pressed & kPadL1) != 0;
    if (!settings.free && l1) { g_orbit.clear(); return saved; }
    float yaw = 0.0f, pitch = 0.0f;
    dw5xl::camera::turn(settings, sx, sy, mouse.yawRadians, mouse.pitchRadians, seconds, yaw, pitch);
    if (!settings.free) g_orbit.step(yaw, pitch);
    uint8_t *block = cameraBlock(ram);
    float eye[3], target[3], angles[2];
    std::memcpy(eye, block + 0x30, sizeof(eye));
    std::memcpy(target, block + 0x40, sizeof(target));
    if (!std::isfinite(eye[0] + eye[1] + eye[2] + target[0] + target[1] + target[2])) return saved;
    std::memcpy(saved.bytes, block + 0x20, sizeof(saved.bytes));
    // the pivot: the point the camera follows (+0x70, the player; the game's target +0x40 is a point 300 along the
    // line of sight towards it, found in the [camera:block] dumps 2026-12-16: +0x70 on that line, ~650 from the eye);
    // the target when +0x70 is not on the line of sight (cut scenes, other cameras)
    float pivot[3];
    std::memcpy(pivot, block + 0x70, sizeof(pivot));
    bool onLine;
    {
        const float tx = target[0] - eye[0], ty = target[1] - eye[1], tz = target[2] - eye[2];
        const float px = pivot[0] - eye[0], py = pivot[1] - eye[1], pz = pivot[2] - eye[2];
        const float lt = std::sqrt(tx * tx + ty * ty + tz * tz), lp = std::sqrt(px * px + py * py + pz * pz);
        onLine = std::isfinite(lp) && lp > 100.0f && lp < 5000.0f && lt > 1e-3f &&
                            (tx * px + ty * py + tz * pz) / (lt * lp) > 0.98f;
        if (!onLine) std::memcpy(pivot, target, sizeof(pivot));
    }
    float offsetYaw = g_orbit.yaw, offsetPitch = g_orbit.pitch;
    if (settings.free) {
        // issue 124: the game's own direction around the pivot this frame, then ours
        const float ox = eye[0] - pivot[0], oy = eye[1] - pivot[1], oz = eye[2] - pivot[2];
        const float gameAz = std::atan2(ox, oz), gameElev = std::atan2(std::fabs(oy), std::sqrt(ox * ox + oz * oz));
        g_free.update(!onLine, gameAz, gameElev, yaw, pitch, l1, std::min(seconds, 0.1f));
        if (!onLine) return saved;   // the game drives the camera: its own view, the free camera follows it
        offsetYaw = g_free.yawOffset(gameAz);
        offsetPitch = g_free.pitchOffset(gameElev);
    }
    if (!dw5xl::camera::orbit(eye, pivot, offsetYaw, offsetPitch, angles)) return saved;
    saved.saved = true;
    if (settings.free) {
        g_pictureAngles[0] = angles[0]; g_pictureAngles[1] = angles[1];
        g_pictureValid = true;
    }
    std::memcpy(block + 0x30, eye, sizeof(eye));
    std::memcpy(block + 0x20, angles, sizeof(angles));
    if (g_trace) std::fprintf(stderr, "[camera:orbit] free=%d az=%.4f elev=%.4f offset yaw=%.4f pitch=%.4f eye=%.1f,%.1f,%.1f pivot=%.1f,%.1f,%.1f\n",
                              int(settings.free), g_free.az, g_free.elev, offsetYaw, offsetPitch, eye[0], eye[1], eye[2], pivot[0], pivot[1], pivot[2]);   // DW5XL-DEBUG
    return saved;
}

// Issue 124: the game's getter of a camera's angles (FUN_00147340 US: copies block +0x20 pitch, yaw, roll to a1). The
// player's movement (FUN_001D12C0) turns the left stick by these, so with the free camera camera 0 answers with the
// angles of the picture it drew: up on the stick goes away from the camera. Billboards (FUN_001D3040) follow too.
void cameraAngles(uint8_t *ram, R5900Context *ctx, PS2Runtime *runtime)
{
    const uint32_t cam = getRegU32(ctx, 4), dest = getRegU32(ctx, 5);
    originalCameraAngles(ram, ctx, runtime);
    if (cam == 0 && g_scene && g_pictureValid && dest + 8u <= PS2_RAM_SIZE)
        std::memcpy(ram + dest, g_pictureAngles, sizeof(g_pictureAngles));
}

// Issue 123 step 1: the camera just rebuilt (as the picture will be drawn: FOV, aspect and the orbit included) goes to
// the native renderer in stream order, ahead of the frame's 3D draws; the frame record comes only at the frame's end.
void sendFrameCamera(const uint8_t *ram, PS2Runtime *runtime, int cam)
{
    if (!g_scene || cam < 0 || cam >= kCameras || !ps2x::native::Scene::drawNative()) return;
    static uint64_t s_seq = 0;
    GSGameFrame c;   // through the GS backend: recorded in GS recordings (v5), held by the frame queue
    c.id = ++s_seq;
    c.camera = cam;
    std::memcpy(c.screen, ram + kScreen + uint32_t(cam) * 0x40u, sizeof(c.screen));
    auto queue = [runtime, c] { runtime->gifArbiter().submitCall([runtime, c] { runtime->gs().frameCamera(c); }); };
    if (!ps2x::device::submitGsCall(runtime->memory(), queue))
        queue();
}

void camera(uint8_t *ram, R5900Context *ctx, PS2Runtime *runtime)
{
    const int cam = int(getRegU32(ctx, 4));
    g_lastCamera = cam;   // issue 101 A2: the camera a picture is drawn with
    if (cam == 1 || cam == 2) g_otherCameraScene = g_scenes;   // issue 115: two players
    if (cam == 0) restoreGameCamera(ram);   // issue 134: the orbit starts from the game's own camera
    const SavedCamera orbitSaved = cam == 0 && g_scene ? orbitCamera(ram) : SavedCamera{};   // issue 115
    const bool fov = usesFov(cam);
    float angles[2];
    uint8_t *angleData = ram + kCameraAngles + (cam >= 0 && cam < kCameras ? uint32_t(cam) * 0x100u : 0u);
    if (fov) {                                         // only while the matrices are built: the game's value stays
        std::memcpy(angles, angleData, sizeof(angles));
        const float wider[2] = {angles[0] * float(g_sceneFov) / 100.0f, angles[1] * float(g_sceneFov) / 100.0f};
        std::memcpy(angleData, wider, sizeof(wider));
    }
    originalCamera(ram, ctx, runtime);
    if (g_trace && cam == 0) {
        const float game0 = readFloat(angleData), game1 = readFloat(angleData + 4);
        g_builtAngle = (game0 + game1) * 0.5f;
        g_gameAngle = fov ? (readFloat(reinterpret_cast<const uint8_t *>(angles)) + readFloat(reinterpret_cast<const uint8_t *>(angles) + 4)) * 0.5f : g_builtAngle;
        g_yScale = 0.0f;                               // the y row's length: the camera's turn leaves it alone
        for (int column = 0; column < 3; ++column) {
            const float y = readFloat(ram + kProjection + column * 16 + 4);
            g_yScale += y * y;
        }
        g_yScale = std::sqrt(g_yScale);
    }
    if (fov) std::memcpy(angleData, angles, sizeof(angles));
    if (orbitSaved.saved) {   // issue 115; issue 134: kept until the picture's 3D part is done
        g_kept.game = orbitSaved;
        std::memcpy(g_kept.picture, cameraBlock(ram) + 0x20, sizeof(g_kept.picture));
        g_kept.active = true;
    }
    if (g_scene && g_sceneAspect != dw5xl::widescreen::Aspect4x3 && cam >= 0 && cam < kCameras)
        widen(ram, cam, kFactors[g_sceneAspect]);
    sendFrameCamera(ram, runtime, cam);   // issue 123 step 1
}

void viewAngle(uint8_t *ram, R5900Context *ctx, PS2Runtime *runtime)
{
    const int cam = int(getRegU32(ctx, 4));
    originalViewAngle(ram, ctx, runtime);
    if (usesFov(cam)) ctx->f[0] *= float(g_sceneFov) / 100.0f;
    if (g_trace && cam == 0) g_volumeAngle = ctx->f[0];
    if (g_scene && g_sceneAspect != dw5xl::widescreen::Aspect4x3)      // the wider half-angle, in x only
        ctx->f[0] = 2.0f * std::atan(std::tan(ctx->f[0] * 0.5f) / kFactors[g_sceneAspect]);
}

// The loaded game may be in a menu, and its heap is the state's. A loaded battle comes back with its next picture.
void afterStateLoad(PS2Runtime *runtime)
{
    if (runtime->stateLoadCount() == g_stateLoads) return;
    g_stateLoads = runtime->stateLoadCount();
    g_kept.active = false;   // issue 134: the loaded memory has its own camera
    g_scene = g_hud = false;
    g_copies = 0;
    g_searchCopies = true;
}

// Issue 101 A2: the battle picture just built, for the native renderer: its number and the camera that drew it (the
// last one rebuilt), its matrices as the game stores them.
void recordGameFrame(const uint8_t *ram, PS2Runtime *runtime)
{
    static uint64_t s_frame = 0;
    ps2x::native::Scene::GameFrame f;
    f.id = ++s_frame;
    const int cam = g_lastCamera >= 0 && g_lastCamera < kCameras ? g_lastCamera : 0;
    f.camera = cam;
    const uint32_t offset = uint32_t(cam) * 0x40u;
    std::memcpy(f.screen, ram + kScreen + offset, sizeof(f.screen));
    std::memcpy(f.projection, ram + kProjection + offset, sizeof(f.projection));
    std::memcpy(f.viewport, ram + kViewport + offset, sizeof(f.viewport));
    if (!ps2x::native::Scene::drawNative()) return;
    // In stream order: after every GS packet the game sent before this point (as the field scanout is queued).
    // Issue 103 step 1: through the GS backend (recorded in GS recordings, ends the renderer's collected frame).
    GSGameFrame g;
    g.id = f.id;
    g.camera = f.camera;
    std::memcpy(g.screen, f.screen, sizeof(g.screen));
    std::memcpy(g.projection, f.projection, sizeof(g.projection));
    std::memcpy(g.viewport, f.viewport, sizeof(g.viewport));
    auto queue = [runtime, g] { runtime->gifArbiter().submitCall([runtime, g] { runtime->gs().endGameFrame(g); }); };
    if (!ps2x::device::submitGsCall(runtime->memory(), queue))
        queue();
}

void scene(uint8_t *ram, R5900Context *ctx, PS2Runtime *runtime)
{
    afterStateLoad(runtime);
    g_scene = true;
    ++g_scenes;   // issue 115
    ps2_host_input::setGameplayActive(dw5xl::camera::settings().enabled);   // issue 115: the mouse may turn the camera
    const int aspect = g_aspect.load(std::memory_order_relaxed), fov = g_fov.load(std::memory_order_relaxed);
    if (aspect != g_sceneAspect || fov != g_sceneFov) {
        g_sceneAspect = aspect;
        g_sceneFov = fov;
        std::fprintf(stderr, "[widescreen] aspect=%s xscale=%.3f fov=%d\n", dw5xl::widescreen::kAspectNames[aspect], kFactors[aspect], fov);
    }
    originalScene(ram, ctx, runtime);
    restoreGameCamera(ram);          // issue 134
    recordGameFrame(ram, runtime);   // issue 101 A2
    if (g_trace) {
        std::fprintf(stderr, "[widescreen:picture] stage=%d characters=%d angle=%.4f built=%.4f volume=%.4f yscale=%.6f const=%08X,%08X keptOverwritten=%llu\n", g_stageObjects, g_characters,
                     g_gameAngle, g_builtAngle, g_volumeAngle, g_yScale, readWord(ram, kMathConstants[0]), readWord(ram, kMathConstants[1]),
                     static_cast<unsigned long long>(g_keptOverwritten));
        g_stageObjects = g_characters = 0;               // characters are chosen before the picture is drawn
    }
}

void stageObjectCheck(uint8_t *ram, R5900Context *ctx, PS2Runtime *runtime)
{
    originalStageObjectCheck(ram, ctx, runtime);
    if (getRegU32(ctx, 2)) ++g_stageObjects;
}

void drawCharacter(uint8_t *ram, R5900Context *ctx, PS2Runtime *runtime)
{
    ++g_characters;
    originalDrawCharacter(ram, ctx, runtime);
}

// Calls one of the game's heap functions with a private register context: the real caller sees nothing of it.
uint32_t callHeap(PS2Runtime::RecompiledFunction function, uint32_t a0, uint32_t a1, uint8_t *ram, const R5900Context *ctx, PS2Runtime *runtime)
{
    auto heapContext = *ctx;
    SET_GPR_U32(&heapContext, 4, a0);
    SET_GPR_U32(&heapContext, 5, a1);
    function(ram, &heapContext, runtime);
    return getRegU32(&heapContext, 2);
}

void findLoadedCopies(uint8_t *ram)
{
    g_searchCopies = false;
    uint32_t header = readWord(ram, kHeapRoot);
    for (int i = 0; header && header + 16 <= PS2_RAM_SIZE && i < 1000000; ++i, header = readWord(ram, header + 4)) {
        const uint32_t block = readWord(ram, header + 8);
        if (block && block + sizeof(kCopiesMark) <= PS2_RAM_SIZE && std::memcmp(ram + block, kCopiesMark, sizeof(kCopiesMark)) == 0) {
            g_copies = block;
            return;
        }
    }
}

void start2d(uint8_t *ram, R5900Context *ctx, PS2Runtime *runtime)
{
    restoreGameCamera(ram);   // issue 134: the 3D part is done
    if (getRegU32(ctx, 31) == k2dStartReturn && g_sceneAspect != dw5xl::widescreen::Aspect4x3) {
        g_hud = true;
        g_used = 0;
        if (g_searchCopies) findLoadedCopies(ram);
        if (!g_copies) {
            g_copies = callHeap(allocate, 64, kCopiesHeader + kCopyBytes * 2, ram, ctx, runtime);
            if (g_copies) std::memcpy(ram + g_copies, kCopiesMark, sizeof(kCopiesMark));
            else if (!g_loggedMemory) {
                g_loggedMemory = true;
                std::fprintf(stderr, "[widescreen] no memory for the HUD: not squeezed\n");
            }
        }
    }
    original2dStart(ram, ctx, runtime);
}

void fades(uint8_t *ram, R5900Context *ctx, PS2Runtime *runtime)
{
    if (getRegU32(ctx, 31) == kFadesReturn) g_hud = false;
    originalFades(ram, ctx, runtime);
}

// Paused: a full-screen 2D screen with its own map camera, not the battle view. The battle's next picture brings that back.
void pause(uint8_t *ram, R5900Context *ctx, PS2Runtime *runtime)
{
    restoreGameCamera(ram);   // issue 134
    g_scene = g_hud = false;
    ps2_host_input::setGameplayActive(false);   // issue 115: the pause menu frees the mouse
    if (g_trace) std::fprintf(stderr, "[widescreen] pause menu\n");   // DW5XL-DEBUG (issue 058's test)
    originalPause(ram, ctx, runtime);
}

void battleEnd(uint8_t *ram, R5900Context *ctx, PS2Runtime *runtime)
{
    restoreGameCamera(ram);   // issue 134
    if (getRegU32(ctx, 31) == kBattleEndReturn) {
        g_scene = g_hud = false;
        ps2_host_input::setGameplayActive(false);   // issue 115
        if (g_searchCopies) findLoadedCopies(ram);
        if (g_copies) {                                    // the heap stays whole between battles
            std::memset(ram + g_copies, 0, sizeof(kCopiesMark));
            callHeap(release, g_copies, 0, ram, ctx, runtime);
            g_copies = 0;
        }
    }
    originalBattleEnd(ram, ctx, runtime);
}

void queue(uint8_t *ram, R5900Context *ctx, PS2Runtime *runtime)
{
    afterStateLoad(runtime);                             // every picture queues packets, in menus too
    if (g_hud && g_copies) {
        const uint32_t from = getRegU32(ctx, 5) & 0x1FFFFFFFu, qwc = getRegU32(ctx, 6) & 0xFFFFu;
        const uint32_t bytes = qwc * 16u;
        const uint32_t to = g_copies + kCopiesHeader + (runtime->memory().read32(kBufferIndex) & 1u) * kCopyBytes + g_used;
        if (bytes && from + bytes <= PS2_RAM_SIZE) {
            if (g_used + bytes <= kCopyBytes) {
                std::memcpy(ram + to, ram + from, bytes);
                if (dw5xl::gifsqueeze::squeeze(ram + to, qwc, kFactors[g_sceneAspect])) {
                    g_used += bytes;
                    SET_GPR_U32(ctx, 5, to);
                }
            } else if (!g_loggedFull) {
                g_loggedFull = true;
                std::fprintf(stderr, "[widescreen] HUD copies full: the rest of this picture's HUD is not squeezed\n");
            }
        }
    }
    originalQueue(ram, ctx, runtime);
}

void install(PS2Runtime &runtime)
{
    const struct { uint32_t pal, word; } expected[] = {
        {kCamera.pal, 0x27BDFE40u}, {kViewAngle.pal, 0x3C030047u}, {kScene.pal, 0x27BDFFF0u}, {k2dStart.pal, 0x27BDFFA0u}, {kFades.pal, 0x27BDFFD0u},
        {kPause.pal, 0x27BDFFE0u}, {kBattleEnd.pal, 0x27BDFFD0u}, {kQueue.pal, 0x27BDFF90u}, {kAllocate.pal, 0x27BDFFE0u}, {kFree.pal, 0x10800045u},
        {k2dStartReturn.pal - 8, 0x0C04FB5Cu}, {kFadesReturn.pal - 8, 0x0C0722DCu}, {kBattleEndReturn.pal - 8, 0x0C050664u}};
    for (const auto &e : expected)
        if (!dw5xl::region::expect(runtime, e.pal, e.word)) {
            std::fprintf(stderr, "[widescreen] declined: unexpected code at 0x%X\n", dw5xl::region::at(e.pal));
            return;
        }
    originalCamera = runtime.lookupFunction(kCamera);
    originalViewAngle = runtime.lookupFunction(kViewAngle);
    originalScene = runtime.lookupFunction(kScene);
    original2dStart = runtime.lookupFunction(k2dStart);
    originalFades = runtime.lookupFunction(kFades);
    originalPause = runtime.lookupFunction(kPause);
    originalBattleEnd = runtime.lookupFunction(kBattleEnd);
    originalQueue = runtime.lookupFunction(kQueue);
    allocate = runtime.lookupFunction(kAllocate);
    release = runtime.lookupFunction(kFree);
    runtime.replaceFunction(kCamera, &camera);
    runtime.replaceFunction(kViewAngle, &viewAngle);
    runtime.replaceFunction(kScene, &scene);
    runtime.replaceFunction(k2dStart, &start2d);
    runtime.replaceFunction(kFades, &fades);
    runtime.replaceFunction(kPause, &pause);
    runtime.replaceFunction(kBattleEnd, &battleEnd);
    runtime.replaceFunction(kQueue, &queue);
    if (std::getenv("PS2X_WIDESCREEN_TRACE")) {          // DW5XL-DEBUG
        g_trace = true;
        originalStageObjectCheck = runtime.lookupFunction(kStageObjectCheck);
        originalDrawCharacter = runtime.lookupFunction(kDrawCharacter);
        runtime.replaceFunction(kStageObjectCheck, &stageObjectCheck);
        runtime.replaceFunction(kDrawCharacter, &drawCharacter);
    }
    // issue 124: the camera-angle getter, 0x140 before the view-angle function in the same camera module (the US
    // table has no entry for it: reached from its neighbour, as the camera block is; its code checked first)
    {
        const uint32_t getter = uint32_t(kViewAngle) - 0x140u;
        if (runtime.memory().read32(getter) == 0x3C020047u && runtime.memory().read32(getter + 4u) == 0x00041A00u &&
            runtime.memory().read32(getter + 8u) == 0x24421E20u && runtime.hasFunction(getter)) {
            originalCameraAngles = runtime.lookupFunction(getter);
            runtime.replaceFunction(getter, &cameraAngles);
        } else
            std::fprintf(stderr, "[widescreen] camera-angle getter not found at 0x%X: the left stick keeps the game's camera\n", getter);
    }
    dw5xl::camera::loadSettings();   // issue 115
    ps2_host_input::enableMouseLook(true);
    g_aspect.store(dw5xl::widescreen::savedAspect());
    g_fov.store(dw5xl::widescreen::savedFov());
    g_runtime = &runtime;
    std::string text;
    if (ps2x::settings::loadText("sharpen", text)) runtime.setPresentSharpen(text == "on");
    runtime.setPresentUpscaler(false);   // owner 2026-12-17: the UPSCALER row is gone, the upscaler is off (dw5xl.ini upscaler= is no longer read)
    //   // NIS unless turned off
    ps2x::native::Scene::setDrawNative(true);   // owner 2026-12-18: the NEW RENDERER row is gone, the native renderer is always on (new_renderer= is no longer read)
    ps2x::native::Scene::setPerPixelLighting(true);   // owner 2026-12-18: the SHADING row is gone (smooth_lighting= is no longer read)
    if (ps2x::settings::loadText("specular", text))
    {
        ps2x::native::Scene::setSpecular(text != "off");
        ps2x::native::Scene::setSpecularPbr(text == "pbr");   // issue 118
    }
    if (ps2x::settings::loadText("shadows", text)) ps2x::native::Scene::setShadows(text != "off");   // older builds: on = MEDIUM
    if (ps2x::settings::loadText("shadow_quality", text))   // issue 106: off, low, medium, high, ultra
        ps2x::native::Scene::setShadowQuality(text == "off" ? 0 : text == "low" ? 1 : text == "high" ? 3 : text == "ultra" ? 4 : 2);
    if (ps2x::settings::loadText("bloom", text))   // issue 111: off, low, medium, high
        ps2x::native::Scene::setBloom(text == "low" ? 1 : text == "medium" ? 2 : text == "high" ? 3 : 0);
    if (ps2x::settings::loadText("sky", text)) ps2x::native::Scene::setSkyMode(text == "new" ? 1 : 0);   // issue 114: game, new
    if (ps2x::settings::loadText("lighting", text))   // issue 148: game (default), hdr
        ps2x::native::Scene::setLighting(text == "hdr" ? 1 : 0);
    if (ps2x::settings::loadText("hdr_output", text))   // issue 148 M3: auto (default), off
        ps2x::native::Scene::setHdrOutput(text == "off" ? 0 : 1);
    if (ps2x::settings::loadText("hdr_brightness", text))   // issue 148: percent, 50..200
        ps2x::native::Scene::setHdrBrightness(float(std::atoi(text.c_str())) / 100.0f);
    if (ps2x::settings::loadText("sunlight", text))   // issue 145: game, strong (default), very_strong
        ps2x::native::Scene::setSunlight(text == "game" ? 0 : text == "very_strong" ? 2 : 1);
    if (ps2x::settings::loadText("ray_tracing", text)) ps2x::native::Scene::setRayTracing(text == "on");   // issue 116: on, off
    {
        // issue 116: each traced effect's own switch (A/B; default on)
        using S = ps2x::native::Scene;
        const std::pair<const char *, uint32_t> keys[] = {{"rt_shadows", S::RtShadows}, {"rt_occlusion", S::RtOcclusion},
                                                          {"rt_lights", S::RtLights}, {"rt_bounce", S::RtBounce},
                                                          {"rt_reflections", S::RtReflections}};
        for (const auto &[key, bit] : keys)
            if (ps2x::settings::loadText(key, text))
                S::setRayTracingMask(text == "off" ? (S::rayTracingMask() & ~bit) : (S::rayTracingMask() | bit));
    }
    if (ps2x::settings::loadText("effect_lights", text))   // issue 112: off, on, new_fire
    {
        ps2x::native::Scene::setEffectLights(text == "on" || text == "new_fire");
        ps2x::native::Scene::setFireLook(text == "new_fire" ? 1 : 0);
    }
    if (ps2x::settings::loadText("shadow_angle", text))   // issue 110 step 2: game, 45, 60
        ps2x::native::Scene::setShadowAngle(text == "game" ? 0 : text == "60" ? 60 : 45);
    if (ps2x::settings::loadText("occlusion", text)) ps2x::native::Scene::setAmbientOcclusion(text != "off");
    if (ps2x::settings::loadText("ground", text))   // issue 131: GROUND game|modern (replaces issue 126's parallax=on|off)
    {
        ps2x::native::Scene::setGroundModern(text == "modern");
        ps2x::native::Scene::setParallax(false);   // (issue 126's per-texture depth is not part of MODERN)
    }
    else
        ps2x::native::Scene::setGroundModern(true);   // owner 2026-12-17: the floor materials are the default (no settings row)
    if (ps2x::settings::loadText("stage_ground", text)) ps2x::native::Scene::setStageGroundFull(text == "full");   // issue 133
    else ps2x::native::Scene::setStageGroundFull(true);   // owner 2026-12-17: no row; the floor materials need the full stage ground
    // issue 136 M2: STAGE OBJECTS GAME / FULL (dw5xl.ini stage_objects=game|full, default game; DW5XL-DEBUG
    // PS2X_STAGE_OBJECTS=game|full overrides it for test runs)
    if (ps2x::settings::loadText("stage_objects", text)) ps2x::native::Scene::setStageObjectsFull(text == "full");
    if (const char *e = std::getenv("PS2X_STAGE_OBJECTS"); e && *e)
        ps2x::native::Scene::setStageObjectsFull(std::string(e) == "full");
    if (ps2x::settings::loadText("bounce_light", text)) ps2x::native::Scene::setGlobalIllumination(text != "off");
    ps2x::native::Scene::setNativeTerrain(true);   // owner 2026-12-17: WORLD is always on (no row; the native_* keys are no longer read)
    ps2x::native::Scene::setNativeBuildings(true);
    ps2x::native::Scene::setNativeProps(true);
    if (ps2x::settings::loadText("resolution", text))   // issue 101 M1: native, 1080p, 1440p, 4k, ps2
        ps2x::native::Scene::setResolution(text == "1080p" ? 1 : text == "1440p" ? 2 : text == "4k" ? 3 : text == "ps2" ? 4 : 0);
    if (ps2x::settings::loadText("texture_filter", text))   // issue 101 M2: off, 2x, 4x, 8x, 16x
        ps2x::native::Scene::setTextureFilter(text == "off" ? 0 : std::atoi(text.c_str()));
    if (ps2x::settings::loadText("anti_aliasing", text))   // issue 101 M3: off, smaa, taa
        ps2x::native::Scene::setAntiAliasing(text == "taa" ? 2 : text == "smaa" ? 1 : 0);
    runtime.setPictureShape(kShapes[g_aspect.load()]);
}
} // namespace

namespace dw5xl::widescreen {
Aspect aspect() { return Aspect(g_aspect.load()); }
float shape() { return kShapes[g_aspect.load()]; }
void setAspect(Aspect aspect)
{
    g_aspect.store(aspect);
    if (g_runtime) g_runtime->setPictureShape(kShapes[aspect]);
    saveAspect(aspect);
}
int fov() { return g_fov.load(); }
void setFov(int percent)
{
    g_fov.store(percent);
    saveFov(percent);
}
} // namespace dw5xl::widescreen

PS2_REGISTER_GAME_OVERRIDE("DW5XL widescreen", "SLES_538.60", 0u, 0u, &install)
PS2_REGISTER_GAME_OVERRIDE("DW5XL widescreen", "SLUS_212.99", 0u, 0u, &install)
