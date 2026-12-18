// Issue 101 M4 steps 1-2 (owner chose option (a), 2026-12-15): DRAW DISTANCE. The game draws its near layer farther
// (buildings, walls, trees, fences, the near ground), by changing its own data around two of its functions; no code
// patches. PC SETTINGS -> GRAPHICS -> DRAW DISTANCE, dw5xl.ini draw_distance = ps2 | far (default ps2: untouched).
// Research: notes/issues/101-modern-renderer/work-d3.md.
//
// How the game does it (US addresses; PAL ones in the constants below):
//   - Per camera, a fog/depth record at 0x4B05B0 + camera * 0x24: +8 fog near, +0xC fog far (the camera's far plane
//     is fog far + 1000: the clip matrices the stage objects are culled with, and the projection), rebuilt into the
//     fog and Z coefficients by FUN_001A2280 in every battle picture. FUN_001CBE00 (fog step, a0 +0x10 = camera)
//     moves +8/+C by 5 a frame towards the stage's row in the table 0x319FF0 (73 stages: fog near, fog far; 7000 or
//     5000, and 8000). FUN_001A2010 sets every camera to 7000/8000 when the cameras are set up.
//   - Stage objects switch detail at gp-0x79F8 (single player 3000, two players 1500) and gp-0x79FC (7000, objects
//     flagged 0x1800), set by FUN_0019AE40 when a stage loads.
//   - Display lists: two buffers of 0x70800 bytes (0x369D00 and 0x3DA500; control words at 0x44AD00 and 0x44AD20:
//     +0 write pointer, +4 base, +8 open tag; pointers held as uncached-accelerated addresses, | 0x20000000), filled by bump allocation without a bounds check. FUN_001133B8 resets
//     the next list when the game switches lists (once a frame): the other one is then the finished frame's.
// The override (camera 0, single player only):
//   - fog step: FAR writes the doubled row into the stage's table entry for the call only (the game's values are
//     back afterwards, so states and the PS2 setting never keep ours) and moves the camera there at once; leaving FAR
//     moves it back at once. With PS2 the call is the game's own, except that a camera holding more than the stage's
//     fog far (only possible from a state saved with FAR) is set back to the stage's values.
//   - list switch: measures the finished list (the guard, dw5xl_draw_distance.h), sets the detail distances for FAR
//     or back to the game's, and with PS2X_STATS prints once a second
//       [drawdist] setting=ps2|far applied=ps2|far list peak=NN% last=NN% (of 460800 bytes) frames=N backoffs=N
//   - camera set-up: a new battle for the guard.
//   - characters (M4 step 3, owner 2026-12-16: "part of FAR"): FUN_001A64E0 (US) chooses the soldiers and horses a
//     camera draws: within 6000 units, nearest rings first, until the bodies drawn pass its second argument, the
//     budget (single player 44, or 34 on stages 5/0x38 and on a type-8 mount; two players 14 per screen). FAR doubles
//     the single-player budget (88/68) for camera 0; the guard above covers it (the characters' packets are in the
//     display list). The bodies drawn per frame are counted by the calls of the character draw FUN_001A7A20 between two
//     camera-0 calls (all made by the chooser; the recompiled chooser returns after its first piece):
//       [crowd] budget=N bodies avg=N max=N atBudget=N/N (calls)   (PS2X_STATS, once a second)
//   - stage objects' cull margin (issue 123 step 5, owner 2026-12-16: part of FAR, 15 %): FUN_0019BCF0 (US) clips an
//     object's 8 box corners (vf9-vf16) against vf1-vf4, a copy of the picture's projection loaded once per pass
//     (FUN_00198F60 copies camera N's 0x472AE0 + N*0x40 to 0x4A4C00); FUN_0019B9C0 drops the object only when all
//     corners are outside one plane. With FAR (single player) the x and y outputs of vf1-vf4 are scaled by
//     1/(1 + kObjectMargin) for that call and put back after it (the function is a leaf), so the planes lie 15 %
//     wider. Its other callers (0x197cf8, 0x197e24, 0x19a340, 0x19a7b0, 0x19b44c) are the other stage-object passes
//     with the same test. With PS2X_STATS:
//       [objects] tests=N keptByMargin=N   (objects the game's test drops that FAR keeps; once a second)
//     DW5XL-DEBUG: PS2X_OBJECT_MARGIN=0 leaves the test the game's with FAR (A/B measurements).
#include "dw5xl_draw_distance.h"
#include "dw5xl_region.h"
#include "game_overrides.h"
#include "ps2_runtime_macros.h"
#include "runtime/ps2_settings.h"
#include "runtime/native/native_scene.h"   // issue 121: the stage for the sky

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace dw5xl::drawdistance {
FogRow farRow(FogRow ps2) { return {ps2.nearDistance * 2.0f, ps2.farDistance * 2.0f}; }
uint32_t farBudget(uint32_t ps2) { return std::min(ps2 * 2u, kMaxBodies); }
bool clipCulled(uint64_t flags)
{
    uint64_t all = 0x3Fu;
    for (int corner = 0; corner < 8; ++corner) all &= flags >> (corner * 6);
    return (all & 0x3Fu) != 0;
}

void Guard::frameEnd(uint32_t usedBytes, bool drawnFar)
{
    const double share = double(usedBytes) / double(kListCapacity);
    if (usedBytes > kListCapacity || (drawnFar && share > kBackOff)) {
        if (!m_backedOff) ++m_backOffs;
        m_backedOff = true;
        return;
    }
    if (!drawnFar) {
        m_measured = true;
        m_lowEnough = share <= kEngage;
    }
}
bool Guard::allowFar() const { return m_measured && m_lowEnough && !m_backedOff; }
void Guard::newBattle()
{
    m_measured = m_lowEnough = m_backedOff = false;
}
} // namespace dw5xl::drawdistance

namespace {
using dw5xl::region::Addr;
using namespace dw5xl::drawdistance;
// PAL addresses; dw5xl_region.h gives the running release's (US in the comments).
constexpr Addr kFogStep{0x001CC880u};      // US 0x1CBE00
constexpr Addr kListReset{0x001133B8u};    // US 0x1133B8
constexpr Addr kCameraInit{0x001A27B0u};   // US 0x1A2010
constexpr Addr kFogTable{0x0031B7F0u};     // US 0x319FF0: per stage fog near, fog far
constexpr Addr kStage{0x0053A252u};        // US 0x538952: the stage (byte)
constexpr Addr kCameras{0x004B1EB0u};      // US 0x4B05B0: 0x24 per camera
constexpr Addr kLists{0x0044C600u};        // US 0x44AD00: two lists' control words, 0x20 apart
constexpr Addr kListBase0{0x0036B600u}, kListBase1{0x003DBE00u};   // US 0x369D00, 0x3DA500
constexpr Addr kModeFlags{0x0035B2BCu};    // gp-0x76B4: 0x100 = two players
constexpr Addr kDetail{0x0035AF78u};       // gp-0x79F8
constexpr Addr kDetailFlagged{0x0035AF74u};   // gp-0x79FC
constexpr Addr kChooser{0x001A6CC0u};      // US 0x1A64E0: (camera, budget)
constexpr Addr kCharacterDraw{0x001A8210u};   // US 0x1A7A20
constexpr Addr kObjectClip{0x0019C470u};   // US 0x19BCF0: clip 8 corners against vf1-vf4, flags in v0
constexpr uint32_t kCameraSize = 0x24u, kStages = 73u;

PS2Runtime::RecompiledFunction originalFogStep, originalListReset, originalCameraInit, originalChooser, originalCharacterDraw,
    originalObjectClip;
struct ObjectStats { uint64_t tests = 0, kept = 0; } g_objects;   // game thread only
bool g_objectMargin = true;    // DW5XL-DEBUG: PS2X_OBJECT_MARGIN=0 turns the margin off
// characters: game thread only
// The recompiled chooser is split into pieces: the call returns after the first piece and the rest runs from the
// dispatcher, so its draws are counted from one camera-0 call to the next (all of them are made by the chooser).
bool g_counting = false;
uint32_t g_bodies = 0, g_countBudget = 0;
struct CrowdStats { uint64_t calls = 0, bodies = 0, atBudget = 0; uint32_t max = 0, budget = 0; } g_crowd;
std::atomic<bool> g_far{false};
Guard g_guard;                 // game thread only
bool g_appliedFar = false;     // the last fog step used the far values
bool g_frameFar = false;       // ... in the frame being built
bool g_stats = false;
uint32_t g_peak = 0, g_last = 0;
uint64_t g_frames = 0;
std::chrono::steady_clock::time_point g_nextStats{};

float real(const uint8_t *ram, uint32_t a) { float v; std::memcpy(&v, ram + (a & 0x1FFFFFFu), 4); return v; }
void setReal(uint8_t *ram, uint32_t a, float v) { std::memcpy(ram + (a & 0x1FFFFFFu), &v, 4); }
uint32_t word(const uint8_t *ram, uint32_t a) { uint32_t v; std::memcpy(&v, ram + (a & 0x1FFFFFFu), 4); return v; }
bool twoPlayers(const uint8_t *ram) { return (word(ram, kModeFlags) & 0x100u) != 0; }
bool wantFar() { return g_far.load(std::memory_order_relaxed) && g_guard.allowFar(); }

void fogStep(uint8_t *ram, R5900Context *ctx, PS2Runtime *runtime)
{
    const uint32_t caller = getRegU32(ctx, 4);
    const unsigned cam = ram[(caller + 0x10u) & 0x1FFFFFFu];
    const unsigned stage = ram[uint32_t(kStage) & 0x1FFFFFFu];
    // issue 121: the sky's per-stage list
    if (stage < kStages && ps2x::native::Scene::skyStage() != int(stage))
    {
        std::fprintf(stderr, "[sky] stage %u (camera %u)\n", stage, cam);
        ps2x::native::Scene::setSkyStage(int(stage));
    }
    if (cam != 0 || stage >= kStages || twoPlayers(ram)) { originalFogStep(ram, ctx, runtime); return; }
    const uint32_t row = kFogTable + stage * 8u, record = kCameras + cam * kCameraSize;
    const FogRow ps2{real(ram, row), real(ram, row + 4u)};
    if (!(ps2.nearDistance > 0.0f && ps2.nearDistance <= ps2.farDistance && ps2.farDistance <= 20000.0f)) {
        originalFogStep(ram, ctx, runtime);   // not the table the override knows
        return;
    }
    const bool far = wantFar();
    const FogRow target = far ? farRow(ps2) : ps2;
    const float nearNow = real(ram, record + 8u), farNow = real(ram, record + 12u);
    const bool snap = far ? (std::fabs(nearNow - target.nearDistance) > 5.0f || std::fabs(farNow - target.farDistance) > 5.0f)
                          : (g_appliedFar || farNow > ps2.farDistance + 0.5f);
    if (snap) {
        setReal(ram, record + 8u, target.nearDistance);
        setReal(ram, record + 12u, target.farDistance);
    }
    if (far) {
        setReal(ram, row, target.nearDistance);
        setReal(ram, row + 4u, target.farDistance);
        originalFogStep(ram, ctx, runtime);
        setReal(ram, row, ps2.nearDistance);
        setReal(ram, row + 4u, ps2.farDistance);
    } else {
        originalFogStep(ram, ctx, runtime);
    }
    g_appliedFar = g_frameFar = far;
}

void applyDetail(uint8_t *ram)
{
    if (twoPlayers(ram)) return;
    const float detail = real(ram, kDetail), flagged = real(ram, kDetailFlagged);
    if (wantFar()) {
        if (detail == kPs2Detail) setReal(ram, kDetail, kFarDetail);
        if (flagged == kPs2DetailFlagged) setReal(ram, kDetailFlagged, kFarDetailFlagged);
    } else {
        if (detail == kFarDetail) setReal(ram, kDetail, kPs2Detail);
        if (flagged == kFarDetailFlagged) setReal(ram, kDetailFlagged, kPs2DetailFlagged);
    }
}

void listReset(uint8_t *ram, R5900Context *ctx, PS2Runtime *runtime)
{
    const uint32_t next = getRegU32(ctx, 4) & 0x1FFFFFFu;
    const uint32_t lists = uint32_t(kLists) & 0x1FFFFFFu;
    if (next == lists || next == lists + 0x20u) {
        const uint32_t finished = next == lists ? lists + 0x20u : lists;
        // the game keeps both as addresses in the uncached-accelerated segment (base | 0x20000000, set up by US
        // 0x142700): compared as physical addresses
        const uint32_t base = word(ram, finished + 4u) & 0x1FFFFFFu, end = word(ram, finished) & 0x1FFFFFFu;
        const uint32_t expected = (finished == lists ? uint32_t(kListBase0) : uint32_t(kListBase1)) & 0x1FFFFFFu;
        // a list the override knows (its base where the game puts it); anything else is not measured
        if (base == expected && end >= base) {
            const uint32_t used = end - base;
            g_guard.frameEnd(used, g_frameFar);
            g_last = used;
            g_peak = std::max(g_peak, used);
            ++g_frames;
        }
        applyDetail(ram);
    }
    originalListReset(ram, ctx, runtime);
    if (g_stats) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= g_nextStats) {
            g_nextStats = now + std::chrono::seconds(1);
            std::fprintf(stderr, "[drawdist] setting=%s applied=%s list peak=%u%% last=%u%% (of %u bytes) frames=%llu backoffs=%llu%s\n",
                         g_far.load() ? "far" : "ps2", g_appliedFar ? "far" : "ps2", unsigned(uint64_t(g_peak) * 100u / kListCapacity),
                         unsigned(uint64_t(g_last) * 100u / kListCapacity), unsigned(kListCapacity), (unsigned long long)g_frames,
                         (unsigned long long)g_guard.backOffs(), g_guard.backedOff() ? " (backed off)" : "");
            if (g_crowd.calls)
                std::fprintf(stderr, "[crowd] budget=%u bodies avg=%.1f max=%u atBudget=%llu/%llu\n", g_crowd.budget,
                             double(g_crowd.bodies) / double(g_crowd.calls), g_crowd.max, (unsigned long long)g_crowd.atBudget,
                             (unsigned long long)g_crowd.calls);
            if (g_objects.tests)
                std::fprintf(stderr, "[objects] tests=%llu keptByMargin=%llu\n", (unsigned long long)g_objects.tests,
                             (unsigned long long)g_objects.kept);
            g_objects = {};
            g_crowd = {};
            g_peak = 0;
            g_frames = 0;
        }
    }
}

void characterDraw(uint8_t *ram, R5900Context *ctx, PS2Runtime *runtime)
{
    if (g_counting) ++g_bodies;
    originalCharacterDraw(ram, ctx, runtime);
}

void chooser(uint8_t *ram, R5900Context *ctx, PS2Runtime *runtime)
{
    const uint32_t cam = getRegU32(ctx, 4);
    uint32_t budget = getRegU32(ctx, 5);
    if (cam == 0 && !twoPlayers(ram) && budget > 0u && budget <= 64u && wantFar()) {
        budget = farBudget(budget);
        SET_GPR_U32(ctx, 5, budget);
    }
    if (cam == 0) {
        if (g_counting) {   // the previous camera-0 frame
            ++g_crowd.calls;
            g_crowd.bodies += g_bodies;
            g_crowd.max = std::max(g_crowd.max, g_bodies);
            g_crowd.budget = g_countBudget;
            if (g_bodies >= g_countBudget) ++g_crowd.atBudget;
        }
        g_counting = !twoPlayers(ram);
        g_bodies = 0;
        g_countBudget = budget;
    }
    originalChooser(ram, ctx, runtime);
}

void objectClip(uint8_t *ram, R5900Context *ctx, PS2Runtime *runtime)
{
    if (!g_objectMargin || !wantFar() || twoPlayers(ram)) {
        originalObjectClip(ram, ctx, runtime);
        return;
    }
    bool ps2Culled = false;
    if (g_stats) {   // the game's own answer, for the count only
        originalObjectClip(ram, ctx, runtime);
        ps2Culled = clipCulled(GPR_U64(ctx, 2));
    }
    __m128 saved[4];
    const float k = 1.0f / (1.0f + kObjectMargin);
    const __m128 scale = _mm_set_ps(1.0f, 1.0f, k, k);   // w z y x
    for (int i = 0; i < 4; ++i) {
        saved[i] = ctx->vu0_vf[1 + i];
        ctx->vu0_vf[1 + i] = _mm_mul_ps(saved[i], scale);
    }
    originalObjectClip(ram, ctx, runtime);
    for (int i = 0; i < 4; ++i) ctx->vu0_vf[1 + i] = saved[i];
    if (g_stats) {
        ++g_objects.tests;
        if (ps2Culled && !clipCulled(GPR_U64(ctx, 2))) ++g_objects.kept;
    }
}

void cameraInit(uint8_t *ram, R5900Context *ctx, PS2Runtime *runtime)
{
    g_guard.newBattle();
    g_counting = false;
    ps2x::native::Scene::newSkyBattle();   // issue 144: one sky per battle
    std::fprintf(stderr, "[sky] battle set-up %u\n", ps2x::native::Scene::skyBattle());
    g_appliedFar = g_frameFar = false;
    originalCameraInit(ram, ctx, runtime);
}

void install(PS2Runtime &runtime)
{
    // The first words of each function (no addresses in them: the same in both releases).
    const struct { uint32_t pal, word; } expected[] = {
        {kFogStep.pal, 0x27BDFFA0u}, {kFogStep.pal + 4, 0x3C023F80u}, {kFogStep.pal + 8, 0xFFBF0040u},
        {kListReset.pal, 0x8C820004u}, {kListReset.pal + 4, 0xAC800008u}, {kListReset.pal + 8, 0x03E00008u},
        {kCameraInit.pal, 0x3C03477Fu}, {kCameraInit.pal + 8, 0x3464BF00u},
        {kChooser.pal, 0x27BDF0F0u}, {kChooser.pal + 4, 0x240200FFu}, {kChooser.pal + 8, 0xFFBF00A0u},
        {kObjectClip.pal, 0x4BE909BCu}, {kObjectClip.pal + 4, 0x4BE910BDu}, {kObjectClip.pal + 8, 0x4BE918BEu}};
    for (const auto &e : expected)
        if (!dw5xl::region::expect(runtime, e.pal, e.word)) {
            std::fprintf(stderr, "[drawdist] declined: unexpected code at 0x%X\n", dw5xl::region::at(e.pal));
            return;
        }
    if (!runtime.hasFunction(kFogStep) || !runtime.hasFunction(kListReset) || !runtime.hasFunction(kCameraInit) ||
        !runtime.hasFunction(kChooser) || !runtime.hasFunction(kCharacterDraw) || !runtime.hasFunction(kObjectClip)) {
        std::fprintf(stderr, "[drawdist] declined: functions not found\n");
        return;
    }
    std::string text;
    if (ps2x::settings::loadText("draw_distance", text)) g_far = text == "far";
    g_objectMargin = [] { const char *v = std::getenv("PS2X_OBJECT_MARGIN"); return !(v && *v == '0'); }();
    g_stats = [] { const char *v = std::getenv("PS2X_STATS"); return v && *v && *v != '0'; }();
    originalFogStep = runtime.lookupFunction(kFogStep);
    originalListReset = runtime.lookupFunction(kListReset);
    originalCameraInit = runtime.lookupFunction(kCameraInit);
    runtime.replaceFunction(kFogStep, &fogStep);
    runtime.replaceFunction(kListReset, &listReset);
    runtime.replaceFunction(kCameraInit, &cameraInit);
    originalChooser = runtime.lookupFunction(kChooser);
    originalCharacterDraw = runtime.lookupFunction(kCharacterDraw);
    runtime.replaceFunction(kChooser, &chooser);
    runtime.replaceFunction(kCharacterDraw, &characterDraw);
    originalObjectClip = runtime.lookupFunction(kObjectClip);
    runtime.replaceFunction(kObjectClip, &objectClip);
    std::fprintf(stderr, "[drawdist] installed: %s, object margin %s\n", g_far.load() ? "far" : "ps2",
                 g_objectMargin ? "15 %" : "off (PS2X_OBJECT_MARGIN=0)");
}
} // namespace

namespace dw5xl::drawdistance {
bool far() { return g_far.load(std::memory_order_relaxed); }
void setFar(bool on, bool save)
{
    if (on == g_far.exchange(on)) return;
    if (save) ps2x::settings::saveText("draw_distance", on ? "far" : "ps2");
}
}

PS2_REGISTER_GAME_OVERRIDE("DW5XL draw distance", "SLES_538.60", 0u, 0u, &install)
PS2_REGISTER_GAME_OVERRIDE("DW5XL draw distance", "SLUS_212.99", 0u, 0u, &install)
