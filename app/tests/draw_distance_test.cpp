// dw5xl_draw_distance.cpp (issue 101 M4, DRAW DISTANCE) against stand-ins for the game's functions (PAL addresses;
// the region helper converts nothing until a program is loaded). The stand-ins do what the override relies on:
//   fog step (a0: +0x10 camera): moves the camera's fog near/far (table +8/+C) towards the stage's row by 5
//   list reset (a0: a display list's control words): write pointer = its base (+4)
//   camera set-up: every camera's fog near/far = 7000/8000
// Shown here (no game needed): the values chosen per setting, the guard's decisions (start only below half a buffer,
// stop above three quarters, stay stopped until the next battle), two players untouched, PS2 = today exactly.
#include "dw5xl_draw_distance.h"
#include "game_overrides.h"
#include "ps2_runtime.h"
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

extern const uint32_t g_ps2RecompiledFunctionTableBase = 0x113000;
extern const uint32_t g_ps2RecompiledFunctionTableEnd = 0x1CD000;
extern const uint32_t g_ps2RecompiledFunctionTableSlotCount = (0x1CD000 - 0x113000) / 4;
PS2Runtime::RecompiledFunction g_ps2RecompiledFunctionTable[(0x1CD000 - 0x113000) / 4] = {};

namespace {
using dw5xl::drawdistance::Guard;
using dw5xl::drawdistance::kListCapacity;
constexpr uint32_t kFogStep = 0x1CC880, kListReset = 0x1133B8, kCameraInit = 0x1A27B0;
constexpr uint32_t kChooser = 0x1A6CC0, kCharacterDraw = 0x1A8210, kObjectClip = 0x19C470;
constexpr uint32_t kFogTable = 0x31B7F0, kStage = 0x53A252, kCameras = 0x4B1EB0, kLists = 0x44C600;
constexpr uint32_t kModeFlags = 0x35B2BC, kDetail = 0x35AF78, kDetailFlagged = 0x35AF74;
constexpr uint32_t kBase0 = 0x36B600, kBase1 = 0x3DBE00, kUncached = 0x20000000;
constexpr uint32_t kCameraSize = 0x24, kFogCaller = 0x600000;   // the fog step's argument: +0x10 the camera

unsigned checks = 0, failures = 0;
void check(bool good, const std::string &text)
{
    ++checks;
    if (!good) { ++failures; std::cerr << "FAIL " << text << '\n'; }
}
void put(uint8_t *ram, uint32_t a, uint32_t v) { std::memcpy(ram + a, &v, 4); }
void putFloat(uint8_t *ram, uint32_t a, float v) { std::memcpy(ram + a, &v, 4); }
uint32_t word(const uint8_t *ram, uint32_t a) { uint32_t v; std::memcpy(&v, ram + a, 4); return v; }
float real(const uint8_t *ram, uint32_t a) { float v; std::memcpy(&v, ram + a, 4); return v; }
void set(R5900Context &c, unsigned r, uint32_t v) { c.r[r] = _mm_cvtsi32_si128(int(v)); }
uint32_t reg(const R5900Context &c, unsigned r) { return uint32_t(_mm_cvtsi128_si32(c.r[r])); }
void table(uint32_t a, PS2Runtime::RecompiledFunction f) { g_ps2RecompiledFunctionTable[(a - 0x113000) / 4] = f; }
uint32_t camera(int cam) { return kCameras + uint32_t(cam) * kCameraSize; }

void fakeFogStep(uint8_t *ram, R5900Context *c, PS2Runtime *)
{
    const int cam = ram[reg(*c, 4) + 0x10];
    const uint32_t row = kFogTable + uint32_t(ram[kStage]) * 8u;
    for (int k = 0; k < 2; ++k) {
        const uint32_t at = camera(cam) + 8u + uint32_t(k) * 4u;
        const float now = real(ram, at), want = real(ram, row + uint32_t(k) * 4u);
        putFloat(ram, at, now < want - 5.0f ? now + 5.0f : now > want + 5.0f ? now - 5.0f : want);
    }
    set(*c, 4, 0xDEAD);
}
void fakeListReset(uint8_t *ram, R5900Context *c, PS2Runtime *)
{
    const uint32_t list = reg(*c, 4);
    put(ram, list, word(ram, list + 4));
    put(ram, list + 8, 0);
}
uint32_t g_budgetSeen = 0;
void fakeCharacterDraw(uint8_t *, R5900Context *, PS2Runtime *) {}
// the chooser: records the budget it got and draws that many bodies (the count the override's counter sees)
void fakeChooser(uint8_t *ram, R5900Context *c, PS2Runtime *rt)
{
    g_budgetSeen = reg(*c, 5);
    for (uint32_t i = 0; i < g_budgetSeen; ++i) rt->lookupFunction(kCharacterDraw)(ram, c, rt);
}
// the stage objects' clip test: corners vf9-vf16 through vf1-vf4, VCLIPW flags (6 a corner, +x -x +y -y +z -z)
// packed as the game does: (first four << 24) | last four, the newest in the low bits
uint32_t clipFlags(const float v[4])
{
    const float w = std::fabs(v[3]);
    return (v[0] > w ? 1u : 0u) | (v[0] < -w ? 2u : 0u) | (v[1] > w ? 4u : 0u) | (v[1] < -w ? 8u : 0u) |
           (v[2] > w ? 16u : 0u) | (v[2] < -w ? 32u : 0u);
}
void fakeObjectClip(uint8_t *, R5900Context *c, PS2Runtime *)
{
    uint64_t halves[2] = {};
    for (int corner = 0; corner < 8; ++corner) {
        float p[4], m[4][4], out[4];
        _mm_storeu_ps(p, c->vu0_vf[9 + corner]);
        for (int i = 0; i < 4; ++i) _mm_storeu_ps(m[i], c->vu0_vf[1 + i]);
        for (int k = 0; k < 4; ++k) out[k] = m[0][k] * p[0] + m[1][k] * p[1] + m[2][k] * p[2] + m[3][k];
        uint64_t &half = halves[corner / 4];
        half = ((half << 6) | clipFlags(out)) & 0xFFFFFFu;
    }
    c->r[2] = _mm_set_epi64x(0, (long long)((halves[0] << 24) | halves[1]));
}
void fakeCameraInit(uint8_t *ram, R5900Context *, PS2Runtime *)
{
    for (int cam = 0; cam < 6; ++cam) { putFloat(ram, camera(cam) + 8, 7000.0f); putFloat(ram, camera(cam) + 12, 8000.0f); }
}

struct Env
{
    PS2Runtime runtime;
    uint8_t *ram;
    int list = 0;   // the list being filled
    explicit Env(bool twoPlayers, int stage = 0)
    {
        if (!runtime.memory().initialize()) throw std::runtime_error("memory initialization");
        ram = runtime.memory().getRDRAM();
        table(kFogStep, fakeFogStep);
        table(kListReset, fakeListReset);
        table(kCameraInit, fakeCameraInit);
        table(kChooser, fakeChooser);
        table(kCharacterDraw, fakeCharacterDraw);
        table(kObjectClip, fakeObjectClip);
        for (auto [a, w] : {std::pair{kFogStep, 0x27BDFFA0u}, {kFogStep + 4, 0x3C023F80u}, {kFogStep + 8, 0xFFBF0040u},
                            {kListReset, 0x8C820004u}, {kListReset + 4, 0xAC800008u}, {kListReset + 8, 0x03E00008u},
                            {kCameraInit, 0x3C03477Fu}, {kCameraInit + 8, 0x3464BF00u},
                            {kChooser, 0x27BDF0F0u}, {kChooser + 4, 0x240200FFu}, {kChooser + 8, 0xFFBF00A0u},
                            {kObjectClip, 0x4BE909BCu}, {kObjectClip + 4, 0x4BE910BDu}, {kObjectClip + 8, 0x4BE918BEu}})
            put(ram, a, w);
        for (int s = 0; s < 73; ++s) {
            putFloat(ram, kFogTable + uint32_t(s) * 8u, s == 6 ? 5000.0f : 7000.0f);
            putFloat(ram, kFogTable + uint32_t(s) * 8u + 4u, 8000.0f);
        }
        ram[kStage] = uint8_t(stage);
        put(ram, kModeFlags, twoPlayers ? 0x100u : 0u);
        putFloat(ram, kDetail, twoPlayers ? 1500.0f : 3000.0f);
        putFloat(ram, kDetailFlagged, 7000.0f);
        // as the game sets them up (US 0x142700): the bases in the uncached-accelerated segment (| 0x20000000)
        put(ram, kLists, kBase0 | kUncached); put(ram, kLists + 4, kBase0 | kUncached);
        put(ram, kLists + 0x20, kBase1 | kUncached); put(ram, kLists + 0x24, kBase1 | kUncached);
        ram[kFogCaller + 0x10] = 0;
        dw5xl::drawdistance::setFar(false, false);
        ps2_game_overrides::applyMatching(runtime, "SLES_538.60", 0, 0, false);
        call(kCameraInit, 0);
    }
    void call(uint32_t f, uint32_t a0)
    {
        R5900Context c{};
        set(c, 4, a0);
        runtime.lookupFunction(f)(ram, &c, &runtime);
    }
    // one frame: the fog step, the list filled with `used` bytes, then the game switches lists
    void frame(uint32_t used)
    {
        call(kFogStep, kFogCaller);
        const uint32_t filled = kLists + uint32_t(list) * 0x20u;
        put(ram, filled, word(ram, filled + 4) + used);
        list ^= 1;
        call(kListReset, kLists + uint32_t(list) * 0x20u);
    }
    // the characters' chooser for a camera with the game's budget; returns the budget it ran with
    uint32_t choose(uint32_t cam, uint32_t budget)
    {
        R5900Context c{};
        set(c, 4, cam);
        set(c, 5, budget);
        runtime.lookupFunction(kChooser)(ram, &c, &runtime);
        return g_budgetSeen;
    }
    // a stage object's box from x0 to x1 (y, z inside) against a plain projection (clip x = x, w = 1): true = dropped;
    // also checks that vf1-vf4 are the same after the test
    bool objectCulled(float x0, float x1, bool *matrixKept = nullptr)
    {
        R5900Context c{};
        for (int i = 0; i < 4; ++i) {
            float row[4] = {0, 0, 0, 0};
            row[i] = 1.0f;
            c.vu0_vf[1 + i] = _mm_loadu_ps(row);
        }
        const R5900Context before = c;
        for (int corner = 0; corner < 8; ++corner) {
            const float p[4] = {(corner & 1) ? x1 : x0, (corner & 2) ? 0.5f : -0.5f, (corner & 4) ? 0.5f : -0.5f, 1.0f};
            c.vu0_vf[9 + corner] = _mm_loadu_ps(p);
        }
        runtime.lookupFunction(kObjectClip)(ram, &c, &runtime);
        if (matrixKept)
            *matrixKept = std::memcmp(&c.vu0_vf[1], &before.vu0_vf[1], sizeof(__m128) * 4) == 0;
        return dw5xl::drawdistance::clipCulled(uint64_t(_mm_cvtsi128_si64(c.r[2])));
    }
    float fogNear() const { return real(ram, camera(0) + 8); }
    float fogFar() const { return real(ram, camera(0) + 12); }
    float row(int k) const { return real(ram, kFogTable + uint32_t(ram[kStage]) * 8u + uint32_t(k) * 4u); }
};
constexpr uint32_t kSmall = kListCapacity / 4, kMid = kListCapacity * 6 / 10, kLarge = kListCapacity * 8 / 10;
} // namespace

int main()
{
    try {
        // the values chosen per setting
        const auto f = dw5xl::drawdistance::farRow({7000.0f, 8000.0f});
        check(f.nearDistance == 14000.0f && f.farDistance == 16000.0f, "FAR: 7000/8000 -> 14000/16000 (far plane 17000)");
        const auto g = dw5xl::drawdistance::farRow({5000.0f, 8000.0f});
        check(g.nearDistance == 10000.0f && g.farDistance == 16000.0f, "FAR: 5000/8000 -> 10000/16000");
        check(dw5xl::drawdistance::farBudget(44) == 88u && dw5xl::drawdistance::farBudget(34) == 68u,
              "FAR: character budget 44 -> 88, 34 -> 68");
        check(dw5xl::drawdistance::farBudget(100) == dw5xl::drawdistance::kMaxBodies, "FAR: budget at most every slot");
        {
            using dw5xl::drawdistance::clipCulled;
            const uint64_t plusX = 0x041041041041ull;   // every corner beyond +x
            check(clipCulled(plusX), "objects: all corners beyond one plane: dropped");
            check(!clipCulled(plusX & ~0x3Full), "objects: one corner inside: kept");
            check(!clipCulled(0x041041ull << 24 | 0x082082ull), "objects: corners beyond different planes: kept");
        }

        // the guard alone
        {
            Guard guard;
            check(!guard.allowFar(), "guard: nothing measured yet, no FAR");
            guard.frameEnd(kMid, false);
            check(!guard.allowFar(), "guard: a frame at 60 % with the game's values: no FAR");
            guard.frameEnd(kSmall, false);
            check(guard.allowFar(), "guard: a frame at 25 % with the game's values: FAR may start");
            guard.frameEnd(kMid, true);
            check(guard.allowFar(), "guard: a FAR frame at 60 %: FAR stays");
            guard.frameEnd(kLarge, true);
            check(!guard.allowFar() && guard.backedOff() && guard.backOffs() == 1, "guard: a FAR frame at 80 %: back off");
            guard.frameEnd(kSmall, false);
            check(!guard.allowFar(), "guard: backed off for the rest of the battle");
            guard.newBattle();
            check(!guard.allowFar(), "guard: a new battle measures again first");
            guard.frameEnd(kSmall, false);
            check(guard.allowFar(), "guard: ... then FAR may start again");
            guard.frameEnd(kListCapacity + 16, true);
            check(!guard.allowFar(), "guard: a use beyond the buffer stops FAR");
        }

        // PS2 (the default): exactly the game's values
        {
            Env e(false);
            check(e.runtime.lookupFunction(kFogStep) != fakeFogStep, "the override is installed");
            for (int i = 0; i < 5; ++i) e.frame(kSmall);
            check(e.fogNear() == 7000.0f && e.fogFar() == 8000.0f, "PS2: the camera keeps 7000/8000");
            check(e.row(0) == 7000.0f && e.row(1) == 8000.0f, "PS2: the stage table untouched");
            check(real(e.ram, kDetail) == 3000.0f && real(e.ram, kDetailFlagged) == 7000.0f, "PS2: detail distances untouched");
            check(e.choose(0, 44) == 44u && e.choose(0, 34) == 34u, "PS2: the game's character budget");
            check(e.objectCulled(1.05f, 1.10f), "PS2: an object just outside the picture is dropped");
            check(!e.objectCulled(0.9f, 1.10f), "PS2: an object across the edge is kept");
            Env s(false, 6);
            for (int i = 0; i < 3; ++i) s.frame(kSmall);
            check(s.fogNear() == 6985.0f && s.fogFar() == 8000.0f, "PS2: a 5000 stage's fog comes in by 5 a frame, as the game does");
        }

        // FAR with room in the buffers
        {
            Env e(false);
            dw5xl::drawdistance::setFar(true, false);
            e.frame(kSmall);                     // the first frame: measured with the game's values
            check(e.fogFar() == 8000.0f, "FAR: the first frame keeps the game's values (nothing measured yet)");
            e.frame(kSmall);
            check(e.fogNear() == 14000.0f && e.fogFar() == 16000.0f, "FAR: the camera moves to 14000/16000 at once");
            check(e.row(0) == 7000.0f && e.row(1) == 8000.0f, "FAR: the stage table is the game's again after the step");
            check(real(e.ram, kDetail) == 6000.0f && real(e.ram, kDetailFlagged) == 14000.0f, "FAR: detail distances doubled");
            check(e.choose(0, 44) == 88u && e.choose(0, 34) == 68u, "FAR: character budget doubled for camera 0");
            check(e.choose(1, 14) == 14u, "FAR: other cameras keep the game's budget");
            bool kept = false;
            check(!e.objectCulled(1.05f, 1.10f, &kept), "FAR: an object within 15 % outside the picture is kept");
            check(kept, "FAR: the clip matrix is the game's again after the test");
            check(e.objectCulled(1.16f, 1.30f), "FAR: an object beyond 15 % is dropped");
            for (int i = 0; i < 3; ++i) e.frame(kMid);
            check(e.fogFar() == 16000.0f, "FAR: stays while the buffers have room");
            e.frame(kLarge);                     // a FAR frame used 80 %
            e.frame(kSmall);
            check(e.fogNear() == 7000.0f && e.fogFar() == 8000.0f, "guard: back to the game's fog at once");
            check(real(e.ram, kDetail) == 3000.0f && real(e.ram, kDetailFlagged) == 7000.0f, "guard: back to the game's detail distances");
            check(e.choose(0, 44) == 44u, "guard: back to the game's character budget");
            check(e.objectCulled(1.05f, 1.10f), "guard: back to the game's object test");
            for (int i = 0; i < 3; ++i) e.frame(kSmall);
            check(e.fogFar() == 8000.0f, "guard: stays backed off in this battle");
            e.call(kCameraInit, 0);              // the next battle
            e.frame(kSmall);
            e.frame(kSmall);
            check(e.fogFar() == 16000.0f, "next battle: FAR again");
            dw5xl::drawdistance::setFar(false, false);
            e.frame(kSmall);
            check(e.fogNear() == 7000.0f && e.fogFar() == 8000.0f && real(e.ram, kDetail) == 3000.0f, "setting back to PS2: the game's values at once");
        }

        // FAR refused where the game's own frames already use more than half a buffer
        {
            Env e(false);
            dw5xl::drawdistance::setFar(true, false);
            for (int i = 0; i < 4; ++i) e.frame(kMid);
            check(e.fogFar() == 8000.0f && real(e.ram, kDetail) == 3000.0f, "guard: busy frames keep the game's values");
        }

        // two players: untouched
        {
            Env e(true);
            dw5xl::drawdistance::setFar(true, false);
            for (int i = 0; i < 4; ++i) e.frame(kSmall);
            check(e.fogFar() == 8000.0f && real(e.ram, kDetail) == 1500.0f, "two players: the game's values");
            check(e.objectCulled(1.05f, 1.10f), "two players: the game's object test");
        }

        // a state saved with FAR loaded with PS2: the game's values come back
        {
            Env e(false);
            putFloat(e.ram, camera(0) + 8, 14000.0f);
            putFloat(e.ram, camera(0) + 12, 16000.0f);
            putFloat(e.ram, kDetail, 6000.0f);
            putFloat(e.ram, kDetailFlagged, 14000.0f);
            e.frame(kSmall);
            check(e.fogNear() == 7000.0f && e.fogFar() == 8000.0f, "PS2 after a FAR state: the game's fog");
            check(real(e.ram, kDetail) == 3000.0f && real(e.ram, kDetailFlagged) == 7000.0f, "PS2 after a FAR state: the game's detail distances");
        }
    } catch (const std::exception &ex) {
        std::cerr << "FAIL exception: " << ex.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAIL" : "PASS") << " draw_distance: " << checks - failures << "/" << checks << " checks\n";
    return failures ? 1 : 0;
}
