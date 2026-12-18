// Issue 103 step 5: VU1 runs skipped for natively drawn batches (PS2X_SKIP_NATIVE_VU1). Without game data:
// 1. the runtime: a decoded run whose program has a builder is not executed when skipping is on; the built packet goes
//    to the GS with the batch and the run leaves the builder's CLIP register; off (or no builder, or NEW RENDERER off),
//    the program runs as before;
// 2. DW5's character builder on made-up inputs: header, ST, colour, XYZF2 and the vertices the program leaves out.
// The builder against the real program (captured runs, game data): dw5xl_vu1_lift_test skipcheck <capture>.
// 3. issue 139: runs the stage copy draws (STAGE OBJECTS / STAGE GROUND FULL) are not executed; the rules for the runs kept.
#include "runtime/native/native_scene.h"
#include "runtime/native/native_stage_ground.h"    // issue 139
#include "runtime/native/native_stage_objects.h"   // issue 139
#include "../src/dw5xl_native_decoders.h"
#include "runtime/ps2_vu1.h"
#include "ps2_runtime.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#if defined(_WIN32)
#include <stdlib.h>
static int setenv(const char *name, const char *value, int) { return _putenv_s(name, value); }
#endif

extern const uint32_t g_ps2RecompiledFunctionTableBase = 0x1000;
extern const uint32_t g_ps2RecompiledFunctionTableEnd = 0x1004;
extern const uint32_t g_ps2RecompiledFunctionTableSlotCount = 1;
PS2Runtime::RecompiledFunction g_ps2RecompiledFunctionTable[] = {nullptr};

namespace
{
int g_failures = 0;
void check(bool ok, const char *what)
{
    std::printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_failures;
}

using ps2x::native::Batch;
using ps2x::native::Kind;

// A made-up program at 0x100 (two NOP pairs, the first with the E bit) recognised by a marker word at 0x3F0.
constexpr uint32_t kMarker = 0x5EB2D00Du;
bool fakeMatch(const uint8_t *code, uint32_t pc, uint64_t, Kind &kind)
{
    uint32_t marker;
    std::memcpy(&marker, code + 0x3F0, 4);
    if ((pc != 0x100 && pc != 0x200) || marker != kMarker) return false;
    kind = Kind::Character;
    return true;
}
bool fakeDecode(const uint8_t *, const VU1State &, Kind kind, Batch &out)
{
    out.kind = kind;
    out.vertices.resize(3);
    for (auto &v : out.vertices) v.pos[2] = 10.0f;
    return true;
}
const uint8_t kBuilt[32] = {1, 0, 0, 0, 0, 0, 0, 0x10, 0x0E, 0, 0, 0, 0, 0, 0, 0,   // GIF tag: NLOOP 1, EOP, A+D
                            0x34, 0x12, 0, 0, 0, 0, 0, 0, 0x3F, 0, 0, 0, 0, 0, 0, 0};
bool fakeBuild(const uint8_t *, const VU1State &state, Kind, const Batch &, std::vector<uint8_t> &packet, uint32_t &clip)
{
    if (state.pc != 0x100) return false;   // the program at 0x200 "cannot be built"
    packet.assign(kBuilt, kBuilt + sizeof(kBuilt));
    clip = 0xABCDEFu;
    return true;
}

// Issue 135 step 1: another made-up program at 0x300 whose decoder gives the packet's values
bool directMatch(const uint8_t *code, uint32_t pc, uint64_t, Kind &kind)
{
    uint32_t marker;
    std::memcpy(&marker, code + 0x3F0, 4);
    if (pc != 0x300 || marker != kMarker) return false;
    kind = Kind::Character;
    return true;
}
bool fakeDirect(const uint8_t *, const VU1State &, Kind, Batch &batch, uint32_t &clip)
{
    batch.sent.resize(batch.vertices.size());
    std::memset(batch.header, 0, sizeof(batch.header));
    reinterpret_cast<uint8_t *>(batch.header)[0] = 0x5A;
    reinterpret_cast<uint8_t *>(batch.header)[63] = 0xA5;
    clip = 0x13579u;
    return true;
}

void writeProgram(uint8_t *code, uint32_t pc)
{
    const uint32_t pairs[4] = {0x8000033Cu, 0x400002FFu, 0x8000033Cu, 0x000002FFu};   // NOP/NOP[E], NOP/NOP
    std::memcpy(code + pc, pairs, sizeof(pairs));
}

void runtimeSkip()
{
    PS2Runtime rt;
    check(rt.memory().initialize(), "memory");
    uint8_t *code = rt.memory().getVU1Code();
    writeProgram(code, 0x100);
    writeProgram(code, 0x200);
    std::memcpy(code + 0x3F0, &kMarker, 4);
    rt.memory().write8(0x11008000u, code[0]);   // new code generation
    int calls = 0;
    std::vector<uint8_t> got;
    size_t meshVertices = 0;
    rt.memory().setNativePacketFn([&](const uint8_t *data, uint32_t size, std::shared_ptr<const Batch> mesh) {
        ++calls;
        got.assign(data, data + size);
        meshVertices = mesh ? mesh->vertices.size() : 0;
    });
    ps2x::native::registerProgramDecoder({&fakeMatch, &fakeDecode, &fakeBuild});
    auto &vu = rt.vu1();
    auto &n = ps2x::native::counters();
    const auto run = [&](uint32_t pc) {
        vu.execute(code, 16384, rt.memory().getVU1Data(), 16384, rt.gs(), &rt.memory(), pc, 0, 0, 100000);
    };

    ps2x::native::Scene::setSkipVu1(false);
    vu.state().clip = 0x123u;
    uint64_t before = vu.state().cycles;
    run(0x100);
    check(vu.state().cycles > before && calls == 0 && n.skipped[0] == 0, "skipping off: the program runs");

    ps2x::native::Scene::setSkipVu1(true);
    before = vu.state().cycles;
    run(0x100);
    check(vu.state().cycles == before, "skipping on: the program does not run");
    check(calls == 1 && got == std::vector<uint8_t>(kBuilt, kBuilt + sizeof(kBuilt)) && meshVertices == 3,
          "skipping on: the built packet goes to the GS with the batch");
    check(vu.state().clip == 0xABCDEFu, "skipping on: the run leaves the builder's CLIP register");
    check(n.skipped[0] == 1, "skipped runs counted");

    before = vu.state().cycles;
    run(0x200);
    check(vu.state().cycles > before && calls == 1 && n.skipped[0] == 1, "no packet built: the program runs");

    ps2x::native::Scene::setDrawNative(false);
    before = vu.state().cycles;
    run(0x100);
    check(vu.state().cycles > before && calls == 1, "NEW RENDERER off: the program runs");
    ps2x::native::Scene::setDrawNative(true);
    ps2x::native::Scene::setSkipVu1(false);

    // Issue 135 step 1: a decoder that gives the packet's values: the run is not executed and no packet is made, the
    // batch goes to the GS with its 4 header qwords; PS2X_MESH_DIRECT off: the program runs
    writeProgram(code, 0x300);
    rt.memory().write8(0x11008000u, code[0]);
    ps2x::native::registerProgramDecoder({&directMatch, &fakeDecode, nullptr, &fakeDirect});
    calls = 0;
    ps2x::native::Scene::setMeshDirect(true);
    vu.state().clip = 0x123u;
    before = vu.state().cycles;
    run(0x300);
    check(vu.state().cycles == before, "direct: the program does not run");
    check(calls == 1 && got.size() == 64 && got[0] == 0x5A && got[63] == 0xA5 && meshVertices == 3,
          "direct: the batch goes to the GS with its header qwords, no packet");
    check(vu.state().clip == 0x13579u && n.directRuns[0] == 1, "direct: the run leaves the decoder's CLIP register, counted");
    ps2x::native::Scene::setMeshDirect(false);
    before = vu.state().cycles;
    run(0x300);
    check(vu.state().cycles > before && calls == 1 && n.directRuns[0] == 1, "direct off: the program runs");
    ps2x::native::Scene::setMeshDirect(true);
}

// Issue 139: runs the stage copy draws are skipped. A made-up object program at 0x400 (kind Prop; its model key and
// Z mapping from data qword 0) and a made-up ground-patch program at 0x500 (layout from data qword 1.x, one A+D write).
bool objMatch(const uint8_t *code, uint32_t pc, uint64_t, Kind &kind)
{
    uint32_t marker;
    std::memcpy(&marker, code + 0x3F0, 4);
    if (marker != kMarker || (pc != 0x400 && pc != 0x500)) return false;
    kind = pc == 0x400 ? Kind::Prop : Kind::Terrain;
    return true;
}
bool objDecode(const uint8_t *, const VU1State &, Kind kind, Batch &out) { out.kind = kind; out.vertices.resize(3); return true; }
bool objSkipInfo(const uint8_t *data, const VU1State &state, Kind kind, ps2x::native::SkipInfo &out)
{
    uint64_t key;
    float za;
    std::memcpy(&key, data, 8);
    std::memcpy(&za, data + 8, 4);
    out.za = za;
    out.adCount = 0;
    out.groundLayout = 0;
    if (kind == Kind::Terrain)
    {
        uint32_t layout;
        std::memcpy(&layout, data + 16, 4);
        out.groundLayout = uint8_t(layout);
        out.adCount = 1;
        out.ad[0][0] = 0x1234;   // TEX0_1
        out.ad[0][1] = 0x06;
        return true;
    }
    out.modelKey = key;
    return state.pc == 0x400;
}
void replacedRuns()
{
    PS2Runtime rt;
    check(rt.memory().initialize(), "memory");
    uint8_t *code = rt.memory().getVU1Code();
    uint8_t *data = rt.memory().getVU1Data();
    writeProgram(code, 0x400);
    writeProgram(code, 0x500);
    std::memcpy(code + 0x3F0, &kMarker, 4);
    rt.memory().write8(0x11008000u, code[0]);
    ps2x::native::registerProgramDecoder({&objMatch, &objDecode, nullptr, nullptr, nullptr, &objSkipInfo});
    auto &vu = rt.vu1();
    auto &n = ps2x::native::counters();
    const uint64_t key = 0x1234567890ABCDEFull;
    const auto setRun = [&](uint64_t k, float za, uint32_t layout) {
        std::memcpy(data, &k, 8);
        std::memcpy(data + 8, &za, 4);
        std::memcpy(data + 16, &layout, 4);
    };
    const auto ran = [&](uint32_t pc) {
        const uint64_t before = vu.state().cycles;
        vu.execute(code, 16384, data, 16384, rt.gs(), &rt.memory(), pc, 0, 0, 100000);
        return vu.state().cycles > before;
    };
    auto objects = std::make_shared<ps2x::native::StageObjects>();
    objects->runKeys = {key};
    ps2x::native::setStageObjects(objects);
    ps2x::native::setStageGround(std::make_shared<ps2x::native::StageGround>());
    ps2x::native::Scene::setDrawNative(true);
    rt.memory().gs().vsyncTick.store(100);

    ps2x::native::Scene::setStageObjectsFull(false);
    ps2x::native::Scene::setStageGroundFull(false);
    setRun(0, -300.0f, 1);
    check(ran(0x500), "GAME: the ground pass's first grid patch runs");
    setRun(0, -300.0f, 3);
    check(ran(0x500), "GAME: a ground patch runs");
    setRun(key, -300.0f, 0);
    check(ran(0x400) && ran(0x400), "GAME: object runs run");
    check(n.replacedSkipped[0] == 0 && n.replacedSkipped[1] == 0, "GAME: nothing skipped");

    ps2x::native::Scene::setStageObjectsFull(true);
    ps2x::native::Scene::setStageGroundFull(true);
    ++n.objectFrames;        // the copies were drawn
    ++n.stageGroundFrames;
    rt.memory().gs().vsyncTick.store(101);
    ps2x::native::replacedOtherRun();   // another program: a new ground pass follows
    setRun(0, -300.0f, 3);
    check(ran(0x500) == false && n.replacedSkipped[1] == 1, "FULL: a block patch before the pass's first grid patch is skipped");
    setRun(0, -300.0f, 1);
    check(ran(0x500) && n.replacedKept[1] >= 1, "FULL: the pass's first grid patch runs");
    check(ran(0x500) && n.replacedSkipped[1] == 1, "FULL: the pass's next grid patch runs too (a frame's first is known on the GS side only)");
    setRun(0, -300.0f, 4);
    check(ran(0x500) == false && n.replacedSkipped[1] == 2, "FULL: a block patch after it is skipped");
    setRun(key, -300.0f, 0);
    check(ran(0x400), "FULL: the field's first object run runs (the look)");
    check(ran(0x400) == false && n.replacedSkipped[0] == 1, "FULL: the next object run of a stage model is skipped");
    setRun(key + 1, -300.0f, 0);
    check(ran(0x400), "FULL: a run of another model runs");
    setRun(key, -60.0f, 0);
    check(ran(0x400) && n.replacedKept[3] >= 1, "FULL: a run with another camera (the far view) runs");
    rt.memory().gs().vsyncTick.store(200);   // the copies not drawn for many fields
    setRun(key, -300.0f, 0);
    check(ran(0x400), "FULL: a new field's look run runs");
    check(ran(0x400) && n.replacedKept[2] >= 1, "FULL: copies not drawn lately: object runs run");
    ps2x::native::replacedOtherRun();
    setRun(0, -300.0f, 1);
    ran(0x500);
    setRun(0, -300.0f, 3);
    check(ran(0x500), "FULL: ground not drawn lately: patches run");
    ps2x::native::Scene::setStageObjectsFull(false);
    ps2x::native::Scene::setStageGroundFull(false);
    ps2x::native::setStageObjects(nullptr);
    ps2x::native::setStageGround(nullptr);
}

// Character program inputs: header at TOP (4 quadwords, the vertex count in the 4th), then per vertex
// (u, v, flag word, bones) and per bone (normal, bone base) and position; a bone's clip matrix (columns) at
// base + 296, its three light rows at base + 16.
struct CharInput
{
    std::vector<uint8_t> data = std::vector<uint8_t>(16384, 0);
    VU1State state{};
    void q(uint32_t a, float x, float y, float z, float w) { const float v[4] = {x, y, z, w}; std::memcpy(&data[a * 16], v, 16); }
    void qi(uint32_t a, float x, float y, int32_t z, int32_t w)
    {
        std::memcpy(&data[a * 16], &x, 4); std::memcpy(&data[a * 16 + 4], &y, 4);
        std::memcpy(&data[a * 16 + 8], &z, 4); std::memcpy(&data[a * 16 + 12], &w, 4);
    }
};

void characterBuilder()
{
    // camera: X = 500 x / z + 2048, Y = 250 y / z + 2048, Z = 100 + 1e6 / z (rows of the clip matrix)
    const float fx = 500, fy = 250, cx = 2048, cy = 2048, za = 100, zb = 1e6f;
    CharInput in;
    const uint32_t base = 0x80;
    const float m[4][4] = {{fx, 0, cx, 0}, {0, fy, cy, 0}, {0, 0, za, zb}, {0, 0, 1, 0}};
    for (int col = 0; col < 4; ++col) in.q(base + 296 + uint32_t(col), m[0][col], m[1][col], m[2][col], m[3][col]);
    in.q(base + 16, 1, 0, 0, 0);   // light rows: lane k of N.L from row k (lights 1..3 along x, y, z)
    in.q(base + 17, 0, 1, 0, 0);
    in.q(base + 18, 0, 0, 1, 0);
    const uint64_t tag[2] = {0x1000000000008002ull, 0xEull};
    std::memcpy(&in.data[0], tag, 16);
    in.q(1, 5, 0, 8, 0);
    in.q(2, 7, 0, 22, 0);
    const uint32_t n = 5;
    in.qi(3, 0, 0, 0, 0);
    std::memcpy(&in.data[3 * 16], &n, 4);
    // vertices: 0, 1 strip start (flag 0x8000); 2 normal; 3 behind the near plane; 4 outside the guard band; then 5..
    const float pos[5][3] = {{0, 0, 100}, {10, 0, 100}, {0, 10, 100}, {0, 0, 0.5f}, {1e6f, 0, 100}};
    uint32_t a = 4;
    for (uint32_t v = 0; v < n; ++v)
    {
        in.qi(a++, 0.25f * float(v), 0.5f, v < 2 ? 0x8000 : 0, 1);
        in.qi(a++, 0.6f, 0.0f, 0, int32_t(base));   // normal (0.6, 0, 0): light 1 only
        in.q(a++, pos[v][0], pos[v][1], pos[v][2], 1);
    }
    VU1State &s = in.state;
    s.top = 0;
    s.vf[2][2] = 1.0f;   // Q
    s.vf[2][3] = 1.0f;   // near: w must be above 1
    const uint32_t alpha = 0x80;
    std::memcpy(&s.vf[19][3], &alpha, 4);
    s.vf[25][2] = 2048.0f;   // guard band: |x - 2048 w| <= 2047 w
    s.vf[25][3] = 2047.0f;
    s.vi[10] = 0x7FFF;
    s.vi[15] = 0x8000;
    for (int ch = 0; ch < 3; ++ch)
    {
        s.vf[12][ch] = 100.0f; s.vf[13][ch] = 50.0f; s.vf[14][ch] = 25.0f;
        s.vf[15][ch] = 10.0f;  s.vf[29][ch] = 255.0f;
    }
    std::vector<uint8_t> packet;
    uint32_t clip = 0;
    check(ps2x::native::buildCharacterPacket(in.data.data(), s, packet, clip), "character packet built");
    check(packet.size() == (4 + 3 * n) * 16 && std::memcmp(packet.data(), in.data.data(), 64) == 0, "header quadwords as sent");
    const auto word = [&](uint32_t vertex, uint32_t reg, int lane) {
        uint32_t w;
        std::memcpy(&w, &packet[(4 + 3 * vertex + reg) * 16 + uint32_t(lane) * 4], 4);
        return w;
    };
    float st[3];
    std::memcpy(st, &packet[(4 + 3 * 2) * 16], 12);
    check(st[0] == 0.5f && st[1] == 0.5f && st[2] == 1.0f, "ST: u, v, Q");
    check(word(2, 1, 0) == 70 && word(2, 1, 3) == alpha, "colour: light 1 * N.L + ambient, alpha from vf19.w");
    const int32_t x2 = int32_t(word(2, 2, 0)), y2 = int32_t(word(2, 2, 1));
    check(x2 == int32_t(std::trunc((fx * 0 / 100 + cx) * 16)) && y2 == int32_t(std::trunc((fy * 10 / 100 + cy) * 16)),
          "XYZF2: clip position / w in 12.4");
    check((word(0, 2, 3) & 0xFFFF) == ((0x8000 + 0x7FFF) & 0xFFFF) && (word(2, 2, 3) & 0xFFFF) == 0x7FFF,
          "XYZF2 w: the flag word + vi10 (strip start: ADC)");
    check((word(3, 2, 3) & 0xFFFF) == ((0x8000 + 0x7FFF) & 0xFFFF), "behind the near plane: left out (vi15 + vi10)");
    check((word(4, 2, 3) & 0xFFFF) == ((0x8000 + 0x7FFF) & 0xFFFF) && clip != 0, "outside the guard band: left out, CLIP set");
}
} // namespace

int main()
{
    setenv("PS2X_NATIVE_SCENE", "2", 1);
    runtimeSkip();
    characterBuilder();
    replacedRuns();   // issue 139
    std::printf("%s (%d failed)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
