// DW5XL-TEST: renders frames of a PS2X_GS_RECORD recording offline, so one
// frame can be studied repeatedly with either renderer.
//
//   dw5xl_gsrender <rec> <cpu|vulkan> <outdir> <tick>[,<tick>...]
//                  [--fb fbp,fbw,width,height] [--stop-at record] [--skip a-b[,a-b...]]
//                  [--probe x,y[;x,y...] --z zbp,zpsm] [--native]
//
// The recording must start with an Initialize record (full recordings, or
// windowed ones made with PS2X_GS_RECORD_FROM, which snapshot VRAM when the
// window opens). At each listed Present tick it writes:
//   <outdir>/tick<N>.present.ppm  the backend's presentation frame
//   <outdir>/tick<N>.fb.ppm       the PSMCT32 buffer given by --fb (default:
//                                 the draw target of the last Submit)
// --stop-at writes tick<N>.fb.ppm right before that record instead (for
// following one frame draw by draw); --skip leaves out Submit records.
// --probe prints the colour (and with --z the depth) of those pixels at the stop.
// Issue 101: a recording made with PS2X_NATIVE_SCENE=2 holds the natively drawn batches (SubmitNative); by default
// they are replayed as the PS2 triangles they replace, with --native by the native renderer (Vulkan only), so the
// same frame can be compared both ways (tools/debug/compare_frames.py).

#include "runtime/native/native_scene.h"
#include "gs/gs_record_format.h"
#include "gs/gs_ui_layer_mode.h"   // issue 103 step 4
#include "runtime/gs/gs_cpu_backend.h"
#include "runtime/gs/gs_vulkan_backend.h"
#include "runtime/gs/gs_frame_queue.h"
#include "runtime/gs/gs_render_stream.h"
#include "runtime/gs/vulkan_pipeline_stats.h"
#include "ps2_runtime.h"
#include "runtime/gs/ps2_gs_psmct32.h"

#include <algorithm>
#include <cfenv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{
    using namespace GSRecord;

    struct FbSpec
    {
        uint32_t fbp = 0, fbw = 0, width = 0, height = 0;
        bool set = false;
    };

    void writePpm(const std::string &path, const std::vector<uint8_t> &rgba, uint32_t width, uint32_t height,
                  uint32_t strideBytes)
    {
        std::FILE *file = std::fopen(path.c_str(), "wb");
        if (!file)
            throw std::runtime_error("cannot write " + path);
        std::fprintf(file, "P6\n%u %u\n255\n", width, height);
        for (uint32_t y = 0; y < height; ++y)
            for (uint32_t x = 0; x < width; ++x)
                std::fwrite(&rgba[y * strideBytes + x * 4u], 1u, 3u, file);
        std::fclose(file);
        std::printf("wrote %s (%ux%u)\n", path.c_str(), width, height);
    }

    void writeFb(const std::string &path, const GSRasterBackend &backend, const FbSpec &fb)
    {
        std::vector<uint8_t> vram;
        backend.SnapshotVram(vram);
        std::vector<uint8_t> rgba(size_t(fb.width) * fb.height * 4u);
        for (uint32_t y = 0; y < fb.height; ++y)
            for (uint32_t x = 0; x < fb.width; ++x)
            {
                const uint32_t addr = GSPSMCT32::addrPSMCT32(fb.fbp * 32u, fb.fbw, x, y) & (uint32_t(vram.size()) - 1u);
                std::memcpy(&rgba[(size_t(y) * fb.width + x) * 4u], &vram[addr], 4u);
            }
        writePpm(path, rgba, fb.width, fb.height, fb.width * 4u);
    }
}

int main(int argc, char **argv)
{
    if (argc < 5)
    {
        std::fprintf(stderr, "usage: %s <rec> <cpu|vulkan> <outdir> <tick>[,<tick>...] [--fb fbp,fbw,w,h] "
                             "[--native] [--filter 0|2|4|8|16] [--effect-view ao|gi|depth|normal|rim] [--ao-strength x] [--gi-strength x] [--stop-at record] [--skip a-b[,a-b...]]\n", argv[0]);
        return 2;
    }
    try
    {
        const std::string recPath = argv[1], which = argv[2], outDir = argv[3];
        std::set<uint64_t> ticks;
        for (char *tok = std::strtok(argv[4], ","); tok; tok = std::strtok(nullptr, ","))
            ticks.insert(std::strtoull(tok, nullptr, 10));
        FbSpec fb;
        uint64_t stopAt = UINT64_MAX;
        std::vector<std::pair<uint64_t, uint64_t>> skips;
        std::vector<std::pair<uint32_t, uint32_t>> probes;
        uint32_t zbp = 0, zpsm = 0;
        bool haveZ = false;
        bool native = false;
        uint64_t nativeRecords = 0, nativeDrawn = 0, gameFrames = 0;
        // DW5XL-DEBUG issue 103 (test aid, --frames-at-clears): recordings before v4 have no frame records; one is made
        // before each full clear of the buffer the native batches draw into (where the renderer starts its frames)
        bool framesAtClears = false;
        uint32_t sceneFbp = ~0u;
        // --frames-before-copy: where the game's record is expected (the end of its battle frame routine): before the
        // first draw into the shown buffer after the frame's native batches (DW5 copies its finished picture there)
        bool framesBeforeCopy = false, nativeSinceRecord = false;
        uint32_t shownFbp = ~0u;   // issue 103: GameFrame records replayed
        for (int i = 5; i < argc; ++i)
        {
            const std::string arg = argv[i];
            if (arg == "--fb" && i + 1 < argc)
            {
                if (std::sscanf(argv[++i], "%u,%u,%u,%u", &fb.fbp, &fb.fbw, &fb.width, &fb.height) != 4)
                    throw std::runtime_error("--fb wants fbp,fbw,width,height");
                fb.set = true;
            }
            else if (arg == "--stop-at" && i + 1 < argc)
                stopAt = std::strtoull(argv[++i], nullptr, 10);
            else if (arg == "--skip" && i + 1 < argc)
            {
                for (char *tok = std::strtok(argv[++i], ","); tok; tok = std::strtok(nullptr, ","))
                {
                    uint64_t a = 0, b = 0;
                    if (std::sscanf(tok, "%lu-%lu", &a, &b) == 2)
                        skips.emplace_back(a, b);
                    else
                        skips.emplace_back(std::strtoull(tok, nullptr, 10), std::strtoull(tok, nullptr, 10));
                }
            }
            else if (arg == "--probe" && i + 1 < argc)
            {
                for (char *tok = std::strtok(argv[++i], ";"); tok; tok = std::strtok(nullptr, ";"))
                {
                    uint32_t x = 0, y = 0;
                    if (std::sscanf(tok, "%u,%u", &x, &y) == 2)
                        probes.emplace_back(x, y);
                }
            }
            else if (arg == "--z" && i + 1 < argc)
                haveZ = std::sscanf(argv[++i], "%u,%u", &zbp, &zpsm) == 2;
            else if (arg == "--native")
                native = true;
            else if (arg == "--frames-at-clears")   // issue 103 (test aid): a synthetic frame record before each scene clear
                framesAtClears = true;
            else if (arg == "--no-shadows")   // issue 103 (test aid): the renderer's shadows off
                ps2x::native::Scene::setShadows(false);
            else if (arg == "--frames-before-copy")   // issue 103 (test aid): ... before the frame's copy into the shown buffer
                framesBeforeCopy = true;
            else if (arg == "--set" && i + 1 < argc)   // issue 103: a PC SETTINGS -> RENDERER switch, name=on|off
            {
                const std::string kv = argv[++i];
                const auto eq = kv.find('=');
                const std::string key = kv.substr(0, eq), value = eq == std::string::npos ? "" : kv.substr(eq + 1);
                if (key == "rt")   // issue 116: ray tracing on|off
                {
                    if (value != "on" && value != "off") throw std::runtime_error("--set rt=on|off");
                    ps2x::native::Scene::setRayTracing(value == "on");
                    continue;
                }
                if (key == "rt_shadows" || key == "rt_occlusion" || key == "rt_lights" || key == "rt_bounce" || key == "rt_reflections")
                {
                    using S = ps2x::native::Scene;
                    const uint32_t bit = key == "rt_shadows" ? S::RtShadows : key == "rt_occlusion" ? S::RtOcclusion
                                       : key == "rt_lights" ? S::RtLights : key == "rt_bounce" ? S::RtBounce : S::RtReflections;
                    if (value != "on" && value != "off") throw std::runtime_error("--set " + key + "=on|off");
                    S::setRayTracingMask(value == "on" ? (S::rayTracingMask() | bit) : (S::rayTracingMask() & ~bit));
                    continue;
                }
                if (key == "ground")   // issue 131: game|modern (acts on decoded terrain: not on a replay of plain triangles)
                {
                    if (value != "game" && value != "modern") throw std::runtime_error("--set ground=game|modern");
                    ps2x::native::Scene::setGroundModern(value == "modern");
                    ps2x::native::Scene::setParallax(value == "modern");
                    continue;
                }
                if (key == "parallax")   // issue 126: GROUND DEPTH on|off (acts on decoded terrain: not on a replay of
                {                        // plain triangles)
                    if (value != "on" && value != "off") throw std::runtime_error("--set parallax=on|off");
                    ps2x::native::Scene::setParallax(value == "on");
                    continue;
                }
                if (key == "sky")   // issue 114: game|new
                {
                    if (value != "game" && value != "new") throw std::runtime_error("--set sky=game|new");
                    ps2x::native::Scene::setSkyMode(value == "new" ? 1 : 0);
                    continue;
                }
                if (key == "lights" || key == "effect_shadows" || key == "fire_look")   // issue 112
                {
                    const bool on = value == "on" || value == "new";
                    if (!on && value != "off" && value != "game")
                        throw std::runtime_error("--set lights=on|off, effect_shadows=on|off, fire_look=game|new");
                    if (key == "lights") ps2x::native::Scene::setEffectLights(on);
                    else if (key == "effect_shadows") ps2x::native::Scene::setEffectShadows(on);
                    else ps2x::native::Scene::setFireLook(on ? 1 : 0);
                    continue;
                }
                if (key == "bloom")   // issue 111: off|low|medium|high
                {
                    const char *names[4] = {"off", "low", "medium", "high"};
                    int level = -1;
                    for (int q = 0; q < 4; ++q) if (value == names[q]) level = q;
                    if (level < 0) throw std::runtime_error("--set bloom=off|low|medium|high");
                    ps2x::native::Scene::setBloom(level);
                    continue;
                }
                if (key == "shadow_angle")   // issue 110 step 2: game|45|60
                {
                    if (value != "game" && value != "45" && value != "60") throw std::runtime_error("--set shadow_angle=game|45|60");
                    ps2x::native::Scene::setShadowAngle(value == "game" ? 0 : value == "60" ? 60 : 45);
                    continue;
                }
                if (key == "shadow_quality")   // issue 106: off|low|medium|high|ultra
                {
                    const char *names[5] = {"off", "low", "medium", "high", "ultra"};
                    int level = -1;
                    for (int q = 0; q < 5; ++q) if (value == names[q]) level = q;
                    if (level < 0) throw std::runtime_error("--set shadow_quality=off|low|medium|high|ultra");
                    ps2x::native::Scene::setShadowQuality(level);
                    continue;
                }
                if (key == "aa")   // issue 101 M3: ANTI-ALIASING off|smaa|taa
                {
                    if (value != "off" && value != "smaa" && value != "taa") throw std::runtime_error("--set aa=off|smaa|taa");
                    ps2x::native::Scene::setAntiAliasing(value == "taa" ? 2 : value == "smaa" ? 1 : 0);
                    continue;
                }
                if (key == "specular" && value == "pbr")   // issue 118
                {
                    ps2x::native::Scene::setSpecular(true);
                    ps2x::native::Scene::setSpecularPbr(true);
                    continue;
                }
                if (key == "stage_ground")   // issue 133: game|full; a replay knows no stage (recordings carry none), so
                {                            // FULL changes nothing unless one is set
                    if (value != "game" && value != "full") throw std::runtime_error("--set stage_ground=game|full");
                    ps2x::native::Scene::setStageGroundFull(value == "full");
                    continue;
                }
                if (value != "on" && value != "off") throw std::runtime_error("--set " + kv + ": name=on|off");
                const bool on = value == "on";
                namespace n = ps2x::native;
                if (key == "shading") n::Scene::setPerPixelLighting(on);
                else if (key == "specular") { n::Scene::setSpecular(on); n::Scene::setSpecularPbr(false); }
                else if (key == "shadows") n::Scene::setShadows(on);
                else if (key == "occlusion") n::Scene::setAmbientOcclusion(on);
                else if (key == "bounce") n::Scene::setGlobalIllumination(on);
                else if (key == "terrain") n::Scene::setNativeTerrain(on);
                else if (key == "buildings") n::Scene::setNativeBuildings(on);
                else if (key == "props") n::Scene::setNativeProps(on);
                else if (key == "world") { n::Scene::setNativeTerrain(on); n::Scene::setNativeBuildings(on); n::Scene::setNativeProps(on); }
                else throw std::runtime_error("--set: shading|specular|shadows|shadow_quality|shadow_angle|bloom|lights|effect_shadows|fire_look|sky|occlusion|bounce|terrain|buildings|props|world, aa=off|smaa|taa, stage_ground=game|full");
            }
            else if (arg == "--filter" && i + 1 < argc)   // issue 101 M2: texture filtering, 0 (as the PS2), 2..16
                ps2x::native::Scene::setTextureFilter(std::atoi(argv[++i]));
            else if ((arg == "--ao-strength" || arg == "--gi-strength") && i + 1 < argc)   // issue 105 (A3): samples
            {
                const float v = float(std::atof(argv[++i]));
                if (arg == "--ao-strength") ps2x::native::Scene::setEffectStrength(v, ps2x::native::Scene::giStrength());
                else ps2x::native::Scene::setEffectStrength(ps2x::native::Scene::aoStrength(), v);
            }
            else if (arg == "--effect-view" && i + 1 < argc)   // DW5XL-DEBUG issue 105 (A1): as PS2X_EFFECT_VIEW
            {
                const std::string name = argv[++i];
                const auto view = ps2x::native::Scene::parseEffectView(name.c_str());
                if (view == ps2x::native::Scene::EffectView::Off && name != "off")
                    throw std::runtime_error("--effect-view: ao|gi|depth|normal|rim|off");
                ps2x::native::Scene::setEffectView(view);
            }
            else
                throw std::runtime_error("unknown option " + arg);
        }
        if (native)
        {
#ifdef _WIN32
            _putenv_s("PS2X_NATIVE_SCENE", "2");
#else
            setenv("PS2X_NATIVE_SCENE", "2", 1);
#endif
        }
        {
            // textures for native drawing come from the texture replacer, which starts once a game is known
            PS2Runtime::IoPaths paths = PS2Runtime::getIoPaths();
            if (paths.elfPath.empty()) paths.elfPath = recPath;
            PS2Runtime::setIoPaths(paths);
        }

        std::unique_ptr<GSRasterBackend> backend;
        if (which == "cpu")
            backend = std::make_unique<GSCpuBackend>();
        else if (which == "vulkan")
            backend = std::make_unique<GSVulkanBackend>();
        else
            throw std::runtime_error("backend must be cpu or vulkan");
        // Issue 103 step 1: as in the game, the frame queue in front of the renderer (only acts on GameFrame
        // records, v4 recordings; PS2X_FRAME_QUEUE=0: none)
        if (native && frameQueueWanted()) backend = makeFrameQueueBackend(std::move(backend));
        // issue 135 step 7: the renderer on its own thread, as in the game (PS2X_RENDER_THREAD=1)
        else if (native && renderStreamWanted())
        {
            backend = makeRenderStreamBackend(std::move(backend));
            std::printf("render stream: on\n");
        }

        std::FILE *file = std::fopen(recPath.c_str(), "rb");
        if (!file)
            throw std::runtime_error("cannot open " + recPath);
        std::setvbuf(file, nullptr, _IOFBF, 1u << 22u);
        char magic[8]{};
        uint32_t header[2]{};
        if (std::fread(magic, 1u, 8u, file) != 8u || std::memcmp(magic, kMagic, 8u) != 0 ||
            std::fread(header, sizeof(header), 1u, file) != 1u || !supportedVersion(header[0]))
            throw std::runtime_error("not a GS recording in format v3 or v4");

        std::vector<uint8_t> vram(4u << 20u);
        std::vector<uint8_t> payload;
        bool initialized = false;
        uint64_t index = 0, lastTick = 0;
        FbSpec lastTarget;
        for (;; ++index)
        {
            uint8_t op = 0;
            uint32_t size = 0;
            if (std::fread(&op, 1u, 1u, file) != 1u || std::fread(&size, 4u, 1u, file) != 1u)
                break;
            payload.resize(size);
            if (size && std::fread(payload.data(), 1u, size, file) != size)
                break;
            Reader in{payload.data(), payload.data() + payload.size()};
            ps2x::native::counters().replayRecord = index;   // DW5XL-DEBUG issue 103 A2 (PS2X_WRITEBACK_TRACE)
            if (index == stopAt)
            {
                const FbSpec &target = fb.set ? fb : lastTarget;
                for (const auto &[x, y] : probes)
                {
                    const uint32_t c = backend->ReadVram(0u, target.fbp * 32u, target.fbw, x, y);
                    std::printf("probe %u,%u rgba=%08x", x, y, c);
                    if (haveZ)
                        std::printf(" z=%u", backend->ReadVram(zpsm, zbp * 32u, target.fbw, x, y));
                    std::printf("\n");
                }
                writeFb(outDir + "/tick" + std::to_string(lastTick) + ".at" + std::to_string(index) + ".fb.ppm",
                        *backend, fb.set ? fb : lastTarget);
                return 0;
            }
            switch (static_cast<Op>(op))
            {
            case Op::Initialize:
            {
                uint32_t vsize = 0;
                uint64_t hash = 0;
                in.raw(vsize);
                in.raw(hash);
                if (vsize != vram.size())
                    throw std::runtime_error("unexpected VRAM size in Initialize");
                std::memcpy(vram.data(), in.cur, vsize);
                backend->Initialize(vram.data(), vsize);
                initialized = true;
                std::printf("record %lu: Initialize (VRAM snapshot)\n", (unsigned long)index);
                break;
            }
            case Op::Reset:
                if (initialized) backend->Reset();
                break;
            case Op::SubmitNative:
            {
                uint8_t accepted = 0;
                int32_t round = 0;
                in.get(accepted);
                in.get(round);
                GSNativeDraw draw;
                getNative(in, draw);
                ++nativeRecords;
                if (!initialized || !accepted)   // refused when recorded: its triangles follow as Submit records
                    break;
                const int saved = std::fegetround();
                std::fesetround(round);
                if (!draw.triangles.empty()) sceneFbp = draw.triangles.front().state.context.frame.fbp;
                nativeSinceRecord = true;
                if (!native || !backend->SubmitNative(draw))
                    for (const GSPrimitiveBatch &batch : draw.triangles)
                        backend->Submit(batch);
                else
                    ++nativeDrawn;
                std::fesetround(saved);
                break;
            }
            case Op::Submit:
            {
                int32_t round = 0;
                GSPrimitiveBatch batch{};
                in.get(round);
                in.get(batch);
                bool skip = false;
                for (const auto &[a, b] : skips)
                    skip |= index >= a && index <= b;
                if (!initialized || skip)
                    break;
                if (framesBeforeCopy && nativeSinceRecord && batch.state.context.frame.fbp == shownFbp)
                {
                    GSGameFrame frame;
                    frame.id = ++gameFrames;
                    nativeSinceRecord = false;
                    backend->EndGameFrame(frame);
                }
                if (framesAtClears && batch.state.prim.type == GS_PRIM_SPRITE && !batch.state.prim.tme &&
                    !batch.state.prim.abe && batch.state.context.frame.fbp == sceneFbp && batch.vertexCount >= 2)
                {
                    const GSContext &c = batch.state.context;
                    const float ofx = c.xyoffset.ofx / 16.0f, ofy = c.xyoffset.ofy / 16.0f;
                    const GSVertex &a = batch.vertices[0], &b = batch.vertices[1];
                    if (std::min(a.x, b.x) - ofx <= float(c.scissor.x0) && std::min(a.y, b.y) - ofy <= float(c.scissor.y0) &&
                        std::max(a.x, b.x) - ofx > float(c.scissor.x1) && std::max(a.y, b.y) - ofy > float(c.scissor.y1))
                    {
                        GSGameFrame frame;
                        frame.id = ++gameFrames;
                        backend->EndGameFrame(frame);
                    }
                }
                const int saved = std::fegetround();
                std::fesetround(round);
                backend->Submit(batch);
                std::fesetround(saved);
                const GSFrameReg &frame = batch.state.context.frame;
                lastTarget = {frame.fbp, frame.fbw, frame.fbw * 64u,
                              uint32_t(batch.state.context.scissor.y1) + 1u, true};
                break;
            }
            case Op::LoadClut:
            {
                GSTex0Reg tex0{};
                GSTexClutReg clut{};
                in.get(tex0);
                in.get(clut);
                if (initialized) backend->LoadClut(tex0, clut);
                break;
            }
            case Op::BeginTransfer:
            {
                GSTransferCommand command{};
                in.get(command);
                if (initialized) backend->BeginTransfer(command);
                break;
            }
            case Op::UploadImage:
            {
                uint32_t bytes = 0;
                in.raw(bytes);
                if (initialized) backend->UploadImage(in.cur, bytes);
                break;
            }
            case Op::Flush:
                if (initialized) backend->Flush();
                break;
            case Op::TextureFlush:
                if (initialized) backend->TextureFlush();
                break;
            case Op::Sync:
            {
                uint8_t reason = 0;
                in.get(reason);
                if (initialized) backend->Sync(static_cast<GSSyncReason>(reason));
                break;
            }
            case Op::Present:
            {
                GSPresentationRequest request{};
                in.get(request);
                // issue 103 A1: recordings before 2026-12-15 have a padding byte where the stamp as of the last record is
                if (request.fieldTargetAtRecord != 0 && request.fieldTargetAtRecord != 1) request.fieldTargetAtRecord = -1;
                lastTick = request.vsyncTick;
                shownFbp = uint32_t((request.pmode & 1u) ? request.dispfb1 & 0x1FFu : request.dispfb2 & 0x1FFu);
                if (!initialized)
                    break;
                const PresentationFrame frame = backend->Present(request);
                if (ticks.count(request.vsyncTick))
                {
                    const std::string stem = outDir + "/tick" + std::to_string(request.vsyncTick);
                    if (frame)
                        writePpm(stem + ".present.ppm", frame.pixels, frame.width, frame.height,
                                 frame.strideBytes ? frame.strideBytes : frame.width * 4u);
                    writeFb(stem + ".fb.ppm", *backend, fb.set ? fb : lastTarget);
                    ticks.erase(request.vsyncTick);
                    // DW5XL-DEBUG issue 103 (A4): Vulkan pipelines built so far (all devices; times are this PC's)
                    std::printf("tick %lu: pipelines: %s\n", (unsigned long)request.vsyncTick,
                                ps2x::vkpipe::format(ps2x::vkpipe::totals()).c_str());
                    if (nativeRecords)
                        std::printf("tick %lu: native batches %llu, drawn natively %llu, game frames %llu\n", (unsigned long)request.vsyncTick,
                                    (unsigned long long)nativeRecords, (unsigned long long)nativeDrawn, (unsigned long long)gameFrames);
                    if (native)
                    {
                        // Issue 101 scene pass: totals up to this tick (plain: GS draws taken natively; fallback:
                        // left to paraLLEl-GS; groups: hand-overs between the two)
                        const auto &n = ps2x::native::counters();
                        std::printf("tick %lu: scene pass: plain %llu, fallback %llu, refused %llu (last at line %u), groups %llu, "
                                    "draw calls %llu\n", (unsigned long)request.vsyncTick, (unsigned long long)n.plain.load(),
                                    (unsigned long long)n.fallback.load(), (unsigned long long)n.refused.load(),
                                    n.refuseLine.load(), (unsigned long long)n.groups.load(),
                                    (unsigned long long)n.drawCalls.load());
                        std::printf("  groups ended by: target/feedback %llu, ground passes %llu, fallback %llu, upload %llu, other %llu\n",
                                    (unsigned long long)n.ended[0].load(), (unsigned long long)n.ended[1].load(),
                                    (unsigned long long)n.ended[2].load(), (unsigned long long)n.ended[3].load(),
                                    (unsigned long long)n.ended[4].load());
                        std::printf("  pictures: loaded from VRAM %llu, written back %llu, read as textures %llu, copied %llu\n",
                                    (unsigned long long)n.pictureLoads.load(), (unsigned long long)n.pictureStores.load(),
                                    (unsigned long long)n.pictureTextures.load(), (unsigned long long)n.pictureCopies.load());
                        {
                            // issue 103 A2: pictures written back, by who asked
                            std::string reasons;
                            for (uint32_t r = 0; r < ps2x::native::Counters::WbCount; ++r)
                                if (const uint64_t k = n.writeBacks[r].load())
                                    reasons += std::string(reasons.empty() ? "" : ", ") + ps2x::native::kWriteBackNames[r] + " " + std::to_string(k);
                            std::printf("  written back by: {%s}\n", reasons.c_str());
                        }
                        {
                            // issue 102 step 0: what still needs paraLLEl-GS
                            std::string refusals;
                            for (uint32_t r = 0; r < ps2x::native::Counters::RefuseCount; ++r)
                                if (const uint64_t k = n.refusedBy[r].load())
                                    refusals += std::string(refusals.empty() ? "" : ", ") + ps2x::native::kRefusalNames[r] + " " + std::to_string(k);
                            std::printf("  census: refused {%s}; transfers up %llu, read %llu, copy %llu; palettes %llu; "
                                        "shown picture %llu, scanout %llu, cpu %llu; copy source taken %llu, shown %llu\n", refusals.c_str(),
                                        (unsigned long long)n.transfers[0].load(), (unsigned long long)n.transfers[1].load(),
                                        (unsigned long long)n.transfers[2].load(), (unsigned long long)n.clutLoads.load(),
                                        (unsigned long long)n.shownPicture.load(), (unsigned long long)n.shownScanout.load(),
                                        (unsigned long long)n.shownCpu.load(), (unsigned long long)n.shownCopies.load(),
                                        (unsigned long long)n.shownFromSource.load());
                        }
                        if (n.gpuGroups.load())   // DW5XL-DEBUG issue 103 (perf): GPU time of the native passes (needs PS2X_GPU_TIMES=1)
                            std::printf("  gpu: load %.3f ms, shadow map %.3f ms, effects %.3f ms (shadows on the ground %.3f ms), draws %.3f ms, write-back %.3f ms, smaa %.3f ms (%llu groups)\n",
                                        n.gpuNs[0].load() / 1e6, n.gpuNs[1].load() / 1e6, n.gpuNs[2].load() / 1e6,
                                        n.gpuShadowApplyNs.load() / 1e6,
                                        n.gpuNs[3].load() / 1e6, n.gpuNs[4].load() / 1e6, (unsigned long long)n.gpuGroups.load());
                        if (n.aaPasses.load())   // issue 101 M3
                            std::printf("  anti-aliasing: smaa passes %llu, smaa %.3f ms\n", (unsigned long long)n.aaPasses.load(), n.gpuAaNs.load() / 1e6);
                        // issue 105 (A2): occlusion and bounce light, and where they ran
                        if (n.gpuGroups.load() || n.effectsAt[0].load() + n.effectsAt[1].load() + n.effectsAt[2].load() + n.effectsAt[3].load())
                            std::printf("  effects: occlusion %.3f ms, bounce light %.3f ms; ran at hud/read/frame end/write-back %llu/%llu/%llu/%llu\n",
                                        n.gpuAoNs.load() / 1e6, n.gpuGiNs.load() / 1e6,
                                        (unsigned long long)n.effectsAt[0].load(), (unsigned long long)n.effectsAt[1].load(),
                                        (unsigned long long)n.effectsAt[2].load(), (unsigned long long)n.effectsAt[3].load());
                        if (ps2x::native::Scene::rayTracing())   // issue 116
                            std::printf("  rt: %s, scenes %llu (triangles %llu, draws %llu), empty %llu, passes shadows/occlusion/lights/bounce %llu/%llu/%llu/%llu, "
                                        "build %.3f ms, shadows %.3f ms, reflections %llu passes %.3f ms\n",
                                        ps2x::native::Scene::rayTracingSupported() ? "available" : "not available",
                                        (unsigned long long)n.rtScenes.load(), (unsigned long long)n.rtTriangles.load(),
                                        (unsigned long long)n.rtBatches.load(), (unsigned long long)n.rtEmpty.load(),
                                        (unsigned long long)n.rtPasses[0].load(), (unsigned long long)n.rtPasses[1].load(),
                                        (unsigned long long)n.rtPasses[2].load(), (unsigned long long)n.rtPasses[3].load(),
                                        n.gpuRtBuildNs.load() / 1e6, n.gpuRtNs.load() / 1e6,
                                        (unsigned long long)n.rtPasses[4].load(), n.gpuRtReflectNs.load() / 1e6);
                        if (n.shineDraws.load())   // issue 108 / 118
                            std::printf("  specular: %s, shine-mapped draws %llu, with a .pbr map %llu\n",
                                        ps2x::native::Scene::specularPbr() ? "pbr" : "on",
                                        (unsigned long long)n.shineDraws.load(), (unsigned long long)n.pbrDraws.load());
                        if (n.parallaxDraws.load())   // issue 126
                            std::printf("  ground depth: draws with a height map %llu\n", (unsigned long long)n.parallaxDraws.load());
                        if (n.skyDraws.load() || n.skyPasses.load())   // issue 114
                            std::printf("  sky: game sky draws left out %llu, sky passes %llu (with the world's rotation %llu), sun passes %llu\n",
                                        (unsigned long long)n.skyDraws.load(), (unsigned long long)n.skyPasses.load(),
                                        (unsigned long long)n.skyWithRotation.load(), (unsigned long long)n.sunPasses.load());
                        if (n.effectDraws[1].load() || n.effectDraws[2].load() || n.effectDraws[3].load())   // issue 112
                            std::printf("  effect lights: draws fire/spark/musou %llu/%llu/%llu, lights %llu, capped %llu, flame volumes %llu, "
                                        "fire draws left out %llu, passes %llu, gpu %.3f ms\n",
                                        (unsigned long long)n.effectDraws[1].load(), (unsigned long long)n.effectDraws[2].load(),
                                        (unsigned long long)n.effectDraws[3].load(), (unsigned long long)n.effectLights.load(),
                                        (unsigned long long)n.effectLightsCapped.load(), (unsigned long long)n.fireVolumes.load(),
                                        (unsigned long long)n.fireDrawsSkipped.load(), (unsigned long long)n.effectLightPasses.load(),
                                        n.gpuLightsNs.load() / 1e6);
                        if (n.packFlames[1].load() || n.packFlames[2].load())   // issue 122
                            std::printf("  pack flames: torch %llu, brazier %llu\n", (unsigned long long)n.packFlames[1].load(),
                                        (unsigned long long)n.packFlames[2].load());
                        if (n.bloomCaptures.load() || n.bloomPasses.load())   // issue 111
                            std::printf("  bloom: level %d, captures %llu, passes %llu, dropped %llu, gpu %.3f ms\n",
                                        ps2x::native::Scene::bloom(), (unsigned long long)n.bloomCaptures.load(),
                                        (unsigned long long)n.bloomPasses.load(), (unsigned long long)n.bloomDropped.load(),
                                        n.gpuBloomNs.load() / 1e6);
                        if (n.taaPasses.load())   // issue 101 M3 step 2: TAA resolves (GPU time with PS2X_GPU_TIMES=1, part of effects)
                            std::printf("  taa: resolves %llu, without history %llu, camera motion record/ground/none %llu/%llu/%llu, "
                                        "depth saved %llu, gpu %.3f ms\n",
                                        (unsigned long long)n.taaPasses.load(), (unsigned long long)n.taaNoHistory.load(),
                                        (unsigned long long)n.taaMotion[0].load(), (unsigned long long)n.taaMotion[1].load(),
                                        (unsigned long long)n.taaMotion[2].load(), (unsigned long long)n.taaDepthSaves.load(),
                                        n.gpuTaaNs.load() / 1e6);
                        if (const uint64_t looked = n.texHits.load() + n.texMisses.load() + n.texStale.load())
                            // issue 103 step 3: the texture cache (PS2X_TEXTURE_CACHE=1)
                            std::printf("  texture cache: hits %llu (%.1f %%), new %llu, changed %llu, decodes %llu, "
                                        "evicted %llu; kept %llu images, %.1f MB\n",
                                        (unsigned long long)n.texHits.load(), 100.0 * double(n.texHits.load()) / double(looked),
                                        (unsigned long long)n.texMisses.load(), (unsigned long long)n.texStale.load(),
                                        (unsigned long long)n.texDecodes.load(), (unsigned long long)n.texEvicted.load(),
                                        (unsigned long long)n.texEntries.load(), double(n.texBytes.load()) / 1048576.0);
                        if (n.shadowMaps.load())
                        {
                            std::printf("  shadow maps %llu, casters per map %llu .. %llu triangles\n",
                                        (unsigned long long)n.shadowMaps.load(), (unsigned long long)n.shadowCastersMin.load(),
                                        (unsigned long long)n.shadowCastersMax.load());
                            // issue 106: the last frame's maps (texel in view units, casters), casters no map drew
                            const char *levels[5] = {"off", "low", "medium", "high", "ultra"};
                            std::string maps;
                            for (uint32_t i = 0; i < std::min<uint32_t>(n.shadowCascades.load(), 4u); ++i)
                            {
                                char buf[96];
                                std::snprintf(buf, sizeof(buf), "%s%.2f units/texel %llu casters", maps.empty() ? "" : "; ",
                                              double(n.shadowTexel[i].load()), (unsigned long long)n.shadowCasters[i].load());
                                maps += buf;
                            }
                            std::printf("  shadow quality %s: {%s}; left out in view %llu, beyond the last %llu; snapped record/motion/view %llu/%llu/%llu\n",
                                        levels[std::min<uint32_t>(n.shadowLevel.load(), 4u)], maps.c_str(),
                                        (unsigned long long)n.shadowLeftOut.load(), (unsigned long long)n.shadowBeyond.load(),
                                        (unsigned long long)n.shadowSnap[0].load(), (unsigned long long)n.shadowSnap[1].load(),
                                        (unsigned long long)n.shadowSnap[2].load());
                        }
                        if (n.blobShadowsSkipped.load())   // issue 103: the game's round shadows left out (SHADOWS on)
                            std::printf("  game blob shadows left out: %llu triangles\n", (unsigned long long)n.blobShadowsSkipped.load());
                        // Issue 103 step 1: frames drawn whole by the frame queue
                        std::printf("  frames: game frames %llu, collected %llu, split read/display/other %llu/%llu/%llu, stops %llu, "
                                    "pictures ahead %llu, picture waits %llu, record waits %llu, "
                                    "shadows from this frame %llu, world from record %llu/%llu\n",
                                    (unsigned long long)gameFrames, (unsigned long long)n.framesCollected.load(),
                                    (unsigned long long)n.splitByRead.load(), (unsigned long long)n.splitByDisplay.load(),
                                    (unsigned long long)n.splitOther.load(), (unsigned long long)n.collectStops.load(),
                                    (unsigned long long)n.picturesAhead.load(), (unsigned long long)n.pictureWaits.load(),
                                    (unsigned long long)n.recordWaits.load(),
                                    (unsigned long long)n.shadowsFromThisFrame.load(), (unsigned long long)n.worldFromRecord.load(),
                                    (unsigned long long)n.worldNotFromRecord.load());
                        if (ps2x::gs::uiLayerMode())   // issue 103 step 4: the 2D layer (PS2X_UI_LAYER)
                        {
                            const ps2x::gs::UiLayerTotals u = ps2x::gs::uiLayerTotals();
                            std::printf("  ui layer: started %llu, ended %llu (by 3D after it %llu), draws %llu, groups %llu, draw calls %llu, "
                                        "composites %llu, copies not composited %llu, shown %llu\n",
                                        (unsigned long long)u.starts, (unsigned long long)u.ends, (unsigned long long)u.endsBy3D,
                                        (unsigned long long)u.layerDraws, (unsigned long long)u.groups, (unsigned long long)u.drawCalls,
                                        (unsigned long long)u.composites, (unsigned long long)u.notComposited,
                                        (unsigned long long)u.shown);
                        }
                    }
                    if (ticks.empty())
                        return 0;
                }
                break;
            }
            case Op::ClearFramebuffer:
            {
                GSContext context{};
                uint32_t rgba = 0;
                in.get(context);
                in.get(rgba);
                if (initialized) (void)backend->ClearFramebuffer(context, rgba);
                break;
            }
            case Op::ConsumeLocalToHost:
            {
                uint32_t maxBytes = 0;
                in.raw(maxBytes);
                std::vector<uint8_t> sink(maxBytes);
                if (initialized) (void)backend->ConsumeLocalToHostBytes(sink.data(), maxBytes);
                break;
            }
            case Op::WriteVram:
            {
                uint32_t psm = 0, base = 0, bw = 0, x = 0, y = 0, value = 0;
                in.raw(psm); in.raw(base); in.raw(bw); in.raw(x); in.raw(y); in.raw(value);
                if (initialized) backend->WriteVram(psm, base, bw, x, y, value);
                break;
            }
            case Op::GameFrame:   // issue 103 (v4): the game's frame record
            {
                GSGameFrame frame;
                getGameFrame(in, frame);
                ++gameFrames;
                if (initialized) backend->EndGameFrame(frame);
                break;
            }
            case Op::FrameCamera:   // issue 123 (v5): the camera at the game's camera rebuild
            {
                GSGameFrame camera;
                getGameFrame(in, camera);
                if (initialized) backend->FrameCamera(camera);
                break;
            }
            default: // ReadVram, SnapshotVram: no state change
                break;
            }
        }
        if (!initialized)
            std::fprintf(stderr, "recording has no Initialize record (record from the start or with PS2X_GS_RECORD_FROM)\n");
        for (uint64_t t : ticks)
            std::fprintf(stderr, "tick %lu not found\n", (unsigned long)t);
        return ticks.empty() ? 0 : 1;
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 2;
    }
}
