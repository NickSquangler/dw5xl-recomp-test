// DW5XL fork, issue 101: see runtime/native/native_scene.h.
#include "runtime/native/native_scene.h"
#include "runtime/native/native_stage_ground.h"
#include "runtime/ps2_vu1.h"
#include "runtime/gs/gs_backend.h"

#include <algorithm>
#include <atomic>
#include <map>
#include <cstdio>
#include <mutex>
#include <deque>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

namespace ps2x::native
{
    // Issue 103 step 1 (M1): the program decoders are the game's (DW5's live in app/src/dw5xl_native_decoders.cpp);
    // the runtime only keeps the list they register into.
    namespace
    {
        std::mutex g_decoderMutex;
        std::vector<ProgramDecoder> &decoders()
        {
            static std::vector<ProgramDecoder> list;
            return list;
        }
    } // namespace

    void registerProgramDecoder(const ProgramDecoder &decoder)
    {
        if (!decoder.match || !decoder.decode) return;
        std::lock_guard<std::mutex> lock(g_decoderMutex);
        for (const ProgramDecoder &d : decoders())
            if (d.match == decoder.match && d.decode == decoder.decode) return;   // installed again (another disc)
        decoders().push_back(decoder);
    }

    const ProgramDecoder *findProgramDecoder(const uint8_t *vuCode, uint32_t pc, uint64_t codeGeneration, Kind &kind)
    {
        // registered once at start, before the VU1 runs: read without the lock after that
        for (const ProgramDecoder &d : decoders())
            if (d.match(vuCode, pc, codeGeneration, kind)) return &d;
        return nullptr;
    }




    namespace
    {
        // inverse of an affine 3x4 (rows); false when the 3x3 part does not invert
        bool invertAffine(const float m[3][4], float out[3][4])
        {
            const float a = m[0][0], b = m[0][1], c = m[0][2], d = m[1][0], e = m[1][1], f = m[1][2], g = m[2][0],
                        h = m[2][1], i = m[2][2];
            const float A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
            const float det = a * A + b * B + c * C;
            const float size = std::fabs(a) + std::fabs(b) + std::fabs(c) + std::fabs(d) + std::fabs(e) + std::fabs(f) +
                               std::fabs(g) + std::fabs(h) + std::fabs(i);
            if (!(std::fabs(det) > 1e-9f * size * size * size) || !std::isfinite(det))
                return false;
            const float inv[3][3] = {{A / det, -(b * i - c * h) / det, (b * f - c * e) / det},
                                     {B / det, (a * i - c * g) / det, -(a * f - c * d) / det},
                                     {C / det, -(a * h - b * g) / det, (a * e - b * d) / det}};
            for (int r = 0; r < 3; ++r)
            {
                for (int k = 0; k < 3; ++k) out[r][k] = inv[r][k];
                out[r][3] = -(inv[r][0] * m[0][3] + inv[r][1] * m[1][3] + inv[r][2] * m[2][3]);
            }
            return true;
        }

        void multiplyAffine(const float x[3][4], const float y[3][4], float out[3][4])
        {
            for (int r = 0; r < 3; ++r)
            {
                for (int k = 0; k < 3; ++k) out[r][k] = x[r][0] * y[0][k] + x[r][1] * y[1][k] + x[r][2] * y[2][k];
                out[r][3] = x[r][0] * y[0][3] + x[r][1] * y[1][3] + x[r][2] * y[2][3] + x[r][3];
            }
        }
    } // namespace

    MotionResult frameMotion(const std::vector<WorldPiece> &before, const std::vector<WorldPiece> &now, float motion[3][4])
    {
        bool found = false, singular = false;
        float first[3][4] = {};
        for (const WorldPiece &n : now)
            for (const WorldPiece &b : before)
            {
                if (n.key != b.key) continue;
                float inv[3][4], m[3][4];
                if (!invertAffine(b.modelToView, inv)) { singular = true; continue; }
                multiplyAffine(n.modelToView, inv, m);
                if (!found)
                {
                    std::memcpy(first, m, sizeof(first));
                    found = true;
                    continue;
                }
                // another shared piece: the same motion (rotation within 1e-3; translation within 1e-3 of the
                // largest translation involved, at least 1e-2 view units: float rounding grows with distance)
                float size = 10.0f;
                for (int r = 0; r < 3; ++r)
                    size = std::max({size, std::fabs(m[r][3]), std::fabs(first[r][3]), std::fabs(n.modelToView[r][3]),
                                     std::fabs(b.modelToView[r][3])});
                for (int r = 0; r < 3; ++r)
                {
                    for (int k = 0; k < 3; ++k)
                        if (!(std::fabs(m[r][k] - first[r][k]) <= 1e-3f)) return MotionResult::Disagree;
                    if (!(std::fabs(m[r][3] - first[r][3]) <= 1e-3f * size)) return MotionResult::Disagree;
                }
            }
        if (!found) return singular ? MotionResult::Singular : MotionResult::NoSharedPiece;
        std::memcpy(motion, first, sizeof(first));
        return MotionResult::Found;
    }


    Counters &counters()
    {
        static Counters c;
        return c;
    }

    Scene &Scene::instance()
    {
        static Scene scene;
        return scene;
    }

    namespace
    {
        // 0 off, 1 record meshes, 2 draw them natively: PS2X_NATIVE_SCENE, then PC SETTINGS (setDrawNative).
        std::atomic<int> &mode()
        {
            static std::atomic<int> m{[] {
                const char *v = std::getenv("PS2X_NATIVE_SCENE");
                return v && v[0] == '2' ? 2 : v && v[0] == '1' ? 1 : 0;
            }()};
            return m;
        }
    }

    bool Scene::enabled() { return mode().load(std::memory_order_relaxed) != 0; }
    bool Scene::drawNative() { return mode().load(std::memory_order_relaxed) == 2; }
    namespace { std::atomic<bool> g_perPixel{true}; }
    bool Scene::perPixelLighting() { return g_perPixel.load(std::memory_order_relaxed); }
    void Scene::setPerPixelLighting(bool on) { g_perPixel.store(on, std::memory_order_relaxed); }
    namespace { std::atomic<bool> g_specular{true}; }
    bool Scene::specular() { return g_specular.load(std::memory_order_relaxed); }
    void Scene::setSpecular(bool on) { g_specular.store(on, std::memory_order_relaxed); }
    namespace { std::atomic<bool> g_specularPbr{false}; }   // issue 118
    bool Scene::specularPbr() { return g_specularPbr.load(std::memory_order_relaxed); }
    void Scene::setSpecularPbr(bool on) { g_specularPbr.store(on, std::memory_order_relaxed); }
    float Scene::specularMax()
    {
        static const float value = [] {
            const char *v = std::getenv("PS2X_SPECULAR_MAX");
            const float f = (v && *v) ? float(std::atof(v)) : 0.35f;
            return std::clamp(f, 0.0f, 1.0f);
        }();
        return value;
    }
    namespace { std::atomic<int> g_shadowQuality{2}; }
    bool Scene::shadows() { return g_shadowQuality.load(std::memory_order_relaxed) != 0; }
    void Scene::setShadows(bool on)
    {
        if (!on) g_shadowQuality.store(0, std::memory_order_relaxed);
        else if (g_shadowQuality.load(std::memory_order_relaxed) == 0) g_shadowQuality.store(2, std::memory_order_relaxed);
    }
    int Scene::shadowQuality() { return g_shadowQuality.load(std::memory_order_relaxed); }
    namespace { std::atomic<int> g_bloom{0}; }   // issue 111: OFF until the owner has looked
    namespace { std::atomic<bool> g_parallax{false}; }   // issue 126: OFF until the owner has looked
    namespace { std::atomic<bool> g_stageObjectsFull{false}; }   // issue 136 M2: GAME by default
    bool Scene::stageObjectsFull() { return g_stageObjectsFull.load(std::memory_order_relaxed); }
    void Scene::setStageObjectsFull(bool on) { g_stageObjectsFull.store(on, std::memory_order_relaxed); }
    namespace { std::atomic<bool> g_stageGroundFull{false}; }   // issue 133: GAME by default
    bool Scene::stageGroundFull() { return g_stageGroundFull.load(std::memory_order_relaxed); }
    void Scene::setStageGroundFull(bool on) { g_stageGroundFull.store(on, std::memory_order_relaxed); }
    namespace { std::atomic<bool> g_groundModern{false}; }   // issue 131: GAME by default
    namespace { std::atomic<int> g_oneDepth{-1}; }
    bool Scene::oneDepth()
    {
        int v = g_oneDepth.load(std::memory_order_relaxed);
        if (v < 0)
        {
            const char *e = std::getenv("PS2X_ONE_DEPTH");
            v = e && *e == '0' ? 0 : 1;   // M3 (owner 2026-12-17): on by default
            g_oneDepth.store(v, std::memory_order_relaxed);
        }
        return v != 0;
    }
    void Scene::setOneDepth(bool on) { g_oneDepth.store(on ? 1 : 0, std::memory_order_relaxed); }
    bool Scene::groundModern() { return g_groundModern.load(std::memory_order_relaxed); }
    void Scene::setGroundModern(bool on) { g_groundModern.store(on, std::memory_order_relaxed); }
    bool Scene::parallax() { return g_parallax.load(std::memory_order_relaxed); }
    void Scene::setParallax(bool on) { g_parallax.store(on, std::memory_order_relaxed); }
    float Scene::parallaxDepth()
    {
        static const float depth = [] {   // DW5XL-DEBUG issue 126
            const char *v = std::getenv("PS2X_PARALLAX_DEPTH");
            const float d = v && *v ? float(std::atof(v)) : 4.0f;
            return d > 0.0f && d < 255.0f ? d : 4.0f;
        }();
        return depth;
    }
    int Scene::bloom() { return g_bloom.load(std::memory_order_relaxed); }
    void Scene::setBloom(int level) { g_bloom.store(std::clamp(level, 0, 3), std::memory_order_relaxed); }
    namespace { std::atomic<bool> g_effectLights{false}; std::atomic<int> g_fireLook{0}; }   // issue 112: off until judged
    bool Scene::effectLights() { return g_effectLights.load(std::memory_order_relaxed); }
    void Scene::setEffectLights(bool on) { g_effectLights.store(on, std::memory_order_relaxed); }
    int Scene::fireLook() { return g_fireLook.load(std::memory_order_relaxed); }
    void Scene::setFireLook(int look) { g_fireLook.store(std::clamp(look, 0, 1), std::memory_order_relaxed); }
    namespace { std::atomic<int> g_skyMode{0}; }   // issue 114: the game's sky until judged
    int Scene::skyMode() { return g_skyMode.load(std::memory_order_relaxed); }
    void Scene::setSkyMode(int mode) { g_skyMode.store(std::clamp(mode, 0, 1), std::memory_order_relaxed); }
    namespace { std::atomic<int> g_skyStage{-1}; }   // issue 121
    int Scene::skyStage() { return g_skyStage.load(std::memory_order_relaxed); }
    void Scene::setSkyStage(int stage) { g_skyStage.store(stage, std::memory_order_relaxed); }
    namespace { std::atomic<uint32_t> g_skyBattle{0}; }   // issue 144
    uint32_t Scene::skyBattle() { return g_skyBattle.load(std::memory_order_relaxed); }
    void Scene::newSkyBattle() { g_skyBattle.fetch_add(1, std::memory_order_relaxed); }
    namespace { std::atomic<int> g_sunlight{1}; }   // issue 145: STRONG by default (owner 2026-12-18)
    int Scene::sunlight() { return g_sunlight.load(std::memory_order_relaxed); }
    void Scene::setSunlight(int mode) { g_sunlight.store(std::clamp(mode, 0, 2), std::memory_order_relaxed); }
    bool Scene::floatPictures()
    {
        static const bool s_on = [] { const char *e = std::getenv("PS2X_FLOAT_PICTURES"); return !(e && *e == '0'); }();
        return s_on;
    }
    bool Scene::linearPictures()
    {
        static const bool s_on = [] { const char *e = std::getenv("PS2X_LINEAR_PICTURES"); return floatPictures() && !(e && *e == '0'); }();
        return s_on;
    }
    namespace { std::atomic<int> g_lighting{0}; }   // issue 148: GAME until the owner's check
    int Scene::lighting()
    {
        static const int s_env = [] { const char *e = std::getenv("PS2X_LIGHTING"); return !e ? -1 : std::strcmp(e, "hdr") == 0 ? 1 : 0; }();
        return s_env >= 0 ? s_env : g_lighting.load(std::memory_order_relaxed);
    }
    void Scene::setLighting(int mode) { g_lighting.store(std::clamp(mode, 0, 1), std::memory_order_relaxed); }
    namespace { std::atomic<float> g_hdrBrightness{1.0f}; }
    float Scene::hdrBrightness() { return g_hdrBrightness.load(std::memory_order_relaxed); }
    void Scene::setHdrBrightness(float k) { g_hdrBrightness.store(std::clamp(k, 0.5f, 2.0f), std::memory_order_relaxed); }
    namespace { std::atomic<int> g_hdrOutput{1}; std::atomic<bool> g_hdrDisplay{false}; std::atomic<float> g_hdrHeadroom{1.0f}; }
    int Scene::hdrOutput()
    {
        // DW5XL-DEBUG PS2X_HDR_OUTPUT=0|1 wins over the setting
        static const int s_env = [] { const char *e = std::getenv("PS2X_HDR_OUTPUT"); return e && *e ? (*e == '0' ? 0 : 1) : -1; }();
        return s_env >= 0 ? s_env : g_hdrOutput.load(std::memory_order_relaxed);
    }
    void Scene::setHdrOutput(int mode) { g_hdrOutput.store(std::clamp(mode, 0, 1), std::memory_order_relaxed); }
    void Scene::setHdrDisplay(bool on, float headroom)
    {
        g_hdrHeadroom.store(std::max(headroom, 1.0f), std::memory_order_relaxed);
        g_hdrDisplay.store(on, std::memory_order_relaxed);
    }
    bool Scene::hdrDisplay() { return g_hdrDisplay.load(std::memory_order_relaxed) && floatPictures(); }
    float Scene::hdrHeadroom() { return hdrDisplay() ? g_hdrHeadroom.load(std::memory_order_relaxed) : 1.0f; }
    bool Scene::hdrLighting() { return lighting() == 1 && floatPictures(); }
    float Scene::sunlightGain()
    {
        static const float s_env = [] { const char *e = std::getenv("PS2X_SUN_GAIN"); return e ? float(std::atof(e)) : 0.0f; }();   // DW5XL-DEBUG
        if (s_env > 0.0f) return s_env;
        static const float gains[3] = {1.0f, 1.6f, 2.2f};
        return gains[sunlight()];
    }
    // issue 116: RAY TRACING off until judged; each effect's own switch on (A/B); the renderer says whether the GPU can
    namespace { std::atomic<bool> g_rayTracing{false}, g_rtSupported{false}; std::atomic<uint32_t> g_rtMask{Scene::RtAll}; }
    bool Scene::rayTracing() { return g_rayTracing.load(std::memory_order_relaxed); }
    void Scene::setRayTracing(bool on) { g_rayTracing.store(on, std::memory_order_relaxed); }
    uint32_t Scene::rayTracingMask() { return g_rtMask.load(std::memory_order_relaxed); }
    void Scene::setRayTracingMask(uint32_t mask) { g_rtMask.store(mask & RtAll, std::memory_order_relaxed); }
    bool Scene::rayTracingSupported() { return g_rtSupported.load(std::memory_order_relaxed); }
    void Scene::setRayTracingSupported(bool yes) { g_rtSupported.store(yes, std::memory_order_relaxed); }
    bool Scene::rayTraced(uint32_t effect)
    {
        return (effect & rayTracingMask()) != 0u && rayTracing() && rayTracingSupported() && drawNative();
    }
    namespace { std::atomic<bool> g_effectShadows{true}; }
    bool Scene::effectShadows() { return g_effectShadows.load(std::memory_order_relaxed); }
    void Scene::setEffectShadows(bool on) { g_effectShadows.store(on, std::memory_order_relaxed); }
    float Scene::effectLightStrength()
    {
        static const float k = [] {
            const char *v = std::getenv("PS2X_EFFECT_LIGHT_STRENGTH");
            const float f = v ? float(std::atof(v)) : 1.0f;
            return f > 0.0f && f <= 16.0f ? f : 1.0f;
        }();
        return k;
    }
    namespace { std::atomic<int> g_shadowAngle{45}; }   // issue 110 step 2
    int Scene::shadowAngle() { return g_shadowAngle.load(std::memory_order_relaxed); }
    void Scene::setShadowAngle(int degrees) { g_shadowAngle.store(std::clamp(degrees, 0, 90), std::memory_order_relaxed); }
    void Scene::setShadowQuality(int quality) { g_shadowQuality.store(std::clamp(quality, 0, 4), std::memory_order_relaxed); }
    namespace { std::atomic<bool> g_ao{true}; }
    bool Scene::ambientOcclusion() { return g_ao.load(std::memory_order_relaxed); }
    void Scene::setAmbientOcclusion(bool on) { g_ao.store(on, std::memory_order_relaxed); }
    namespace { std::atomic<bool> g_gi{true}; }
    bool Scene::globalIllumination() { return g_gi.load(std::memory_order_relaxed); }
    void Scene::setGlobalIllumination(bool on) { g_gi.store(on, std::memory_order_relaxed); }
    // DW5XL-DEBUG issue 105 (A1): the effect passes' debug view
    Scene::EffectView Scene::parseEffectView(const char *name)
    {
        const std::string v = name ? name : "";
        if (v == "ao") return EffectView::Occlusion;
        if (v == "gi") return EffectView::Bounce;
        if (v == "depth") return EffectView::Depth;
        if (v == "normal") return EffectView::Normal;
        if (v == "rim") return EffectView::Rim;   // issue 113: the occlusion only near depth jumps
        return EffectView::Off;
    }
    const char *Scene::effectViewName(EffectView view)
    {
        switch (view)
        {
        case EffectView::Occlusion: return "ao";
        case EffectView::Bounce: return "gi";
        case EffectView::Depth: return "depth";
        case EffectView::Normal: return "normal";
        case EffectView::Rim: return "rim";
        default: return "off";
        }
    }
    namespace { std::atomic<int> g_effectView{int(Scene::parseEffectView(std::getenv("PS2X_EFFECT_VIEW")))}; }
    Scene::EffectView Scene::effectView() { return EffectView(g_effectView.load(std::memory_order_relaxed)); }
    void Scene::setEffectView(EffectView view) { g_effectView.store(int(view), std::memory_order_relaxed); }
    namespace
    {
        float envStrength(const char *name, float fallback)
        {
            const char *v = std::getenv(name);
            if (!v || !*v) return fallback;
            const float f = float(std::atof(v));
            return f >= 0.0f && f <= 8.0f ? f : fallback;
        }
        std::atomic<float> g_aoStrength{envStrength("PS2X_AO_STRENGTH", 1.2f)}, g_giStrength{envStrength("PS2X_GI_STRENGTH", 4.0f)};
    }
    float Scene::aoStrength() { return g_aoStrength.load(std::memory_order_relaxed); }
    float Scene::giStrength() { return g_giStrength.load(std::memory_order_relaxed); }
    void Scene::setEffectStrength(float ao, float gi)
    {
        g_aoStrength.store(std::clamp(ao, 0.0f, 8.0f), std::memory_order_relaxed);
        g_giStrength.store(std::clamp(gi, 0.0f, 8.0f), std::memory_order_relaxed);
    }
    namespace { std::atomic<int> g_resolution{0}; std::atomic<float> g_windowW{0.0f}, g_windowH{0.0f}; }
    int Scene::resolution() { return g_resolution.load(std::memory_order_relaxed); }
    void Scene::setResolution(int mode) { g_resolution.store(mode >= 0 && mode <= 4 ? mode : 0, std::memory_order_relaxed); }
    void Scene::setWindowPicture(float width, float height)
    {
        g_windowW.store(width, std::memory_order_relaxed);
        g_windowH.store(height, std::memory_order_relaxed);
    }
    void Scene::pictureScale(uint32_t width, uint32_t height, float &kx, float &ky)
    {
        kx = ky = 1.0f;
        const int mode = resolution();
        if (mode == 4 || !width || !height) return;
        const float ww = g_windowW.load(std::memory_order_relaxed), wh = g_windowH.load(std::memory_order_relaxed);
        const bool window = ww >= 1.0f && wh >= 1.0f;
        const float aspect = window ? ww / wh : 16.0f / 9.0f;   // the picture's shape on screen
        static constexpr float kLines[4] = {0.0f, 1080.0f, 1440.0f, 2160.0f};
        const float targetH = mode == 0 ? (window ? wh : 1080.0f) : kLines[mode];
        const float targetW = mode == 0 && window ? ww : targetH * aspect;
        kx = std::clamp(targetW / float(width), 1.0f, 16.0f);
        ky = std::clamp(targetH / float(height), 1.0f, 16.0f);
    }
    namespace
    {
        std::mutex g_gameFramesLock;
        std::deque<Scene::GameFrame> g_gameFrames;
    }
    void Scene::pushGameFrame(const GameFrame &frame)
    {
        std::lock_guard<std::mutex> lock(g_gameFramesLock);
        if (g_gameFrames.size() >= 8u)   // the renderer is not taking them (another screen, NEW RENDERER off)
        {
            g_gameFrames.pop_front();
            ++counters().gameFramesDropped;
        }
        g_gameFrames.push_back(frame);
        ++counters().gameFrames;
    }
    bool Scene::popGameFrame(GameFrame &frame)
    {
        std::lock_guard<std::mutex> lock(g_gameFramesLock);
        if (g_gameFrames.empty()) return false;
        frame = g_gameFrames.front();
        g_gameFrames.pop_front();
        return true;
    }
    // Issue 123 step 1
    namespace
    {
        std::mutex g_frameCamerasLock;
        std::deque<Scene::FrameCamera> g_frameCameras;
    }
    void Scene::pushFrameCamera(const FrameCamera &camera)
    {
        std::lock_guard<std::mutex> lock(g_frameCamerasLock);
        if (g_frameCameras.size() >= 16u) g_frameCameras.pop_front();   // nobody taking them (NEW RENDERER off)
        g_frameCameras.push_back(camera);
        ++counters().cameraPushed;
    }
    bool Scene::popFrameCamera(FrameCamera &camera)
    {
        std::lock_guard<std::mutex> lock(g_frameCamerasLock);
        if (g_frameCameras.empty()) return false;
        camera = g_frameCameras.front();
        g_frameCameras.pop_front();
        return true;
    }
    namespace { std::atomic<int> g_filter{8}; }
    int Scene::textureFilter() { return g_filter.load(std::memory_order_relaxed); }
    void Scene::setTextureFilter(int n)
    {
        g_filter.store(n >= 16 ? 16 : n >= 8 ? 8 : n >= 4 ? 4 : n >= 2 ? 2 : 0, std::memory_order_relaxed);
    }
    namespace { std::atomic<int> g_antiAliasing{0}; }
    int Scene::antiAliasing() { return g_antiAliasing.load(std::memory_order_relaxed); }
    void Scene::setAntiAliasing(int mode) { g_antiAliasing.store(mode == 1 || mode == 2 ? mode : 0, std::memory_order_relaxed); }
    namespace { std::atomic<bool> g_terrain{true}, g_buildings{true}, g_props{true}; }
    bool Scene::nativeProps() { return g_props.load(std::memory_order_relaxed); }
    void Scene::setNativeProps(bool on) { g_props.store(on, std::memory_order_relaxed); }
    bool Scene::nativeTerrain() { return g_terrain.load(std::memory_order_relaxed); }
    void Scene::setNativeTerrain(bool on) { g_terrain.store(on, std::memory_order_relaxed); }
    bool Scene::nativeBuildings() { return g_buildings.load(std::memory_order_relaxed); }
    void Scene::setNativeBuildings(bool on) { g_buildings.store(on, std::memory_order_relaxed); }
    namespace
    {
        std::atomic<bool> &skipVu1Flag()
        {
            static std::atomic<bool> on{[] {
                const char *v = std::getenv("PS2X_SKIP_NATIVE_VU1");
                return v && *v && *v != '0';
            }()};
            return on;
        }
    }
    bool Scene::skipVu1() { return skipVu1Flag().load(std::memory_order_relaxed); }
    void Scene::setSkipVu1(bool on) { skipVu1Flag().store(on, std::memory_order_relaxed); }
    namespace
    {
        std::atomic<bool> &meshDirectFlag()   // issue 135 step 1
        {
            static std::atomic<bool> on{[] {
                const char *v = std::getenv("PS2X_MESH_DIRECT");
                return !(v && *v == '0');
            }()};
            return on;
        }
    }
    bool Scene::meshDirect() { return meshDirectFlag().load(std::memory_order_relaxed); }
    void Scene::setMeshDirect(bool on) { meshDirectFlag().store(on, std::memory_order_relaxed); }

    namespace
{
struct BatchPool
{
    std::mutex mutex;
    std::vector<Batch *> free;
};
BatchPool &batchPool()
{
    static BatchPool *pool = new BatchPool;   // never destroyed: batches may come back while the process ends
    return *pool;
}
void releaseBatch(Batch *b)
{
    // emptied, its vectors' memory kept
    auto vertices = std::move(b->vertices);
    auto sent = std::move(b->sent);
    auto gsVertices = std::move(b->gsVertices);
    auto gsTriangles = std::move(b->gsTriangles);
    auto drawVertices = std::move(b->drawVertices);
    drawVertices.clear();
    auto packet = std::move(b->packet);
    auto segments = std::move(b->segments);
    vertices.clear(); sent.clear(); gsVertices.clear(); gsTriangles.clear(); packet.clear(); segments.clear();
    *b = Batch{};
    b->packet = std::move(packet);
    b->drawVertices = std::move(drawVertices);
    b->segments = std::move(segments);
    b->vertices = std::move(vertices);
    b->sent = std::move(sent);
    b->gsVertices = std::move(gsVertices);
    b->gsTriangles = std::move(gsTriangles);
    BatchPool &pool = batchPool();
    {
        std::lock_guard<std::mutex> lock(pool.mutex);
        if (pool.free.size() < 16384u)
        {
            pool.free.push_back(b);
            return;
        }
    }
    delete b;
}
} // namespace

namespace
{
struct ShapeCensus
{
    std::mutex mutex;
    std::map<std::string, uint64_t> counts;
    bool changed = false;
};
ShapeCensus &shapeCensus()
{
    static ShapeCensus *c = new ShapeCensus;
    return *c;
}
} // namespace

void packetCensus(const Batch &batch, const uint8_t *packet, uint32_t sizeBytes)
{
    static const bool on = [] { const char *e = std::getenv("PS2X_MESH_CENSUS"); return e && *e == '1'; }();
    if (!on || !packet) return;
    char buf[96];
    std::snprintf(buf, sizeof(buf), "kind=%d", int(batch.kind));
    std::string sig = buf;
    uint32_t at = 0, tags = 0;
    uint64_t kicks = 0;
    while (at + 16u <= sizeBytes && tags < 12u)
    {
        uint64_t lo, hi;
        std::memcpy(&lo, packet + at, 8);
        std::memcpy(&hi, packet + at + 8, 8);
        at += 16u;
        ++tags;
        const uint32_t nloop = uint32_t(lo & 0x7FFFu), flg = uint32_t((lo >> 58) & 3u);
        uint32_t nreg = uint32_t((lo >> 60) & 0xFu);
        if (nreg == 0u) nreg = 16u;
        const bool eop = (lo >> 15) & 1u, pre = (lo >> 46) & 1u;
        const uint32_t prim = uint32_t((lo >> 47) & 0x7FFu);
        if (flg == 0u && nreg == 1u && (hi & 0xFu) == 0xEu)
        {
            sig += " AD[";
            for (uint32_t k = 0; k < nloop && at + 16u <= sizeBytes; ++k, at += 16u)
            {
                std::snprintf(buf, sizeof(buf), "%s%02x", k ? "," : "", unsigned(packet[at + 8]));
                if (k < 8u) sig += buf;
            }
            sig += "]";
        }
        else if (flg == 0u)
        {
            uint64_t xyz = 0;
            for (uint32_t r = 0; r < nreg; ++r)
            {
                const uint32_t reg = uint32_t((hi >> (4u * r)) & 0xFu);
                xyz += (reg == 4u || reg == 5u) ? 1u : 0u;   // XYZF2 / XYZ2 (kicks; 0xC/0xD do not draw)
            }
            kicks += xyz * nloop;
            std::snprintf(buf, sizeof(buf), " P(regs=%llx/%u%s n%s%s)", (unsigned long long)(hi & ((nreg >= 16u) ? ~0ull : ((1ull << (4u * nreg)) - 1u))), nreg,
                          pre ? "" : " nopre", nloop == batch.vertices.size() ? "=V" : "!=V", "");
            sig += buf;
            if (pre) { std::snprintf(buf, sizeof(buf), "prim=%03x", prim); sig.insert(sig.size() - 1u, std::string(" ") + buf); }
            at += nloop * nreg * 16u;
        }
        else
        {
            std::snprintf(buf, sizeof(buf), " F%u(n=%u)", flg, nloop);
            sig += buf;
            at += flg == 1u ? ((nloop * nreg + 1u) / 2u) * 16u : nloop * 16u;
        }
        if (eop) { sig += " EOP"; break; }
    }
    if (at != sizeBytes) sig += at < sizeBytes ? " +more" : " short";
    sig += kicks == batch.vertices.size() ? " kicks=V" : " kicks!=V";
    ShapeCensus &c = shapeCensus();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (c.counts.size() < 200u || c.counts.count(sig)) { ++c.counts[sig]; c.changed = true; }
}

std::string packetCensusReport()
{
    ShapeCensus &c = shapeCensus();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (!c.changed) return {};
    c.changed = false;
    std::string out;
    for (const auto &e : c.counts) out += "[native:shapes] " + std::to_string(e.second) + " " + e.first + "\n";
    return out;
}

std::shared_ptr<Batch> acquireBatch()
{
    BatchPool &pool = batchPool();
    Batch *b = nullptr;
    {
        std::lock_guard<std::mutex> lock(pool.mutex);
        if (!pool.free.empty())
        {
            b = pool.free.back();
            pool.free.pop_back();
        }
    }
    if (!b) b = new Batch;
    return std::shared_ptr<Batch>(b, &releaseBatch);
}

void sentPacket(const Batch &batch, std::vector<uint8_t> &packet)
    {
        packet.resize((4u + 3u * batch.sent.size()) * 16u);
        std::memcpy(packet.data(), batch.header, 64);
        uint8_t *out = packet.data() + 64;
        for (const Batch::Sent &v : batch.sent)
        {
            const uint32_t words[12] = {v.st[0], v.st[1], batch.sentQ, 0u, v.rgb[0], v.rgb[1], v.rgb[2], batch.sentAlpha,
                                        v.xyz[0], v.xyz[1], v.xyz[2], v.flags};
            std::memcpy(out, words, sizeof(words));
            out += sizeof(words);
        }
    }

} // namespace ps2x::native

size_t GSNativeDraw::triangleCount() const
{
    if (!compact) return triangles.size();
    const size_t all = mesh ? mesh->gsTriangles.size() : 0u;
    return triFirst >= all ? 0u : std::min<size_t>(triCount, all - triFirst);
}

void GSNativeDraw::expand()
{
    if (!compact) return;
    const size_t count = triangleCount();
    compact = false;
    oneState = true;
    triangles.clear();
    meshIndex.clear();
    if (!mesh) return;
    GSPrimitiveBatch proto;
    proto.vertexCount = 3;
    proto.state = state;
    triangles.reserve(count);
    meshIndex.assign(mesh->gsTriangles.begin() + std::ptrdiff_t(triFirst), mesh->gsTriangles.begin() + std::ptrdiff_t(triFirst + count));
    for (const std::array<uint16_t, 3> &tri : meshIndex)
    {
        GSPrimitiveBatch &b = triangles.emplace_back(proto);
        for (size_t k = 0; k < 3u; ++k)
        {
            b.vertices[k] = mesh->gsVertices[tri[k]];
            b.vertices[k].u = u;
            b.vertices[k].v = v;
        }
    }
}

namespace ps2x::native
{
    void prepareSent(Batch &batch)
    {
        batch.gsVertices.clear();
        batch.gsTriangles.clear();
        const size_t count = batch.sent.size();
        const uint64_t lo = batch.header[6], hi = batch.header[7];   // the vertex tag
        const uint64_t type = (lo >> 47) & 7u;
        if (count == 0u || count > 0x7FFFu || (lo & 0x7FFFu) != count || ((lo >> 58) & 3u) != 0u || ((lo >> 60) & 0xFu) != 3u ||
            (hi & 0xFFFu) != 0x412u || ((lo >> 46) & 1u) == 0u || (type != 3u && type != 4u))
            return;
        const bool strip = type == 4u;
        float q;
        std::memcpy(&q, &batch.sentQ, 4);
        if (q == 0.0f) q = 1.0f;
        const uint8_t alpha = uint8_t(batch.sentAlpha);
        batch.gsVertices.resize(count);
        batch.gsTriangles.reserve(strip ? count : count / 3u);
        for (size_t i = 0; i < count; ++i)
        {
            const Batch::Sent &sv = batch.sent[i];
            GSVertex &v = batch.gsVertices[i];
            v.x = float(uint16_t(sv.xyz[0])) / 16.0f;
            v.y = float(uint16_t(sv.xyz[1])) / 16.0f;
            v.z = float((sv.xyz[2] >> 4) & 0xFFFFFFu);
            v.r = uint8_t(sv.rgb[0]);
            v.g = uint8_t(sv.rgb[1]);
            v.b = uint8_t(sv.rgb[2]);
            v.a = alpha;
            v.q = q;
            std::memcpy(&v.s, &sv.st[0], 4);
            std::memcpy(&v.t, &sv.st[1], 4);
            v.fog = uint8_t(sv.flags >> 4);
            const bool ends = strip ? i >= 2u : i % 3u == 2u;   // a triangle ends at this vertex (unless ADC)
            if (ends && !(sv.flags & 0x8000u))
                batch.gsTriangles.push_back({uint16_t(i - 2u), uint16_t(i - 1u), uint16_t(i)});
        }
        if (batch.vertices.size() == count) buildDrawVertices(batch);   // step 5a
        // DW5XL-DEBUG issue 135 (PS2X_MESH_CENSUS=1): vertices, triangles and distinct vertices (same sent values and
        // same mesh vertex) of strips [0] and separate triangles [1]
        static const bool census = [] { const char *e = std::getenv("PS2X_MESH_CENSUS"); return e && *e == '1'; }();
        if (census && batch.vertices.size() == count)
        {
            size_t distinct = 0;
            for (size_t i = 0; i < count; ++i)
            {
                bool seen = false;
                for (size_t k = 0; k < i && !seen; ++k)
                    seen = std::memcmp(&batch.sent[i], &batch.sent[k], 32) == 0 && (batch.sent[i].flags & 0x0FF0u) == (batch.sent[k].flags & 0x0FF0u) &&
                           std::memcmp(&batch.vertices[i], &batch.vertices[k], sizeof(Vertex)) == 0;
                distinct += seen ? 0u : 1u;
            }
            Counters &n = counters();
            n.sentVertices[strip ? 0 : 1] += count;
            n.sentTriangles[strip ? 0 : 1] += batch.gsTriangles.size();
            n.sentDistinct[strip ? 0 : 1] += distinct;
        }
    }

    namespace
    {
        std::atomic<uint64_t> g_drawTarget{0};
    }
    uint64_t drawTargetKey(uint32_t ofx, uint32_t ofy, uint32_t zpsm)
    {
        return uint64_t(ofx & 0xFFFFu) | uint64_t(ofy & 0xFFFFu) << 16 | uint64_t(zpsm & 0xFFu) << 32 | 1ull << 63;
    }
    void noteDrawTarget(uint32_t ofx, uint32_t ofy, uint32_t zpsm)
    {
        const uint64_t key = drawTargetKey(ofx, ofy, zpsm);
        if (g_drawTarget.load(std::memory_order_relaxed) != key) g_drawTarget.store(key, std::memory_order_relaxed);
    }

    // The arithmetic is NativeRenderer::addPrims' for a compact draw's mesh vertices, value for value.
    static std::atomic<int> g_drawVerticesForced{-1};   // tests: 1 on, 0 off, -1 the environment's
    void forceDrawVertices(int on) { g_drawVerticesForced.store(on); }
    void buildDrawVertices(Batch &batch)
    {
        static const bool on = [] {
            const char *a = std::getenv("PS2X_MESH_VERTS"), *b = std::getenv("PS2X_MESH_INDEXED");
            // (default off, 2026-12-17: measured no gain for the GS worker and 9 % more VU1 thread, out/135/verts.log)
            return a && *a == '1' && !(b && *b == '0');
        }();
        static const bool ps2 = [] { const char *v = std::getenv("PS2X_NATIVE_POSITIONS"); return v && std::strcmp(v, "ps2") == 0; }();
        batch.drawVertices.clear();
        batch.drawTarget = 0;
        const uint64_t target = g_drawTarget.load(std::memory_order_relaxed);
        const size_t count = batch.vertices.size();
        const int forced = g_drawVerticesForced.load(std::memory_order_relaxed);
        if (!(forced < 0 ? on : forced != 0) || !target || count == 0u || batch.gsVertices.size() != count) return;
        if (batch.kind != Kind::Character && batch.kind != Kind::Weapon) return;   // (the kinds drawn indexed)
        const float ofx = float(uint32_t(target & 0xFFFFu)) / 16.0f, ofy = float(uint32_t((target >> 16) & 0xFFFFu)) / 16.0f;
        const uint32_t zpsm = uint32_t((target >> 32) & 0xFFu);
        const double zmax = zpsm == 0x31u ? 16777215.0 : (zpsm == 0x32u || zpsm == 0x3Au) ? 65535.0 : 4294967295.0;
        const auto floorInt = [](double x) -> int32_t {
            if (!(x > -2.0e9 && x < 2.0e9)) return int32_t(std::floor(x));
            const int32_t i = int32_t(x);
            return i - int32_t(x < double(i));
        };
        const auto ceilInt = [](double x) -> int32_t {
            if (!(x > -2.0e9 && x < 2.0e9)) return int32_t(std::ceil(x));
            const int32_t i = int32_t(x);
            return i + int32_t(x > double(i));
        };
        struct Bound { int32_t lo[2], hi[2]; bool bad; };
        thread_local std::vector<Bound> bounds;
        bounds.resize(count);
        batch.drawVertices.resize(count);
        for (size_t mi = 0; mi < count; ++mi)
        {
            const GSVertex &pv = batch.gsVertices[mi];
            const Vertex &mv = batch.vertices[mi];
            Bound &ub = bounds[mi];
            DrawVertex v{};
            double x, y, z;
            ub.bad = false;
            if (ps2)
            {
                x = pv.x - ofx;
                y = pv.y - ofy;
                z = pv.z;
            }
            else
            {
                if (!(mv.pos[2] > 1e-3f))
                {
                    ub.bad = true;
                    batch.drawVertices[mi] = DrawVertex{};
                    continue;
                }
                x = double(batch.camera.fx) * mv.pos[0] / mv.pos[2] + batch.camera.cx - ofx;
                y = double(batch.camera.fy) * mv.pos[1] / mv.pos[2] + batch.camera.cy - ofy;
                z = double(batch.camera.za) + double(batch.camera.zb) / mv.pos[2];
            }
            std::memcpy(v.normal, mv.normal, sizeof(mv.normal));
            v.view[0] = mv.pos[0]; v.view[1] = mv.pos[1]; v.view[2] = mv.pos[2]; v.view[3] = 1.0f;
            z = std::clamp(z, 0.0, zmax);
            v.pos[0] = float(x);
            v.pos[1] = float(y);
            v.pos[2] = float(z / 4294967296.0);
            v.color[0] = pv.r; v.color[1] = pv.g; v.color[2] = pv.b;
            v.color[3] = pv.a;
            v.stqf[0] = pv.s; v.stqf[1] = pv.t; v.stqf[2] = pv.q;
            v.stqf[3] = pv.fog / 255.0f;
            ub.lo[0] = floorInt(x); ub.lo[1] = floorInt(y);
            ub.hi[0] = ceilInt(x); ub.hi[1] = ceilInt(y);
            batch.drawVertices[mi] = v;
        }
        const auto over = [&](size_t first, size_t triangles, int32_t *lo, int32_t *hi, bool &bad) {
            lo[0] = lo[1] = INT32_MAX;
            hi[0] = hi[1] = INT32_MIN;
            bad = false;
            for (size_t t = first; t < first + triangles && t < batch.gsTriangles.size(); ++t)
                for (uint16_t k : batch.gsTriangles[t])
                {
                    const Bound &ub = bounds[k];
                    if (ub.bad) { bad = true; continue; }
                    lo[0] = std::min(lo[0], ub.lo[0]); lo[1] = std::min(lo[1], ub.lo[1]);
                    hi[0] = std::max(hi[0], ub.hi[0]); hi[1] = std::max(hi[1], ub.hi[1]);
                }
        };
        over(0u, batch.gsTriangles.size(), batch.drawLo, batch.drawHi, batch.drawBad);
        for (Batch::Segment &seg : batch.segments)
            over(seg.firstTriangle, seg.triangles, seg.lo, seg.hi, seg.bad);
        batch.drawTarget = target;
    }

    bool prepareSegments(Batch &batch, const uint8_t *packet, uint32_t sizeBytes)
    {
        static const bool on = [] { const char *e = std::getenv("PS2X_MESH_SEGMENTS"); return !(e && *e == '0'); }();
        const size_t total = batch.vertices.size();
        if (!on || !packet || total == 0u || total > 0x7FFFu || !batch.sent.empty()) return false;
        batch.gsVertices.clear();
        batch.gsTriangles.clear();
        batch.segments.clear();
        const auto no = [&] {
            batch.gsVertices.clear();
            batch.gsTriangles.clear();
            batch.segments.clear();
            return false;
        };
        batch.gsVertices.resize(total);
        uint32_t at = 0, prefix = 0;
        size_t vertex = 0;
        bool ended = false;
        while (!ended)
        {
            if (at + 16u > sizeBytes) return no();
            uint64_t lo, hi;
            std::memcpy(&lo, packet + at, 8);
            std::memcpy(&hi, packet + at + 8, 8);
            const uint32_t nloop = uint32_t(lo & 0x7FFFu), nreg = uint32_t((lo >> 60) & 0xFu);
            if (((lo >> 58) & 3u) != 0u) return no();   // PACKED only
            const bool eop = (lo >> 15) & 1u;
            if (nreg == 1u && (hi & 0xFu) == 0xEu)
            {
                // an A+D tag: register writes that are not vertex registers (the front end applies it as sent)
                if (eop || at + 16u + nloop * 16u > sizeBytes) return no();
                for (uint32_t k = 0; k < nloop; ++k)
                {
                    const uint8_t address = packet[at + 16u + k * 16u + 8u];
                    if (address <= 0x05u || address == 0x0Cu || address == 0x0Du) return no();
                }
                at += 16u + nloop * 16u;
                continue;
            }
            const uint32_t type = uint32_t((lo >> 47) & 7u);
            if (nreg != 3u || (hi & 0xFFFu) != 0x412u || ((lo >> 46) & 1u) == 0u || (type != 3u && type != 4u) || nloop == 0u ||
                vertex + nloop > total || at + 16u + nloop * 48u > sizeBytes)
                return no();
            const bool strip = type == 4u;
            Batch::Segment seg;
            seg.prefix = prefix;
            seg.tag = at;
            seg.firstVertex = uint32_t(vertex);
            seg.vertices = nloop;
            seg.firstTriangle = uint32_t(batch.gsTriangles.size());
            const uint8_t *q = packet + at + 16u;
            for (uint32_t i = 0; i < nloop; ++i, q += 48u, ++vertex)
            {
                // as the front end's PACKED ST, RGBAQ and XYZF2 take them
                uint32_t st[3], rgba[4], xyz[4];
                std::memcpy(st, q, 12);
                std::memcpy(rgba, q + 16, 16);
                std::memcpy(xyz, q + 32, 16);
                GSVertex &v = batch.gsVertices[vertex];
                std::memcpy(&v.s, &st[0], 4);
                std::memcpy(&v.t, &st[1], 4);
                std::memcpy(&v.q, &st[2], 4);
                if (v.q == 0.0f) v.q = 1.0f;
                v.r = uint8_t(rgba[0]);
                v.g = uint8_t(rgba[1]);
                v.b = uint8_t(rgba[2]);
                v.a = uint8_t(rgba[3]);
                v.x = float(uint16_t(xyz[0])) / 16.0f;
                v.y = float(uint16_t(xyz[1])) / 16.0f;
                v.z = float((xyz[2] >> 4) & 0xFFFFFFu);
                v.fog = uint8_t(xyz[3] >> 4);
                const bool ends = strip ? i >= 2u : i % 3u == 2u;
                if (ends && !(xyz[3] & 0x8000u))
                    batch.gsTriangles.push_back({uint16_t(vertex - 2u), uint16_t(vertex - 1u), uint16_t(vertex)});
            }
            seg.triangles = uint32_t(batch.gsTriangles.size()) - seg.firstTriangle;
            batch.segments.push_back(seg);
            at += 16u + nloop * 48u;
            prefix = at;
            ended = eop;
        }
        if (at != sizeBytes || vertex != total || batch.segments.empty()) return no();
        batch.packet.assign(packet, packet + sizeBytes);
        buildDrawVertices(batch);
        return true;
    }

    void Scene::setDrawNative(bool on)
    {
        int expected = mode().load();
        if (on) mode().store(2);
        else if (expected == 2) mode().store(0);
    }

    void Scene::add(Batch &&batch)
    {
        std::lock_guard<std::mutex> lock(m_lock);
        if (batch.field != m_currentField)
        {
            if (m_currentField != UINT64_MAX)
            {
                m_completed.swap(m_current);
                m_completedField = m_currentField;
                m_completedFresh = true;
            }
            m_current.clear();
            m_currentField = batch.field;
            m_sequence = 0;
        }
        batch.sequence = m_sequence++;
        m_current.push_back(std::move(batch));
        ++m_seen;
    }

    bool Scene::takeCompletedField(std::vector<Batch> &out, uint64_t &field)
    {
        std::lock_guard<std::mutex> lock(m_lock);
        if (!m_completedFresh)
            return false;
        out.swap(m_completed);
        m_completed.clear();
        field = m_completedField;
        m_completedFresh = false;
        return true;
    }
} // namespace ps2x::native

// Issue 123 step 1: the camera at the game's camera rebuild, to the fork's renderer
void GSRasterBackend::FrameCamera(const GSGameFrame &camera)
{
    ps2x::native::Scene::FrameCamera c;
    c.seq = camera.id;
    c.camera = camera.camera;
    std::memcpy(c.screen, camera.screen, sizeof(c.screen));
    ps2x::native::Scene::pushFrameCamera(c);
}

// Issue 103 step 1: the default backend hands the game's frame record to the fork's renderer
void GSRasterBackend::EndGameFrame(const GSGameFrame &frame)
{
    ps2x::native::noteGameFrameEnd();   // issue 133: the stage ground is drawn once per game frame
    ps2x::native::Scene::GameFrame f;
    f.id = frame.id;
    f.camera = frame.camera;
    std::memcpy(f.screen, frame.screen, sizeof(f.screen));
    std::memcpy(f.projection, frame.projection, sizeof(f.projection));
    std::memcpy(f.viewport, frame.viewport, sizeof(f.viewport));
    ps2x::native::Scene::pushGameFrame(f);
}
