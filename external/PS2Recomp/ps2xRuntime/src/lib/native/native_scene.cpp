// DW5XL fork, issue 101: see runtime/native/native_scene.h.
#include "runtime/native/native_scene.h"
#include "runtime/ps2_vu1.h"
#include "runtime/gs/gs_backend.h"

#include <algorithm>
#include <atomic>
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

// Issue 103 step 1: the default backend hands the game's frame record to the fork's renderer
void GSRasterBackend::EndGameFrame(const GSGameFrame &frame)
{
    ps2x::native::Scene::GameFrame f;
    f.id = frame.id;
    f.camera = frame.camera;
    std::memcpy(f.screen, frame.screen, sizeof(f.screen));
    std::memcpy(f.projection, frame.projection, sizeof(f.projection));
    std::memcpy(f.viewport, frame.viewport, sizeof(f.viewport));
    ps2x::native::Scene::pushGameFrame(f);
}
