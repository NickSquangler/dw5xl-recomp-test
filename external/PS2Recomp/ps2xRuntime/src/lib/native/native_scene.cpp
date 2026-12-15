// DW5XL fork, issue 101: see runtime/native/native_scene.h.
#include "runtime/native/native_scene.h"
#include "runtime/ps2_vu1.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <deque>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace ps2x::native
{
    namespace
    {
        // The character program's own code (entry 0x0010 up to 0x0950), wherever its microcode image puts it.
        constexpr uint32_t kEntry = 0x0010, kEnd = 0x0950;
        constexpr uint64_t kCodeHash = 0x0064f9db3e75f3ebull;

        uint64_t fnv(const uint8_t *data, size_t size)
        {
            uint64_t h = 1469598103934665603ull;
            for (size_t i = 0; i < size; ++i)
                h = (h ^ data[i]) * 1099511628211ull;
            return h;
        }

        struct Q { float f[4]; int32_t i[4]; };
        Q qw(const uint8_t *data, uint32_t address)
        {
            Q q;
            std::memcpy(q.f, data + (address & 0x3FFu) * 16u, 16);
            std::memcpy(q.i, data + (address & 0x3FFu) * 16u, 16);
            return q;
        }

        // A clip matrix (m[row][column], columns as the program keeps them) split into the projection (Camera) and
        // the view-space transform: view = sr * p + t, sr a rotation scaled by `scale` (the model's own scale).
        struct Split { float sr[3][3]; float t[3]; float scale; Camera cam; bool ok; };

        Split splitClip(const float (&m)[4][4])
        {
            Split b{};
            const float rw[3] = {m[3][0], m[3][1], m[3][2]};
            const float tw = m[3][3];
            const float sc = std::sqrt(rw[0] * rw[0] + rw[1] * rw[1] + rw[2] * rw[2]);
            if (!(sc > 1e-6f))
                return b;
            const float u[3] = {rw[0] / sc, rw[1] / sc, rw[2] / sc};
            auto dot = [&](int row) { return (m[row][0] * u[0] + m[row][1] * u[1] + m[row][2] * u[2]) / sc; };
            const float cx = dot(0), cy = dot(1), za = dot(2);
            float rx[3], ry[3];
            for (int k = 0; k < 3; ++k)
            {
                rx[k] = m[0][k] - cx * rw[k];
                ry[k] = m[1][k] - cy * rw[k];
            }
            const float fx = std::sqrt(rx[0] * rx[0] + rx[1] * rx[1] + rx[2] * rx[2]) / sc;
            const float fy = std::sqrt(ry[0] * ry[0] + ry[1] * ry[1] + ry[2] * ry[2]) / sc;
            if (!(fx > 1e-6f) || !(fy > 1e-6f))
                return b;
            for (int k = 0; k < 3; ++k)
            {
                b.sr[0][k] = rx[k] / fx;
                b.sr[1][k] = ry[k] / fy;
                b.sr[2][k] = rw[k];
            }
            b.t[0] = (m[0][3] - cx * tw) / fx;
            b.t[1] = (m[1][3] - cy * tw) / fy;
            b.t[2] = tw;
            b.scale = sc;
            b.cam = Camera{fx, fy, cx, cy, za, m[2][3] - za * tw};
            b.ok = true;
            return b;
        }

        // One bone: its clip matrix (4 column qwords at base + 296); see tools/debug/vu1_scene_export.py split().
        struct Bone { float sr[3][3]; float t[3]; Camera cam; float lightLocal[3]; bool ok; };

        Bone bone(const uint8_t *data, uint32_t base)
        {
            Bone b{};
            float m[4][4]; // m[row][column]
            for (int c = 0; c < 4; ++c)
            {
                const Q col = qw(data, base + 296u + uint32_t(c));
                for (int r = 0; r < 4; ++r)
                    m[r][c] = col.f[r];
            }
            const Split s = splitClip(m);
            if (!s.ok)
                return b;
            std::memcpy(b.sr, s.sr, sizeof(b.sr));
            std::memcpy(b.t, s.t, sizeof(b.t));
            b.cam = s.cam;
            for (int k = 0; k < 3; ++k)
                b.lightLocal[k] = qw(data, base + 16u + uint32_t(k)).f[0];
            b.ok = true;
            return b;
        }

        // Phase 3: the world programs whose inputs are decoded, by entry and code (up to the program's end bit).
        struct WorldProgram { uint32_t entry, end; uint64_t hash; Kind kind; };
        constexpr WorldProgram kWorld[] = {
            {0x0800, 0x0C48, 0x6086210887cf982cull, Kind::Terrain},  // the ground and hills
            {0x2400, 0x27E0, 0x871dd9aa513d6534ull, Kind::Building}, // walls, gates, towers
            {0x2400, 0x2750, 0x1924deb5ab14f303ull, Kind::Building}, // buildings further away
            {0x0800, 0x0B18, 0x10f49d7f316905c0ull, Kind::Prop},     // trees, fences, distant camps
        };
    } // namespace

    bool isCharacterProgram(const uint8_t *vuCode, uint32_t pc, uint64_t codeGeneration)
    {
        if (pc != kEntry || !vuCode)
            return false;
        thread_local uint64_t s_generation = ~0ull;
        thread_local const uint8_t *s_code = nullptr;
        thread_local bool s_match = false;
        if (codeGeneration != s_generation || vuCode != s_code)
        {
            s_generation = codeGeneration;
            s_code = vuCode;
            s_match = fnv(vuCode + kEntry, kEnd - kEntry) == kCodeHash;
        }
        return s_match;
    }

    bool isWorldProgram(const uint8_t *vuCode, uint32_t pc, uint64_t codeGeneration, Kind &kind)
    {
        if ((pc != 0x0800 && pc != 0x2400) || !vuCode)
            return false;
        struct Cache { uint64_t generation = ~0ull; const uint8_t *code = nullptr; int match = -1; };
        thread_local Cache s_cache[2];
        Cache &c = s_cache[pc == 0x2400 ? 1 : 0];
        if (codeGeneration != c.generation || vuCode != c.code)
        {
            c.generation = codeGeneration;
            c.code = vuCode;
            c.match = -1;
            for (int i = 0; i < int(sizeof(kWorld) / sizeof(kWorld[0])); ++i)
                if (kWorld[i].entry == pc && fnv(vuCode + kWorld[i].entry, kWorld[i].end - kWorld[i].entry) == kWorld[i].hash)
                {
                    c.match = i;
                    break;
                }
        }
        if (c.match < 0)
            return false;
        kind = kWorld[c.match].kind;
        return true;
    }

    bool decodeWorldBatch(const uint8_t *vuData, const VU1State &state, Kind kind, Batch &out)
    {
        float m[4][4]; // the clip matrix: vf1-vf4 are its columns
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r)
                m[r][c] = state.vf[1 + c][r];
        const Split s = splitClip(m);
        if (!s.ok)
            return false;
        out.kind = kind;
        out.camera = s.cam;
        const uint32_t top = state.top & 0x3FFu;
        const int32_t batches = std::max<int32_t>(qw(vuData, top).i[0], 1);
        if (batches > 64)
            return false;
        out.vertices.clear();
        uint32_t p = top + 1u;
        for (int32_t b = 0; b < batches; ++b)
        {
            const uint32_t n = uint32_t(qw(vuData, p).i[0]) & 0x7FFFu;
            ++p;
            if (n > 1024u || out.vertices.size() + n > 4096u)
                return false;
            // per batch: n positions, [n normals], n colours, n texture coordinates
            const bool normals = kind != Kind::Prop;
            const uint32_t colors = p + (normals ? 2u : 1u) * n, uvs = colors + n;
            for (uint32_t i = 0; i < n; ++i)
            {
                const Q pos = qw(vuData, p + i), nrm = qw(vuData, p + n + i), col = qw(vuData, colors + i),
                        uv = qw(vuData, uvs + i);
                Vertex vx{};
                for (int r = 0; r < 3; ++r)
                {
                    vx.pos[r] = s.sr[r][0] * pos.f[0] + s.sr[r][1] * pos.f[1] + s.sr[r][2] * pos.f[2] + s.t[r];
                    if (normals)
                        vx.normal[r] = (s.sr[r][0] * nrm.f[0] + s.sr[r][1] * nrm.f[1] + s.sr[r][2] * nrm.f[2]) / s.scale;
                }
                for (int k = 0; k < 4; ++k)
                    vx.color[k] = col.f[k];
                vx.uv[0] = uv.f[0];
                vx.uv[1] = uv.f[1];
                out.vertices.push_back(vx);
            }
            p += (normals ? 4u : 3u) * n;
        }
        // A2 step 2: the transform and a key for the run's model-space data (positions of its first vertices as sent)
        for (int r = 0; r < 3; ++r)
        {
            for (int k = 0; k < 3; ++k) out.modelToView[r][k] = s.sr[r][k];
            out.modelToView[r][3] = s.t[r];
        }
        {
            const uint32_t first = top + 2u;   // the first batch's positions
            uint64_t key = 0xcbf29ce484222325ull;
            const uint32_t n0 = uint32_t(qw(vuData, top + 1u).i[0]) & 0x7FFFu;
            for (uint32_t i = 0; i < std::min<uint32_t>(n0, 4u); ++i)
            {
                const Q pos = qw(vuData, first + i);
                for (int k = 0; k < 3; ++k)
                {
                    uint32_t bits;
                    std::memcpy(&bits, &pos.f[k], 4);
                    key = (key ^ bits) * 0x100000001b3ull;
                }
            }
            out.modelKey = (key ^ uint64_t(kind)) * 0x100000001b3ull | 1u;
        }
        // The light in model space (vf5-vf7, x) turned into view space: the program lights with N.L in model space,
        // the same number in view space (the rotation keeps lengths and angles).
        const bool lit = kind != Kind::Prop;   // props: colour = floor(vertex colour * vf11), no light
        const float L[3] = {state.vf[5][0], state.vf[6][0], state.vf[7][0]};
        for (int r = 0; r < 3; ++r)
        {
            out.light[r] = lit ? (s.sr[r][0] * L[0] + s.sr[r][1] * L[1] + s.sr[r][2] * L[2]) / s.scale : 0.0f;
            out.lightColor[r] = lit ? state.vf[8][r] : 0.0f;
            out.ambient[r] = state.vf[11][r];
            out.maxColor[r] = 255.0f;
        }
        return !out.vertices.empty();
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

    bool decodeCharacterBatch(const uint8_t *vuData, const VU1State &state, Batch &out)
    {
        const uint32_t top = state.top & 0x3FFu;
        const uint32_t count = uint32_t(qw(vuData, top + 3u).i[0]) & 0x7FFFu;
        if (count == 0 || count > 256)
            return false;
        for (uint32_t k = 0; k < 4; ++k)
            std::memcpy(&out.header[2 * k], vuData + ((top + k) & 0x3FFu) * 16u, 16);
        out.vertices.clear();
        out.vertices.reserve(count);
        uint32_t p = top + 4u;
        bool haveCamera = false;
        float lightSum[3] = {}, lightWeight = 0;
        for (uint32_t v = 0; v < count; ++v)
        {
            const Q h = qw(vuData, p++);
            const int bones = h.i[3];
            if (bones < 1 || bones > 3)
                return false;
            Vertex vx{};
            vx.uv[0] = h.f[0];
            vx.uv[1] = h.f[1];
            vx.noKick = (h.i[2] & 0x8000) != 0;
            for (int k = 0; k < bones; ++k)
            {
                const Q n = qw(vuData, p), pos = qw(vuData, p + 1u);
                p += 2u;
                const Bone b = bone(vuData, uint32_t(n.i[3]));
                if (!b.ok)
                    return false;
                if (!haveCamera)
                {
                    out.camera = b.cam;
                    haveCamera = true;
                }
                for (int r = 0; r < 3; ++r)
                {
                    vx.pos[r] += b.sr[r][0] * pos.f[0] + b.sr[r][1] * pos.f[1] + b.sr[r][2] * pos.f[2] + b.t[r] * pos.f[3];
                    vx.normal[r] += b.sr[r][0] * n.f[0] + b.sr[r][1] * n.f[1] + b.sr[r][2] * n.f[2];
                    // the bone-space light direction back to view space (R orthonormal: R * l)
                    lightSum[r] += b.sr[r][0] * b.lightLocal[0] + b.sr[r][1] * b.lightLocal[1] + b.sr[r][2] * b.lightLocal[2];
                }
                lightWeight += 1.0f;
            }
            // Not normalised: the program lights with the weighted sum as it is (its length is part of the shading).
            out.vertices.push_back(vx);
        }
        const float l = std::sqrt(lightSum[0] * lightSum[0] + lightSum[1] * lightSum[1] + lightSum[2] * lightSum[2]);
        for (int k = 0; k < 3; ++k)
        {
            out.light[k] = l > 1e-6f ? lightSum[k] / l : 0.0f;
            out.lightColor[k] = state.vf[12][k];
            out.ambient[k] = state.vf[15][k];
            out.maxColor[k] = state.vf[29][k];
        }
        (void)lightWeight;
        return true;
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
    float Scene::specularMax()
    {
        static const float value = [] {
            const char *v = std::getenv("PS2X_SPECULAR_MAX");
            const float f = (v && *v) ? float(std::atof(v)) : 0.35f;
            return std::clamp(f, 0.0f, 1.0f);
        }();
        return value;
    }
    namespace { std::atomic<bool> g_shadows{true}; }
    bool Scene::shadows() { return g_shadows.load(std::memory_order_relaxed); }
    void Scene::setShadows(bool on) { g_shadows.store(on, std::memory_order_relaxed); }
    namespace { std::atomic<bool> g_ao{true}; }
    bool Scene::ambientOcclusion() { return g_ao.load(std::memory_order_relaxed); }
    void Scene::setAmbientOcclusion(bool on) { g_ao.store(on, std::memory_order_relaxed); }
    namespace { std::atomic<bool> g_gi{true}; }
    bool Scene::globalIllumination() { return g_gi.load(std::memory_order_relaxed); }
    void Scene::setGlobalIllumination(bool on) { g_gi.store(on, std::memory_order_relaxed); }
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
    namespace { std::atomic<bool> g_terrain{true}, g_buildings{true}, g_props{true}; }
    bool Scene::nativeProps() { return g_props.load(std::memory_order_relaxed); }
    void Scene::setNativeProps(bool on) { g_props.store(on, std::memory_order_relaxed); }
    bool Scene::nativeTerrain() { return g_terrain.load(std::memory_order_relaxed); }
    void Scene::setNativeTerrain(bool on) { g_terrain.store(on, std::memory_order_relaxed); }
    bool Scene::nativeBuildings() { return g_buildings.load(std::memory_order_relaxed); }
    void Scene::setNativeBuildings(bool on) { g_buildings.store(on, std::memory_order_relaxed); }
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
