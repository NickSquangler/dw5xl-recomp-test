// DW5XL fork, issue 136 M2: see native_stage_objects.h.
#include "runtime/native/native_stage_objects.h"
#include "runtime/native/native_far_ground.h"   // issue 140 (the far view's data, held here)
#include "runtime/native/native_stage_ground.h"
#include "runtime/gs/gs_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace ps2x::native
{
    namespace
    {
        std::mutex g_lock;
        std::shared_ptr<const StageObjects> g_objects;

        float floatOf(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

        // the 3x3 part's scale (rows of rotation x scale)
        float scaleOf(const float (*m)[4])
        {
            return std::sqrt(m[0][0] * m[0][0] + m[0][1] * m[0][1] + m[0][2] * m[0][2]);
        }
    } // namespace

    namespace { std::shared_ptr<const FarGround> g_farGround; }   // issue 140
    void setStageFarGround(std::shared_ptr<const FarGround> farGround)
    {
        std::lock_guard<std::mutex> g(g_lock);
        g_farGround = std::move(farGround);
    }
    std::shared_ptr<const FarGround> stageFarGround()
    {
        std::lock_guard<std::mutex> g(g_lock);
        return g_farGround;
    }

    void setStageObjects(std::shared_ptr<const StageObjects> objects)
    {
        std::lock_guard<std::mutex> g(g_lock);
        g_objects = std::move(objects);
    }
    std::shared_ptr<const StageObjects> stageObjects()
    {
        std::lock_guard<std::mutex> g(g_lock);
        return g_objects;
    }

    bool isStageObjectRun(const StageObjects &objects, uint64_t modelKey)
    {
        return modelKey && std::binary_search(objects.runKeys.begin(), objects.runKeys.end(), modelKey);
    }

    // Issue 139: the VU1 thread's view of the frame (one VU1 thread: thread_local keeps it free of locks)
    namespace
    {
        struct SkipThread
        {
            float nearZa = 0.0f;          // the near layer's Z mapping, from the last kept grid patch
            bool nearKnown = false;
            bool groundPass = false;      // the last decoded run was a ground patch
            bool gridKept = false;        // this ground pass's first grid patch ran
            uint64_t keptField[2] = {~0ull, ~0ull};   // props, buildings: the field whose look run ran
            uint64_t objectFrames = 0, objectField = 0, groundFrames = 0, groundField = 0;
        };
        thread_local SkipThread t_skip;
        bool skipSwitch(const char *compareVar)
        {
            const char *off = std::getenv("PS2X_SKIP_REPLACED");
            if (off && *off == '0') return false;
            const char *cmp = std::getenv(compareVar);
            return !(cmp && *cmp && *cmp != '0');
        }
        // the stage copy drew within the last fields (its counter moved); the GS worker can be a few fields behind
        bool drawnLately(uint64_t now, uint64_t field, uint64_t &seen, uint64_t &seenField)
        {
            if (now != seen) { seen = now; seenField = field; }
            return seen != 0 && field - seenField <= 8u;
        }
    }
    void replacedOtherRun() { t_skip.groundPass = false; }
    bool skipReplacedRun(const ProgramDecoder &decoder, const uint8_t *vuData, const VU1State &state, Kind kind,
                         uint64_t field, SkipInfo &info)
    {
        static const bool objectsOn = skipSwitch("PS2X_STAGE_OBJECTS_COMPARE");
        static const bool groundOn = skipSwitch("PS2X_STAGE_GROUND_COMPARE");
        SkipThread &t = t_skip;
        info.adCount = 0;
        info.groundLayout = 0;
        if (!decoder.skipInfo || (kind != Kind::Terrain && kind != Kind::Prop && kind != Kind::Building) ||
            !decoder.skipInfo(vuData, state, kind, info))
        {
            t.groundPass = false;
            return false;
        }
        auto &n = counters();
        if (info.groundLayout)
        {
            // grid patches (layouts 1, 2) always run: the stage ground and the objects are built at a game frame's first
            // one, and which grid patch is a frame's first is known only on the GS side (the frame records reach it in GS
            // order; a pass's first patch fell in the frame before in 2.6 % of frames: out/139/on1, compare.log)
            if (!t.groundPass) t.gridKept = false;
            t.groundPass = true;
            if (info.groundLayout == 1 || info.groundLayout == 2)
            {
                t.gridKept = true;   // runs: the stage ground is built at it, and it names the stage
                t.nearZa = info.za;
                t.nearKnown = true;
                ++n.replacedKept[1];
                return false;
            }
            if (!groundOn || !Scene::drawNative() || !Scene::stageGroundFull() || !stageGround()) return false;
            if (!drawnLately(n.stageGroundFrames.load(std::memory_order_relaxed), field, t.groundFrames, t.groundField))
            {
                ++n.replacedKept[2];
                return false;
            }
            ++n.replacedSkipped[1];
            return true;
        }
        t.groundPass = false;
        if (!objectsOn || !Scene::drawNative() || !Scene::stageObjectsFull()) return false;
        const auto objects = stageObjects();
        if (!objects || !isStageObjectRun(*objects, info.modelKey)) return false;
        if (!t.nearKnown || std::fabs(info.za - t.nearZa) > 0.01f * std::fabs(t.nearZa) + 1.0f)
        {
            ++n.replacedKept[3];   // (the backend's rule: another camera's runs stay the game's)
            return false;
        }
        const int k = kind == Kind::Building ? 1 : 0;
        if (t.keptField[k] != field)
        {
            t.keptField[k] = field;   // one run of the kind per field runs: the renderer keeps the look from it
            ++n.replacedKept[0];
            return false;
        }
        if (!drawnLately(n.objectFrames.load(std::memory_order_relaxed), field, t.objectFrames, t.objectField))
        {
            ++n.replacedKept[2];
            return false;
        }
        ++n.replacedSkipped[0];
        return true;
    }

    void noteObjectRun(const GSNativeDraw &draw, const float (*stageToView)[4], StageObjectsLooks &looks)
    {
        if (!draw.mesh || (draw.mesh->kind != Kind::Prop && draw.mesh->kind != Kind::Building)) return;
        const Batch &b = *draw.mesh;
        const int k = b.kind == Kind::Building ? 1 : 0;
        StageObjectsLook &look = looks.kind[k];
        // the first triangle: its state, and its first vertex's alpha against the vertex colour's (alpha factor)
        const GSVertex *gv = nullptr;
        uint32_t mi = 0;
        if (draw.compact)
        {
            const uint32_t t = draw.triFirst;
            if (t >= b.gsTriangles.size()) return;
            mi = b.gsTriangles[t][0];
            if (mi >= b.gsVertices.size()) return;
            gv = &b.gsVertices[mi];
        }
        else
        {
            if (draw.triangles.empty() || draw.meshIndex.empty()) return;
            gv = &draw.triangles.front().vertices[0];
            mi = draw.meshIndex.front()[0];
        }
        if (mi >= b.vertices.size()) return;
        if (!looks.state[k]) looks.state[k] = std::make_shared<GSDrawState>();
        *looks.state[k] = draw.firstState();
        for (int c = 0; c < 3; ++c) look.ambient[c] = b.ambient[c];
        const float va = b.vertices[mi].color[3];
        look.alphaScale = va > 0.0f ? float(gv->a) / va : 1.0f;
        if (k == 1 && stageToView)
        {
            // view -> stage: the transform's rotation turned back (rows / scale, transposed)
            const float s = scaleOf(stageToView);
            if (s > 0.0f)
                for (int c = 0; c < 3; ++c)
                {
                    look.lightStage[c] = (stageToView[0][c] * b.light[0] + stageToView[1][c] * b.light[1] + stageToView[2][c] * b.light[2]) / s;
                    look.lightColor[c] = b.lightColor[c];
                }
        }
        look.known = true;
    }

    bool buildStageObjectJobs(const StageObjects &objects, const Batch &ground, const GSDrawState &groundState,
                              const StageGroundFog &fog, const StageObjectsLooks &looks,
                              std::vector<ObjectDrawGroup> &out, StageObjectsStats &stats, const StageObjectsOptions &opt)
    {
        out.clear();
        stats = {};
        const Camera &cam = ground.camera;
        if (!(cam.fx != 0.0f) || !(cam.fy != 0.0f) || objects.instances.empty()) return false;
        const float (*G)[4] = ground.modelToView;
        const float gs = scaleOf(G);
        if (!(gs > 0.0f)) return false;
        // the screen (absolute GS pixels) with a margin: a placement's sphere outside one of its four planes is culled
        const auto &c = groundState.context;
        const float ofx = c.xyoffset.ofx / 16.0f, ofy = c.xyoffset.ofy / 16.0f;
        const float sx0 = float(c.scissor.x0) + ofx - opt.margin, sx1 = float(c.scissor.x1) + 1.0f + ofx + opt.margin;
        const float sy0 = float(c.scissor.y0) + ofy - opt.margin, sy1 = float(c.scissor.y1) + 1.0f + ofy + opt.margin;
        // a point is inside when fx * X + (cx - sx0) * Z >= 0 etc. (Z > 0): planes through the eye, normalised
        float planes[4][3] = {{cam.fx, 0.0f, cam.cx - sx0}, {-cam.fx, 0.0f, sx1 - cam.cx},
                              {0.0f, cam.fy, cam.cy - sy0}, {0.0f, -cam.fy, sy1 - cam.cy}};
        for (auto &p : planes)
        {
            const float l = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
            if (l > 0.0f) for (float &v : p) v /= l;
        }
        // the light (view space) and the looks
        float lightView[3] = {};
        {
            const float *L = looks.kind[1].lightStage;
            for (int r = 0; r < 3; ++r) lightView[r] = (G[r][0] * L[0] + G[r][1] * L[1] + G[r][2] * L[2]) / gs;
        }
        const uint32_t rawColour = Scene::perPixelLighting() ? 2u : 0u;
        out.resize(objects.groups.size());
        for (size_t g = 0; g < out.size(); ++g) out[g].group = uint32_t(g);
        for (const StageObjectInstance &in : objects.instances)
        {
            ++stats.instances;
            if (in.model >= objects.models.size()) continue;
            const StageObjectModel &model = objects.models[in.model];
            float cv[3];
            for (int r = 0; r < 3; ++r) cv[r] = G[r][0] * in.center[0] + G[r][1] * in.center[1] + G[r][2] * in.center[2] + G[r][3];
            const float rv = in.radius * gs;
            bool visible = cv[2] + rv > opt.nearZ && cv[2] - rv < opt.maxDistance;
            for (int p = 0; p < 4 && visible; ++p) visible = planes[p][0] * cv[0] + planes[p][1] * cv[1] + planes[p][2] * cv[2] >= -rv;
            if (!visible)
            {
                ++stats.culled;
                continue;
            }
            const float dist = std::sqrt(cv[0] * cv[0] + cv[1] * cv[1] + cv[2] * cv[2]);
            const bool farLevel = dist >= objects.detailNear && !model.pieces[1].empty();
            ++(farLevel ? stats.farLevel : stats.nearLevel);
            // model -> view = G x placement
            float M[3][4];
            for (int r = 0; r < 3; ++r)
            {
                for (int k = 0; k < 4; ++k)
                    M[r][k] = G[r][0] * in.m[0][k] + G[r][1] * in.m[1][k] + G[r][2] * in.m[2][k] + (k == 3 ? G[r][3] : 0.0f);
            }
            const float ms = scaleOf(M);
            for (uint32_t pi : model.pieces[farLevel ? 1 : 0])
            {
                if (pi >= objects.pieces.size()) continue;
                const StageObjectPiece &piece = objects.pieces[pi];
                if (piece.group >= objects.groups.size() || !objects.groups[piece.group].known || !piece.indexCount) continue;
                const StageObjectGroup &grp = objects.groups[piece.group];
                const StageObjectsLook &look = looks.kind[grp.lit ? 1 : 0];
                if (!look.known) continue;
                ObjectDrawGroup &dg = out[piece.group];
                ObjectJob j{};
                std::memcpy(j.m, M, sizeof(M));
                j.src[0] = piece.vertexFirst; j.src[1] = piece.vertexCount; j.src[2] = piece.indexFirst; j.src[3] = piece.indexCount;
                j.dst[0] = dg.vertices; j.dst[1] = dg.indices; j.dst[2] = dg.vertices; j.dst[3] = 0;
                for (int k = 0; k < 3; ++k) j.ambient[k] = look.ambient[k];
                j.ambient[3] = look.alphaScale;
                for (int k = 0; k < 3; ++k) { j.light[k] = lightView[k]; j.lightColor[k] = look.lightColor[k]; }
                const uint32_t flags = (grp.lit ? 1u | rawColour : 0u) | (fog.known ? 4u : 0u);
                j.light[3] = floatOf(flags);
                j.lightColor[3] = ms > 0.0f ? 1.0f / ms : 0.0f;
                j.cam0[0] = cam.fx; j.cam0[1] = cam.fy; j.cam0[2] = cam.cx; j.cam0[3] = cam.cy;
                j.cam1[0] = cam.za; j.cam1[1] = cam.zb; j.cam1[2] = ofx; j.cam1[3] = ofy;   // (the renderer sets its offsets)
                j.cam2[0] = 4294967295.0f;                                                 // (the renderer sets the Z limit)
                j.cam2[1] = float(fog.a); j.cam2[2] = float(fog.b);
                j.cam2[3] = 255.0f;
                dg.jobs.push_back(j);
                dg.vertices += piece.vertexCount;
                dg.indices += piece.indexCount;
                ++stats.jobs;
                stats.triangles += piece.indexCount / 3u;
            }
        }
        out.erase(std::remove_if(out.begin(), out.end(), [](const ObjectDrawGroup &g) { return g.jobs.empty(); }), out.end());
        return !out.empty();
    }

    void applyObjectGroup(GSDrawState &state, const StageObjectGroup &g)
    {
        const uint64_t b = g.tex0;
        GSTex0Reg &t = state.context.tex0;
        t.tbp0 = uint32_t(b & 0x3FFFu);
        t.tbw = uint8_t(b >> 14 & 0x3Fu);
        t.psm = uint8_t(b >> 20 & 0x3Fu);
        t.tw = uint8_t(b >> 26 & 0xFu);
        t.th = uint8_t(b >> 30 & 0xFu);
        t.tcc = uint8_t(b >> 34 & 1u);
        t.tfx = uint8_t(b >> 35 & 3u);
        t.cbp = uint32_t(b >> 37 & 0x3FFFu);
        t.cpsm = uint8_t(b >> 51 & 0xFu);
        t.csm = uint8_t(b >> 55 & 1u);
        t.csa = uint8_t(b >> 56 & 0x1Fu);
        t.cld = uint8_t(b >> 61 & 7u);
        state.context.tex1 = g.tex1;
        state.context.clamp = g.clamp;
        state.context.miptbp1 = g.miptbp1;
    }

    void objectJobTriangles(const StageObjects &o, const ObjectJob &j, std::vector<std::array<GSVertex, 3>> &out)
    {
        const float nearZ = 10.0f;
        auto vertex = [&](uint32_t local, GSVertex &g) -> bool {
            const float *p = &o.vertices[size_t(j.src[0] + local) * kObjectVertexFloats];
            float v[3];
            for (int r = 0; r < 3; ++r) v[r] = j.m[r][0] * p[0] + j.m[r][1] * p[1] + j.m[r][2] * p[2] + j.m[r][3];
            if (!(v[2] > nearZ)) return false;
            const double iz = 1.0 / v[2];
            g.x = float(j.cam0[0] * v[0] * iz + j.cam0[2]);
            g.y = float(j.cam0[1] * v[1] * iz + j.cam0[3]);
            g.z = std::clamp(double(j.cam1[0]) + double(j.cam1[1]) * iz, 0.0, double(j.cam2[0]));
            g.q = float(iz);
            return true;
        };
        for (uint32_t t = 0; t + 2 < j.src[3]; t += 3)
        {
            std::array<GSVertex, 3> tri{};
            bool ok = true;
            for (int k = 0; k < 3 && ok; ++k) ok = vertex(o.indices[j.src[2] + t + uint32_t(k)], tri[size_t(k)]);
            if (ok) out.push_back(tri);
        }
    }
} // namespace ps2x::native
