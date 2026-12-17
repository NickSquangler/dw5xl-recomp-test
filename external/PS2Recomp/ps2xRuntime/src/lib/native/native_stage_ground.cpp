// DW5XL fork, issue 133 M2: the stage's whole ground as native draws (see runtime/native/native_stage_ground.h).
#include "runtime/native/native_stage_ground.h"
#include "runtime/native/native_scene.h"
#include "runtime/gs/gs_backend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>

namespace ps2x::native
{
    namespace
    {
        std::mutex g_lock;
        std::shared_ptr<const StageGround> g_ground;
        std::atomic<uint64_t> g_frameEnds{0};

        GSTex0Reg tex0Of(uint64_t b)
        {
            GSTex0Reg t;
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
            return t;
        }

        // a ground point in view space with what one pass of it draws
        struct VV { float p[3], n[3], uv[2], rgba[4]; };
        VV lerp(const VV &a, const VV &b, float t)
        {
            VV r;
            for (int i = 0; i < 3; ++i) { r.p[i] = a.p[i] + t * (b.p[i] - a.p[i]); r.n[i] = a.n[i] + t * (b.n[i] - a.n[i]); }
            for (int i = 0; i < 2; ++i) r.uv[i] = a.uv[i] + t * (b.uv[i] - a.uv[i]);
            for (int i = 0; i < 4; ++i) r.rgba[i] = a.rgba[i] + t * (b.rgba[i] - a.rgba[i]);
            return r;
        }
    } // namespace

    double triangleScreenArea(const GSDrawState &state, const GSVertex *v)
    {
        const double ofx = state.context.xyoffset.ofx / 16.0, ofy = state.context.xyoffset.ofy / 16.0;
        const double rx0 = state.context.scissor.x0 + ofx, rx1 = state.context.scissor.x1 + 1.0 + ofx;
        const double ry0 = state.context.scissor.y0 + ofy, ry1 = state.context.scissor.y1 + 1.0 + ofy;
        double px[9], py[9], qx[9], qy[9];
        int n = 3;
        for (int i = 0; i < 3; ++i) { px[i] = v[i].x; py[i] = v[i].y; }
        for (int side = 0; side < 4 && n; ++side)
        {
            auto in = [&](double x, double y) { return side == 0 ? x >= rx0 : side == 1 ? x <= rx1 : side == 2 ? y >= ry0 : y <= ry1; };
            int m = 0;
            for (int i = 0; i < n; ++i)
            {
                const int j = (i + 1) % n;
                const bool a = in(px[i], py[i]), b = in(px[j], py[j]);
                if (a) { qx[m] = px[i]; qy[m] = py[i]; ++m; }
                if (a != b)
                {
                    const double t = side < 2 ? ((side == 0 ? rx0 : rx1) - px[i]) / (px[j] - px[i])
                                              : ((side == 2 ? ry0 : ry1) - py[i]) / (py[j] - py[i]);
                    qx[m] = px[i] + t * (px[j] - px[i]); qy[m] = py[i] + t * (py[j] - py[i]); ++m;
                }
            }
            n = m;
            for (int i = 0; i < n; ++i) { px[i] = qx[i]; py[i] = qy[i]; }
        }
        double a2 = 0.0;
        for (int i = 0; i < n; ++i) { const int j = (i + 1) % n; a2 += px[i] * py[j] - px[j] * py[i]; }
        return std::fabs(a2) * 0.5;
    }

    void compareStageGround(const std::vector<std::array<GSVertex, 3>> &game, const std::vector<GSNativeDraw> &ours,
                            const GSDrawState &state, float za, float zb, StageGroundCompare &out,
                            std::vector<uint8_t> *picture, int *pictureW, int *pictureH)
    {
        const double ofx = state.context.xyoffset.ofx / 16.0, ofy = state.context.xyoffset.ofy / 16.0;
        const int x0 = state.context.scissor.x0, y0 = state.context.scissor.y0;
        const int w = int(state.context.scissor.x1) - x0 + 1, h = int(state.context.scissor.y1) - y0 + 1;
        if (w <= 0 || h <= 0 || w > 4096 || h > 4096) return;
        std::vector<double> gz(size_t(w) * h, -1.0), oz(size_t(w) * h, -1.0);
        auto raster = [&](const GSVertex *v, std::vector<double> &buf) {
            double X[3], Y[3];
            for (int i = 0; i < 3; ++i) { X[i] = v[i].x - ofx - x0; Y[i] = v[i].y - ofy - y0; }
            const double d = (Y[1] - Y[2]) * (X[0] - X[2]) + (X[2] - X[1]) * (Y[0] - Y[2]);
            if (std::fabs(d) < 1e-12) return;
            const int bx0 = std::max(0, int(std::floor(std::min({X[0], X[1], X[2]})))), bx1 = std::min(w - 1, int(std::ceil(std::max({X[0], X[1], X[2]}))));
            const int by0 = std::max(0, int(std::floor(std::min({Y[0], Y[1], Y[2]})))), by1 = std::min(h - 1, int(std::ceil(std::max({Y[0], Y[1], Y[2]}))));
            for (int py = by0; py <= by1; ++py)
                for (int px = bx0; px <= bx1; ++px)
                {
                    const double cx = px + 0.5, cy = py + 0.5;
                    const double a = ((Y[1] - Y[2]) * (cx - X[2]) + (X[2] - X[1]) * (cy - Y[2])) / d;
                    const double b = ((Y[2] - Y[0]) * (cx - X[2]) + (X[0] - X[2]) * (cy - Y[2])) / d;
                    const double c = 1.0 - a - b;
                    if (a < 0.0 || b < 0.0 || c < 0.0) continue;
                    const double z = a * v[0].z + b * v[1].z + c * v[2].z;   // GS Z is linear on the screen
                    double &o = buf[size_t(py) * w + size_t(px)];
                    o = std::max(o, z);
                }
        };
        for (const auto &t : game) raster(t.data(), gz);
        for (const GSNativeDraw &d : ours)
            for (const GSPrimitiveBatch &t : d.triangles) raster(t.vertices.data(), oz);
        if (picture)
        {
            picture->assign(gz.size() * 3, 0);
            *pictureW = w;
            *pictureH = h;
        }
        auto paint = [&](size_t i, uint8_t r, uint8_t g, uint8_t b) {
            if (!picture) return;
            (*picture)[i * 3] = r; (*picture)[i * 3 + 1] = g; (*picture)[i * 3 + 2] = b;
        };
        for (size_t i = 0; i < gz.size(); ++i)
        {
            if (gz[i] < 0.0) { if (oz[i] >= 0.0) paint(i, 70, 70, 70); continue; }
            paint(i, 255, 0, 0);
            ++out.gamePixels;
            if (oz[i] < 0.0) continue;
            ++out.covered;
            const double dg = zb / std::max(1e-9, gz[i] - za), dz = zb / std::max(1e-9, oz[i] - za);
            const double rel = std::fabs(dz - dg) / std::max(1e-9, dg);
            out.worstRel = std::max(out.worstRel, rel);
            if (rel <= 0.005) { ++out.depthOk; paint(i, 0, 200, 0); }
            else if (dz > dg) paint(i, 40, 80, 255);
            else paint(i, 255, 230, 0);
        }
    }

    void setStageGround(std::shared_ptr<const StageGround> ground)
    {
        std::lock_guard<std::mutex> g(g_lock);
        g_ground = std::move(ground);
    }
    std::shared_ptr<const StageGround> stageGround()
    {
        std::lock_guard<std::mutex> g(g_lock);
        return g_ground;
    }
    void noteGameFrameEnd() { g_frameEnds.fetch_add(1, std::memory_order_relaxed); }
    uint64_t gameFramesEnded() { return g_frameEnds.load(std::memory_order_relaxed); }

    bool buildStageGroundDraws(const StageGround &ground, const GSNativeDraw &templ, StageGroundFog &fog,
                               std::vector<GSNativeDraw> &out, StageGroundStats &stats, const StageGroundOptions &opt)
    {
        out.clear();
        stats = {};
        if (!templ.mesh || templ.triangles.empty() || templ.meshIndex.size() != templ.triangles.size() || ground.chunks.empty())
            return false;
        const Batch &tb = *templ.mesh;
        const Camera &cam = tb.camera;
        if (!(cam.fx != 0.0f) || !(cam.fy != 0.0f))
            return false;
        const float(&M)[3][4] = tb.modelToView;
        const float scale = std::sqrt(M[0][0] * M[0][0] + M[0][1] * M[0][1] + M[0][2] * M[0][2]);
        if (!(scale > 0.0f))
            return false;
        const GSDrawState &base = templ.triangles.front().state;

        // the template's fog: GS fog = a + b / depth, fitted over its vertices that are not clamped
        if (base.prim.fge)
        {
            double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, lo = 1e30, hi = -1e30;
            for (size_t t = 0; t < templ.triangles.size(); ++t)
                for (int k = 0; k < 3; ++k)
                {
                    const uint16_t mi = templ.meshIndex[t][size_t(k)];
                    if (mi >= tb.vertices.size()) continue;
                    const double z = tb.vertices[mi].pos[2], f = templ.triangles[t].vertices[size_t(k)].fog;
                    if (!(z > 1e-3) || f <= 0.0 || f >= 255.0) continue;
                    const double x = 1.0 / z;
                    n += 1; sx += x; sy += f; sxx += x * x; sxy += x * f;
                    lo = std::min(lo, x); hi = std::max(hi, x);
                }
            const double det = n * sxx - sx * sx;
            if (n >= 3 && hi > lo * 1.05 && std::fabs(det) > 1e-30)
            {
                fog.b = (n * sxy - sx * sy) / det;
                fog.a = (sy - fog.b * sx) / n;
                fog.known = true;
            }
        }
        const uint8_t fixedFog = templ.triangles.front().vertices[0].fog;
        // the template's colour: PS2 colour = k * vertex colour per channel (the program's light; least squares)
        {
            double num[3] = {}, den[3] = {};
            for (size_t t = 0; t < templ.triangles.size(); ++t)
                for (int k = 0; k < 3; ++k)
                {
                    const uint16_t mi = templ.meshIndex[t][size_t(k)];
                    if (mi >= tb.vertices.size()) continue;
                    const GSVertex &g = templ.triangles[t].vertices[size_t(k)];
                    const uint8_t out[3] = {g.r, g.g, g.b};
                    for (int c = 0; c < 3; ++c)
                    {
                        const double m = tb.vertices[mi].color[c];
                        num[c] += m * out[c];
                        den[c] += m * m;
                    }
                }
            if (den[0] > 0.0 && den[1] > 0.0 && den[2] > 0.0)
            {
                for (int c = 0; c < 3; ++c) fog.color[c] = num[c] / den[c];
                fog.colorKnown = true;
            }
        }
        const double colorScale[3] = {fog.colorKnown ? fog.color[0] : 1.0, fog.colorKnown ? fog.color[1] : 1.0,
                                      fog.colorKnown ? fog.color[2] : 1.0};

        // the screen the patch draws into, for culling (with a margin)
        const float ofx = base.context.xyoffset.ofx / 16.0f, ofy = base.context.xyoffset.ofy / 16.0f;
        const float margin = 64.0f;
        const float sx0 = float(base.context.scissor.x0) - margin, sx1 = float(base.context.scissor.x1) + 1.0f + margin;
        const float sy0 = float(base.context.scissor.y0) - margin, sy1 = float(base.context.scissor.y1) + 1.0f + margin;
        const float kx = cam.cx - ofx, ky = cam.cy - ofy;
        auto toView = [&](const float p[3], float v[3]) {
            for (int r = 0; r < 3; ++r) v[r] = M[r][0] * p[0] + M[r][1] * p[1] + M[r][2] * p[2] + M[r][3];
        };

        struct Acc { Batch batch; GSNativeDraw draw; GSDrawState state; };
        std::deque<Acc> accs;   // stable references while it grows
        std::map<std::pair<int, uint64_t>, std::vector<size_t>> byKey;   // (pass, tex0) -> accumulators
        auto accFor = [&](int pass, const StageGroundRegs &regs) -> Acc & {
            auto &list = byKey[{pass, regs.tex0 ^ (regs.tex1 * 31u) ^ (regs.clamp * 131u) ^ (regs.miptbp1 * 7u)}];
            if (list.empty() || accs[list.back()].batch.vertices.size() + 12u > 65535u)
            {
                list.push_back(accs.size());
                accs.emplace_back();
                Acc &a = accs.back();
                a.batch.kind = Kind::Terrain;
                a.batch.field = tb.field;
                a.batch.sequence = tb.sequence;
                a.batch.camera = tb.camera;
                std::copy(std::begin(tb.light), std::end(tb.light), a.batch.light);
                std::copy(std::begin(tb.lightColor), std::end(tb.lightColor), a.batch.lightColor);
                std::copy(std::begin(tb.ambient), std::end(tb.ambient), a.batch.ambient);
                std::copy(std::begin(tb.maxColor), std::end(tb.maxColor), a.batch.maxColor);
                std::copy(std::begin(tb.header), std::end(tb.header), a.batch.header);
                std::memcpy(a.batch.modelToView, tb.modelToView, sizeof(a.batch.modelToView));
                a.batch.modelKey = (0x133ull << 40 ^ uint64_t(uint32_t(ground.entry))) * 0x100000001b3ull | 1u;
                a.state = base;
                a.state.context.tex0 = tex0Of(regs.tex0);
                a.state.context.tex1 = regs.tex1;
                a.state.context.clamp = regs.clamp;
                a.state.context.miptbp1 = regs.miptbp1;
                a.draw.oneState = true;
            }
            return accs[list.back()];
        };
        auto screenArea = [&](const GSVertex *v) { return triangleScreenArea(base, v); };
        int areaKind = 0;   // set per triangle: 0 layer 1, 1 layer 2, 2 skirt
        auto emit = [&](Acc &a, const VV *tri) {
            GSPrimitiveBatch pb;
            pb.vertexCount = 3;
            pb.state = a.state;
            std::array<uint16_t, 3> idx{};
            for (int k = 0; k < 3; ++k)
            {
                const VV &v = tri[k];
                Vertex mv{};
                std::memcpy(mv.pos, v.p, sizeof(mv.pos));
                std::memcpy(mv.normal, v.n, sizeof(mv.normal));
                mv.uv[0] = v.uv[0];
                mv.uv[1] = v.uv[1];
                std::memcpy(mv.color, v.rgba, sizeof(mv.color));
                mv.noKick = false;
                idx[size_t(k)] = uint16_t(a.batch.vertices.size());
                a.batch.vertices.push_back(mv);
                GSVertex &g = pb.vertices[size_t(k)];
                const float iz = 1.0f / v.p[2];
                g.x = cam.fx * v.p[0] * iz + cam.cx;
                g.y = cam.fy * v.p[1] * iz + cam.cy;
                g.z = double(cam.za) + double(cam.zb) * double(iz);
                g.r = uint8_t(std::clamp(std::lround(v.rgba[0] * colorScale[0]), 0L, 255L));
                g.g = uint8_t(std::clamp(std::lround(v.rgba[1] * colorScale[1]), 0L, 255L));
                g.b = uint8_t(std::clamp(std::lround(v.rgba[2] * colorScale[2]), 0L, 255L));
                g.a = uint8_t(std::clamp(std::lround(v.rgba[3]), 0L, 255L));
                g.q = iz;
                g.s = v.uv[0] * iz;
                g.t = v.uv[1] * iz;
                g.fog = fog.known ? uint8_t(std::clamp(std::lround(fog.a + fog.b * double(iz)), 0L, 255L)) : fixedFog;
            }
            stats.area[areaKind] += screenArea(pb.vertices.data());
            a.draw.triangles.push_back(pb);
            a.draw.meshIndex.push_back(idx);
            ++stats.triangles;
        };

        // every chunk's level first (culled ones too): an edge's skirt is drawn only where the levels differ
        auto levelOf = [&](const StageGroundChunk &ch) {
            const float mid[3] = {(ch.lo[0] + ch.hi[0]) * 0.5f, (ch.lo[1] + ch.hi[1]) * 0.5f, (ch.lo[2] + ch.hi[2]) * 0.5f};
            float mv[3];
            toView(mid, mv);
            const float dist = std::sqrt(mv[0] * mv[0] + mv[1] * mv[1] + mv[2] * mv[2]);
            return dist < opt.levelDistance[0] ? 0 : dist < opt.levelDistance[1] ? 1 : 2;
        };
        std::map<std::pair<int, int>, int> levels;
        for (const StageGroundChunk &ch : ground.chunks)
            levels[{ch.ix, ch.iz}] = levelOf(ch);
        std::vector<VV> view[2];   // per layer: the level's vertices in view space
        for (const StageGroundChunk &ch : ground.chunks)
        {
            // cull: the 8 corners against the near plane and the screen's four sides
            float cv[8][3];
            for (int i = 0; i < 8; ++i)
            {
                const float p[3] = {(i & 1) ? ch.hi[0] : ch.lo[0], (i & 2) ? ch.hi[1] : ch.lo[1], (i & 4) ? ch.hi[2] : ch.lo[2]};
                toView(p, cv[i]);
            }
            auto allOut = [&](auto test) { for (auto &c : cv) if (!test(c)) return false; return true; };
            // beyond the layer's far plane (GS Z = za + zb / z reaches 0): the game's depth reset hides it anyway
            const float farZ = cam.za < 0.0f && cam.zb > 0.0f ? -cam.zb / cam.za : 1e30f;
            if (allOut([&](const float *c) { return c[2] < opt.nearZ; }) || allOut([&](const float *c) { return c[2] > farZ; }) ||
                allOut([&](const float *c) { return cam.fx * c[0] + (kx - sx0) * c[2] < 0.0f; }) ||
                allOut([&](const float *c) { return cam.fx * c[0] + (kx - sx1) * c[2] > 0.0f; }) ||
                allOut([&](const float *c) { return cam.fy * c[1] + (ky - sy0) * c[2] < 0.0f; }) ||
                allOut([&](const float *c) { return cam.fy * c[1] + (ky - sy1) * c[2] > 0.0f; }))
            {
                ++stats.culled;
                continue;
            }
            const int level = levels[{ch.ix, ch.iz}];
            bool skirtOn[4];
            int coarser[4];   // the neighbour's step where it is coarser, else 0
            {
                const int nx[4] = {0, 0, -1, 1}, nz[4] = {-1, 1, 0, 0};
                for (int e = 0; e < 4; ++e)
                {
                    const auto it = levels.find({ch.ix + nx[e], ch.iz + nz[e]});
                    skirtOn[e] = it != levels.end() && it->second != level;   // the stage's border: none
                    coarser[e] = it != levels.end() && it->second > level ? 1 << it->second : 0;
                }
            }
            // a point on an edge next to a coarser chunk, between that chunk's points: onto its edge line
            const bool grid = ground.spacing > 0.0f && ground.heights.size() == size_t(ground.gridW) * ground.gridD;
            const int ci0 = grid ? int(std::lround(ch.lo[0] / ground.spacing)) : 0, ci1 = grid ? int(std::lround(ch.hi[0] / ground.spacing)) : 0;
            const int cj0 = grid ? int(std::lround(ch.lo[2] / ground.spacing)) : 0, cj1 = grid ? int(std::lround(ch.hi[2] / ground.spacing)) : 0;
            auto gh = [&](int i, int j) { return ground.heights[size_t(j) * ground.gridW + size_t(i)]; };
            auto stitched = [&](const float p[3], float out[3]) {
                out[0] = p[0]; out[1] = p[1]; out[2] = p[2];
                if (!grid) return;
                const int i = int(std::lround(p[0] / ground.spacing)), j = int(std::lround(p[2] / ground.spacing));
                for (int e = 0; e < 4; ++e)
                {
                    if (!coarser[e]) continue;
                    const bool alongX = e < 2;   // edges at z0/z1 run along x
                    if (alongX ? j != (e == 0 ? cj0 : cj1) : i != (e == 2 ? ci0 : ci1)) continue;
                    const int k = alongX ? i : j, from = alongX ? ci0 : cj0, end = alongX ? ci1 : cj1;
                    const int off = (k - from) % coarser[e];
                    if (!off) continue;
                    const int a = k - off, b = std::min(a + coarser[e], end);
                    const float ha = alongX ? gh(a, j) : gh(i, a), hb = alongX ? gh(b, j) : gh(i, b);
                    const float line = ha + (hb - ha) * float(k - a) / float(b - a);
                    out[1] = p[1] + (line - gh(i, j));   // keeps a skirt point's depth below it
                    return;
                }
            };
            ++stats.chunks;
            ++stats.levels[level];
            const StageGroundLevel &L = ch.levels[size_t(level)];
            for (int layer = 0; layer < 2; ++layer)
            {
                view[layer].resize(L.vertexCount);
                for (uint32_t i = 0; i < L.vertexCount; ++i)
                {
                    const StageGroundVertex &s = ground.vertices[L.firstVertex + i];
                    VV &v = view[layer][i];
                    float sp[3];
                    stitched(s.pos, sp);
                    toView(sp, v.p);
                    for (int r = 0; r < 3; ++r)
                        v.n[r] = (M[r][0] * s.normal[0] + M[r][1] * s.normal[1] + M[r][2] * s.normal[2]) / scale;
                    v.uv[0] = s.uv[layer][0];
                    v.uv[1] = s.uv[layer][1];
                    for (int c = 0; c < 3; ++c) v.rgba[c] = float(s.rgba[c]);
                    v.rgba[3] = layer == 0 ? 128.0f : float(s.rgba[3]);
                }
            }
            for (const StageGroundGroup &g : L.groups)
                if (g.edge < 0 || skirtOn[g.edge])
                for (int pass = 0; pass < g.layers; ++pass)
                {
                    for (uint32_t k = g.firstIndex; k + 2 < g.firstIndex + g.indexCount; k += 3)
                    {
                        const VV *tri[3];
                        int behind = 0;
                        for (int j = 0; j < 3; ++j)
                        {
                            tri[j] = &view[pass][ground.indices[k + uint32_t(j)] - L.firstVertex];
                            behind += tri[j]->p[2] < opt.nearZ;
                        }
                        if (behind == 3)
                            continue;
                        Acc *acc = &accFor(pass, g.regs[pass]);   // a new one when this one is full
                        {   // a skirt: a near-vertical triangle (stage space)
                            const StageGroundVertex *sv[3];
                            for (int j = 0; j < 3; ++j) sv[j] = &ground.vertices[ground.indices[k + uint32_t(j)]];
                            const float e1[3] = {sv[1]->pos[0] - sv[0]->pos[0], sv[1]->pos[1] - sv[0]->pos[1], sv[1]->pos[2] - sv[0]->pos[2]};
                            const float e2[3] = {sv[2]->pos[0] - sv[0]->pos[0], sv[2]->pos[1] - sv[0]->pos[1], sv[2]->pos[2] - sv[0]->pos[2]};
                            const float nx = e1[1] * e2[2] - e1[2] * e2[1], ny = e1[2] * e2[0] - e1[0] * e2[2], nz = e1[0] * e2[1] - e1[1] * e2[0];
                            areaKind = std::fabs(ny) < 0.3f * std::sqrt(nx * nx + ny * ny + nz * nz) ? 2 : pass;
                        }
                        if (!behind)
                        {
                            const VV t[3] = {*tri[0], *tri[1], *tri[2]};
                            emit(*acc, t);
                            continue;
                        }
                        // cut at the near plane: the polygon's part in front, as a fan
                        ++stats.clipped;
                        VV poly[4];
                        int n = 0;
                        for (int j = 0; j < 3; ++j)
                        {
                            const VV &a = *tri[j], &b = *tri[(j + 1) % 3];
                            const bool ain = a.p[2] >= opt.nearZ, bin = b.p[2] >= opt.nearZ;
                            if (ain) poly[n++] = a;
                            if (ain != bin) poly[n++] = lerp(a, b, (opt.nearZ - a.p[2]) / (b.p[2] - a.p[2]));
                        }
                        for (int j = 1; j + 1 < n; ++j)
                        {
                            const VV t[3] = {poly[0], poly[j], poly[j + 1]};
                            emit(*acc, t);
                        }
                    }
                }
        }
        // the first layer everywhere before the second (the second blends over the first, as the game's passes)
        for (int pass = 0; pass < 2; ++pass)
            for (auto &[key, list] : byKey)
                if (key.first == pass)
                    for (size_t i : list)
                    {
                        Acc &a = accs[i];
                        if (a.draw.triangles.empty())
                            continue;
                        a.draw.mesh = std::make_shared<const Batch>(std::move(a.batch));
                        out.push_back(std::move(a.draw));
                    }
        stats.draws = uint32_t(out.size());
        return true;
    }
} // namespace ps2x::native
