// SPDX-License-Identifier: GPL-3.0-only
// DW5XL fork, issue 109 step 6: the shadow cascades built with triangle numbers (index lists) and on the helper thread
// must give exactly what the copying build of issue 106 gave: the same maps (rows, texel, depth range), the same caster
// triangles per map in the same order, the same counts of casters left out. The issue 106 build is kept below as the
// reference, word for word (only its result keeps the copied vertices).
#include "gs/gs_native_shadows.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int g_failures = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++g_failures; } } while (0)

namespace reference
{
using ps2x::gs::shadows::Cascade;
using ps2x::gs::shadows::Input;
using ps2x::gs::shadows::kBlend;
using ps2x::gs::shadows::kMaxCascades;
using ps2x::gs::shadows::Level;
using ps2x::gs::shadows::View;
struct Result
{
    int count = 0;
    uint32_t size = 0;
    Cascade cascade[kMaxCascades];
    std::vector<float> vertices;
    uint64_t casters = 0, leftOut = 0, beyond = 0;
    bool snapped = false;
};
Level unusedLevel(int quality)
{
    Level l;
    switch (quality)
    {
    case 2:   // MEDIUM: 3 cascades up to the fog's start
        l.cascades = 3; l.size = 2048;
        l.end[0] = 1000.0f; l.end[1] = 2650.0f; l.end[2] = 7000.0f;
        break;
    case 3:   // HIGH: 4 cascades up to the near layer's far plane (Granite's doubling from 1000)
    case 4:   // ULTRA: the same with 4096 texels per side
        l.cascades = 4; l.size = quality == 4 ? 4096u : 2048u;
        l.end[0] = 1000.0f; l.end[1] = 2000.0f; l.end[2] = 4000.0f; l.end[3] = 9000.0f;
        break;
    default:
        break;
    }
    return l;
}

namespace
{
struct V3 { double x, y, z; };
V3 sub(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
V3 scale(V3 a, double k) { return {a.x * k, a.y * k, a.z * k}; }
V3 normalized(V3 a) { const double l = std::sqrt(dot(a, a)); return l > 0 ? scale(a, 1.0 / l) : a; }

// The smallest sphere (centre on the line through the slice's middle) around the 8 corners of the view between
// depths zn and zf (Granite: Frustum::get_bounding_sphere). Corners: pixel directions times depth.
void sliceSphere(const View &v, double zn, double zf, V3 &centre, double &radius)
{
    const double dx[2] = {(v.x0 + v.ofx - v.cx) / v.fx, (v.x1 + v.ofx - v.cx) / v.fx};
    const double dy[2] = {(v.y0 + v.ofy - v.cy) / v.fy, (v.y1 + v.ofy - v.cy) / v.fy};
    const double mx = (dx[0] + dx[1]) * 0.5, my = (dy[0] + dy[1]) * 0.5;
    const auto farthest = [&](double zc) {
        const V3 c{mx * zc, my * zc, zc};
        double r = 0;
        for (double z : {zn, zf})
            for (double x : dx)
                for (double y : dy)
                {
                    const V3 d = sub(V3{x * z, y * z, z}, c);
                    r = std::max(r, dot(d, d));
                }
        return std::sqrt(r);
    };
    // the farthest corner's distance is convex along the line: a ternary search finds its smallest value
    double lo = zn, hi = zf;
    for (int i = 0; i < 80; ++i)
    {
        const double a = lo + (hi - lo) / 3.0, b = hi - (hi - lo) / 3.0;
        if (farthest(a) <= farthest(b)) hi = b;
        else lo = a;
    }
    const double zc = (lo + hi) * 0.5;
    centre = {mx * zc, my * zc, zc};
    radius = farthest(zc);
}
} // namespace

bool build(const Input &in, const Level &level, Result &out)
{
    out.count = 0;
    out.size = level.size;
    out.vertices.clear();
    out.casters = in.floats / 12u;
    out.leftOut = out.beyond = 0;
    out.snapped = false;
    const View &v = in.view;
    if (level.cascades <= 0 || level.size == 0 || !in.casters || in.floats < 12u) return false;
    if (!(std::fabs(v.fx) > 1e-6f) || !(std::fabs(v.fy) > 1e-6f) || !(v.x1 > v.x0) || !(v.y1 > v.y0)) return false;
    const V3 L{in.light[0], in.light[1], in.light[2]};
    if (!(dot(L, L) > 1e-12)) return false;
    const V3 d = normalized(scale(L, -1.0));   // the way the light travels

    // The light's axes. In a world-fixed space (the anchor), they are fixed in the world: built there from the light
    // and a fixed helper axis (Granite: look_at with up = Y), then turned into view space. The anchor's origin, seen
    // from the view (its translation), is where the light space's x and y are 0.
    V3 u, w, origin{0, 0, 0};
    if (in.anchorToView)
    {
        const auto &M = in.anchorToView;
        const double n = std::sqrt(double(M[0][0]) * M[0][0] + double(M[0][1]) * M[0][1] + double(M[0][2]) * M[0][2]);
        if (!(n > 1e-9)) return false;
        // R (view <- anchor, unit rows): anchor vector a -> view R a; view vector -> anchor R^T
        const auto toView = [&](V3 a) {
            return V3{(M[0][0] * a.x + M[0][1] * a.y + M[0][2] * a.z) / n, (M[1][0] * a.x + M[1][1] * a.y + M[1][2] * a.z) / n,
                      (M[2][0] * a.x + M[2][1] * a.y + M[2][2] * a.z) / n};
        };
        const V3 da{(M[0][0] * d.x + M[1][0] * d.y + M[2][0] * d.z) / n, (M[0][1] * d.x + M[1][1] * d.y + M[2][1] * d.z) / n,
                    (M[0][2] * d.x + M[1][2] * d.y + M[2][2] * d.z) / n};
        const V3 helper = std::fabs(da.y) < 0.9 ? V3{0, 1, 0} : V3{1, 0, 0};
        const V3 ua = normalized(cross(helper, da));
        const V3 va = cross(da, ua);
        u = normalized(toView(ua));
        w = normalized(toView(va));
        origin = {M[0][3], M[1][3], M[2][3]};
        out.snapped = true;
    }
    else
    {
        const V3 helper = std::fabs(d.y) < 0.9 ? V3{0, 1, 0} : V3{1, 0, 0};
        u = normalized(cross(helper, d));
        w = cross(d, u);
    }

    // every caster vertex in light space (x, y relative to the anchor's origin; z along the light)
    const size_t vertexCount = in.floats / 4u, triCount = vertexCount / 3u;
    std::vector<float> lx(vertexCount), ly(vertexCount), lz(vertexCount);
    for (size_t i = 0; i < triCount * 3u; ++i)
    {
        const float *p = in.casters + 4u * i;
        const V3 q = sub(V3{p[0], p[1], p[2]}, origin);
        lx[i] = float(dot(u, q));
        ly[i] = float(dot(w, q));
        lz[i] = float(dot(d, V3{p[0], p[1], p[2]}));
    }
    std::vector<uint8_t> drawn(triCount, 0);

    const int count = std::min(level.cascades, kMaxCascades);
    double sliceStart = 0;   // the view depth where cascade i's part of the view begins (the blend of the one before)
    for (int i = 0; i < count; ++i)
    {
        Cascade &c = out.cascade[i];
        c.start = i == 0 ? 0.0f : level.end[i - 1];
        c.end = level.end[i];
        const double zn = i == 0 ? 1.0 : sliceStart, zf = level.end[i];
        sliceStart = c.start + (1.0 - kBlend) * (c.end - c.start);
        V3 centre;
        double radius;
        sliceSphere(v, zn, zf, centre, radius);
        // whole units (radius) and whole texels (centre): the map's texels stay where they are in the world
        radius = std::ceil(radius * 1.01);
        const double texel = 2.0 * radius / double(level.size);
        const V3 q = sub(centre, origin);
        const double cu = std::round(dot(u, q) / texel) * texel, cv = std::round(dot(w, q) / texel) * texel;
        const double cz = dot(d, centre);
        const double zmax = cz + radius;
        double zmin = cz - radius;
        c.first = uint32_t(out.vertices.size() / 12u);
        for (size_t t = 0; t < triCount; ++t)
        {
            const size_t k = 3u * t;
            const float x0 = std::min({lx[k], lx[k + 1], lx[k + 2]}), x1 = std::max({lx[k], lx[k + 1], lx[k + 2]});
            const float y0 = std::min({ly[k], ly[k + 1], ly[k + 2]}), y1 = std::max({ly[k], ly[k + 1], ly[k + 2]});
            const float z0 = std::min({lz[k], lz[k + 1], lz[k + 2]});
            if (x1 < cu - radius || x0 > cu + radius || y1 < cv - radius || y0 > cv + radius || z0 > zmax) continue;
            zmin = std::min(zmin, double(z0));
            out.vertices.insert(out.vertices.end(), in.casters + 4u * k, in.casters + 4u * k + 12u);
            drawn[t] = 1;
        }
        c.triangles = uint32_t(out.vertices.size() / 12u) - c.first;
        const double range = std::max(zmax - zmin, 1e-3) * 1.001, z0 = zmin - (zmax - zmin) * 0.0005;
        const double rows[12] = {u.x / radius, u.y / radius, u.z / radius, -(dot(u, origin) + cu) / radius,
                                 w.x / radius, w.y / radius, w.z / radius, -(dot(w, origin) + cv) / radius,
                                 d.x / range, d.y / range, d.z / range, -z0 / range};
        for (int r = 0; r < 12; ++r) c.rows[r] = float(rows[r]);
        c.texel = float(texel);
        c.range = float(range);
    }
    out.count = count;

    // casters no map took: in the view up to the last cascade's end (none expected), or beyond it
    const double last = level.end[count - 1];
    const double ex0 = (v.x0 + v.ofx - v.cx) / v.fx, ex1 = (v.x1 + v.ofx - v.cx) / v.fx;
    const double ey0 = (v.y0 + v.ofy - v.cy) / v.fy, ey1 = (v.y1 + v.ofy - v.cy) / v.fy;
    for (size_t t = 0; t < triCount; ++t)
    {
        if (drawn[t]) continue;
        const float *p = in.casters + 12u * t;
        const double z = (p[2] + p[6] + p[10]) / 3.0;
        if (z > last) { ++out.beyond; continue; }
        if (!(z > 0)) continue;
        const double x = (p[0] + p[4] + p[8]) / 3.0 / z, y = (p[1] + p[5] + p[9]) / 3.0 / z;
        if (x >= std::min(ex0, ex1) && x <= std::max(ex0, ex1) && y >= std::min(ey0, ey1) && y <= std::max(ey0, ey1))
            ++out.leftOut;
    }
    return out.vertices.size() >= 12u;
}
} // namespace reference

namespace sh = ps2x::gs::shadows;

namespace
{
// a crowd and buildings in front of the battle camera: triangles in view space from depth 50 to 12000 (some beyond the
// last cascade, some outside the view), 4 floats per vertex
std::vector<float> scene(unsigned seed, size_t triangles)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> depth(50.0f, 12000.0f), spread(-0.9f, 0.9f), size(5.0f, 120.0f), jitter(-1.0f, 1.0f);
    std::vector<float> v;
    v.reserve(triangles * 12u);
    for (size_t t = 0; t < triangles; ++t)
    {
        const float z = depth(rng), x = spread(rng) * z, y = spread(rng) * z * 0.6f, s = size(rng);
        for (int k = 0; k < 3; ++k)
        {
            v.push_back(x + s * jitter(rng));
            v.push_back(y + s * jitter(rng));
            v.push_back(std::max(1.0f, z + s * jitter(rng)));
            v.push_back(1.0f);
        }
    }
    return v;
}

sh::Input input(const std::vector<float> &casters, const float (*anchor)[4])
{
    sh::Input in;
    in.casters = casters.data();
    in.floats = casters.size();
    in.light[0] = 0.35f; in.light[1] = -0.8f; in.light[2] = -0.45f;   // rec4-like: from above, behind
    in.view.fx = 413.2f; in.view.fy = 413.2f * 0.5f; in.view.cx = 2048.0f; in.view.cy = 2048.0f;
    in.view.ofx = 1792.0f; in.view.ofy = 1936.0f;
    in.view.x0 = 0; in.view.y0 = 0; in.view.x1 = 512; in.view.y1 = 224;
    in.anchorToView = anchor;
    return in;
}

// the new result's triangles, as the copies the reference made
bool same(const reference::Result &a, const sh::Result &b, const std::vector<float> &casters, const char *what)
{
    bool ok = a.count == b.count && a.size == b.size && a.leftOut == b.leftOut && a.beyond == b.beyond &&
              a.casters == b.casters && a.snapped == b.snapped && a.vertices.size() / 4u == b.indices.size();
    for (int i = 0; ok && i < a.count; ++i)
    {
        const sh::Cascade &x = a.cascade[i], &y = b.cascade[i];
        ok = std::memcmp(x.rows, y.rows, sizeof(x.rows)) == 0 && x.start == y.start && x.end == y.end &&
             x.texel == y.texel && x.range == y.range && x.first == y.first && x.triangles == y.triangles;
    }
    for (size_t k = 0; ok && k < b.indices.size(); ++k)
        ok = b.indices[k] * 4u + 4u <= casters.size() &&
             std::memcmp(&a.vertices[k * 4u], &casters[size_t(b.indices[k]) * 4u], 4 * sizeof(float)) == 0;
    std::printf("%s: %d maps, %zu caster triangles drawn, left out %llu, beyond %llu: %s\n", what, b.count,
                b.indices.size() / 3u, (unsigned long long)b.leftOut, (unsigned long long)b.beyond, ok ? "same" : "DIFFERENT");
    return ok;
}
} // namespace

int main()
{
    // a world-fixed space: turned 20 degrees about y and moved (the cascades snap their centres in it)
    const float c = std::cos(0.349f), s = std::sin(0.349f);
    const float anchor[3][4] = {{c, 0, s, 300.0f}, {0, 1, 0, -40.0f}, {-s, 0, c, 1500.0f}};
    for (int quality = 2; quality <= 4; ++quality)
        for (int anchored = 0; anchored < 2; ++anchored)
            for (unsigned seed = 1; seed <= 3; ++seed)
            {
                const std::vector<float> casters = scene(seed * 7u + unsigned(quality), 20000u);
                const sh::Input in = input(casters, anchored ? anchor : nullptr);
                const sh::Level level = sh::level(quality);
                reference::Result want;
                const bool wantOk = reference::build(in, level, want);
                char what[96];
                // inline
                sh::Result got;
                const bool gotOk = sh::build(in, level, got);
                std::snprintf(what, sizeof(what), "quality %d %s seed %u inline", quality, anchored ? "anchored" : "view", seed);
                CHECK(gotOk == wantOk);
                CHECK(same(want, got, casters, what));
                // on the helper thread: the casters handed over and given back unchanged
                static sh::Builder builder;
                std::vector<float> handed = casters;
                builder.start(std::move(handed), in, level);
                CHECK(builder.pending());
                sh::Result threaded;
                std::vector<float> back;
                const bool threadedOk = builder.finish(threaded, back);
                std::snprintf(what, sizeof(what), "quality %d %s seed %u helper", quality, anchored ? "anchored" : "view", seed);
                CHECK(!builder.pending());
                CHECK(threadedOk == wantOk);
                CHECK(back == casters);
                CHECK(same(want, threaded, casters, what));
            }
    // without the count of casters left out (PS2X_STATS off): the maps are the same, the counts are 0
    {
        const std::vector<float> casters = scene(99u, 5000u);
        sh::Input in = input(casters, nullptr);
        reference::Result want;
        reference::build(in, sh::level(2), want);
        in.countMissed = false;
        sh::Result got;
        sh::build(in, sh::level(2), got);
        want.leftOut = want.beyond = 0;
        CHECK(same(want, got, casters, "no counts"));
    }
    // nothing to build (no casters): finish() still gives the casters back
    {
        sh::Builder builder;
        std::vector<float> none;
        builder.start(std::vector<float>{}, input(none, nullptr), sh::level(2));
        sh::Result r;
        std::vector<float> back{1.0f};
        CHECK(!builder.finish(r, back));
        CHECK(back.empty());
        CHECK(r.count == 0);
    }
    std::printf(g_failures ? "FAIL\n" : "PASS\n");
    return g_failures ? 1 : 0;
}
