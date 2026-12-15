// SPDX-License-Identifier: GPL-3.0-only
// DW5XL fork, issue 106: shadow cascades, the CPU side (see gs_native_shadows.h).
#include "gs_native_shadows.h"

#include <algorithm>
#include <cmath>

namespace ps2x::gs::shadows
{
Level level(int quality)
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
} // namespace ps2x::gs::shadows
