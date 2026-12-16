// SPDX-License-Identifier: GPL-3.0-only
// DW5XL fork, issue 106: shadow cascades, the CPU side (see gs_native_shadows.h).
#include "gs_native_shadows.h"

#include <algorithm>
#include <chrono>
#include <functional>
#include <future>
#include <thread>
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

void steepenLight(const float light[3], const float up[3], float minDegrees, float out[3])
{
    for (int k = 0; k < 3; ++k) out[k] = light[k];
    const float len = std::sqrt(light[0] * light[0] + light[1] * light[1] + light[2] * light[2]);
    if (!(minDegrees > 0.0f) || !(len > 1e-9f)) return;
    const float minSin = std::sin(std::min(minDegrees, 90.0f) * 3.14159265358979f / 180.0f);
    const float l[3] = {light[0] / len, light[1] / len, light[2] / len};
    const float height = l[0] * up[0] + l[1] * up[1] + l[2] * up[2];
    if (height >= minSin) return;
    float h[3] = {l[0] - height * up[0], l[1] - height * up[1], l[2] - height * up[2]};
    const float hl = std::sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2]);
    if (!(hl > 1e-6f))
    {
        for (int k = 0; k < 3; ++k) out[k] = up[k];
        return;
    }
    const float minCos = std::sqrt(std::max(0.0f, 1.0f - minSin * minSin));
    for (int k = 0; k < 3; ++k) out[k] = minCos * h[k] / hl + minSin * up[k];
}

bool canBuild(const Input &in, const Level &level)
{
    const View &v = in.view;
    if (level.cascades <= 0 || level.size == 0 || !in.casters || in.floats < 12u) return false;
    if (!(std::fabs(v.fx) > 1e-6f) || !(std::fabs(v.fy) > 1e-6f) || !(v.x1 > v.x0) || !(v.y1 > v.y0)) return false;
    const V3 L{in.light[0], in.light[1], in.light[2]};
    return dot(L, L) > 1e-12;
}

bool build(const Input &in, const Level &level, Result &out)
{
    out.count = 0;
    out.size = level.size;
    out.indices.clear();
    out.casters = in.floats / 12u;
    out.leftOut = out.beyond = 0;
    out.snapped = false;
    const View &v = in.view;
    if (!canBuild(in, level)) return false;
    const V3 L{in.light[0], in.light[1], in.light[2]};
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

    // every caster triangle's bounds in light space (x, y relative to the anchor's origin; z along the light), once
    // (issue 109 step 6: before, each cascade took the min/max of the three vertices again)
    const size_t vertexCount = in.floats / 4u, triCount = vertexCount / 3u;
    struct Box { float x0, x1, y0, y1, z0; };
    std::vector<Box> box(triCount);
    const auto boxes = [&](size_t from, size_t to) {
    for (size_t t = from; t < to; ++t)
    {
        float lx[3], ly[3], lz[3];
        for (int k = 0; k < 3; ++k)
        {
            const float *p = in.casters + 4u * (3u * t + size_t(k));
            const V3 q = sub(V3{p[0], p[1], p[2]}, origin);
            lx[k] = float(dot(u, q));
            ly[k] = float(dot(w, q));
            lz[k] = float(dot(d, V3{p[0], p[1], p[2]}));
        }
        box[t] = {std::min({lx[0], lx[1], lx[2]}), std::max({lx[0], lx[1], lx[2]}), std::min({ly[0], ly[1], ly[2]}),
                  std::max({ly[0], ly[1], ly[2]}), std::min({lz[0], lz[1], lz[2]})};
    }
    };
    {
        // in parts on several threads (each part writes the boxes of its own triangles)
        const size_t parts = triCount >= 16384u ? size_t(std::clamp(std::thread::hardware_concurrency(), 1u, 8u)) : 1u;
        std::vector<std::future<void>> running;
        const size_t step = (triCount + parts - 1u) / parts;
        for (size_t i = 1; i < parts; ++i)
            running.push_back(std::async(std::launch::async, boxes, std::min(triCount, i * step), std::min(triCount, (i + 1u) * step)));
        boxes(0, std::min(triCount, step));
        for (auto &f : running) f.get();
    }

    const int count = std::min(level.cascades, kMaxCascades);
    // the cascades' spheres first (each slice starts at the blend of the one before), then their casters, each cascade
    // on its own thread (issue 109 step 6), joined in cascade order: the same lists as one after the other
    struct Part
    {
        V3 centre{0, 0, 0};
        double radius = 0, texel = 0, cu = 0, cv = 0, cz = 0, zmin = 0, zmax = 0;
    };
    Part part[kMaxCascades];
    double sliceStart = 0;   // the view depth where cascade i's part of the view begins (the blend of the one before)
    for (int i = 0; i < count; ++i)
    {
        Cascade &c = out.cascade[i];
        Part &P = part[i];
        c.start = i == 0 ? 0.0f : level.end[i - 1];
        c.end = level.end[i];
        const double zn = i == 0 ? 1.0 : sliceStart, zf = level.end[i];
        sliceStart = c.start + (1.0 - kBlend) * (c.end - c.start);
        sliceSphere(v, zn, zf, P.centre, P.radius);
        // whole units (radius) and whole texels (centre): the map's texels stay where they are in the world
        P.radius = std::ceil(P.radius * 1.01);
        P.texel = 2.0 * P.radius / double(level.size);
        const V3 q = sub(P.centre, origin);
        P.cu = std::round(dot(u, q) / P.texel) * P.texel;
        P.cv = std::round(dot(w, q) / P.texel) * P.texel;
        P.cz = dot(d, P.centre);
        P.zmax = P.cz + P.radius;
        P.zmin = P.cz - P.radius;
    }
    // each cascade's casters in chunks of the triangles, every (cascade, chunk) on its own thread; a cascade's list is
    // its chunks joined in order (the same list as one walk), its depth range the smallest z0 over them
    const size_t chunks = 1;   // (more chunks per cascade measured slower: thread start-up outweighs the work)
    struct Chunk
    {
        std::vector<uint32_t> indices;
        double zmin = 0;
    };
    std::vector<Chunk> found(size_t(count) * chunks);
    std::vector<uint8_t> drawnBy(in.countMissed ? triCount * size_t(count) : 0u, 0);
    const size_t step = (triCount + chunks - 1u) / chunks;
    const auto casters = [&](int i, size_t j) {
        const Part &P = part[i];
        Chunk &out = found[size_t(i) * chunks + j];
        out.zmin = P.zmin;
        const size_t from = std::min(triCount, j * step), to = std::min(triCount, (j + 1u) * step);
        uint8_t *drawn = in.countMissed ? drawnBy.data() + size_t(i) * triCount : nullptr;
        for (size_t t = from; t < to; ++t)
        {
            const Box &bx = box[t];
            // (the same comparisons in double as before: x1 < cu - radius ...)
            if (double(bx.x1) < P.cu - P.radius || double(bx.x0) > P.cu + P.radius || double(bx.y1) < P.cv - P.radius ||
                double(bx.y0) > P.cv + P.radius || double(bx.z0) > P.zmax)
                continue;
            out.zmin = std::min(out.zmin, double(bx.z0));
            const uint32_t k = uint32_t(3u * t);
            out.indices.push_back(k);
            out.indices.push_back(k + 1u);
            out.indices.push_back(k + 2u);
            if (drawn) drawn[t] = 1;
        }
    };
    {
        std::vector<std::future<void>> running;
        for (int i = 0; i < count; ++i)
            for (size_t j = 0; j < chunks; ++j)
                if ((i || j) && triCount >= 16384u) running.push_back(std::async(std::launch::async, casters, i, j));
                else if (i || j) casters(i, j);
        casters(0, 0);
        for (auto &f : running) f.get();
    }
    for (int i = 0; i < count; ++i)
        for (size_t j = 0; j < chunks; ++j) part[i].zmin = std::min(part[i].zmin, found[size_t(i) * chunks + j].zmin);

    size_t total = 0;
    for (const Chunk &ch : found) total += ch.indices.size();
    out.indices.reserve(total);
    for (int i = 0; i < count; ++i)
    {
        Cascade &c = out.cascade[i];
        const Part &P = part[i];
        c.first = uint32_t(out.indices.size() / 3u);
        for (size_t j = 0; j < chunks; ++j)
        {
            const Chunk &ch = found[size_t(i) * chunks + j];
            out.indices.insert(out.indices.end(), ch.indices.begin(), ch.indices.end());
        }
        c.triangles = uint32_t(out.indices.size() / 3u) - c.first;
        const double zmax = P.zmax, zmin = P.zmin, radius = P.radius;
        const double range = std::max(zmax - zmin, 1e-3) * 1.001, z0 = zmin - (zmax - zmin) * 0.0005;
        const double rows[12] = {u.x / radius, u.y / radius, u.z / radius, -(dot(u, origin) + P.cu) / radius,
                                 w.x / radius, w.y / radius, w.z / radius, -(dot(w, origin) + P.cv) / radius,
                                 d.x / range, d.y / range, d.z / range, -z0 / range};
        for (int r = 0; r < 12; ++r) c.rows[r] = float(rows[r]);
        c.texel = float(P.texel);
        c.range = float(range);
    }
    std::vector<uint8_t> drawn(in.countMissed ? triCount : 0u, 0);
    for (int i = 0; i < count && in.countMissed; ++i)
        for (size_t t = 0; t < triCount; ++t) drawn[t] |= drawnBy[size_t(i) * triCount + t];
    out.count = count;

    // casters no map took: in the view up to the last cascade's end (none expected), or beyond it
    const double last = level.end[count - 1];
    const double ex0 = (v.x0 + v.ofx - v.cx) / v.fx, ex1 = (v.x1 + v.ofx - v.cx) / v.fx;
    const double ey0 = (v.y0 + v.ofy - v.cy) / v.fy, ey1 = (v.y1 + v.ofy - v.cy) / v.fy;
    for (size_t t = 0; t < triCount && in.countMissed; ++t)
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
    return out.indices.size() >= 3u;
}

Builder::~Builder()
{
    if (!m_thread.joinable()) return;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_quit = true;
    }
    m_cv.notify_all();
    m_thread.join();
}

void Builder::start(std::vector<float> &&casters, const Input &in, const Level &level)
{
    std::vector<float> unused;
    if (m_started) finish(m_result, unused);   // (one at a time: the caller finishes first)
    if (!m_thread.joinable()) m_thread = std::thread([this] { run(); });
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_casters = std::move(casters);
        m_in = in;
        m_in.casters = m_casters.data();
        m_in.floats = m_casters.size();
        if (in.anchorToView)
        {
            for (int r = 0; r < 3; ++r)
                for (int k = 0; k < 4; ++k) m_anchor[r][k] = in.anchorToView[r][k];
            m_in.anchorToView = m_anchor;
        }
        m_level = level;
        m_job = true;
        m_done = false;
    }
    m_started = true;
    m_cv.notify_all();
}

bool Builder::finish(Result &out, std::vector<float> &casters)
{
    if (!m_started) return false;
    std::unique_lock<std::mutex> lock(m_mutex);
    m_cv.wait(lock, [this] { return m_done; });
    m_started = false;
    if (&out != &m_result) std::swap(out, m_result);
    casters.swap(m_casters);
    m_casters.clear();
    return m_ok;
}

void Builder::run()
{
    std::unique_lock<std::mutex> lock(m_mutex);
    for (;;)
    {
        m_cv.wait(lock, [this] { return m_job || m_quit; });
        if (m_quit) return;
        m_job = false;
        lock.unlock();   // the inputs are the builder's own until done: start() waits for finish()
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = build(m_in, m_level, m_result);
        m_result.buildNs = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        lock.lock();
        m_ok = ok;
        m_done = true;
        m_cv.notify_all();
    }
}
} // namespace ps2x::gs::shadows
