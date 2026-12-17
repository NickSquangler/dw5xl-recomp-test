#pragma once
// Issue 127: room for the frame's ray-traced scene (gs_native_renderer.cpp copies every decoded draw's vertices into
// float vectors kept between frames). growFor makes room for `extra` more floats, at least doubling the capacity when
// it grows: a reserve to the exact size (issue 116's form) moved the whole array on every draw once a frame was bigger
// than any before it, a cost growing with the square of the scene (test rt_scene_growth).
#include <algorithm>
#include <cstddef>
#include <vector>

namespace native_rt {
inline void growFor(std::vector<float> &v, size_t extra)
{
    const size_t need = v.size() + extra;
    if (need > v.capacity()) v.reserve(std::max(need, v.capacity() * 2u));
}

// Issue 128 step 1: a draw's vertices appended to the frame's traced arrays (view x, y, z, state; texel u, v), each
// array grown once per draw and written in place, the draw's choices made once (before: two vector inserts per
// vertex and the choices per vertex). Same values as before (test rt_scene_growth: bit for bit).
// state 0: untextured (texels 0); fst: U, V in 1/16 texels; else S/Q, T/Q times the texture's size (0 where Q is 0).
template <class V>
void appendTraced(std::vector<float> &vs, std::vector<float> &ts, const V *v, size_t n, float state, bool fst, float tw, float th)
{
    const size_t v0 = vs.size(), t0 = ts.size();
    growFor(vs, n * 4u);
    growFor(ts, n * 2u);
    vs.resize(v0 + n * 4u);
    ts.resize(t0 + n * 2u);
    float *pv = vs.data() + v0, *pt = ts.data() + t0;
    for (size_t i = 0; i < n; ++i, pv += 4)
    {
        pv[0] = v[i].view[0]; pv[1] = v[i].view[1]; pv[2] = v[i].view[2]; pv[3] = state;
    }
    if (state == 0.0f) return;   // resize left the texels 0
    if (fst)
        for (size_t i = 0; i < n; ++i, pt += 2) { pt[0] = v[i].stqf[0] / 16.0f; pt[1] = v[i].stqf[1] / 16.0f; }
    else
        for (size_t i = 0; i < n; ++i, pt += 2)
            if (v[i].stqf[2] != 0.0f) { pt[0] = v[i].stqf[0] / v[i].stqf[2] * tw; pt[1] = v[i].stqf[1] / v[i].stqf[2] * th; }
}
}
