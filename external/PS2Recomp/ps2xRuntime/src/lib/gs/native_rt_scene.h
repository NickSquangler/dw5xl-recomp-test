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
}
