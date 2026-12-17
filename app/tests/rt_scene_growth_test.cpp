// Issue 127: the ray-traced scene's vertex arrays grow by doubling. A reserve to an exact size before each draw's
// append (issue 116's form) moved the whole array on every draw once a frame outgrew the capacity kept from earlier
// frames: the cost grew with the square of the scene. Shown here: 10,000 appends of 3-300 vertices (4 floats each)
// move the array at most 40 times, and the contents equal a plain append; a second, bigger frame after clear() again.
// Issue 128 step 1: appendTraced gives the arrays the per-vertex inserts gave (issue 116/127's loop, kept here as the
// reference), bit for bit, for untextured, FST and STQ draws (Q 0 included); "bench" times both per vertex.
#include "gs/native_rt_scene.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace
{
struct TestVertex { float pos[4]; uint8_t color[4]; float stqf[4]; float normal[4]; float view[4]; };   // the renderer's layout

// The copy before issue 128 (gs_native_renderer.cpp, issue 127's form)
void referenceAppend(std::vector<float> &vs, std::vector<float> &ts, const TestVertex *dv, size_t n, float state, bool fst, float tw, float th)
{
    native_rt::growFor(vs, n * 4u);
    native_rt::growFor(ts, n * 2u);
    for (size_t i = 0; i < n; ++i)
    {
        const TestVertex &v = dv[i];
        vs.insert(vs.end(), {v.view[0], v.view[1], v.view[2], state});
        float u = 0.0f, w = 0.0f;
        if (state != 0.0f)
        {
            if (fst) { u = v.stqf[0] / 16.0f; w = v.stqf[1] / 16.0f; }
            else if (v.stqf[2] != 0.0f) { u = v.stqf[0] / v.stqf[2] * tw; w = v.stqf[1] / v.stqf[2] * th; }
        }
        ts.insert(ts.end(), {u, w});
    }
}

bool sameBits(const std::vector<float> &a, const std::vector<float> &b)
{
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}
} // namespace

int main(int argc, char **argv)
{
    unsigned checks = 0, failures = 0;
    auto check = [&](bool good, const char *text) { ++checks; if (!good) { ++failures; std::fprintf(stderr, "FAIL %s\n", text); } };
    std::vector<float> scene, plain;
    unsigned moves = 0;
    uint32_t seed = 12345u;
    for (int frame = 0; frame < 2; ++frame)
    {
        scene.clear();
        plain.clear();
        moves = 0;
        const int batches = frame == 0 ? 10000 : 20000;   // the second frame is bigger than any before it
        for (int b = 0; b < batches; ++b)
        {
            seed = seed * 1664525u + 1013904223u;
            const size_t vertices = 3u * (1u + (seed >> 8) % 100u);
            const float *before = scene.data();
            const size_t capacity = scene.capacity();
            native_rt::growFor(scene, vertices * 4u);
            if (scene.capacity() != capacity && before != nullptr) ++moves;
            for (size_t v = 0; v < vertices; ++v)
            {
                const float x = float(b) + float(v) * 0.001f;
                scene.insert(scene.end(), {x, x + 1.0f, x + 2.0f, float(b & 7)});
                plain.insert(plain.end(), {x, x + 1.0f, x + 2.0f, float(b & 7)});
            }
        }
        std::fprintf(stderr, "frame %d: %d batches, %zu floats, %u moves\n", frame, batches, scene.size(), moves);
        check(moves <= 40u, frame == 0 ? "first frame: the array moves at most 40 times" : "a bigger frame: at most 40 moves");
        check(scene == plain, "contents equal a plain append");
    }
    // issue 128 step 1: appendTraced against the reference, draw by draw, with arrays carried over draws
    {
        std::vector<TestVertex> pool(300);
        std::vector<float> rv, rt, nv, nt;
        unsigned draws = 0;
        for (int d = 0; d < 20000; ++d)
        {
            seed = seed * 1664525u + 1013904223u;
            const size_t n = 3u * (1u + (seed >> 8) % 100u);
            for (size_t i = 0; i < n; ++i)
            {
                seed = seed * 1664525u + 1013904223u;
                TestVertex &v = pool[i];
                for (int k = 0; k < 4; ++k) v.view[k] = float(int32_t(seed >> (k * 3)) % 100000) * 0.37f;
                v.stqf[0] = float(seed % 4096u) * 1.25f;
                v.stqf[1] = float((seed >> 12) % 4096u) * 0.75f;
                v.stqf[2] = (seed >> 24) % 9u == 0u ? 0.0f : 0.25f + float((seed >> 20) % 1000u) / 300.0f;
            }
            const unsigned kind = (seed >> 28) % 3u;   // untextured, FST, STQ
            const float state = kind == 0u ? 0.0f : float(1u + (seed >> 5) % 50u);
            const float tw = float(1u << (seed % 11u)), th = float(1u << ((seed >> 4) % 11u));
            referenceAppend(rv, rt, pool.data(), n, state, kind == 1u, tw, th);
            native_rt::appendTraced(nv, nt, pool.data(), n, state, kind == 1u, tw, th);
            ++draws;
            if (d % 5000 == 4999) { rv.clear(); rt.clear(); nv.clear(); nt.clear(); }   // a frame ends
            if (!sameBits(rv, nv) || !sameBits(rt, nt)) { check(false, "appendTraced equals the per-vertex inserts"); break; }
        }
        check(sameBits(rv, nv) && sameBits(rt, nt), "appendTraced equals the per-vertex inserts (bit for bit)");
        std::fprintf(stderr, "appendTraced: %u draws compared\n", draws);
        if (argc > 1)   // bench: one frame of 40,000 triangles in draws of 30 vertices, both ways
        {
            const auto time = [&](bool fast) {
                std::vector<float> a, b;
                const auto start = std::chrono::steady_clock::now();
                for (int rep = 0; rep < 50; ++rep)
                {
                    a.clear(); b.clear();
                    for (int d = 0; d < 4000; ++d)
                        fast ? native_rt::appendTraced(a, b, pool.data(), 30, float(d & 7), (d & 1) != 0, 256.0f, 256.0f)
                             : referenceAppend(a, b, pool.data(), 30, float(d & 7), (d & 1) != 0, 256.0f, 256.0f);
                }
                return double(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count()) / (50.0 * 4000 * 30);
            };
            const double before = time(false), after = time(true);
            std::printf("bench: per vertex %.2f ns before, %.2f ns after\n", before, after);
        }
    }
    std::printf("%s rt_scene_growth: %u/%u checks\n", failures ? "FAIL" : "PASS", checks - failures, checks);
    return failures ? 1 : 0;
}
