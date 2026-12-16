// Issue 127: the ray-traced scene's vertex arrays grow by doubling. A reserve to an exact size before each draw's
// append (issue 116's form) moved the whole array on every draw once a frame outgrew the capacity kept from earlier
// frames: the cost grew with the square of the scene. Shown here: 10,000 appends of 3-300 vertices (4 floats each)
// move the array at most 40 times, and the contents equal a plain append; a second, bigger frame after clear() again.
#include "gs/native_rt_scene.h"
#include <cstdint>
#include <cstdio>
#include <vector>

int main()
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
    std::printf("%s rt_scene_growth: %u/%u checks\n", failures ? "FAIL" : "PASS", checks - failures, checks);
    return failures ? 1 : 0;
}
