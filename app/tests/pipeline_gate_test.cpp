// Issue 132: the pipeline gate (gs_pipeline_gate.h): a key whose pipelines must be compiled is not ready until the
// gate's threads built them, the asking thread never waits for a build, a pipeline two keys need is built once, and
// the keys file reads back what was appended.
#include "gs/gs_pipeline_gate.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <thread>

using ps2x::gs::PipelineGate;

static int g_failures = 0;
#define CHECK(c)                                                                 \
    do                                                                           \
    {                                                                            \
        if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_failures; } \
    } while (0)

int main()
{
    using namespace std::chrono;
    {
        PipelineGate gate(2);
        // nothing to build: ready at once
        gate.begin(1, {});
        CHECK(gate.ready(1));
        CHECK(gate.known(1));
        CHECK(!gate.known(2));

        // a slow build (a stand-in for a 3 s driver compile): begin returns at once, ready only after it
        std::atomic<bool> release{false};
        std::atomic<int> runsA{0}, runsB{0};
        const auto t0 = steady_clock::now();
        std::vector<PipelineGate::Build> b2;
        b2.push_back({0xA, [&] { ++runsA; while (!release) std::this_thread::sleep_for(milliseconds(1)); }});
        b2.push_back({0xB, [&] { ++runsB; }});
        gate.begin(2, std::move(b2));
        CHECK(duration_cast<milliseconds>(steady_clock::now() - t0).count() < 100);
        CHECK(gate.known(2));
        std::this_thread::sleep_for(milliseconds(50));
        CHECK(!gate.ready(2));
        // a second key needing the same slow pipeline: queued once, waits for it too
        std::vector<PipelineGate::Build> b3;
        b3.push_back({0xA, [&] { ++runsA; }});
        gate.begin(3, std::move(b3));
        CHECK(!gate.ready(3));
        // asking again is no new build
        gate.begin(2, {});
        release = true;
        bool justNow = false;
        for (int i = 0; i < 2000 && !gate.ready(2, &justNow); ++i) std::this_thread::sleep_for(milliseconds(1));
        CHECK(gate.ready(2));
        CHECK(justNow);
        for (int i = 0; i < 2000 && !gate.ready(3); ++i) std::this_thread::sleep_for(milliseconds(1));
        CHECK(gate.ready(3));
        CHECK(runsA == 1 && runsB == 1);
        justNow = false;
        CHECK(gate.ready(2, &justNow) && !justNow);
        // a key needing only a pipeline built before: ready at once
        std::vector<PipelineGate::Build> b4;
        b4.push_back({0xB, [&] { ++runsB; }});
        gate.begin(4, std::move(b4));
        CHECK(gate.ready(4) && runsB == 1);
        const PipelineGate::Stats st = gate.stats();
        CHECK(st.keys == 4 && st.readyAtOnce == 2 && st.queued == 2 && st.built == 2 && st.waiting == 0);
    }
    {
        // the gate is destroyed with builds still queued: queued ones are dropped, running ones finish
        std::atomic<int> runs{0};
        {
            PipelineGate gate(1);
            for (uint64_t k = 1; k <= 50; ++k)
            {
                std::vector<PipelineGate::Build> b;
                b.push_back({k, [&] { std::this_thread::sleep_for(milliseconds(2)); ++runs; }});
                gate.begin(k, std::move(b));
            }
        }
        CHECK(runs < 50);
    }
    {
        const std::string path = (std::filesystem::temp_directory_path() / "dw5xl_pipeline_gate_test_keys.txt").string();
        std::remove(path.c_str());
        CHECK(PipelineGate::readKeys(path).empty());
        PipelineGate::appendKey(path, 0x8400000000ABCDEFull);
        PipelineGate::appendKey(path, 0x8400000000000001ull);
        const std::vector<uint64_t> keys = PipelineGate::readKeys(path);
        CHECK(keys.size() == 2 && keys[0] == 0x8400000000ABCDEFull && keys[1] == 0x8400000000000001ull);
        PipelineGate::appendKey("", 1);   // no file: nothing
        std::remove(path.c_str());
    }
    if (g_failures)
    {
        std::printf("pipeline_gate: FAIL (%d)\n", g_failures);
        return 1;
    }
    std::printf("pipeline_gate: PASS\n");
    return 0;
}
