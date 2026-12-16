// Issue 109: per-thread CPU time for the [threads] line (runtime/thread_times.h).
#include "runtime/thread_times.h"
#include "ThreadNaming.h"
#include "runtime/wait_times.h"
#include <cstdlib>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace
{
int g_failures = 0;
#define CHECK(cond)                                                                      \
    do                                                                                   \
    {                                                                                    \
        if (!(cond))                                                                     \
        {                                                                                \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                  \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

using namespace ps2x::threadtimes;

const Busy *find(const std::vector<Busy> &list, const std::string &name)
{
    for (const Busy &b : list)
        if (b.name == name) return &b;
    return nullptr;
}

// The arithmetic on made-up snapshots: deltas, a new thread from zero, an ended thread left out, order, the line.
void arithmeticChecks()
{
    const std::vector<Thread> before = {{1, "GameThread", 1000000000ull}, {2, "", 5000000ull}, {3, "gone", 7ull}};
    const std::vector<Thread> after = {{1, "GameThread", 1900000000ull}, {2, "", 25000000ull}, {4, "gs-worker", 400000000ull}};
    const std::vector<Busy> list = busy(before, after, 1000000000ull);   // one second
    CHECK(list.size() == 3u);
    CHECK(list.size() == 3u && list[0].name == "GameThread" && std::fabs(list[0].msPerSecond - 900.0) < 1e-6);
    CHECK(list.size() == 3u && list[1].name == "gs-worker" && std::fabs(list[1].msPerSecond - 400.0) < 1e-6);
    CHECK(list.size() == 3u && list[2].name == "tid2" && std::fabs(list[2].msPerSecond - 20.0) < 1e-6);
    CHECK(find(list, "gone") == nullptr);
    const std::vector<Busy> half = busy(before, after, 500000000ull);    // half a second: twice the rate
    CHECK(!half.empty() && std::fabs(half[0].msPerSecond - 1800.0) < 1e-6);
    const std::string line = format(list, 2);
    std::printf("format: %s\n", line.c_str());
    CHECK(line == "GameThread=900 gs-worker=400 | other 1 threads=20 | process=1320 ms CPU per s");
    CHECK(busy(before, after, 0).empty());
}

// The operating system's numbers: a named thread that spins shows up busy, a named sleeping one idle.
void liveChecks()
{
    std::atomic<bool> stop{false};
    std::atomic<int> ready{0};
    std::thread spinner([&] {
        ThreadNaming::SetCurrentThreadName("tt-spin");
        ++ready;
        volatile uint64_t x = 0;
        while (!stop.load(std::memory_order_relaxed)) x = x + 1;
    });
    std::thread sleeper([&] {
        ThreadNaming::SetCurrentThreadName("tt-sleep");
        ++ready;
        while (!stop.load()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    });
    while (ready.load() < 2) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));   // names set before the first snapshot
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<Thread> a = snapshot();
    std::this_thread::sleep_for(std::chrono::milliseconds(600));
    const std::vector<Thread> b = snapshot();
    const auto wall = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    stop = true;
    spinner.join();
    sleeper.join();
    const std::vector<Busy> list = busy(a, b, wall);
    std::printf("live: %s\n", format(list, 4).c_str());
    CHECK(b.size() >= 3u);   // main, spinner, sleeper
    const Busy *spin = find(list, "tt-spin");
    const Busy *idle = find(list, "tt-sleep");
    CHECK(spin != nullptr && spin->msPerSecond > 300.0 && spin->msPerSecond < 1100.0);
    CHECK(idle != nullptr && idle->msPerSecond < 100.0);
    CHECK(report().empty());     // first call: nothing to compare with yet
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const std::string second = report();
    std::printf("report: %s\n", second.c_str());
    CHECK(second.find("main=") != std::string::npos);   // the calling thread is labelled main
}
// Wait timers: a scope adds its wall time to its site; the report gives ms per second of wall time.
void waitChecks()
{
    namespace wt = ps2x::waittimes;
    CHECK(std::string(wt::name(wt::EeIdle)) == "eeIdle");
    const uint64_t before = wt::total(wt::GsFence);
    {
        wt::Scope scope(wt::GsFence);
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
    const uint64_t waited = wt::total(wt::GsFence) - before;
    CHECK(waited >= 39000000ull && waited < 400000000ull);
    CHECK(wt::report().empty());   // first call
    wt::add(wt::MainField, 30000000ull);   // 30 ms in about 100 ms of wall time
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const std::string line = wt::report();
    std::printf("waits: %s\n", line.c_str());
    const size_t at = line.find("mainField=");
    CHECK(at != std::string::npos);
    if (at != std::string::npos)
    {
        const double perSecond = std::atof(line.c_str() + at + 10);
        CHECK(perSecond > 100.0 && perSecond < 310.0);   // 30 ms over >= 100 ms of wall time
    }
    CHECK(line.find("gsFence=0") != std::string::npos);   // nothing since the first report
}
// Phase timers are exclusive: a nested phase pauses the outer one, so the outer gets only its own time.
void phaseChecks()
{
    namespace wt = ps2x::waittimes;
    CHECK(std::string(wt::name(wt::NativeFlush)) == "nativeFlush");
    const uint64_t outer0 = wt::total(wt::GsPacket), inner0 = wt::total(wt::PgsUpload);
    // the sleeps' real lengths (Windows sleeps overshoot by up to a timer tick)
    const auto sleepMs = [](int ms) {
        const auto t0 = std::chrono::steady_clock::now();
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    double ownMs = 0, nestedMs = 0;
    {
        wt::PhaseScope outer(wt::GsPacket);
        ownMs += sleepMs(20);
        {
            wt::PhaseScope inner(wt::PgsUpload);
            nestedMs = sleepMs(60);
        }
        ownMs += sleepMs(20);
    }
    const double outerMs = double(wt::total(wt::GsPacket) - outer0) / 1e6;
    const double innerMs = double(wt::total(wt::PgsUpload) - inner0) / 1e6;
    std::printf("phases: outer %.1f ms (own sleeps %.1f), inner %.1f ms (its sleep %.1f)\n", outerMs, ownMs, innerMs, nestedMs);
    CHECK(std::fabs(innerMs - nestedMs) < 2.0);
    CHECK(std::fabs(outerMs - ownMs) < 2.0);   // its own sleeps, not the nested one
    CHECK(outerMs < ownMs + nestedMs * 0.5);
    CHECK(wt::phaseReport().empty());   // first call
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const std::string line = wt::phaseReport();
    std::printf("gsphases: %s\n", line.c_str());
    CHECK(line.find("packet=0") != std::string::npos && line.find("sum=") != std::string::npos);
}
// The intake probe times 1 call in kAddSample and attributes each step's time to it.
void addChecks()
{
    namespace wt = ps2x::waittimes;
    wt::addReport();
    for (unsigned i = 0; i < wt::kAddSample * 4; ++i)
    {
        wt::AddProbe probe;
        std::this_thread::sleep_for(std::chrono::microseconds(200));
        probe.at(wt::AddVertices);
    }
    const std::string line = wt::addReport();
    std::printf("nativeadd: %s\n", line.c_str());
    CHECK(line.find("calls=") == 0);
    const auto value = [&](const char *key) {
        const size_t at = line.find(key);
        return at == std::string::npos ? -1.0 : std::atof(line.c_str() + at + std::strlen(key));
    };
    const double setup = value(" setup="), vertices = value(" vertices=");
    CHECK(setup > 100.0);   // the sleeps were counted as setup
    CHECK(vertices >= 0.0 && vertices < setup * 0.05);   // next to nothing after the switch (a preemption can add a little)
}
} // namespace

int main()
{
    arithmeticChecks();
    liveChecks();
    waitChecks();
    phaseChecks();
    addChecks();
    std::printf("%s\n", g_failures ? "FAIL" : "PASS");
    return g_failures ? 1 : 0;
}
