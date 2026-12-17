// Issue 128 step 3: the GS worker's "has this copy finished?" never waits for a fence the window thread is waiting on.
// FakeFence locks like Granite's FenceHolder (a mutex around the query and around a wait); a "window" thread holds a
// wait for 300 ms. Asking that fence directly (before 128) waits for the window; through the helper with the marker set
// it answers at once (not ready); without the marker it gives the fence's own answer.
#include "gs/gs_fence_poll.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <thread>

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

namespace
{
struct FakeFence
{
    std::mutex lock;
    std::atomic<bool> signalled{false};
    bool wait_timeout(uint64_t ns)
    {
        std::lock_guard<std::mutex> holder{lock};
        if (ns) std::this_thread::sleep_for(std::chrono::nanoseconds(ns));   // a wait that does not finish early
        return signalled.load();
    }
};

double msSince(std::chrono::steady_clock::time_point t)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}
} // namespace

int main()
{
    FakeFence busy, done, other;
    done.signalled = true;
    // no window waiting: the fences' own answers
    CHECK(gsfence::finishedWithoutWaiting(&done, nullptr));
    CHECK(!gsfence::finishedWithoutWaiting(&busy, nullptr));
    CHECK(!gsfence::finishedWithoutWaiting<FakeFence>(nullptr, nullptr));
    // the window waits on `busy` for 300 ms
    const void *windowWaitsOn = &busy;
    std::atomic<bool> started{false};
    std::thread window([&] { std::lock_guard<std::mutex> holder{busy.lock}; started = true; std::this_thread::sleep_for(std::chrono::milliseconds(300)); });
    while (!started) std::this_thread::yield();
    auto t = std::chrono::steady_clock::now();
    const bool marked = gsfence::finishedWithoutWaiting(&busy, windowWaitsOn);
    const double markedMs = msSince(t);
    t = std::chrono::steady_clock::now();
    const bool otherDone = gsfence::finishedWithoutWaiting(&done, windowWaitsOn);   // other fences still asked
    const double otherMs = msSince(t);
    t = std::chrono::steady_clock::now();
    const bool direct = busy.wait_timeout(0);   // the ask before issue 128: waits for the window
    const double directMs = msSince(t);
    window.join();
    std::printf("marked fence: %s in %.2f ms; other fence: %s in %.2f ms; asked directly (before): %.1f ms\n",
                marked ? "ready" : "not ready", markedMs, otherDone ? "ready" : "not ready", otherMs, directMs);
    CHECK(!marked && markedMs < 20.0);
    CHECK(otherDone && otherMs < 20.0);
    CHECK(!direct && directMs > 100.0);   // shows the wait the helper avoids
    std::printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
