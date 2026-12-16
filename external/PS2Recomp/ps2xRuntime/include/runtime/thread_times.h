#pragma once
// DW5XL-DEBUG issue 109: CPU time of every thread of this process, read from the operating system, so a timing log
// shows which thread limits the frame rate. A thread busy close to 1000 ms per second of wall time is the limit;
// the graphics card's time is in [native:gpu]. Threads are known by the names they give themselves
// (ThreadNaming::SetCurrentThreadName); unnamed ones (driver, audio library) are shown by id.

#include <cstdint>
#include <string>
#include <vector>

namespace ps2x::threadtimes
{
struct Thread
{
    uint64_t id = 0;        // the OS thread id
    std::string name;       // its name, or "" when it has none
    uint64_t cpuNs = 0;     // user + kernel CPU time since the thread started
};

// Every thread of this process now. Empty where the OS gives nothing (then report() prints nothing).
std::vector<Thread> snapshot();

struct Busy
{
    uint64_t id = 0;
    std::string name;       // name, or "tid<id>"
    double msPerSecond = 0; // CPU ms per second of wall time over the window
};

// The threads' CPU time between two snapshots taken wallNs apart, busiest first; threads that started in between
// count from zero, threads that ended are left out.
std::vector<Busy> busy(const std::vector<Thread> &before, const std::vector<Thread> &after, uint64_t wallNs);

// One "[threads] ..." line body: the `top` busiest threads as name=ms, then the rest summed and the process total.
std::string format(const std::vector<Busy> &busy, size_t top = 10);

// For the stats loop: the line for the time since the last call ("" on the first call or without data).
std::string report();
} // namespace ps2x::threadtimes
