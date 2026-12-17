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

// DW5XL-DEBUG issue 135: a stack sampler for a build without the Windows recorder or debug symbols (Windows only).
// PS2X_STACK_SAMPLES=<file> starts it at the first call; PS2X_STACK_SAMPLE_THREADS=<names, comma separated> (default
// "gs-worker,ps2-device"). About every millisecond each named thread is stopped for its return addresses (unwind
// tables, at most 32 frames). The stats loop calls this once a second: it writes "T <tick>", the samples since the
// last call ("S <thread> <address>..." innermost first) and now and then the modules ("M <base> <size> <name>").
// tools/debug/stack_samples.py names the addresses from the linker's map file. It slows the sampled threads a
// little: never for timing figures.
void sampleMark(uint64_t tick);
} // namespace ps2x::threadtimes
