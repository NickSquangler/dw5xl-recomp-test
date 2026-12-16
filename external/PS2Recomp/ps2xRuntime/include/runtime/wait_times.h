#pragma once
// DW5XL-DEBUG issue 109: wall time the runtime's threads spend waiting, by where they wait, so a timing log shows who
// waits for whom. With [threads] (CPU time) a thread's second splits into work + these waits + the rest (blocked in
// a place without a timer: inside paraLLEl-GS or Granite waiting for the GPU, the OS, other locks).
// Always counted (two clock reads per wait); printed with PS2X_STATS as one [waits] line a second.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>

namespace ps2x::waittimes
{
enum Site : unsigned
{
    EePacing,       // game thread: ahead of the PS2 clock, waits for real time (the game is on time)
    EeIdle,         // game thread: every EE thread waits for an event (interrupt, DMA, IOP reply, VBlank)
    EeGsIdle,       // any thread: waits for the GS worker to finish everything queued (GifArbiter::waitIdle)
    EeDeviceDrain,  // game thread: waits for the VU1/VIF device worker to reach a point
    GsNoWork,       // GS worker: nothing queued
    GsLock,         // any thread: waits for the renderer's device lock (GSVulkanBackend access)
    GsFence,        // GS worker / renderer: waits for a GPU fence in our code (scanout slots, settings change)
    DeviceNoWork,   // VU1/VIF device worker: nothing queued
    MainField,      // window loop: waits for the next PS2 field to show
    MainFence,      // window loop: waits for the GPU (field read fence, the picture copy into the window)
    SiteCount
};

const char *name(Site site);

void add(Site site, uint64_t ns);

// Times its own lifetime into a site.
class Scope
{
public:
    explicit Scope(Site site) : m_site(site), m_start(std::chrono::steady_clock::now()) {}
    ~Scope() { add(m_site, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - m_start).count())); }
    Scope(const Scope &) = delete;
    Scope &operator=(const Scope &) = delete;

private:
    Site m_site;
    std::chrono::steady_clock::time_point m_start;
};

// Totals since start, ns per site (for tests).
uint64_t total(Site site);

// GS worker phases (issue 109): exclusive time, a phase nested in another pauses it, so the phases of one thread add
// up to the time spent inside them. Printed as one [gsphases] line a second (ms per second of wall time).
enum Phase : unsigned
{
    GsPacket,         // GIF packet decoding in the GS front end (what is left after the phases below)
    GsCall,           // calls queued with the packets (native batches, frame records, presents): what is left
    NativeAdd,        // new renderer: taking a draw (triangles, state, texture lookup)
    NativeFlush,      // new renderer: drawing its queue (groups, command recording, effects, submit)
    NativeWriteBack,  // new renderer: pictures written back to VRAM, uploads into its pictures
    TexMemory,        // texture replacement: watching uploads and draws (hashing)
    PgsRegisters,     // paraLLEl-GS: register writes outside its draws (palette loads, transfers)
    PgsUpload,        // paraLLEl-GS: image data into its VRAM, reads from it
    PgsDraw,          // paraLLEl-GS: draws it was handed
    PgsFlush,         // paraLLEl-GS: flushing its work to the GPU
    Present,          // field scanouts and pictures for the window
    PhaseCount
};

const char *name(Phase phase);
uint64_t total(Phase phase);

class PhaseScope
{
public:
    explicit PhaseScope(Phase phase);
    ~PhaseScope();
    PhaseScope(const PhaseScope &) = delete;
    PhaseScope &operator=(const PhaseScope &) = delete;

private:
    Phase m_phase;
    PhaseScope *m_parent;
    std::chrono::steady_clock::time_point m_start;
};

// "phase=ms ..." per second of wall time since the last call ("" on the first call).
std::string phaseReport();

// For the stats loop: "site=ms ..." in ms per second of wall time since the last call, every site
// ("" on the first call).
std::string report();
} // namespace ps2x::waittimes
