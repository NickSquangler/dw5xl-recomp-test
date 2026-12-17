#pragma once
// DW5XL-DEBUG issue 109: wall time the runtime's threads spend waiting, by where they wait, so a timing log shows who
// waits for whom. With [threads] (CPU time) a thread's second splits into work + these waits + the rest (blocked in
// a place without a timer: inside paraLLEl-GS or Granite waiting for the GPU, the OS, other locks).
// Always counted (two clock reads per wait); printed with PS2X_STATS as one [waits] line a second.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#if defined(_M_X64) || defined(__x86_64__)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#endif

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

// Issue 135 (profile: the probes' clock reads were 8 % of the GS worker): the probes' clock. On x86-64 the CPU's
// time-stamp counter scaled to ns (measured once against steady_clock), else steady_clock. Its epoch is its own:
// only for differences between two fastNow() values.
extern double g_fastNsPerTick;   // 0 until measured
double measureFastClock();
inline std::chrono::steady_clock::time_point fastNow()
{
#if defined(_M_X64) || defined(__x86_64__)
    double k = g_fastNsPerTick;
    if (k == 0.0) k = measureFastClock();
    return std::chrono::steady_clock::time_point(std::chrono::nanoseconds(static_cast<int64_t>(static_cast<double>(__rdtsc()) * k)));
#else
    return std::chrono::steady_clock::now();
#endif
}

const char *name(Site site);

void add(Site site, uint64_t ns);

// Times its own lifetime into a site.
class Scope
{
public:
    explicit Scope(Site site) : m_site(site), m_start(fastNow()) {}
    ~Scope() { add(m_site, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(fastNow() - m_start).count())); }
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
    TexMemory,        // texture replacement: watching draws (which textures they use)
    PgsRegisters,     // paraLLEl-GS: register writes outside its draws (palette loads, transfers)
    PgsUpload,        // paraLLEl-GS: image data into its VRAM, reads from it
    PgsDraw,          // paraLLEl-GS: draws it was handed
    PgsFlush,         // paraLLEl-GS: flushing its work to the GPU
    Present,          // field scanouts and pictures for the window
    ShadowSetup,      // new renderer, once a frame at its first character: casters moved, shadow cascades fitted
    NativeDecode,     // a decoded character's GS packet read again by the GS front end (its triangles for the renderer)
    TexUpload,        // texture replacement: watching uploads and transfers (hashing the uploaded data)
    PresentLock,      // issue 128 step 0: inside present, taking the renderer (the native renderer's queue drawn first)
    PresentScanout,   // issue 128 step 0: inside present, paraLLEl-GS's scanout (presentVulkanGs)
    ScanoutPicture,   // issue 128 step 3: inside the scanout, the native renderer's picture looked up
    ScanoutPgs,       // issue 128 step 3: inside the scanout, paraLLEl-GS's flush and vsync
    ScanoutRing,      // issue 128 step 3: inside the scanout, the readback ring (fence waits, finished reads taken)
    RingPoll,         // issue 128 step 3: inside the ring, fences asked without waiting (wait_timeout(0))
    RingWait,         // issue 128 step 3: inside the ring, waits for the oldest slot's fence
    RingConsume,      // issue 128 step 3: inside the ring, finished reads taken (consumeSlot)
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

// The new renderer's draw intake (NativeRenderer::addPrims, issue 109), step by step. It runs ~600,000 times a second
// in battle, so only 1 call in kAddSample is timed (two clock reads per step would cost more than the steps); the
// [nativeadd] line scales the sampled time up.
enum AddStep : unsigned
{
    AddSetup,      // checks of the state (issue 130: up to the game frame records)
    AddSetupFrame, // issue 130 step 1: game frame records, frame start, the frame's arrays swapped, ground pieces
    AddSetupChar,  // issue 130 step 1: a frame's first character: shadow frame, effects armed, camera, light
    AddTexture,    // texture: register decoding, picture / HD replacement lookup, the pages it reads, texture cache
    AddLight,      // flags, lighting, shine maps
    AddVertices,   // converting the vertices
    AddOrder,      // whether the queue must be drawn first (pages read/written, write-backs, effects, TAA, UI layer)
    AddCensus,     // issue 128 step 0: issue 123's range census (PS2X_RANGE_CENSUS=1 only, issue 130)
    AddCasters,    // shadow casters: the draw's view positions kept for the next frame's shadow map
    AddWorld,      // issue 128 step 0: issue 123's world cache intake (static pieces)
    AddRtCopy,     // issue 128 step 0: the draw copied into the frame's ray-traced scene
    AddQueue,      // appending: pages written, state dedup, joining the last run
    AddStepCount
};
constexpr unsigned kAddSample = 16;
// DW5XL-DEBUG issue 130 step 1: a frame's start in the intake, every one timed (about 50 a second): the wait for the
// shadow helper, the world's casters added, the range census, the whole block; on the [nativeadd] line
enum FrameStartPart : unsigned { FsCascades, FsWorldCasters, FsCensus, FsAll, FsCount };
void addFrameStart(unsigned part, uint64_t ns);

class AddProbe
{
public:
    AddProbe();
    ~AddProbe();
    AddProbe(const AddProbe &) = delete;
    AddProbe &operator=(const AddProbe &) = delete;
    void at(AddStep next)   // the step before ends here
    {
        if (m_on) switchTo(next);
    }

private:
    void switchTo(AddStep next);
    bool m_on;
    AddStep m_step = AddSetup;
    std::chrono::steady_clock::time_point m_start;
};

// "calls=N/s setup=ms ... perCall=ns" per second since the last call ("" on the first call).
std::string addReport();

// Issue 128 step 0: the GS front end's decode of native batches (NativeDecode) by batch kind (native::Kind, 0-7):
// "character=ms/N ..." in ms per second and batches per second since the last call ("" on the first call).
void addDecode(unsigned kind, uint64_t ns);
std::string decodeReport();

// For the stats loop: "site=ms ..." in ms per second of wall time since the last call, every site
// ("" on the first call).
std::string report();
} // namespace ps2x::waittimes
