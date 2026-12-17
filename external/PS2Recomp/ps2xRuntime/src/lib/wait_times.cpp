// DW5XL-DEBUG issue 109: wait times by site (see runtime/wait_times.h).
#include "runtime/wait_times.h"

#include <array>
#include <cstdio>

namespace ps2x::waittimes
{
namespace
{
std::array<std::atomic<uint64_t>, SiteCount> g_ns{};
}

double g_fastNsPerTick = 0.0;
double measureFastClock()
{
#if defined(_M_X64) || defined(__x86_64__)
    // 2 ms against steady_clock (threads that race here measure the same thing twice)
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t c0 = __rdtsc();
    auto t1 = t0;
    while (t1 - t0 < std::chrono::milliseconds(2)) t1 = std::chrono::steady_clock::now();
    const uint64_t c1 = __rdtsc();
    const double k = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()) /
                     static_cast<double>(c1 > c0 ? c1 - c0 : 1u);
    g_fastNsPerTick = k;
    return k;
#else
    return 1.0;
#endif
}

const char *name(Site site)
{
    static const char *const names[SiteCount] = {"eePacing", "eeIdle",   "gsIdleWait",  "deviceDrain", "gsNoWork",
                                                 "gsLock",   "gsFence",  "deviceNoWork", "mainField",  "mainFence"};
    return site < SiteCount ? names[site] : "?";
}

void add(Site site, uint64_t ns)
{
    if (site < SiteCount) g_ns[site].fetch_add(ns, std::memory_order_relaxed);
}

uint64_t total(Site site)
{
    return site < SiteCount ? g_ns[site].load(std::memory_order_relaxed) : 0u;
}

namespace
{
std::array<std::atomic<uint64_t>, PhaseCount> g_phaseNs{};
thread_local PhaseScope *t_current = nullptr;

uint64_t since(std::chrono::steady_clock::time_point from, std::chrono::steady_clock::time_point to)
{
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(to - from).count());
}
} // namespace

const char *name(Phase phase)
{
    static const char *const names[PhaseCount] = {"packet",   "call",       "nativeAdd", "nativeFlush",
                                                  "nativeWriteBack", "texDraw", "pgsRegisters", "pgsUpload",
                                                  "pgsDraw",  "pgsFlush",   "present", "shadowSetup", "nativeDecode",
                                                  "texUpload", "presentLock", "presentScanout", "scanoutPicture",
                                                  "scanoutPgs", "scanoutRing", "ringPoll", "ringWait", "ringConsume"};
    return phase < PhaseCount ? names[phase] : "?";
}

uint64_t total(Phase phase)
{
    return phase < PhaseCount ? g_phaseNs[phase].load(std::memory_order_relaxed) : 0u;
}

PhaseScope::PhaseScope(Phase phase) : m_phase(phase), m_parent(t_current), m_start(fastNow())
{
    if (m_parent)   // the outer phase stops counting while this one runs
        g_phaseNs[m_parent->m_phase].fetch_add(since(m_parent->m_start, m_start), std::memory_order_relaxed);
    t_current = this;
}

PhaseScope::~PhaseScope()
{
    const auto now = fastNow();
    g_phaseNs[m_phase].fetch_add(since(m_start, now), std::memory_order_relaxed);
    t_current = m_parent;
    if (m_parent) m_parent->m_start = now;   // and counts again from here
}

std::string phaseReport()
{
    static std::array<uint64_t, PhaseCount> last{};
    static std::chrono::steady_clock::time_point lastAt{};
    const auto now = std::chrono::steady_clock::now();
    std::array<uint64_t, PhaseCount> current{};
    for (unsigned i = 0; i < PhaseCount; ++i) current[i] = g_phaseNs[i].load(std::memory_order_relaxed);
    std::string line;
    if (lastAt != std::chrono::steady_clock::time_point{})
    {
        const double wallNs = static_cast<double>(since(lastAt, now));
        char buf[64];
        double sum = 0;
        for (unsigned i = 0; i < PhaseCount && wallNs > 0; ++i)
        {
            const double ms = static_cast<double>(current[i] - last[i]) / 1e6 * 1e9 / wallNs;
            sum += ms;
            std::snprintf(buf, sizeof(buf), "%s%s=%.0f", line.empty() ? "" : " ", name(static_cast<Phase>(i)), ms);
            line += buf;
        }
        std::snprintf(buf, sizeof(buf), " | sum=%.0f ms per s", sum);
        if (!line.empty()) line += buf;
    }
    last = current;
    lastAt = now;
    return line;
}

namespace
{
std::array<std::atomic<uint64_t>, AddStepCount> g_addNs{};
std::atomic<uint64_t> g_addCalls{0};
std::array<std::atomic<uint64_t>, FsCount> g_frameStartNs{};
std::atomic<uint64_t> g_frameStarts{0};
thread_local unsigned t_addCounter = 0;
} // namespace

void addFrameStart(unsigned part, uint64_t ns)
{
    if (part >= FsCount) return;
    g_frameStartNs[part].fetch_add(ns, std::memory_order_relaxed);
    if (part == FsAll) g_frameStarts.fetch_add(1, std::memory_order_relaxed);
}

AddProbe::AddProbe() : m_on((t_addCounter++ % kAddSample) == 0)
{
    g_addCalls.fetch_add(1, std::memory_order_relaxed);
    if (m_on) m_start = fastNow();
}

AddProbe::~AddProbe()
{
    if (m_on) switchTo(AddSetup);
}

void AddProbe::switchTo(AddStep next)
{
    const auto now = fastNow();
    g_addNs[m_step].fetch_add(since(m_start, now), std::memory_order_relaxed);
    m_start = now;
    m_step = next;
}

std::string addReport()
{
    static const char *const names[AddStepCount] = {"setup", "setupFrame", "setupChar", "texture", "light", "vertices", "order", "census", "casters", "world", "rtCopy", "queue"};
    static std::array<uint64_t, AddStepCount> last{};
    static uint64_t lastCalls = 0;
    static std::chrono::steady_clock::time_point lastAt{};
    const auto now = std::chrono::steady_clock::now();
    std::array<uint64_t, AddStepCount> current{};
    for (unsigned i = 0; i < AddStepCount; ++i) current[i] = g_addNs[i].load(std::memory_order_relaxed);
    const uint64_t calls = g_addCalls.load(std::memory_order_relaxed);
    std::string line;
    if (lastAt != std::chrono::steady_clock::time_point{})
    {
        const double wallNs = static_cast<double>(since(lastAt, now));
        const double perSecond = wallNs > 0 ? 1e9 / wallNs : 0.0;
        char buf[96];
        std::snprintf(buf, sizeof(buf), "calls=%.0f/s", double(calls - lastCalls) * perSecond);
        line = buf;
        double sumNs = 0;
        for (unsigned i = 0; i < AddStepCount; ++i)
        {
            const double ns = double(current[i] - last[i]) * kAddSample;   // scaled up from the sampled calls
            sumNs += ns;
            std::snprintf(buf, sizeof(buf), " %s=%.0f", names[i], ns / 1e6 * perSecond);
            line += buf;
        }
        std::snprintf(buf, sizeof(buf), " | sum=%.0f ms per s, perCall=%.0f ns (1 call in %u timed)",
                      sumNs / 1e6 * perSecond, calls > lastCalls ? sumNs / double(calls - lastCalls) : 0.0, kAddSample);
        line += buf;
        // issue 130 step 1: frame starts, timed whole
        static std::array<uint64_t, FsCount> lastFs{};
        static uint64_t lastStarts = 0;
        static const char *const fsNames[FsCount] = {"cascades", "worldCasters", "census", "all"};
        const uint64_t starts = g_frameStarts.load(std::memory_order_relaxed);
        std::snprintf(buf, sizeof(buf), " | frameStart n=%.0f/s", double(starts - lastStarts) * perSecond);
        line += buf;
        for (unsigned i = 0; i < FsCount; ++i)
        {
            const uint64_t v = g_frameStartNs[i].load(std::memory_order_relaxed);
            std::snprintf(buf, sizeof(buf), " %s=%.1f", fsNames[i], double(v - lastFs[i]) / 1e6 * perSecond);
            line += buf;
            lastFs[i] = v;
        }
        lastStarts = starts;
    }
    last = current;
    lastCalls = calls;
    lastAt = now;
    return line;
}

std::string report()
{
    static std::array<uint64_t, SiteCount> last{};
    static std::chrono::steady_clock::time_point lastAt{};
    const auto now = std::chrono::steady_clock::now();
    std::array<uint64_t, SiteCount> current{};
    for (unsigned i = 0; i < SiteCount; ++i) current[i] = g_ns[i].load(std::memory_order_relaxed);
    std::string line;
    if (lastAt != std::chrono::steady_clock::time_point{})
    {
        const double wallNs = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - lastAt).count());
        char buf[64];
        for (unsigned i = 0; i < SiteCount && wallNs > 0; ++i)
        {
            const double ms = static_cast<double>(current[i] - last[i]) / 1e6 * 1e9 / wallNs;
            std::snprintf(buf, sizeof(buf), "%s%s=%.0f", line.empty() ? "" : " ", name(static_cast<Site>(i)), ms);
            line += buf;
        }
        if (!line.empty()) line += " ms per s";
    }
    last = current;
    lastAt = now;
    return line;
}
// Issue 128 step 0: decode time by batch kind
namespace
{
constexpr unsigned kDecodeKinds = 8;
std::array<std::atomic<uint64_t>, kDecodeKinds> g_decodeNs{}, g_decodeCount{};
}

void addDecode(unsigned kind, uint64_t ns)
{
    if (kind >= kDecodeKinds) kind = kDecodeKinds - 1u;
    g_decodeNs[kind].fetch_add(ns, std::memory_order_relaxed);
    g_decodeCount[kind].fetch_add(1u, std::memory_order_relaxed);
}

std::string decodeReport()
{
    static const char *const names[kDecodeKinds] = {"character", "terrain", "building", "prop", "weapon", "kind5", "kind6", "other"};
    static std::array<uint64_t, kDecodeKinds> lastNs{}, lastCount{};
    static std::chrono::steady_clock::time_point lastAt{};
    const auto now = std::chrono::steady_clock::now();
    std::string line;
    std::array<uint64_t, kDecodeKinds> ns{}, count{};
    for (unsigned i = 0; i < kDecodeKinds; ++i)
    {
        ns[i] = g_decodeNs[i].load(std::memory_order_relaxed);
        count[i] = g_decodeCount[i].load(std::memory_order_relaxed);
    }
    if (lastAt != std::chrono::steady_clock::time_point{})
    {
        const double wallNs = static_cast<double>(since(lastAt, now));
        const double perSecond = wallNs > 0 ? 1e9 / wallNs : 0.0;
        char buf[96];
        for (unsigned i = 0; i < kDecodeKinds; ++i)
        {
            if (count[i] == lastCount[i]) continue;
            std::snprintf(buf, sizeof(buf), "%s%s=%.1f/%.0f", line.empty() ? "" : " ", names[i],
                          double(ns[i] - lastNs[i]) / 1e6 * perSecond, double(count[i] - lastCount[i]) * perSecond);
            line += buf;
        }
        if (line.empty()) line = "none";
        line += " (ms per s / batches per s)";
    }
    lastNs = ns;
    lastCount = count;
    lastAt = now;
    return line;
}
} // namespace ps2x::waittimes
