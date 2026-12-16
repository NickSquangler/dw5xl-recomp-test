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
                                                  "nativeWriteBack", "texMemory", "pgsRegisters", "pgsUpload",
                                                  "pgsDraw",  "pgsFlush",   "present"};
    return phase < PhaseCount ? names[phase] : "?";
}

uint64_t total(Phase phase)
{
    return phase < PhaseCount ? g_phaseNs[phase].load(std::memory_order_relaxed) : 0u;
}

PhaseScope::PhaseScope(Phase phase) : m_phase(phase), m_parent(t_current), m_start(std::chrono::steady_clock::now())
{
    if (m_parent)   // the outer phase stops counting while this one runs
        g_phaseNs[m_parent->m_phase].fetch_add(since(m_parent->m_start, m_start), std::memory_order_relaxed);
    t_current = this;
}

PhaseScope::~PhaseScope()
{
    const auto now = std::chrono::steady_clock::now();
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
} // namespace ps2x::waittimes
