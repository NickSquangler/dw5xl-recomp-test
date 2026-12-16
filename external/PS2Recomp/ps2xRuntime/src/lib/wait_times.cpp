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
