#pragma once
// DW5XL-DEBUG issue 103 (A4): Vulkan pipelines built while the game runs, counted where they are built.
// Every vkCreateGraphicsPipelines / vkCreateComputePipelines of the renderer's and the window's Granite devices (and
// ImGui's) goes through a wrapper (src/lib/gs/vulkan_pipeline_hooks.h) that times the call on the thread that makes
// it (Granite builds a pipeline the first time a draw needs it, inside command recording: that thread waits) and asks
// the driver whether it came from the pipeline cache (VK_EXT_pipeline_creation_feedback, core in Vulkan 1.3).
// Read by the [native:pipelines] line of PS2X_STATS and gsrender's "pipelines:" line. No Vulkan types here: the
// counters exist in every build.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>

namespace ps2x::vkpipe
{
// Who built it: the renderer's device (any thread that entered the GS backend's device slot), the window's device
// (inside the window's present/receive calls), ImGui's overlay pipeline, or another thread (paraLLEl-GS's start-up
// warm-up threads, which no frame waits for).
enum Source : uint32_t { Renderer = 0, Window, Overlay, Other, SourceCount };
inline constexpr const char *kSourceNames[SourceCount] = {"renderer", "window", "overlay", "other"};

struct Counts
{
    uint64_t built = 0;      // pipelines created (VK_SUCCESS)
    uint64_t compute = 0;    // of them compute pipelines (paraLLEl-GS's rasterizer, the native renderer's passes)
    uint64_t hits = 0;       // the driver found it in the pipeline cache (or Granite gave it pipeline binaries)
    uint64_t misses = 0;     // the driver compiled it
    uint64_t unknown = 0;    // the driver did not say
    uint64_t notBuilt = 0;   // calls that built nothing (compile required without waiting, errors)
    uint64_t ns = 0;         // host time inside the create calls
    uint64_t maxNs = 0;      // the longest single call
};
struct Report
{
    Counts by[SourceCount];
    Counts all() const
    {
        Counts c;
        for (const Counts &s : by)
        {
            c.built += s.built; c.compute += s.compute; c.hits += s.hits; c.misses += s.misses; c.unknown += s.unknown;
            c.notBuilt += s.notBuilt; c.ns += s.ns; c.maxNs = s.maxNs > c.maxNs ? s.maxNs : c.maxNs;
        }
        return c;
    }
};

namespace detail
{
struct Atomic
{
    std::atomic<uint64_t> built{0}, compute{0}, hits{0}, misses{0}, unknown{0}, notBuilt{0}, ns{0}, maxNs{0};
};
struct State
{
    Atomic total[SourceCount];
    Atomic window[SourceCount];   // since the last window() call
};
inline State &state()
{
    static State s;
    return s;
}
inline thread_local int t_scope = -1;
inline thread_local bool t_renderer = false;
inline void raiseMax(std::atomic<uint64_t> &m, uint64_t v)
{
    uint64_t cur = m.load(std::memory_order_relaxed);
    while (v > cur && !m.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
}
inline Counts read(Atomic (&a)[SourceCount], uint32_t i, bool reset)
{
    Counts c;
    auto take = [reset](std::atomic<uint64_t> &v) { return reset ? v.exchange(0, std::memory_order_relaxed) : v.load(std::memory_order_relaxed); };
    c.built = take(a[i].built); c.compute = take(a[i].compute); c.hits = take(a[i].hits); c.misses = take(a[i].misses); c.unknown = take(a[i].unknown);
    c.notBuilt = take(a[i].notBuilt); c.ns = take(a[i].ns); c.maxNs = take(a[i].maxNs);
    return c;
}
}

// The calling thread works for the renderer's device from now on (set by the GS backend's device slot).
inline void markRendererThread() { detail::t_renderer = true; }

// Pipelines built on this thread inside the scope count for `source` (the window's calls).
class Scope
{
public:
    explicit Scope(Source source) : m_prev(detail::t_scope) { detail::t_scope = int(source); }
    ~Scope() { detail::t_scope = m_prev; }
    Scope(const Scope &) = delete;
    Scope &operator=(const Scope &) = delete;

private:
    int m_prev;
};

inline Source currentSource()
{
    if (detail::t_scope >= 0) return Source(detail::t_scope);
    return detail::t_renderer ? Renderer : Other;
}

// One pipeline. cache: 1 hit, 0 miss, -1 unknown.
inline void record(Source source, bool compute, bool built, int cache, uint64_t ns)
{
    for (detail::Atomic *set : {&detail::state().total[source], &detail::state().window[source]})
    {
        if (!built) { set->notBuilt.fetch_add(1, std::memory_order_relaxed); continue; }
        set->built.fetch_add(1, std::memory_order_relaxed);
        if (compute) set->compute.fetch_add(1, std::memory_order_relaxed);
        (cache > 0 ? set->hits : cache == 0 ? set->misses : set->unknown).fetch_add(1, std::memory_order_relaxed);
        set->ns.fetch_add(ns, std::memory_order_relaxed);
        detail::raiseMax(set->maxNs, ns);
    }
}

inline Report totals()
{
    Report r;
    for (uint32_t i = 0; i < SourceCount; ++i) r.by[i] = detail::read(detail::state().total, i, false);
    return r;
}
// Since the last call (one reader: the PS2X_STATS line).
inline Report window()
{
    Report r;
    for (uint32_t i = 0; i < SourceCount; ++i) r.by[i] = detail::read(detail::state().window, i, true);
    return r;
}

// "built=N (compute C) ms=T longest=L hit/miss/unknown=h/m/u renderer=n/T/L window=... overlay=... other=..." (sources with builds)
inline std::string format(const Report &r)
{
    char buf[160];
    const Counts a = r.all();
    std::snprintf(buf, sizeof(buf), "built=%llu (compute %llu) ms=%.2f longest=%.2f hit/miss/unknown=%llu/%llu/%llu",
                  (unsigned long long)a.built, (unsigned long long)a.compute, a.ns / 1e6, a.maxNs / 1e6, (unsigned long long)a.hits,
                  (unsigned long long)a.misses, (unsigned long long)a.unknown);
    std::string s = buf;
    if (a.notBuilt)
    {
        std::snprintf(buf, sizeof(buf), " notBuilt=%llu", (unsigned long long)a.notBuilt);
        s += buf;
    }
    for (uint32_t i = 0; i < SourceCount; ++i)
        if (r.by[i].built)
        {
            std::snprintf(buf, sizeof(buf), " %s=%llu/%.2f/%.2f", kSourceNames[i], (unsigned long long)r.by[i].built,
                          r.by[i].ns / 1e6, r.by[i].maxNs / 1e6);
            s += buf;
        }
    return s;
}
}
