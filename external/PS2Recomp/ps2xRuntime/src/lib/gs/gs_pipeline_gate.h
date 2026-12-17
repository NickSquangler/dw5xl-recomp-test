#pragma once
// Issue 132: draw pipelines compiled off the GS worker.
// A new shader or driver leaves the pipeline cache without the native renderer's draw pipelines; the driver then
// compiled each one (about 3 s for native_draw.frag) inside the draw that first needed it, on the GS worker: the game
// froze. The renderer now names the pipelines a draw state needs (a key: gs_native_renderer.cpp PipeKey), asks the
// driver for them without waiting, and gives the ones it must compile to this gate's threads; until all of a key's
// pipelines are built its draws go to paraLLEl-GS (refusal "pipeline"). The keys met are kept in a file beside the
// pipeline cache, prepared again at the next start (step 3: after an update they compile before battle needs them).
// No Vulkan here (test: pipeline_gate).
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ps2x::gs
{
class PipelineGate
{
public:
    // One pipeline a key needs: its hash (shared between keys: built once) and the build, run on a gate thread.
    struct Build
    {
        uint64_t hash = 0;
        std::function<void()> run;
    };
    struct Stats
    {
        uint64_t keys = 0;          // keys asked
        uint64_t readyAtOnce = 0;   // ... whose pipelines the driver had (or that needed none)
        uint64_t queued = 0;        // pipelines given to the threads
        uint64_t built = 0;         // ... finished
        uint64_t buildNs = 0;       // their time on the threads
        uint64_t maxNs = 0;         // the longest one
        uint64_t waiting = 0;       // keys still waiting now
    };

    explicit PipelineGate(unsigned threads)
    {
        if (threads == 0) threads = 1;
        for (unsigned i = 0; i < threads; ++i) m_threads.emplace_back([this] { work(); });
    }
    ~PipelineGate()
    {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_stop = true;
            m_jobs.clear();   // builds not started are dropped; running ones finish (the device outlives the gate)
        }
        m_wake.notify_all();
        for (std::thread &t : m_threads) t.join();
    }
    PipelineGate(const PipelineGate &) = delete;
    PipelineGate &operator=(const PipelineGate &) = delete;

    // The GS worker: all of the key's pipelines exist.
    // justNow: set when this call saw its builds finished.
    bool ready(uint64_t key, bool *justNow = nullptr)
    {
        if (m_ready.count(key)) return true;
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_done.count(key)) return false;
        m_done.erase(key);
        m_ready.insert(key);
        if (justNow) *justNow = true;
        return true;
    }
    // The GS worker: the key was asked before (ready or still building).
    bool known(uint64_t key) const { return m_known.count(key) != 0; }

    // The GS worker, a key's first time: the pipelines the driver did not have (none: ready now). A pipeline another
    // key already queued is not queued again; the key waits for it too.
    void begin(uint64_t key, std::vector<Build> builds)
    {
        if (!m_known.insert(key).second) return;
        std::unique_lock<std::mutex> lock(m_mutex);
        ++m_stats.keys;
        unsigned outstanding = 0;
        for (Build &b : builds)
        {
            auto it = m_hashes.find(b.hash);
            if (it != m_hashes.end())
            {
                if (it->second.done) continue;
                it->second.waiters.push_back(key);
                ++outstanding;
                continue;
            }
            HashState &h = m_hashes[b.hash];
            h.waiters.push_back(key);
            ++outstanding;
            ++m_stats.queued;
            m_jobs.push_back({b.hash, std::move(b.run)});
        }
        if (outstanding == 0)
        {
            ++m_stats.readyAtOnce;
            lock.unlock();
            m_ready.insert(key);
            return;
        }
        m_waiting[key] = outstanding;
        lock.unlock();
        m_wake.notify_all();
    }

    Stats stats() const
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        Stats s = m_stats;
        s.built = m_built;
        s.buildNs = m_buildNs;
        s.maxNs = m_maxNs;
        s.waiting = m_waiting.size();
        return s;
    }

    // The keys file: one hexadecimal key per line.
    static std::vector<uint64_t> readKeys(const std::string &path)
    {
        std::vector<uint64_t> keys;
        if (FILE *f = std::fopen(path.c_str(), "r"))
        {
            unsigned long long k = 0;
            while (std::fscanf(f, "%llx", &k) == 1)
                if (k) keys.push_back(uint64_t(k));
            std::fclose(f);
        }
        return keys;
    }
    static void appendKey(const std::string &path, uint64_t key)
    {
        if (path.empty()) return;
        if (FILE *f = std::fopen(path.c_str(), "a"))
        {
            std::fprintf(f, "%016llx\n", static_cast<unsigned long long>(key));
            std::fclose(f);
        }
    }

private:
    struct HashState
    {
        bool done = false;
        std::vector<uint64_t> waiters;
    };
    struct Job
    {
        uint64_t hash;
        std::function<void()> run;
    };

    void work()
    {
        for (;;)
        {
            Job job;
            {
                std::unique_lock<std::mutex> lock(m_mutex);
                m_wake.wait(lock, [this] { return m_stop || !m_jobs.empty(); });
                if (m_stop) return;
                job = std::move(m_jobs.front());
                m_jobs.pop_front();
            }
            const auto t0 = std::chrono::steady_clock::now();
            if (job.run) job.run();
            const uint64_t ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
            std::lock_guard<std::mutex> lock(m_mutex);
            ++m_built;
            m_buildNs += ns;
            if (ns > m_maxNs) m_maxNs = ns;
            HashState &h = m_hashes[job.hash];
            h.done = true;
            for (uint64_t key : h.waiters)
            {
                auto w = m_waiting.find(key);
                if (w != m_waiting.end() && --w->second == 0)
                {
                    m_waiting.erase(w);
                    m_done.insert(key);
                }
            }
            h.waiters.clear();
        }
    }

    // the GS worker's own
    std::unordered_set<uint64_t> m_ready, m_known;
    // shared, under m_mutex
    Stats m_stats;
    mutable std::mutex m_mutex;
    std::condition_variable m_wake;
    std::deque<Job> m_jobs;
    std::unordered_map<uint64_t, HashState> m_hashes;
    std::unordered_map<uint64_t, unsigned> m_waiting;   // key -> pipelines still building
    std::unordered_set<uint64_t> m_done;                // finished, not yet seen by ready()
    uint64_t m_built = 0, m_buildNs = 0, m_maxNs = 0;
    bool m_stop = false;
    std::vector<std::thread> m_threads;
};
} // namespace ps2x::gs
