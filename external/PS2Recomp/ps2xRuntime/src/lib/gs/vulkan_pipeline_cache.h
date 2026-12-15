#pragma once
// Issue 101 (perf): the Vulkan pipeline cache kept between runs, so shaders the driver compiled once are not compiled
// again the first time an effect appears in the next session (a hitch each time). One file per Vulkan device, in the
// game's folder (PS2X_PIPELINE_CACHE_DIR to put it elsewhere). Granite checks the GPU, driver and a hash on load and
// starts a fresh cache when they do not match.
#include "device.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace ps2x::vulkan_cache
{
inline std::string path(const char *name)
{
    const char *dir = std::getenv("PS2X_PIPELINE_CACHE_DIR");
    std::string p = dir && *dir ? std::string(dir) + "/" : std::string();
    return p + name;
}

// PS2X_PIPELINE_CACHE_DIR is set (tools and tests on CPU drivers use the cache file only then)
inline bool explicitDir()
{
    const char *dir = std::getenv("PS2X_PIPELINE_CACHE_DIR");
    return dir && *dir;
}

inline void load(Vulkan::Device &device, const char *name)
{
    std::vector<uint8_t> data;
    if (FILE *f = std::fopen(path(name).c_str(), "rb"))
    {
        std::fseek(f, 0, SEEK_END);
        const long size = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        if (size > 0)
        {
            data.resize(size_t(size));
            if (std::fread(data.data(), 1, data.size(), f) != data.size()) data.clear();
        }
        std::fclose(f);
    }
    const bool ok = device.init_pipeline_cache(data.empty() ? nullptr : data.data(), data.size());
    std::fprintf(stderr, "[vulkan:cache] %s: %s (%zu bytes)\n", name, !ok ? "not available" : data.empty() ? "new" : "loaded",
                 data.size());
}

inline bool write(const char *name, const std::vector<uint8_t> &data)
{
    const std::string target = path(name), temp = target + ".tmp";
    FILE *f = std::fopen(temp.c_str(), "wb");
    if (!f) return false;
    const bool written = std::fwrite(data.data(), 1, data.size(), f) == data.size();
    std::fclose(f);
    if (!written) { std::remove(temp.c_str()); return false; }
    std::remove(target.c_str());   // Windows rename does not replace
    if (std::rename(temp.c_str(), target.c_str()) != 0) return false;
    std::fprintf(stderr, "[vulkan:cache] %s: saved (%zu bytes)\n", name, data.size());
    return true;
}

inline bool fetch(Vulkan::Device &device, std::vector<uint8_t> &data)
{
    const size_t size = device.get_pipeline_cache_size();
    if (!size) return false;
    data.resize(size);
    return device.get_pipeline_cache_data(data.data(), data.size());
}

inline void save(Vulkan::Device &device, const char *name)
{
    std::vector<uint8_t> data;
    if (fetch(device, data)) write(name, data);
}

// Saves while the game runs, soon after new pipelines appeared (every few seconds at most), so a crash or a killed
// game keeps them and the next start does not compile them again (owner's run, 2026-12-15: the game never lived to
// the old two-minute save). The cache is read on the calling thread; the file is written on a short-lived thread.
class PeriodicSave
{
public:
    void tick(Vulkan::Device &device, const char *name)
    {
        const auto now = std::chrono::steady_clock::now();
        if (now - m_lastCheck < std::chrono::seconds(5) || m_writing->load(std::memory_order_acquire)) return;
        m_lastCheck = now;
        const size_t size = device.get_pipeline_cache_size();
        if (!size || size == m_savedSize) return;
        auto data = std::make_shared<std::vector<uint8_t>>();
        if (!fetch(device, *data)) return;
        m_savedSize = size;
        m_writing->store(true, std::memory_order_release);
        auto writing = m_writing;
        std::thread([data, name, writing] {
            write(name, *data);
            writing->store(false, std::memory_order_release);
        }).detach();
    }
    // before the save at exit: the last background write has finished (at most a second)
    void finish() const
    {
        for (int i = 0; i < 100 && m_writing->load(std::memory_order_acquire); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

private:
    std::chrono::steady_clock::time_point m_lastCheck = std::chrono::steady_clock::now();
    size_t m_savedSize = 0;
    std::shared_ptr<std::atomic<bool>> m_writing = std::make_shared<std::atomic<bool>>(false);
};
}
