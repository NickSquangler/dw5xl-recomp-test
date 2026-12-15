#pragma once
// Issue 101 (perf): the Vulkan pipeline cache kept between runs, so shaders the driver compiled once are not compiled
// again the first time an effect appears in the next session (a hitch each time). One file per Vulkan device, in the
// game's folder (PS2X_PIPELINE_CACHE_DIR to put it elsewhere). Granite checks the GPU, driver and a hash on load and
// starts a fresh cache when they do not match.
#include "device.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace ps2x::vulkan_cache
{
inline std::string path(const char *name)
{
    const char *dir = std::getenv("PS2X_PIPELINE_CACHE_DIR");
    std::string p = dir && *dir ? std::string(dir) + "/" : std::string();
    return p + name;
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

inline void save(Vulkan::Device &device, const char *name)
{
    const size_t size = device.get_pipeline_cache_size();
    if (!size) return;
    std::vector<uint8_t> data(size);
    if (!device.get_pipeline_cache_data(data.data(), data.size())) return;
    const std::string target = path(name), temp = target + ".tmp";
    FILE *f = std::fopen(temp.c_str(), "wb");
    if (!f) return;
    const bool written = std::fwrite(data.data(), 1, data.size(), f) == data.size();
    std::fclose(f);
    if (!written) { std::remove(temp.c_str()); return; }
    std::remove(target.c_str());   // Windows rename does not replace
    if (std::rename(temp.c_str(), target.c_str()) == 0)
        std::fprintf(stderr, "[vulkan:cache] %s: saved (%zu bytes)\n", name, size);
}
}
