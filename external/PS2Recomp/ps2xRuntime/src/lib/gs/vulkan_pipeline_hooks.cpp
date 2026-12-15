// DW5XL-DEBUG issue 103 (A4): see vulkan_pipeline_hooks.h and runtime/gs/vulkan_pipeline_stats.h.
#include "vulkan_pipeline_hooks.h"
#include "runtime/gs/vulkan_pipeline_stats.h"
#include <chrono>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <vector>

namespace ps2x::vkpipe
{
namespace
{
// The original entry points per VkDevice. Contexts come and go (tests make many); a destroyed one's slot is reused
// round-robin, so the table never grows.
struct Slot
{
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkCreateGraphicsPipelines graphics = nullptr;
    PFN_vkCreateComputePipelines compute = nullptr;
    bool feedback = false;   // VK_EXT_pipeline_creation_feedback may be chained (Vulkan 1.3 or the extension)
};
std::mutex g_mutex;
Slot g_slots[16];
uint32_t g_next = 0;
PFN_vkCreateGraphicsPipelines g_overlayGraphics = nullptr;

bool lookup(VkDevice device, Slot &out)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    for (const Slot &s : g_slots)
        if (s.device == device) { out = s; return true; }
    return false;
}

const void *findInChain(const void *next, VkStructureType type)
{
    for (auto *s = static_cast<const VkBaseInStructure *>(next); s; s = s->pNext)
        if (s->sType == type) return s;
    return nullptr;
}

// Calls `create` with a creation-feedback struct chained into each create info (unless one is there already), then
// records each pipeline: built, from the cache or compiled, and the call's host time (shared by all its pipelines).
template <typename Info, typename Create>
VkResult counted(Source source, bool feedback, uint32_t count, const Info *infos, VkPipeline *pipelines, Create create)
{
    std::vector<Info> chained;
    std::vector<VkPipelineCreationFeedback> results(count);
    std::vector<VkPipelineCreationFeedbackCreateInfo> requests(count);
    std::vector<const VkPipelineCreationFeedback *> seen(count, nullptr);
    bool binaries[64] = {};
    if (feedback)
    {
        chained.assign(infos, infos + count);
        for (uint32_t i = 0; i < count; ++i)
        {
            if (auto *have = static_cast<const VkPipelineCreationFeedbackCreateInfo *>(
                    findInChain(infos[i].pNext, VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO)))
            {
                seen[i] = have->pPipelineCreationFeedback;
                continue;
            }
            results[i] = {};
            requests[i] = {VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO};
            requests[i].pPipelineCreationFeedback = &results[i];
            requests[i].pNext = chained[i].pNext;
            chained[i].pNext = &requests[i];
            seen[i] = &results[i];
        }
        infos = chained.data();
    }
    for (uint32_t i = 0; i < count && i < 64; ++i)
    {
        // Granite's pipeline-binary path: the pipeline is made from stored binaries, not compiled
        auto *bin = static_cast<const VkPipelineBinaryInfoKHR *>(findInChain(infos[i].pNext, VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR));
        binaries[i] = bin && bin->binaryCount;
    }
    const auto start = std::chrono::steady_clock::now();
    const VkResult result = create(count, infos);
    const uint64_t ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
    for (uint32_t i = 0; i < count; ++i)
    {
        const bool built = pipelines[i] != VK_NULL_HANDLE;   // nothing for a compile-required answer or an error
        int cache = -1;
        if (i < 64 && binaries[i]) cache = 1;
        else if (seen[i] && (seen[i]->flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT))
            cache = (seen[i]->flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT) ? 1 : 0;
        record(source, std::is_same_v<Info, VkComputePipelineCreateInfo>, built, cache, i == 0 ? ns : 0);
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL createGraphics(VkDevice device, VkPipelineCache cache, uint32_t count,
                                              const VkGraphicsPipelineCreateInfo *infos, const VkAllocationCallbacks *alloc,
                                              VkPipeline *pipelines)
{
    Slot slot;
    if (!lookup(device, slot) || !slot.graphics) return VK_ERROR_INITIALIZATION_FAILED;
    return counted(currentSource(), slot.feedback, count, infos, pipelines, [&](uint32_t n, const VkGraphicsPipelineCreateInfo *i) {
        return slot.graphics(device, cache, n, i, alloc, pipelines);
    });
}

VKAPI_ATTR VkResult VKAPI_CALL createCompute(VkDevice device, VkPipelineCache cache, uint32_t count,
                                             const VkComputePipelineCreateInfo *infos, const VkAllocationCallbacks *alloc,
                                             VkPipeline *pipelines)
{
    Slot slot;
    if (!lookup(device, slot) || !slot.compute) return VK_ERROR_INITIALIZATION_FAILED;
    return counted(currentSource(), slot.feedback, count, infos, pipelines, [&](uint32_t n, const VkComputePipelineCreateInfo *i) {
        return slot.compute(device, cache, n, i, alloc, pipelines);
    });
}

VKAPI_ATTR VkResult VKAPI_CALL createOverlay(VkDevice device, VkPipelineCache cache, uint32_t count,
                                             const VkGraphicsPipelineCreateInfo *infos, const VkAllocationCallbacks *alloc,
                                             VkPipeline *pipelines)
{
    // ImGui's pipeline: timed and counted, no feedback chained (its device's version is not known here)
    return counted(Overlay, false, count, infos, pipelines, [&](uint32_t n, const VkGraphicsPipelineCreateInfo *i) {
        return g_overlayGraphics(device, cache, n, i, alloc, pipelines);
    });
}
}

void install(Vulkan::Context &context)
{
    auto &table = const_cast<VolkDeviceTable &>(context.get_device_table());
    const VkDevice device = context.get_device();
    if (device == VK_NULL_HANDLE || table.vkCreateGraphicsPipelines == &createGraphics) return;
    const auto &ext = context.get_enabled_device_features();
    bool feedback = ext.device_api_core_version >= VK_API_VERSION_1_3;
    for (uint32_t i = 0; !feedback && i < ext.num_device_extensions; ++i)
        feedback = std::strcmp(ext.device_extensions[i], VK_EXT_PIPELINE_CREATION_FEEDBACK_EXTENSION_NAME) == 0;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        Slot *slot = nullptr;
        for (Slot &s : g_slots)
            if (s.device == device) slot = &s;
        if (!slot) slot = &g_slots[g_next++ % (sizeof(g_slots) / sizeof(g_slots[0]))];
        *slot = {device, table.vkCreateGraphicsPipelines, table.vkCreateComputePipelines, feedback};
    }
    table.vkCreateGraphicsPipelines = &createGraphics;
    table.vkCreateComputePipelines = &createCompute;
}

PFN_vkVoidFunction wrapOverlayCreateGraphicsPipelines(PFN_vkVoidFunction original)
{
    if (!original) return original;
    g_overlayGraphics = reinterpret_cast<PFN_vkCreateGraphicsPipelines>(original);
    return reinterpret_cast<PFN_vkVoidFunction>(&createOverlay);
}
}
