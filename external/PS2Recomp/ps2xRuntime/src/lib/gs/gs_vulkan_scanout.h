// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "runtime/gs/gs_types.h"
#include "buffer.hpp"
#include "fence.hpp"
#include "image.hpp"
#include "gs_gpu_picture.h"

#include <functional>
#include <memory>
#include <algorithm>
#include <array>
#include <mutex>
#include <vector>
#include <stdexcept>

namespace ParallelGS { class GSInterface; }
namespace Vulkan { class Device; }

class ReusableFieldWeaver;

// Only this exception denotes an unsupported logical viewport. Vulkan failures
// remain ordinary runtime errors and must not silently select another renderer.
class VulkanGsScanoutUnsupported : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

struct VulkanGsScanoutState
{
    uint64_t pictures = 0;   // issue 101 M1: presentations that showed the native renderer's picture
    struct RbSlot
    {
        Vulkan::BufferHandle buf;
        Vulkan::Fence fence;
        Vulkan::ImageHandle image;
        uint32_t w = 0;
        uint32_t h = 0;
        uint32_t displayFbp = 0;
        uint32_t sourceFbp = 0;
        uint64_t vsyncTick = 0;
        uint32_t displayWidth = 0;
        uint32_t displayHeight = 0;
        bool highResolution = false;
        bool frameFields = false;
        bool fieldMode = false;
        int8_t fieldTarget = -1; // issue 023 step 2K: the field the picture was drawn for, -1 if not known
        bool pending = false;
        std::shared_ptr<GpuSharedPicture> shared;   // issue 101 A3.3: the picture copied on the GPU instead of buf
        Vulkan::ImageHandle converted;              // issue 148: a float picture made RGBA8 for the window (clamped)
    };
    std::array<RbSlot, 3> slots{};
    uint32_t ringIndex = 0;
    // Issue 128 step 3: the fence the window thread is waiting on without the device lock (CollectFieldScanouts),
    // set and cleared under the device lock; the GS worker does not ask it (gs_fence_poll.h)
    const void *windowWaitsOn = nullptr;
    // A completed readback, mapped under the device lock and copied into lastFrame after it is released
    // (finishVulkanGsPresent), so the GS worker is not kept waiting by the frame copy.
    struct StagedRead
    {
        Vulkan::BufferHandle buf;
        const uint8_t *mapped = nullptr;
        uint32_t w = 0;
        uint32_t h = 0;
        uint32_t displayFbp = 0;
        uint32_t sourceFbp = 0;
        uint64_t vsyncTick = 0;
        uint32_t displayWidth = 0;
        uint32_t displayHeight = 0;
        bool highResolution = false;
        bool frameFields = false;
        bool fieldMode = false;
        int8_t fieldTarget = -1; // issue 023 step 2K: the field the picture was drawn for, -1 if not known
        std::shared_ptr<GpuSharedPicture> shared;   // issue 101 A3.3: set instead of buf/mapped
    };
    std::vector<StagedRead> staged;
    // Issue 101 A3.3: the window takes pictures on the GPU (its device is the same GPU): fields that are shown whole
    // (high-resolution scanout, the native renderer's picture) are copied into shared images, not read back. The
    // receiver copies one into the window's image (window thread, no device lock) and returns true when it did.
    bool gpuHandoff = false;
    std::function<bool(GpuSharedPicture &)> gpuReceiver;
    std::vector<std::shared_ptr<GpuSharedPicture>> freeShared;
    uint64_t nextSharedId = 1;
    uint64_t gpuPictures = 0, gpuPictureFailures = 0;
    // Copied reads keep their buffers until the next presentation releases them under the device lock.
    std::vector<StagedRead> retired;
    // Readback buffers no read refers to any more (issue 023). A slot never reuses the buffer of a read that is
    // still staged or being copied: it takes one from here or a new one.
    std::vector<Vulkan::BufferHandle> freeBuffers;
    // Caller holds the device lock: the copied reads' buffers become free again.
    void recycleRetired()
    {
        for (auto &read : retired)
        {
            keepFreeBuffer(std::move(read.buf));
            keepFreeShared(std::move(read.shared));
        }
        retired.clear();
    }
    // Keeps at most four free buffers, preferring the newest size (a size change, e.g. 4x 2560x1022 -> 2560x2048,
    // must not leave the pool full of buffers nobody can use).
    void keepFreeBuffer(Vulkan::BufferHandle &&buffer)
    {
        if (!buffer)
            return;
        if (freeBuffers.size() >= 4u)
        {
            auto other = std::find_if(freeBuffers.begin(), freeBuffers.end(), [&](const Vulkan::BufferHandle &free)
                                      { return free->get_create_info().size != buffer->get_create_info().size; });
            if (other == freeBuffers.end())
                return;
            freeBuffers.erase(other);
        }
        freeBuffers.push_back(std::move(buffer));
    }
    // Issue 101 A3.3: at most four free shared pictures, the newest size kept (as keepFreeBuffer).
    void keepFreeShared(std::shared_ptr<GpuSharedPicture> &&picture)
    {
        if (!picture)
            return;
        if (freeShared.size() >= 4u)
        {
            auto other = std::find_if(freeShared.begin(), freeShared.end(), [&](const auto &free)
                                      { return free->width != picture->width || free->height != picture->height; });
            if (other == freeShared.end())
                return;
            freeShared.erase(other);
        }
        freeShared.push_back(std::move(picture));
    }
    // Guards lastFrame between finishVulkanGsPresent (no device lock) and reset() (device lock held).
    std::mutex frameMutex;
    PresentationFrame lastFrame{};
    bool hasPresentedFrame = false;
    // Opt-in observation only. Does not select slots or alter fence handling.
    struct Metrics
    {
        uint64_t requests = 0, consumed = 0, consumeBackwards = 0;
        uint64_t duplicates = 0, returnedBackwards = 0, notReady = 0;
        uint64_t fullRingWaits = 0, waitTimeouts = 0;
        uint64_t waitNs = 0, maxWaitNs = 0, ageSum = 0, ageMax = 0;
        uint64_t consumedTick = 0, returnedTick = 0, lastLogNs = 0;
        bool hasConsumed = false, hasReturned = false;
    } metrics{};

    void reset()
    {
        for (auto &slot : slots)
        {
            slot.pending = false;
            slot.fence.reset();
            slot.image.reset();
            slot.buf.reset();
            slot.shared.reset();
            slot.w = 0;
            slot.h = 0;
        }
        freeShared.clear();
        ringIndex = 0;
        staged.clear();
        retired.clear();
        freeBuffers.clear();
        {
            std::lock_guard<std::mutex> lock(frameMutex);
            lastFrame = {};
            hasPresentedFrame = false;
        }
        metrics = {};
    }
};

// Caller holds the device lock and advances the device frame context.
// Rasterization, VRAM sampling, circuit merge and field deinterlacing stay on
// the GPU. The RGBA readback bridges the existing fixed 640-stride host UI.
// Completed readbacks are only mapped here (state.staged); finishVulkanGsPresent copies them.
// Issue 101 M1: the native renderer's high-resolution picture of a displayed buffer (fbp, fbw, psm, the PS2 size
// shown), with its pixels per PS2 pixel; null when it has none.
using VulkanGsPictureSource =
    std::function<Vulkan::ImageHandle(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float &kx, float &ky)>;
// Issue 101 (perf): called for each display buffer the scanout reads from VRAM (no picture shown): the native
// renderer writes its newer picture there first.
using VulkanGsVramReader = std::function<void(uint32_t fbp, uint32_t fbw, uint32_t psm, uint32_t width, uint32_t height)>;
void presentVulkanGs(ParallelGS::GSInterface &gs, Vulkan::Device &device,
                     VulkanGsScanoutState &state,
                     const GSPresentationRequest &request,
                     uint32_t outputScale = 1,
                     bool flushBeforeVsync = true,
                     bool antiAliased = false,
                     const VulkanGsPictureSource *pictures = nullptr,
                     const VulkanGsVramReader *vramReader = nullptr);

// Issue 023. Caller holds the device lock. Stages the finished readbacks in field order without starting a new one,
// none of a field after maxField (fix 2: it stays for that field's own window frame).
void collectVulkanGsReads(Vulkan::Device &device, VulkanGsScanoutState &state, uint64_t maxField = UINT64_MAX);
// Caller holds the device lock. The fence of the oldest unfinished readback of field `field` or older (empty if
// they are all finished): the window waits on it without the device lock.
Vulkan::Fence pendingFieldReadFence(VulkanGsScanoutState &state, uint64_t field);

// Caller has released the device lock. Copies the reads staged by presentVulkanGs, in order, into
// outFrame (with the field weave), reusing outFrame.pixels capacity. Returns true if outFrame was updated.
bool finishVulkanGsPresentInto(Vulkan::Device &device, VulkanGsScanoutState &state,
                               std::vector<VulkanGsScanoutState::StagedRead> &reads,
                               ReusableFieldWeaver *weaver,
                               PresentationFrame &outFrame);

PresentationFrame finishVulkanGsPresent(Vulkan::Device &device, VulkanGsScanoutState &state,
                                        std::vector<VulkanGsScanoutState::StagedRead> &reads,
                                        ReusableFieldWeaver *weaver = nullptr);


